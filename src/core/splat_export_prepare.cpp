/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/splat_export_prepare.hpp"
#include "core/cuda/sh_layout.cuh"

#include <algorithm>
#include <cstdint>
#include <utility>

namespace lfs::core {

    int resolve_export_sh_degree(const SplatData& model, const int requested_sh_degree) noexcept {
        constexpr int kMaxExportShDegree = 3;
        const int model_effective = std::clamp(
            std::min(model.get_active_sh_degree(), model.get_max_sh_degree()),
            0,
            kMaxExportShDegree);
        if (requested_sh_degree < 0) {
            return model_effective;
        }
        return std::clamp(requested_sh_degree, 0, model_effective);
    }

    PreparedExportSplat prepare_splat_for_export(
        const SplatData& foreground,
        const SkyboxSHSnapshot* skybox,
        const SplatExportOptions& options,
        const SkyboxShellOptions& shell_options) {

        SplatData fg = foreground.clone();
        if (fg.has_deleted_mask()) {
            fg.apply_deleted();
        }

        const int target_sh = resolve_export_sh_degree(fg, options.sh_degree);
        const bool keep_sb = options.include_sb && fg.has_spherical_beta();
        if (!keep_sb && fg.has_spherical_beta()) {
            fg.clear_spherical_beta();
        }
        if (fg.get_max_sh_degree() != target_sh || fg.get_active_sh_degree() != target_sh) {
            fg.set_sh_degree(target_sh);
        }

        const size_t fg_n = static_cast<size_t>(fg.size());
        const bool want_bg = options.include_background &&
                             skybox != nullptr &&
                             skybox_snapshot_is_non_black(*skybox) &&
                             fg_n > 0;
        if (!want_bg) {
            const int exported_sb = keep_sb ? fg.get_sb_lobes() : 0;
            return PreparedExportSplat{
                .splat = std::move(fg),
                .effective_sh_degree = target_sh,
                .exported_sb_lobes = exported_sb,
                .merged_background = false,
                .foreground_count = fg_n,
                .background_count = 0,
            };
        }

        SkyboxShellOptions eff_shell_opts = shell_options;
        eff_shell_opts.max_sh_degree = target_sh;
        eff_shell_opts.device = fg.means_raw().device();

        auto bg_ptr = build_skybox_shell_splat_data(*skybox, &fg, eff_shell_opts);
        if (!bg_ptr || bg_ptr->size() == 0) {
            const int exported_sb = keep_sb ? fg.get_sb_lobes() : 0;
            return PreparedExportSplat{
                .splat = std::move(fg),
                .effective_sh_degree = target_sh,
                .exported_sb_lobes = exported_sb,
                .merged_background = false,
                .foreground_count = fg_n,
                .background_count = 0,
            };
        }

        const size_t bg_n = static_cast<size_t>(bg_ptr->size());
        const size_t total_n = fg_n + bg_n;
        const Device device = fg.means_raw().device();

        Tensor means = Tensor::cat({fg.means_raw(), bg_ptr->means_raw()}, 0);
        Tensor sh0 = Tensor::cat({fg.sh0_raw(), bg_ptr->sh0_raw()}, 0);
        Tensor scaling = Tensor::cat({fg.scaling_raw(), bg_ptr->scaling_raw()}, 0);
        Tensor rotation = Tensor::cat({fg.rotation_raw(), bg_ptr->rotation_raw()}, 0);
        Tensor opacity = Tensor::cat({fg.opacity_raw(), bg_ptr->opacity_raw()}, 0);

        Tensor merged_shN;
        SplatData::ShNLayout shN_layout = SplatData::ShNLayout::Swizzled;
        if (target_sh > 0) {
            const auto dst_rest = static_cast<std::uint32_t>(sh_rest_coefficients_for_degree(target_sh));
            const bool fg_sh_is_cuda_f32 =
                fg.shN_raw().is_valid() &&
                fg.shN_raw().numel() > 0 &&
                fg.shN_raw().device() == Device::CUDA;
            if (fg_sh_is_cuda_f32) {
                if (fg.shN_raw().dtype() != DataType::Float32 ||
                    fg.shN_value_quantized() ||
                    fg.shN_ieee_f16()) {
                    Tensor canon = fg.shN_canonical();
                    fg.shN_set_from_canonical(canon, fg_n);
                }
                const size_t float_count = sh_swizzled_float_count(total_n, dst_rest);
                merged_shN = Tensor::zeros_direct(
                    TensorShape({float_count}),
                    float_count,
                    Device::CUDA);
                const auto src_rest = static_cast<std::uint32_t>(fg.max_sh_coeffs_rest());
                if (src_rest > 0 && fg.shN_raw().is_valid() && fg.shN_raw().numel() > 0) {
                    shN_swizzled_copy_contiguous(
                        fg.shN_raw().ptr<float>(),
                        merged_shN.ptr<float>(),
                        fg_n,
                        0,
                        src_rest,
                        dst_rest,
                        merged_shN.stream());
                }
            } else {
                Tensor fg_canon = fg.shN_canonical();
                if (fg_canon.device() != device) {
                    fg_canon = fg_canon.to(device);
                }
                Tensor bg_canon = Tensor::zeros({bg_n, static_cast<size_t>(dst_rest), 3}, device);
                merged_shN = Tensor::cat({fg_canon, bg_canon}, 0);
                shN_layout = SplatData::ShNLayout::Canonical;
            }
        }

        SplatData merged(
            target_sh,
            std::move(means),
            std::move(sh0),
            std::move(merged_shN),
            std::move(scaling),
            std::move(rotation),
            std::move(opacity),
            fg.get_scene_scale(),
            shN_layout);
        merged.set_active_sh_degree(target_sh);

        int exported_sb_lobes = 0;
        if (keep_sb) {
            exported_sb_lobes = fg.get_sb_lobes();
            const size_t sb_cols = static_cast<size_t>(exported_sb_lobes) * SplatData::SB_PARAMS_PER_LOBE;
            Tensor merged_sb = Tensor::zeros({total_n, sb_cols}, device);
            auto bg_sb = merged_sb.slice(0, fg_n, total_n);
            for (int l = 0; l < exported_sb_lobes; ++l) {
                const size_t base = static_cast<size_t>(l * SplatData::SB_PARAMS_PER_LOBE);
                // Match SphericalBeta softplus(-10) == 0 so background splats gain zero specular contribution.
                bg_sb.slice(1, base, base + 3).fill_(-10.0f);
            }
            merged_sb.slice(0, 0, fg_n).copy_from(fg.sb_params_raw());
            merged.set_sb_params(std::move(merged_sb), exported_sb_lobes);
        }

        return PreparedExportSplat{
            .splat = std::move(merged),
            .effective_sh_degree = target_sh,
            .exported_sb_lobes = exported_sb_lobes,
            .merged_background = true,
            .foreground_count = fg_n,
            .background_count = bg_n,
        };
    }

} // namespace lfs::core
