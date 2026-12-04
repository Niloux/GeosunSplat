/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "noise_infill.hpp"

#include "dataset.hpp"
#include "rasterization/gsplat_rasterizer.hpp"

#include "core/logger.hpp"
#include "core/parameters.hpp"
#include "core/splat_data_transform.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <format>
#include <string>
#include <vector>

namespace lfs::training {

    namespace {
        lfs::Error infill_error(std::string message) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Training,
                .user_message = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        constexpr float kSh0 = 0.28209479177387814f;
        // SH0 coefficients of a colour channel at 0 and at 1.
        constexpr float kChannelOff = -0.5f / kSh0, kChannelOn = 0.5f / kSh0;
        // The share of the training before the noise appears.
        constexpr float kStartFraction = 0.3f;
    } // namespace

    lfs::Result<core::SplatData> load_noise_infill(const std::filesystem::path&,
                                                 const std::array<float, 3>&) {
        return infill_error("Noise infill from a mesh requires Mesh2Splat, which is unavailable in this build");
    }

    int noise_infill_start_iteration(const core::param::OptimizationParameters& params) {
        return static_cast<int>(kStartFraction * static_cast<float>(params.iterations));
    }

    void randomize_noise_colors(core::SplatData& model, const std::size_t count) {
        if (count == 0)
            return;
        assert(model.sh0().ndim() == 3 && size_t(model.sh0().size(0)) >= count);
        auto noise = model.sh0().slice(0, 0, count);
        const float off = kChannelOff, on = kChannelOn;
        const auto colors = core::Tensor::from_vector(
            std::vector<float>{on, off, off, off, on, off, off, off, on, off, on, on, on, off, on, on, on, off}, {6, 3}, noise.device());
        const auto picks = core::Tensor::randint({count}, 0, 6, noise.device(), core::DataType::Int32).to(core::DataType::Int64);
        const auto rows = static_cast<int>(count);
        noise.copy_from(colors.index_select(0, picks).reshape({rows, 1, 3}));
    }

    bool noise_infill_step(core::SplatData& model, const core::param::OptimizationParameters& params, const int iter) {
        const auto noise = core::find_noise_infill(model);
        // A later step than the start one when the run was shortened past it.
        if (!noise || (noise->hidden && iter < noise_infill_start_iteration(params)))
            return false;
        randomize_noise_colors(model, noise->count);
        if (!noise->hidden)
            return false;
        model.opacity_raw().slice(0, 0, noise->count).fill_(kShownNoiseOpacity);
        return true;
    }

    core::param::OptimizationParameters with_noise_outside_cap(const core::param::OptimizationParameters& params,
                                                               const core::SplatData* const model) {
        auto capped = params;
        if (model && capped.max_cap > 0)
            capped.max_cap += static_cast<int>(noise_infill_rows(*model));
        return capped;
    }

    RowOverride::RowOverride(core::Tensor& tensor, const std::size_t begin, const std::size_t end, const float value)
        : rows_(tensor.slice(0, begin, end)),
          saved_(rows_.clone()) {
        assert(begin <= end && end <= size_t(tensor.size(0)));
        rows_.fill_(value);
    }

    RowOverride::~RowOverride() {
        rows_.copy_from(saved_);
    }

    void paint_noise_green(core::Tensor& noise_sh0) {
        assert(noise_sh0.ndim() == 3 && noise_sh0.size(1) == 1 && noise_sh0.size(2) == 3);
        const auto count = static_cast<std::size_t>(noise_sh0.size(0));
        std::vector<float> green(count * 3, kChannelOff);
        for (std::size_t i = 0; i < count; ++i)
            green[3 * i + 1] = kChannelOn;
        noise_sh0.copy_from(core::Tensor::from_vector(green, {count, 1, 3}, noise_sh0.device()));
    }

    std::optional<double> surface_see_through(core::SplatData& model, const std::size_t noise_rows, const CameraDataset& cameras,
                                              const bool mip_filter, const std::function<bool()>& keep_going) {
        const auto rows = static_cast<std::size_t>(model.size());
        assert(noise_rows > 0 && noise_rows <= rows);
        auto noise_color = model.sh0().slice(0, 0, noise_rows);
        paint_noise_green(noise_color);
        model.sh0().slice(0, noise_rows, rows).fill_(kChannelOff);
        model.set_active_sh_degree(0);
        auto black = core::Tensor::zeros({3}, model.sh0().device());
        const auto green_sum = [&](core::Camera& camera) {
            const auto image = gsplat_rasterize(camera, model, black, 1.0f, mip_filter, GsplatRenderMode::RGB, true).image;
            assert(image.ndim() == 3 && image.size(0) == 3);
            return double(image.slice(0, 1, 2).sum().item<float>());
        };
        double shown = 0.0, covered = 0.0;
        for (std::size_t i = 0; i < cameras.size(); ++i) {
            if (keep_going && !keep_going())
                return std::nullopt;
            auto& camera = *cameras.get_camera(i);
            shown += green_sum(camera);
            const RowOverride hidden_surface(model.opacity_raw(), noise_rows, rows, kHiddenOpacity);
            covered += green_sum(camera);
        }
        if (covered <= 0.0)
            return std::nullopt;
        return shown / covered;
    }

} // namespace lfs::training
