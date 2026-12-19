/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "training/morton_reorder.hpp"

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/logger.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "kernels/morton_reorder_kernels.hpp"
#include "training/idle_arena_scratch.hpp"
#include "training/joint_adam_codec.hpp"
#include "training/live_model_mutation_guard.hpp"
#include "optimizer/adam_optimizer.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>

namespace geosun::splat::training::morton {
    namespace {
        using core::BoundaryMode;
        using core::DataType;
        using core::Device;
        using core::Tensor;
        using core::TensorShape;

        // Morton runs between training frames, so its SH destinations borrow the
        // idle rasterizer arena: whole when they fit, otherwise in groups sized to
        // what is committed. The borrow ends after the reorder's device barrier.
        constexpr std::size_t MIN_MORTON_ARENA_BYTES = 16ull << 20;

        // Borrowed scratch must hold at least one row copy or sort workspace.

        // The start of the borrow viewed with `like`'s shape and dtype, or an
        // empty tensor when the borrow is smaller. A permute through it ends
        // on the scratch stream before the next one reuses the borrow.
        [[nodiscard]] Tensor borrowed_like(const IdleArenaScratch& scratch, const Tensor& like,
                                           cudaStream_t stream) {
            if (!like.is_contiguous() || scratch.data() == nullptr || scratch.capacity() < like.bytes()) {
                return {};
            }
            return Tensor(scratch.data(), like.shape(), like.device(), like.dtype(), stream);
        }

        // Bump allocator over block-bound buffers taken before the reorder
        // starts, so re-encoding needs no VRAM once rows move. Each buffer
        // starts on a float4 boundary: the q16 SH bounds are two floats per
        // block, and an odd block count would misalign the Adam bounds after them.
        class BoundsScratch {
        public:
            BoundsScratch() = default;
            explicit BoundsScratch(Tensor storage) : storage_(std::move(storage)) {}

            [[nodiscard]] Tensor take(TensorShape shape, cudaStream_t stream) {
                constexpr std::size_t FLOAT4 = 4;
                used_ = (used_ + FLOAT4 - 1) / FLOAT4 * FLOAT4;
                const std::size_t floats = shape.elements();
                if (!storage_.is_valid() || used_ + floats > storage_.numel()) {
                    Tensor own = Tensor::empty_exact(std::move(shape), DataType::Float32);
                    own.set_stream(stream);
                    return own;
                }
                Tensor view(storage_.ptr<float>() + used_, std::move(shape), Device::CUDA, DataType::Float32, stream);
                used_ += floats;
                return view;
            }

        private:
            Tensor storage_;
            std::size_t used_ = 0;
        };

        // Gathers `live` along `dim` into the scratch on the scratch stream, then
        // copies it back on the tensor's stream. The scratch stream waits for that
        // copy, so the next gather cannot overwrite the borrow while it is read.
        void permute_through_scratch(Tensor& live, const int dim, const Tensor& perm,
                                     const IdleArenaScratch& scratch, cudaStream_t stream) {
            Tensor staged = borrowed_like(scratch, live, stream);
            LFS_ASSERT_MSG(staged.is_valid(), "Morton reorder scratch does not cover a row tensor");
            live.index_select_into(staged, dim, perm, BoundaryMode::Assert);
            live.copy_from(staged);
            geosun::splat::core::waitForCUDAStream(stream, live.stream());
        }

        // Gathers the first perm.numel() rows into the scratch and copies them
        // back in place, keeping any tail. In place also keeps the exportable
        // allocator's fixed per-name region views pointing at the rows.
        void permute_rows_in_place(Tensor& tensor, const Tensor& perm, const IdleArenaScratch& scratch,
                                   cudaStream_t stream) {
            const std::size_t n = perm.numel();
            if (!tensor.is_valid() || tensor.numel() == 0 || n == 0 || tensor.ndim() == 0 ||
                tensor.size(0) < n) {
                return;
            }
            Tensor live = tensor.size(0) == n ? tensor : tensor.slice(0, 0, n);
            permute_through_scratch(live, 0, perm, scratch, stream);
        }

        void permute_shN_impl(core::SplatData& splat, const Tensor& perm, cudaStream_t stream,
                              const IdleArenaScratch& scratch) {
            auto& shN = splat.shN();
            const std::size_t n = static_cast<std::size_t>(splat.size());
            if (!shN.is_valid() || shN.numel() == 0 || splat.max_sh_coeffs_rest() == 0 || n == 0 ||
                !perm.is_valid() || perm.numel() != n) {
                return;
            }
            LiveModelMutationGuard mutation_guard("permute_shN");
            Tensor perm32 = perm.dtype() == DataType::Int32 ? perm : perm.to(DataType::Int32);
            permute_rows_in_place(shN, perm32, scratch, stream);
        }
    } // namespace

    void permute_shN(core::SplatData& splat, const geosun::splat::core::Tensor& perm, cudaStream_t stream) {
        if (stream == nullptr) {
            stream = core::getCurrentCUDAStream();
        }
        permute_shN_impl(splat, perm, stream, IdleArenaScratch(0, 0, stream));
    }

    namespace {

        void permute_optimizer(AdamOptimizer& optimizer, const Tensor& perm, const Tensor& perm32,
                               cudaStream_t stream, const IdleArenaScratch& borrow, BoundsScratch& bounds_scratch) {
            const std::size_t n = perm.numel();
            if (n == 0) {
                return;
            }

            if (optimizer.frozen_mask().is_valid() && optimizer.frozen_mask().numel() >= n) {
                Tensor frozen = optimizer.frozen_mask();
                permute_rows_in_place(frozen, perm32, borrow, stream);
                optimizer.set_frozen_mask(std::move(frozen));
            }
            if (optimizer.crop_damping_mask().is_valid() &&
                optimizer.crop_damping_mask().numel() >= n) {
                Tensor crop = optimizer.crop_damping_mask();
                permute_rows_in_place(crop, perm32, borrow, stream);
                optimizer.set_crop_damping_mask(std::move(crop));
            }

            for (const auto type : AdamOptimizer::all_param_types()) {
                auto* state = optimizer.get_state_mutable(type);
                if (state == nullptr) {
                    continue;
                }
                if (state->grad.is_valid() && state->grad.numel() > 0 &&
                    state->grad.ndim() > 0 && state->grad.size(0) == n) {
                    permute_rows_in_place(state->grad, perm32, borrow, stream);
                }
                if (!state->is_joint() || !state->exp_avg.is_valid() ||
                    !state->joint_bounds.is_valid()) {
                    continue;
                }
                geosun::splat::core::waitForCUDAStream(stream, state->exp_avg.stream());
                geosun::splat::core::waitForCUDAStream(stream, state->joint_bounds.stream());
                geosun::splat::core::waitForCUDAStream(stream, perm.stream());

                const int bpc = joint_adam::bytes_per_cell(state->joint_bits);
                if (bpc <= 0 || state->exp_avg.ndim() != 2) {
                    continue;
                }
                const int n_attr = static_cast<int>(state->exp_avg.size(1)) / bpc;
                if (n_attr <= 0 || state->exp_avg.size(0) != n) {
                    continue;
                }
                Tensor dest_packed = borrowed_like(borrow, state->exp_avg, stream);
                LFS_ASSERT_MSG(dest_packed.is_valid(), "Morton reorder scratch does not cover Adam moments");
                dest_packed.zero_();
                const std::size_t nb = joint_adam::n_bounds_for_prims(n);
                Tensor dest_bounds = bounds_scratch.take({nb, std::size_t{4}}, stream);
                dest_bounds.zero_();
                kernels::launch_joint_permute_contiguous(
                    state->exp_avg.ptr<std::uint8_t>(),
                    state->joint_bounds.ptr<float>(),
                    dest_packed.ptr<std::uint8_t>(),
                    dest_bounds.ptr<float>(),
                    perm.ptr<std::int64_t>(),
                    static_cast<int>(n),
                    n_attr,
                    state->joint_bits,
                    stream);
                state->exp_avg.copy_from(dest_packed);
                state->joint_bounds.copy_from(dest_bounds);
                // The next borrow waits for this copy-back.
                geosun::splat::core::waitForCUDAStream(stream, state->exp_avg.stream());
            }
        }
    } // namespace

    namespace {
        [[nodiscard]] std::size_t morton_scratch_bytes(const core::SplatData& splat) {
            if (splat.max_sh_coeffs_rest() > 0 && splat.shN().is_valid()) {
                return splat.shN().bytes();
            }
            return 0;
        }

        [[nodiscard]] std::size_t morton_required_scratch_bytes(const core::SplatData& splat,
                                                                const std::size_t row_bytes) {
            const auto n = static_cast<std::size_t>(splat.size());
            std::size_t bytes = std::max(row_bytes, kernels::morton_permutation_scratch_bytes(n));
            if (splat.max_sh_coeffs_rest() > 0 && splat.shN().is_valid() && splat.shN().numel() > 0) {
                bytes = std::max(bytes, splat.shN().bytes());
            }
            return bytes;
        }

        // Applies `visit(tensor, through_borrow)` to every row tensor the
        // reorder copies whole, mirroring the permute calls below.
        template <typename Visit>
        void for_each_permuted_rows(core::SplatData& splat, const AdamOptimizer* optimizer, Visit&& visit) {
            for (const Tensor* param : {&splat.means(), &splat.sh0(), &splat.scaling_raw(),
                                        &splat.rotation_raw(), &splat.opacity_raw(), &splat.sb_params()}) {
                visit(*param, true);
            }
            visit(splat._densification_info, false);
            visit(splat._max_screen_share, false);
            if (splat.has_deleted_mask()) {
                visit(splat.deleted(), false);
            }
            if (optimizer == nullptr) {
                return;
            }
            visit(optimizer->frozen_mask(), false);
            visit(optimizer->crop_damping_mask(), false);
            for (const auto type : AdamOptimizer::all_param_types()) {
                const auto* state = optimizer->get_state(type);
                if (state == nullptr) {
                    continue;
                }
                visit(state->grad, false);
                if (state->is_joint()) {
                    visit(state->exp_avg, true);
                }
            }
        }

        // Scratch every row copy fits in, or nullopt when a row tensor cannot
        // be permuted in place through it.
        [[nodiscard]] std::optional<std::size_t> row_scratch_bytes(core::SplatData& splat,
                                                                   const AdamOptimizer* optimizer,
                                                                   const RowSource& extra_rows) {
            std::size_t bytes = 0;
            bool in_place = true;
            const auto measure = [&](const Tensor& rows) {
                if (rows.is_valid() && rows.numel() > 0) {
                    in_place = in_place && rows.is_contiguous();
                    bytes = std::max(bytes, rows.bytes());
                }
            };
            for_each_permuted_rows(splat, optimizer, [&](const Tensor& rows, bool) { measure(rows); });
            if (extra_rows) {
                extra_rows([&](Tensor& rows) { measure(rows); });
            }
            if (!in_place) {
                return std::nullopt;
            }
            return bytes;
        }

        // Dim 0 is the primitive axis unless the tensor is [C, N] with C != N
        // (densification_info). Tensors longer than N on dim 0 keep their tail.
        void permute_row_tensor(Tensor& tensor, const Tensor& perm32, const IdleArenaScratch& scratch,
                                cudaStream_t stream) {
            const std::size_t n = perm32.numel();
            if (!tensor.is_valid() || tensor.numel() == 0 || n == 0) {
                return;
            }
            if (tensor.ndim() == 2 && tensor.size(1) == n && tensor.size(0) != n) {
                permute_through_scratch(tensor, 1, perm32, scratch, stream);
                return;
            }
            permute_rows_in_place(tensor, perm32, scratch, stream);
        }
    } // namespace

    ReorderResult apply_morton_reorder(
        core::SplatData& splat,
        AdamOptimizer* optimizer,
        cudaStream_t stream,
        const RowSource& extra_rows) {
        ReorderResult result;
        if (splat.has_frozen_ranges()) {
            LOG_DEBUG("Skipping Morton reorder: {} frozen-range span(s) are active",
                      splat.frozen_ranges().size());
            return result;
        }
        const auto n = static_cast<std::size_t>(splat.size());
        if (n == 0 || !splat.means().is_valid()) {
            return result;
        }

        LiveModelMutationGuard mutation_guard("morton_reorder");
        if (stream == nullptr) {
            stream = core::getCurrentCUDAStream();
        }
        splat.means().sync_to_stream(stream);

        if (optimizer != nullptr) {
            optimizer->flush_lazy_steps();
        }
        const auto row_bytes = row_scratch_bytes(splat, optimizer, extra_rows);
        if (!row_bytes) {
            LOG_DEBUG("Skipping Morton reorder: a row tensor is not contiguous");
            return result;
        }
        // Sort buffers and row copies live in the idle rasterizer arena when
        // it is committed, so the reorder fits beside a model at the VRAM limit.
        // Borrow up to the single-pass SH size when the arena is already large
        // enough, but only require the grouped-SH minimum before falling back
        // to a private pool allocation.
        const std::size_t required_scratch_bytes =
            morton_required_scratch_bytes(splat, *row_bytes);
        const std::size_t wanted_scratch_bytes =
            std::max(morton_scratch_bytes(splat), required_scratch_bytes);
        IdleArenaScratch scratch(wanted_scratch_bytes,
                                 std::min(required_scratch_bytes, MIN_MORTON_ARENA_BYTES), stream);

        // Everything the reorder needs is taken before the first row moves: one
        // that ran out of VRAM halfway would leave the model and its optimizer
        // state in different orders. It only improves memory locality, so it is
        // skipped instead.
        Tensor perm32;
        BoundsScratch bounds;
        try {
            result.permutation = kernels::launch_morton_permutation(splat.means(), stream, scratch.data(),
                                                                    scratch.capacity());
            if (!result.permutation.is_valid() || result.permutation.numel() != n) {
                LOG_ERROR("Morton reorder failed to produce a permutation of length {}", n);
                result.permutation = {};
                return result;
            }
            perm32 = result.permutation.to(DataType::Int32);
            const std::size_t blocks = joint_adam::n_bounds_for_prims(n);
            bounds = BoundsScratch(Tensor::empty_exact(
                {blocks * 4 * (AdamOptimizer::all_param_types().size() + 1)}, DataType::Float32));
            // A device barrier, not a stream one: the last step's fused Adam reads
            // the screen-share rows through a raw pointer on its own stream.
            LFS_CUDA_CHECK_MSG(cudaDeviceSynchronize(), "morton permutation");
            if (!scratch.cover(required_scratch_bytes)) {
                LOG_INFO("Skipping Morton reorder at {} Gaussians: its {} MiB scratch does not fit in VRAM",
                         n, required_scratch_bytes >> 20);
                result.permutation = {};
                return result;
            }
        } catch (const core::MemoryAllocationError& e) {
            LOG_INFO("Skipping Morton reorder at {} Gaussians: {}", n, e.what());
            result.permutation = {};
            return result;
        }

        permute_rows_in_place(splat.means(), perm32, scratch, stream);
        permute_rows_in_place(splat.sh0(), perm32, scratch, stream);
        permute_rows_in_place(splat.scaling_raw(), perm32, scratch, stream);
        permute_rows_in_place(splat.rotation_raw(), perm32, scratch, stream);
        permute_rows_in_place(splat.opacity_raw(), perm32, scratch, stream);
        if (splat.has_spherical_beta()) {
            permute_rows_in_place(splat.sb_params(), perm32, scratch, stream);
        }
        permute_shN_impl(splat, result.permutation, stream, scratch);

        if (splat._densification_info.is_valid() && splat._densification_info.numel() > 0) {
            permute_row_tensor(splat._densification_info, perm32, scratch, stream);
        }
        if (splat._max_screen_share.is_valid() && splat._max_screen_share.numel() > 0) {
            permute_row_tensor(splat._max_screen_share, perm32, scratch, stream);
            if (optimizer != nullptr) {
                optimizer->refresh_screen_share_buffer();
            }
        }
        if (splat.has_deleted_mask()) {
            permute_row_tensor(splat.deleted(), perm32, scratch, stream);
            splat.notify_deleted_mask_changed();
        }

        if (optimizer != nullptr) {
            permute_optimizer(*optimizer, result.permutation, perm32, stream, scratch, bounds);
        }
        if (extra_rows) {
            extra_rows([&](Tensor& rows) { permute_row_tensor(rows, perm32, scratch, stream); });
        }

        splat.note_param_layout_changed();
        LFS_CUDA_CHECK_MSG(cudaDeviceSynchronize(), "morton reorder device barrier");
        // Morton's temporary permutation buffers normally return to the CUDA
        // pool immediately. Keep the VRAM hygiene trim when that leaves a
        // substantial reserved/unused tail, but avoid paying a device-wide
        // sync for small tails on every reorder.
        constexpr std::size_t MORTON_TRIM_UNUSED_THRESHOLD = 64ULL << 20;
        geosun::splat::core::Tensor::trim_memory_pool_if_reserved_unused_exceeds(
            MORTON_TRIM_UNUSED_THRESHOLD);
        result.applied = true;
        return result;
    }

} // namespace geosun::splat::training::morton
