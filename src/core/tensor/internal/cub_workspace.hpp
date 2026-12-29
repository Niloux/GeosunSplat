/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/cuda_allocation.hpp"
#include "memory_pool.hpp"

#include <cuda_runtime.h>
#include <string>
#include <string_view>
#include <utility>

namespace geosun::splat::core::tensor_ops {

    struct MemoryPoolCudaAllocator {
        [[nodiscard]] void* allocate(const size_t bytes,
                                     const cudaStream_t stream,
                                     const std::string_view label) const {
            CudaMemoryPool::LabelGuard label_guard(label);
            void* ptr = CudaMemoryPool::instance().allocate(bytes, stream);
            LFS_ASSERT_MSG(ptr != nullptr,
                           std::string(label) + " CUDA pool allocation failed");
            return ptr;
        }

        void deallocate(void* ptr, const cudaStream_t stream) const noexcept {
            // pool-liveness-aware (static/TLS destruction after teardown).
            safe_cuda_pool_deallocate(ptr, stream);
        }
    };

    struct TensorCubWorkspaceTraits {
        static constexpr std::string_view allocation_label = "tensor.cub_workspace";
        static constexpr std::string_view diagnostic_scope = "tensor";
    };

    using ScopedDeviceBuffer = UniqueCudaAllocation<MemoryPoolCudaAllocator>;
    using TensorCubWorkspace = CudaCubWorkspace<
        UniqueCudaAllocation<MemoryPoolCudaAllocator>,
        TensorCubWorkspaceTraits>;

    template <typename Operation>
    void run_cub_operation(const std::string_view name,
                           const cudaStream_t stream,
                           Operation&& operation) {
        geosun::splat::core::run_cub_operation<TensorCubWorkspace>(
            name, stream, std::forward<Operation>(operation));
    }

} // namespace geosun::splat::core::tensor_ops
