/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_device.hpp"

#include "core/environment.hpp"
#include "core/logger.hpp"

#include <atomic>
#include <charconv>
#include <format>
#include <string_view>

namespace geosun::splat::core {

    namespace {

        std::atomic<int> g_active_cuda_device{0};
        std::atomic<bool> g_device_selected{false};

        [[nodiscard]] geosun::splat::Result<std::optional<int>> resolve_env_gpu_device() {
            for (const char* var_name : {"GEOSUN_GPU_DEVICE", "GSPLAT_GPU_DEVICE"}) {
                const auto val = environment::value(var_name);
                if (!val || val->empty()) {
                    continue;
                }
                int parsed = -1;
                const char* begin = val->data();
                const char* end = begin + val->size();
                const auto [ptr, ec] = std::from_chars(begin, end, parsed);
                if (ec != std::errc{} || ptr != end || parsed < 0) {
                    return geosun::splat::make_error(geosun::splat::ErrorInit{
                        .code = geosun::splat::ErrorCode::InvalidArgument,
                        .domain = geosun::splat::ErrorDomain::CUDA,
                        .user_message = std::format(
                            "Invalid GPU device index '{}' in environment variable {}",
                            *val, var_name),
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    });
                }
                return std::optional<int>{parsed};
            }
            return std::optional<int>{std::nullopt};
        }

    } // namespace

    int active_cuda_device() noexcept {
        if (g_device_selected.load(std::memory_order_acquire)) {
            return g_active_cuda_device.load(std::memory_order_relaxed);
        }
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
            (void)cudaGetLastError();
            return 0;
        }
        return dev;
    }

    cudaError_t bind_active_cuda_device() noexcept {
        return cudaSetDevice(active_cuda_device());
    }

    geosun::splat::Result<CudaDeviceSelection> select_cuda_device(
        const std::optional<int> requested_device,
        const int min_sm) {
        int device_count = 0;
        if (const cudaError_t err = cudaGetDeviceCount(&device_count);
            err != cudaSuccess || device_count <= 0) {
            return geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::FailedPrecondition,
                .domain = geosun::splat::ErrorDomain::CUDA,
                .user_message = std::format(
                    "No usable NVIDIA GPU found ({})",
                    err == cudaSuccess ? "0 CUDA devices" : cudaGetErrorString(err)),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        std::optional<int> target = requested_device;
        if (!target.has_value()) {
            auto env_res = resolve_env_gpu_device();
            if (!env_res) {
                return env_res.error();
            }
            target = *env_res;
        }

        auto query_prop = [](const int dev, cudaDeviceProp& prop) -> cudaError_t {
            return cudaGetDeviceProperties(&prop, dev);
        };

        int chosen_dev = -1;
        cudaDeviceProp chosen_prop{};
        if (target.has_value()) {
            if (*target < 0 || *target >= device_count) {
                return geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::InvalidArgument,
                    .domain = geosun::splat::ErrorDomain::CUDA,
                    .user_message = std::format(
                        "Requested GPU device index {} is out of range (available: 0..{})",
                        *target, device_count - 1),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
            if (const cudaError_t err = query_prop(*target, chosen_prop); err != cudaSuccess) {
                return geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::FailedPrecondition,
                    .domain = geosun::splat::ErrorDomain::CUDA,
                    .user_message = std::format(
                        "Failed to inspect CUDA device {} ({})",
                        *target, cudaGetErrorString(err)),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
            const int sm = chosen_prop.major * 10 + chosen_prop.minor;
            if (min_sm > 0 && sm < min_sm) {
                return geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::FailedPrecondition,
                    .domain = geosun::splat::ErrorDomain::CUDA,
                    .user_message = std::format(
                        "GPU {} ({}) has compute capability {}.{}, below the {}.{} this build requires",
                        *target, chosen_prop.name, chosen_prop.major, chosen_prop.minor,
                        min_sm / 10, min_sm % 10),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
            chosen_dev = *target;
        } else {
            int best_any_dev = -1;
            cudaDeviceProp best_any_prop{};
            for (int dev = 0; dev < device_count; ++dev) {
                cudaDeviceProp prop{};
                if (query_prop(dev, prop) != cudaSuccess) {
                    (void)cudaGetLastError();
                    continue;
                }
                const int sm = prop.major * 10 + prop.minor;
                auto better_than = [&](const int rhs_dev, const cudaDeviceProp& rhs) {
                    if (rhs_dev < 0)
                        return true;
                    if (prop.totalGlobalMem != rhs.totalGlobalMem)
                        return prop.totalGlobalMem > rhs.totalGlobalMem;
                    const int rhs_sm = rhs.major * 10 + rhs.minor;
                    if (sm != rhs_sm)
                        return sm > rhs_sm;
                    return dev < rhs_dev;
                };
                if (better_than(best_any_dev, best_any_prop)) {
                    best_any_dev = dev;
                    best_any_prop = prop;
                }
                if ((min_sm <= 0 || sm >= min_sm) && better_than(chosen_dev, chosen_prop)) {
                    chosen_dev = dev;
                    chosen_prop = prop;
                }
            }
            if (chosen_dev < 0) {
                if (best_any_dev >= 0) {
                    return geosun::splat::make_error(geosun::splat::ErrorInit{
                        .code = geosun::splat::ErrorCode::FailedPrecondition,
                        .domain = geosun::splat::ErrorDomain::CUDA,
                        .user_message = std::format(
                            "Best available GPU {} ({}) has compute capability {}.{}, below the {}.{} this build requires",
                            best_any_dev, best_any_prop.name, best_any_prop.major, best_any_prop.minor,
                            min_sm / 10, min_sm % 10),
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    });
                }
                return geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::FailedPrecondition,
                    .domain = geosun::splat::ErrorDomain::CUDA,
                    .user_message = "No usable NVIDIA GPU properties could be queried",
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
        }

        if (const cudaError_t err = cudaSetDevice(chosen_dev); err != cudaSuccess) {
            return geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::FailedPrecondition,
                .domain = geosun::splat::ErrorDomain::CUDA,
                .user_message = std::format(
                    "cudaSetDevice({}) failed ({})", chosen_dev, cudaGetErrorString(err)),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        g_active_cuda_device.store(chosen_dev, std::memory_order_release);
        g_device_selected.store(true, std::memory_order_release);

        CudaDeviceSelection out;
        out.device_id = chosen_dev;
        out.device_name = chosen_prop.name;
        out.total_mem_bytes = chosen_prop.totalGlobalMem;
        out.sm_major = chosen_prop.major;
        out.sm_minor = chosen_prop.minor;
        out.device_count = device_count;
        return out;
    }

} // namespace geosun::splat::core
