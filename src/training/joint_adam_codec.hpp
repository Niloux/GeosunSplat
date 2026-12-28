/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

/**
 * @file joint_adam_codec.hpp
 * @brief Joint (u, log_s) Adam moment codec.
 *
 * Per cell stores two linearly-quantized primitives:
 *   u     = m / (sqrt(v) + eps)
 *   log_s = log1p(sqrt(v) / eps)
 * Bounds are float4 (u_min, u_max, log_s_min, log_s_max) per 32-splat warp block.
 * Endpoint-exact; all-zero packed+bounds decode to (m,v)=(0,0).
 *
 * Bit depths: 16-bit non-SH (4 B/cell), 8-bit SH (2 B/cell).
 * Joint is the sole Adam moment codec.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace geosun::splat::training::joint_adam {

    inline constexpr int kBlockSize = 32;
    inline constexpr int kLegacyBlockSizeV3 = 256;
    inline constexpr float kEps = 1e-15f;

    [[nodiscard]] inline bool stochastic_rounding_enabled() noexcept {
        static const bool enabled = [] {
#ifdef _WIN32
            char* raw = nullptr;
            std::size_t len = 0;
            if (_dupenv_s(&raw, &len, "GSPLAT_ADAM_SR") != 0 || raw == nullptr) {
                return true;
            }
            const bool result = (raw[0] != '0');
            std::free(raw);
            return result;
#else
            const char* v = std::getenv("GSPLAT_ADAM_SR");
            return v == nullptr || v[0] != '0';
#endif
        }();
        return enabled;
    }

    // Host mirror of sr_uniform01 in joint_adam_codec.cuh.
    [[nodiscard]] inline float host_sr_uniform01(const std::uint64_t key, const std::uint32_t seed) noexcept {
        std::uint64_t x = key ^ (static_cast<std::uint64_t>(seed) * 0x9e3779b97f4a7c15ull);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebull;
        x ^= x >> 31;
        return static_cast<float>(static_cast<std::uint32_t>(x >> 40)) * 5.9604644775390625e-8f;
    }

    [[nodiscard]] inline std::size_t n_bounds_for_prims(std::size_t n_prims) {
        if (n_prims == 0)
            return 0;
        return (n_prims + static_cast<std::size_t>(kBlockSize) - 1) /
               static_cast<std::size_t>(kBlockSize);
    }

    [[nodiscard]] inline int bytes_per_cell(int bits) {
        return bits == 16 ? 4 : (bits == 8 ? 2 : 0);
    }

    [[nodiscard]] inline std::size_t packed_bytes(std::size_t n_cells, int bits) {
        return n_cells * static_cast<std::size_t>(bytes_per_cell(bits));
    }

    /// Host-side codec (mirrors device math in joint_adam_codec.cuh).
    /// For BITS == 8, s_q == 0 is reserved for exact zero (m=0, v=0) regardless of
    /// block bounds, and s_q in [1..255] linearly spans nonzero [smin, smax]
    /// (254 intervals, ~1.5% relative step even when active and inactive lanes share a warp).
    template <int BITS>
    struct Codec {
        static_assert(BITS == 8 || BITS == 16, "joint Adam codec supports 8 or 16 bits");
        static constexpr int kBits = BITS;
        static constexpr bool kReserveZeroCode = (BITS == 8);
        static constexpr float kQMax = static_cast<float>((1 << BITS) - 1);
        static constexpr float kInvQMax = 1.0f / kQMax;
        static constexpr float kSQMax = kReserveZeroCode ? static_cast<float>((1 << BITS) - 2) : kQMax;
        static constexpr float kInvSQMax = 1.0f / kSQMax;
        static constexpr int kBytesPerCell = (BITS == 16) ? 4 : 2;

        // Host mirror of device fast-path thresholds (log1p/expm1 near 0;
        // std::log/exp for the bulk). Keeps 0↔0 fixed point exact.
        static float forward_sqrt_g2(float sqrt_g2) {
            const float x = std::max(sqrt_g2, 0.0f) * (1.0f / kEps);
            return (x > 0.125f) ? std::log(1.0f + x) : std::log1p(x);
        }
        static float inverse_sqrt_g2(float log_s) {
            const float e1 = (log_s > 0.118f) ? (std::exp(log_s) - 1.0f) : std::expm1(log_s);
            return kEps * e1;
        }

        /// (m, v) -> (u, log_s)
        static void g1g2_to_us(float g1, float g2, float& u, float& log_s) {
            const float sqrt_g2 = std::sqrt(std::max(g2, 0.0f));
            u = g1 / (sqrt_g2 + kEps);
            log_s = forward_sqrt_g2(sqrt_g2);
        }

        static void us_to_g1g2(float u, float log_s, float& g1, float& g2) {
            if (log_s <= 0.0f) {
                g1 = 0.0f;
                g2 = 0.0f;
                return;
            }
            const float sqrt_g2 = inverse_sqrt_g2(log_s);
            g2 = sqrt_g2 * sqrt_g2;
            // Mixed-sign block bounds need not quantize u=0 exactly. With no
            // variance, discard that residue before Adam amplifies it by 1/eps.
            g1 = (g2 == 0.0f) ? 0.0f : u * (sqrt_g2 + kEps);
        }

        /// Decode (u, log_s) from packed cell `idx` with bounds mm = (umin,umax,smin,smax).
        static void decode_us(const std::uint8_t* packed, std::size_t idx,
                              float umin, float umax, float smin, float smax,
                              float& u, float& log_s) {
            if constexpr (BITS == 16) {
                const auto* p = reinterpret_cast<const std::uint16_t*>(packed);
                const float u_q = static_cast<float>(p[idx * 2 + 0]);
                const float s_q = static_cast<float>(p[idx * 2 + 1]);
                u = umin + (umax - umin) * (u_q * kInvQMax);
                log_s = smin + (smax - smin) * (s_q * kInvSQMax);
            } else {
                const std::uint8_t u_qb = packed[idx * 2 + 0];
                const std::uint8_t s_qb = packed[idx * 2 + 1];
                if (s_qb == 0u) {
                    u = 0.0f;
                    log_s = 0.0f;
                    return;
                }
                u = umin + (umax - umin) * (static_cast<float>(u_qb) * kInvQMax);
                log_s = smin + (smax - smin) * (static_cast<float>(s_qb - 1u) * kInvSQMax);
            }
        }

        static void decode_g1g2(const std::uint8_t* packed, std::size_t idx,
                                float umin, float umax, float smin, float smax,
                                float& g1, float& g2) {
            float u = 0.0f, log_s = 0.0f;
            decode_us(packed, idx, umin, umax, smin, smax, u, log_s);
            us_to_g1g2(u, log_s, g1, g2);
        }

        /// Host encode mirrors the device fast path: inverse-range multiplication, not per-cell division.
        static void encode_us(std::uint8_t* packed, std::size_t idx,
                              float u_val, float log_s_val,
                              float umin, float umax, float smin, float smax) {
            if constexpr (kReserveZeroCode) {
                if (!(log_s_val > 0.0f)) {
                    packed[idx * 2 + 0] = 0u;
                    packed[idx * 2 + 1] = 0u;
                    return;
                }
            }
            const float inv_u = 1.0f / std::max(umax - umin, kEps);
            const float inv_s = 1.0f / std::max(smax - smin, kEps);
            const float u_qf = std::min(std::max(std::round(kQMax * (u_val - umin) * inv_u), 0.0f), kQMax);
            const float s_qf = std::min(std::max(std::round(kSQMax * (log_s_val - smin) * inv_s), 0.0f), kSQMax);
            if constexpr (BITS == 16) {
                auto* p = reinterpret_cast<std::uint16_t*>(packed);
                p[idx * 2 + 0] = static_cast<std::uint16_t>(u_qf);
                p[idx * 2 + 1] = static_cast<std::uint16_t>(s_qf);
            } else {
                packed[idx * 2 + 0] = static_cast<std::uint8_t>(u_qf);
                packed[idx * 2 + 1] = static_cast<std::uint8_t>(1u + static_cast<std::uint32_t>(s_qf));
            }
        }

        static void encode_us_sr(std::uint8_t* packed, std::size_t idx,
                                 float u_val, float log_s_val,
                                 float umin, float umax, float smin, float smax,
                                 std::uint32_t seed) {
            if (seed == 0u) {
                encode_us(packed, idx, u_val, log_s_val, umin, umax, smin, smax);
                return;
            }
            if constexpr (kReserveZeroCode) {
                if (!(log_s_val > 0.0f)) {
                    packed[idx * 2 + 0] = 0u;
                    packed[idx * 2 + 1] = 0u;
                    return;
                }
            }
            const float inv_u = 1.0f / std::max(umax - umin, kEps);
            const float inv_s = 1.0f / std::max(smax - smin, kEps);
            const float nu = kQMax * (u_val - umin) * inv_u;
            const float ns = kSQMax * (log_s_val - smin) * inv_s;
            auto q_sr = [](const float nval, const float r, const float qmax) -> float {
                if (nval <= 0.0f)
                    return 0.0f;
                if (nval >= qmax)
                    return qmax;
                return std::min(std::floor(nval + r), qmax);
            };
            const float ru = host_sr_uniform01(static_cast<std::uint64_t>(idx) * 2ull, seed);
            const float rs = host_sr_uniform01(static_cast<std::uint64_t>(idx) * 2ull + 1ull, seed);
            const float u_qf = q_sr(nu, ru, kQMax);
            const float s_qf = q_sr(ns, rs, kSQMax);
            if constexpr (BITS == 16) {
                auto* p = reinterpret_cast<std::uint16_t*>(packed);
                p[idx * 2 + 0] = static_cast<std::uint16_t>(u_qf);
                p[idx * 2 + 1] = static_cast<std::uint16_t>(s_qf);
            } else {
                packed[idx * 2 + 0] = static_cast<std::uint8_t>(u_qf);
                packed[idx * 2 + 1] = static_cast<std::uint8_t>(1u + static_cast<std::uint32_t>(s_qf));
            }
        }

        static void encode_g1g2(std::uint8_t* packed, std::size_t idx,
                                float g1, float g2,
                                float umin, float umax, float smin, float smax) {
            float u = 0.0f, log_s = 0.0f;
            g1g2_to_us(g1, g2, u, log_s);
            encode_us(packed, idx, u, log_s, umin, umax, smin, smax);
        }

        /// Reduce bounds over `n` (g1,g2) pairs; writes float4-style out[4].
        /// For BITS == 8, zero-variance cells (log_s <= 0) are excluded so they
        /// never widen [smin, smax] or [umin, umax].
        static void reduce_bounds(const float* g1, const float* g2, std::size_t n,
                                  float out[4]) {
            if (n == 0) {
                out[0] = out[1] = out[2] = out[3] = 0.0f;
                return;
            }
            float umin = 1e30f, umax = -1e30f, smin = 1e30f, smax = -1e30f;
            for (std::size_t i = 0; i < n; ++i) {
                float u = 0.0f, log_s = 0.0f;
                g1g2_to_us(g1[i], g2[i], u, log_s);
                if constexpr (kReserveZeroCode) {
                    if (!(log_s > 0.0f)) {
                        continue;
                    }
                }
                umin = std::min(umin, u);
                umax = std::max(umax, u);
                smin = std::min(smin, log_s);
                smax = std::max(smax, log_s);
            }
            if (umin > umax) {
                out[0] = out[1] = out[2] = out[3] = 0.0f;
            } else {
                out[0] = umin;
                out[1] = umax;
                out[2] = smin;
                out[3] = smax;
            }
        }
    };

    using Codec16 = Codec<16>;
    using Codec8 = Codec<8>;

    /// Hand-computed optimizer B/splat for SH3 joint codec (large-N limit, no pad waste):
    /// non-SH 14 cells × 4 B = 56; SH 48 swizzled cells × 2 B = 96; bounds ≪ 1 → ~152.
    /// (Unpadded K×3=45 SH cells would be ~146.)
    inline constexpr std::size_t kOptimBpsJointSh3 = 152;
    /// Legacy uint8 + per-primitive scales.
    inline constexpr std::size_t kOptimBpsLegacySh3 = 172;

} // namespace geosun::splat::training::joint_adam

namespace geosun::splat::training::sb_shrank {

    // Spherical Beta SHrank codec (4 B/lobe = 8 B/splat for 2 lobes, zero per-block bounds):
    // Drops first moment (m=0) and stores 2 grouped scalar second moments per lobe:
    //   group 0: v_rgb  (mean g^2 over RGB 3ch)
    //   group 1: v_geom (mean g^2 over theta/phi/beta 3ch)
    // Each scalar is stored as a uint16 linear quantization of log2(v) in [-110, +20]
    // (0 = exact v=0; [1..65535] gives ~0.07% relative sqrt(v) precision over 39 orders of magnitude,
    // with sqrt(v_min) ~= 2.77e-17 << eps=1e-15 so small off-axis SB gradients never stall in a deadband).
    // Because m=0 increases stochastic step variance relative to Adam (beta1=0.9), AdamOptimizer
    // scales the SHrank step LR by kStepLrScale while retaining full color/chroma decay strength.
    inline constexpr int kCodecBits = 2;
    inline constexpr int kGroupsPerLobe = 2;
    inline constexpr int kBytesPerLobe = kGroupsPerLobe * static_cast<int>(sizeof(std::uint16_t));
    inline constexpr float kLog2Min = -110.0f;
    inline constexpr float kLog2Max = 20.0f;
    inline constexpr float kLog2Span = kLog2Max - kLog2Min;
    inline constexpr float kQMax = 65534.0f;
    inline constexpr float kStep = kLog2Span / kQMax;
    inline constexpr float kInvStep = kQMax / kLog2Span;
    inline constexpr float kMaxStepUnit = 2.5f;
    inline constexpr float kStepLrScale = 0.75f;

    [[nodiscard]] inline float decode_log2(const std::uint16_t code) noexcept {
        if (code == 0u) {
            return -std::numeric_limits<float>::infinity();
        }
        return kLog2Min + static_cast<float>(code - 1u) * kStep;
    }

    [[nodiscard]] inline float decode_v(const std::uint16_t code) noexcept {
        if (code == 0u) {
            return 0.0f;
        }
        return std::exp2(decode_log2(code));
    }

    [[nodiscard]] inline std::uint16_t encode_log2(
        const float log2_v,
        const std::uint32_t sr_seed = 0u,
        const std::uint64_t cell_id = 0ull) noexcept {
        if (std::isnan(log2_v) || log2_v < kLog2Min) {
            return 0u;
        }
        if (log2_v >= kLog2Max) {
            return static_cast<std::uint16_t>(65535u);
        }
        const float qf = (log2_v - kLog2Min) * kInvStep;
        const float r = (sr_seed != 0u)
                            ? geosun::splat::training::joint_adam::host_sr_uniform01(cell_id, sr_seed)
                            : 0.5f;
        const auto q = static_cast<std::uint32_t>(std::min(std::max(std::floor(qf + r), 0.0f), kQMax));
        return static_cast<std::uint16_t>(1u + q);
    }

    [[nodiscard]] inline std::uint16_t encode_v(
        const float v,
        const std::uint32_t sr_seed = 0u,
        const std::uint64_t cell_id = 0ull) noexcept {
        if (std::isnan(v) || !(v > 0.0f)) {
            return 0u;
        }
        if (std::isinf(v)) {
            return static_cast<std::uint16_t>(65535u);
        }
        return encode_log2(std::log2(v), sr_seed, cell_id);
    }

} // namespace geosun::splat::training::sb_shrank
