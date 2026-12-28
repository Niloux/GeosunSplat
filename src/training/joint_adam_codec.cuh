/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

/**
 * Device-side joint (u, log_s) Adam codec.
 * Mirrors host math in joint_adam_codec.hpp.
 */

#include <cstdint>
#include <cuda_runtime.h>
#include <type_traits>

namespace geosun::splat::training::joint_adam {

    constexpr int kBlockSizeDevice = 32;
    constexpr float kEpsDevice = 1e-15f;

    // Stateless 64-bit SplitMix64-based hash returning uniform float in [0, 1).
    __device__ __forceinline__ float sr_uniform01(const uint64_t key, const uint32_t seed) {
        uint64_t x = key ^ (static_cast<uint64_t>(seed) * 0x9e3779b97f4a7c15ull);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebull;
        x ^= x >> 31;
        return static_cast<float>(static_cast<uint32_t>(x >> 40)) * 5.9604644775390625e-8f;
    }

    template <int BITS>
    struct DeviceCodec {
        static_assert(BITS == 8 || BITS == 16, "joint Adam codec supports 8 or 16 bits");
        static constexpr int kBits = BITS;
        static constexpr bool kReserveZeroCode = (BITS == 8);
        static constexpr float kQMax = static_cast<float>((1 << BITS) - 1);
        static constexpr float kInvQMax = 1.0f / kQMax;
        static constexpr float kSQMax = kReserveZeroCode ? static_cast<float>((1 << BITS) - 2) : kQMax;
        static constexpr float kInvSQMax = 1.0f / kSQMax;
        static constexpr int kBytesPerCell = (BITS == 16) ? 4 : 2;
        using CellWord = std::conditional_t<BITS == 16, uint32_t, uint16_t>;

        struct DecodeScale {
            float umin;
            float u_scale;
            float smin;
            float s_scale;
        };

        __device__ static __forceinline__ DecodeScale make_decode_scale(const float4 mm) {
            return {mm.x, (mm.y - mm.x) * kInvQMax, mm.z, (mm.w - mm.z) * kInvSQMax};
        }

        // Guarded fast transcode: __logf/__expf for the bulk of the range;
        // 5-term Horner polynomials near zero (< 1e-6 error, 0<->0 bit-exact)
        // to avoid log1pf/expm1f register pressure inside fused backward kernels.
        __device__ static __forceinline__ float forward_sqrt_g2(const float sqrt_g2) {
            const float x = fmaxf(sqrt_g2, 0.0f) * (1.0f / kEpsDevice);
            if (x > 0.125f)
                return __logf(1.0f + x);
            return x * (1.0f - x * (0.5f - x * (0.333333343f - x * (0.25f - 0.2f * x))));
        }
        __device__ static __forceinline__ float inverse_sqrt_g2(const float log_s) {
            float e1;
            if (log_s > 0.118f) {
                e1 = __expf(log_s) - 1.0f;
            } else {
                e1 = log_s * (1.0f + log_s * (0.5f + log_s * (0.166666672f + log_s * (0.041666668f + 0.008333334f * log_s))));
            }
            return kEpsDevice * e1;
        }

        __device__ static __forceinline__ float2 g1g2_to_us_with_sqrt(const float g1, const float sqrt_g2) {
            if (sqrt_g2 <= 0.0f) {
                return make_float2((g1 == 0.0f) ? 0.0f : (g1 * (1.0f / kEpsDevice)), 0.0f);
            }
            return make_float2(g1 / (sqrt_g2 + kEpsDevice), forward_sqrt_g2(sqrt_g2));
        }

        __device__ static __forceinline__ float2 g1g2_to_us(const float g1, const float g2) {
            if (g2 <= 0.0f) {
                return make_float2((g1 == 0.0f) ? 0.0f : (g1 * (1.0f / kEpsDevice)), 0.0f);
            }
            return g1g2_to_us_with_sqrt(g1, sqrtf(g2));
        }

        __device__ static __forceinline__ void decode_g1g2_from_us(
            const float u, const float log_s, float& g1_out, float& g2_out, float& sqrt_g2_out) {
            if (log_s <= 0.0f) {
                g1_out = 0.0f;
                g2_out = 0.0f;
                sqrt_g2_out = 0.0f;
                return;
            }
            const float sqrt_g2 = inverse_sqrt_g2(log_s);
            const float g2 = sqrt_g2 * sqrt_g2;
            // Match the host decoder: zero variance must not turn quantized
            // u=0 residue into momentum that Adam amplifies by 1/eps.
            g1_out = (g2 == 0.0f) ? 0.0f : (u * (sqrt_g2 + kEpsDevice));
            g2_out = g2;
            sqrt_g2_out = sqrt_g2;
        }

        __device__ static __forceinline__ float2 decode_us_word(const CellWord word, const DecodeScale& ds) {
            if constexpr (BITS == 16) {
                const float u_q = static_cast<float>(word & 0xffffu);
                const float s_q = static_cast<float>(word >> 16);
                return make_float2(__fmaf_rn(u_q, ds.u_scale, ds.umin),
                                   __fmaf_rn(s_q, ds.s_scale, ds.smin));
            } else {
                const uint32_t s_qb = static_cast<uint32_t>(word >> 8);
                if (s_qb == 0u) {
                    return make_float2(0.0f, 0.0f);
                }
                const float u_q = static_cast<float>(word & 0xffu);
                const float s_q = static_cast<float>(s_qb - 1u);
                return make_float2(__fmaf_rn(u_q, ds.u_scale, ds.umin),
                                   __fmaf_rn(s_q, ds.s_scale, ds.smin));
            }
        }

        __device__ static __forceinline__ float2 decode_g1g2_word(const CellWord word, const DecodeScale& ds) {
            float u_q, s_q;
            if constexpr (BITS == 16) {
                u_q = static_cast<float>(word & 0xffffu);
                s_q = static_cast<float>(word >> 16);
            } else {
                const uint32_t s_qb = static_cast<uint32_t>(word >> 8);
                if (s_qb == 0u) {
                    return make_float2(0.0f, 0.0f);
                }
                u_q = static_cast<float>(word & 0xffu);
                s_q = static_cast<float>(s_qb - 1u);
            }
            const float log_s = __fmaf_rn(s_q, ds.s_scale, ds.smin);
            if (log_s <= 0.0f) {
                return make_float2(0.0f, 0.0f);
            }
            const float sqrt_g2 = inverse_sqrt_g2(log_s);
            const float g2 = sqrt_g2 * sqrt_g2;
            // Match the host decoder: zero variance must not turn quantized
            // u=0 residue into momentum that Adam amplifies by 1/eps.
            const float g1 = (g2 == 0.0f) ? 0.0f : (__fmaf_rn(u_q, ds.u_scale, ds.umin) * (sqrt_g2 + kEpsDevice));
            return make_float2(g1, g2);
        }

        __device__ static __forceinline__ CellWord pack_q(const float u_qf, const float s_qf) {
            if constexpr (BITS == 16) {
                return static_cast<uint32_t>(static_cast<uint16_t>(u_qf)) |
                       (static_cast<uint32_t>(static_cast<uint16_t>(s_qf)) << 16);
            } else {
                return static_cast<uint16_t>(static_cast<uint8_t>(u_qf)) |
                       static_cast<uint16_t>(static_cast<uint16_t>(static_cast<uint8_t>(s_qf)) << 8);
            }
        }

        __device__ static __forceinline__ CellWord encode_us_word_scaled(const float u_val,
                                                                         const float log_s_val,
                                                                         const float umin,
                                                                         const float smin,
                                                                         const float q_inv_u,
                                                                         const float q_inv_s) {
            if constexpr (kReserveZeroCode) {
                if (!(log_s_val > 0.0f)) {
                    return static_cast<CellWord>(0u);
                }
            }
            const float u_qf = fminf(fmaxf(roundf((u_val - umin) * q_inv_u), 0.0f), kQMax);
            const float s_qf = fminf(fmaxf(roundf((log_s_val - smin) * q_inv_s), 0.0f), kSQMax);
            if constexpr (kReserveZeroCode) {
                return pack_q(u_qf, s_qf + 1.0f);
            } else {
                return pack_q(u_qf, s_qf);
            }
        }

        __device__ static __forceinline__ CellWord encode_us_sr_word_scaled(const int64_t idx,
                                                                            const float u_val,
                                                                            const float log_s_val,
                                                                            const float umin,
                                                                            const float smin,
                                                                            const float q_inv_u,
                                                                            const float q_inv_s,
                                                                            const uint32_t sr_seed) {
            if (sr_seed == 0u) {
                return encode_us_word_scaled(u_val, log_s_val, umin, smin, q_inv_u, q_inv_s);
            }
            if constexpr (kReserveZeroCode) {
                if (!(log_s_val > 0.0f)) {
                    return static_cast<CellWord>(0u);
                }
            }
            const float u_scaled = fminf(fmaxf((u_val - umin) * q_inv_u, 0.0f), kQMax);
            const float s_scaled = fminf(fmaxf((log_s_val - smin) * q_inv_s, 0.0f), kSQMax);
            const float ru = sr_uniform01(static_cast<uint64_t>(idx) << 1, sr_seed);
            const float rs = sr_uniform01((static_cast<uint64_t>(idx) << 1) | 1ull, sr_seed);
            const float u_qf = fminf(floorf(u_scaled + ru), kQMax);
            const float s_qf = fminf(floorf(s_scaled + rs), kSQMax);
            if constexpr (kReserveZeroCode) {
                return pack_q(u_qf, s_qf + 1.0f);
            } else {
                return pack_q(u_qf, s_qf);
            }
        }

        __device__ static inline float2 decode_us(const uint8_t* __restrict__ packed,
                                                  const int64_t idx,
                                                  const float4 mm) {
            const CellWord word = reinterpret_cast<const CellWord*>(packed)[idx];
            return decode_us_word(word, make_decode_scale(mm));
        }

        __device__ static inline float2 decode_g1g2(const uint8_t* __restrict__ packed,
                                                    const int64_t idx,
                                                    const float4 mm) {
            const CellWord word = reinterpret_cast<const CellWord*>(packed)[idx];
            return decode_g1g2_word(word, make_decode_scale(mm));
        }

        __device__ static __forceinline__ float2 decode_g1g2_scaled(const uint8_t* __restrict__ packed,
                                                                    const int64_t idx,
                                                                    const DecodeScale& ds) {
            const CellWord word = reinterpret_cast<const CellWord*>(packed)[idx];
            return decode_g1g2_word(word, ds);
        }

        // Block-uniform ranges: caller hoists inv_u_range / inv_s_range once
        // per encode pass (2 fdiv -> FMA per cell).
        __device__ static inline void encode_us(uint8_t* __restrict__ packed,
                                                const int64_t idx,
                                                const float u_val,
                                                const float log_s_val,
                                                const float umin,
                                                const float smin,
                                                const float inv_u_range,
                                                const float inv_s_range) {
            reinterpret_cast<CellWord*>(packed)[idx] = encode_us_word_scaled(
                u_val, log_s_val, umin, smin, kQMax * inv_u_range, kSQMax * inv_s_range);
        }

        __device__ static inline void encode_us(uint8_t* __restrict__ packed,
                                                const int64_t idx,
                                                const float u_val,
                                                const float log_s_val,
                                                const float4 mm) {
            const float inv_u = 1.0f / fmaxf(mm.y - mm.x, kEpsDevice);
            const float inv_s = 1.0f / fmaxf(mm.w - mm.z, kEpsDevice);
            encode_us(packed, idx, u_val, log_s_val, mm.x, mm.z, inv_u, inv_s);
        }

        // Stochastic rounding variant of encode_us using stateless hash PRNG.
        // Preserves exact 0 and kQMax endpoints; sr_seed == 0 falls back to round-to-nearest.
        __device__ static inline void encode_us_sr(uint8_t* __restrict__ packed,
                                                   const int64_t idx,
                                                   const float u_val,
                                                   const float log_s_val,
                                                   const float umin,
                                                   const float smin,
                                                   const float inv_u_range,
                                                   const float inv_s_range,
                                                   const uint32_t sr_seed) {
            reinterpret_cast<CellWord*>(packed)[idx] = encode_us_sr_word_scaled(
                idx, u_val, log_s_val, umin, smin, kQMax * inv_u_range, kSQMax * inv_s_range, sr_seed);
        }

        __device__ static __forceinline__ void encode_us_sr_scaled(uint8_t* __restrict__ packed,
                                                                   const int64_t idx,
                                                                   const float u_val,
                                                                   const float log_s_val,
                                                                   const float umin,
                                                                   const float smin,
                                                                   const float q_inv_u,
                                                                   const float q_inv_s,
                                                                   const uint32_t sr_seed) {
            reinterpret_cast<CellWord*>(packed)[idx] = encode_us_sr_word_scaled(
                idx, u_val, log_s_val, umin, smin, q_inv_u, q_inv_s, sr_seed);
        }
    };

} // namespace geosun::splat::training::joint_adam

namespace geosun::splat::training::sb_shrank {

    struct DeviceShrank {
        static constexpr float kLog2Min = -110.0f;
        static constexpr float kLog2Max = 20.0f;
        static constexpr float kLog2Span = kLog2Max - kLog2Min;
        static constexpr float kQMax = 65534.0f;
        static constexpr float kStep = kLog2Span / kQMax;
        static constexpr float kInvStep = kQMax / kLog2Span;
        static constexpr float kMaxStepUnit = 2.5f;

        // Precondition: code >= 1 (callers check code != 0u before decoding).
        __device__ static __forceinline__ float decode_log2(const uint16_t code) {
            return __fmaf_rn(static_cast<float>(code - 1u), kStep, kLog2Min);
        }

        __device__ static __forceinline__ uint16_t encode_log2_sr(
            const float log2_v,
            const uint32_t sr_seed,
            const uint64_t cell_id) {
            if (isnan(log2_v) || log2_v < kLog2Min) {
                return 0u;
            }
            if (log2_v >= kLog2Max) {
                return static_cast<uint16_t>(65535u);
            }
            const float qf = (log2_v - kLog2Min) * kInvStep;
            const float r = (sr_seed != 0u)
                                ? geosun::splat::training::joint_adam::sr_uniform01(cell_id, sr_seed)
                                : 0.5f;
            const uint32_t q = min(static_cast<uint32_t>(fmaxf(floorf(qf + r), 0.0f)), 65534u);
            return static_cast<uint16_t>(1u + q);
        }
    };

} // namespace geosun::splat::training::sb_shrank
