/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "raster_api.hpp"
#include "raster_math.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace geosun::splat::raster::detail {

constexpr int kTileSize = 16;

struct TileBbox {
    uint16_t tx_min;
    uint16_t ty_min;
    uint16_t tx_max;
    uint16_t ty_max;
};

struct TileEllipse {
    float mu_u;
    float mu_v;
    float cxx;
    float cxy;
    float cyy;
    float k_sigma_sq;
};

// Precomputed per-tile 4 conservative outward frustum planes (80B = 5 x float4).
// Used by conservative 3D ellipsoid-frustum tile culling (conservative_bounds).
struct alignas(16) TileFrustum {
    float o_w[3];
    float rs_origin_pad;
    uint32_t valid_mask; // bit m (0..3) = 1 iff planes[m] is a valid outward separating plane
    uint32_t _pad[3];
    float planes[4][3];
};

static_assert(sizeof(TileFrustum) == 80, "TileFrustum must be 80 bytes (5 x float4)");

// Stored per VISIBLE splat [0..visible_count-1], 96 bytes (6 x float4).
struct alignas(16) PrecompSplat {
    float mean_w[3];
    float opac;       // Effective opacity: sigmoid(logit_opac) * mip_scale
    float M[9];       // Row-major 3x3 precision factor (M^T M = C_w^-1)
    float rs_s;       // Splat readout-line shutter coordinate s in [-0.5, 0.5]
    float rgb[3];     // Baked view-dependent color (fmaxf(sh0_raw, 0) + SB sum)
    float flip_sign;  // +1 or -1 for camera-facing normal
    float nc_cam[3];  // camera-facing unit normal in readout-line OpenCV camera space
    float k_min_f;    // float(argmin(log_scales))
    float mip_scale;  // Calibrated transverse Mip energy scalar m_iv (1.0 when !mip_filter)
    float s_mid;      // Middle physical axis scale (for v1.2.4 free-space angular floater boost)
};

static_assert(sizeof(PrecompSplat) == 96, "PrecompSplat must be 96 bytes (6 x float4)");

// v1.2.4 behind-surface & free-space constants / helpers (Ops.h)
constexpr float kBehindDeadBlendPeak = 1.0e-4f;
constexpr float kBehindPriorOccludedMaxT = 0.25f;
constexpr float kBehindEvidenceMinT = 0.02f;
constexpr float kBehindFrontSealMinScale = 0.50f;
constexpr float kBehindPriorAbsMarginM = 0.08f;
constexpr float kBehindPriorRelMargin = 0.05f;
constexpr float kBehindFrontConfirmMinT = 0.50f;
constexpr float kBehindFrontConfirmAbsTolM = 0.05f;
constexpr float kBehindFrontConfirmRelTol = 0.03f;
constexpr float kBehindGlassSentinel = -1.5f;

__host__ __device__ __forceinline__ float free_space_mid_scale(float sx, float sy, float sz) {
    if (sx > sy) {
        return (sy > sz) ? sy : ((sx > sz) ? sz : sx);
    }
    return (sx > sz) ? sx : ((sy > sz) ? sz : sy);
}

__host__ __device__ __forceinline__ float free_space_effective_weight(
    float depth,
    float ray_dist,
    float fs_lim,
    float fs_weight,
    float s_mid) {
    if (!(fs_lim > 0.0f && depth > 0.0f && depth < fs_lim && fs_weight > 0.0f)) {
        return 0.0f;
    }
    if (!(s_mid > 0.0f && ray_dist > 0.0f)) {
        return fs_weight;
    }
    // Dimensionless projected angular half-width (rad): thin wires <= 0.015 rad keep 1x,
    // wide volumetric air floaters >= 0.035 rad ramp smoothly up to 10x boost deep inside empty air.
    const float ang_mid = s_mid / ray_dist;
    const float ang_t = (ang_mid - 0.015f) * (1.0f / 0.020f);
    if (ang_t <= 0.0f) {
        return fs_weight;
    }
    const float wide_gate = (ang_t >= 1.0f) ? 1.0f : ang_t;
    const float rel_gap = (fs_lim - depth) / fs_lim;
    const float rel_t = (rel_gap - 0.12f) * (1.0f / 0.20f);
    if (rel_t <= 0.0f) {
        return fs_weight;
    }
    const float rel_gate = (rel_t >= 1.0f) ? 1.0f : rel_t;
    constexpr float kWideAirMaxBoost = 9.0f;
    return fs_weight * (1.0f + kWideAirMaxBoost * wide_gate * rel_gate);
}

// Conservative 4-plane 3D ellipsoid-frustum support test (zero matrix inverse; safe for ultra-thin surfels).
// Rejects tile only when the entire k_sigma-ellipsoid lies strictly outside one of the 4 tile frustum planes.
__device__ __forceinline__ bool ellipsoid_intersects_tile_frustum(
    const TileFrustum& tf,
    const f3& mean_w,
    const Sym3f& cov,
    float k_sigma) {
    if (tf.valid_mask == 0u) {
        return true;
    }
    const float dx = mean_w.x - tf.o_w[0];
    const float dy = mean_w.y - tf.o_w[1];
    const float dz = mean_w.z - tf.o_w[2];
    const float c0 = cov.c0, c1 = cov.c1, c2 = cov.c2;
    const float c3 = cov.c3, c4 = cov.c4, c5 = cov.c5;
    const float rs_pad = tf.rs_origin_pad;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if ((tf.valid_mask & (1u << m)) == 0u) {
            continue;
        }
        const float nx = tf.planes[m][0];
        const float ny = tf.planes[m][1];
        const float nz = tf.planes[m][2];
        const float dist = nx * dx + ny * dy + nz * dz;
        if (dist > rs_pad) {
            const float q =
                nx * (c0 * nx + c1 * ny + c2 * nz) +
                ny * (c1 * nx + c3 * ny + c4 * nz) +
                nz * (c2 * nx + c4 * ny + c5 * nz);
            const float rad = k_sigma * sqrtf(fmaxf(q, 0.0f));
            if (dist - rad > rs_pad) {
                return false;
            }
        }
    }
    return true;
}

__device__ __forceinline__ bool tile_intersects_box(
    const TileEllipse& e,
    float bx0,
    float bx1,
    float by0,
    float by1) {
    if (!(e.cxx > 1e-18f && e.cyy > 1e-18f)) {
        return false;
    }
    const float ax = __fsub_rn(bx0, e.mu_u);
    const float bx = __fsub_rn(bx1, e.mu_u);
    const float ay = __fsub_rn(by0, e.mu_v);
    const float by = __fsub_rn(by1, e.mu_v);

    const float dx_c = fminf(fmaxf(0.0f, ax), bx);
    const float dy_c = fminf(fmaxf(0.0f, ay), by);
    if (dx_c == 0.0f && dy_c == 0.0f) {
        return true;
    }

    const float dy_1_raw = __fdiv_rn(__fmul_rn(-e.cxy, dx_c), e.cyy);
    const float dy_1 = fminf(fmaxf(dy_1_raw, ay), by);
    const float q1 = __fadd_rn(
        __fadd_rn(__fmul_rn(e.cxx, __fmul_rn(dx_c, dx_c)),
                  __fmul_rn(2.0f, __fmul_rn(e.cxy, __fmul_rn(dx_c, dy_1)))),
        __fmul_rn(e.cyy, __fmul_rn(dy_1, dy_1)));

    const float dx_2_raw = __fdiv_rn(__fmul_rn(-e.cxy, dy_c), e.cxx);
    const float dx_2 = fminf(fmaxf(dx_2_raw, ax), bx);
    const float q2 = __fadd_rn(
        __fadd_rn(__fmul_rn(e.cxx, __fmul_rn(dx_2, dx_2)),
                  __fmul_rn(2.0f, __fmul_rn(e.cxy, __fmul_rn(dx_2, dy_c)))),
        __fmul_rn(e.cyy, __fmul_rn(dy_c, dy_c)));

    return fminf(q1, q2) <= e.k_sigma_sq;
}

// Compute tight horizontal pixel interval [x_lo_rel, x_hi_rel] relative to e.mu_u
// that can intersect quadratic e.cxx*x^2 + 2*e.cxy*x*y + e.cyy*y^2 <= e.k_sigma_sq
// for any y in [y0_rel, y1_rel]. Returns false if the ellipse misses the entire row band.
__device__ __forceinline__ bool ellipse_band_x_span(
    const TileEllipse& e,
    float y0_rel,
    float y1_rel,
    float& x_lo_rel,
    float& x_hi_rel) {
    const float det = __fsub_rn(__fmul_rn(e.cxx, e.cyy), __fmul_rn(e.cxy, e.cxy));
    if (!(det > 1e-18f && e.cxx > 1e-18f && e.cyy > 1e-18f)) {
        return false;
    }
    const float inv_cxx = __fdiv_rn(1.0f, e.cxx);
    const float k_cxx = __fmul_rn(e.cxx, e.k_sigma_sq);

    auto solve_x_at_y = [&](float y, float& xl, float& xh) -> bool {
        const float term = __fsub_rn(k_cxx, __fmul_rn(det, __fmul_rn(y, y)));
        if (term < 0.0f) return false;
        const float r = __fmul_rn(__fsqrt_rn(term), inv_cxx);
        const float xc = __fmul_rn(__fmul_rn(-e.cxy, y), inv_cxx);
        xl = __fsub_rn(xc, r);
        xh = __fadd_rn(xc, r);
        return true;
    };

    float xl0 = 0.0f, xh0 = 0.0f, xl1 = 0.0f, xh1 = 0.0f;
    bool has_any = false;
    x_lo_rel = 1e30f;
    x_hi_rel = -1e30f;
    if (solve_x_at_y(y0_rel, xl0, xh0)) {
        x_lo_rel = fminf(x_lo_rel, xl0);
        x_hi_rel = fmaxf(x_hi_rel, xh0);
        has_any = true;
    }
    if (solve_x_at_y(y1_rel, xl1, xh1)) {
        x_lo_rel = fminf(x_lo_rel, xl1);
        x_hi_rel = fmaxf(x_hi_rel, xh1);
        has_any = true;
    }
    // Global x extrema on Q(x,y)=K occur at dQ/dy=0 => y = -(cxy/cyy)*x, x_half = sqrt(K * cyy / det).
    const float x_half = __fsqrt_rn(__fdiv_rn(__fmul_rn(e.k_sigma_sq, e.cyy), det));
    const float y_at_xmax = __fmul_rn(__fdiv_rn(-e.cxy, e.cyy), x_half);
    if (y_at_xmax >= y0_rel && y_at_xmax <= y1_rel) {
        x_hi_rel = fmaxf(x_hi_rel, x_half);
        has_any = true;
    }
    const float y_at_xmin = -y_at_xmax;
    if (y_at_xmin >= y0_rel && y_at_xmin <= y1_rel) {
        x_lo_rel = fminf(x_lo_rel, -x_half);
        has_any = true;
    }
    return has_any && (x_lo_rel <= x_hi_rel);
}

__device__ __forceinline__ uint32_t compute_quad_mask(
    const TileEllipse& e,
    int tx,
    int ty) {
    uint32_t mask = 0u;
    const int qx0 = tx * 2;
    const int qy0 = ty * 2;
    for (int q = 0; q < 4; ++q) {
        const int qx = qx0 + (q & 1);
        const int qy = qy0 + (q >> 1);
        if (tile_intersects_box(e, float(qx * 8), float((qx + 1) * 8), float(qy * 8), float((qy + 1) * 8))) {
            mask |= (1u << q);
        }
    }
    return mask;
}

struct alignas(16) SavedMeta {
    const PrecompSplat* precomp_splats;
    const int32_t* vis_gids;
    const uint32_t* tile_order;
    const float* bg_rgb;
    uint32_t bg_is_image;
    float bg_solid[3];
    uint32_t mip_filter;
    uint32_t num_tiles;
    uint32_t visible_count;
};

__host__ __device__ __forceinline__ size_t align_up(size_t val, size_t align) {
    return (val + align - 1) & ~(align - 1);
}

struct SavedLayout {
    size_t off_meta = 0;
    size_t off_vis_gids = 0;
    size_t off_precomp_splats = 0;
    size_t off_tile_ranges = 0;
    size_t off_tile_order = 0;
    size_t off_sorted_ids = 0;
    size_t off_final_T = 0;
    size_t off_last_contrib = 0;
    size_t off_median_contrib = 0;
    size_t total_bytes = 0;

    static SavedLayout compute(int width,
                               int height,
                               int visible_count,
                               int num_intersections) {
        SavedLayout l;
        const size_t num_tiles_x = size_t((width + kTileSize - 1) / kTileSize);
        const size_t num_tiles_y = size_t((height + kTileSize - 1) / kTileSize);
        const size_t num_tiles = num_tiles_x * num_tiles_y;
        const size_t num_pixels = size_t(width) * size_t(height);
        const size_t n_vis = size_t(visible_count > 0 ? visible_count : 1);
        const size_t n_isects = size_t(num_intersections > 0 ? num_intersections : 1);

        size_t cur = 0;
        l.off_meta = cur;
        cur = align_up(cur + sizeof(SavedMeta), 256);

        l.off_vis_gids = cur;
        cur = align_up(cur + n_vis * sizeof(int32_t), 256);

        l.off_precomp_splats = cur;
        cur = align_up(cur + n_vis * sizeof(PrecompSplat), 256);

        l.off_tile_ranges = cur;
        cur = align_up(cur + num_tiles * 2 * sizeof(uint32_t), 256);

        l.off_tile_order = cur;
        cur = align_up(cur + num_tiles * sizeof(uint32_t), 256);

        l.off_sorted_ids = cur;
        cur = align_up(cur + n_isects * sizeof(int32_t), 256);

        l.off_final_T = cur;
        cur = align_up(cur + num_pixels * sizeof(float), 256);

        l.off_last_contrib = cur;
        cur = align_up(cur + num_pixels * sizeof(int32_t), 256);

        l.off_median_contrib = cur;
        cur = align_up(cur + num_pixels * sizeof(int32_t), 256);

        l.total_bytes = cur;
        return l;
    }

    SavedMeta* meta(void* base) const {
        return reinterpret_cast<SavedMeta*>(static_cast<uint8_t*>(base) + off_meta);
    }
    const SavedMeta* meta(const void* base) const {
        return reinterpret_cast<const SavedMeta*>(static_cast<const uint8_t*>(base) + off_meta);
    }

    int32_t* vis_gids(void* base) const {
        return reinterpret_cast<int32_t*>(static_cast<uint8_t*>(base) + off_vis_gids);
    }
    const int32_t* vis_gids(const void* base) const {
        return reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(base) + off_vis_gids);
    }

    PrecompSplat* precomp_splats(void* base) const {
        return reinterpret_cast<PrecompSplat*>(static_cast<uint8_t*>(base) + off_precomp_splats);
    }
    const PrecompSplat* precomp_splats(const void* base) const {
        return reinterpret_cast<const PrecompSplat*>(static_cast<const uint8_t*>(base) + off_precomp_splats);
    }

    uint32_t* tile_ranges(void* base) const {
        return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(base) + off_tile_ranges);
    }
    const uint32_t* tile_ranges(const void* base) const {
        return reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(base) + off_tile_ranges);
    }

    uint32_t* tile_order(void* base) const {
        return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(base) + off_tile_order);
    }
    const uint32_t* tile_order(const void* base) const {
        return reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(base) + off_tile_order);
    }

    int32_t* sorted_ids(void* base) const {
        return reinterpret_cast<int32_t*>(static_cast<uint8_t*>(base) + off_sorted_ids);
    }
    const int32_t* sorted_ids(const void* base) const {
        return reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(base) + off_sorted_ids);
    }

    float* final_T(void* base) const {
        return reinterpret_cast<float*>(static_cast<uint8_t*>(base) + off_final_T);
    }
    const float* final_T(const void* base) const {
        return reinterpret_cast<const float*>(static_cast<const uint8_t*>(base) + off_final_T);
    }

    int32_t* last_contrib(void* base) const {
        return reinterpret_cast<int32_t*>(static_cast<uint8_t*>(base) + off_last_contrib);
    }
    const int32_t* last_contrib(const void* base) const {
        return reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(base) + off_last_contrib);
    }

    int32_t* median_contrib(void* base) const {
        return reinterpret_cast<int32_t*>(static_cast<uint8_t*>(base) + off_median_contrib);
    }
    const int32_t* median_contrib(const void* base) const {
        return reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(base) + off_median_contrib);
    }
};

template <typename T>
inline T* alloc_scratch(ScratchAllocator scratch, size_t count, size_t alignment = 256) {
    if (!scratch.allocate || count == 0) {
        return nullptr;
    }
    return static_cast<T*>(scratch.allocate(scratch.ctx, count * sizeof(T), alignment));
}

} // namespace geosun::splat::raster::detail
