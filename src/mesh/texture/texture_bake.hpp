/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mesh/mesh_input.hpp"
#include "mesh/mesh_settings.hpp"
#include "mesh/mesh_types.hpp"
#include "mesh/texture/page_store.hpp"
#include "mesh/texture/uv_unwrap.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

namespace geosun::splat::mesh {

    struct FaceViewSelection {
        std::vector<std::int32_t> best_view;
        std::vector<float> best_score;
        std::vector<std::uint32_t> visible_view_count;
        // 1 if the face was never seen unoccluded with cosine > 0 by any Keep pixel; 0 otherwise.
        std::vector<std::uint8_t> unseen_face_mask;
        std::size_t unseen_face_count = 0;
    };

    struct BakeStats {
        std::size_t views_rendered = 0;
        std::size_t pages_baked = 0;
        std::size_t batches = 0;
        std::size_t total_covered_texels = 0;
        std::size_t photo_baked_texels = 0;
        std::size_t fallback_sh0_texels = 0;
        std::size_t inpainted_texels = 0;
    };

    // Single visibility + quality scoring pass over `scene.cameras` (fixed <= 7-point interior
    // budget, strict cosine > 0, exact fisheye Jacobian, Keep-only masks, aligned depth tolerance).
    // Returns per-face best_view and unseen_face_mask for rim-safe unseen-patch dropping.
    [[nodiscard]] std::expected<FaceViewSelection, std::string> score_mesh_face_views(
        const TriangleMesh& mesh,
        const MeshInputScene& scene,
        const SplatMeshSettings& settings,
        const MeshProgressCallback& progress = {},
        std::stop_token stop = {},
        int scoring_max_width = 0);

    // Bakes per-vertex sRGB colors onto `mesh.colors` using occluder-safe linear-light SH0
    // ratio-anchored photo baking (for `--format ply`). When `precomputed_selection` matches
    // `mesh.faces.size()`, skips the redundant depth-scoring pass.
    [[nodiscard]] std::expected<void, std::string> bake_vertex_colors(
        TriangleMesh& mesh,
        const MeshInputScene& scene,
        const SplatMeshSettings& settings,
        const MeshProgressCallback& progress = {},
        std::stop_token stop = {},
        const FaceViewSelection* precomputed_selection = nullptr);

    // Bakes atlas JPEG pages sequentially across `unwrapped` into `page_store` using:
    // - single-pass RGB_D + median_depth (enable_sb = false, pure diffuse SH0) per view,
    // - linear-radiance depth-aware bilateral ratio transfer with strict foreground occluder rejection,
    // - unoccluded SH0 fallback + interior crevice inpainting before >= 8-ring gutter dilation,
    // - single-pass cached CPU texel rasterization and VRAM-budgeted strip batching,
    // - true separable 2D Gaussian unsharp masking.
    [[nodiscard]] std::expected<BakeStats, std::string> bake_atlas_textures(
        const std::vector<UnwrapResult*>& unwrapped,
        const MeshInputScene& scene,
        PageStore& page_store,
        const SplatMeshSettings& settings,
        const MeshProgressCallback& progress = {},
        std::stop_token stop = {});

    // Applies true separable 2D Gaussian unsharp masking (horizontal + vertical blur passes)
    // to tightly packed RGB8 pixels of size side * side * 3.
    void sharpen_page_2d(std::span<std::uint8_t> rgb, int side, float amount);

    // Propagates valid colors into covered-but-occluded pixels (`covered_mask[i] != 0 && valid_mask[i] == 0`)
    // without crossing chart gutters, committing each ring atomically and stopping immediately once a
    // ring fills zero pixels. Disconnected chart islands with zero valid pixels receive neutral gray
    // (128, 128, 128). Returns the number of filled pixels.
    std::size_t inpaint_covered_chart_pixels(
        std::span<std::uint8_t> rgb,
        std::span<std::uint8_t> valid_mask,
        std::span<const std::uint8_t> covered_mask,
        int side,
        int max_rings = 64);

    // Propagates valid vertex colors into uncolored vertices along mesh triangle edges,
    // committing each ring atomically and stopping immediately once a pass fills zero vertices.
    // Returns the number of vertices filled.
    std::size_t fill_uncolored_vertex_colors(
        const TriangleMesh& mesh,
        std::span<glm::u8vec3> colors,
        std::span<std::uint8_t> has_color,
        int max_iters = 8);

    // Dilates valid chart texels (`valid_mask[i] != 0`) into uncovered pixels (`valid_mask[i] == 0`)
    // for `rings` isotropic 8-neighbor rings.
    void dilate_page_charts(
        std::span<std::uint8_t> rgb,
        std::span<std::uint8_t> valid_mask,
        int side,
        int rings);

} // namespace geosun::splat::mesh
