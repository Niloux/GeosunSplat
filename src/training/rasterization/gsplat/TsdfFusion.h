/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "Common.h"
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace gsplat_lfs {

    // One camera, by value: the kernels build its model once per thread.
    struct TsdfView {
        CameraModelType model = CameraModelType::PINHOLE;
        ShutterType shutter = ShutterType::GLOBAL;
        uint32_t width = 0;
        uint32_t height = 0;
        float fx = 0.f;
        float fy = 0.f;
        float cx = 0.f;
        float cy = 0.f;
        float radial[6] = {};
        float tangential[2] = {};
        float thin_prism[4] = {};
        bool has_distortion = false;
        float viewmat[16] = {};   // reference world-to-camera, row-major; depth is measured from it
        float readout0[16] = {};  // world-to-camera of the first readout line
        float readout1[16] = {};  // and of the last; used when shutter is not GLOBAL
    };

    // Adds the photo [3, H, W] to the vertices this view sees as its surface, weighted by 1 / distance.
    // No weight by angle: on a flat floor seen at a low angle, the noise in the normals makes such a
    // weight vary from vertex to vertex, and the colors mottle.
    void mesh_color_accumulate(const float* vertices, uint32_t vertex_count, const TsdfView& view, const float* depth, const float* photo,
                               float tolerance, float* color_sum, float* color_weight, cudaStream_t stream);

    // A mask of 0 and 1 as one bit per pixel, (pixels + 31) / 32 words, and depth multiplied by it again.
    void mesh_pack_mask(const float* mask, uint32_t pixels, uint32_t* bits, cudaStream_t stream);
    void mesh_apply_mask(float* depth, uint32_t pixels, const uint32_t* bits, cudaStream_t stream);

    // Blurs the photo [3, H, W] over pixels of positive depth, for mesh_texture_accumulate.
    // scratch holds a photo and weights two channels of H * W.
    void mesh_photo_low_pass(const float* photo, const float* depth, uint32_t width, uint32_t height, int radius,
                             float* scratch, float* weights, float* low, cudaStream_t stream);

    // How well this view sees each face: 0 unless at least half of 7 points on it lie on the depth map's surface,
    // else that share squared times cos(angle)^6 / distance^2. Footprint alone would use a single cosine, but a surface
    // is never where its photo saw it: raised lettering is not in the mesh, and an oblique view lays it across the wall
    // by that height times tan(angle), so a close oblique view slants what a farther square-on view keeps upright.
    // Faces are triangles of vertices [3 * V], facing outward by their winding.
    // tolerances [face_count] say how far from the depth map a point may lie and still count as on it.
    // visible, when given, is 1 per face where at least min_points of those points land on the depth map, whatever the
    // facing: that is the test the bake colors a texel by, widened or narrowed by the count, so it says which faces the
    // photos cover, where score says which view shows one best.
    void mesh_face_view_score(const float* vertices, const int32_t* faces, uint32_t face_count, const TsdfView& view, const float* depth,
                              const float* tolerances, float* score, float texel, float min_share, int min_points, uint8_t* visible,
                              cudaStream_t stream);

    // The bake's own question, asked of a face before it is baked. Sample points are spread over each face of face_list
    // at texel, at least two across and at most max_grid, and each is tested the way a texel is: a masked pixel colors
    // nothing, and for every view but the one labels [face_count] chose for the face the four corners of the pixel must
    // also hold a depth of the surface, which the bake likewise only asks of the views it did not choose. painted
    // [face_count] gains one per face this view paints any sample of, so a face it never adds to is one the bake could
    // only fill with the fallback color. face_list narrows the pass to the faces this view may see.
    void mesh_face_texel_cover(const float* vertices, const int32_t* faces, const float* tolerances, const int32_t* face_list,
                               uint32_t list_count, const TsdfView& view, const float* depth, const uint32_t* mask,
                               const int32_t* labels, int32_t view_label, float texel, int max_grid, uint32_t* painted,
                               cudaStream_t stream);

    // Adds this view to the texels at world positions texels [3 * count]; a texel needs all four pixels it
    // samples to lie on its surface. low_sum / low_weight is the mean of the blurred photo over views, each
    // counting by 1 / distance. high keeps the photo of the view that labels [count] chose for the texel, and
    // best_weight is then infinite; where that view has no clean sample, photo - low_photo of the closest view
    // that does, to add to the mean. mask is the view's mask bits, one per pixel, row major; null without one.
    // own_pixel takes that view's nearest pixel and skips its four-corner depth test; off reproduces the
    // original sampler, which samples every view bilinearly and holds all four corners to the surface.
    // cross_view_color keeps the chosen view's detail only, so its low frequencies come from low_sum's mean.
    void mesh_texture_accumulate(const float* texels, uint32_t count, const TsdfView& view, int32_t view_label, const int32_t* labels,
                                 const float* depth, const float* photo, const float* low_photo, const float* tolerances,
                                 const uint32_t* mask, bool own_pixel, bool cross_view_color, float* low_sum, float* low_weight,
                                 float* high, float* best_weight, cudaStream_t stream);

} // namespace gsplat_lfs
