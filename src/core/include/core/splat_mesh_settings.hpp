/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <algorithm>
#include <filesystem>
#include <string>

namespace lfs::core {

    // What the mesh is written as beside the OSGB model: a vertex-colored PLY, a GLB that embeds the texture
    // pages as JPEGs when the mesh has them, or both.
    enum class MeshFileFormat {
        Ply = 0,
        Glb = 1,
        PlyAndGlb = 2,
    };

    // Distances are in scene units. The defaults are tuned on metric indoor scans.
    struct SplatMeshSettings {
        float voxel_size = .0f; // 0 derives the voxel as 0.65x the model's median splat spacing
        // Occupancy the adaptive surface counts as solid at, for the final classification only. Lower surfaces
        // faint splats at the cost of noise; 0.5 is neutral. The camera depth vote, carve normalization and
        // occluded-interior test stay fixed at 0.5, so this no longer moves the surface the cameras see.
        float iso_threshold = .4f;
        float truncation = 0.f;        // band around the surface; narrower than the depth spread opens holes. 0 = automatic
        float full_weight_range = 1.f; // views beyond this range count less, by 1/r^2; 0 = equal weights
        int view_stride = 1;           // fuse every Nth view
        int color_stride = 2;          // vertex colors from every Nth fused view; a texture uses every photo
        // Closes holes whose rim is shorter than this, in scene units. 0 derives it as 50x the
        // voxel, so the threshold follows the scene's detail instead of one hand-tuned number.
        float fill_hole_perimeter = .0f;
        // OpenMVS's adaptive outlier pass, split in two. The first drops faces with any edge longer
        // than the mesh's 95th-percentile edge times the factor; the second drops connected pieces
        // whose bounding-box diagonal is shorter than the 55th-percentile edge times the factor.
        // 0 turns a phase off.
        float spurious_edge_factor = 30.f;
        float spurious_component_factor = 10.f;
        // OpenMVS fills a hole by ear clipping when its boundary has fewer edges than this, keeping
        // the rim vertices and concave rims; larger holes use the fan when they fall under
        // fill_hole_perimeter. 0 keeps the fan for every hole.
        int ear_cut_holes = 50;
        float simplify_error = .0f;    // surface deviation allowed when reducing faces; 0 = 0.9 x voxel (auto)
        // Weight of the color term against the surface error when reducing faces. Colors keep faces where
        // they change; with a baked texture the vertex colors only fill texels no photo saw, so lowering
        // this trades their smoothness for fewer faces. 0 ignores color.
        float simplify_color_weight = .2f;
        // Collapses the vertices the simplify's pieces share, so that a cut through the surface no longer stays at the
        // density of the fused mesh next to faces that lost most of theirs. Off keeps the original seam untouched.
        bool simplify_seam_thinning = true;
        // Recolors the vertices from the photos of the views that see them once the faces are reduced, so that the
        // exported colors describe the simplified surface instead of the fused one whose colors the simplify, the
        // denoise and the seam thinning interpolated and averaged. Costs one more depth render over all views.
        bool reproject_vertex_colors = true;
        // Drops zero-area and repeated faces, merges vertices at the same position, drops faces that
        // share an edge with more than one other face and splits vertices whose faces form more than
        // one fan. Cheap, and a no-op on a clean mesh. Runs after simplification, and again after the
        // first hole fill so any topology the fill introduced is repaired before the second pass.
        bool clean_topology = true;
        // After the second hole fill, runs a lightweight clean that only drops faces sharing an
        // edge with three others and isolated vertices. It never reopens closed holes.
        bool clean_non_manifold = true;
        bool remove_spikes = true;     // drops vertices that hang off a single face, repeatedly
        // After every topology pass and hole fill, drops every component that is neither a piece the scene
        // is made of (a hundredth of the faces) nor large enough for where it lies: beside the surface,
        // max(isolated_component_max_faces, a ten-thousandth of the faces) is enough; further away a piece
        // has to be a ten-thousandth of the faces on its own. Debris hugs what it broke off from, so a
        // small piece out on its own is noise, while the same size pressed against the surface is a patch
        // the sampling did not bridge. Faces join through shared edges, so a piece meeting the surface
        // only at a point counts on its own. Runs on the finest mesh, before the levels are built, so
        // every level inherits the result, and shares one pass over the shared edges with
        // drop_unobserved_faces; the pieces that drop leaves on their own are cleared by a second run
        // after the fill that follows it.
        int remove_isolated_small_components = 1;
        int isolated_component_max_faces = 150;
        // How far a component may lie from the surface and still count as beside it, in voxels.
        float isolated_component_neighbor_radius = 5.f;
        float max_range = 0.f;         // surfaces no view saw from closer are not meshed; 0 = no limit
        int max_width = 1600;          // render and photo width limit
        // Bakes the texture pages and writes the OSGB model beside the PLY; off keeps the vertex colors only.
        // Until this switch existed, a texel size of 0 meant "no texture"; it now asks for the automatic size.
        bool bake_texture = true;
        // Drops the faces no photo sees where they join into a patch that covers at least unobserved_patch_area
        // square scene units and holds at least unobserved_patch_edges edges, so that a region the photos missed does
        // not ship as one flat fallback color. Both counts have to hold, which keeps a few large simplified triangles
        // from cutting a hole wider than they cover; a lone unseen face is a gap in the coverage of a surface the
        // photos do see, and keeps the vertex colors around it. Judged once on the finest mesh, together with
        // remove_isolated_small_components in one pass over the shared edges, and after the hole fills so the hole it
        // opens is not closed again; every level is reduced from the same cleaned surface. Off skips both the marking
        // and the dropping.
        bool drop_unobserved_faces = true;
        float unobserved_patch_area = .0f;    // square scene units of unobserved patch dropped; 0 derives it as (6 voxels)^2
        // Distinct edges of the patch, shared ones counted once: about 1.5 per face. The area alone would take a few
        // large triangles the simplify left over, which cover the ground without being a region, so a patch has to
        // hold fifty edges, about 30 voxel-sized faces, before it goes.
        int unobserved_patch_edges = 50;
        // How many of the seven points on a face a view has to land on its depth map before the face counts as seen.
        // One is the bake's own breadth, since it colors a texel from any corner whose depth matches, and it left 6.7%
        // of the faces unseen where the bake, which also holds the texel's other three corners to the surface, could
        // not color 31.2%: a face the photos only graze counts as seen. Two treats such a face as unseen, so the patch
        // it belongs to drops instead of shipping as one flat color. Four is what the view score itself asks, and it
        // drops surface the photos merely see at a slant, which the texture does carry.
        int unobserved_patch_points = 2;
        // The share of a face's samples a view has to hold for the face to count as seen there, beside the count
        // above as a floor. Set with the floor at two so that a lone graze, which the bake could only fill with the
        // fallback color, no longer counts as seen, while a face the photos do cover still passes on a few samples.
        float unobserved_patch_share = .28f;
        // Asks the bake's own question of each face instead: sample points spread over the face at the texel size, each
        // tested the way a texel is, where the four corners of the pixel it lands in all hold a depth of the surface.
        // A face is unseen when no sample of it any of its best views paints, which is what the bake means by a face it
        // could only fill with the fallback color. Unlike the fixed seven points, both the count and the tolerance then
        // follow the pixel footprint: a sample is a texel, so a distant face is judged as coarsely as it is drawn.
        bool unobserved_visibility_texels = false;
        // How many of each face's best views the texel test tries before calling the face unseen. The score already
        // ranks the views that see a face square-on and near first, and a face the photos carry is normally painted by
        // its best one; raising this costs a pass over the face per view.
        int unobserved_visibility_slots = 4;
        float texel_size = 0.f;        // size of a texel on the surface; 0 derives it as a quarter of the voxel
        int texture_size = 4096;       // side of a texture page
        // Unsharp mask applied to every page before it is written, as OpenMVS does: out = in + amount * (in - blur).
        // It restores the edge contrast that resampling and JPEG give up; 0 writes the pages untouched.
        float texture_sharpen = .5f;
        // OpenMVS's local seam leveling, as a page-space option beside the global leveling: along every seam between
        // two views the border takes the mean of both sides, and the correction diffuses over a 16-texel band.
        bool texture_local_seam_leveling = false;
        // Takes the view chosen for each face its own pixel, without bilinear and without letting the four depth
        // corners veto it; the other views only reject what lies in front. Off reproduces the original sampler:
        // every view is bilinear and all four corners must sit on the surface. Kept to compare the two in one build.
        bool texture_own_pixel_sampling = true;
        // Composes every texel as the mean of the blurred photos over all views plus the detail of the view picked
        // for it, instead of taking the chosen view's photo whole. A photo's exposure, white balance and vignetting
        // then stop turning into a patch per face, which a few-metre triangle makes visible; the chosen view still
        // supplies the fine detail. Off is the original composition.
        bool texture_cross_view_color = true;
        int lod_levels = 6;            // levels of detail per OSGB tile; 1 writes the finest level only
        int texture_width = 0;         // render and photo width limit when baking; 0 = the photos' own
        std::string from_mesh;         // a PLY to bake instead of extracting the surface, UTF-8
        // Where the baked pages wait until the writers embed them. They are several GB, so this belongs on the volume
        // with room for them; empty uses the system temp directory.
        std::filesystem::path page_scratch_dir;
        MeshFileFormat file_format = MeshFileFormat::Ply;
        bool invert_mask = false;
        float mask_threshold = .5f;
        // The truncation is this many pixel footprints at the sampled depth, so it narrows near the
        // cameras and widens away from them instead of staying one world length for every distance.
        float adaptive_band_pixels = 4.f;

        // A band of under four voxels opens holes on surfaces seen at grazing angles.
        [[nodiscard]] float band() const { return truncation > 0.f ? truncation : std::max(.06f, 4.f * voxel_size); }
    };

} // namespace lfs::core
