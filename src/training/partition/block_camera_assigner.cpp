/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "training/partition/block_camera_assigner.hpp"

#include "core/cuda/memory_arena.hpp"
#include "core/logger.hpp"
#include "core/splat_data.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "training/partition/visibility_histogram.cuh"
#include "training/rasterization/gsplat_rasterizer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>

namespace geosun::splat::training::partition {

    namespace {

        struct CameraPoseInfo {
            glm::dvec3 center{0.0};
            glm::dvec3 forward{0.0, 0.0, 1.0};
            double cos_half_fov = -0.15; // ~197 deg fisheye default
            bool valid = false;
        };

        [[nodiscard]] double point_to_aabb_dist_sq(
            const glm::dvec3& p,
            const glm::dvec3& bmin,
            const glm::dvec3& bmax) noexcept {
            const double dx = (p.x < bmin.x) ? (bmin.x - p.x) : ((p.x > bmax.x) ? (p.x - bmax.x) : 0.0);
            const double dy = (p.y < bmin.y) ? (bmin.y - p.y) : ((p.y > bmax.y) ? (p.y - bmax.y) : 0.0);
            const double dz = (p.z < bmin.z) ? (bmin.z - p.z) : ((p.z > bmax.z) ? (p.z - bmax.z) : 0.0);
            return dx * dx + dy * dy + dz * dz;
        }

        [[nodiscard]] CameraPoseInfo extract_camera_pose(const core::Camera& cam) {
            CameraPoseInfo info;
            const auto pos = cam.cam_position().to(core::DataType::Float32).cpu().contiguous();
            const auto R = cam.R().to(core::DataType::Float32).cpu().contiguous();
            if (!pos.is_valid() || pos.numel() < 3u || !R.is_valid() || R.numel() < 9u) {
                return info;
            }
            const float* pp = pos.ptr<float>();
            const float* pr = R.ptr<float>();
            info.center = glm::dvec3(pp[0], pp[1], pp[2]);
            // OpenCV camera forward (+Z_cam) in world coordinates is row 2 of R (world-to-cam).
            info.forward = glm::dvec3(pr[6], pr[7], pr[8]);
            const double len = glm::length(info.forward);
            if (len > 1e-6) {
                info.forward /= len;
            } else {
                info.forward = glm::dvec3(0.0, 0.0, 1.0);
            }
            const auto model = cam.camera_model_type();
            if (model == core::CameraModelType::EQUIRECTANGULAR) {
                info.cos_half_fov = -1.0;
            } else if (model == core::CameraModelType::FISHEYE ||
                       model == core::CameraModelType::THIN_PRISM_FISHEYE) {
                info.cos_half_fov = -0.18; // ~200 deg dual-fisheye
            } else {
                const double w = std::max(1.0, static_cast<double>(cam.camera_width()));
                const double h = std::max(1.0, static_cast<double>(cam.camera_height()));
                const double f = std::max(1.0, static_cast<double>(std::min(cam.focal_x(), cam.focal_y())));
                const double half_diag = 0.5 * std::hypot(w, h);
                const double half_angle = std::atan(half_diag / f);
                info.cos_half_fov = std::cos(std::min(3.10, half_angle + 0.10));
            }
            info.valid = std::isfinite(info.center.x) && std::isfinite(info.center.y) &&
                         std::isfinite(info.center.z);
            return info;
        }

        [[nodiscard]] double compute_median_block_xy_span(const PartitionPlan& plan) {
            std::vector<double> spans;
            spans.reserve(plan.blocks.size());
            for (const auto& b : plan.blocks) {
                const double sx = std::max(0.0, b.core_max.x - b.core_min.x);
                const double sy = std::max(0.0, b.core_max.y - b.core_min.y);
                spans.push_back(0.5 * (sx + sy));
            }
            if (spans.empty()) {
                return 0.0;
            }
            std::sort(spans.begin(), spans.end());
            const std::size_t mid = spans.size() / 2u;
            if ((spans.size() & 1u) == 0u) {
                return 0.5 * (spans[mid - 1u] + spans[mid]);
            }
            return spans[mid];
        }

        [[nodiscard]] double derive_auto_max_range_m(const PartitionPlan& plan) {
            const double d_ref = std::clamp(0.75 * compute_median_block_xy_span(plan), 15.0, 50.0);
            return std::clamp(2.5 * d_ref, 50.0, 150.0);
        }

        [[nodiscard]] CameraAssignmentSummary make_single_block_summary(const std::size_t num_cams) {
            CameraAssignmentSummary summary;
            summary.block_camera_indices.resize(1u);
            summary.block_camera_indices[0].resize(num_cams);
            std::iota(summary.block_camera_indices[0].begin(), summary.block_camera_indices[0].end(), std::size_t{0});
            summary.avg_blocks_per_camera = 1.0;
            summary.max_blocks_per_camera_observed = 1u;
            summary.min_cameras_in_any_block = num_cams;
            summary.max_cameras_in_any_block = num_cams;
            return summary;
        }

        [[nodiscard]] constexpr int round_up_8(const int v) noexcept {
            return ((v + 7) / 8) * 8;
        }

        [[nodiscard]] std::pair<int, int> compute_initial_render_dims(
            const int cam_w,
            const int cam_h,
            const int max_width) noexcept {
            const int safe_cw = std::max(1, cam_w);
            const int safe_ch = std::max(1, cam_h);
            const int orig_max = std::max(safe_cw, safe_ch);
            const int target_max = std::clamp(max_width, 64, std::max(64, orig_max));
            const double scale = static_cast<double>(target_max) / static_cast<double>(orig_max);
            const int rw = std::max(64, round_up_8(static_cast<int>(std::lround(static_cast<double>(safe_cw) * scale))));
            const int rh = std::max(64, round_up_8(static_cast<int>(std::lround(static_cast<double>(safe_ch) * scale))));
            return {rw, rh};
        }

        class CameraDimsGuard {
        public:
            explicit CameraDimsGuard(core::Camera& cam) noexcept
                : cam_(cam),
                  orig_w_(cam.image_width()),
                  orig_h_(cam.image_height()),
                  orig_loaded_(cam.image_size_loaded()) {}

            ~CameraDimsGuard() noexcept {
                cam_.restore_image_dimensions(orig_w_, orig_h_, orig_loaded_);
            }

            CameraDimsGuard(const CameraDimsGuard&) = delete;
            CameraDimsGuard& operator=(const CameraDimsGuard&) = delete;

        private:
            core::Camera& cam_;
            int orig_w_ = 0;
            int orig_h_ = 0;
            bool orig_loaded_ = false;
        };

        class ArenaFrameGuard {
        public:
            ArenaFrameGuard(core::RasterizerMemoryArena& arena, const uint64_t frame_id, cudaStream_t stream) noexcept
                : arena_(arena), frame_id_(frame_id), stream_(stream) {}

            ~ArenaFrameGuard() noexcept {
                release();
            }

            void release() noexcept {
                if (active_) {
                    arena_.end_frame(frame_id_, stream_);
                    active_ = false;
                }
            }

            ArenaFrameGuard(const ArenaFrameGuard&) = delete;
            ArenaFrameGuard& operator=(const ArenaFrameGuard&) = delete;

        private:
            core::RasterizerMemoryArena& arena_;
            uint64_t frame_id_ = 0;
            cudaStream_t stream_ = nullptr;
            bool active_ = true;
        };

        class RasterCacheGuard {
        public:
            RasterCacheGuard() = default;
            ~RasterCacheGuard() noexcept {
                cleanup();
            }

            void mark_pending(cudaStream_t stream) noexcept {
                last_stream_ = stream;
                has_pending_work_ = true;
            }

            void mark_synced() noexcept {
                has_pending_work_ = false;
            }

            void cleanup() noexcept {
                if (!cleaned_) {
                    if (has_pending_work_) {
                        (void)cudaStreamSynchronize(last_stream_);
                        has_pending_work_ = false;
                    }
                    (void)release_gsplat_rasterizer_thread_local_caches();
                    cleaned_ = true;
                }
            }

            RasterCacheGuard(const RasterCacheGuard&) = delete;
            RasterCacheGuard& operator=(const RasterCacheGuard&) = delete;

        private:
            cudaStream_t last_stream_ = nullptr;
            bool has_pending_work_ = false;
            bool cleaned_ = false;
        };

        struct RankedNonCore {
            std::size_t block_idx = 0;
            double vis_share = 0.0;
            double cov_share = 0.0;
            double dist_core = 0.0;
        };

        void finalize_and_summarize_assignments(
            const PartitionPlan& plan,
            const std::vector<CameraPoseInfo>& poses,
            const std::vector<double>& vis_shares, // [num_cams * num_blocks]
            const BlockCameraAssignerConfig& config,
            std::vector<std::size_t>& blocks_per_cam,
            CameraAssignmentSummary& summary) {
            const std::size_t num_blocks = plan.blocks.size();
            const std::size_t num_cams = poses.size();
            const std::size_t min_req = std::min(config.min_cameras_per_block, num_cams);

            struct TopUpCandidate {
                double vis_share = 0.0;
                double core_dist_sq = 0.0;
                std::size_t cam_idx = 0;
            };

            for (std::size_t bi = 0; bi < num_blocks; ++bi) {
                auto& assigned = summary.block_camera_indices[bi];
                std::sort(assigned.begin(), assigned.end());
                assigned.erase(std::unique(assigned.begin(), assigned.end()), assigned.end());

                if (assigned.size() < min_req) {
                    std::unordered_set<std::size_t> present(assigned.begin(), assigned.end());
                    std::vector<TopUpCandidate> ranked;
                    ranked.reserve(num_cams);
                    const glm::dvec3 core_center = 0.5 * (plan.blocks[bi].core_min + plan.blocks[bi].core_max);
                    for (std::size_t ci = 0; ci < num_cams; ++ci) {
                        if (present.contains(ci) || !poses[ci].valid) {
                            continue;
                        }
                        const double d2 =
                            point_to_aabb_dist_sq(poses[ci].center, plan.blocks[bi].core_min, plan.blocks[bi].core_max) +
                            1e-3 * glm::dot(poses[ci].center - core_center, poses[ci].center - core_center);
                        ranked.push_back({vis_shares[ci * num_blocks + bi], d2, ci});
                    }
                    std::sort(ranked.begin(), ranked.end(), [](const TopUpCandidate& a, const TopUpCandidate& b) {
                        if (std::abs(a.vis_share - b.vis_share) > 1e-12) {
                            return a.vis_share > b.vis_share;
                        }
                        if (a.core_dist_sq != b.core_dist_sq) {
                            return a.core_dist_sq < b.core_dist_sq;
                        }
                        return a.cam_idx < b.cam_idx;
                    });
                    for (const auto& cand : ranked) {
                        if (assigned.size() >= min_req) {
                            break;
                        }
                        assigned.push_back(cand.cam_idx);
                        ++blocks_per_cam[cand.cam_idx];
                    }
                }

                std::sort(assigned.begin(), assigned.end());
                assigned.erase(std::unique(assigned.begin(), assigned.end()), assigned.end());

                if (config.max_cameras_per_block > 0u && assigned.size() > config.max_cameras_per_block) {
                    // Uniformly stride-thin preserving spatial ordering while never dropping
                    // a camera's last remaining block assignment.
                    std::vector<std::size_t> must_keep;
                    std::vector<std::size_t> droppable;
                    must_keep.reserve(assigned.size());
                    droppable.reserve(assigned.size());
                    for (const std::size_t ci : assigned) {
                        if (blocks_per_cam[ci] <= 1u) {
                            must_keep.push_back(ci);
                        } else {
                            droppable.push_back(ci);
                        }
                    }
                    std::vector<std::size_t> thinned = std::move(must_keep);
                    if (thinned.size() < config.max_cameras_per_block && !droppable.empty()) {
                        const std::size_t slots = config.max_cameras_per_block - thinned.size();
                        if (droppable.size() <= slots) {
                            thinned.insert(thinned.end(), droppable.begin(), droppable.end());
                        } else {
                            std::vector<bool> picked(droppable.size(), false);
                            const double step = static_cast<double>(droppable.size()) / static_cast<double>(slots);
                            for (std::size_t k = 0; k < slots; ++k) {
                                const std::size_t idx = std::min(
                                    droppable.size() - 1u,
                                    static_cast<std::size_t>(std::floor(static_cast<double>(k) * step)));
                                picked[idx] = true;
                                thinned.push_back(droppable[idx]);
                            }
                            for (std::size_t i = 0; i < droppable.size(); ++i) {
                                if (!picked[i] && blocks_per_cam[droppable[i]] > 0u) {
                                    --blocks_per_cam[droppable[i]];
                                }
                            }
                        }
                    } else {
                        for (const std::size_t ci : droppable) {
                            if (blocks_per_cam[ci] > 0u) {
                                --blocks_per_cam[ci];
                            }
                        }
                    }
                    std::sort(thinned.begin(), thinned.end());
                    thinned.erase(std::unique(thinned.begin(), thinned.end()), thinned.end());
                    assigned = std::move(thinned);
                }
            }

            std::size_t total_assigns = 0;
            std::size_t min_block = std::numeric_limits<std::size_t>::max();
            std::size_t max_block = 0;
            for (const auto& v : summary.block_camera_indices) {
                total_assigns += v.size();
                min_block = std::min(min_block, v.size());
                max_block = std::max(max_block, v.size());
            }
            std::size_t max_bpc = 0;
            for (const std::size_t c : blocks_per_cam) {
                max_bpc = std::max(max_bpc, c);
            }
            summary.avg_blocks_per_camera = static_cast<double>(total_assigns) / static_cast<double>(num_cams);
            summary.max_blocks_per_camera_observed = max_bpc;
            summary.min_cameras_in_any_block = (min_block == std::numeric_limits<std::size_t>::max()) ? 0u : min_block;
            summary.max_cameras_in_any_block = max_block;
        }

        void select_blocks_for_camera(
            const PartitionPlan& plan,
            const CameraPoseInfo& pose,
            const std::size_t ci,
            const std::size_t effective_max_blocks,
            const BlockCameraAssignerConfig& config,
            const double* const row_vis_share,
            const double* const row_cov_share, // nullptr for CPU path
            const std::vector<uint8_t>* const row_in_range, // nullptr for rendered path
            std::vector<std::size_t>& blocks_per_cam,
            CameraAssignmentSummary& summary) {
            const std::size_t num_blocks = plan.blocks.size();
            std::vector<std::size_t> selected;
            selected.reserve(effective_max_blocks);
            double cum_vis = 0.0;

            // Rule 1: disjoint owning core block is added unconditionally first.
            std::size_t core_owner = num_blocks;
            for (std::size_t bi = 0; bi < num_blocks; ++bi) {
                if (plan.blocks[bi].owns_core_point(pose.center)) {
                    core_owner = bi;
                    selected.push_back(bi);
                    cum_vis += row_vis_share[bi];
                    break;
                }
            }

            // Rule 2: non-core blocks meeting visibility (and pixel coverage when rendered) thresholds,
            // ranked by vis_share descending until max_blocks or cumulative_vis_stop is reached.
            std::vector<RankedNonCore> candidates;
            candidates.reserve(num_blocks);
            for (std::size_t bi = 0; bi < num_blocks; ++bi) {
                if (bi == core_owner) {
                    continue;
                }
                if (row_in_range != nullptr && (*row_in_range)[bi] == 0u) {
                    continue;
                }
                const double vs = row_vis_share[bi];
                if (vs < config.tau_vis) {
                    continue;
                }
                const double cs = (row_cov_share != nullptr) ? row_cov_share[bi] : 1.0;
                if (row_cov_share != nullptr && cs < config.min_cov_share) {
                    continue;
                }
                const glm::dvec3 core_center = 0.5 * (plan.blocks[bi].core_min + plan.blocks[bi].core_max);
                candidates.push_back({bi, vs, cs, glm::length(pose.center - core_center)});
            }

            std::sort(candidates.begin(), candidates.end(), [](const RankedNonCore& a, const RankedNonCore& b) {
                if (std::abs(a.vis_share - b.vis_share) > 1e-12) {
                    return a.vis_share > b.vis_share;
                }
                if (a.cov_share != b.cov_share) {
                    return a.cov_share > b.cov_share;
                }
                if (a.dist_core != b.dist_core) {
                    return a.dist_core < b.dist_core;
                }
                return a.block_idx < b.block_idx;
            });

            for (const auto& cand : candidates) {
                if (selected.size() >= effective_max_blocks || cum_vis >= config.cumulative_vis_stop) {
                    break;
                }
                selected.push_back(cand.block_idx);
                cum_vis += cand.vis_share;
            }

            // Rule 3 (0-block camera): bind to single block with max vis_share (tie-break nearest core).
            if (selected.empty()) {
                std::size_t best_bi = 0;
                double best_vs = -1.0;
                double best_d2 = std::numeric_limits<double>::infinity();
                for (std::size_t bi = 0; bi < num_blocks; ++bi) {
                    const double vs = row_vis_share[bi];
                    const double d2 = point_to_aabb_dist_sq(
                        pose.center, plan.blocks[bi].core_min, plan.blocks[bi].core_max);
                    const bool better_vs = (vs > best_vs + 1e-12);
                    const bool tie_vs = (std::abs(vs - best_vs) <= 1e-12);
                    if (better_vs || (tie_vs && d2 < best_d2)) {
                        best_vs = vs;
                        best_d2 = d2;
                        best_bi = bi;
                    }
                }
                selected.push_back(best_bi);
            }

            for (const std::size_t bi : selected) {
                summary.block_camera_indices[bi].push_back(ci);
            }
            blocks_per_cam[ci] = selected.size();
        }

    } // namespace

    CameraAssignmentSummary assign_cameras_to_blocks(
        const PartitionPlan& plan,
        const std::span<const std::shared_ptr<core::Camera>> cameras,
        const std::span<const glm::dvec3> scene_sample_points,
        const BlockCameraAssignerConfig& config) {
        CameraAssignmentSummary summary;
        const std::size_t num_blocks = plan.blocks.size();
        const std::size_t num_cams = cameras.size();
        summary.block_camera_indices.resize(num_blocks);
        if (num_blocks == 0u || num_cams == 0u) {
            return summary;
        }
        if (num_blocks == 1u) {
            return make_single_block_summary(num_cams);
        }

        std::vector<CameraPoseInfo> poses(num_cams);
        for (std::size_t ci = 0; ci < num_cams; ++ci) {
            if (cameras[ci]) {
                poses[ci] = extract_camera_pose(*cameras[ci]);
            }
        }

        // Stride-sample up to ~16K representative 3D points owned disjointly by core blocks
        // so camera-normalized visibility shares are not double-counted in overlapping halos.
        constexpr std::size_t kMaxTestPoints = 16384u;
        std::vector<std::vector<glm::dvec3>> block_pts(num_blocks);
        if (!scene_sample_points.empty()) {
            const std::size_t stride = std::max<std::size_t>(1u, scene_sample_points.size() / kMaxTestPoints);
            for (std::size_t i = 0; i < scene_sample_points.size(); i += stride) {
                const auto& p = scene_sample_points[i];
                for (std::size_t bi = 0; bi < num_blocks; ++bi) {
                    if (plan.blocks[bi].owns_core_point(p)) {
                        block_pts[bi].push_back(p);
                        break;
                    }
                }
            }
        }
        // Fallback: if a block has no sample points, synthesize 8 core corners + center so
        // visibility scoring always works cleanly.
        for (std::size_t bi = 0; bi < num_blocks; ++bi) {
            if (!block_pts[bi].empty()) {
                continue;
            }
            const auto& b = plan.blocks[bi];
            block_pts[bi].push_back(0.5 * (b.core_min + b.core_max));
            for (int corner = 0; corner < 8; ++corner) {
                block_pts[bi].emplace_back(
                    (corner & 1) ? b.core_max.x : b.core_min.x,
                    (corner & 2) ? b.core_max.y : b.core_min.y,
                    (corner & 4) ? b.core_max.z : b.core_min.z);
            }
        }

        const double max_range = (config.max_range_m > 0.0)
                                     ? std::max(5.0, config.max_range_m)
                                     : derive_auto_max_range_m(plan);
        const double max_range_sq = max_range * max_range;
        const std::size_t effective_max_blocks =
            std::max<std::size_t>(1u, plan.has_z_split ? std::max<std::size_t>(config.max_blocks_per_camera, 6u)
                                                       : config.max_blocks_per_camera);

        std::vector<double> vis_shares(num_cams * num_blocks, 0.0);
        std::vector<std::size_t> blocks_per_cam(num_cams, 0u);
        std::vector<double> hits(num_blocks, 0.0);
        std::vector<uint8_t> in_range(num_blocks, 0u);

        for (std::size_t ci = 0; ci < num_cams; ++ci) {
            const auto& pose = poses[ci];
            if (!pose.valid) {
                continue;
            }
            double total_hits = 0.0;
            for (std::size_t bi = 0; bi < num_blocks; ++bi) {
                const auto& blk = plan.blocks[bi];
                const double d2 = point_to_aabb_dist_sq(pose.center, blk.halo_min, blk.halo_max);
                in_range[bi] = (d2 <= max_range_sq) ? 1u : 0u;
                hits[bi] = 0.0;
                if (in_range[bi] == 0u) {
                    continue;
                }
                std::size_t count = 0u;
                for (const auto& pt : block_pts[bi]) {
                    const glm::dvec3 v = pt - pose.center;
                    const double r2 = glm::dot(v, v);
                    if (r2 > max_range_sq || r2 < 1e-8) {
                        continue;
                    }
                    const double cos_a = glm::dot(v, pose.forward) / std::sqrt(r2);
                    if (cos_a >= pose.cos_half_fov) {
                        ++count;
                    }
                }
                hits[bi] = static_cast<double>(count);
                total_hits += hits[bi];
            }

            double* const row_vs = vis_shares.data() + ci * num_blocks;
            if (total_hits > 0.0) {
                for (std::size_t bi = 0; bi < num_blocks; ++bi) {
                    row_vs[bi] = hits[bi] / total_hits;
                }
            }

            select_blocks_for_camera(
                plan, pose, ci, effective_max_blocks, config,
                row_vs, nullptr, &in_range, blocks_per_cam, summary);
        }

        finalize_and_summarize_assignments(plan, poses, vis_shares, config, blocks_per_cam, summary);
        return summary;
    }

    std::expected<CameraAssignmentSummary, std::string> assign_cameras_to_blocks_rendered(
        const PartitionPlan& plan,
        const std::span<const std::shared_ptr<core::Camera>> cameras,
        core::SplatData& coarse_model,
        const BlockCameraAssignerConfig& config,
        const std::stop_token stop) {
        const std::size_t num_blocks = plan.blocks.size();
        const std::size_t num_cams = cameras.size();
        if (num_blocks == 0u || num_cams == 0u) {
            CameraAssignmentSummary empty;
            empty.block_camera_indices.resize(num_blocks);
            return empty;
        }
        if (num_blocks == 1u) {
            return make_single_block_summary(num_cams);
        }

        int device_count = 0;
        const cudaError_t dev_err = cudaGetDeviceCount(&device_count);
        if (dev_err != cudaSuccess || device_count <= 0) {
            return std::unexpected(
                "assign_cameras_to_blocks_rendered: no CUDA device available");
        }

        const std::size_t num_splats = coarse_model.size();
        if (num_splats == 0u) {
            return std::unexpected(
                "assign_cameras_to_blocks_rendered: coarse model is empty");
        }
        if (num_splats > std::numeric_limits<uint32_t>::max() ||
            num_blocks > std::numeric_limits<uint32_t>::max()) {
            return std::unexpected(
                "assign_cameras_to_blocks_rendered: model or block count exceeds uint32 range");
        }
        if (num_cams > std::numeric_limits<std::size_t>::max() / num_blocks) {
            return std::unexpected(
                "assign_cameras_to_blocks_rendered: camera-block histogram size overflow");
        }

        auto means_gpu = coarse_model.get_means();
        if (!means_gpu.is_valid() || means_gpu.device() != core::Device::CUDA) {
            return std::unexpected(
                "assign_cameras_to_blocks_rendered: coarse model means must be valid CUDA storage");
        }

        std::vector<CameraPoseInfo> poses(num_cams);
        std::size_t max_pixels = 0u;
        for (std::size_t ci = 0; ci < num_cams; ++ci) {
            if (!cameras[ci]) {
                continue;
            }
            if (cameras[ci]->camera_width() <= 0 || cameras[ci]->camera_height() <= 0) {
                return std::unexpected(
                    "assign_cameras_to_blocks_rendered: camera " + std::to_string(ci) +
                    " has invalid non-positive dimensions");
            }
            poses[ci] = extract_camera_pose(*cameras[ci]);
            const auto [rw, rh] = compute_initial_render_dims(
                cameras[ci]->camera_width(),
                cameras[ci]->camera_height(),
                config.assign_render_max_width);
            max_pixels = std::max(max_pixels, static_cast<std::size_t>(rw) * static_cast<std::size_t>(rh));
        }
        if (max_pixels == 0u) {
            CameraAssignmentSummary empty;
            empty.block_camera_indices.resize(num_blocks);
            return empty;
        }

        // Map each coarse splat once on CPU to its disjoint owning block core (or -1 if exterior).
        auto means_cpu = means_gpu.to(core::DataType::Float32).cpu().contiguous();
        if (!means_cpu.is_valid() || means_cpu.numel() < num_splats * 3u) {
            return std::unexpected(
                "assign_cameras_to_blocks_rendered: failed to copy coarse model means to CPU");
        }
        const float* const means_ptr = means_cpu.ptr<float>();
        std::vector<int32_t> host_splat_block_id(num_splats, -1);
        for (std::size_t i = 0; i < num_splats; ++i) {
            const glm::dvec3 p(
                means_ptr[i * 3u + 0u],
                means_ptr[i * 3u + 1u],
                means_ptr[i * 3u + 2u]);
            for (std::size_t bi = 0; bi < num_blocks; ++bi) {
                if (plan.blocks[bi].owns_core_point(p)) {
                    host_splat_block_id[i] = static_cast<int32_t>(bi);
                    break;
                }
            }
        }

        const double d_ref = std::clamp(0.75 * compute_median_block_xy_span(plan), 15.0, 50.0);
        const double effective_max_range =
            (config.max_range_m > 0.0) ? config.max_range_m : std::clamp(2.5 * d_ref, 50.0, 150.0);

        const std::size_t hist_elems = num_cams * num_blocks;
        std::vector<float> host_weights(hist_elems, 0.0f);
        std::vector<uint32_t> host_hits(hist_elems, 0u);
        std::vector<uint32_t> host_valid(num_cams, 0u);

        try {
            auto splat_block_id_gpu = core::Tensor::from_vector(
                host_splat_block_id, {num_splats}, core::Device::CUDA);
            auto block_weights_gpu = core::Tensor::empty(
                {hist_elems}, core::Device::CUDA, core::DataType::Float32);
            auto block_hits_gpu = core::Tensor::empty(
                {hist_elems}, core::Device::CUDA, core::DataType::UInt32);
            auto valid_pixels_gpu = core::Tensor::empty(
                {num_cams}, core::Device::CUDA, core::DataType::UInt32);
            auto median_depth_buf = core::Tensor::empty(
                {max_pixels}, core::Device::CUDA, core::DataType::Float32);
            auto bg_color = core::Tensor::zeros({3}, core::Device::CUDA, core::DataType::Float32);

            const cudaStream_t init_stream =
                core::getCurrentCUDAStream() ? core::getCurrentCUDAStream() : means_gpu.stream();
            splat_block_id_gpu.sync_to_stream(init_stream);
            block_weights_gpu.set_stream(init_stream);
            block_hits_gpu.set_stream(init_stream);
            valid_pixels_gpu.set_stream(init_stream);
            median_depth_buf.set_stream(init_stream);
            bg_color.set_stream(init_stream);
            auto& arena = core::GlobalArenaManager::instance().get_arena();
            RasterCacheGuard cache_guard;
            cache_guard.mark_pending(init_stream);
            if (cudaMemsetAsync(block_weights_gpu.ptr<float>(), 0, hist_elems * sizeof(float), init_stream) != cudaSuccess ||
                cudaMemsetAsync(block_hits_gpu.data_ptr(), 0, hist_elems * sizeof(uint32_t), init_stream) != cudaSuccess ||
                cudaMemsetAsync(valid_pixels_gpu.data_ptr(), 0, num_cams * sizeof(uint32_t), init_stream) != cudaSuccess) {
                return std::unexpected(
                    "assign_cameras_to_blocks_rendered: failed to zero GPU visibility histogram buffers");
            }

            bool first_render = true;
            bool warned_tile_batch_retry = false;
            cudaStream_t last_stream = init_stream;

            for (std::size_t ci = 0; ci < num_cams; ++ci) {
                if ((ci & 63u) == 0u && stop.stop_requested()) {
                    return std::unexpected("assign_cameras_to_blocks_rendered: cancelled");
                }
                if (!cameras[ci] || !poses[ci].valid) {
                    continue;
                }

                core::Camera& cam = *cameras[ci];
                CameraDimsGuard dims_guard(cam);
                auto [rw, rh] = compute_initial_render_dims(
                    cam.camera_width(), cam.camera_height(), config.assign_render_max_width);

                while (rw >= 64 && rh >= 64) {
                    cam.set_image_dimensions(rw, rh);
                    const ChunkCullMode cull_mode =
                        first_render ? ChunkCullMode::BuildIfMissing : ChunkCullMode::ReadOnly;
                    auto fwd = gsplat_rasterize_forward(
                        cam, coarse_model, bg_color,
                        0, 0, 0, 0,
                        1.0f,
                        GsplatRenderMode::D,
                        /*use_gut=*/true,
                        {}, {},
                        median_depth_buf.ptr<float>(),
                        8,
                        /*enable_sb=*/false,
                        0.0f,
                        /*allow_speculative=*/true,
                        0,
                        cull_mode);
                    if (!fwd) {
                        return std::unexpected(
                            "assign_cameras_to_blocks_rendered: gsplat_rasterize_forward failed on camera " +
                            std::to_string(ci) + ": " + fwd.error());
                    }
                    first_render = false;

                    auto& ctx = fwd->second;
                    ArenaFrameGuard frame_guard(arena, ctx.frame_id, ctx.stream);
                    last_stream = ctx.stream;
                    median_depth_buf.set_stream(ctx.stream);
                    cache_guard.mark_pending(ctx.stream);

                    if (!ctx.batches.empty() || (ctx.n_isects > 0 && ctx.flatten_ids_ptr == nullptr)) {
                        frame_guard.release();
                        if (std::max(rw, rh) <= 64) {
                            return std::unexpected(
                                "assign_cameras_to_blocks_rendered: rasterizer triggered tile batching fallback even at 64px");
                        }
                        const int next_rw = std::max(64, round_up_8(rw / 2));
                        const int next_rh = std::max(64, round_up_8(rh / 2));
#ifndef GSPLAT_DELIVERY_MODE
                        if (!warned_tile_batch_retry) {
                            LOG_WARN("Partition camera assignment hit tile-batching fallback at {}x{} (camera {}); retrying at {}x{}",
                                     rw, rh, ci, next_rw, next_rh);
                            warned_tile_batch_retry = true;
                        }
#else
                        (void)warned_tile_batch_retry;
#endif
                        rw = next_rw;
                        rh = next_rh;
                        continue;
                    }

                    if (ctx.n_isects > 0 && ctx.median_ids_ptr != nullptr) {
                        splat_block_id_gpu.sync_to_stream(ctx.stream);
                        // Rehome mutable histogram buffers so cross-stream writes stay ordered.
                        block_weights_gpu.set_stream(ctx.stream);
                        block_hits_gpu.set_stream(ctx.stream);
                        valid_pixels_gpu.set_stream(ctx.stream);
                        launch_accumulate_block_visibility_histogram(
                            ctx.median_ids_ptr,
                            median_depth_buf.ptr<float>(),
                            ctx.flatten_ids_ptr,
                            ctx.vis_gids_ptr,
                            splat_block_id_gpu.ptr<int32_t>(),
                            ctx.n_isects,
                            static_cast<uint32_t>(num_splats),
                            static_cast<uint32_t>(rw) * static_cast<uint32_t>(rh),
                            static_cast<uint32_t>(num_blocks),
                            static_cast<float>(d_ref),
                            static_cast<float>(effective_max_range),
                            block_weights_gpu.ptr<float>() + ci * num_blocks,
                            static_cast<uint32_t*>(block_hits_gpu.data_ptr()) + ci * num_blocks,
                            static_cast<uint32_t*>(valid_pixels_gpu.data_ptr()) + ci,
                            ctx.stream);
                    }
                    frame_guard.release();
                    break;
                }
            }

            block_weights_gpu.sync_to_stream(last_stream);
            block_hits_gpu.sync_to_stream(last_stream);
            valid_pixels_gpu.sync_to_stream(last_stream);
            cudaError_t copy_err = cudaMemcpyAsync(
                host_weights.data(), block_weights_gpu.ptr<float>(),
                hist_elems * sizeof(float), cudaMemcpyDeviceToHost, last_stream);
            if (copy_err == cudaSuccess) {
                copy_err = cudaMemcpyAsync(
                    host_hits.data(), block_hits_gpu.data_ptr(),
                    hist_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost, last_stream);
            }
            if (copy_err == cudaSuccess) {
                copy_err = cudaMemcpyAsync(
                    host_valid.data(), valid_pixels_gpu.data_ptr(),
                    num_cams * sizeof(uint32_t), cudaMemcpyDeviceToHost, last_stream);
            }
            if (copy_err == cudaSuccess) {
                copy_err = cudaStreamSynchronize(last_stream);
                cache_guard.mark_synced();
            }
            cache_guard.cleanup();
            if (copy_err != cudaSuccess) {
                return std::unexpected(
                    std::string("assign_cameras_to_blocks_rendered: histogram D2H copy failed: ") +
                    cudaGetErrorString(copy_err));
            }
        } catch (const std::exception& ex) {
            return std::unexpected(
                std::string("assign_cameras_to_blocks_rendered: ") + ex.what());
        }

        CameraAssignmentSummary summary;
        summary.block_camera_indices.resize(num_blocks);
        const std::size_t effective_max_blocks =
            std::max<std::size_t>(1u, plan.has_z_split ? std::max<std::size_t>(config.max_blocks_per_camera, 6u)
                                                       : config.max_blocks_per_camera);

        std::vector<double> vis_shares(hist_elems, 0.0);
        std::vector<double> row_cov(num_blocks, 0.0);
        std::vector<std::size_t> blocks_per_cam(num_cams, 0u);

        for (std::size_t ci = 0; ci < num_cams; ++ci) {
            if (!poses[ci].valid) {
                continue;
            }
            const float* const row_w = host_weights.data() + ci * num_blocks;
            const uint32_t* const row_h = host_hits.data() + ci * num_blocks;
            double in_plan_w = 0.0;
            for (std::size_t bi = 0; bi < num_blocks; ++bi) {
                in_plan_w += static_cast<double>(row_w[bi]);
            }
            const double denom_w = std::max(in_plan_w, 1e-6);
            const double denom_px = static_cast<double>(std::max<uint32_t>(host_valid[ci], 1u));
            double* const row_vs = vis_shares.data() + ci * num_blocks;
            for (std::size_t bi = 0; bi < num_blocks; ++bi) {
                row_vs[bi] = static_cast<double>(row_w[bi]) / denom_w;
                row_cov[bi] = static_cast<double>(row_h[bi]) / denom_px;
            }

            select_blocks_for_camera(
                plan, poses[ci], ci, effective_max_blocks, config,
                row_vs, row_cov.data(), nullptr, blocks_per_cam, summary);
        }

        finalize_and_summarize_assignments(plan, poses, vis_shares, config, blocks_per_cam, summary);
        return summary;
    }

} // namespace geosun::splat::training::partition
