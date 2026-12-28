/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "training/partition/block_camera_assigner.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_set>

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

        // Single-block trivial fast path.
        if (num_blocks == 1u) {
            summary.block_camera_indices[0].resize(num_cams);
            std::iota(summary.block_camera_indices[0].begin(), summary.block_camera_indices[0].end(), std::size_t{0});
            summary.avg_blocks_per_camera = 1.0;
            summary.max_blocks_per_camera_observed = 1u;
            summary.min_cameras_in_any_block = num_cams;
            summary.max_cameras_in_any_block = num_cams;
            return summary;
        }

        std::vector<CameraPoseInfo> poses(num_cams);
        for (std::size_t ci = 0; ci < num_cams; ++ci) {
            if (cameras[ci]) {
                poses[ci] = extract_camera_pose(*cameras[ci]);
            }
        }

        // Stride-sample up to ~16K representative 3D points for fast O(N_cam * K) coverage scoring.
        constexpr std::size_t kMaxTestPoints = 16384u;
        std::vector<std::vector<glm::dvec3>> block_pts(num_blocks);
        if (!scene_sample_points.empty()) {
            const std::size_t stride = std::max<std::size_t>(1u, scene_sample_points.size() / kMaxTestPoints);
            for (std::size_t i = 0; i < scene_sample_points.size(); i += stride) {
                const auto& p = scene_sample_points[i];
                for (std::size_t bi = 0; bi < num_blocks; ++bi) {
                    if (plan.blocks[bi].contains_halo_point(p)) {
                        block_pts[bi].push_back(p);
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

        const double max_range = std::max(5.0, config.max_range_m);
        const double max_range_sq = max_range * max_range;
        const std::size_t effective_max_blocks =
            std::max<std::size_t>(1u, plan.has_z_split ? std::max<std::size_t>(config.max_blocks_per_camera, 6u)
                                                       : config.max_blocks_per_camera);

        struct BlockCandidate {
            std::size_t block_idx = 0;
            double score = 0.0;
        };

        std::vector<std::size_t> blocks_per_cam(num_cams, 0u);
        for (std::size_t ci = 0; ci < num_cams; ++ci) {
            const auto& pose = poses[ci];
            if (!pose.valid) {
                continue;
            }
            std::vector<BlockCandidate> candidates;
            double total_vis_frac = 0.0;
            std::vector<double> vis_frac(num_blocks, 0.0);
            std::vector<double> dist_sq_halo(num_blocks, std::numeric_limits<double>::infinity());

            for (std::size_t bi = 0; bi < num_blocks; ++bi) {
                const auto& blk = plan.blocks[bi];
                const double d2 = point_to_aabb_dist_sq(pose.center, blk.halo_min, blk.halo_max);
                dist_sq_halo[bi] = d2;
                if (d2 > max_range_sq) {
                    continue;
                }
                std::size_t hits = 0;
                for (const auto& pt : block_pts[bi]) {
                    const glm::dvec3 v = pt - pose.center;
                    const double r2 = glm::dot(v, v);
                    if (r2 > max_range_sq || r2 < 1e-8) {
                        continue;
                    }
                    const double cos_a = glm::dot(v, pose.forward) / std::sqrt(r2);
                    if (cos_a >= pose.cos_half_fov) {
                        ++hits;
                    }
                }
                vis_frac[bi] = (!block_pts[bi].empty())
                                   ? (static_cast<double>(hits) / static_cast<double>(block_pts[bi].size()))
                                   : 0.0;
                total_vis_frac += vis_frac[bi];
            }

            for (std::size_t bi = 0; bi < num_blocks; ++bi) {
                if (dist_sq_halo[bi] > max_range_sq) {
                    continue;
                }
                const auto& blk = plan.blocks[bi];
                const bool in_core = blk.owns_core_point(pose.center) &&
                                     pose.center.x >= blk.core_min.x && pose.center.x <= blk.core_max.x &&
                                     pose.center.y >= blk.core_min.y && pose.center.y <= blk.core_max.y &&
                                     pose.center.z >= blk.core_min.z && pose.center.z <= blk.core_max.z;
                const bool in_halo = blk.contains_halo_point(pose.center);
                const double vis_share =
                    (total_vis_frac > 0.0) ? (vis_frac[bi] / total_vis_frac) : 0.0;
                if (!in_core && !in_halo && vis_share < config.tau_vis) {
                    continue;
                }
                const glm::dvec3 core_center = 0.5 * (blk.core_min + blk.core_max);
                const double dist_core = glm::length(pose.center - core_center);
                const double score =
                    (in_core ? 10.0 : (in_halo ? 3.0 : 0.0)) +
                    2.0 * vis_share +
                    1.0 / (1.0 + dist_core * 0.05);
                candidates.push_back({bi, score});
            }

            // If camera was far from all halos (> max_range_m), still bind it to its single closest block
            // so no registered camera is silently dropped.
            if (candidates.empty()) {
                std::size_t best_bi = 0;
                double best_d2 = std::numeric_limits<double>::infinity();
                for (std::size_t bi = 0; bi < num_blocks; ++bi) {
                    const double d2 = point_to_aabb_dist_sq(pose.center, plan.blocks[bi].core_min, plan.blocks[bi].core_max);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_bi = bi;
                    }
                }
                candidates.push_back({best_bi, 1.0});
            }

            std::sort(candidates.begin(), candidates.end(), [](const BlockCandidate& a, const BlockCandidate& b) {
                if (a.score != b.score) return a.score > b.score;
                return a.block_idx < b.block_idx;
            });
            const std::size_t keep = std::min(candidates.size(), effective_max_blocks);
            for (std::size_t k = 0; k < keep; ++k) {
                summary.block_camera_indices[candidates[k].block_idx].push_back(ci);
            }
            blocks_per_cam[ci] = keep;
        }

        // Guarantee every block has at least min(min_cameras_per_block, num_cams) cameras.
        const std::size_t min_req = std::min(config.min_cameras_per_block, num_cams);
        for (std::size_t bi = 0; bi < num_blocks; ++bi) {
            auto& assigned = summary.block_camera_indices[bi];
            if (assigned.size() < min_req) {
                std::unordered_set<std::size_t> present(assigned.begin(), assigned.end());
                std::vector<std::pair<double, std::size_t>> ranked;
                ranked.reserve(num_cams);
                const glm::dvec3 core_center = 0.5 * (plan.blocks[bi].core_min + plan.blocks[bi].core_max);
                for (std::size_t ci = 0; ci < num_cams; ++ci) {
                    if (present.contains(ci) || !poses[ci].valid) {
                        continue;
                    }
                    const double d2 = point_to_aabb_dist_sq(poses[ci].center, plan.blocks[bi].core_min, plan.blocks[bi].core_max) +
                                      1e-3 * glm::dot(poses[ci].center - core_center, poses[ci].center - core_center);
                    ranked.emplace_back(d2, ci);
                }
                std::sort(ranked.begin(), ranked.end());
                for (const auto& [_, ci] : ranked) {
                    if (assigned.size() >= min_req) {
                        break;
                    }
                    assigned.push_back(ci);
                    ++blocks_per_cam[ci];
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
                                static_cast<std::size_t>(std::floor(k * step)));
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
        for (std::size_t c : blocks_per_cam) {
            max_bpc = std::max(max_bpc, c);
        }
        summary.avg_blocks_per_camera = static_cast<double>(total_assigns) / static_cast<double>(num_cams);
        summary.max_blocks_per_camera_observed = max_bpc;
        summary.min_cameras_in_any_block = (min_block == std::numeric_limits<std::size_t>::max()) ? 0u : min_block;
        summary.max_cameras_in_any_block = max_block;
        return summary;
    }

} // namespace geosun::splat::training::partition
