/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/parameters.hpp"

#include "partition.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace lfs::app {

    // UI/CLI knobs for one partitioned training run.
    struct PartitionRunSettings {
        int parts = 0;                 // 0 = derive part count from max_images
        int max_images = 600;
        // Each part's gaussian budget is max_cap * point share * budget_scale.
        // Parts carry overlap and unobserved regions the merge discards, so a
        // straight proportional split would under-allocate.
        float budget_scale = 3.0f;
        std::string method = "viewgraph";  // viewgraph | graph | voronoi
        std::string source = "auto";       // auto | tracks | projection | proximity
        float ring_fraction = 0.1f;
        int ring_min_points = 20;
        bool copy_images = false;          // hard-link images/sidecars by default
        bool region_masks = false;         // bake spirula-style region masks
        bool export_parts = true;          // keep disjoint per-part PLYs for viewing
        bool keep_work = true;             // keep <output>/_partition scratch
    };

    struct PartitionPartInfo {
        int index = -1;
        std::filesystem::path dataset;   // prepared part dataset
        std::filesystem::path output;    // per-part training output
        std::filesystem::path ply;       // part PLY used by the merge
        int max_cap = 0;                 // per-part gaussian budget
        int64_t seed_points = 0;
        int frame_count = 0;
    };

    // Owns the scene partition and the prepared part datasets of one run.
    // prepare() and merge() do CPU/IO work and are safe to call from a worker
    // thread; the rest is read-only.
    class PartitionRun {
    public:
        PartitionRun() = default;
        ~PartitionRun();

        PartitionRun(const PartitionRun&) = delete;
        PartitionRun& operator=(const PartitionRun&) = delete;

        bool prepare(const lfs::core::param::TrainingParameters& base,
                     const PartitionRunSettings& settings,
                     std::string& error);

        [[nodiscard]] bool ready() const noexcept { return !parts_.empty(); }
        [[nodiscard]] const std::vector<PartitionPartInfo>& parts() const noexcept { return parts_; }
        [[nodiscard]] const std::filesystem::path& workDir() const noexcept { return work_dir_; }
        [[nodiscard]] const std::filesystem::path& partitionJson() const noexcept {
            return partition_json_;
        }
        [[nodiscard]] int numParts() const noexcept { return partition_.num_parts; }

        void setPartPly(const int index, const std::filesystem::path& ply);

        // Same world frame, per-part budget, no intermediate checkpoints, and
        // an exportable PLY that is not polluted by a skybox shell.
        void applyPartParameters(lfs::core::param::TrainingParameters& params,
                                 const PartitionPartInfo& part) const;

        // Merges the trained part PLYs into `merged_ply` and, when requested,
        // writes disjoint per-part PLYs to `parts_out_dir`.
        bool merge(const std::filesystem::path& merged_ply,
                   const std::filesystem::path& parts_out_dir,
                   std::string& error,
                   bool export_parts,
                   bool delete_raw_parts);

    private:
        part::ScenePartition partition_;
        std::filesystem::path dataset_root_;
        std::filesystem::path work_dir_;
        std::filesystem::path partition_json_;
        std::vector<PartitionPartInfo> parts_;
    };

} // namespace lfs::app
