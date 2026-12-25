/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/parameters.hpp"

#include "partition.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace lfs::app {

    // 相机数超过这个阈值时，headless 训练会自动改走分块流程；GUI 不自动切换，
    // 需要时从侧栏手动进入分块训练（便于在界面里调试单次训练）。
    inline constexpr int kAutoPartitionCameraThreshold = 1500;
    // 设置该环境变量（任意值）即可强制单次训练；分块派生的子进程也靠它避免递归分块。
    inline constexpr const char* kNoAutoPartitionEnv = "GSPLAT_NO_AUTO_PARTITION";

    // UI/CLI knobs for one partitioned training run.
    struct PartitionRunSettings {
        int parts = 0;                 // 0 = derive part count from max_images
        // Hard ceiling on a part's core cameras; bigger parts are bisected
        // again. Ring cameras come on top, so the per-part image folder can
        // hold more images than this. Kept at the partition library default so
        // the app-level split matches tools/partition when nothing overrides it.
        int max_images = 600;
        // Partitions whose core camera count is below this are absorbed into
        // the nearest part instead of being trained separately.
        int min_images = 300;
        // Dense seeds outside a part fade from near to far by distance to the
        // part's own region.
        float outside_near_fraction = 0.5f;
        float outside_far_fraction = 0.1f;
        // 路线 1：用稠密点（LAS）的实际相机可见性决定点归属，并补 coverage ring。
        bool visibility_ownership = true;
        int visibility_min_coverage = 3;
        float coverage_ring_fraction = 0.1f;
        // 稀疏点用 track 定归属并保留观测方向；LAS 只在“最近稀疏点距离 >
        // 该倍数 × 稀疏点间距中位数”的空缺处补种子。0 = 全用 LAS 建标签场。
        float sparse_gap_factor = 2.0f;
        // Each part's gaussian budget is max_cap * point share * budget_scale.
        // Parts carry overlap and unobserved regions the merge discards, so a
        // straight proportional split would under-allocate.
        float budget_scale = 2.0f;
        std::string method = "viewgraph";  // viewgraph | graph | voronoi
        std::string source = "auto";       // auto | tracks | projection | proximity
        float ring_fraction = 0.1f;
        int ring_min_points = 20;
        bool copy_images = false;          // hard-link images/sidecars by default
        bool region_masks = false;         // bake spirula-style region masks
        // 只保留合并后的模型：默认不导出每块独立 PLY，也不保留中间数据。
        bool export_parts = false;
        bool keep_work = false;            // keep <dataset>/_partition_tmp_* scratch
        // 合并成功后接着从合并模型和数据集相机位提取 mesh；打开纹理烘焙时同时写 OSGB。
        bool mesh_after_merge = false;
        bool mesh_osgb = true;
    };

    // 从合并后的 PLY 和数据集相机位提取 mesh（可选烘焙 OSGB）。
    // 与单次训练的 mesh 流程一致，只是模型来自合并结果而不是训练会话。
    bool extract_mesh_from_merged(const lfs::core::param::TrainingParameters& params,
                                  const std::filesystem::path& merged_ply,
                                  const std::filesystem::path& mesh_ply,
                                  const std::filesystem::path& osgb_dir,
                                  const lfs::core::SplatMeshSettings& settings,
                                  std::string& error);

    // 把合并后的 PLY 转成 SOG（--export sog）。块内训练仍只写 PLY，转换只在合并后做一次。
    bool export_sog_from_merged(const lfs::core::param::TrainingParameters& params,
                                const std::filesystem::path& merged_ply,
                                const std::filesystem::path& sog_path,
                                std::string& error);

    struct PartitionPartInfo {
        int index = -1;
        std::filesystem::path dataset;   // prepared part dataset
        std::filesystem::path output;    // per-part training output
        std::filesystem::path ply;       // part PLY used by the merge
        int max_cap = 0;                 // per-part gaussian budget
        int64_t seed_points = 0;
        int frame_count = 0;
        // At least 50 iterations per image (30k at 600, 15k at 300) and at
        // least the part's proportional share of the full-dataset budget.
        int iterations = 0;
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

        // 删除临时目录前先放手，否则 Windows 下 running.lock 被占用会删不掉。
        void releaseScratchLock() noexcept { scratch_lock_.reset(); }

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

        // Merges one PLY per part with the same region ownership as merge(),
        // used for the extra `*_with_background` clouds: every part trains its
        // own sky shell, so the shell is split by region instead of duplicated.
        bool mergeVariant(const std::vector<std::filesystem::path>& part_plys,
                          const std::filesystem::path& merged_ply,
                          std::string& error);

    private:
        part::ScenePartition partition_;
        std::filesystem::path dataset_root_;
        std::filesystem::path work_dir_;
        std::filesystem::path partition_json_;
        std::vector<PartitionPartInfo> parts_;
        // 存活期间独占锁住临时工作目录，别的运行据此判断它能安全删除。
        std::shared_ptr<void> scratch_lock_;
    };

} // namespace lfs::app
