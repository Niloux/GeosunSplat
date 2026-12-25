/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "app/partition_training.hpp"

#include <atomic>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace lfs::gui {

    struct GuiAppContext;

    // Drives one partitioned training run from the GUI: prepare the parts,
    // train them one by one through the existing TrainingSession (so the live
    // viewport behaves exactly like a normal run), export each part, merge.
    class PartitionFlow {
    public:
        PartitionFlow() = default;
        ~PartitionFlow();

        PartitionFlow(const PartitionFlow&) = delete;
        PartitionFlow& operator=(const PartitionFlow&) = delete;

        // Advances the flow; call once per frame after session.pollUpdates().
        void tick(GuiAppContext& ctx);
        void drawModal(GuiAppContext& ctx);

        [[nodiscard]] bool active() const noexcept;
        [[nodiscard]] bool open() const noexcept { return open_; }
        void setOpen(const bool value) noexcept { open_ = value; }

        // 供“相机数超限自动转分块”调用：等同于用户在窗口里点“开始分块训练”。
        void begin(GuiAppContext& ctx) { start(ctx); }

    private:
        enum class Phase {
            Idle,
            Preparing,
            Training,
            Exporting,
            Merging,
            Done,
            Failed,
        };

        void start(GuiAppContext& ctx);
        void cancel(GuiAppContext& ctx);
        void startPart(GuiAppContext& ctx, std::size_t index);
        void startMerge(GuiAppContext& ctx);
        void abort(GuiAppContext& ctx, std::string message);
        void fail(std::string message);
        void joinWorker();

        lfs::app::PartitionRunSettings settings_;
        lfs::app::PartitionRun run_;
        lfs::core::param::TrainingParameters base_params_;

        Phase phase_ = Phase::Idle;
        bool open_ = false;
        std::size_t part_index_ = 0;
        std::string status_message_;
        std::string error_message_;
        std::filesystem::path merged_path_;
        std::filesystem::path parts_out_dir_;
        std::filesystem::path mesh_path_;
        std::string mesh_error_;
        std::filesystem::path sog_path_;
        std::string sog_error_;

        std::jthread worker_;
        std::atomic<bool> worker_done_{false};
        std::atomic<bool> worker_ok_{false};
        std::string worker_error_;
        enum class WorkerKind { Prepare, Merge } worker_kind_ = WorkerKind::Prepare;
    };

} // namespace lfs::gui
