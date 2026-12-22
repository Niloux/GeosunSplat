/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>

namespace lfs::app {

    // `GeosunSplat partition-train <training options> [partition options]`
    // Partitions the COLMAP dataset, trains every part with the same executable
    // (headless child processes) and merges the trained splats.
    // `subcommand_present` is false when the same runner is entered automatically
    // for a large dataset, where argv[1] is already a training option.
    int run_partition_training(int argc, const char* const argv[], bool subcommand_present = true);

    // 数据集注册相机数：优先读 sparse 模型里 images.bin 的头，其次数 images.txt。
    // 只做一次很小的文件读取，用于在加载整份数据之前判断是否需要自动分块。
    std::optional<int64_t> count_dataset_cameras(const std::filesystem::path& data_path);

} // namespace lfs::app
