/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

namespace lfs::app {

    // `GeosunSplat partition-train <training options> [partition options]`
    // Partitions the COLMAP dataset, trains every part with the same executable
    // (headless child processes) and merges the trained splats.
    int run_partition_training(int argc, const char* const argv[]);

} // namespace lfs::app
