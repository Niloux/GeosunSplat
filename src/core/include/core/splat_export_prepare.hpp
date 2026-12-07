/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/skybox_sh_snapshot.hpp"
#include "core/skybox_shell.hpp"
#include "core/splat_data.hpp"

#include <cstddef>

namespace lfs::core {

    struct SplatExportOptions {
        int sh_degree = -1;             // -1 = follow effective SH degree; 0..3 clamped to model's effective degree
        bool include_sb = true;         // true = retain trained SB lobes; false = strip SB
        bool include_background = true; // true = merge non-black skybox shell into single SplatData
    };

    struct PreparedExportSplat {
        SplatData splat;
        int effective_sh_degree = 0;
        int exported_sb_lobes = 0;
        bool merged_background = false;
        size_t foreground_count = 0;
        size_t background_count = 0;
    };

    [[nodiscard]] LFS_CORE_API int resolve_export_sh_degree(
        const SplatData& model,
        int requested_sh_degree) noexcept;

    [[nodiscard]] LFS_CORE_API PreparedExportSplat prepare_splat_for_export(
        const SplatData& foreground,
        const SkyboxSHSnapshot* skybox,
        const SplatExportOptions& options,
        const SkyboxShellOptions& shell_options = {});

} // namespace lfs::core
