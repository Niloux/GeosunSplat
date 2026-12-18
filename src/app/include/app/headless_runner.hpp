/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/parameters.hpp"

#include <memory>

namespace lfs::app {

    int run_headless_training(
        std::unique_ptr<lfs::core::param::TrainingParameters> params,
        int min_sm);

    /// `GeosunSplat mesh <model.ply|model.resume> -o <mesh.ply> ...`: extracts a mesh from a
    /// trained splat model and writes a vertex-colored PLY.
    int run_mesh_command(int argc, const char* const* argv, int min_sm);

#ifndef GSPLAT_DELIVERY_MODE
    int run_headless_eval_only(
        std::unique_ptr<lfs::core::param::TrainingParameters> params,
        int min_sm);
#endif

} // namespace lfs::app
