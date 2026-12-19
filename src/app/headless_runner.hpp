/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/parameters.hpp"

#include <memory>

namespace geosun::splat::app {

    int run_headless_training(
        std::unique_ptr<geosun::splat::core::param::TrainingParameters> params,
        int min_sm);

#ifndef GSPLAT_DELIVERY_MODE
    int run_headless_eval_only(
        std::unique_ptr<geosun::splat::core::param::TrainingParameters> params,
        int min_sm);
#endif

} // namespace geosun::splat::app
