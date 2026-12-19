/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "internal/size_bucketed_pool.hpp"

namespace geosun::splat::core {

    SizeBucketedPool& SizeBucketedPool::instance() {
        static SizeBucketedPool pool;
        return pool;
    }

} // namespace geosun::splat::core
