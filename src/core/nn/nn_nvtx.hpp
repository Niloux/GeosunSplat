/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <nvtx3/nvToolsExt.h>

namespace geosun::splat::core::nn {

    struct NvtxRange {
        explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
        ~NvtxRange() { nvtxRangePop(); }
        NvtxRange(const NvtxRange&) = delete;
        NvtxRange& operator=(const NvtxRange&) = delete;
    };

} // namespace geosun::splat::core::nn
