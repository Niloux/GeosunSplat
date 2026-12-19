/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "SphericalHarmonics.h"
#include "Common.h"
#include "Ops.h"

#include <cuda_runtime.h>

namespace gsplat_lfs {

    // Legacy swizzled SH wrappers removed; streamed canonical SH0-3 forward and SH0
    // backward entry points are implemented directly in SphericalHarmonicsCUDA.cu.

} // namespace gsplat_lfs
