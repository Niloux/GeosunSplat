# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

include_guard(GLOBAL)

set(_gsplat_cuda_device_debug_default OFF)
if(NOT CMAKE_CONFIGURATION_TYPES)
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        set(_gsplat_cuda_device_debug_default ON)
    endif()
endif()

option(GSPLAT_ENABLE_CUDA_DEVICE_DEBUG
    "Compile Debug CUDA device code with -G"
    ${_gsplat_cuda_device_debug_default})
option(GSPLAT_ENABLE_CUDA_FAILURE_INJECTION
    "Compile the CUDA allocation-failure injection API used by tests"
    ${GSPLAT_BUILD_TESTS})
option(GSPLAT_ENABLE_ALLOCATION_PROFILING
    "Compile tensor allocation stack profiling"
    OFF)

unset(_gsplat_cuda_device_debug_default)
