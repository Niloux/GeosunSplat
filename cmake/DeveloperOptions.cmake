# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

include_guard(GLOBAL)

set(_lfs_cuda_device_debug_default OFF)
if(NOT CMAKE_CONFIGURATION_TYPES)
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        set(_lfs_cuda_device_debug_default ON)
    endif()
endif()

option(LFS_ENABLE_CUDA_DEVICE_DEBUG
    "Compile Debug CUDA device code with -G"
    ${_lfs_cuda_device_debug_default})
option(LFS_ENABLE_CUDA_FAILURE_INJECTION
    "Compile the CUDA allocation-failure injection API used by tests"
    ${BUILD_TESTS})
option(LFS_ENABLE_ALLOCATION_PROFILING
    "Compile tensor allocation stack profiling"
    OFF)

unset(_lfs_cuda_device_debug_default)
