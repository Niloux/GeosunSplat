# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

add_library(gsplat_diagnostics STATIC
    vram_profiler.cpp
    vram_ledger_model.cpp
)

target_compile_definitions(gsplat_diagnostics PUBLIC LFS_STATIC_BUILD)

target_include_directories(gsplat_diagnostics
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
        ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(gsplat_diagnostics
    PUBLIC
        CUDA::cudart
)

target_compile_features(gsplat_diagnostics PUBLIC cxx_std_23)

set_target_properties(gsplat_diagnostics PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
