# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

# Logger STATIC library - leaf dependency with zero upstream deps.
# Extracted from gsplat_core to break the gsplat_core <-> gsplat_event_bridge cycle.

add_library(gsplat_logger STATIC
    ../logger.cpp
    ../environment.cpp
    ../runtime_paths.cpp
)

target_include_directories(gsplat_logger
    PUBLIC
        ${CMAKE_SOURCE_DIR}/src/core/include
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_BINARY_DIR}/include
)

target_link_libraries(gsplat_logger
    PRIVATE
        gsplat_diagnostics
        spdlog::spdlog
        xxHash::xxhash
)

target_compile_definitions(gsplat_logger
    PUBLIC
        LFS_STATIC_BUILD
)

set_target_properties(gsplat_logger PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
