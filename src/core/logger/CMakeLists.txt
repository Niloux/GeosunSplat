# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

# Logger STATIC library - leaf dependency with zero upstream deps.
# Extracted from lfs_core to break the lfs_core ↔ lfs_event_bridge cycle.

add_library(lfs_logger STATIC
    ../logger.cpp
    ../environment.cpp
)

target_include_directories(lfs_logger
    PUBLIC
        ${CMAKE_SOURCE_DIR}/src/core/include
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_BINARY_DIR}/include
)

target_link_libraries(lfs_logger
    PRIVATE
        lfs_diagnostics
        spdlog::spdlog
        xxHash::xxhash
)

target_compile_definitions(lfs_logger
    PUBLIC
        LFS_STATIC_BUILD
)

set_target_properties(lfs_logger PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
