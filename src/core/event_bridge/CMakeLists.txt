# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

# Event bridge STATIC library

add_library(gsplat_event_bridge STATIC
    event_bridge.cpp
    control_boundary.cpp
    command_center.cpp
    command_center_bridge.cpp
    localization_manager.cpp
)

target_include_directories(gsplat_event_bridge
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/src/core/include
)

target_link_libraries(gsplat_event_bridge
    PUBLIC
        CUDA::cudart
    PRIVATE
        gsplat_logger
        gsplat_geometry
        spdlog::spdlog
        nlohmann_json::nlohmann_json
)

target_compile_definitions(gsplat_event_bridge
    PUBLIC
        LFS_STATIC_BUILD
)

set_target_properties(gsplat_event_bridge PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
