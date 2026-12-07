# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

# geometry module - LibTorch-free geometry library

set(GEOMETRY_SOURCES
    euclidean_transform.cpp
    bounding_box.cpp
)

add_library(gsplat_geometry STATIC ${GEOMETRY_SOURCES})

target_include_directories(gsplat_geometry
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_BINARY_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/include
)

target_link_libraries(gsplat_geometry
    PUBLIC
        glm::glm
        nlohmann_json::nlohmann_json
)

set_target_properties(gsplat_geometry PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
    DEBUG_POSTFIX d
)

message(STATUS "+------------------------------------------------------------------+")
message(STATUS "|  geometry - LibTorch-free Geometry Module                        |")
message(STATUS "+------------------------------------------------------------------+")
message(STATUS "  - Namespace: lfs::geometry")
message(STATUS "  - Contains: EuclideanTransform, BoundingBox")
