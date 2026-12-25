# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

# External dependencies (EXCLUDE_FROM_ALL to prevent third-party install rules)

if(GSPLAT_ENABLE_MESH)
    find_package(Threads REQUIRED)

    # Inria Geogram Delaunay PSM (BSD-3-Clause, standalone exact predicates).
    # Keep /W0 private and /fp:precise so PCK exact arithmetic predicates are
    # never broken by fast-math or FMA contraction.
    add_library(gsplat_delaunay STATIC
        ${CMAKE_CURRENT_SOURCE_DIR}/geogram_delaunay/Delaunay_psm.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/geogram_delaunay/Delaunay_psm.h
    )
    target_include_directories(gsplat_delaunay PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/geogram_delaunay
    )
    target_link_libraries(gsplat_delaunay PUBLIC Threads::Threads)
    target_compile_features(gsplat_delaunay PUBLIC cxx_std_17)
    target_compile_definitions(gsplat_delaunay PUBLIC GEO_STATIC_LIBS)
    if(MSVC)
        target_compile_options(gsplat_delaunay PRIVATE /W0 /fp:precise)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        target_compile_options(gsplat_delaunay PRIVATE -w -frounding-math -ffp-contract=off)
    endif()
endif()
