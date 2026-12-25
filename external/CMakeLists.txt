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

    # jpcy/xatlas (MIT, embedded thekla_atlas/Fast-BVH MIT & OpenNL BSD-3 notices).
    # Disable internal threading so outer TBB pool governs concurrency.
    add_library(gsplat_xatlas STATIC
        ${CMAKE_CURRENT_SOURCE_DIR}/xatlas/xatlas.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/xatlas/xatlas.h
    )
    target_include_directories(gsplat_xatlas PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/xatlas
    )
    target_compile_features(gsplat_xatlas PUBLIC cxx_std_17)
    target_compile_definitions(gsplat_xatlas PRIVATE XA_MULTITHREADED=0)
    if(MSVC)
        target_compile_options(gsplat_xatlas PRIVATE /W0)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        target_compile_options(gsplat_xatlas PRIVATE -w)
    endif()
endif()
