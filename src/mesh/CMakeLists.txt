# SPDX-FileCopyrightText: 2026 Geosun
# SPDX-License-Identifier: GPL-3.0-or-later

add_library(gsplat_mesh_cuda STATIC
    cuda/adaptive_sampler.cu
    cuda/mesh_bake_kernels.cu
)

set_target_properties(gsplat_mesh_cuda PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${GEOSUNSPLAT_CUDA_ARCH}"
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(gsplat_mesh_cuda
    PUBLIC
        ${CMAKE_SOURCE_DIR}/src
        ${CUDAToolkit_INCLUDE_DIRS}
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src/training/rasterization/gsplat
)

target_link_libraries(gsplat_mesh_cuda
    PUBLIC
        gsplat_raster_backend
        gsplat_core
        CUDA::cudart
)

target_compile_options(gsplat_mesh_cuda PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-O0 -g --expt-relaxed-constexpr>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3 --expt-relaxed-constexpr -Xcompiler=/DNDEBUG>
)

add_library(gsplat_mesh STATIC
    mesh_input.cpp
    mesh_settings.cpp
    io/tile_shard_store.cpp
    extraction/delaunay_surface.cpp
    extraction/adaptive_extractor.cpp
    geometry/mesh_cleanup.cpp
    geometry/mesh_hole_fill.cpp
    geometry/mesh_simplify.cpp
    lod/mesh_clipper.cpp
    lod/quadtree_hlod.cpp
    texture/page_store.cpp
    texture/texture_bake.cpp
    texture/uv_unwrap.cpp
    export/ply_writer.cpp
    export/osgb_writer.cpp
    reader/osgb_reader.cpp
    reader/ply_mesh_reader.cpp
    mesh_pipeline.cpp
)

set_target_properties(gsplat_mesh PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(gsplat_mesh
    PUBLIC
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_BINARY_DIR}/include
)
target_include_directories(gsplat_mesh SYSTEM PRIVATE
    ${CMAKE_SOURCE_DIR}/external
)

target_link_libraries(gsplat_mesh
    PUBLIC
        gsplat_core
        glm::glm
    PRIVATE
        gsplat_mesh_cuda
        gsplat_training
        gsplat_io
        gsplat_delaunay
        meshoptimizer::meshoptimizer
        ZLIB::ZLIB
        $<IF:$<TARGET_EXISTS:libjpeg-turbo::turbojpeg>,libjpeg-turbo::turbojpeg,libjpeg-turbo::turbojpeg-static>
        TBB::tbb
)

if(MSVC)
    target_compile_options(gsplat_mesh PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
endif()
