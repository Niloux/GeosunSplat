# Copyright (c) 2026 Geosun. All rights reserved.

cmake_minimum_required(VERSION 3.24)

option(GSPLAT_ENABLE_GUI "Build the Win32/D3D11 ImGui desktop trainer and viewer" ON)
option(GSPLAT_BUILD_TESTS "Build the geosunsplat_tests CTest suite" OFF)
option(GSPLAT_DELIVERY_MODE "Build OEM delivery trainer binary (gs_train)" OFF)
option(GSPLAT_DEPLOY_EVAL_WEIGHTS "Deploy perceptual VGG-16 eval weights alongside non-delivery binaries" ON)
option(ENABLE_COMPILER_CACHE "Use ccache/sccache if installed" OFF)

if(GSPLAT_DELIVERY_MODE)
    set(GSPLAT_DEPLOY_EVAL_WEIGHTS OFF CACHE BOOL "Never deploy perceptual weights in OEM delivery mode" FORCE)
endif()

set(GSPLAT_MIN_SM "80" CACHE STRING "Minimum supported CUDA SM compute capability")
if(NOT DEFINED GEOSUNSPLAT_CUDA_ARCH OR "${GEOSUNSPLAT_CUDA_ARCH}" STREQUAL "")
    set(GEOSUNSPLAT_CUDA_ARCH "80-virtual;86-real;89-real;120-real" CACHE STRING "Target CUDA architectures" FORCE)
endif()
set(CMAKE_CUDA_ARCHITECTURES "${GEOSUNSPLAT_CUDA_ARCH}" CACHE STRING "Target CUDA architectures" FORCE)

if(NOT WIN32)
    set(GSPLAT_ENABLE_GUI OFF CACHE BOOL "GUI only supported on Windows D3D11" FORCE)
endif()

set(VCPKG_MANIFEST_FEATURES "")
if(GSPLAT_ENABLE_GUI)
    list(APPEND VCPKG_MANIFEST_FEATURES "gui")
endif()
if(GSPLAT_BUILD_TESTS)
    list(APPEND VCPKG_MANIFEST_FEATURES "tests")
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/VcpkgProfiles.cmake)
if(DEFINED VCPKG_TARGET_TRIPLET AND DEFINED VCPKG_OVERLAY_TRIPLETS)
    gsplat_validate_vcpkg_profile()
endif()

project(GeosunSplat VERSION 2.0.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/SelectFastLinker.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/DeveloperOptions.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/DeployRuntimeDeps.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/WindowsVersionResource.cmake)

if(ENABLE_COMPILER_CACHE)
    find_program(GSPLAT_SCCACHE sccache)
    find_program(GSPLAT_CCACHE ccache)
    set(_cache_prog "")
    if(GSPLAT_SCCACHE)
        set(_cache_prog "${GSPLAT_SCCACHE}")
    elseif(GSPLAT_CCACHE)
        set(_cache_prog "${GSPLAT_CCACHE}")
    endif()
    if(_cache_prog)
        set(CMAKE_C_COMPILER_LAUNCHER
            "${CMAKE_COMMAND};-DGSPLAT_COMPILER_CACHE_PROGRAM=${_cache_prog};-DGSPLAT_COMPILER_CACHE_SOURCE_ROOT=${CMAKE_SOURCE_DIR};-DGSPLAT_COMPILER_CACHE_BINARY_ROOT=${CMAKE_BINARY_DIR};-P;${CMAKE_CURRENT_SOURCE_DIR}/cmake/CompilerCacheLauncher.cmake")
        set(CMAKE_CXX_COMPILER_LAUNCHER "${CMAKE_C_COMPILER_LAUNCHER}")
    endif()
endif()

# Product identity & version metadata
if(GSPLAT_DELIVERY_MODE)
    set(GSPLAT_PRODUCT_NAME "gs_train")
    set(GSPLAT_PRODUCT_COMMAND "gs_train")
    set(GSPLAT_LOG_FILENAME "gs_train.log")
    set(GSPLAT_LEGAL_COPYRIGHT "Copyright (c) 2026 Geosun. All rights reserved.")
else()
    set(GSPLAT_PRODUCT_NAME "GeosunSplat")
    set(GSPLAT_PRODUCT_COMMAND "GeosunSplat")
    set(GSPLAT_LOG_FILENAME "geosunsplat.log")
    set(GSPLAT_LEGAL_COPYRIGHT "Copyright (c) 2026 Geosun. All rights reserved.")
endif()

file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/include")
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/product_identity.hpp.in"
    "${CMAKE_BINARY_DIR}/include/product_identity.hpp"
    @ONLY
)

add_custom_target(gsplat_git_version
    COMMAND ${CMAKE_COMMAND}
        -DGIT_SRC_DIR=${CMAKE_CURRENT_SOURCE_DIR}
        -DGIT_VERSION_HEADER=${CMAKE_BINARY_DIR}/include/git_version.h
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerateGitVersion.cmake
    BYPRODUCTS "${CMAKE_BINARY_DIR}/include/git_version.h"
    COMMENT "Generating git version header"
)

find_package(CUDAToolkit REQUIRED)
find_package(ZLIB REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(libjpeg-turbo CONFIG REQUIRED)
find_package(PNG REQUIRED)
find_package(WebP CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)

set(GSPLAT_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")

if(MSVC)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# -----------------------------------------------------------------------------
# Core libraries
# -----------------------------------------------------------------------------
add_library(gsplat_base STATIC
    src/base/log.cpp
    src/base/platform.cpp
    src/base/phase_arena.cu
    src/base/sha256.cpp
)
target_include_directories(gsplat_base PUBLIC "${GSPLAT_SRC_DIR}")
target_link_libraries(gsplat_base PUBLIC
    CUDA::cudart
    CUDA::cuda_driver
    PNG::PNG
)
set_target_properties(gsplat_base PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
if(MSVC)
    target_compile_options(gsplat_base PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /utf-8 /EHsc>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/EHsc>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:--use_fast_math>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:-diag-suppress=221>
    )
endif()

add_library(gsplat_model STATIC
    src/model/train_config.cpp
    src/model/gaussian_model.cu
)
target_include_directories(gsplat_model PUBLIC "${GSPLAT_SRC_DIR}")
target_link_libraries(gsplat_model PUBLIC
    gsplat_base
    nlohmann_json::nlohmann_json
)
set_target_properties(gsplat_model PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
if(MSVC)
    target_compile_options(gsplat_model PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /utf-8 /EHsc>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/EHsc>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:--use_fast_math>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:-diag-suppress=221>
    )
endif()

add_library(gsplat_io STATIC
    src/io/scene_policy.cpp
    src/io/colmap_reader.cpp
    src/io/nvjpeg_decoder.cu
    src/io/frame_prefetcher.cu
    src/io/ply_io.cpp
    src/io/sog_io.cu
    src/io/checkpoint_io.cpp
)
target_include_directories(gsplat_io PUBLIC "${GSPLAT_SRC_DIR}")
target_link_libraries(gsplat_io PUBLIC
    gsplat_model
    CUDA::nvjpeg
    libjpeg-turbo::turbojpeg
    WebP::webp
    ZLIB::ZLIB
    nlohmann_json::nlohmann_json
)
set_target_properties(gsplat_io PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
if(MSVC)
    target_compile_options(gsplat_io PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /utf-8 /EHsc>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/EHsc>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:--use_fast_math>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:-diag-suppress=221>
    )
endif()

add_subdirectory(src/engine/raster)

add_library(gsplat_train STATIC
    src/engine/appearance/physical_appearance_chain.cu
    src/engine/losses/photometric_losses.cu
    src/engine/losses/geometry_losses.cu
    src/engine/losses/grazing_surfel_prior.cu
    src/engine/optim/joint_adam_optimizer.cu
    src/engine/density/mrnf_controller.cu
    src/engine/eval/eval_flip.cu
    src/engine/eval/eval_geom_alpha.cu
    src/engine/eval/eval_vgg_perceptual.cu
    src/engine/eval/evaluator.cu
    src/engine/trainer.cpp
)
target_include_directories(gsplat_train PUBLIC "${GSPLAT_SRC_DIR}")
target_link_libraries(gsplat_train PUBLIC
    gsplat_base
    gsplat_model
    gsplat_io
    gsplat_raster
    CUDA::cudart
    CUDA::curand
)
set_target_properties(gsplat_train PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
if(MSVC)
    target_compile_options(gsplat_train PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /utf-8 /EHsc>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/EHsc>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:--use_fast_math>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:-diag-suppress=221>
    )
endif()

add_subdirectory(src/app)

if(GSPLAT_ENABLE_GUI)
    add_subdirectory(src/gui)
endif()

if(GSPLAT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
