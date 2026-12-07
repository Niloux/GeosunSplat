# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

# ============================================================================
# gsplat_core_cuda - Unified CUDA library for core module
# Contains: Memory Arena, Lanczos Resize, Core Kernels (kmeans, morton)
# This library is PRIVATE to the core module
# ============================================================================

set(GSPLAT_CORE_CUDA_SOURCES
    memory_arena.cu
    exportable_storage.cpp
    lanczos_resize/lanczos_resize.cu
    undistort/undistort.cu
    kernels/splat_transform.cu
    kernels/sh_layout.cu
    kernels/initial_scales.cu
    kernels/image_quantize.cu
    kernels/mask_normalization.cu
    sh_value_quant_kernels.cu
)

add_library(gsplat_core_cuda STATIC ${GSPLAT_CORE_CUDA_SOURCES})

target_include_directories(gsplat_core_cuda
    PUBLIC
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src  # For core/cuda/* path
        ${CMAKE_SOURCE_DIR}/src/core/include  # For core headers (tensor, logger, etc.)
        ${CMAKE_BINARY_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}  # For local includes within cuda/
        ${CMAKE_SOURCE_DIR}/src/core/tensor  # For internal/ headers
        ${CMAKE_SOURCE_DIR}/src/core/tensor/internal  # For memory_pool.hpp and other internal headers
)

target_link_libraries(gsplat_core_cuda
    PUBLIC
        CUDA::cudart
        CUDA::cuda_driver
        CUDA::curand
        gsplat_diagnostics
        spdlog::spdlog
        glm::glm
)
if(OpenMP_CXX_FOUND)
    target_link_libraries(gsplat_core_cuda PUBLIC OpenMP::OpenMP_CXX)
endif()

set_target_properties(gsplat_core_cuda PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON
)

# CUDA compiler options
target_compile_options(gsplat_core_cuda PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr -Xcompiler=/utf-8 -Xcompiler=/D_CRT_SECURE_NO_WARNINGS --diag-suppress=27>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr -Xcompiler=/DNDEBUG -Xcompiler=/utf-8 -Xcompiler=/D_CRT_SECURE_NO_WARNINGS --diag-suppress=27>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:GNU>>:-use_fast_math --extended-lambda --expt-relaxed-constexpr>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>,$<CXX_COMPILER_ID:GNU>>:-O0 -g --extended-lambda --expt-relaxed-constexpr>
)

# Windows: Disable fmt Unicode check for CUDA files
target_compile_definitions(gsplat_core_cuda PUBLIC LFS_STATIC_BUILD)
if(MSVC)
    target_compile_definitions(gsplat_core_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:FMT_UNICODE=0>
    )
endif()

message(STATUS "[ok] gsplat_core_cuda library configured (memory arena, lanczos resize, core kernels)")
