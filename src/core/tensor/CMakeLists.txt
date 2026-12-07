# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

# ============================================================================
# gsplat_tensor_kernels - CUDA kernels for tensor operations
# The C++ tensor sources are now compiled as part of gsplat_core (STATIC).
# Only the CUDA .cu files remain here as a STATIC library linked privately.
# ============================================================================

set(GSPLAT_TENSOR_CUDA_SOURCES
    tensor_ops.cu
    tensor_warp_reduce.cu
    tensor_matrix_ops.cu
    tensor_broadcast_ops.cu
    tensor_masking_ops.cu
    tensor_mask_compaction.cu
    tensor_random_ops.cu
    tensor_strided_ops.cu
    tensor_dot_optimized.cu
    tensor_nn_ops.cu
    tensor_fused_pointwise.cu
)

if(GSPLAT_TENSOR_CUDA_SOURCES)
    add_library(gsplat_tensor_kernels STATIC ${GSPLAT_TENSOR_CUDA_SOURCES})

    set_target_properties(gsplat_tensor_kernels PROPERTIES
            CUDA_ARCHITECTURES "${GEOSUNSPLAT_CUDA_ARCH}"
            CUDA_SEPARABLE_COMPILATION OFF
            POSITION_INDEPENDENT_CODE ON
            CUDA_STANDARD 20
            CUDA_STANDARD_REQUIRED ON
    )

    target_include_directories(gsplat_tensor_kernels
            PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/../include
            ${CMAKE_BINARY_DIR}/include
            PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CUDAToolkit_INCLUDE_DIRS}
    )

    target_link_libraries(gsplat_tensor_kernels
            PUBLIC
            CUDA::cudart
            CUDA::curand
            gsplat_diagnostics
            spdlog::spdlog
    )

    target_compile_options(gsplat_tensor_kernels PRIVATE
            $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr -Xcompiler=/utf-8 -Xcompiler=/D_CRT_SECURE_NO_WARNINGS -Xcompiler=/bigobj --diag-suppress=27>
            $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr -Xcompiler=/DNDEBUG -Xcompiler=/utf-8 -Xcompiler=/D_CRT_SECURE_NO_WARNINGS -Xcompiler=/bigobj --diag-suppress=27>
            $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr>
            $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr>
    )

    target_compile_definitions(gsplat_tensor_kernels PUBLIC LFS_STATIC_BUILD)

    if(MSVC)
        target_compile_definitions(gsplat_tensor_kernels PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:FMT_UNICODE=0>
        )
    endif()

    # Windows nvcc 12.8 ICE workarounds: tensor_broadcast_ops.cu keeps the legacy
    # -O0 pin; tensor_ops.cu ICEs at -O0 (aggregate codegen) and must build at -O3.
    if(WIN32)
        set_source_files_properties(
            tensor_broadcast_ops.cu
            PROPERTIES
            COMPILE_FLAGS "-O0"
        )
    endif()
endif()
