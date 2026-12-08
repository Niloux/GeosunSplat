# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

# ============================================================================
# core module - LibTorch-free core + tensor library (STATIC)
# ============================================================================

# OpenMP for tensor & core_cuda multi-threaded operations
find_package(OpenMP)

# Tensor CUDA kernels (STATIC, linked privately)
add_subdirectory(tensor)

# Neural inference kernels (STATIC, linked privately)
add_subdirectory(nn)

# Core CUDA library (STATIC, linked privately)
add_subdirectory(cuda)

# Event bridge static library
add_subdirectory(event_bridge)

# Logger static library (leaf dep, breaks lfs_core ↔ lfs_event_bridge cycle)
add_subdirectory(logger)

# Tensor C++ sources (merged from src/core/tensor/)
set(TENSOR_SOURCES
        tensor/cuda_event_pool.cpp
        tensor/cuda_stream_context.cpp
        tensor/stream_lifetime.cpp
        tensor/gpu_slab_allocator.cpp
        tensor/size_bucketed_pool.cpp
        tensor/lazy_config.cpp
        tensor/lazy_device_storage.cpp
        tensor/lazy_ir.cpp
        tensor/lazy_executor.cpp
        tensor/tensor.cpp
        tensor/tensor_serialization.cpp
        tensor/tensor_factory.cpp
        tensor/tensor_utils.cpp
        tensor/tensor_matrix_ops.cpp
        tensor/tensor_unified_ops.cpp
        tensor/tensor_movement_ops.cpp
        tensor/tensor_random_ops.cpp
        tensor/tensor_broadcast.cpp
        tensor/tensor_shape_ops.cpp
        tensor/tensor_masking_ops.cpp
        tensor/tensor_advanced_ops.cpp
        tensor/tensor_row_proxy.cpp
        tensor/tensor_nn_ops.cpp
        tensor/pinned_memory_allocator.cpp
        tensor/tensor_exports.cu
        nn/ops.cpp
        nn/weight_file.cpp
        nn/weight_file_open.cpp
        nn/activation_arena.cpp
        nn/models/lpips.cpp
)

# Core module sources
set(CORE_SOURCES
        alloc_counter.cpp
        crash_handler.cpp
        cuda_error.cpp
        cuda_error_typed.cpp
        device_fault.cpp
        error.cpp
        error_bus.cpp
        exif.cpp
        error_envelope.cpp
        error_reporter.cpp
        failure_report.cpp
        cuda/memory_arena_owner.cpp
        cuda/vmm_device_buffer.cpp
        memory_pressure.cpp
        memory_domain.cpp
        animatable_property.cpp
        camera.cpp
        camera_views.cpp
        checkpoint_format.cpp
        crop_polygon.cpp
        image_loader.cpp
        cuda_version.cpp
        image_io.cpp
        image_codecs.cpp
        host_metrics.cpp
        mapped_file.cpp
        optimization_properties.cpp
        parameters.cpp
        property_registry.cpp
        provenance.cpp
        scene.cpp
        skybox_shell.cpp
        splat_export_prepare.cpp
        session_breadcrumb.cpp
        uuid.cpp
        splat_data.cpp
        splat_data_transform.cpp
        splat_exportable_storage.cpp
        sh_value_quant.cpp
        shareable_allocation_limit.cpp
        mesh_data.cpp
        system_info.cpp
)

add_library(gsplat_core STATIC ${CORE_SOURCES} ${TENSOR_SOURCES})

target_compile_definitions(gsplat_core PUBLIC LFS_STATIC_BUILD)

target_include_directories(gsplat_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_BINARY_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/tensor  # For internal/ headers
        ${CMAKE_CURRENT_SOURCE_DIR}/nn
)
target_include_directories(gsplat_core SYSTEM PRIVATE
    ${CMAKE_SOURCE_DIR}/external
)

target_link_libraries(gsplat_core
    PUBLIC
        gsplat_logger
        gsplat_diagnostics
        gsplat_event_bridge
        gsplat_geometry
        TBB::tbb
        nlohmann_json::nlohmann_json
        glm::glm
        Threads::Threads
        CUDA::cudart
        CUDA::curand
        spdlog::spdlog
    PRIVATE
        gsplat_core_cuda
        gsplat_tensor_kernels
        gsplat_nn_kernels
        JPEG::JPEG
        PNG::PNG
        TIFF::TIFF
        WebP::webp
)
# Link OpenMP if found at top of core module
if(OpenMP_CXX_FOUND)
    target_link_libraries(gsplat_core PRIVATE OpenMP::OpenMP_CXX)
    message(STATUS "[ok] OpenMP support enabled for gsplat_core")
endif()

# Platform-specific settings
if(UNIX)
    target_link_libraries(gsplat_core PUBLIC dl)
endif()

if(WIN32)
    target_link_libraries(gsplat_core PRIVATE bcrypt)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12)
    target_link_libraries(gsplat_core PRIVATE stdc++exp)
endif()

# Compiler options
if(MSVC)
    target_compile_options(gsplat_core PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:/Od>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O2 /DNDEBUG>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr -Xcompiler=/utf-8 -Xcompiler=/D_CRT_SECURE_NO_WARNINGS -Xcompiler=/bigobj --diag-suppress=27>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr -Xcompiler=/DNDEBUG -Xcompiler=/utf-8 -Xcompiler=/D_CRT_SECURE_NO_WARNINGS -Xcompiler=/bigobj --diag-suppress=27>
    )
    target_compile_definitions(gsplat_core PRIVATE _USE_MATH_DEFINES NOMINMAX
        $<$<COMPILE_LANGUAGE:CUDA>:FMT_UNICODE=0>
    )
else()
    # Release binaries and compiler-cache entries must not depend on the build
    # host's CPU. Keep the explicit AVX2/FMA baseline below instead of enabling
    # every instruction detected by -march=native on a hosted runner.
    target_compile_options(gsplat_core PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:-O0 -g -fno-omit-frame-pointer -DDEBUG>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3 -DNDEBUG>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr>
    )
endif()

# AVX2 support
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)

    if(COMPILER_SUPPORTS_AVX2)
        target_compile_options(gsplat_core PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-mavx2 -mfma>
        )
        target_compile_definitions(gsplat_core PRIVATE HAS_AVX2_SUPPORT)
    endif()
endif()

# Visibility: hide by default, export only LFS_CORE_API symbols
set_target_properties(gsplat_core PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${GEOSUNSPLAT_CUDA_ARCH}"
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON
    EXPORT_COMPILE_COMMANDS ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

# Allocation profiling
target_compile_definitions(gsplat_core PUBLIC
    LFS_ALLOCATION_PROFILING_ENABLED=$<BOOL:${GSPLAT_ENABLE_ALLOCATION_PROFILING}>)

message(STATUS "+------------------------------------------------------------------+")
message(STATUS "|  gsplat_core - Core + Tensor Library (STATIC)                    |")
message(STATUS "+------------------------------------------------------------------+")
message(STATUS "  - Namespace: lfs::core")
message(STATUS "  - Includes: tensor, core utilities, parameters, splat data")
