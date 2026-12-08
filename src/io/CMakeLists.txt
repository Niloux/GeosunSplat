# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

# CUDA library for IO-specific kernels (morton encoding, e-means)
add_library(gsplat_io_cuda STATIC
        cuda/morton_encoding.hpp
        cuda/morton_encoding.cu
        cuda/emeans.hpp
        cuda/emeans.cu
        cuda/image_format_kernels.cuh
        cuda/image_format_kernels.cu
        cuda/masked_image_fill.cu
        cuda/image_sharpen.cu
)

target_include_directories(gsplat_io_cuda
        PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        PRIVATE
        ${CMAKE_SOURCE_DIR}/src/core/include
        ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(gsplat_io_cuda
        INTERFACE
        gsplat_core   # Propagate to consumers, not linked during device linking
        PRIVATE
        gsplat_diagnostics
        CUDA::cudart
)

set_target_properties(gsplat_io_cuda PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON
)

# CUDA compiler options for gsplat_io_cuda
target_compile_options(gsplat_io_cuda PRIVATE
        # CUDA device code + MSVC host compiler flags (Windows only)
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr -Xcompiler=/utf-8 -Xcompiler=/D_CRT_SECURE_NO_WARNINGS --diag-suppress=27>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr -Xcompiler=/DNDEBUG -Xcompiler=/utf-8 -Xcompiler=/D_CRT_SECURE_NO_WARNINGS --diag-suppress=27>

        # CUDA device code for non-Windows
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr>
)

if(MSVC)
    target_compile_definitions(gsplat_io_cuda PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:FMT_UNICODE=0>
    )
endif()

add_library(gsplat_io STATIC
    sharpness_score.hpp
    sharpness_score.cpp
    sharpness_edge.hpp
        # Implementation file only (header is in include/io/)
        loader.cpp

        # Internal implementation files
        # Core interfaces and types
        loader_interface.hpp
        loader_registry.hpp
        loader_service.hpp
        loader_service.cpp
        include/io/sidecar_discovery.hpp
        include/io/scene_policy.hpp
        sidecar_discovery.cpp
        scene_policy.cpp

        # Format implementations (load + save)
        formats/ply.hpp
        formats/ply.cpp
        formats/colmap.hpp
        formats/colmap.cpp
        formats/sogs.hpp
        formats/sogs.cpp

        # Concrete loader implementations
        loaders/loader_utils.hpp
        loaders/missing_dataset_images.hpp
        loaders/ply_loader.hpp
        loaders/ply_loader.cpp
        loaders/colmap_loader.hpp
        loaders/colmap_loader.cpp
        loaders/sogs_loader.hpp
        loaders/sogs_loader.cpp
        loaders/checkpoint_loader.hpp
        loaders/checkpoint_loader.cpp
        cache_image_loader.cpp
        nvcodec_image_loader.hpp
        nvcodec_image_loader.cpp
        pipelined_image_loader.cpp
        stb_image_impl.cpp
        tinyply.cpp

)

# Set include directories
target_include_directories(gsplat_io
        PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
        PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        # Project-container sources include core CUDA runtime declarations.
        # Keep the toolkit include explicit for MSVC compile-database entries;
        # relying on gsplat_core's transitive include is not sufficient there.
        ${CUDAToolkit_INCLUDE_DIRS}
)
target_include_directories(gsplat_io SYSTEM PRIVATE
    ${CMAKE_SOURCE_DIR}/external
    ${CMAKE_SOURCE_DIR}/external/nvImageCodec/include
)

# Find the actual WebP library targets
if(TARGET WebP::webpdecoder)
    set(WEBP_DECODE_LIB WebP::webpdecoder)
elseif(TARGET WebP::webp)
    set(WEBP_DECODE_LIB WebP::webp)
elseif(TARGET webpdecoder)
    set(WEBP_DECODE_LIB webpdecoder)
else()
    find_library(WEBP_DECODE_LIBRARY NAMES webpdecoder webp libwebpdecoder libwebp REQUIRED)
    set(WEBP_DECODE_LIB ${WEBP_DECODE_LIBRARY})
endif()

# WebP encoder for SOG/HTML export
if(TARGET WebP::webp)
    set(WEBP_ENCODE_LIB WebP::webp)
elseif(TARGET webp)
    set(WEBP_ENCODE_LIB webp)
else()
    find_library(WEBP_ENCODE_LIBRARY NAMES webp libwebp REQUIRED)
    set(WEBP_ENCODE_LIB ${WEBP_ENCODE_LIBRARY})
endif()

# Find the actual LibArchive library target
if(TARGET LibArchive::LibArchive)
    set(ARCHIVE_LIB LibArchive::LibArchive)
elseif(TARGET archive)
    set(ARCHIVE_LIB archive)
elseif(TARGET archive_static)
    set(ARCHIVE_LIB archive_static)
else()
    find_library(ARCHIVE_LIBRARY NAMES archive libarchive REQUIRED)
    set(ARCHIVE_LIB ${ARCHIVE_LIBRARY})
endif()

# Ensure CUDA library is built first
add_dependencies(gsplat_io gsplat_io_cuda)

# Link dependencies
target_link_libraries(gsplat_io
        PUBLIC
        gsplat_core            # Link to modular core library for SplatData, Camera, etc.
        PRIVATE
        gsplat_geometry
        TBB::tbb
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        ${WEBP_DECODE_LIB}     # WebP for SOG decompression
        ${WEBP_ENCODE_LIB}     # WebP for SOG export
        ${ARCHIVE_LIB}         # LibArchive for SOG bundle support
        CUDA::cudart           # CUDA runtime for nvImageCodec
        CUDA::cuda_driver      # CUDA driver API for nvcodec context handoff
        gsplat_io_cuda         # IO-specific CUDA kernels (morton, e-means)
)
target_compile_definitions(gsplat_io PRIVATE nsel_CONFIG_SELECT_EXPECTED=1)

# Link nvImageCodec if available
if(TARGET nvimgcodec)
    target_link_libraries(gsplat_io PRIVATE nvimgcodec)
    add_dependencies(gsplat_io nvimgcodec)
    message(STATUS "Linking nvImageCodec to gsplat_io")
else()
    message(WARNING "nvImageCodec target not found - JPEG hardware decode will not work")
endif()

if(TARGET nvimgcodec_imgproc_static)
    target_compile_options(nvimgcodec_imgproc_static PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--diag-suppress=860,3004>
        "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_FRONTEND_VARIANT:MSVC>>:-Xcompiler=/wd4834>"
    )
endif()

if(TARGET nvimgcodec)
    target_compile_options(nvimgcodec PRIVATE
        $<$<CXX_COMPILER_FRONTEND_VARIANT:MSVC>:/wd4267>
    )
endif()

# Set C++ standard
target_compile_features(gsplat_io PUBLIC cxx_std_23)

# Enable position-independent code for shared library linking
set_target_properties(gsplat_io PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Compiler options
target_compile_options(gsplat_io PRIVATE
        $<$<CXX_COMPILER_FRONTEND_VARIANT:GNU>:-Wall -Wextra -Wpedantic>
        $<$<CXX_COMPILER_FRONTEND_VARIANT:MSVC>:/W4>
)

# AVX2 support for ply.cpp
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)

    if (COMPILER_SUPPORTS_AVX2)
        target_compile_options(gsplat_io PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:-mavx2 -mfma>
        )
        target_compile_definitions(gsplat_io PRIVATE HAS_AVX2_SUPPORT)
    endif ()
endif ()

if(NOT BUILD_PORTABLE)
    install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/io
            DESTINATION include)
endif()

message(STATUS "I/O module configured with SOG support")
message(STATUS "  IO CUDA library: gsplat_io_cuda (morton, e-means)")
message(STATUS "  WebP decoder library: ${WEBP_DECODE_LIB}")
message(STATUS "  Archive library: ${ARCHIVE_LIB}")
