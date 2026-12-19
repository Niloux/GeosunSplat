# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Windows x64 build configuration
set(RAW_VCPKG_PATH $ENV{VCPKG_ROOT})
file(TO_CMAKE_PATH "${RAW_VCPKG_PATH}" VCPKG_ROOT)

if ("${CMAKE_TOOLCHAIN_FILE}" STREQUAL "")
    message(STATUS "user didn't specify CMAKE_TOOLCHAIN_FILE manually, so let's use default -> ${VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake")
    set(CMAKE_TOOLCHAIN_FILE "${VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake")
endif()

cmake_minimum_required(VERSION 3.30)

# Manifest-mode vcpkg runs only while CMake configures. Track overlay-port
# contents explicitly so the usual `cmake --build` regeneration also reruns
# vcpkg when a portfile, patch or overlay manifest changes.
file(GLOB_RECURSE GSPLAT_VCPKG_OVERLAY_FILES CONFIGURE_DEPENDS LIST_DIRECTORIES FALSE
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vcpkg-overlays/*")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${GSPLAT_VCPKG_OVERLAY_FILES})

set(_gsplat_enable_gui_default OFF)
if(CMAKE_HOST_WIN32 AND NOT (DEFINED CMAKE_SYSTEM_NAME AND NOT CMAKE_SYSTEM_NAME STREQUAL "Windows"))
    set(_gsplat_enable_gui_default ON)
endif()
option(GSPLAT_ENABLE_GUI "Build the Win32/D3D11/ImGui graphical interface (WIN32 only)" ${_gsplat_enable_gui_default})
unset(_gsplat_enable_gui_default)
option(GSPLAT_BUILD_TESTS "Build tests" OFF)
option(GSPLAT_DELIVERY_MODE "Build delivery binary without sensitive logging/metadata/plaintext configs" OFF)

if(GSPLAT_DELIVERY_MODE AND GSPLAT_ENABLE_GUI)
    message(FATAL_ERROR "GSPLAT_DELIVERY_MODE=ON requires GSPLAT_ENABLE_GUI=OFF")
endif()

# Keep GUI and test-only packages explicit in the manifest feature set.
# Command-line cache values are visible before project(), when the vcpkg
# toolchain resolves manifest features.
list(REMOVE_ITEM VCPKG_MANIFEST_FEATURES gui tests)
if(GSPLAT_ENABLE_GUI)
    list(APPEND VCPKG_MANIFEST_FEATURES gui)
endif()
if(GSPLAT_BUILD_TESTS)
    list(APPEND VCPKG_MANIFEST_FEATURES tests)
endif()
list(REMOVE_DUPLICATES VCPKG_MANIFEST_FEATURES)

# Opt in to lower vcpkg disk usage at the cost of slower dependency rebuilds.
# Set this before project() loads the toolchain; keep the appended flag out of
# the cache so turning the option off restores the original install options.
option(GSPLAT_VCPKG_CLEAN_AFTER_BUILD "Clean vcpkg build artifacts after installation to save disk space (slower rebuilds)" OFF)
if(GSPLAT_VCPKG_CLEAN_AFTER_BUILD AND NOT "--clean-after-build" IN_LIST VCPKG_INSTALL_OPTIONS)
    list(APPEND VCPKG_INSTALL_OPTIONS "--clean-after-build")
endif()

# vcpkg manifest install runs during CMake configure/regeneration, outside the
# native build tool's `cmake --build -j ...` limit. Cap vcpkg separately before
# the toolchain is loaded by project().
set(GSPLAT_VCPKG_MAX_CONCURRENCY "" CACHE STRING "Maximum number of concurrent jobs vcpkg may use while building packages; empty uses an explicit vcpkg setting or caps auto-detection at 6")
set(_GSPLAT_EFFECTIVE_VCPKG_MAX_CONCURRENCY "${GSPLAT_VCPKG_MAX_CONCURRENCY}")
if(_GSPLAT_EFFECTIVE_VCPKG_MAX_CONCURRENCY STREQUAL "")
    if(DEFINED ENV{VCPKG_MAX_CONCURRENCY} AND NOT "$ENV{VCPKG_MAX_CONCURRENCY}" STREQUAL "")
        set(_GSPLAT_EFFECTIVE_VCPKG_MAX_CONCURRENCY "$ENV{VCPKG_MAX_CONCURRENCY}")
    elseif(DEFINED ENV{CMAKE_BUILD_PARALLEL_LEVEL} AND NOT "$ENV{CMAKE_BUILD_PARALLEL_LEVEL}" STREQUAL "")
        set(_GSPLAT_EFFECTIVE_VCPKG_MAX_CONCURRENCY "$ENV{CMAKE_BUILD_PARALLEL_LEVEL}")
        if(_GSPLAT_EFFECTIVE_VCPKG_MAX_CONCURRENCY MATCHES "^[1-9][0-9]*$" AND
           _GSPLAT_EFFECTIVE_VCPKG_MAX_CONCURRENCY GREATER 6)
            set(_GSPLAT_EFFECTIVE_VCPKG_MAX_CONCURRENCY 6)
        endif()
    else()
        include(ProcessorCount)
        ProcessorCount(_GSPLAT_HOST_PROCESSOR_COUNT)
        if(_GSPLAT_HOST_PROCESSOR_COUNT EQUAL 0)
            set(_GSPLAT_EFFECTIVE_VCPKG_MAX_CONCURRENCY 6)
        elseif(_GSPLAT_HOST_PROCESSOR_COUNT GREATER 6)
            set(_GSPLAT_EFFECTIVE_VCPKG_MAX_CONCURRENCY 6)
        else()
            set(_GSPLAT_EFFECTIVE_VCPKG_MAX_CONCURRENCY "${_GSPLAT_HOST_PROCESSOR_COUNT}")
        endif()
    endif()
endif()
if(NOT _GSPLAT_EFFECTIVE_VCPKG_MAX_CONCURRENCY MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "GSPLAT_VCPKG_MAX_CONCURRENCY must resolve to a positive integer, got '${_GSPLAT_EFFECTIVE_VCPKG_MAX_CONCURRENCY}'")
endif()
set(ENV{VCPKG_MAX_CONCURRENCY} "${_GSPLAT_EFFECTIVE_VCPKG_MAX_CONCURRENCY}")
message(STATUS "vcpkg package build concurrency limited to ${_GSPLAT_EFFECTIVE_VCPKG_MAX_CONCURRENCY}")
unset(_GSPLAT_EFFECTIVE_VCPKG_MAX_CONCURRENCY)
unset(_GSPLAT_HOST_PROCESSOR_COUNT)

# Suppress CMake developer warnings
set(CMAKE_SUPPRESS_DEVELOPER_WARNINGS ON CACHE BOOL "" FORCE)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Default to Release build
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    message(STATUS "No build type specified, defaulting to Release")
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/VcpkgProfiles.cmake")
gsplat_validate_vcpkg_profile()

project(GeosunSplat VERSION 2.0.0 LANGUAGES CUDA CXX C)

if(GSPLAT_ENABLE_GUI AND NOT WIN32)
    message(FATAL_ERROR "GSPLAT_ENABLE_GUI is only supported on Windows (Win32/D3D11)")
endif()

if(WIN32)
    # Public headers can include windows.h in consumers such as the test targets.
    add_compile_definitions(NOMINMAX)
    enable_language(RC)
endif()
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/WindowsVersionResource.cmake")

if(GSPLAT_DELIVERY_MODE)
    add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:GSPLAT_DELIVERY_MODE=1>)
    set(GSPLAT_PRODUCT_NAME "Geosun 3DGS")
    set(GSPLAT_PRODUCT_COMMAND "gs_train")
    set(GSPLAT_LOG_FILENAME "")
    set(GSPLAT_LEGAL_COPYRIGHT "Copyright (c) 2026 Geosun")
else()
    set(GSPLAT_PRODUCT_NAME "Geosun Splat")
    set(GSPLAT_PRODUCT_COMMAND "geosunsplat")
    set(GSPLAT_LOG_FILENAME "geosunsplat.log")
    set(GSPLAT_LEGAL_COPYRIGHT "Copyright (c) 2026 Geosun (derived from LichtFeld Studio, GPL-3.0-or-later)")
endif()
configure_file(cmake/product_identity.hpp.in include/product_identity.hpp @ONLY)
add_compile_definitions(LFS_STATIC_BUILD)

# The application ships CUDA DLLs and links CUDA::cudart throughout the target graph.
# Keep CUDA language targets on the shared runtime as well; MSVC otherwise adds
# cudart_static.lib implicitly, which collides with cudart.lib when linking DLLs.
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared CACHE STRING "CUDA runtime linkage" FORCE)

# Whole-program CUDA embeds a separate device program per translation unit.
# Shared weak template stubs can otherwise select a program with different math flags.
add_compile_options($<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--static-global-template-stub=true>)

# Compress both PTX and SASS ELF images inside fatbinaries in non-Debug builds.
# CUDA 12.8+ supports --compress-mode=size; the driver decompresses lazily on module load.
add_compile_options($<$<AND:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>,$<NOT:$<CONFIG:Debug>>>:-Xfatbin=-compress-all>)
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
    add_compile_options($<$<AND:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>,$<NOT:$<CONFIG:Debug>>>:--compress-mode=size>)
endif()

# On Windows with a multi-config generator (MSVC/Visual Studio, Ninja Multi-Config),
# route all build outputs to build/<Config>/ so Debug and Release binaries are
# separated. Single-config generators (Ninja, NMake) use a flat binary dir —
# the selected CMAKE_BUILD_TYPE is baked in at configure time, so no subdirectory
# is needed; each target's per-target RUNTIME_OUTPUT_DIRECTORY (set to
# ${CMAKE_BINARY_DIR}) ensures a flat layout under build/.
# Linux: same per-target convention applies; no override needed here.
# The else() branch explicitly sets to "" to override any stale cached value.
get_property(_IS_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(WIN32 AND _IS_MULTI_CONFIG)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIG>")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIG>")
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIG>")
else()
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "")
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "")
endif()

# Disable C++20 module scanning
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

set(GIT_SRC_DIR "${CMAKE_SOURCE_DIR}")
set(GIT_VERSION_HEADER "${CMAKE_BINARY_DIR}/include/git_version.h")
include("${CMAKE_SOURCE_DIR}/cmake/GenerateGitVersion.cmake")
add_custom_target(gsplat_git_version ALL
    BYPRODUCTS "${CMAKE_BINARY_DIR}/include/git_version.h"
    COMMAND ${CMAKE_COMMAND}
            "-DGIT_SRC_DIR=${CMAKE_SOURCE_DIR}"
            "-DGIT_VERSION_HEADER=${CMAKE_BINARY_DIR}/include/git_version.h"
            "-DGSPLAT_PROJECT_VERSION=${PROJECT_VERSION}"
            -P "${CMAKE_SOURCE_DIR}/cmake/GenerateGitVersion.cmake"
    COMMENT "Refreshing git_version.h"
    VERBATIM
)

option(GSPLAT_FAST_COMPILE "Optimize measured slow C++ components for build speed instead of runtime speed (WIN32 only)" OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/DeveloperOptions.cmake")

# PTX-only: smaller binary (~66MB vs ~750MB), JIT compiles at runtime
option(BUILD_CUDA_PTX_ONLY "Build PTX-only (JIT at runtime, ~5-15s first startup)" OFF)

# Portable: PTX-only + bundled libs, no tests
option(BUILD_PORTABLE "Build portable distribution" OFF)
if(BUILD_PORTABLE)
    set(BUILD_CUDA_PTX_ONLY ON CACHE BOOL "" FORCE)
    set(GSPLAT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    add_compile_definitions(GSPLAT_BUILD_PORTABLE=1)
    message(STATUS "Portable: PTX-only, tests disabled")
endif()

# Compiler caching is part of the default developer loop. Disable it for clean
# compiler benchmarks or when diagnosing a launcher-specific problem.
option(ENABLE_COMPILER_CACHE "Auto-detect and use sccache/ccache compiler launchers" ON)
set(GSPLAT_CUDA_COMPILER_CACHE "" CACHE STRING
    "Compiler cache for CUDA only: empty follows the auto-detected launcher, OFF disables CUDA caching, or name/path of a launcher such as ccache")
if(ENABLE_COMPILER_CACHE)
    if(NOT WIN32 AND
       NOT MSVC AND
       CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        option(COMPILER_CACHE_PATH_INDEPENDENT
            "Normalize checkout-local compiler paths for cross-worktree cache hits in Release/MinSizeRel builds"
            ON)
    endif()

    # CUDA caching disabled on Windows due to nvcc compatibility issues.
    find_program(SCCACHE_PROGRAM sccache)
    find_program(CCACHE_PROGRAM ccache)
    if(SCCACHE_PROGRAM)
        set(_gsplat_compiler_cache_program "${SCCACHE_PROGRAM}")
        set(_gsplat_compiler_cache_name "sccache")
    elseif(CCACHE_PROGRAM)
        set(_gsplat_compiler_cache_program "${CCACHE_PROGRAM}")
        set(_gsplat_compiler_cache_name "ccache")
    else()
        message(STATUS "Compiler cache: requested, but no launcher was found")
    endif()

    if(_gsplat_compiler_cache_program)
        set(_gsplat_compiler_cache_launcher "${_gsplat_compiler_cache_program}")
        set(_gsplat_compiler_cache_paths_normalized OFF)

        # MSVC has no equivalent prefix-map support, and the existing Windows
        # launcher behavior (including uncached CUDA) must remain unchanged.
        if(NOT WIN32 AND
           NOT MSVC AND
           CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$" AND
           COMPILER_CACHE_PATH_INDEPENDENT AND
           CMAKE_GENERATOR MATCHES "^Ninja" AND
           NOT _IS_MULTI_CONFIG AND
           CMAKE_BUILD_TYPE MATCHES "^(Release|MinSizeRel)$")
            # Prefix maps normalize __FILE__, but older cache versions still
            # hash absolute input paths and the map argument itself.
            set(_gsplat_compiler_cache_source_alias "${CMAKE_BINARY_DIR}/.gsplat-cache-source")
            if(EXISTS "${_gsplat_compiler_cache_source_alias}" OR
               IS_SYMLINK "${_gsplat_compiler_cache_source_alias}")
                file(REMOVE "${_gsplat_compiler_cache_source_alias}")
            endif()
            file(CREATE_LINK
                "${CMAKE_SOURCE_DIR}"
                "${_gsplat_compiler_cache_source_alias}"
                SYMBOLIC
                RESULT _gsplat_compiler_cache_link_result)
            if(NOT _gsplat_compiler_cache_link_result STREQUAL "0")
                message(FATAL_ERROR
                    "Failed to create compiler-cache source alias: ${_gsplat_compiler_cache_link_result}")
            endif()

            set(_gsplat_compiler_cache_launcher
                "${CMAKE_COMMAND}"
                "-DLFS_COMPILER_CACHE_PROGRAM=${_gsplat_compiler_cache_program}"
                "-DLFS_COMPILER_CACHE_SOURCE_ROOT=${CMAKE_SOURCE_DIR}"
                "-DLFS_COMPILER_CACHE_BINARY_ROOT=${CMAKE_BINARY_DIR}"
                -P "${CMAKE_SOURCE_DIR}/cmake/CompilerCacheLauncher.cmake"
                --)

            add_compile_options(
                "$<$<COMPILE_LANG_AND_ID:C,GNU,Clang,AppleClang>:-ffile-prefix-map=.gsplat-cache-source=.>"
                "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-ffile-prefix-map=.gsplat-cache-source=.>")
            set(_gsplat_compiler_cache_paths_normalized ON)
        endif()

        set(CMAKE_C_COMPILER_LAUNCHER ${_gsplat_compiler_cache_launcher})
        set(CMAKE_CXX_COMPILER_LAUNCHER ${_gsplat_compiler_cache_launcher})
        if(WIN32)
            message(STATUS "Compiler cache: ${_gsplat_compiler_cache_name} (C/C++ only, CUDA uncached)")
        else()
            if(GSPLAT_CUDA_COMPILER_CACHE STREQUAL "")
                set(CMAKE_CUDA_COMPILER_LAUNCHER "${_gsplat_compiler_cache_program}")
            elseif(GSPLAT_CUDA_COMPILER_CACHE MATCHES "^(OFF|NO|FALSE|0)$")
                unset(CMAKE_CUDA_COMPILER_LAUNCHER)
                message(STATUS "Compiler cache: CUDA uncached (GSPLAT_CUDA_COMPILER_CACHE=${GSPLAT_CUDA_COMPILER_CACHE})")
            else()
                find_program(GSPLAT_CUDA_COMPILER_CACHE_PROGRAM NAMES "${GSPLAT_CUDA_COMPILER_CACHE}")
                if(NOT GSPLAT_CUDA_COMPILER_CACHE_PROGRAM)
                    message(FATAL_ERROR
                        "GSPLAT_CUDA_COMPILER_CACHE=${GSPLAT_CUDA_COMPILER_CACHE} was not found")
                endif()
                set(CMAKE_CUDA_COMPILER_LAUNCHER "${GSPLAT_CUDA_COMPILER_CACHE_PROGRAM}")
                message(STATUS "Compiler cache: CUDA via ${GSPLAT_CUDA_COMPILER_CACHE_PROGRAM}")
            endif()
            message(STATUS "Compiler cache: ${_gsplat_compiler_cache_name}")
            if(_gsplat_compiler_cache_paths_normalized)
                message(STATUS "Compiler cache: C/C++ checkout-local paths normalized")
            endif()
        endif()

        unset(_gsplat_compiler_cache_launcher)
        unset(_gsplat_compiler_cache_link_result)
        unset(_gsplat_compiler_cache_name)
        unset(_gsplat_compiler_cache_paths_normalized)
        unset(_gsplat_compiler_cache_program)
        unset(_gsplat_compiler_cache_source_alias)
    endif()
else()
    message(STATUS "Compiler cache: disabled")
endif()

if(MSVC)
    foreach(_gsplat_language IN ITEMS C CXX CUDA)
        set(CMAKE_${_gsplat_language}_COMPILER_LAUNCHER
            "${CMAKE_COMMAND}"
            -P "${CMAKE_SOURCE_DIR}/cmake/NormalizeMsvcFlags.cmake"
            --
            ${CMAKE_${_gsplat_language}_COMPILER_LAUNCHER})
    endforeach()
    unset(_gsplat_language)
endif()

# native_fs relies on MSVC's lexically_relative fix for \\?\ paths (LWG 3699, VS 2022 17.4).
if(MSVC AND MSVC_VERSION LESS 1934)
    message(FATAL_ERROR "GeosunSplat needs Visual Studio 2022 17.4 or newer, found MSVC ${MSVC_VERSION}")
endif()

# Minimum SM for PTX-only (75=Turing, 80=Ampere, 86=GA102, 89=Ada, 90=Hopper)
set(BUILD_CUDA_MIN_SM "75" CACHE STRING "Minimum SM for PTX-only builds")
# SMs that also get precompiled SASS in PTX-only builds (e.g. "86;89"); GPUs on other SMs still JIT from the PTX
set(BUILD_CUDA_REAL_SMS "" CACHE STRING "Extra SMs compiled to machine code in PTX-only builds")

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA setup
# On Windows, nvidia-smi.exe is in System32, but CMake might be running as 32-bit
# which causes WOW64 redirection. Explicitly search in Sysnative to avoid this.
if(WIN32)
    find_program(NVIDIA_SMI nvidia-smi
        PATHS "C:/Windows/Sysnative" "C:/Windows/System32"
        NO_DEFAULT_PATH)
    if(NOT NVIDIA_SMI)
        find_program(NVIDIA_SMI nvidia-smi)
    endif()
else()
    find_program(NVIDIA_SMI nvidia-smi)
endif()
if(NVIDIA_SMI)
    execute_process(
            COMMAND ${NVIDIA_SMI} --query-gpu=compute_cap --format=csv,noheader
            RESULT_VARIABLE NVIDIA_SMI_CAP_RESULT
            OUTPUT_VARIABLE DETECTED_COMPUTE_CAP
            ERROR_QUIET
            OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    string(REGEX REPLACE "\n.*" "" DETECTED_COMPUTE_CAP "${DETECTED_COMPUTE_CAP}")

    execute_process(
            COMMAND ${NVIDIA_SMI} --query-gpu=driver_version --format=csv,noheader
            RESULT_VARIABLE NVIDIA_SMI_DRIVER_RESULT
            OUTPUT_VARIABLE NVIDIA_DRIVER_VERSION
            ERROR_QUIET
            OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    string(REGEX REPLACE "\n.*" "" NVIDIA_DRIVER_VERSION "${NVIDIA_DRIVER_VERSION}")
    # nvidia-smi fails, printing its error to stdout, when the loaded driver and its libraries differ
    # (a driver update before a reboot) or no GPU answers. CUDA itself may still work: fall back as if
    # nvidia-smi were missing instead of reading the error as a version.
    if(NOT NVIDIA_SMI_CAP_RESULT EQUAL 0 OR NOT NVIDIA_SMI_DRIVER_RESULT EQUAL 0 OR
       NOT DETECTED_COMPUTE_CAP MATCHES "^[0-9]+\\.[0-9]+$" OR NOT NVIDIA_DRIVER_VERSION MATCHES "^[0-9]+(\\.[0-9]+)*$")
        message(WARNING "nvidia-smi could not query the GPU (${DETECTED_COMPUTE_CAP}); "
            "skipping the driver check. Reboot after a driver update.")
        set(NVIDIA_SMI_FAILED TRUE)
    endif()
endif()
if(NVIDIA_SMI AND NOT NVIDIA_SMI_FAILED)
    message(STATUS "Detected NVIDIA driver: ${NVIDIA_DRIVER_VERSION}")
    if(NVIDIA_DRIVER_VERSION VERSION_LESS "570")
        message(FATAL_ERROR "NVIDIA driver ${NVIDIA_DRIVER_VERSION} is too old. "
            "CUDA Toolkit 12.8 requires driver >= 570. "
            "Please update: https://www.nvidia.com/drivers")
    endif()

    message(STATUS "Detected GPU compute capability: ${DETECTED_COMPUTE_CAP}")
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.1)
        string(REPLACE "." "" GEOSUNSPLAT_CUDA_ARCH "${DETECTED_COMPUTE_CAP}")
    else()
        set(GEOSUNSPLAT_CUDA_ARCH "native")
    endif()
else()
    message(STATUS "No GPU found through nvidia-smi; using CUDA architecture 8.6 for this build")
    set(DETECTED_COMPUTE_CAP 8.6)
    set(GEOSUNSPLAT_CUDA_ARCH "86")
endif()


if(BUILD_CUDA_PTX_ONLY)
    # PTX-only: JIT compile at runtime, smaller binary
    if(NOT BUILD_CUDA_MIN_SM MATCHES "^[0-9]+$")
        message(FATAL_ERROR "BUILD_CUDA_MIN_SM must be an integer (70, 75, 86, 90, ...)")
    endif()
    if(BUILD_CUDA_MIN_SM LESS 70)
        message(FATAL_ERROR "BUILD_CUDA_MIN_SM must be >= 70")
    endif()

    set(GEOSUNSPLAT_CUDA_ARCH "${BUILD_CUDA_MIN_SM}-virtual")
    foreach(_sm IN LISTS BUILD_CUDA_REAL_SMS)
        if(NOT _sm MATCHES "^[0-9]+$" OR _sm LESS BUILD_CUDA_MIN_SM)
            message(FATAL_ERROR "BUILD_CUDA_REAL_SMS entries must be integers >= BUILD_CUDA_MIN_SM, got '${_sm}'")
        endif()
        list(APPEND GEOSUNSPLAT_CUDA_ARCH "${_sm}-real")
    endforeach()
    set(GSPLAT_RUNTIME_MIN_SM "${BUILD_CUDA_MIN_SM}")

    message(STATUS "CUDA: PTX-only (SM >= ${BUILD_CUDA_MIN_SM}, JIT at runtime)")
else()
    # Native GPU only
    string(REPLACE "." "" GSPLAT_RUNTIME_MIN_SM "${DETECTED_COMPUTE_CAP}")
    message(STATUS "CUDA: native (${GEOSUNSPLAT_CUDA_ARCH})")
endif()

if(NOT GSPLAT_RUNTIME_MIN_SM MATCHES "^[0-9]+$")
    message(WARNING "Could not derive a runtime SM floor from '${GSPLAT_RUNTIME_MIN_SM}'; "
        "falling back to 70. The startup GPU check will be permissive.")
    set(GSPLAT_RUNTIME_MIN_SM "70")
endif()
message(STATUS "Runtime GPU floor: SM ${GSPLAT_RUNTIME_MIN_SM}")

enable_language(CUDA)
find_package(CUDAToolkit 12.8 REQUIRED)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --extended-lambda --expt-relaxed-constexpr")
if(WIN32)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --diag-suppress 221,1394,1388 -Xcompiler=/wd4267 -Xcompiler=/Zc:preprocessor")
endif()

message(STATUS "CUDA Toolkit ${CUDAToolkit_VERSION} found at ${CUDAToolkit_TARGET_DIR}")

# Find packages
find_package(TBB REQUIRED)
find_package(Threads REQUIRED)
find_package(glm REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(args REQUIRED)
find_package(fmt CONFIG REQUIRED)
find_package(JPEG REQUIRED)
find_package(libjpeg-turbo CONFIG REQUIRED)
find_package(PNG REQUIRED)
find_package(TIFF REQUIRED)
find_package(ZLIB REQUIRED)
find_package(spdlog REQUIRED)
find_package(WebP REQUIRED)
find_package(LibArchive REQUIRED)
find_package(xxHash CONFIG REQUIRED)

# Zero-to-one clip-space depth [0, 1] for D3D11/CUDA rasterizer camera conventions.
target_compile_definitions(glm::glm INTERFACE GLM_FORCE_DEPTH_ZERO_TO_ONE)

if(GEOSUNSPLAT_CUDA_ARCH)
    set(CMAKE_CUDA_ARCHITECTURES "${GEOSUNSPLAT_CUDA_ARCH}" CACHE STRING "CUDA architectures" FORCE)
endif()

# Adaptive CUDA parallel compilation: balance nvcc internal threads (--split-compile / --threads)
# with Ninja JOB_POOLS so heavy CUDA units use all cores without oversubscribing host RAM.
include(ProcessorCount)
ProcessorCount(_gsplat_host_cores)
if(NOT _gsplat_host_cores OR _gsplat_host_cores LESS 1)
    set(_gsplat_host_cores 8)
endif()
cmake_host_system_information(RESULT _gsplat_host_ram_mb QUERY TOTAL_PHYSICAL_MEMORY)
if(NOT _gsplat_host_ram_mb OR _gsplat_host_ram_mb LESS 1024)
    set(_gsplat_host_ram_mb 16384)
endif()
math(EXPR _gsplat_host_ram_gb "(${_gsplat_host_ram_mb} + 512) / 1024")
list(LENGTH CMAKE_CUDA_ARCHITECTURES _gsplat_cuda_arch_count)
if(_gsplat_cuda_arch_count LESS 1)
    set(_gsplat_cuda_arch_count 1)
endif()

set(GSPLAT_CUDA_SPLIT_COMPILE "AUTO" CACHE STRING
    "Threads for nvcc --split-compile in non-Debug builds (AUTO, 0/1 to disable, or positive integer)")
set(GSPLAT_CUDA_NVCC_THREADS "AUTO" CACHE STRING
    "Threads for nvcc --threads when building multiple CUDA architectures (AUTO, 1 to disable, or positive integer)")
set(GSPLAT_CUDA_COMPILE_JOBS "AUTO" CACHE STRING
    "Ninja JOB_POOLS concurrency cap for CUDA library targets (AUTO, 0 to disable, or positive integer)")

if(GSPLAT_CUDA_SPLIT_COMPILE STREQUAL "AUTO")
    if(_gsplat_cuda_arch_count GREATER 1)
        set(_gsplat_effective_split_compile 2)
    elseif(_gsplat_host_cores GREATER_EQUAL 8)
        set(_gsplat_effective_split_compile 4)
    else()
        set(_gsplat_effective_split_compile 2)
    endif()
elseif(GSPLAT_CUDA_SPLIT_COMPILE MATCHES "^[0-9]+$")
    set(_gsplat_effective_split_compile "${GSPLAT_CUDA_SPLIT_COMPILE}")
else()
    message(FATAL_ERROR "GSPLAT_CUDA_SPLIT_COMPILE must be AUTO or a non-negative integer, got '${GSPLAT_CUDA_SPLIT_COMPILE}'")
endif()

if(GSPLAT_CUDA_NVCC_THREADS STREQUAL "AUTO")
    if(_gsplat_cuda_arch_count GREATER 1)
        set(_gsplat_effective_nvcc_threads "${_gsplat_cuda_arch_count}")
        if(_gsplat_effective_nvcc_threads GREATER 4)
            set(_gsplat_effective_nvcc_threads 4)
        endif()
        if(_gsplat_effective_nvcc_threads GREATER _gsplat_host_cores)
            set(_gsplat_effective_nvcc_threads "${_gsplat_host_cores}")
        endif()
    else()
        set(_gsplat_effective_nvcc_threads 1)
    endif()
elseif(GSPLAT_CUDA_NVCC_THREADS MATCHES "^[0-9]+$")
    set(_gsplat_effective_nvcc_threads "${GSPLAT_CUDA_NVCC_THREADS}")
else()
    message(FATAL_ERROR "GSPLAT_CUDA_NVCC_THREADS must be AUTO or a non-negative integer, got '${GSPLAT_CUDA_NVCC_THREADS}'")
endif()

if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.0 AND _gsplat_effective_split_compile GREATER 1)
        add_compile_options(
            $<$<AND:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>,$<NOT:$<CONFIG:Debug>>>:--split-compile=${_gsplat_effective_split_compile}>
        )
    endif()
    if(_gsplat_cuda_arch_count GREATER 1 AND _gsplat_effective_nvcc_threads GREATER 1)
        add_compile_options(
            $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--threads=${_gsplat_effective_nvcc_threads}>
        )
    endif()
endif()

set(_gsplat_effective_cuda_jobs 0)
if(CMAKE_GENERATOR MATCHES "Ninja")
    if(GSPLAT_CUDA_COMPILE_JOBS STREQUAL "AUTO")
        # nvcc spends much of its wall time in single-threaded stages (cudafe++,
        # host cl, ptxas, fatbinary), so --split-compile only bursts during cicc.
        # Reserve ~2 threads per single-arch job (or nvcc_threads per multi-arch job)
        # and ~2 GB RAM per single-arch job (~4 GB for multi-arch) to saturate CPUs
        # without risking OOM.
        set(_gsplat_nvcc_t_for_pool 1)
        if(_gsplat_cuda_arch_count GREATER 1 AND _gsplat_effective_nvcc_threads GREATER 1)
            set(_gsplat_nvcc_t_for_pool "${_gsplat_effective_nvcc_threads}")
        endif()
        if(_gsplat_nvcc_t_for_pool GREATER 1)
            math(EXPR _gsplat_jobs_by_cores "${_gsplat_host_cores} / ${_gsplat_nvcc_t_for_pool}")
            math(EXPR _gsplat_jobs_by_ram "${_gsplat_host_ram_gb} / 4")
        else()
            math(EXPR _gsplat_jobs_by_cores "${_gsplat_host_cores} / 2")
            math(EXPR _gsplat_jobs_by_ram "${_gsplat_host_ram_gb} / 2")
        endif()
        if(_gsplat_jobs_by_cores LESS 2)
            set(_gsplat_jobs_by_cores 2)
        endif()
        if(_gsplat_jobs_by_ram LESS 2)
            set(_gsplat_jobs_by_ram 2)
        endif()
        if(_gsplat_jobs_by_cores LESS _gsplat_jobs_by_ram)
            set(_gsplat_effective_cuda_jobs "${_gsplat_jobs_by_cores}")
        else()
            set(_gsplat_effective_cuda_jobs "${_gsplat_jobs_by_ram}")
        endif()
    elseif(GSPLAT_CUDA_COMPILE_JOBS MATCHES "^[0-9]+$")
        set(_gsplat_effective_cuda_jobs "${GSPLAT_CUDA_COMPILE_JOBS}")
    else()
        message(FATAL_ERROR "GSPLAT_CUDA_COMPILE_JOBS must be AUTO or a non-negative integer, got '${GSPLAT_CUDA_COMPILE_JOBS}'")
    endif()

    if(_gsplat_effective_cuda_jobs GREATER 0)
        set_property(GLOBAL APPEND PROPERTY JOB_POOLS "cuda_compile=${_gsplat_effective_cuda_jobs}")
    endif()
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    if(NOT MSVC)
        set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O0")
    endif()
    set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -g -O0")
endif()

# External dependencies (EXCLUDE_FROM_ALL to handle install ourselves)
add_subdirectory(external EXCLUDE_FROM_ALL)

# Keep GeosunSplat's ordinary MSVC translation units on nvcc's conforming host
# preprocessor and report the selected C++ language version accurately.
# This is intentionally added after external/ so vendored targets keep their
# upstream compiler settings.
# Template-heavy C++ units can exceed the COFF section limit, especially in
# Debug. Enable large objects consistently instead of maintaining a file allowlist.
if(MSVC)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

if(GSPLAT_ENABLE_CUDA_DEVICE_DEBUG)
    add_compile_options($<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>)
else()
    # Device debug already includes line information; passing both flags makes
    # nvcc and ptxas warn about the redundant, overridden -lineinfo option.
    add_compile_options($<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-lineinfo>)
endif()

add_compile_definitions(
    $<$<CONFIG:Debug>:DEBUG_BUILD>
    $<$<CONFIG:Release,RelWithDebInfo,MinSizeRel>:RELEASE_BUILD>
)

# =============================================================================
# LIBRARY MODULES
# =============================================================================
# Add gsplat_raster_backend first: it has no internal module dependencies, so
# Ninja launches its heavy CUDA kernels immediately at t=0 instead of queueing
# them behind core/io compilation.
add_subdirectory(src/training/rasterization/gsplat)
add_subdirectory(src/diagnostics) # Shared diagnostics/profiling module
add_subdirectory(src/core)        # Core module (geosun::splat::core namespace)
add_subdirectory(src/training)    # Training module (geosun::splat::training namespace)
add_subdirectory(src/io)          # I/O module (geosun::splat::io namespace)
add_subdirectory(src/geometry)    # Geometry utilities

if(CMAKE_GENERATOR MATCHES "Ninja" AND _gsplat_effective_cuda_jobs GREATER 0)
    foreach(_gsplat_cuda_target IN ITEMS
        gsplat_raster_backend
        gsplat_tensor_kernels
        gsplat_training_kernels
        gsplat_core_cuda
        gsplat_io_cuda
        gsplat_adam_cuda
        gsplat_nn_kernels
    )
        if(TARGET ${_gsplat_cuda_target})
            set_property(TARGET ${_gsplat_cuda_target} PROPERTY JOB_POOL_COMPILE cuda_compile)
        endif()
    endforeach()
    unset(_gsplat_cuda_target)
endif()

if(TARGET gsplat_core)
    add_dependencies(gsplat_core gsplat_git_version)
endif()

# =============================================================================
# MAIN EXECUTABLE & RUNTIME DEPLOYMENT
# =============================================================================
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/DeployRuntimeDeps.cmake")

if(GSPLAT_ENABLE_GUI)
    add_subdirectory(src/gui)
endif()

add_subdirectory(src/app)

if(GSPLAT_FAST_COMPILE AND MSVC)
    function(gsplat_enable_fast_cxx_compile target)
        if(TARGET ${target})
            target_compile_options(${target} PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:/Od>
                $<$<COMPILE_LANGUAGE:CXX>:/Ob0>
            )
        endif()
    endfunction()

    foreach(_gsplat_fast_target IN ITEMS
        gsplat_core
        gsplat_training
        gsplat_io
        gsplat_app
    )
        gsplat_enable_fast_cxx_compile(${_gsplat_fast_target})
    endforeach()
endif()

if(MSVC AND TARGET GeosunSplat)
    set_property(DIRECTORY ${CMAKE_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT GeosunSplat)
endif()

# =============================================================================
# TESTING (Optional)
# =============================================================================
if(GSPLAT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
    message(STATUS "Tests enabled. Build target 'geosunsplat_tests' and run with 'ctest --output-on-failure'")
endif()

# =============================================================================
# BUILD INFO & OPTIMIZATIONS
# =============================================================================
message(STATUS "===========================================")
message(STATUS "Build Configuration:")
message(STATUS "  CUDA Version: ${CUDAToolkit_VERSION}")
message(STATUS "  CUDA Archs: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "  CUDA Parallel: split-compile=${_gsplat_effective_split_compile}, nvcc-threads=${_gsplat_effective_nvcc_threads}, job-pool=${_gsplat_effective_cuda_jobs} (host ${_gsplat_host_cores}T / ${_gsplat_host_ram_gb}GB)")
message(STATUS "  WebP Found: ${WebP_FOUND}")
message(STATUS "  LibArchive Found: ${LibArchive_FOUND}")
message(STATUS "  Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "  CUDA Standard: ${CMAKE_CUDA_STANDARD}")
message(STATUS "  Tests: ${GSPLAT_BUILD_TESTS}")
message(STATUS "  Portable Build: ${BUILD_PORTABLE}")
message(STATUS "  GUI Enabled: ${GSPLAT_ENABLE_GUI}")
message(STATUS "===========================================")

if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_BINARY_DIR}/install" CACHE PATH "" FORCE)
endif()

set(CMAKE_INSTALL_UCRT_LIBRARIES FALSE)
set(CMAKE_INSTALL_SYSTEM_RUNTIME_COMPONENT runtime)
set(CMAKE_INSTALL_OPENMP_LIBRARIES TRUE)

include(GNUInstallDirs)
include(InstallRequiredSystemLibraries)

if(CMAKE_GENERATOR MATCHES "Ninja")
    add_custom_target(build_stats
        COMMAND ${CMAKE_COMMAND} -P ${CMAKE_SOURCE_DIR}/cmake/BuildStats.cmake
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
        COMMENT "Build time statistics by module"
    )
endif()
