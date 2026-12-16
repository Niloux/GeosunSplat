# Copyright (c) 2026 Geosun. All rights reserved.
cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    project(geosun_splat_raster LANGUAGES CXX CUDA)
    set(GSPLAT_RASTER_STANDALONE ON)
else()
    set(GSPLAT_RASTER_STANDALONE OFF)
endif()

add_library(gsplat_raster STATIC
    raster_forward.cu
    raster_backward.cu
)

target_include_directories(gsplat_raster PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

set_target_properties(gsplat_raster PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION OFF
)

if(MSVC)
    target_compile_options(gsplat_raster PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /WX /utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

target_compile_options(gsplat_raster PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:--use_fast_math>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:-diag-suppress=221>
)

find_package(CUDAToolkit REQUIRED)
target_link_libraries(gsplat_raster PUBLIC CUDA::cudart)

if(GSPLAT_RASTER_STANDALONE)
    enable_testing()
    if(NOT DEFINED CMAKE_PREFIX_PATH)
        get_filename_component(_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
        if(EXISTS "${_repo_root}/build-tests/vcpkg_installed/x64-windows")
            list(APPEND CMAKE_PREFIX_PATH "${_repo_root}/build-tests/vcpkg_installed/x64-windows")
        elseif(EXISTS "${_repo_root}/build-windows-release/vcpkg_installed/x64-windows")
            list(APPEND CMAKE_PREFIX_PATH "${_repo_root}/build-windows-release/vcpkg_installed/x64-windows")
        endif()
    endif()

    find_package(GTest CONFIG REQUIRED)

    add_executable(test_raster
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test_raster.cpp"
    )
    set_target_properties(test_raster PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
    )
    if(MSVC)
        target_compile_options(test_raster PRIVATE /W4 /WX /utf-8)
    endif()
    target_link_libraries(test_raster PRIVATE
        gsplat_raster
        GTest::gtest
        GTest::gtest_main
    )
    add_custom_command(TARGET test_raster POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_RUNTIME_DLLS:test_raster>
            $<TARGET_FILE_DIR:test_raster>
        COMMAND_EXPAND_LISTS
    )
    add_test(NAME test_raster COMMAND test_raster)
endif()
