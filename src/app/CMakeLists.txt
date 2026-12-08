# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

set(_gsplat_app_sources
    runtime_context.cpp
    cli_parser.cpp
    headless_runner.cpp
    partition_training.cpp
    partition_train_cli.cpp
)
if(NOT GSPLAT_DELIVERY_MODE)
    list(APPEND _gsplat_app_sources training_session.cpp)
endif()

add_library(gsplat_app STATIC
    ${_gsplat_app_sources}
)

target_include_directories(gsplat_app
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_BINARY_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(gsplat_app
    PUBLIC
        gsplat_training
        gsplat_io
        gsplat_core
        gsplat_diagnostics
        gsplat_geometry
        gsplat_partition
        CUDA::cudart
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        taywee::args
)

target_compile_features(gsplat_app PUBLIC cxx_std_23)
set_target_properties(gsplat_app PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

if(MSVC)
    target_compile_options(gsplat_app PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
endif()

set(_geosunsplat_sources
    main.cpp
)
if(WIN32)
    list(APPEND _geosunsplat_sources
        ${CMAKE_SOURCE_DIR}/resources/geosunsplat.rc
        ${CMAKE_SOURCE_DIR}/resources/geosunsplat.manifest
    )
endif()

add_executable(GeosunSplat ${_geosunsplat_sources})
add_dependencies(GeosunSplat gsplat_git_version)

target_include_directories(GeosunSplat PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_BINARY_DIR}/include
)

target_link_libraries(GeosunSplat PRIVATE
    gsplat_app
    $<$<BOOL:${GSPLAT_ENABLE_GUI}>:gsplat_gui>
    $<$<AND:$<CXX_COMPILER_ID:GNU>,$<VERSION_GREATER_EQUAL:$<CXX_COMPILER_VERSION>,12>>:stdc++exp>
)

target_compile_definitions(GeosunSplat PRIVATE
    GSPLAT_MIN_SM=${GSPLAT_RUNTIME_MIN_SM}
    $<$<BOOL:${GSPLAT_ENABLE_GUI}>:GSPLAT_ENABLE_GUI=1>
    $<$<PLATFORM_ID:Windows>:NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE>
)

target_compile_features(GeosunSplat PRIVATE cxx_std_23)
set_target_properties(GeosunSplat PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${GEOSUNSPLAT_CUDA_ARCH}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

get_property(_gsplat_app_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(WIN32 AND _gsplat_app_multi_config)
    set_target_properties(GeosunSplat PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIG>"
    )
endif()

if(GSPLAT_DELIVERY_MODE)
    set_target_properties(GeosunSplat PROPERTIES OUTPUT_NAME "gs_train")
endif()

if(MSVC)
    target_compile_options(GeosunSplat PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
    if(GSPLAT_DELIVERY_MODE)
        target_link_options(GeosunSplat PRIVATE /DEBUG:NONE /OPT:REF /OPT:ICF)
    endif()
endif()

if(WIN32)
    gsplat_add_windows_version_resource(GeosunSplat "${GSPLAT_PRODUCT_NAME}")
endif()

if(COMMAND gsplat_deploy_runtime_deps)
    if(GSPLAT_ENABLE_GUI)
        gsplat_deploy_runtime_deps(TARGET GeosunSplat DEPLOY_GUI_FONTS)
    else()
        gsplat_deploy_runtime_deps(TARGET GeosunSplat)
    endif()
endif()

if(COMMAND gsplat_install_runtime)
    gsplat_install_runtime(TARGET GeosunSplat)
endif()
