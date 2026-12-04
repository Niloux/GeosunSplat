# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

add_library(lfs_app STATIC
    runtime_context.cpp
    cli_parser.cpp
    training_session.cpp
    headless_runner.cpp
)

target_include_directories(lfs_app
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_BINARY_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(lfs_app
    PUBLIC
        lfs_training
        lfs_io
        lfs_core
        lfs_diagnostics
        lfs_geometry
        CUDA::cudart
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        taywee::args
)

target_compile_features(lfs_app PUBLIC cxx_std_23)
set_target_properties(lfs_app PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

if(MSVC)
    target_compile_options(lfs_app PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
endif()

set(_lichtfeld_slim_sources
    main.cpp
)
if(WIN32)
    list(APPEND _lichtfeld_slim_sources
        ${CMAKE_SOURCE_DIR}/resources/lichtfeld-studio.rc
        ${CMAKE_SOURCE_DIR}/resources/lichtfeld-studio.manifest
    )
endif()

add_executable(LichtFeld-Slim ${_lichtfeld_slim_sources})
add_dependencies(LichtFeld-Slim lfs_git_version)

target_include_directories(LichtFeld-Slim PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_BINARY_DIR}/include
)

target_link_libraries(LichtFeld-Slim PRIVATE
    lfs_app
    $<$<BOOL:${LFS_ENABLE_GUI}>:lfs_gui>
    $<$<AND:$<CXX_COMPILER_ID:GNU>,$<VERSION_GREATER_EQUAL:$<CXX_COMPILER_VERSION>,12>>:stdc++exp>
)

target_compile_definitions(LichtFeld-Slim PRIVATE
    LFS_MIN_SM=${LFS_RUNTIME_MIN_SM}
    $<$<BOOL:${LFS_ENABLE_GUI}>:LFS_ENABLE_GUI=1>
    $<$<PLATFORM_ID:Windows>:NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE>
)

target_compile_features(LichtFeld-Slim PRIVATE cxx_std_23)
set_target_properties(LichtFeld-Slim PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${LichtFeld-Studio_CUDA_ARCH}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

get_property(_lfs_app_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(WIN32 AND _lfs_app_multi_config)
    set_target_properties(LichtFeld-Slim PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIG>"
    )
endif()

if(MSVC)
    target_compile_options(LichtFeld-Slim PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
endif()

if(WIN32)
    lfs_add_windows_version_resource(LichtFeld-Slim "LichtFeld Slim")
endif()

if(COMMAND lfs_deploy_runtime_deps)
    if(LFS_ENABLE_GUI)
        lfs_deploy_runtime_deps(TARGET LichtFeld-Slim DEPLOY_GUI_FONTS)
    else()
        lfs_deploy_runtime_deps(TARGET LichtFeld-Slim)
    endif()
endif()

if(COMMAND lfs_install_runtime)
    lfs_install_runtime(TARGET LichtFeld-Slim)
endif()
