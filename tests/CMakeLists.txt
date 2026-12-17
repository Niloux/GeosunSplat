# Copyright (c) 2026 Geosun. All rights reserved.

find_package(GTest CONFIG REQUIRED)

add_executable(geosunsplat_tests
    test_base_io.cpp
    test_raster.cpp
    test_train.cpp
    test_app_cli.cpp
    ${CMAKE_SOURCE_DIR}/src/gui/ui_state.cpp
)

target_include_directories(geosunsplat_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/engine/raster
    ${CMAKE_BINARY_DIR}/include
)

target_link_libraries(geosunsplat_tests PRIVATE
    gsplat_app
    GTest::gtest
    GTest::gtest_main
)

target_compile_definitions(geosunsplat_tests PRIVATE
    $<$<PLATFORM_ID:Windows>:NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE>
)

target_compile_features(geosunsplat_tests PRIVATE cxx_std_23)
set_target_properties(geosunsplat_tests PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${GEOSUNSPLAT_CUDA_ARCH}"
)

if(MSVC)
    target_compile_options(geosunsplat_tests PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /utf-8 /EHsc>
    )
endif()

gsplat_deploy_runtime_deps(TARGET geosunsplat_tests)

include(GoogleTest)
gtest_discover_tests(geosunsplat_tests
    WORKING_DIRECTORY "$<TARGET_FILE_DIR:geosunsplat_tests>"
    DISCOVERY_TIMEOUT 30
)
