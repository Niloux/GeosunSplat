# SPDX-FileCopyrightText: 2026 Geosun
# SPDX-License-Identifier: GPL-3.0-or-later

find_package(GTest CONFIG REQUIRED)

add_executable(geosunsplat_tests
    test_runtime_paths.cpp
    test_cli_and_params.cpp
    test_core_smoke.cpp
    test_cross_repo_contracts.cpp
    test_eval_rulers.cpp
    test_export_prepare.cpp
    test_gui_partition_session.cpp
    test_m2_frozen_tail_and_appearance.cpp
    test_math_audit_fixes.cpp
    test_micro_scene_e2e.cpp
    test_mrnf_fixes.cpp
    test_nvjpeg_io.cpp
    test_partitioning.cpp
    test_phase1_perf.cpp
    test_phase1_photometric.cpp
    test_phase2_perf.cpp
    test_quick_wins.cpp
    test_rad_lod.cpp
    test_run_artifacts.cpp
    test_skybox_boundary.cpp
    test_spherical_beta.cpp
    test_telemetry_curves.cpp
)

add_dependencies(geosunsplat_tests gsplat_git_version)

target_include_directories(geosunsplat_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/training
    ${CMAKE_BINARY_DIR}/include
)

target_link_libraries(geosunsplat_tests PRIVATE
    gsplat_app
    gsplat_core
    gsplat_io
    gsplat_training
    GTest::gtest_main
    nlohmann_json::nlohmann_json
    $<IF:$<TARGET_EXISTS:libjpeg-turbo::turbojpeg>,libjpeg-turbo::turbojpeg,libjpeg-turbo::turbojpeg-static>
)

if(GSPLAT_ENABLE_MESH)
    target_sources(geosunsplat_tests PRIVATE
        test_mesh_cli.cpp
        test_mesh_geometry.cpp
        test_mesh_lod_osgb.cpp
        test_mesh_texture_and_store.cpp
        test_mesh_tiled_streaming.cpp
        test_mesh_viewer_codecs.cpp
    )
    target_link_libraries(geosunsplat_tests PRIVATE
        gsplat_mesh
        gsplat_delaunay
    )
    if(GSPLAT_ENABLE_GUI)
        find_package(imgui CONFIG REQUIRED)
        target_link_libraries(geosunsplat_tests PRIVATE
            gsplat_gui
            d3d11
            imgui::imgui
        )
        target_compile_definitions(geosunsplat_tests PRIVATE GSPLAT_ENABLE_GUI=1)
    endif()
endif()

target_compile_features(geosunsplat_tests PRIVATE cxx_std_23)
set_target_properties(geosunsplat_tests PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${GEOSUNSPLAT_CUDA_ARCH}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

if(MSVC)
    target_compile_options(geosunsplat_tests PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
endif()

if(COMMAND gsplat_deploy_runtime_deps)
    gsplat_deploy_runtime_deps(TARGET geosunsplat_tests)
endif()

include(GoogleTest)
gtest_discover_tests(geosunsplat_tests
    WORKING_DIRECTORY $<TARGET_FILE_DIR:geosunsplat_tests>
    DISCOVERY_MODE PRE_TEST
)
