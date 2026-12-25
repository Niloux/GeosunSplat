# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

find_package(imgui CONFIG REQUIRED)
find_package(implot CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)

add_library(gsplat_gui STATIC
    app_context.hpp
    app_context.cpp
    command_palette.hpp
    command_palette.cpp
    confirm_modals.hpp
    confirm_modals.cpp
    cuda_renderer.hpp
    cuda_renderer.cpp
    cuda_renderer_kernels.cu
    d3d11_host.hpp
    d3d11_host.cpp
    export_modal.hpp
    export_modal.cpp
    gui_entry.hpp
    gui_entry.cpp
    gui_helpers.hpp
    gui_helpers.cpp
    image_compare.hpp
    image_compare.cpp
    nav_camera.hpp
    nav_camera.cpp
    outliner_panel.hpp
    outliner_panel.cpp
    params_panel.hpp
    params_panel.cpp
    sidebar_panel.hpp
    sidebar_panel.cpp
    start_train_modal.hpp
    start_train_modal.cpp
    status_bar.hpp
    status_bar.cpp
    telemetry_dock.hpp
    telemetry_dock.cpp
    telemetry_math.hpp
    theme.hpp
    theme.cpp
    title_bar.hpp
    title_bar.cpp
    toast_overlay.hpp
    toast_overlay.cpp
    ui_state.hpp
    ui_state.cpp
    viewport_bridge.hpp
    viewport_bridge.cpp
    viewport_stage.hpp
    viewport_stage.cpp
)

if(GSPLAT_ENABLE_MESH)
    target_sources(gsplat_gui PRIVATE
        mesh_flow.hpp
        mesh_flow.cpp
        mesh_modal.hpp
        mesh_modal.cpp
        mesh_viewer/d3d11_mesh_renderer.hpp
        mesh_viewer/d3d11_mesh_renderer.cpp
        mesh_viewer/mesh_render_types.hpp
        mesh_viewer/mesh_viewport_controller.hpp
        mesh_viewer/mesh_viewport_controller.cpp
        mesh_viewer/osgb_lod_streamer.hpp
        mesh_viewer/osgb_lod_streamer.cpp
    )
    target_link_libraries(gsplat_gui PRIVATE gsplat_mesh d3dcompiler)
endif()

target_include_directories(gsplat_gui
    PUBLIC
        ${CMAKE_SOURCE_DIR}/src
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/src/training
        ${CUDAToolkit_INCLUDE_DIRS}
)

target_compile_definitions(gsplat_gui PRIVATE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    UNICODE
    _UNICODE
)

target_compile_features(gsplat_gui PRIVATE cxx_std_23)

set_target_properties(gsplat_gui PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${GEOSUNSPLAT_CUDA_ARCH}"
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON
)

target_compile_options(gsplat_gui PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr -Xcompiler=/utf-8>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr -Xcompiler=/DNDEBUG -Xcompiler=/utf-8>
)

target_link_libraries(gsplat_gui
    PUBLIC
        gsplat_app
    PRIVATE
        gsplat_raster_backend
        imgui::imgui
        implot::implot
        CUDA::cudart
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        glm::glm
        d3d11
        dxgi
        dwmapi
        ole32
        shell32
        comdlg32
)
