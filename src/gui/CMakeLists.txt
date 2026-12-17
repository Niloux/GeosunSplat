# Copyright (c) 2026 Geosun. All rights reserved.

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

target_include_directories(gsplat_gui
    PUBLIC
        ${CMAKE_SOURCE_DIR}/src
    PRIVATE
        ${CUDAToolkit_INCLUDE_DIRS}
)

target_compile_definitions(gsplat_gui PRIVATE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
)

set_target_properties(gsplat_gui PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

if(MSVC)
    target_compile_options(gsplat_gui PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /utf-8 /EHsc>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4,/utf-8,/EHsc>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:--use_fast_math>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:-diag-suppress=221>
    )
endif()

target_link_libraries(gsplat_gui
    PUBLIC
        gsplat_app
        glm::glm
    PRIVATE
        imgui::imgui
        implot::implot
        CUDA::cudart
        d3d11
        dxgi
        dwmapi
        shell32
        ole32
)
