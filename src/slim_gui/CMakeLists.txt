# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

find_package(imgui CONFIG REQUIRED)
find_package(implot CONFIG REQUIRED)

add_executable(LichtFeld-Slim
    main.cpp
    d3d11_host.hpp
    d3d11_host.cpp
    theme.hpp
    theme.cpp
    cuda_renderer.hpp
    cuda_renderer.cpp
    cuda_renderer_kernels.cu
    nav_camera.hpp
    nav_camera.cpp
    params_panel.hpp
    params_panel.cpp
    image_compare.hpp
    image_compare.cpp
    session.hpp
    session.cpp
    ${CMAKE_SOURCE_DIR}/resources/lichtfeld-studio.rc
    ${CMAKE_SOURCE_DIR}/resources/lichtfeld-studio.manifest
)

add_dependencies(LichtFeld-Slim lfs_core_abi_stamp lfs_git_version)

target_include_directories(LichtFeld-Slim BEFORE PRIVATE
    "${LFS_CORE_ABI_INCLUDE_DIR}"
)

target_include_directories(LichtFeld-Slim PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/app/include
    ${CMAKE_SOURCE_DIR}/src/core/include
    ${CMAKE_SOURCE_DIR}/src/training
    ${CMAKE_SOURCE_DIR}/src/io/include
    ${CMAKE_SOURCE_DIR}/src/geometry/include
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_compile_definitions(LichtFeld-Slim PRIVATE
    LFS_MIN_SM=${LFS_RUNTIME_MIN_SM}
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    UNICODE
    _UNICODE
)

target_compile_features(LichtFeld-Slim PRIVATE cxx_std_23)

set_target_properties(LichtFeld-Slim PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${LichtFeld-Studio_CUDA_ARCH}"
    CUDA_SEPARABLE_COMPILATION OFF
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

target_compile_options(LichtFeld-Slim PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr -Xcompiler=/utf-8>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr -Xcompiler=/DNDEBUG -Xcompiler=/utf-8>
)

target_link_libraries(LichtFeld-Slim PRIVATE
    lfs_training
    lfs_io
    lfs_core
    lfs_diagnostics
    lfs_geometry
    fastlfs_backend
    gsplat_backend_lfs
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

lfs_add_windows_version_resource(LichtFeld-Slim "LichtFeld Slim")

# Ensure runtime DLLs and fonts are present even when building LichtFeld-Slim standalone.
if(TARGET nvimgcodec)
    add_dependencies(LichtFeld-Slim nvimgcodec)
    add_custom_command(TARGET LichtFeld-Slim POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:nvimgcodec>"
            "$<TARGET_FILE_DIR:LichtFeld-Slim>"
        COMMENT "Copying nvImageCodec library for LichtFeld-Slim"
    )
    if(TARGET nvjpeg_ext)
        add_dependencies(LichtFeld-Slim nvjpeg_ext)
        add_custom_command(TARGET LichtFeld-Slim POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:nvjpeg_ext>"
                "$<TARGET_FILE_DIR:LichtFeld-Slim>"
            COMMENT "Copying nvjpeg extension for LichtFeld-Slim"
        )
    endif()
    if(TARGET nvjpeg2k_ext)
        add_dependencies(LichtFeld-Slim nvjpeg2k_ext)
        add_custom_command(TARGET LichtFeld-Slim POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:nvjpeg2k_ext>"
                "$<TARGET_FILE_DIR:LichtFeld-Slim>"
            COMMENT "Copying nvjpeg2k extension for LichtFeld-Slim"
        )
        set(_slim_nvjpeg2k_rt "${CMAKE_BINARY_DIR}/_deps/nvjpeg2k_headers-src/lib/${CUDAToolkit_VERSION_MAJOR}/nvjpeg2k_0.dll")
        if(EXISTS "${_slim_nvjpeg2k_rt}")
            add_custom_command(TARGET LichtFeld-Slim POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${_slim_nvjpeg2k_rt}"
                    "$<TARGET_FILE_DIR:LichtFeld-Slim>/nvjpeg2k_0.dll"
                COMMENT "Copying nvjpeg2k runtime for LichtFeld-Slim"
            )
        endif()
    endif()
endif()

if(CUDAToolkit_FOUND)
    file(GLOB SLIM_CUDA_DLLS_1 "${CUDAToolkit_BIN_DIR}/cudart64*.dll" "${CUDAToolkit_BIN_DIR}/curand64*.dll")
    file(GLOB SLIM_CUDA_DLLS_2 "${CUDAToolkit_BIN_DIR}/x64/cudart64*.dll" "${CUDAToolkit_BIN_DIR}/x64/curand64*.dll")
    foreach(CUDA_DLL IN LISTS SLIM_CUDA_DLLS_1 SLIM_CUDA_DLLS_2)
        if(EXISTS "${CUDA_DLL}")
            add_custom_command(TARGET LichtFeld-Slim POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${CUDA_DLL}"
                    "$<TARGET_FILE_DIR:LichtFeld-Slim>"
            )
        endif()
    endforeach()
endif()

if(DEFINED VCPKG_TARGET_TRIPLET)
    file(GLOB _slim_vcpkg_dlls CONFIGURE_DEPENDS
        "${CMAKE_BINARY_DIR}/vcpkg_installed/${VCPKG_TARGET_TRIPLET}/bin/*.dll")
    list(FILTER _slim_vcpkg_dlls EXCLUDE REGEX "/(OpenEXR|OpenEXRUtil|Iex|IlmThread|Imath)-3_[0-9]+(_d)?[.]dll$")
    list(LENGTH _slim_vcpkg_dlls _slim_dll_count)
    if(_slim_dll_count GREATER 0)
        math(EXPR _slim_last_dll "${_slim_dll_count} - 1")
        foreach(_batch_start RANGE 0 ${_slim_last_dll} 16)
            list(SUBLIST _slim_vcpkg_dlls ${_batch_start} 16 _dll_batch)
            add_custom_command(TARGET LichtFeld-Slim POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    ${_dll_batch}
                    "$<TARGET_FILE_DIR:LichtFeld-Slim>"
            )
        endforeach()
    endif()
endif()

add_custom_command(TARGET LichtFeld-Slim POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:LichtFeld-Slim>/assets/fonts"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_SOURCE_DIR}/resources/fonts/Inter-Regular.ttf"
        "${CMAKE_SOURCE_DIR}/resources/fonts/Inter-SemiBold.ttf"
        "${CMAKE_SOURCE_DIR}/resources/fonts/JetBrainsMono-Regular.ttf"
        "$<TARGET_FILE_DIR:LichtFeld-Slim>/assets/fonts"
    COMMENT "Copying UI fonts for LichtFeld-Slim"
)
