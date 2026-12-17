# Copyright (c) 2026 Geosun. All rights reserved.

include_guard(GLOBAL)
include(GNUInstallDirs)

function(_gsplat_copy_dlls_batched target dll_list comment_str debug_only)
    list(LENGTH dll_list _dll_count)
    if(_dll_count EQUAL 0)
        return()
    endif()

    set(_copy_cmd "copy_if_different")
    if(debug_only)
        set(_copy_cmd "$<IF:$<CONFIG:Debug>,copy_if_different,true>")
    endif()

    math(EXPR _last_dll "${_dll_count} - 1")
    foreach(_batch_start RANGE 0 ${_last_dll} 16)
        list(SUBLIST dll_list ${_batch_start} 16 _dll_batch)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E ${_copy_cmd}
                ${_dll_batch}
                "$<TARGET_FILE_DIR:${target}>"
            COMMENT "${comment_str}"
        )
    endforeach()
endfunction()

function(gsplat_deploy_runtime_deps)
    cmake_parse_arguments(ARG "DEPLOY_GUI_FONTS" "TARGET" "" ${ARGN})
    if(NOT ARG_TARGET)
        message(FATAL_ERROR "gsplat_deploy_runtime_deps requires TARGET")
    endif()

    if(WIN32)
        if(CUDAToolkit_FOUND)
            file(GLOB _cuda_dlls
                "${CUDAToolkit_BIN_DIR}/cudart64*.dll"
                "${CUDAToolkit_BIN_DIR}/curand64*.dll"
                "${CUDAToolkit_BIN_DIR}/nvjpeg64*.dll"
                "${CUDAToolkit_BIN_DIR}/x64/cudart64*.dll"
                "${CUDAToolkit_BIN_DIR}/x64/curand64*.dll"
                "${CUDAToolkit_BIN_DIR}/x64/nvjpeg64*.dll"
            )
            _gsplat_copy_dlls_batched(${ARG_TARGET} "${_cuda_dlls}"
                "Copying CUDA runtime DLLs for ${ARG_TARGET}" FALSE)
        endif()

        if(DEFINED VCPKG_TARGET_TRIPLET)
            set(_vcpkg_bin "${CMAKE_BINARY_DIR}/vcpkg_installed/${VCPKG_TARGET_TRIPLET}")
            file(GLOB _vcpkg_release_dlls CONFIGURE_DEPENDS "${_vcpkg_bin}/bin/*.dll")
            file(GLOB _vcpkg_debug_dlls CONFIGURE_DEPENDS "${_vcpkg_bin}/debug/bin/*.dll")
            _gsplat_copy_dlls_batched(${ARG_TARGET} "${_vcpkg_release_dlls}"
                "Copying vcpkg release DLLs for ${ARG_TARGET}" FALSE)
            _gsplat_copy_dlls_batched(${ARG_TARGET} "${_vcpkg_debug_dlls}"
                "Copying vcpkg debug DLLs for ${ARG_TARGET} (Debug only)" TRUE)
        endif()
    endif()

    if(ARG_DEPLOY_GUI_FONTS)
        add_custom_command(TARGET ${ARG_TARGET} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory
                "$<TARGET_FILE_DIR:${ARG_TARGET}>/assets/fonts"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${CMAKE_SOURCE_DIR}/resources/fonts/Inter-Regular.ttf"
                "${CMAKE_SOURCE_DIR}/resources/fonts/Inter-SemiBold.ttf"
                "${CMAKE_SOURCE_DIR}/resources/fonts/JetBrainsMono-Regular.ttf"
                "$<TARGET_FILE_DIR:${ARG_TARGET}>/assets/fonts"
            COMMENT "Copying UI fonts for ${ARG_TARGET}"
        )
    endif()

    set(_eval_weights_src "${CMAKE_SOURCE_DIR}/resources/weights/perceptual_vgg16_fp16.bin")
    if(GSPLAT_DEPLOY_EVAL_WEIGHTS AND NOT GSPLAT_DELIVERY_MODE AND EXISTS "${_eval_weights_src}")
        add_custom_command(TARGET ${ARG_TARGET} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory
                "$<TARGET_FILE_DIR:${ARG_TARGET}>/assets/weights"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${_eval_weights_src}"
                "$<TARGET_FILE_DIR:${ARG_TARGET}>/assets/weights/perceptual_vgg16_fp16.bin"
            COMMENT "Copying perceptual eval weights for ${ARG_TARGET}"
        )
    endif()
endfunction()

function(gsplat_install_runtime)
    cmake_parse_arguments(ARG "INSTALL_GUI_FONTS" "TARGET;COMPONENT" "" ${ARGN})
    if(NOT ARG_TARGET)
        message(FATAL_ERROR "gsplat_install_runtime requires TARGET")
    endif()
    if(NOT ARG_COMPONENT)
        set(ARG_COMPONENT runtime)
    endif()

    set(_runtime_set "")
    if(WIN32)
        set(_runtime_set RUNTIME_DEPENDENCY_SET gsplat_app_runtime)
    endif()

    install(TARGETS ${ARG_TARGET} ${_runtime_set}
        COMPONENT ${ARG_COMPONENT}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )

    if(WIN32)
        install(CODE "if(POLICY CMP0207)\n    cmake_policy(SET CMP0207 NEW)\nendif()"
            COMPONENT ${ARG_COMPONENT})
        install(RUNTIME_DEPENDENCY_SET gsplat_app_runtime
            DIRECTORIES "$<TARGET_FILE_DIR:${ARG_TARGET}>"
            PRE_EXCLUDE_REGEXES
                [[^[Aa][Pp][Ii]-[Mm][Ss]-]]
                [[^[Ee][Xx][Tt]-[Mm][Ss]-]]
                [[^[Uu][Cc][Rr][Tt][Bb][Aa][Ss][Ee][.][Dd][Ll][Ll]$]]
                [[^[Nn][Vv][Cc][Uu][Dd][Aa][.][Dd][Ll][Ll]$]]
            POST_EXCLUDE_REGEXES
                [[.*[Ss]ystem32[/\\].*]]
                [[.*[Ss]ys[Ww][Oo][Ww]64[/\\].*]]
                [[.*[Ww]indows [Kk]its[/\\].*]]
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
            COMPONENT ${ARG_COMPONENT}
        )
    endif()

    if(ARG_INSTALL_GUI_FONTS OR GSPLAT_ENABLE_GUI)
        install(FILES
            "${CMAKE_SOURCE_DIR}/resources/fonts/Inter-Regular.ttf"
            "${CMAKE_SOURCE_DIR}/resources/fonts/Inter-SemiBold.ttf"
            "${CMAKE_SOURCE_DIR}/resources/fonts/JetBrainsMono-Regular.ttf"
            DESTINATION "${CMAKE_INSTALL_BINDIR}/assets/fonts"
            COMPONENT ${ARG_COMPONENT}
        )
    endif()

    if(NOT GSPLAT_DELIVERY_MODE)
        set(_eval_weights_install_src "${CMAKE_SOURCE_DIR}/resources/weights/perceptual_vgg16_fp16.bin")
        if(GSPLAT_DEPLOY_EVAL_WEIGHTS AND EXISTS "${_eval_weights_install_src}")
            install(FILES
                "${_eval_weights_install_src}"
                DESTINATION "${CMAKE_INSTALL_BINDIR}/assets/weights"
                COMPONENT ${ARG_COMPONENT}
            )
        endif()
        install(FILES
            "${CMAKE_SOURCE_DIR}/THIRD_PARTY_LICENSES.md"
            DESTINATION "."
            COMPONENT ${ARG_COMPONENT}
        )
        if(EXISTS "${CMAKE_SOURCE_DIR}/resources/licenses")
            install(DIRECTORY "${CMAKE_SOURCE_DIR}/resources/licenses/"
                DESTINATION "${CMAKE_INSTALL_DATADIR}/GeosunSplat/licenses"
                COMPONENT ${ARG_COMPONENT}
            )
        endif()
    endif()
endfunction()
