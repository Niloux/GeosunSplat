# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

include_guard(GLOBAL)
include(GNUInstallDirs)

function(_gsplat_resolve_nvjpeg2k_runtime out_file_var out_dir_var)
    set(${out_file_var} "" PARENT_SCOPE)
    set(${out_dir_var} "" PARENT_SCOPE)

    if(CUDAToolkit_VERSION_MAJOR)
        set(_cuda_major "${CUDAToolkit_VERSION_MAJOR}")
    else()
        set(_cuda_major "12")
    endif()

    set(_runtime_dir "")
    if(DEFINED NVJPEG2K_REDIST_ROOT AND EXISTS "${NVJPEG2K_REDIST_ROOT}/lib/${_cuda_major}")
        set(_runtime_dir "${NVJPEG2K_REDIST_ROOT}/lib/${_cuda_major}")
    elseif(EXISTS "${CMAKE_BINARY_DIR}/_deps/nvjpeg2k_headers-src/lib/${_cuda_major}")
        set(_runtime_dir "${CMAKE_BINARY_DIR}/_deps/nvjpeg2k_headers-src/lib/${_cuda_major}")
    endif()

    set(_runtime_file "")
    if(NOT _runtime_dir STREQUAL "")
        if(WIN32)
            if(EXISTS "${_runtime_dir}/nvjpeg2k_0.dll")
                set(_runtime_file "${_runtime_dir}/nvjpeg2k_0.dll")
            endif()
        elseif(UNIX)
            file(GLOB _candidates "${_runtime_dir}/libnvjpeg2k.so.*.*")
            list(SORT _candidates)
            if(_candidates)
                list(GET _candidates -1 _runtime_file)
            endif()
        endif()
    endif()

    if(_runtime_dir STREQUAL "")
        set(_runtime_dir "${CMAKE_BINARY_DIR}/_deps/nvjpeg2k_headers-src/lib/${_cuda_major}")
    endif()

    set(${out_file_var} "${_runtime_file}" PARENT_SCOPE)
    set(${out_dir_var} "${_runtime_dir}" PARENT_SCOPE)
endfunction()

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

function(gsplat_configure_shared_lib_rpath)
    if(NOT UNIX)
        return()
    endif()

    set(_build_rpath "$ORIGIN" "${CUDAToolkit_LIBRARY_DIR}")
    if(DEFINED VCPKG_TARGET_TRIPLET)
        list(APPEND _build_rpath "${CMAKE_BINARY_DIR}/vcpkg_installed/${VCPKG_TARGET_TRIPLET}/lib")
    endif()
    list(JOIN _build_rpath ":" _build_rpath)

    if(TARGET nvimgcodec)
        set_target_properties(nvimgcodec PROPERTIES
            BUILD_RPATH "${_build_rpath}"
            INSTALL_RPATH "$ORIGIN"
        )
    endif()

    foreach(_ext_target IN ITEMS nvjpeg_ext nvjpeg2k_ext)
        if(TARGET ${_ext_target})
            set_target_properties(${_ext_target} PROPERTIES
                BUILD_RPATH "${_build_rpath}"
                INSTALL_RPATH "$ORIGIN:$ORIGIN/../lib"
            )
        endif()
    endforeach()
endfunction()

function(gsplat_deploy_runtime_deps)
    cmake_parse_arguments(ARG "DEPLOY_GUI_FONTS" "TARGET" "" ${ARGN})
    if(NOT ARG_TARGET)
        message(FATAL_ERROR "gsplat_deploy_runtime_deps requires TARGET")
    endif()

    if(UNIX)
        set(_target_rpath "$ORIGIN" "$ORIGIN/lib" "${CUDAToolkit_LIBRARY_DIR}")
        if(DEFINED VCPKG_TARGET_TRIPLET)
            list(APPEND _target_rpath "${CMAKE_BINARY_DIR}/vcpkg_installed/${VCPKG_TARGET_TRIPLET}/lib")
        endif()
        list(JOIN _target_rpath ":" _target_rpath)
        set_target_properties(${ARG_TARGET} PROPERTIES
            BUILD_RPATH "${_target_rpath}"
            INSTALL_RPATH "$ORIGIN:$ORIGIN/../lib"
        )
        gsplat_configure_shared_lib_rpath()
    endif()

    if(TARGET nvimgcodec)
        add_dependencies(${ARG_TARGET} nvimgcodec)
        add_custom_command(TARGET ${ARG_TARGET} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:nvimgcodec>"
                "$<TARGET_FILE_DIR:${ARG_TARGET}>"
            COMMENT "Copying nvImageCodec library for ${ARG_TARGET}"
        )
        if(UNIX)
            add_custom_command(TARGET ${ARG_TARGET} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E create_symlink
                    "$<TARGET_FILE_NAME:nvimgcodec>"
                    "$<TARGET_FILE_DIR:${ARG_TARGET}>/libnvimgcodec.so.0"
                COMMAND ${CMAKE_COMMAND} -E create_symlink
                    "libnvimgcodec.so.0"
                    "$<TARGET_FILE_DIR:${ARG_TARGET}>/libnvimgcodec.so"
            )
        endif()
    endif()

    if(TARGET nvjpeg_ext)
        add_dependencies(${ARG_TARGET} nvjpeg_ext)
        add_custom_command(TARGET ${ARG_TARGET} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${ARG_TARGET}>/extensions"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:nvjpeg_ext>"
                "$<TARGET_FILE_DIR:${ARG_TARGET}>/extensions/"
            COMMENT "Copying nvjpeg extension for ${ARG_TARGET}"
        )
    endif()

    if(TARGET nvjpeg2k_ext)
        add_dependencies(${ARG_TARGET} nvjpeg2k_ext)
        add_custom_command(TARGET ${ARG_TARGET} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${ARG_TARGET}>/extensions"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:nvjpeg2k_ext>"
                "$<TARGET_FILE_DIR:${ARG_TARGET}>/extensions/"
            COMMENT "Copying nvjpeg2k extension for ${ARG_TARGET}"
        )

        if(WITH_DYNAMIC_NVJPEG2K)
            _gsplat_resolve_nvjpeg2k_runtime(_nvjpeg2k_runtime_file _nvjpeg2k_runtime_dir)
            if(_nvjpeg2k_runtime_file)
                get_filename_component(_nvjpeg2k_runtime_name "${_nvjpeg2k_runtime_file}" NAME)
                add_custom_command(TARGET ${ARG_TARGET} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "${_nvjpeg2k_runtime_file}"
                        "$<TARGET_FILE_DIR:${ARG_TARGET}>/${_nvjpeg2k_runtime_name}"
                    COMMENT "Copying nvjpeg2k runtime library for ${ARG_TARGET}"
                )
                if(UNIX)
                    add_custom_command(TARGET ${ARG_TARGET} POST_BUILD
                        COMMAND ${CMAKE_COMMAND} -E create_symlink
                            "${_nvjpeg2k_runtime_name}"
                            "$<TARGET_FILE_DIR:${ARG_TARGET}>/libnvjpeg2k.so.0"
                        COMMAND ${CMAKE_COMMAND} -E create_symlink
                            "libnvjpeg2k.so.0"
                            "$<TARGET_FILE_DIR:${ARG_TARGET}>/libnvjpeg2k.so"
                    )
                endif()
            else()
                message(WARNING
                    "WITH_DYNAMIC_NVJPEG2K is ON but no nvjpeg2k runtime was found in ${_nvjpeg2k_runtime_dir}")
            endif()
        endif()
    endif()

    if(WIN32)
        if(CUDAToolkit_FOUND)
            file(GLOB _cuda_dlls
                "${CUDAToolkit_BIN_DIR}/cudart64*.dll"
                "${CUDAToolkit_BIN_DIR}/curand64*.dll"
                "${CUDAToolkit_BIN_DIR}/x64/cudart64*.dll"
                "${CUDAToolkit_BIN_DIR}/x64/curand64*.dll"
            )
            if(TARGET nvjpeg_ext)
                file(GLOB _nvjpeg_dlls
                    "${CUDAToolkit_BIN_DIR}/nvjpeg64*.dll"
                    "${CUDAToolkit_BIN_DIR}/x64/nvjpeg64*.dll"
                )
                list(APPEND _cuda_dlls ${_nvjpeg_dlls})
            endif()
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

    if(TARGET nvimgcodec)
        install(TARGETS nvimgcodec ${_runtime_set}
            COMPONENT ${ARG_COMPONENT}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
            PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} COMPONENT dev EXCLUDE_FROM_ALL
        )
    endif()

    if(TARGET nvjpeg_ext)
        # getExtensionsDir() looks for extensions/ next to bin/.
        install(TARGETS nvjpeg_ext ${_runtime_set}
            COMPONENT ${ARG_COMPONENT}
            LIBRARY DESTINATION extensions
            RUNTIME DESTINATION extensions
        )
    endif()

    if(TARGET nvjpeg2k_ext)
        install(TARGETS nvjpeg2k_ext ${_runtime_set}
            COMPONENT ${ARG_COMPONENT}
            LIBRARY DESTINATION extensions
            RUNTIME DESTINATION extensions
        )

        if(WITH_DYNAMIC_NVJPEG2K)
            _gsplat_resolve_nvjpeg2k_runtime(_nvjpeg2k_runtime_file _nvjpeg2k_runtime_dir)
            if(_nvjpeg2k_runtime_file)
                get_filename_component(_nvjpeg2k_runtime_name "${_nvjpeg2k_runtime_file}" NAME)
                if(WIN32)
                    install(FILES "${_nvjpeg2k_runtime_file}"
                        DESTINATION ${CMAKE_INSTALL_BINDIR}
                        COMPONENT ${ARG_COMPONENT}
                    )
                else()
                    install(FILES "${_nvjpeg2k_runtime_file}"
                        DESTINATION ${CMAKE_INSTALL_LIBDIR}
                        COMPONENT ${ARG_COMPONENT}
                    )
                    install(CODE "
                        execute_process(COMMAND \"${CMAKE_COMMAND}\" -E create_symlink
                            \"${_nvjpeg2k_runtime_name}\"
                            \"libnvjpeg2k.so.0\"
                            WORKING_DIRECTORY \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}\")
                        execute_process(COMMAND \"${CMAKE_COMMAND}\" -E create_symlink
                            \"libnvjpeg2k.so.0\"
                            \"libnvjpeg2k.so\"
                            WORKING_DIRECTORY \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}\")
                    " COMPONENT ${ARG_COMPONENT})
                endif()
            endif()
        endif()
    endif()

    if(WIN32 AND TARGET nvjpeg_ext AND WITH_DYNAMIC_NVJPEG)
        file(GLOB _nvjpeg_dlls
            "${CUDAToolkit_BIN_DIR}/nvjpeg64*.dll"
            "${CUDAToolkit_BIN_DIR}/x64/nvjpeg64*.dll"
        )
        if(NOT _nvjpeg_dlls)
            message(FATAL_ERROR "WITH_DYNAMIC_NVJPEG is on but no nvjpeg64*.dll was found in ${CUDAToolkit_BIN_DIR}")
        endif()
        install(FILES ${_nvjpeg_dlls}
            DESTINATION ${CMAKE_INSTALL_BINDIR}
            COMPONENT ${ARG_COMPONENT}
        )
    endif()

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
        install(FILES
            "${CMAKE_SOURCE_DIR}/LICENSE"
            "${CMAKE_SOURCE_DIR}/LICENSE-EXCEPTION.txt"
            "${CMAKE_SOURCE_DIR}/THIRD_PARTY_LICENSES.md"
            DESTINATION "."
            COMPONENT ${ARG_COMPONENT}
        )
        install(DIRECTORY "${CMAKE_SOURCE_DIR}/resources/licenses/"
            DESTINATION "${CMAKE_INSTALL_DATADIR}/GeosunSplat/licenses"
            COMPONENT ${ARG_COMPONENT}
        )
    endif()
endfunction()
