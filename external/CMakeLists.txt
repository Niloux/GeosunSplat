# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

# External dependencies (EXCLUDE_FROM_ALL to prevent third-party install rules)

# OpenMesh - Half-edge mesh data structure
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/OpenMesh/CMakeLists.txt")
    message(STATUS "Adding OpenMesh")
    set(OPENMESH_BUILD_SHARED OFF CACHE BOOL "" FORCE)
    set(OPENMESH_BUILD_UNIT_TESTS OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    add_subdirectory(OpenMesh EXCLUDE_FROM_ALL)
    # Silence warnings from vendored OpenMesh TUs; treat headers as SYSTEM so
    # deprecated-enum-float and similar do not leak into our translation units.
    foreach(_lfs_openmesh_tgt OpenMeshCore OpenMeshTools OpenMeshCoreStatic OpenMeshToolsStatic)
        if(TARGET ${_lfs_openmesh_tgt})
            target_compile_options(${_lfs_openmesh_tgt} PRIVATE -w)
            set_target_properties(${_lfs_openmesh_tgt} PROPERTIES SYSTEM TRUE)
        endif()
    endforeach()
    unset(_lfs_openmesh_tgt)
else()
    message(WARNING "OpenMesh not found at external/OpenMesh")
endif()

# nvImageCodec - GPU-accelerated image codec library
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/nvImageCodec/CMakeLists.txt")
    message(STATUS "Adding nvImageCodec")
    # Keep the codec's architectures consistent with the floor the app advertises at startup
    # (LFS_MIN_SM). A portable PTX-only build must not ship a codec built only for the
    # architecture of whatever machine produced it.
    if(DEFINED LFS_RUNTIME_MIN_SM)
        set(CUDA_TARGET_ARCHS "${LFS_RUNTIME_MIN_SM}" CACHE STRING "" FORCE)
    endif()
    set(BUILD_NVJPEG_EXT ON CACHE BOOL "" FORCE)
    set(BUILD_NVJPEG2K_EXT ON CACHE BOOL "" FORCE)
    set(WITH_DYNAMIC_NVJPEG OFF CACHE BOOL "" FORCE)
    set(WITH_DYNAMIC_NVJPEG2K ON CACHE BOOL "" FORCE)
    add_subdirectory(nvImageCodec EXCLUDE_FROM_ALL)
    # Suppress all warnings in vendored nvImageCodec object/static targets.
    foreach(_lfs_nvimg_tgt
            nvimgcodec_obj
            nvimgcodec
            nvimgcodec_static
            nvimgcodec_imgproc_static
            nvjpeg_ext_obj
            nvjpeg_ext
            nvjpeg_ext_static
            nvjpeg2k_ext_obj
            nvjpeg2k_ext
            nvjpeg2k_ext_static)
        if(TARGET ${_lfs_nvimg_tgt})
            target_compile_options(${_lfs_nvimg_tgt} PRIVATE -w)
        endif()
    endforeach()
    unset(_lfs_nvimg_tgt)
else()
    message(WARNING "nvImageCodec not found - GPU image loading unavailable")
endif()
