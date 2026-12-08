# Scene partition, ported from LichtFeld-Studio's tools/partition (spirula-derived).
# The library is self-contained: it reads COLMAP itself, partitions the scene,
# materialises per-part datasets and merges the trained splats.
add_library(gsplat_partition STATIC
    src/colmap.cpp
    src/partition.cpp
    src/label_field.cpp
    src/masks.cpp
    src/prepare.cpp
    src/splat_merge.cpp
    third_party/stb/stb_impl.cpp
)

target_include_directories(gsplat_partition
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/spirula
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
)

target_link_libraries(gsplat_partition PUBLIC Threads::Threads)
target_compile_features(gsplat_partition PUBLIC cxx_std_23)
set_target_properties(gsplat_partition PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

if(MSVC)
    target_compile_options(gsplat_partition PRIVATE /W3)
else()
    target_compile_options(gsplat_partition PRIVATE -Wno-unused-parameter)
endif()
