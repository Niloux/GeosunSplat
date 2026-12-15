# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Add shared Adam CUDA kernels
add_subdirectory(optimizer/cuda)

# Add LibTorch-free gsplat backend
add_subdirectory(rasterization/gsplat)

# LibTorch-free CUDA kernels
set(GSPLAT_TRAINING_KERNEL_SOURCES
    kernels/loss_tensor_contract.cpp
    kernels/adaptive_sample.cu
    kernels/camera_loss_heatmap.cu
    kernels/thin_structure.cu
    kernels/blob_seeding.cu
    kernels/gradient_residual.cu
    kernels/ssim.cu
    kernels/l1_loss.cu
    kernels/ssim_reduction.cu
    kernels/regularization.cu
    kernels/effective_rank_regularization.cu
    kernels/gut_regularization.cu
    kernels/popspa.cu
    kernels/bilateral_grid_forward.cu
    kernels/bilateral_grid_backward.cu
    kernels/bilateral_grid_tv.cu
    kernels/normal_bilateral_grid.cu
    kernels/ppisp.cu
    kernels/camera_veiling_glare.cu
    kernels/pruning_kernels.cu
    kernels/mcmc_kernels.cu
    kernels/mrnf_kernels.cu
    kernels/mrnf_growth_kernels.cu
    kernels/mrnf_retire_kernels.cu
    kernels/densification_kernels.cu
    kernels/morton_reorder_kernels.cu
    kernels/grad_alpha.cu
    kernels/depth_loss.cu
    kernels/normal_loss.cu
    kernels/normal_consistency_loss.cu
    kernels/depth_distortion_loss.cu
    kernels/roi_weight_map.cu
    kernels/photometric_robust_weight.cu
    kernels/corner_wedges.cu
    kernels/image_kernels.cu
    kernels/mask_preprocess.cu
    kernels/calibration_correction.cu
    kernels/background_sh.cu
    kernels/grazing_surfel_kernels.cu
)

# Create CUDA kernels library
add_library(gsplat_training_kernels STATIC ${GSPLAT_TRAINING_KERNEL_SOURCES})

target_include_directories(gsplat_training_kernels
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(gsplat_training_kernels
    PUBLIC
        gsplat_core      # For lfs::core::Tensor (tensor merged into gsplat_core)
        CUDA::cudart
)

set_target_properties(gsplat_training_kernels PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
)

# CUDA compiler options for gsplat_training_kernels
target_compile_options(gsplat_training_kernels PRIVATE
    # CUDA device code + MSVC host compiler flags (Windows only)
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr -Xcompiler=/utf-8 -Xcompiler=/D_CRT_SECURE_NO_WARNINGS --diag-suppress=27>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr -Xcompiler=/DNDEBUG -Xcompiler=/utf-8 -Xcompiler=/D_CRT_SECURE_NO_WARNINGS --diag-suppress=27>

    # CUDA device code for non-Windows
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr>
)

if(MSVC)
    target_compile_definitions(gsplat_training_kernels PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:FMT_UNICODE=0>
    )
endif()

# Shared depth-anchor fit + sidecar cache (reused by the preprocess CLI)
add_subdirectory(depth_anchor)

# Optimizer sources
set(TRAINING_NEW_SOURCES
    optimizer/adam_optimizer.cpp
    sh_value_codec.cpp
    sh_value_storage.cpp
    morton_reorder.cpp
    live_model_mutation_guard.cpp
    optimizer/scheduler.cpp
    losses/regularization.cpp
    losses/effective_rank_regularization.cpp
    losses/photometric_loss.cpp
    losses/mask_loss.cpp
    strategies/strategy_utils.cpp
    strategies/postprocess_compaction.cpp
    strategies/mcmc.cpp
    strategies/mrnf.cpp
    strategies/mrnf_growth.cpp
    strategies/mrnf_retire.cpp
    strategies/blob_seeding.cpp
    strategies/strategy_factory.cpp
    rasterization/gsplat_rasterizer.cpp
    rasterization/pop_scores.cpp
    components/config_serialization.cpp
    components/bilateral_grid.cpp
    components/camera_veiling_glare.cpp
    components/normal_bilateral_grid.cpp
    components/ppisp.cpp
    components/calibration_correction.cpp
    components/corner_wedges.cpp
    components/background_sh.cpp
    components/grazing_surfel_prior.cpp
    components/capture_sessions.cpp
    components/ppisp_controller.cu
    components/ppisp_controller_pool.cu
    components/ppisp_file.cpp
    components/rolling_shutter.cpp
    components/popspa_controller.cpp
    metrics/compare_images.cpp
    metrics/eval_image_labels.cpp
    metrics/eval_mask.cpp
    metrics/eval_mask_kernels.cu
    metrics/flip.cu
    metrics/mesh_mask_kernels.cu
    metrics/metrics.cpp
        checkpoint.cpp
        progress.cpp
        splat_mesh.cpp
        delaunay/Delaunay3D.cpp
        splat_mesh_texture.cpp
        splat_mesh_tiles.cpp
        splat_mesh_osgb.cpp
        ${CMAKE_SOURCE_DIR}/external/xatlas/xatlas.cpp
        training_cropbox_mask.cpp
        trainer.cpp
        trainer_oom_policy.cpp
        trainer_step_render.cpp
        trainer_step_appearance.cpp
        trainer_step_loss.cpp
        trainer_step_densify.cpp
        trainer_popspa.cpp
        noise_infill.cpp
        normal_auto_generate.cpp
        las_prior_sidecar.cpp
        photometric_weights_sidecar.cpp
        vram_ledger.cpp
        perf_bench.cpp
    session_colors.cpp
    training_setup.cpp
)

# gsplat_training - Training module with optimizer
add_library(gsplat_training STATIC ${TRAINING_NEW_SOURCES})

target_include_directories(gsplat_training
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src                   # For old training components (TODO: port)
        ${CMAKE_SOURCE_DIR}/src/training          # For old training components (TODO: port)
        ${CMAKE_CURRENT_SOURCE_DIR}/optimizer/cuda/include
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization  # For gsplat headers
)
# indicators.hpp is an implementation detail of progress.cpp.
target_include_directories(gsplat_training SYSTEM PRIVATE
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/external>
)

# Link dependencies
find_package(meshoptimizer CONFIG REQUIRED)
find_package(ZLIB REQUIRED)

target_link_libraries(gsplat_training
    PUBLIC
        gsplat_core             # Depends on core module (SplatData, Tensor)
        gsplat_diagnostics      # Live VRAM diagnostic accounting
        gsplat_io               # For CacheLoader, exporter, pipelined loader
        gsplat_training_kernels # LibTorch-free SSIM kernels
        gsplat_adam_cuda        # LibTorch-free Adam optimizer kernels
        gsplat_raster_backend   # LibTorch-free gsplat rasterization backend
    PRIVATE
        gsplat_depth_anchor     # Shared depth-anchor fit + sidecar cache
        meshoptimizer::meshoptimizer
        ZLIB::ZLIB              # OSGB scene compression
)

# Set C++ standard
set_target_properties(gsplat_training PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

message(STATUS "+------------------------------------------------------------------+")
message(STATUS "|  gsplat_training - Training Module with Optimizer & Losses       |")
message(STATUS "+------------------------------------------------------------------+")
message(STATUS "  - Contains: AdamOptimizer, LR Schedulers, Losses (LibTorch-free API)")
message(STATUS "  - Namespace: lfs::training")
message(STATUS "  - Uses: CUDA kernels from gsplat_training_kernels, gsplat_adam_cuda, gsplat_raster_backend")
