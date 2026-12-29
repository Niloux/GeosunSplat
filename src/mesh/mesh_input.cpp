/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define GLM_ENABLE_EXPERIMENTAL

#include "mesh/mesh_input.hpp"

#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/cuda/mask_normalization.hpp"
#include "core/environment.hpp"
#include "core/fisheye_model.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/scene.hpp"
#include "io/cache_image_loader.hpp"
#include "io/loader.hpp"
#include "io/scene_policy.hpp"
#include "mesh/cuda/adaptive_sampler.hpp"
#include "mesh/io/tile_shard_store.hpp"
#include "training/components/rolling_shutter.hpp"
#include "training/training_setup.hpp"

#include <cuda_runtime.h>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/euler_angles.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <variant>

namespace geosun::splat::mesh {

    namespace {

        void copy_1d_float_prefix(const core::Tensor& t, float* dst, const size_t max_count) {
            if (!t.is_valid() || t.numel() == 0 || max_count == 0) {
                return;
            }
            const core::Tensor cpu = (t.device() == core::Device::CPU && t.dtype() == core::DataType::Float32 && t.is_contiguous())
                                         ? t
                                         : t.to(core::DataType::Float32).cpu().contiguous();
            const size_t n = std::min(max_count, cpu.numel());
            std::memcpy(dst, cpu.ptr<float>(), n * sizeof(float));
        }

        bool any_nonzero(const float* ptr, const size_t count) {
            for (size_t i = 0; i < count; ++i) {
                if (ptr[i] != 0.0f) {
                    return true;
                }
            }
            return false;
        }

    } // namespace

    MeshCameraView make_mesh_camera_view(
        const core::Camera& camera,
        const int width,
        const int height) {
        if (width <= 0 || height <= 0) {
            throw std::invalid_argument("make_mesh_camera_view requires positive width and height");
        }
        if (camera.camera_width() <= 0 || camera.camera_height() <= 0) {
            throw std::invalid_argument("make_mesh_camera_view requires positive camera dimensions");
        }

        MeshCameraView view{};
        view.width = width;
        view.height = height;
        const float x_scale = static_cast<float>(width) / static_cast<float>(camera.camera_width());
        const float y_scale = static_cast<float>(height) / static_cast<float>(camera.camera_height());
        view.fx = camera.focal_x() * x_scale;
        view.fy = camera.focal_y() * y_scale;
        view.cx = camera.center_x() * x_scale;
        view.cy = camera.center_y() * y_scale;
        view.camera_model = camera.camera_model_type();

        const core::Tensor R_cpu = camera.R().to(core::DataType::Float32).cpu().contiguous();
        const core::Tensor T_cpu = camera.T().to(core::DataType::Float32).cpu().contiguous();
        if (!R_cpu.is_valid() || R_cpu.numel() != 9 || !T_cpu.is_valid() || T_cpu.numel() != 3) {
            throw std::runtime_error("make_mesh_camera_view: camera pose tensors R/T have invalid shape");
        }
        std::array<float, 9> R{};
        std::array<float, 3> T{};
        std::memcpy(R.data(), R_cpu.ptr<float>(), 9 * sizeof(float));
        std::memcpy(T.data(), T_cpu.ptr<float>(), 3 * sizeof(float));

        const auto& motion = camera.rolling_shutter();
        if (motion.has_value() && camera.camera_model_type() != core::CameraModelType::EQUIRECTANGULAR) {
            const bool rows = motion->readout_rows;
            const int full_extent = rows ? height : width;
            const auto poses = training::rolling_shutter_window_poses(
                *motion, R, T, full_extent, 0, full_extent);
            view.viewmat0 = poses.first;
            view.viewmat1 = poses.last;
            view.has_rolling_shutter = true;
            view.shutter_type = rows ? MeshShutterType::RollingTopToBottom
                                     : MeshShutterType::RollingLeftToRight;
        } else {
            view.viewmat0 = {
                R[0], R[1], R[2], T[0],
                R[3], R[4], R[5], T[1],
                R[6], R[7], R[8], T[2],
                0.0f, 0.0f, 0.0f, 1.0f,
            };
            view.viewmat1 = view.viewmat0;
            view.has_rolling_shutter = false;
            view.shutter_type = MeshShutterType::Global;
        }

        const core::Tensor radial = camera.radial_distortion();
        const core::Tensor tang = camera.tangential_distortion();
        if (view.camera_model == core::CameraModelType::PINHOLE) {
            copy_1d_float_prefix(radial, view.radial.data(), 6);
            copy_1d_float_prefix(tang, view.tangential.data(), 2);
            view.has_distortion = any_nonzero(view.radial.data(), 6) || any_nonzero(view.tangential.data(), 2);
        } else if (view.camera_model == core::CameraModelType::FISHEYE) {
            copy_1d_float_prefix(radial, view.radial.data(), 4);
            view.has_distortion = any_nonzero(view.radial.data(), 4);
        } else if (view.camera_model == core::CameraModelType::THIN_PRISM_FISHEYE) {
            copy_1d_float_prefix(radial, view.radial.data(), 4);
            copy_1d_float_prefix(tang, view.tangential.data(), 4);
            view.has_distortion = true;
        }

        if (view.camera_model == core::CameraModelType::FISHEYE ||
            view.camera_model == core::CameraModelType::THIN_PRISM_FISHEYE) {
            const float max_dx = std::max(static_cast<float>(width) - view.cx, view.cx);
            const float max_dy = std::max(static_cast<float>(height) - view.cy, view.cy);
            const float max_radius_px = std::sqrt(max_dx * max_dx + max_dy * max_dy);
            const float max_dist_radius = std::max(
                max_radius_px / std::max(std::abs(view.fx), 1e-6f),
                max_radius_px / std::max(std::abs(view.fy), 1e-6f));
            view.fisheye_max_angle = core::fisheye::compute_fisheye_max_angle<float>(
                view.radial[0], view.radial[1], view.radial[2], view.radial[3], max_dist_radius);
        }

        return view;
    }

    core::Tensor cuda::load_classified_mask_gpu(
        const core::Camera& camera,
        const int width,
        const int height,
        const core::param::MaskMode mask_mode,
        const bool invert,
        const float threshold,
        const cudaStream_t stream) {
        if (width <= 0 || height <= 0) {
            throw std::invalid_argument("load_classified_mask_gpu requires positive width and height");
        }
        const core::TensorShape out_shape({static_cast<size_t>(height), static_cast<size_t>(width)});
        auto make_all_keep_on_stream = [&]() {
            auto out = core::Tensor::empty(out_shape, core::Device::CUDA, core::DataType::UInt8);
            if (out.stream() != stream) {
                out.set_stream(stream);
            }
            const std::size_t bytes =
                static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
            if (const cudaError_t err = cudaMemsetAsync(
                    out.ptr<std::uint8_t>(),
                    static_cast<int>(MaskPixelClass::Keep),
                    bytes,
                    stream);
                err != cudaSuccess) {
                throw std::runtime_error(std::format(
                    "cudaMemsetAsync failed for Keep mask: {}", cudaGetErrorString(err)));
            }
            return out;
        };

        if (mask_mode == core::param::MaskMode::None || !camera.has_mask()) {
            return make_all_keep_on_stream();
        }

        const bool sai = (mask_mode == core::param::MaskMode::SegmentAndIgnore);
        bool effective_invert = invert;
        if (sai && invert) {
            LOG_WARN("invert_masks is ignored in SegmentAndIgnore mode (would scramble the mask bands)");
            effective_invert = false;
        }

        core::Tensor raw;
        if (camera.has_in_memory_mask()) {
            raw = camera.raw_mask_tensor();
            if (raw.device() != core::Device::CUDA) {
                raw = raw.to(core::Device::CUDA, stream);
            }
            if (raw.dtype() == core::DataType::UInt8) {
                raw = core::cuda::normalize_mask_bytes(raw);
            } else if (raw.dtype() != core::DataType::Float32) {
                raw = raw.to(core::DataType::Float32);
            }
            if (raw.ndim() == 3 && raw.shape()[0] == 1) {
                raw = raw.squeeze(0);
            } else if (raw.ndim() == 3 && raw.shape()[2] == 1) {
                raw = raw.squeeze(2);
            }
        } else {
            const auto path = camera.mask_path();
            if (path.empty()) {
                return make_all_keep_on_stream();
            }
            raw = camera.load_mask_file(
                path,
                /*resize_factor=*/1,
                /*max_width=*/0,
                /*invert_mask=*/false,
                /*mask_threshold=*/0.0f,
                /*binarize=*/false,
                /*keep_cached=*/false,
                /*nearest_resize=*/true);
            if (raw.ndim() == 3 && raw.shape()[0] == 1) {
                raw = raw.squeeze(0);
            }
        }

        if (!raw.is_valid() || raw.ndim() != 2) {
            throw std::runtime_error(std::format(
                "Failed to load valid 2D mask for camera '{}'", camera.image_name()));
        }
        raw = raw.contiguous();
        raw.sync_to_stream(stream);

        // Always resample arbitrary mask dimensions with nearest-neighbor (never Lanczos).
        if (static_cast<int>(raw.shape()[0]) != height || static_cast<int>(raw.shape()[1]) != width) {
            raw = core::resize_mask_nearest(raw, height, width, stream, /*suppress_mixed_sky_keep=*/sai);
            raw.sync_to_stream(stream);
        }

        auto out = core::Tensor::empty(out_shape, core::Device::CUDA, core::DataType::UInt8);
        if (out.stream() != stream) {
            out.set_stream(stream);
        }
        const std::uint64_t count = static_cast<std::uint64_t>(height) * static_cast<std::uint64_t>(width);
        const float final_thresh = (threshold > 0.0f && threshold <= 1.0f) ? threshold : 0.5f;
        cuda::launch_classify_mask_gpu(
            raw.ptr<float>(), out.ptr<std::uint8_t>(), count, sai, effective_invert, final_thresh, stream);
        return out;
    }

    namespace {

        [[nodiscard]] std::expected<void, std::string> extract_cropbox_from_bundle(
            const io::SceneBundle& bundle,
            std::optional<std::array<float, 6>>& out_box,
            std::optional<std::array<float, 3>>& out_rot) {
            if ((bundle.flags & io::SceneBundle::kFlagHasCropbox) == 0) {
                out_box = std::nullopt;
                out_rot = std::nullopt;
                return {};
            }
            std::array<float, 6> box{};
            for (size_t i = 0; i < 6; ++i) {
                const double v = bundle.cropbox[i];
                if (!std::isfinite(v)) {
                    return std::unexpected("Invalid dataset metadata bounds");
                }
                box[i] = static_cast<float>(v);
            }
            if (!(box[0] < box[3] && box[1] < box[4] && box[2] < box[5])) {
                return std::unexpected("Invalid dataset metadata bounds");
            }
            out_box = box;

            if ((bundle.flags & io::SceneBundle::kFlagHasCropboxRotation) != 0) {
                std::array<float, 3> rot{};
                for (size_t i = 0; i < 3; ++i) {
                    const double v = bundle.cropbox_rotation[i];
                    if (!std::isfinite(v)) {
                        return std::unexpected("Invalid dataset metadata rotation");
                    }
                    rot[i] = static_cast<float>(v);
                }
                out_rot = rot;
            } else {
                out_rot = std::nullopt;
            }
            return {};
        }

        [[nodiscard]] std::vector<float> extract_camera_centers_xyz(
            const std::vector<std::shared_ptr<core::Camera>>& cameras) {
            std::vector<float> centers;
            centers.reserve(cameras.size() * 3u);
            for (const auto& cam : cameras) {
                if (!cam || !cam->R().is_valid() || !cam->T().is_valid()) {
                    continue;
                }
                const core::Tensor R_cpu = cam->R().to(core::DataType::Float32).cpu().contiguous();
                const core::Tensor T_cpu = cam->T().to(core::DataType::Float32).cpu().contiguous();
                if (R_cpu.numel() != 9 || T_cpu.numel() != 3) {
                    continue;
                }
                const float* R = R_cpu.ptr<float>();
                const float* T = T_cpu.ptr<float>();
                // c = -R^T * T (R is row-major 3x3).
                const float cx = -(R[0] * T[0] + R[3] * T[1] + R[6] * T[2]);
                const float cy = -(R[1] * T[0] + R[4] * T[1] + R[7] * T[2]);
                const float cz = -(R[2] * T[0] + R[5] * T[1] + R[8] * T[2]);
                if (std::isfinite(cx) && std::isfinite(cy) && std::isfinite(cz)) {
                    centers.push_back(cx);
                    centers.push_back(cy);
                    centers.push_back(cz);
                }
            }
            return centers;
        }

        [[nodiscard]] bool has_ply_ext_ci(const std::filesystem::path& path) {
            std::string ext = core::path_to_utf8(path.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return ext == ".ply";
        }

        // Auto-streaming splat threshold adapts to active GPU VRAM (respecting GSPLAT_VRAM_BUDGET_GB)
        // so 8 GB cards avoid monolithic VRAM spikes above 5M splats while 24 GB cards keep small/medium
        // scenes (< 18M splats) on the fast single-tile path.
        [[nodiscard]] std::size_t auto_streaming_splat_threshold() noexcept {
            const auto vram_gb = io::query_training_gpu_vram_gib();
            if (!vram_gb.has_value()) {
                return 8'000'000u;
            }
            if (*vram_gb <= 9.5) {
                return 5'000'000u;
            }
            if (*vram_gb <= 14.0) {
                return 10'000'000u;
            }
            return 18'000'000u;
        }

        [[nodiscard]] std::expected<MeshInputScene, std::string> load_mesh_dataset_metadata(
            std::unique_ptr<core::SplatData> model,
            const std::filesystem::path& model_path,
            const std::filesystem::path& data_path,
            const SplatMeshSettings& settings,
            const bool delivery_mode) {
            std::error_code ec;
            if (data_path.empty() || !core::native_fs::is_directory(data_path, ec)) {
                return std::unexpected(std::format(
                    "Dataset directory does not exist: '{}'", core::path_to_utf8(data_path)));
            }

            MeshInputScene out;
            out.model_path = model_path;
            out.data_path = data_path;

            const auto bundle_path = data_path / "scene.dat";
            const bool has_bundle = core::native_fs::is_regular_file(bundle_path, ec);
            if (delivery_mode && !has_bundle) {
                return std::unexpected("Missing required dataset metadata (scene.dat)");
            }
            if (has_bundle) {
                auto bundle = io::read_scene_bundle_cached(bundle_path);
                if (!bundle) {
                    return std::unexpected(bundle.error());
                }
                out.scene_bundle = *bundle;
                out.has_solid_mask_band =
                    ((*bundle)->flags & io::SceneBundle::kFlagHasSolidMaskBand) != 0;
                if (settings.respect_roi_cropbox) {
                    if (const auto crop_ok = extract_cropbox_from_bundle(
                            **bundle, out.roi_cropbox, out.roi_cropbox_rotation);
                        !crop_ok) {
                        return std::unexpected(crop_ok.error());
                    }
                }
            }

            if (model) {
                out.model = (model->means_raw().device() == core::Device::CUDA)
                                ? std::move(model)
                                : std::make_unique<core::SplatData>(model->to(core::Device::CUDA));
            }

            // Resolve requested mask mode before calling loadTrainingDataIntoScene so sidecar masks are scanned.
            core::param::MaskMode requested_mask_mode = settings.mask_mode;
            if (settings.auto_mask_mode) {
                if (out.scene_bundle) {
                    requested_mask_mode =
                        (out.scene_bundle->flags & io::SceneBundle::kFlagHasMasks) != 0
                            ? core::param::MaskMode::SegmentAndIgnore
                            : core::param::MaskMode::None;
                } else {
                    requested_mask_mode = core::param::MaskMode::SegmentAndIgnore;
                }
            }

            core::param::TrainingParameters params;
            params.dataset.data_path = data_path;
            // Never inherit training's resize_factor = 2; probe cameras at native resolution.
            params.dataset.resize_factor = 1;
            params.dataset.max_width = 0;
            params.optimization.mask_mode = requested_mask_mode;
            params.optimization.use_depth_loss = false;
            params.optimization.use_normal_loss = false;
            params.optimization.enable_eval = false;
            params.optimization.eval_all = true;

            core::Scene scene;
            if (const auto loaded = training::loadTrainingDataIntoScene(params, scene); !loaded) {
                return std::unexpected(loaded.error());
            }

            const glm::vec3 origin = scene.getTrainingDataOrigin();
            out.world_origin = glm::dvec3(origin.x, origin.y, origin.z);

            auto cameras = scene.getActiveCameras();
            std::erase_if(cameras, [](const auto& cam) { return !cam || !cam->has_image(); });
            if (cameras.empty()) {
                return std::unexpected("Dataset contains no active cameras with images");
            }

            for (const auto& cam : cameras) {
                cam->load_image_size(/*resize_factor=*/1, /*max_width=*/0);
                if (cam->has_mask()) {
                    out.has_masks = true;
                }
            }

            if (const auto rs = training::attach_rolling_shutter_from_dataset(data_path, cameras); !rs) {
                return std::unexpected(std::format("Failed to attach rolling shutter metadata: {}", rs.error()));
            }
            for (const auto& cam : cameras) {
                if (cam->rolling_shutter().has_value()) {
                    out.has_rolling_shutter = true;
                    break;
                }
            }

            if (settings.auto_mask_mode && !out.has_masks) {
                out.mask_mode = core::param::MaskMode::None;
            } else {
                out.mask_mode = requested_mask_mode;
            }
            out.cameras = std::move(cameras);
            // Initialize CacheLoader defaults only when unconfigured so mask sidecar decodes
            // never clobber an active/paused GUI TrainingSession's CPU cache settings.
            io::CacheLoader::getInstance(/*use_cpu_memory=*/false).ensure_default_no_cache_params(
                static_cast<int>(out.cameras.size()));
            return out;
        }

    } // namespace

    std::expected<MeshInputScene, std::string> load_mesh_dataset_for_model(
        std::unique_ptr<core::SplatData> model,
        const std::filesystem::path& model_path,
        const std::filesystem::path& data_path,
        const SplatMeshSettings& settings,
        const bool delivery_mode) {
        if (const auto valid = settings.validate(); !valid) {
            return std::unexpected(valid.error());
        }
        if (!model || model->size() == 0) {
            return std::unexpected("Loaded splat model is empty");
        }
        return load_mesh_dataset_metadata(
            std::move(model), model_path, data_path, settings, delivery_mode);
    }

    std::expected<MeshInputScene, std::string> load_mesh_input(
        const std::filesystem::path& model_path,
        const std::filesystem::path& data_path,
        const SplatMeshSettings& settings,
        const bool delivery_mode) {
        if (const auto valid = settings.validate(); !valid) {
            return std::unexpected(valid.error());
        }
        std::error_code ec;
        if (data_path.empty() || !core::native_fs::is_directory(data_path, ec)) {
            return std::unexpected(std::format(
                "Dataset directory does not exist: '{}'", core::path_to_utf8(data_path)));
        }
        if (model_path.empty()) {
            return std::unexpected("Model path is empty");
        }

        // 1. Native partitioned Tile Shard Manifest input (tiles_manifest.json or dir containing it).
        if (const auto manifest_path = resolve_tile_manifest_path(model_path); manifest_path.has_value()) {
            if (!settings.from_mesh_path.empty()) {
                return std::unexpected(
                    "Tile shard manifest input cannot be combined with --from-mesh");
            }
            if (settings.tiled_streaming == MeshTiledStreamingMode::Disabled) {
                return std::unexpected(
                    "Tile shard manifest input requires tiled streaming (cannot run with tiled_streaming=Disabled)");
            }
            auto manifest_res = read_tile_shard_manifest(*manifest_path);
            if (!manifest_res) {
                return std::unexpected(manifest_res.error());
            }
            auto meta_res = load_mesh_dataset_metadata(
                nullptr, model_path, data_path, settings, delivery_mode);
            if (!meta_res) {
                return std::unexpected(meta_res.error());
            }
            meta_res->tile_manifest_path = *manifest_path;
            meta_res->probed_input_splats = manifest_res->total_core_splats;
            LOG_INFO("Mesh: opened tile shard manifest '{}' ({} shards, {} core splats) without monolithic VRAM load",
                     core::path_to_utf8(*manifest_path),
                     manifest_res->tiles.size(),
                     manifest_res->total_core_splats);
            return meta_res;
        }

        if (!core::native_fs::is_regular_file(model_path, ec)) {
            return std::unexpected(std::format(
                "Model file does not exist: '{}'", core::path_to_utf8(model_path)));
        }

        // 2. Large monolithic .ply streaming probe: avoid loading huge splat files into VRAM upfront.
#ifndef GSPLAT_DELIVERY_MODE
        const bool env_force_stream = core::environment::flag("GSPLAT_MESH_TILED_STREAMING", false);
#else
        constexpr bool env_force_stream = false;
#endif
        const bool stream_allowed =
            settings.from_mesh_path.empty() &&
            settings.tiled_streaming != MeshTiledStreamingMode::Disabled;
        if (stream_allowed && has_ply_ext_ci(model_path)) {
            if (const auto probe_res = probe_ply_vertex_count(model_path); probe_res.has_value()) {
                const std::size_t threshold = auto_streaming_splat_threshold();
                const bool want_stream =
                    (settings.tiled_streaming == MeshTiledStreamingMode::Force) ||
                    env_force_stream ||
                    (*probe_res > threshold);
                if (want_stream) {
                    auto meta_res = load_mesh_dataset_metadata(
                        nullptr, model_path, data_path, settings, delivery_mode);
                    if (!meta_res) {
                        return std::unexpected(meta_res.error());
                    }
                    meta_res->defer_monolithic_model_load = true;
                    meta_res->probed_input_splats = *probe_res;
                    LOG_INFO("Mesh: deferring monolithic load for '{}' ({} splats, auto threshold {}); using two-phase tiled streaming",
                             core::path_to_utf8(model_path), *probe_res, threshold);
                    return meta_res;
                }
            }
        }

        auto model_loader = io::Loader::create();
        auto loaded_model = model_loader->load(model_path);
        if (!loaded_model) {
            return std::unexpected(std::format(
                "Failed to load model '{}': {}",
                core::path_to_utf8(model_path),
                loaded_model.error().format()));
        }
        auto* splat_ptr = std::get_if<std::shared_ptr<core::SplatData>>(&loaded_model->data);
        if (!splat_ptr || !*splat_ptr || (*splat_ptr)->size() == 0) {
            return std::unexpected(std::format(
                "Loaded file '{}' is not a non-empty splat model",
                core::path_to_utf8(model_path)));
        }
        auto model = std::make_unique<core::SplatData>(std::move(**splat_ptr));
        return load_mesh_dataset_for_model(
            std::move(model), model_path, data_path, settings, delivery_mode);
    }

    std::expected<core::SplatData, std::string> filter_splats_for_mesh(
        const core::SplatData& splats,
        const MeshInputScene& scene,
        const float max_range) {
        const size_t n = static_cast<size_t>(splats.size());
        if (n == 0u) {
            return std::unexpected("Cannot filter empty splat model");
        }
        if (!splats.means_raw().is_valid() || !splats.scaling_raw().is_valid() ||
            !splats.rotation_raw().is_valid() || !splats.opacity_raw().is_valid() ||
            !splats.sh0_raw().is_valid()) {
            return std::unexpected("Splat model is missing required tensors");
        }

        const auto to_cuda_f32 = [](const core::Tensor& t) {
            core::Tensor out = (t.device() == core::Device::CUDA) ? t : t.to(core::Device::CUDA);
            if (out.dtype() != core::DataType::Float32) {
                out = out.to(core::DataType::Float32);
            }
            return out.contiguous();
        };

        const core::Tensor means = to_cuda_f32(splats.means_raw());
        const core::Tensor log_scales = to_cuda_f32(splats.scaling_raw());
        const core::Tensor quats = to_cuda_f32(splats.rotation_raw());
        const core::Tensor op_logits = to_cuda_f32(splats.opacity_raw());
        const core::Tensor sh0 = to_cuda_f32(splats.sh0_raw());

        core::Tensor deleted_cuda;
        const bool* deleted_ptr = nullptr;
        if (splats.has_deleted_mask() && splats.deleted_mask_matches_size()) {
            deleted_cuda = (splats.deleted().device() == core::Device::CUDA &&
                            splats.deleted().dtype() == core::DataType::Bool &&
                            splats.deleted().is_contiguous())
                               ? splats.deleted()
                               : splats.deleted().to(core::DataType::Bool).to(core::Device::CUDA).contiguous();
            deleted_ptr = deleted_cuda.ptr<bool>();
        }

        bool has_cropbox = false;
        glm::mat4 world_to_box{1.0f};
        glm::vec3 box_half_extents{0.0f};
        if (scene.roi_cropbox.has_value()) {
            const auto& box = *scene.roi_cropbox;
            const glm::vec3 bmin{box[0], box[1], box[2]};
            const glm::vec3 bmax{box[3], box[4], box[5]};
            if (!(bmin.x < bmax.x && bmin.y < bmax.y && bmin.z < bmax.z)) {
                return std::unexpected("Invalid ROI cropbox bounds");
            }
            const glm::vec3 center = 0.5f * (bmin + bmax);
            box_half_extents = 0.5f * (bmax - bmin);
            // Matches training_setup.cpp:applyTrainingCropBox convention exactly.
            glm::mat4 box_to_world = glm::translate(glm::mat4{1.0f}, center);
            if (scene.roi_cropbox_rotation.has_value()) {
                const auto& deg = *scene.roi_cropbox_rotation;
                box_to_world *= glm::eulerAngleXYZ(
                    glm::radians(deg[0]), glm::radians(deg[1]), glm::radians(deg[2]));
            }
            world_to_box = glm::inverse(box_to_world);
            has_cropbox = true;
        }

        core::Tensor cam_centers_cuda;
        const float* cam_centers_ptr = nullptr;
        size_t num_cameras = 0u;
        if (max_range > 0.0f && !scene.cameras.empty()) {
            const auto centers = extract_camera_centers_xyz(scene.cameras);
            if (!centers.empty()) {
                num_cameras = centers.size() / 3u;
                cam_centers_cuda = core::Tensor::from_vector(
                    centers, {num_cameras, 3u}, core::Device::CUDA);
                cam_centers_ptr = cam_centers_cuda.ptr<float>();
            }
        }

        auto keep_mask = core::Tensor::empty({n}, core::Device::CUDA, core::DataType::UInt8);
        cuda::filter_splats_mask_gpu(
            means.ptr<float>(),
            log_scales.ptr<float>(),
            quats.ptr<float>(),
            op_logits.ptr<float>(),
            deleted_ptr,
            n,
            has_cropbox,
            world_to_box,
            box_half_extents,
            max_range,
            cam_centers_ptr,
            num_cameras,
            keep_mask.ptr<std::uint8_t>(),
            nullptr);
        if (const cudaError_t err = cudaDeviceSynchronize(); err != cudaSuccess) {
            return std::unexpected(std::format("filter_splats_mask_gpu sync failed: {}", cudaGetErrorString(err)));
        }

        const core::Tensor keep_cpu = keep_mask.cpu().contiguous();
        const std::uint8_t* kp = keep_cpu.ptr<std::uint8_t>();
        std::vector<int> kept_indices;
        kept_indices.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (kp[i] != 0u) {
                kept_indices.push_back(static_cast<int>(i));
            }
        }
        if (kept_indices.empty()) {
            return std::unexpected("No valid Gaussians remain after mesh filtering");
        }

        const size_t k = kept_indices.size();
        const auto idx_tensor = core::Tensor::from_vector(
            kept_indices, {k}, core::Device::CUDA);

        // Build diffuse-only SH0 filtered model (drops shN and sb_params to save VRAM).
        core::Tensor out_sh0 = sh0.index_select(0, idx_tensor).contiguous();
        if (out_sh0.ndim() == 2 && out_sh0.shape()[1] == 3u) {
            out_sh0 = out_sh0.reshape({static_cast<int>(k), 1, 3});
        }
        return core::SplatData(
            0,
            means.index_select(0, idx_tensor).contiguous(),
            std::move(out_sh0),
            core::Tensor::empty({k, 0, 3}, core::Device::CUDA),
            log_scales.index_select(0, idx_tensor).contiguous(),
            quats.index_select(0, idx_tensor).contiguous(),
            op_logits.index_select(0, idx_tensor).contiguous(),
            splats.get_scene_scale());
    }

} // namespace geosun::splat::mesh
