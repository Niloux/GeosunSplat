/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define GLM_ENABLE_EXPERIMENTAL

#include "training_setup.hpp"
#include "core/camera_views.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/error.hpp"
#include "core/logger.hpp"
#include "core/mesh_data.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "core/provenance.hpp"
#include "core/scene.hpp"
#include "core/sh_value_quant.hpp"
#include "core/shareable_allocation_limit.hpp"
#include "core/skybox_shell.hpp"
#include "core/source_site.hpp"
#include "core/splat_data.hpp"
#include "core/splat_data_transform.hpp"
#include "core/splat_export_prepare.hpp"
#include "dataset.hpp"
#include "io/exporter.hpp"
#include "io/loader.hpp"
#include "training/sh_value_storage.hpp"
#include "strategies/strategy_utils.hpp"
#include "trainer.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <unordered_set>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/euler_angles.hpp>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <stop_token>
#include <unordered_set>
#include <variant>

namespace geosun::splat::training {

    namespace {
        geosun::splat::core::SplatData* localTrainingModel(geosun::splat::core::Scene& scene) {
            return scene.getTrainingModel();
        }

        std::shared_ptr<geosun::splat::core::PointCloud> createRandomPointCloud(const geosun::splat::core::param::TrainingParameters& params) {
            const auto N = static_cast<size_t>(params.optimization.init_num_pts);
            const float extent = params.optimization.init_extent;
            auto positions = (geosun::splat::core::Tensor::rand({N, 3}, geosun::splat::core::Device::CPU) * 2.0f - 1.0f) * extent;
            auto colors = geosun::splat::core::Tensor::randint({N, 3}, 0, 256, geosun::splat::core::Device::CPU, geosun::splat::core::DataType::UInt8);
            return std::make_shared<geosun::splat::core::PointCloud>(positions, colors);
        }

        int effectiveMinTrackLengthForLoad(const geosun::splat::core::param::TrainingParameters& params) {
            if (params.dataset.min_track_length > 0 &&
                params.init_path.has_value() &&
                !params.init_path->empty()) {
                LOG_WARN(
                    "min-track-length cannot be used with --init-ply; COLMAP sparse point filtering will not be applied because initialization uses '{}'",
                    *params.init_path);
                return 0;
            }
            return params.dataset.min_track_length;
        }

        void randomChoosePointCloud(geosun::splat::core::PointCloud& point_cloud,
                                    const int target_count,
                                    const int seed = 0) {
            const int64_t source_count = point_cloud.size();
            if (target_count <= 0 || source_count <= 0 ||
                static_cast<int64_t>(target_count) >= source_count) {
                return;
            }

            std::vector<int> all_indices(static_cast<std::size_t>(source_count));
            std::iota(all_indices.begin(), all_indices.end(), 0);
            std::mt19937 rng(seed);
            std::shuffle(all_indices.begin(), all_indices.end(), rng);
            std::vector<int> selected_indices(
                all_indices.begin(),
                all_indices.begin() + target_count);

            auto select_rows = [&](geosun::splat::core::Tensor& tensor) {
                if (!tensor.is_valid() || tensor.numel() == 0 || tensor.ndim() == 0 ||
                    static_cast<int64_t>(tensor.size(0)) != source_count) {
                    return;
                }
                auto indices = geosun::splat::core::Tensor::from_vector(
                    selected_indices,
                    geosun::splat::core::TensorShape({static_cast<std::size_t>(target_count)}),
                    tensor.device());
                tensor = tensor.index_select(0, indices).contiguous();
            };

            select_rows(point_cloud.means);
            select_rows(point_cloud.colors);
            select_rows(point_cloud.normals);
            select_rows(point_cloud.sh0);
            select_rows(point_cloud.shN);
            select_rows(point_cloud.opacity);
            select_rows(point_cloud.scaling);
            select_rows(point_cloud.rotation);
        }

        geosun::splat::io::CentralizeDataset parse_centralize(const std::string& s) {
            if (s == "by_pointcloud")
                return geosun::splat::io::CentralizeDataset::ByPointCloud;
            if (s == "by_cameras")
                return geosun::splat::io::CentralizeDataset::ByCameras;
            return geosun::splat::io::CentralizeDataset::Off;
        }

        void applyTrainingSHDegree(geosun::splat::core::SplatData& splat) {
            const int before = splat.get_max_sh_degree();
            if (splat.set_sh_degree(0)) {
                LOG_INFO("Adjusted training model SH degree: {} -> {}", before, splat.get_max_sh_degree());
            }
            if (splat.get_active_sh_degree() != 0) {
                splat.set_active_sh_degree(0);
            }
        }

        std::optional<float> computeSceneScaleFromPositions(
            const geosun::splat::core::Tensor& positions,
            const geosun::splat::core::Tensor& scene_center) {
            if (!positions.is_valid() || positions.ndim() != 2 ||
                positions.size(0) == 0 || positions.size(1) < 3 ||
                !scene_center.is_valid() || scene_center.numel() < 3) {
                return std::nullopt;
            }

            const auto center = scene_center.to(positions.device());
            const auto dists = positions.sub(center).norm(2.0f, {1}, false);
            if (!dists.is_valid() || dists.size(0) == 0) {
                return std::nullopt;
            }

            const auto sorted_dists = dists.sort(0, false);
            return sorted_dists.first[dists.size(0) / 2].item();
        }

        void recomputeInitSplatSceneScale(
            geosun::splat::core::SplatData& model,
            const geosun::splat::core::Tensor& scene_center,
            const std::filesystem::path& init_file) {
            const auto scene_scale = computeSceneScaleFromPositions(model.means_raw(), scene_center);
            if (!scene_scale) {
                LOG_WARN("Could not compute scene scale for init splat {}; keeping {}",
                         geosun::splat::core::path_to_utf8(init_file.filename()),
                         model.get_scene_scale());
                return;
            }

            const float previous_scale = model.get_scene_scale();
            model.set_scene_scale(*scene_scale);
            LOG_INFO("Computed init scene scale from {}: {} -> {}",
                     geosun::splat::core::path_to_utf8(init_file.filename()),
                     previous_scale,
                     *scene_scale);
        }

        constexpr float kShC0 = 0.28209479177387814f;

        geosun::splat::Error initFileError(std::string message) {
            return geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::InvalidArgument,
                .domain = geosun::splat::ErrorDomain::Training,
                .user_message = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        bool isPlainPointCloudPly(const std::filesystem::path& path) {
            return geosun::splat::core::path_to_utf8(path.extension()) == ".ply" && !geosun::splat::io::is_gaussian_splat_ply(path);
        }

        std::optional<std::filesystem::path> gaussianSplatInitPath(
            const geosun::splat::core::param::TrainingParameters& params) {
            if (!params.init_path.has_value() || params.init_path->empty()) {
                return std::nullopt;
            }
            const std::filesystem::path init_file = geosun::splat::core::utf8_to_path(*params.init_path);
            if (isPlainPointCloudPly(init_file)) {
                return std::nullopt;
            }
            return init_file;
        }

        std::shared_ptr<geosun::splat::core::PointCloud> pointCloudPreviewFromSplat(
            const geosun::splat::core::SplatData& splat) {
            const auto n = static_cast<size_t>(splat.size());
            auto means = splat.means_raw().is_valid()
                             ? splat.means_raw().cpu().contiguous()
                             : geosun::splat::core::Tensor::zeros({n, 3}, geosun::splat::core::Device::CPU);
            auto colors = geosun::splat::core::Tensor::zeros({n, 3}, geosun::splat::core::Device::CPU, geosun::splat::core::DataType::UInt8);
            if (n > 0 && colors.data_ptr() != nullptr) {
                std::memset(colors.data_ptr(), 255, n * 3);
            }

            const auto& sh0 = splat.sh0_raw();
            if (n > 0 && sh0.is_valid() && sh0.numel() > 0) {
                try {
                    auto rgb = (sh0.cpu().slice(1, 0, 1).squeeze(1) * kShC0 + 0.5f)
                                   .clamp(0.0f, 1.0f)
                                   .contiguous();
                    if (rgb.is_valid() && rgb.ndim() == 2 &&
                        static_cast<size_t>(rgb.size(0)) == n && rgb.size(1) == 3 &&
                        rgb.dtype() == geosun::splat::core::DataType::Float32 && rgb.ptr<float>() != nullptr) {
                        const float* src = rgb.ptr<float>();
                        auto* dst = static_cast<uint8_t*>(colors.data_ptr());
                        for (size_t i = 0; i < n * 3; ++i) {
                            const float scaled = src[i] * 255.0f;
                            dst[i] = static_cast<uint8_t>(
                                scaled < 0.0f ? 0.0f : (scaled > 255.0f ? 255.0f : scaled + 0.5f));
                        }
                    }
                } catch (const std::exception& e) {
                    LOG_WARN("Could not derive PointCloud colors from SH0: {}", e.what());
                }
            }

            return std::make_shared<geosun::splat::core::PointCloud>(std::move(means), std::move(colors));
        }

        // Mesh colors are linear, the point cloud stores display values: same 2.2 encode as the mesh viewer.
        std::shared_ptr<geosun::splat::core::PointCloud> pointCloudPreviewFromMesh(const geosun::splat::core::MeshData& mesh) {
            assert(mesh.vertices.ndim() == 2 && mesh.vertices.size(1) == 3);
            const auto n = static_cast<size_t>(mesh.vertex_count());
            auto means = mesh.vertices.cpu().contiguous();
            auto colors = mesh.has_colors()
                              ? (mesh.colors.cpu().slice(1, 0, 3).clamp(0.0f, 1.0f).pow(1.0f / 2.2f) * 255.0f + 0.5f)
                                    .to(geosun::splat::core::DataType::UInt8)
                                    .contiguous()
                              : geosun::splat::core::Tensor::full({n, 3}, 255.0f, geosun::splat::core::Device::CPU,
                                                        geosun::splat::core::DataType::UInt8);
            assert(colors.size(0) == n && colors.size(1) == 3);
            return std::make_shared<geosun::splat::core::PointCloud>(std::move(means), std::move(colors));
        }

        // Mesh2Splat emits one splat per texel of a square raster over the mesh bounds, so the
        // count grows with the square of the resolution. Refitting the resolution keeps the
        // whole surface covered within the budget, where dropping random splats leaves holes.
        geosun::splat::Result<std::unique_ptr<geosun::splat::core::SplatData>> splatsFromInitMesh(
            const geosun::splat::core::MeshData&,
            const std::filesystem::path& init_file,
            const int,
            const int64_t) {
            return initFileError(std::format("Cannot initialize from mesh '{}': Mesh2Splat is not "
                                             "available in this slim build",
                                             geosun::splat::core::path_to_utf8(init_file)));
        }

        void warnIfMeshResolutionIgnored(const geosun::splat::core::param::OptimizationParameters& opt) {
            if (opt.init_mesh_resolution != geosun::splat::core::Mesh2SplatOptions{}.resolution_target) {
                LOG_WARN("init_mesh_resolution {} is ignored: it only applies when the init file is a mesh",
                         opt.init_mesh_resolution);
            }
        }

        // The init mesh is parsed once, by the import worker or the preview, and kept until training
        // start converts it; a changed write time means the file was edited in between.
        class PendingInitMesh {
        public:
            void keep(const std::filesystem::path& path, std::shared_ptr<geosun::splat::core::MeshData> mesh) {
                std::lock_guard lock(mutex_);
                path_ = path;
                write_time_ = writeTime(path);
                mesh_ = std::move(mesh);
            }

            void clear() { keep({}, nullptr); }

            [[nodiscard]] std::shared_ptr<geosun::splat::core::MeshData> peek(const std::filesystem::path& path) {
                std::lock_guard lock(mutex_);
                return matches(path) ? mesh_ : nullptr;
            }

            [[nodiscard]] std::shared_ptr<geosun::splat::core::MeshData> take(const std::filesystem::path& path) {
                std::lock_guard lock(mutex_);
                const bool match = matches(path);
                auto mesh = std::move(mesh_);
                return match ? mesh : nullptr;
            }

        private:
            [[nodiscard]] bool matches(const std::filesystem::path& path) const {
                const auto now = writeTime(path);
                return mesh_ && path == path_ && (!now || now == write_time_);
            }

            static std::optional<std::filesystem::file_time_type> writeTime(const std::filesystem::path& path) {
                std::error_code error;
                const auto time = geosun::splat::core::native_fs::last_write_time(path, error);
                return error ? std::nullopt : std::optional{time};
            }

            std::mutex mutex_;
            std::filesystem::path path_;
            std::optional<std::filesystem::file_time_type> write_time_;
            std::shared_ptr<geosun::splat::core::MeshData> mesh_;
        };

        PendingInitMesh& pendingInitMesh() {
            static PendingInitMesh pending;
            return pending;
        }

        geosun::splat::Result<std::shared_ptr<geosun::splat::core::PointCloud>>
        loadInitReplacementPointCloud(const std::filesystem::path& init_file, const bool keep_mesh = false) {
            const auto filename = geosun::splat::core::path_to_utf8(init_file.filename());
            const auto path_utf8 = geosun::splat::core::path_to_utf8(init_file);

            if (const auto pending = keep_mesh ? pendingInitMesh().peek(init_file) : nullptr) {
                LOG_INFO("Init {} points from mesh vertices of {} (preview)", pending->vertex_count(), filename);
                return pointCloudPreviewFromMesh(*pending);
            }

            if (isPlainPointCloudPly(init_file)) {
                auto pc_result = geosun::splat::io::load_ply_point_cloud(init_file);
                if (!pc_result) {
                    return initFileError(
                        std::format("Failed to load '{}': {}", path_utf8, pc_result.error()));
                }
                if (pc_result->size() <= 0) {
                    return initFileError(std::format("'{}' contains no points", path_utf8));
                }
                LOG_INFO("Init {} points from {} (replaces points3D)", pc_result->size(), filename);
                return std::make_shared<geosun::splat::core::PointCloud>(std::move(*pc_result));
            }

            auto loader = geosun::splat::io::Loader::create();
            auto init_result = loader->load(init_file);
            if (!init_result) {
                return initFileError(std::format(
                    "Failed to load '{}': {}", path_utf8, init_result.error().format()));
            }

            if (const auto* mesh_ptr = std::get_if<std::shared_ptr<geosun::splat::core::MeshData>>(&init_result->data);
                mesh_ptr && *mesh_ptr) {
                auto preview = pointCloudPreviewFromMesh(**mesh_ptr);
                if (keep_mesh)
                    pendingInitMesh().keep(init_file, *mesh_ptr);
                LOG_INFO("Init {} points from mesh vertices of {} (preview)", preview->size(), filename);
                return preview;
            }

            auto* splat_ptr = std::get_if<std::shared_ptr<geosun::splat::core::SplatData>>(&init_result->data);
            if (!splat_ptr || !*splat_ptr) {
                return initFileError(std::format("'{}': invalid SplatData", path_utf8));
            }

            auto preview = pointCloudPreviewFromSplat(**splat_ptr);
            if (!preview || preview->size() <= 0) {
                return initFileError(std::format("'{}' contains no points", path_utf8));
            }
            LOG_INFO("Init {} points from splat {} (preview)", preview->size(), filename);
            return preview;
        }

        glm::vec3 centralizedDatasetOrigin(const std::optional<geosun::splat::io::ImportGeoreference>& georeference) {
            if (!georeference) {
                return glm::vec3{0.0f};
            }
            using Provenance = geosun::splat::io::ImportWorldOriginProvenance;
            if (georeference->world_origin_provenance != Provenance::CentralizeByCameras &&
                georeference->world_origin_provenance != Provenance::CentralizeByPointCloud) {
                return glm::vec3{0.0f};
            }
            const auto& origin = georeference->world_origin;
            return {static_cast<float>(origin[0]), static_cast<float>(origin[1]), static_cast<float>(origin[2])};
        }

        void centerInitializationMeans(geosun::splat::core::Tensor& means, const glm::vec3& origin) {
            if (origin == glm::vec3{0.0f}) {
                return;
            }
            const auto shift = geosun::splat::core::Tensor::from_vector(
                std::vector<float>{origin.x, origin.y, origin.z}, {3}, means.device());
            means = means - shift;
        }

        geosun::splat::Result<void> attachDatasetPointCloud(
            const geosun::splat::core::param::TrainingParameters& params,
            geosun::splat::core::Scene& scene,
            const geosun::splat::core::NodeId dataset_id,
            const geosun::splat::io::LoadedScene& data,
            const bool verbose) {
            std::shared_ptr<geosun::splat::core::PointCloud> point_cloud;
            if (!params.init_path.has_value() || params.init_path->empty()) {
                pendingInitMesh().clear();
            }
            if (params.init_path.has_value() && !params.init_path->empty()) {
                auto loaded = loadInitReplacementPointCloud(geosun::splat::core::utf8_to_path(*params.init_path), true);
                if (!loaded) {
                    return geosun::splat::Status::failure(loaded.error());
                }
                point_cloud = std::move(*loaded);
                centerInitializationMeans(point_cloud->means, scene.getTrainingDataOrigin());
            } else if (data.point_cloud && data.point_cloud->size() > 0) {
                point_cloud = data.point_cloud;
            } else {
                LOG_WARN("No sparse points available; using random initialization with {} points and extent {}",
                         params.optimization.init_num_pts, params.optimization.init_extent);
                point_cloud = createRandomPointCloud(params);
                if (verbose) {
                    LOG_INFO("Adding {} random points to scene", point_cloud->size());
                }
            }

            scene.setInitialPointCloud(point_cloud);
            scene.addPointCloud("PointCloud", point_cloud, dataset_id);
            return {};
        }

        bool evalMaskNeedsInitialPoints(const geosun::splat::core::param::TrainingParameters& params) {
            return params.optimization.enable_eval &&
                   geosun::splat::core::param::is_eval_mask_points(params.optimization.eval_mask);
        }

        TrainingModelGraphInstall makeGraphInstall(const TrainingModelGraphCapture& context,
                                                   std::unique_ptr<geosun::splat::core::SplatData> model) {
            TrainingModelGraphInstall install;
            install.model = std::move(model);
            install.parent_id = context.parent_id;
            install.point_cloud_node_id = context.point_cloud_node_id;
            install.node_transform = context.node_transform;
            install.has_preserved_cropbox = context.has_preserved_cropbox;
            install.preserved_cropbox_data = context.preserved_cropbox_data;
            install.preserved_cropbox_transform = context.preserved_cropbox_transform;
            return install;
        }

        std::expected<TrainingModelGraphInstall, std::string> loadGaussianInitModel(
            const geosun::splat::core::param::TrainingParameters& params,
            geosun::splat::core::Scene& scene,
            const std::filesystem::path& init_file,
            const TrainingModelGraphCapture* graph_capture,
            const int64_t added_splat_count) {
            std::unique_ptr<geosun::splat::core::SplatData> model;
            auto mesh = pendingInitMesh().take(init_file);
            if (!mesh) {
                auto loader = geosun::splat::io::Loader::create();
                auto init_result = loader->load(init_file);
                if (!init_result) {
                    return std::unexpected(std::string(initFileError(std::format(
                                                                         "Failed to load '{}': {}",
                                                                         geosun::splat::core::path_to_utf8(init_file),
                                                                         init_result.error().format()))
                                                           .user_message()));
                }
                if (auto* mesh_ptr = std::get_if<std::shared_ptr<geosun::splat::core::MeshData>>(&init_result->data);
                    mesh_ptr && *mesh_ptr) {
                    mesh = std::move(*mesh_ptr);
                } else {
                    auto* splat_ptr = std::get_if<std::shared_ptr<geosun::splat::core::SplatData>>(&init_result->data);
                    if (!splat_ptr || !*splat_ptr) {
                        return std::unexpected(std::string(initFileError(std::format(
                                                                             "'{}': invalid SplatData",
                                                                             geosun::splat::core::path_to_utf8(init_file)))
                                                               .user_message()));
                    }
                    warnIfMeshResolutionIgnored(params.optimization);
                    model = std::make_unique<geosun::splat::core::SplatData>(std::move(**splat_ptr));
                }
            }
            if (mesh) {
                const int max_cap = params.optimization.max_cap;
                auto converted = splatsFromInitMesh(*mesh, init_file, params.optimization.init_mesh_resolution,
                                                    max_cap > 0 ? max_cap - added_splat_count : 0);
                if (!converted) {
                    return std::unexpected(std::string(converted.error().user_message()));
                }
                model = std::move(*converted);
            }

            centerInitializationMeans(model->means(), graph_capture
                                                          ? graph_capture->training_data_origin
                                                          : scene.getTrainingDataOrigin());
            const geosun::splat::core::Tensor scene_center =
                graph_capture
                    ? graph_capture->scene_center
                    : scene.getSceneCenter();
            recomputeInitSplatSceneScale(*model, scene_center, init_file);
            applyTrainingSHDegree(*model);
            LOG_INFO("Loaded {} gaussians from {} (sh={})",
                     model->size(),
                     geosun::splat::core::path_to_utf8(init_file.filename()),
                     model->get_max_sh_degree());

            return makeGraphInstall(graph_capture ? *graph_capture : captureTrainingModelGraph(scene),
                                    std::move(model));
        }

        std::expected<std::unique_ptr<geosun::splat::core::SplatData>, std::string> loadAddedSplat(
            const std::filesystem::path& path) {
            auto loader = geosun::splat::io::Loader::create();
            auto load_result = loader->load(path);
            if (!load_result) {
                return std::unexpected(std::format("Failed to load added splat '{}': {}",
                                                   geosun::splat::core::path_to_utf8(path),
                                                   load_result.error().format()));
            }

            auto* splat_ptr = std::get_if<std::shared_ptr<geosun::splat::core::SplatData>>(&load_result->data);
            if (!splat_ptr || !*splat_ptr) {
                return std::unexpected(std::format("'{}' is not a supported splat file",
                                                   geosun::splat::core::path_to_utf8(path)));
            }

            auto model = std::make_unique<geosun::splat::core::SplatData>(std::move(**splat_ptr));
            applyTrainingSHDegree(*model);
            LOG_INFO("Loaded added splat {}: {} Gaussians (sh={})",
                     geosun::splat::core::path_to_utf8(path.filename()),
                     model->size(),
                     model->get_max_sh_degree());
            return std::move(model);
        }

        // Replaces `model` by `parts` merged in their order. It keeps the model's scene scale so the means LR stays tied to
        // the dataset scale.
        [[nodiscard]] bool replaceWithMerged(
            geosun::splat::core::SplatData& model,
            const std::vector<std::pair<const geosun::splat::core::SplatData*, glm::mat4>>& parts,
            std::vector<geosun::splat::core::SplatData::FrozenRange> frozen_ranges) {
            auto merged = geosun::splat::core::Scene::mergeSplatsWithTransforms(parts);
            if (!merged) {
                return false;
            }
            geosun::splat::core::SplatData merged_with_base_scale(
                merged->get_max_sh_degree(),
                std::move(merged->means_raw()),
                std::move(merged->sh0_raw()),
                std::move(merged->shN_raw()),
                std::move(merged->scaling_raw()),
                std::move(merged->rotation_raw()),
                std::move(merged->opacity_raw()),
                model.get_scene_scale(),
                geosun::splat::core::SplatData::ShNLayout::Swizzled);
            merged_with_base_scale.set_active_sh_degree(merged->get_active_sh_degree());
            applyTrainingSHDegree(merged_with_base_scale);
            if (merged->has_spherical_beta()) {
                merged_with_base_scale.set_sb_params(
                    std::move(merged->sb_params_raw()), merged->get_sb_lobes());
            }
            merged_with_base_scale.set_frozen_ranges(std::move(frozen_ranges));
            model = std::move(merged_with_base_scale);
            return true;
        }

        geosun::splat::Result<std::vector<std::unique_ptr<geosun::splat::core::SplatData>>> loadAddedSplats(
            const geosun::splat::core::param::TrainingParameters& params) {
            std::vector<std::unique_ptr<geosun::splat::core::SplatData>> added;
            if (params.add_splats_applied)
                return added;
            for (const auto& path : params.add_splat_paths) {
                auto splat = loadAddedSplat(path);
                if (!splat)
                    return initFileError(std::move(splat.error()));
                added.push_back(std::move(*splat));
            }
            return added;
        }

        std::expected<void, std::string> appendAddedSplats(
            const geosun::splat::core::param::TrainingParameters& params,
            geosun::splat::core::SplatData& model,
            const glm::vec3& dataset_origin,
            std::vector<std::unique_ptr<geosun::splat::core::SplatData>> preloaded = {}) {
            if (params.add_splat_paths.empty() || params.add_splats_applied) {
                return {};
            }

            applyTrainingSHDegree(model);

            const size_t base_count = static_cast<size_t>(model.size());
            size_t added_count = 0;
            size_t frozen_count = 0;
            std::vector<geosun::splat::core::SplatData::FrozenRange> frozen_ranges = model.frozen_ranges();
            std::vector<std::unique_ptr<geosun::splat::core::SplatData>> owned_added_splats;
            owned_added_splats.reserve(params.add_splat_paths.size());

            std::vector<std::pair<const geosun::splat::core::SplatData*, glm::mat4>> splats;
            splats.reserve(params.add_splat_paths.size() + 1);
            splats.emplace_back(&model, glm::mat4{1.0f});

            for (size_t i = 0; i < params.add_splat_paths.size(); ++i) {
                std::unique_ptr<geosun::splat::core::SplatData> added;
                if (i < preloaded.size()) {
                    added = std::move(preloaded[i]);
                } else {
                    auto loaded = loadAddedSplat(params.add_splat_paths[i]);
                    if (!loaded) {
                        return std::unexpected(loaded.error());
                    }
                    added = std::move(*loaded);
                }
                centerInitializationMeans(added->means(), dataset_origin);

                const size_t count = static_cast<size_t>(added->size());
                if (i < params.add_splat_freeze.size() && params.add_splat_freeze[i] && count > 0) {
                    frozen_ranges.push_back({base_count + added_count, count});
                    frozen_count += count;
                }
                added_count += count;
                splats.emplace_back(added.get(), glm::mat4{1.0f});
                owned_added_splats.push_back(std::move(added));
            }

            const size_t merged_count = base_count + added_count;
            const int max_cap = params.optimization.max_cap;
            if (max_cap > 0 && merged_count > static_cast<size_t>(max_cap)) {
                return std::unexpected(std::format(
                    "Added splats contain {} Gaussians for a total of {}, exceeding --max-cap {}. "
                    "Increase --max-cap or add fewer splats.",
                    added_count, merged_count, max_cap));
            }

            if (!replaceWithMerged(model, splats, std::move(frozen_ranges))) {
                return std::unexpected("Failed to merge added splats into training model");
            }

            LOG_INFO("Added {} splat file{} to training model: {} + {} -> {} Gaussians",
                     params.add_splat_paths.size(),
                     params.add_splat_paths.size() == 1 ? "" : "s",
                     base_count,
                     added_count,
                     model.size());
            if (frozen_count > 0) {
                LOG_INFO("Marked {} added Gaussian{} as frozen",
                         frozen_count,
                         frozen_count == 1 ? "" : "s");
            }
            return {};
        }

        [[nodiscard]] bool isAllocatorBackedTrainingTensorReady(const geosun::splat::core::Tensor& tensor,
                                                                const size_t required_capacity) {
            if (!tensor.is_valid() || tensor.numel() == 0) {
                return required_capacity == 0;
            }
            if (!tensor.is_external_storage() || tensor.capacity() < required_capacity) {
                return false;
            }
            const auto kind = tensor.external_storage_kind();
            return kind == "vulkan_external_buffer" || kind == "splat.exportable";
        }

        std::expected<void, std::string> migrateTrainingModelToAllocatorImpl(
            const geosun::splat::core::param::TrainingParameters& params,
            geosun::splat::core::SplatData& model,
            const geosun::splat::core::SplatTensorAllocator& tensor_allocator,
            const bool force_reallocation) {
            if (!tensor_allocator) {
                return {};
            }

            const size_t n = static_cast<size_t>(model.size());

            // exportable blocks commit live-N + headroom, not max_cap.
            // Requiring capacity >= max_cap made readiness always fail (allocator
            // clamps to the committed row budget), so every strategy step rebuilt
            // SplatData and wiped capacity_ensure → densify abort.
            //
            // Kind note: CUDA-only views use "splat.exportable"; the GUI interop
            // allocator tags the same clamped VMM block as "vulkan_external_buffer".
            // Treat both as live-N when committed capacity is below max_cap.
            const size_t configured_max =
                params.optimization.max_cap > 0
                    ? std::max<size_t>(static_cast<size_t>(params.optimization.max_cap), n)
                    : 0;
            const auto means_kind =
                model.means_raw().is_valid() ? model.means_raw().external_storage_kind()
                                             : std::string{};
            const bool exportable_or_interop =
                means_kind == "splat.exportable" || means_kind == "vulkan_external_buffer";
            const bool exportable_live_n =
                model.means_raw().is_valid() && model.means_raw().is_external_storage() &&
                exportable_or_interop && model.means_raw().capacity() > 0 &&
                (configured_max == 0 || model.means_raw().capacity() < configured_max);
            // For exportable live-N: stay on the current committed capacity (growth
            // is capacity_ensure's job). For other external kinds: target max_cap.
            const size_t target_capacity =
                exportable_live_n
                    ? std::max<size_t>(model.means_raw().capacity(), n)
                    : (configured_max > 0
                           ? configured_max
                           : std::max<size_t>(model.means_raw().capacity(), n));
            const auto layout_rest = static_cast<std::uint32_t>(model.max_sh_coeffs_rest());
            // Exportable/GUI path stores pad-dropped q16 codes; headless non-exportable
            // may still be float4-swizzle until quant. Size the readiness check from
            const bool shN_is_q16 = model.shN_value_quantized();
            // Single-buffer design: q16 is steady-state (always-commit). Densify
            // may hold a barrier-transient float workspace outside the exportable
            // block under render_mutex exclusive. Treat that float as migrate-ready
            // so ensureModel never remigrates/re-encodes mid-barrier.
            // commit restores q16 before the barrier ends.
            const bool shN_float_densify_workspace =
                layout_rest > 0 && model.shN_raw().is_valid() &&
                model.shN_raw().dtype() == geosun::splat::core::DataType::Float32 && !shN_is_q16;
            const size_t target_shN_capacity =
                layout_rest == 0
                    ? 0
                    : (shN_is_q16
                           ? geosun::splat::core::sh_value_quant::sh_value_u16_count(target_capacity, layout_rest)
                           : geosun::splat::core::sh_swizzled_float_count(target_capacity, layout_rest));
            const size_t target_bounds_capacity =
                shN_is_q16 ? geosun::splat::core::sh_value_quant::n_bounds_for_prims(target_capacity) * 2u
                           : 0;

            const bool shN_ready =
                target_shN_capacity == 0 || shN_float_densify_workspace ||
                isAllocatorBackedTrainingTensorReady(model.shN_raw(), target_shN_capacity);
            const bool bounds_ready =
                target_bounds_capacity == 0 || shN_float_densify_workspace ||
                isAllocatorBackedTrainingTensorReady(model.shN_value_bounds(),
                                                     target_bounds_capacity);

            const bool already_allocator_backed =
                isAllocatorBackedTrainingTensorReady(model.means_raw(), target_capacity) &&
                isAllocatorBackedTrainingTensorReady(model.sh0_raw(), target_capacity) &&
                isAllocatorBackedTrainingTensorReady(model.scaling_raw(), target_capacity) &&
                isAllocatorBackedTrainingTensorReady(model.rotation_raw(), target_capacity) &&
                isAllocatorBackedTrainingTensorReady(model.opacity_raw(), target_capacity) &&
                (!model.has_spherical_beta() ||
                 (model.sb_params_raw().is_valid() &&
                  model.sb_params_raw().device() == geosun::splat::core::Device::CUDA &&
                  model.sb_params_raw().is_contiguous() &&
                  model.sb_params_raw().capacity() >= target_capacity)) &&
                shN_ready && bounds_ready;
            if (already_allocator_backed && !force_reallocation) {
                model.set_tensor_allocator(tensor_allocator);
                return {};
            }

            try {
                // model = move(migrated) replaces private hooks; transfer densify grow.
                auto capacity_ensure = model.release_capacity_ensure();

                const int max_sh = model.get_max_sh_degree();
                const int active_sh = model.get_active_sh_degree();
                const float scene_scale = model.get_scene_scale();
                auto frozen_ranges = model.frozen_ranges();
                geosun::splat::core::Tensor deleted = model.has_deleted_mask() ? model.deleted() : geosun::splat::core::Tensor{};
                geosun::splat::core::Tensor densification_info = model._densification_info;
                geosun::splat::core::Tensor max_screen_share = model._max_screen_share;

                const auto copy_param =
                    [&](const geosun::splat::core::Tensor& source,
                        const geosun::splat::core::TensorShape& shape,
                        const size_t capacity,
                        const std::string_view name) -> geosun::splat::core::Tensor {
                    geosun::splat::core::Tensor source_cuda = source.device() == geosun::splat::core::Device::CUDA
                                                        ? source
                                                        : source.cuda();
                    if (!source_cuda.is_contiguous()) {
                        source_cuda = source_cuda.contiguous();
                    }
                    geosun::splat::core::Tensor dst = tensor_allocator(
                        shape,
                        capacity,
                        source_cuda.dtype(),
                        name);
                    dst.set_name(std::string{name});
                    dst.copy_from(source_cuda);
                    return dst;
                };

                geosun::splat::core::Tensor means = copy_param(
                    model.means_raw(), model.means_raw().shape(), target_capacity, "SplatData.means");
                geosun::splat::core::Tensor sh0 = copy_param(
                    model.sh0_raw(), model.sh0_raw().shape(), target_capacity, "SplatData.sh0");
                geosun::splat::core::Tensor scaling = copy_param(
                    model.scaling_raw(), model.scaling_raw().shape(), target_capacity, "SplatData.scaling");
                geosun::splat::core::Tensor rotation = copy_param(
                    model.rotation_raw(), model.rotation_raw().shape(), target_capacity, "SplatData.rotation");
                geosun::splat::core::Tensor opacity = copy_param(
                    model.opacity_raw(), model.opacity_raw().shape(), target_capacity, "SplatData.opacity");
                const int sb_lobes = model.get_sb_lobes();
                geosun::splat::core::Tensor sb_params;
                if (model.has_spherical_beta()) {
                    geosun::splat::core::Tensor src_sb = model.sb_params_raw();
                    if (src_sb.device() != geosun::splat::core::Device::CUDA) {
                        src_sb = src_sb.cuda();
                    }
                    if (!src_sb.is_contiguous()) {
                        src_sb = src_sb.contiguous();
                    }
                    const size_t sb_cap = std::max<size_t>(
                        target_capacity, src_sb.shape().rank() > 0 ? src_sb.shape()[0] : 0);
                    if (src_sb.capacity() >= sb_cap) {
                        sb_params = std::move(src_sb);
                    } else {
                        sb_params = geosun::splat::core::Tensor::zeros_direct(
                            src_sb.shape(), sb_cap, geosun::splat::core::Device::CUDA, src_sb.dtype());
                        sb_params.set_name("SplatData.sb_params");
                        if (src_sb.numel() > 0) {
                            sb_params.copy_from(src_sb);
                        }
                    }
                }

                geosun::splat::core::Tensor shN;
                geosun::splat::core::Tensor shN_bounds;
                bool need_q16_encode = false;
                if (layout_rest > 0 && model.shN_raw().is_valid() && model.shN_raw().numel() > 0) {
                    const size_t float_cap =
                        geosun::splat::core::sh_swizzled_float_count(target_capacity, layout_rest);
                    const size_t q16_cap =
                        geosun::splat::core::sh_value_quant::sh_value_u16_count(target_capacity, layout_rest);
                    const size_t bounds_cap =
                        geosun::splat::core::sh_value_quant::n_bounds_for_prims(target_capacity) * 2u;

                    if (model.shN_value_quantized()) {
                        // Pad-dropped q16 codes + bounds → exportable/view target.
                        shN = copy_param(
                            model.shN_raw(), model.shN_raw().shape(), q16_cap, "SplatData.shN");
                        if (model.shN_value_bounds().is_valid() &&
                            model.shN_value_bounds().numel() > 0) {
                            shN_bounds = copy_param(
                                model.shN_value_bounds(),
                                model.shN_value_bounds().shape(),
                                bounds_cap,
                                "SplatData.shN_value_bounds");
                        }
                    } else {
                        // Try float topology install. Real SplatExportableStorage
                        // forces Float16 and clamps capacity to q16 cells — and rejects
                        // the swizzled float shape outright when live-N cells exceed the
                        // pad-dropped region — detect that and re-encode instead of
                        // bitcasting float into half.
                        geosun::splat::core::Tensor src_float = model.shN_raw();
                        if (src_float.device() != geosun::splat::core::Device::CUDA) {
                            src_float = src_float.cuda();
                        }
                        if (!src_float.is_contiguous()) {
                            src_float = src_float.contiguous();
                        }
                        geosun::splat::core::Tensor installed;
                        try {
                            installed = tensor_allocator(src_float.shape(),
                                                         float_cap,
                                                         geosun::splat::core::DataType::Float32,
                                                         "SplatData.shN");
                        } catch (const geosun::splat::core::ShareableAllocationLimitError& error) {
                            LOG_INFO("Float shN install rejected by shareable allocation limit ({}); "
                                     "re-encoding to q16 instead",
                                     error.what());
                        } catch (const std::exception& error) {
                            // Exportable q16 region rejects the swizzled float shape when
                            // live-N cells exceed the pad-dropped capacity; same fallback
                            // as the Float16/clamp detection below.
                            LOG_DEBUG("Float shN install rejected by allocator ({}); "
                                      "re-encoding to q16 instead",
                                      error.what());
                        }
                        const bool landed_in_q16_exportable =
                            !installed.is_valid() ||
                            installed.dtype() == geosun::splat::core::DataType::Float16 ||
                            installed.capacity() < float_cap;
                        if (landed_in_q16_exportable) {
                            shN = std::move(src_float);
                            need_q16_encode = true;
                        } else {
                            installed.set_name("SplatData.shN");
                            installed.copy_from(src_float);
                            shN = std::move(installed);
                        }
                    }
                }

                geosun::splat::core::SplatData migrated(max_sh,
                                              std::move(means),
                                              std::move(sh0),
                                              std::move(shN),
                                              std::move(scaling),
                                              std::move(rotation),
                                              std::move(opacity),
                                              scene_scale,
                                              geosun::splat::core::SplatData::ShNLayout::Swizzled);
                migrated.set_active_sh_degree(active_sh, std::move(shN_bounds));
                if (deleted.is_valid()) {
                    migrated.deleted() = std::move(deleted);
                    migrated.refresh_deleted_count();
                }
                if (densification_info.is_valid()) {
                    migrated._densification_info = std::move(densification_info);
                }
                if (max_screen_share.is_valid()) {
                    migrated._max_screen_share = std::move(max_screen_share);
                }
                if (sb_lobes > 0 && sb_params.is_valid()) {
                    migrated.set_sb_params(std::move(sb_params), sb_lobes);
                }
                migrated.set_frozen_ranges(std::move(frozen_ranges));
                model = std::move(migrated);
                model.set_tensor_allocator(tensor_allocator);
                if (capacity_ensure) {
                    model.set_capacity_ensure(std::move(capacity_ensure));
                }
                // Encode float/f16 rest into exportable q16 when the target block
                // is pad-dropped (probe above detected Float16-clamped ShN).
                // Single-buffer: cold migrate and any force rebuild land q16.
                if (need_q16_encode && model.shN_raw().is_valid() &&
                    !model.shN_value_quantized()) {
                    (void)geosun::splat::training::sh_value::apply_shN_value_quant(model);
                }
                geosun::splat::core::Tensor::trim_memory_pool();
            } catch (const std::exception& e) {
                return std::unexpected(std::format(
                    "Failed to migrate training SplatData to Vulkan-external storage: {}",
                    e.what()));
            }

            return {};
        }
    } // namespace

    std::expected<void, std::string> migrateTrainingModelToAllocator(
        const geosun::splat::core::param::TrainingParameters& params,
        geosun::splat::core::SplatData& model,
        const geosun::splat::core::SplatTensorAllocator& tensor_allocator,
        const bool force_reallocation) {
        return migrateTrainingModelToAllocatorImpl(params, model, tensor_allocator, force_reallocation);
    }

    geosun::splat::io::Result<geosun::splat::io::LoadResult> loadTrainingData(
        const geosun::splat::core::param::TrainingParameters& params) {

        auto data_loader = geosun::splat::io::Loader::create();

        const auto& data_path = params.dataset.data_path;
        geosun::splat::io::LoadOptions load_options{
            .resize_factor = params.dataset.resize_factor,
            .max_width = params.dataset.max_width,
            .images_folder = params.dataset.images,
            .min_track_length = effectiveMinTrackLengthForLoad(params),
            .validate_only = false,
            .load_masks = params.optimization.mask_mode != geosun::splat::core::param::MaskMode::None,
            .load_depths = params.optimization.use_depth_loss &&
                           params.optimization.depth_loss_weight > 0.0f,
            .load_normals = training_normal_priors_enabled(params.optimization) ||
                            params.optimization.enable_eval,
            .centralize = parse_centralize(params.dataset.centralize_dataset),
            .progress = [](float percentage, const std::string& message) {
                LOG_DEBUG("[{:5.1f}%] {}", percentage, message);
            }};

        LOG_INFO("Loading dataset from: {}", geosun::splat::core::path_to_utf8(params.dataset.data_path));
        auto result = data_loader->load(params.dataset.data_path, load_options);
        return result;
    }

    std::expected<void, std::string> loadTrainingDataIntoScene(
        const geosun::splat::core::param::TrainingParameters& params,
        geosun::splat::core::Scene& scene) {
        auto load_result = loadTrainingData(params);
        if (!load_result) {
            return std::unexpected(std::format("Failed to load dataset: {}", load_result.error().format()));
        }

        return std::visit([&](auto&& data) -> std::expected<void, std::string> {
            using T = std::decay_t<decltype(data)>;

            if constexpr (std::is_same_v<T, std::shared_ptr<geosun::splat::core::SplatData>>) {
                auto model = std::make_unique<geosun::splat::core::SplatData>(std::move(*data));
                applyTrainingSHDegree(*model);
                const auto model_id = scene.addSplat("loaded_model", std::move(model));
                if (model_id == geosun::splat::core::NULL_NODE) {
                    return std::unexpected("Failed to add loaded training model to scene");
                }
                scene.setTrainingModelNode(model_id);
                LOG_INFO("Loaded PLY directly into scene");
                return {};

            } else if constexpr (std::is_same_v<T, geosun::splat::io::LoadedScene>) {
                scene.setSceneCenter(load_result->scene_center);
                scene.setTrainingDataOrigin(centralizedDatasetOrigin(load_result->georeference));
                scene.setImagesHaveAlpha(load_result->images_have_alpha);

                // Build dataset hierarchy in scene graph
                std::string dataset_name = geosun::splat::core::path_to_utf8(params.dataset.data_path.filename());
                if (dataset_name.empty()) {
                    dataset_name = geosun::splat::core::path_to_utf8(params.dataset.data_path.parent_path().filename());
                }
                if (dataset_name.empty()) {
                    dataset_name = "Dataset";
                }

                const auto dataset_id = scene.addDataset(dataset_name);

                if (auto attached = attachDatasetPointCloud(params, scene, dataset_id, data, true);
                    !attached) {
                    return std::unexpected(std::string(attached.error().user_message()));
                }

                auto cameras = data.cameras;
                const bool hold_out = params.optimization.holds_out_eval_images();
                const auto split_res = assign_camera_train_val_splits(params, cameras);
                if (!split_res) {
                    return std::unexpected(split_res.error());
                }
                const size_t train_count = split_res->train_count;
                const size_t val_count = split_res->val_count;
                size_t mask_count = 0;
                for (const auto& camera : cameras) {
                    if (camera->has_mask()) {
                        mask_count++;
                    }
                }

                const auto cameras_group_id = scene.addGroup("Cameras", dataset_id);

                const auto train_cameras_id = scene.addCameraGroup(
                    "Training",
                    cameras_group_id,
                    train_count);

                for (size_t i = 0; i < cameras.size(); ++i) {
                    if (cameras[i]->split() != geosun::splat::core::CameraSplit::Eval) {
                        scene.addCamera(cameras[i]->image_name(), train_cameras_id, cameras[i]);
                    }
                }

                if (hold_out && val_count > 0) {
                    const auto val_cameras_id = scene.addCameraGroup(
                        "Validation",
                        cameras_group_id,
                        val_count);

                    for (size_t i = 0; i < cameras.size(); ++i) {
                        if (cameras[i]->split() == geosun::splat::core::CameraSplit::Eval) {
                            scene.addCamera(cameras[i]->image_name(), val_cameras_id, cameras[i]);
                        }
                    }
                }

                const std::unordered_set<int> disabled_uids(params.disabled_camera_uids.begin(),
                                                            params.disabled_camera_uids.end());
                for (const auto* node : scene.getNodes()) {
                    if (node->type == geosun::splat::core::NodeType::CAMERA && node->camera &&
                        disabled_uids.contains(node->camera->uid())) {
                        scene.setCameraTrainingEnabled(node->id, false);
                    }
                }

                LOG_INFO("Loaded dataset '{}' into scene: {} train{} cameras{}",
                         dataset_name, train_count,
                         hold_out ? std::format(" + {} val", val_count) : "",
                         mask_count > 0 ? std::format(" ({} with masks)", mask_count) : "");
                return {};

            } else if constexpr (std::is_same_v<T, std::shared_ptr<geosun::splat::core::MeshData>>) {
                static_cast<void>(data);
                return std::unexpected("Loading standalone mesh files into the scene is not supported");

            } else {
                return std::unexpected("Unknown data type returned from loader");
            }
        },
                          load_result->data);
    }

    geosun::splat::Result<std::shared_ptr<geosun::splat::core::PointCloud>> loadInitialPointCloud(
        const geosun::splat::core::param::TrainingParameters& params, const glm::vec3& training_origin) {
        if (params.init_path.has_value() && !params.init_path->empty()) {
            auto loaded = loadInitReplacementPointCloud(geosun::splat::core::utf8_to_path(*params.init_path));
            if (loaded)
                centerInitializationMeans((*loaded)->means, training_origin);
            return loaded;
        }

        const geosun::splat::io::LoadOptions load_options{
            .resize_factor = params.dataset.resize_factor,
            .max_width = params.dataset.max_width,
            .images_folder = params.dataset.images,
            .min_track_length = effectiveMinTrackLengthForLoad(params),
            .centralize = parse_centralize(params.dataset.centralize_dataset)};
        const auto data_path = geosun::splat::core::path_to_utf8(params.dataset.data_path);
        auto load_result = geosun::splat::io::Loader::create()->load(params.dataset.data_path, load_options);
        if (!load_result)
            return initFileError(std::format("Failed to load '{}': {}", data_path, load_result.error().format()));
        const auto* loaded = std::get_if<geosun::splat::io::LoadedScene>(&load_result->data);
        if (!loaded || !loaded->point_cloud || loaded->point_cloud->size() <= 0)
            return initFileError(std::format("'{}' has no sparse points and no --init file was given", data_path));
        return loaded->point_cloud;
    }

    TrainingModelGraphCapture captureTrainingModelGraph(geosun::splat::core::Scene& scene) {
        TrainingModelGraphCapture context;
        context.training_model = localTrainingModel(scene);
        context.scene_center = scene.getSceneCenter();
        context.training_data_origin = scene.getTrainingDataOrigin();
        if (const auto* node = scene.getDatasetPointCloudNode()) {
            context.point_cloud_node_id = node->id;
            context.parent_id = node->parent_id;
            context.node_transform = node->transform();
            context.point_cloud = *node->point_cloud;
        }
        if (context.point_cloud_node_id == geosun::splat::core::NULL_NODE) {
            return context;
        }

        const geosun::splat::core::NodeId cropbox_id = scene.getCropForRole(context.point_cloud_node_id, geosun::splat::core::CropRole::Primary, geosun::splat::core::NodeType::CROPBOX);
        if (cropbox_id == geosun::splat::core::NULL_NODE) {
            return context;
        }
        const auto* cropbox_node = scene.getNodeById(cropbox_id);
        if (!cropbox_node || !cropbox_node->cropbox) {
            return context;
        }
        context.preserved_cropbox_data = *cropbox_node->cropbox;
        context.preserved_cropbox_transform =
            cropbox_node->parent_id == context.point_cloud_node_id
                ? cropbox_node->transform()
                : glm::inverse(scene.getWorldTransform(context.point_cloud_node_id)) *
                      scene.getWorldTransform(cropbox_node->id);
        context.has_preserved_cropbox = true;
        return context;
    }

    std::expected<std::optional<TrainingModelGraphInstall>, std::string> prepareTrainingModel(
        const geosun::splat::core::param::TrainingParameters& params,
        geosun::splat::core::Scene& scene,
        geosun::splat::core::SplatTensorAllocator tensor_allocator,
        const TrainingModelGraphCapture* graph_capture) {

        const glm::vec3 dataset_origin = graph_capture
                                             ? graph_capture->training_data_origin
                                             : scene.getTrainingDataOrigin();
        const auto finalize_new_model = [&](geosun::splat::core::SplatData& model)
            -> std::expected<void, std::string> {
            applyTrainingSHDegree(model);
            if (auto result = appendAddedSplats(params, model, dataset_origin); !result) {
                return result;
            }
            if (auto result = migrateTrainingModelToAllocator(params, model, tensor_allocator); !result) {
                return result;
            }
            return {};
        };

        const bool has_training_model =
            graph_capture ? graph_capture->training_model != nullptr : localTrainingModel(scene) != nullptr;
        if (!has_training_model) {
            if (const auto init_file = gaussianSplatInitPath(params)) {
                auto added = loadAddedSplats(params);
                if (!added) {
                    return std::unexpected(std::string(added.error().user_message()));
                }
                int64_t added_count = 0;
                for (const auto& splat : *added)
                    added_count += static_cast<int64_t>(splat->size());
                auto loaded = loadGaussianInitModel(params, scene, *init_file, graph_capture, added_count);
                if (!loaded) {
                    return std::unexpected(std::move(loaded.error()));
                }
                if (auto result = appendAddedSplats(params, *loaded->model, dataset_origin, std::move(*added)); !result) {
                    return std::unexpected(std::move(result.error()));
                }
                const int max_cap = params.optimization.max_cap;
                if (max_cap > 0 && loaded->model->size() > max_cap) {
                    LOG_WARN("Max cap ({}) is less than initial splat count ({}), randomly selecting {} splats",
                             max_cap, loaded->model->size(), max_cap);
                    geosun::splat::core::random_choose(*loaded->model, max_cap);
                }
                if (auto result = migrateTrainingModelToAllocator(
                        params, *loaded->model, tensor_allocator);
                    !result) {
                    return std::unexpected(std::move(result.error()));
                }
                loaded->keep_initial_point_cloud = evalMaskNeedsInitialPoints(params);
                return std::optional<TrainingModelGraphInstall>{std::move(*loaded)};
            }
        }

        if (auto* model = graph_capture ? graph_capture->training_model : localTrainingModel(scene)) {
            applyTrainingSHDegree(*model);
            if (auto result = appendAddedSplats(params, *model, dataset_origin); !result) {
                return std::unexpected(std::move(result.error()));
            }

            const int max_cap = params.optimization.max_cap;
            if (max_cap > 0 && model->size() > max_cap) {
                LOG_WARN("Max cap ({}) is less than initial splat count ({}), randomly selecting {} splats",
                         max_cap, model->size(), max_cap);
                geosun::splat::core::random_choose(*model, max_cap);
            }

            if (auto result = migrateTrainingModelToAllocator(params, *model, tensor_allocator); !result) {
                return std::unexpected(std::move(result.error()));
            }
            if (!graph_capture) {
                scene.syncTrainingModelTopology(static_cast<size_t>(model->size()));
                scene.notifyMutation(geosun::splat::core::Scene::MutationType::MODEL_CHANGED);
            }
            return std::optional<TrainingModelGraphInstall>{};
        }

        const TrainingModelGraphCapture owned_capture =
            graph_capture ? TrainingModelGraphCapture{} : captureTrainingModelGraph(scene);
        const TrainingModelGraphCapture& context = graph_capture ? *graph_capture : owned_capture;
        warnIfMeshResolutionIgnored(params.optimization);
        const geosun::splat::core::PointCloud* point_cloud =
            context.point_cloud ? &*context.point_cloud : nullptr;
        geosun::splat::core::PointCloud point_cloud_to_use;
        const int max_cap = params.optimization.max_cap;

        if (point_cloud && point_cloud->size() > 0) {
            // An enabled crop box previews the region and supplies ROI weights.
            // Only an explicit Apply removes seed points before training.
            point_cloud_to_use = *point_cloud;
            if (max_cap > 0) {
                point_cloud_to_use.means = point_cloud_to_use.means.cpu();
                point_cloud_to_use.colors = point_cloud_to_use.colors.cpu();
            }
        } else {
            LOG_WARN("No sparse points available; using random initialization with {} points and extent {}",
                     params.optimization.init_num_pts, params.optimization.init_extent);
            point_cloud_to_use = *createRandomPointCloud(params);
        }

        const int init_cap = max_cap > 0
                                 ? std::max(1, static_cast<int>(std::llround(0.75 * static_cast<double>(max_cap))))
                                 : 0;
        if (!params.optimization.random && init_cap > 0 &&
            point_cloud_to_use.size() > static_cast<int64_t>(init_cap)) {
            LOG_WARN("Max cap ({}) reserves densification headroom (init cap {} < initial point count {}), "
                     "sampling point cloud before training tensor allocation",
                     max_cap, init_cap, point_cloud_to_use.size());
            randomChoosePointCloud(point_cloud_to_use, init_cap);
        }

        geosun::splat::core::Tensor scene_center = context.scene_center;
        if (!scene_center.is_valid() || scene_center.numel() == 0) {
            LOG_WARN("No scene center from loader, computing from point cloud");
            if (point_cloud_to_use.size() > 0) {
                auto means_cpu = point_cloud_to_use.means.cpu();
                auto mean = means_cpu.mean({0});
                scene_center = max_cap > 0 ? mean : mean.cuda();
            } else {
                scene_center = geosun::splat::core::Tensor::zeros({3}, geosun::splat::core::Device::CPU);
            }
        } else {
            scene_center = max_cap > 0 ? scene_center.cpu() : scene_center.cuda();
        }

        auto splat_result = geosun::splat::core::init_model_from_pointcloud(
            params, scene_center, point_cloud_to_use, max_cap, tensor_allocator);

        if (!splat_result) {
            return std::unexpected(std::format("Failed to initialize model: {}", splat_result.error()));
        }

        if (init_cap > 0 && init_cap < static_cast<int>(splat_result->size())) {
            LOG_WARN("Max cap ({}) reserves densification headroom (init cap {} < initial splat count {}), "
                     "randomly selecting {} splats",
                     max_cap, init_cap, splat_result->size(), init_cap);
            geosun::splat::core::random_choose(*splat_result, init_cap);
        }

        auto model = std::make_unique<geosun::splat::core::SplatData>(std::move(*splat_result));
        if (auto result = finalize_new_model(*model); !result) {
            return std::unexpected(std::move(result.error()));
        }
        if (params.init_path.has_value() && !params.init_path->empty()) {
            LOG_INFO("Init {} gaussians from {} (sh={})",
                     model->size(),
                     geosun::splat::core::path_to_utf8(geosun::splat::core::utf8_to_path(*params.init_path).filename()),
                     model->get_max_sh_degree());
        } else {
            LOG_INFO("Created training model with {} gaussians", model->size());
        }
        auto install = makeGraphInstall(context, std::move(model));
        install.keep_initial_point_cloud = evalMaskNeedsInitialPoints(params);
        return std::optional<TrainingModelGraphInstall>{std::move(install)};
    }

    std::expected<void, std::string> installTrainingModel(
        geosun::splat::core::Scene& scene,
        TrainingModelGraphInstall&& install) {
        if (!install.model) {
            return std::unexpected("Training model install is missing splat data");
        }

        if (install.point_cloud_node_id != geosun::splat::core::NULL_NODE) {
            if (const auto* pc_node = scene.getNodeById(install.point_cloud_node_id)) {
                auto initial_point_cloud = install.keep_initial_point_cloud ? scene.getInitialPointCloud() : nullptr;
                scene.removeNode(pc_node->name, false);
                if (initial_point_cloud)
                    scene.setInitialPointCloud(std::move(initial_point_cloud));
            }
        }

        const geosun::splat::core::NodeId model_id =
            scene.addSplat("Model", std::move(install.model), install.parent_id);
        if (model_id == geosun::splat::core::NULL_NODE) {
            return std::unexpected("Failed to add training model to scene");
        }
        if (install.node_transform != glm::mat4{1.0f}) {
            scene.setNodeTransform(model_id, install.node_transform);
        }
        scene.setTrainingModelNode(model_id);
        if (install.has_preserved_cropbox) {
            const geosun::splat::core::NodeId model_cropbox_id = scene.addCropBox("Model_cropbox", model_id);
            if (model_cropbox_id != geosun::splat::core::NULL_NODE) {
                scene.setCropBoxData(model_cropbox_id, install.preserved_cropbox_data);
                scene.setNodeTransform(model_cropbox_id, install.preserved_cropbox_transform);
            }
        }
        return {};
    }

    geosun::splat::Status applyTrainingCropBox(
        const geosun::splat::core::param::TrainingParameters& params,
        geosun::splat::core::Scene& scene) {
        if (!params.cropbox) {
            return {};
        }
        const auto* model = scene.getNodeByUuid(scene.getTrainingModelNodeUuid());
        if (!model) {
            return geosun::splat::Status::failure(geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::FailedPrecondition,
                .domain = geosun::splat::ErrorDomain::Training,
                .user_message = "--cropbox needs the training model in the scene",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        geosun::splat::core::NodeId cropbox_id = scene.getCropForRole(model->id, geosun::splat::core::CropRole::Primary, geosun::splat::core::NodeType::CROPBOX);
        if (cropbox_id != geosun::splat::core::NULL_NODE) {
            LOG_INFO("Region of interest: keeping existing crop region on training model");
            return {};
        }
        cropbox_id = scene.addCropBox("Model_cropbox", model->id);
        if (cropbox_id == geosun::splat::core::NULL_NODE) {
            return geosun::splat::Status::failure(geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::Internal,
                .domain = geosun::splat::ErrorDomain::Training,
                .user_message = "Failed to add the --cropbox region of interest to the training model",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        const auto& box = *params.cropbox;
        geosun::splat::core::CropBoxData data = scene.getCropBoxData(cropbox_id) ? *scene.getCropBoxData(cropbox_id)
                                                                       : geosun::splat::core::CropBoxData{};
        data.min = {box[0], box[1], box[2]};
        data.max = {box[3], box[4], box[5]};
        data.inverse = false;
        data.enabled = true;
        LOG_INFO("Region of interest: crop box ({}, {}, {}) to ({}, {}, {})", box[0], box[1], box[2], box[3], box[4],
                 box[5]);
        glm::mat4 transform{1.0f};
        if (params.cropbox_rotation) {
            // Rx * Ry * Rz about the dataset's axes, the frame of the corners, turning the box about its centre.
            const auto& degrees = *params.cropbox_rotation;
            transform = glm::translate(glm::mat4{1.0f}, (data.min + data.max) * 0.5f) *
                        glm::eulerAngleXYZ(glm::radians(degrees[0]), glm::radians(degrees[1]), glm::radians(degrees[2]));
            data.max = (data.max - data.min) * 0.5f;
            data.min = -data.max;
            LOG_INFO("Region of interest: crop box turned by ({}, {}, {}) degrees about its centre", degrees[0],
                     degrees[1], degrees[2]);
        }
        scene.setCropBoxData(cropbox_id, data);
        scene.setNodeTransform(cropbox_id, transform);
        return {};
    }

    std::expected<void, std::string> initializeTrainingModel(
        const geosun::splat::core::param::TrainingParameters& params,
        geosun::splat::core::Scene& scene,
        geosun::splat::core::SplatTensorAllocator tensor_allocator) {
        auto prepared = prepareTrainingModel(params, scene, std::move(tensor_allocator));
        if (!prepared) {
            return std::unexpected(std::move(prepared.error()));
        }
        if (!*prepared) {
            return {};
        }
        if (auto installed = installTrainingModel(scene, std::move(**prepared)); !installed) {
            return installed;
        }
        if (auto applied = applyTrainingCropBox(params, scene); !applied) {
            return std::unexpected(std::string(applied.error().user_message()));
        }
        return {};
    }

    std::expected<void, std::string> validateDatasetPath(
        const geosun::splat::core::param::TrainingParameters& params) {

        auto data_loader = geosun::splat::io::Loader::create();

        geosun::splat::io::LoadOptions load_options{
            .resize_factor = params.dataset.resize_factor,
            .max_width = params.dataset.max_width,
            .images_folder = params.dataset.images,
            .min_track_length = params.dataset.min_track_length,
            .validate_only = true,
            .load_masks = params.optimization.mask_mode != geosun::splat::core::param::MaskMode::None,
            .load_depths = params.optimization.use_depth_loss &&
                           params.optimization.depth_loss_weight > 0.0f,
            .load_normals = training_normal_priors_enabled(params.optimization)};

        auto result = data_loader->load(params.dataset.data_path, load_options);
        if (!result) {
            return std::unexpected(result.error().format());
        }
        return {};
    }

    std::expected<void, std::string> applyLoadResultToScene(
        const geosun::splat::core::param::TrainingParameters& params,
        geosun::splat::core::Scene& scene,
        geosun::splat::io::LoadResult&& load_result) {

        return std::visit([&](auto&& data) -> std::expected<void, std::string> {
            using T = std::decay_t<decltype(data)>;

            if constexpr (std::is_same_v<T, std::shared_ptr<geosun::splat::core::SplatData>>) {
                auto model = std::make_unique<geosun::splat::core::SplatData>(std::move(*data));
                applyTrainingSHDegree(*model);
                const auto model_id = scene.addSplat("loaded_model", std::move(model));
                if (model_id == geosun::splat::core::NULL_NODE) {
                    return std::unexpected("Failed to add loaded training model to scene");
                }
                scene.setTrainingModelNode(model_id);
                return {};

            } else if constexpr (std::is_same_v<T, geosun::splat::io::LoadedScene>) {
                scene.setSceneCenter(load_result.scene_center);
                scene.setTrainingDataOrigin(centralizedDatasetOrigin(load_result.georeference));
                scene.setImagesHaveAlpha(load_result.images_have_alpha);

                std::string dataset_name = geosun::splat::core::path_to_utf8(params.dataset.data_path.filename());
                if (dataset_name.empty()) {
                    dataset_name = geosun::splat::core::path_to_utf8(params.dataset.data_path.parent_path().filename());
                }
                if (dataset_name.empty()) {
                    dataset_name = "Dataset";
                }

                const auto dataset_id = scene.addDataset(dataset_name);

                if (auto attached = attachDatasetPointCloud(params, scene, dataset_id, data, false);
                    !attached) {
                    return std::unexpected(std::string(attached.error().user_message()));
                }

                auto cameras = data.cameras;
                const bool hold_out = params.optimization.holds_out_eval_images();
                const auto split_res = assign_camera_train_val_splits(params, cameras);
                if (!split_res) {
                    return std::unexpected(split_res.error());
                }
                const size_t train_count = split_res->train_count;
                const size_t val_count = split_res->val_count;
                size_t mask_count = 0;
                for (const auto& camera : cameras) {
                    if (camera->has_mask())
                        ++mask_count;
                }

                const auto cameras_group_id = scene.addGroup("Cameras", dataset_id);
                const auto train_cameras_id = scene.addCameraGroup(
                    "Training", cameras_group_id, train_count);

                for (size_t i = 0; i < cameras.size(); ++i) {
                    if (cameras[i]->split() != geosun::splat::core::CameraSplit::Eval) {
                        scene.addCamera(cameras[i]->image_name(), train_cameras_id, cameras[i]);
                    }
                }

                if (hold_out && val_count > 0) {
                    const auto val_cameras_id = scene.addCameraGroup(
                        "Validation", cameras_group_id, val_count);
                    for (size_t i = 0; i < cameras.size(); ++i) {
                        if (cameras[i]->split() == geosun::splat::core::CameraSplit::Eval) {
                            scene.addCamera(cameras[i]->image_name(), val_cameras_id, cameras[i]);
                        }
                    }
                }

                LOG_INFO("Dataset '{}': {} train{} cameras{}",
                         dataset_name, train_count,
                         hold_out ? std::format(" + {} val", val_count) : "",
                         mask_count > 0 ? std::format(" ({} masked)", mask_count) : "");
                return {};

            } else if constexpr (std::is_same_v<T, std::shared_ptr<geosun::splat::core::MeshData>>) {
                static_cast<void>(data);
                return std::unexpected("Loading standalone mesh files into the scene is not supported");

            } else {
                return std::unexpected("Unknown data type from loader");
            }
        },
                          load_result.data);
    }

    namespace {
        const char* final_export_extension(const geosun::splat::core::param::OutputFormat format) {
            using geosun::splat::core::param::OutputFormat;
            switch (format) {
            case OutputFormat::PLY: return ".ply";
            case OutputFormat::SOG: return ".sog";
            case OutputFormat::SSOG: return ".ssog";
            case OutputFormat::SPZ: return ".spz";
            case OutputFormat::GLB: return ".glb";
            case OutputFormat::HTML: return ".html";
            case OutputFormat::USD: return ".usd";
            case OutputFormat::USDA: return ".usda";
            case OutputFormat::USDC: return ".usdc";
            case OutputFormat::RAD: return ".rad";
            }
            return ".ply";
        }

        geosun::splat::io::Result<void> save_final_splat(const geosun::splat::core::SplatData& splat,
                                               const std::filesystem::path& output,
                                               const geosun::splat::core::param::OutputFormat format,
                                               const std::optional<geosun::splat::core::ProvenanceStamp>& provenance,
                                               const geosun::splat::core::param::TrainingParameters& params,
                                               const std::stop_token& stop_token) {
            using geosun::splat::core::param::OutputFormat;
            geosun::splat::io::ExportProgressCallback cb;
            if (stop_token.stop_possible()) {
                cb = [stop_token](const float, const std::string&) {
                    return !stop_token.stop_requested();
                };
            }
            switch (format) {
            case OutputFormat::PLY:
                return geosun::splat::io::save_ply(splat, {
                                                    .output_path = output,
                                                    .binary = true,
                                                    .progress_callback = cb,
                                                    .provenance = provenance,
                                                });
            case OutputFormat::SOG:
                return geosun::splat::io::save_sog(
                    splat,
                    {
                        .output_path = output,
                        .kmeans_iterations = params.sog_iterations,
                        .progress_callback = cb,
                        .provenance = provenance,
                    });
            case OutputFormat::SSOG:
            case OutputFormat::SPZ:
            case OutputFormat::GLB:
            case OutputFormat::HTML:
            case OutputFormat::USD:
            case OutputFormat::USDA:
            case OutputFormat::USDC:
            case OutputFormat::RAD:
                return geosun::splat::io::make_error(
                    geosun::splat::io::ErrorCode::UNSUPPORTED_FORMAT,
                    "Unsupported export format in slim build (only PLY and SOG are supported)",
                    output);
            }
            return geosun::splat::io::save_ply(splat, {
                                                .output_path = output,
                                                .binary = true,
                                                .progress_callback = cb,
                                                .provenance = provenance,
                                            });
        }
    } // namespace

    geosun::splat::Result<std::optional<geosun::splat::core::SplatData>> exclude_frozen_rows(const geosun::splat::core::SplatData& model) {
        if (!model.has_frozen_ranges())
            return std::optional<geosun::splat::core::SplatData>{};
        const auto rows = static_cast<size_t>(model.size());
        auto keep = make_frozen_mask(model, rows, model.means().device()).logical_not();
        assert(keep.ndim() == 1 && keep.numel() == rows);
        if (model.deleted_mask_matches_size())
            keep = keep.logical_and(model.deleted().logical_not());
        auto kept = geosun::splat::core::extract_by_mask(model, keep);
        if (kept.size() == 0) {
            return geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::FailedPrecondition,
                .domain = geosun::splat::ErrorDomain::Training,
                .user_message = "Final export failed: every row is a frozen added splat.",
                .detail = "--exclude-export leaves no rows to export",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        return std::optional<geosun::splat::core::SplatData>{std::move(kept)};
    }

    geosun::splat::Status with_final_export_model(const Trainer& trainer,
                                        const geosun::splat::core::param::TrainingParameters& params,
                                        const std::function<geosun::splat::Status(const geosun::splat::core::SplatData&)>& use,
                                        const bool apply_sb_strip) {
        const auto& trained = trainer.get_strategy().get_model();
        std::optional<geosun::splat::core::SplatData> without_frozen;
        if (params.exclude_frozen_add_splats_from_export ||
            trainer.getParams().exclude_frozen_add_splats_from_export) {
            auto kept = exclude_frozen_rows(trained);
            if (!kept)
                return geosun::splat::Status::failure(std::move(kept).error());
            without_frozen = std::move(*kept);
        }
        const auto& unfrozen = without_frozen ? *without_frozen : trained;
        // A stopped run keeps every splat so it can resume; its exports still hold only the crop box.
        std::optional<geosun::splat::core::SplatData> cropped;
        if (const auto cropbox = trainer.export_cropbox()) {
            cropped = crop_copy_to_training_cropbox(unfrozen, *cropbox);
            if (cropped && cropped->size() == 0) {
                return geosun::splat::Status::failure(geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::FailedPrecondition,
                    .domain = geosun::splat::ErrorDomain::Training,
                    .user_message = "Final export failed: no splat lies inside the crop box or polygon.",
                    .detail = "--crop leaves no rows to export",
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }
            if (cropped)
                LOG_INFO("Exporting the splats inside the crop box: {} of {}", cropped->size(), unfrozen.visible_count());
        }
        const auto& model = cropped ? *cropped : unfrozen;
        if (apply_sb_strip && params.optimization.sb_strip_on_export && model.has_spherical_beta()) {
            auto diffuse_model = model.clone();
            diffuse_model.clear_spherical_beta();
            LOG_INFO("Stripped Spherical Beta lobes on export (pure diffuse SH0)");
            return use(diffuse_model);
        }
        return use(model);
    }

    static geosun::splat::Status write_final_splats(const Trainer& trainer,
                                          const geosun::splat::core::param::TrainingParameters& params,
                                          const geosun::splat::core::SplatData& model,
                                          ExportFinalSummary* summary_out,
                                          const std::stop_token& stop_token) {
        const std::filesystem::path out_dir = params.dataset.output_path;
        const std::string stem = params.dataset.output_name.empty()
                                     ? std::format("splat_{}", trainer.get_current_iteration())
                                     : params.dataset.output_stem();

#ifdef GSPLAT_DELIVERY_MODE
        const std::optional<geosun::splat::core::ProvenanceStamp> stamp = std::nullopt;
#else
        std::optional<geosun::splat::core::ProvenanceStamp> stamp = params.include_provenance
                                                              ? geosun::splat::core::make_provenance_stamp()
                                                              : geosun::splat::core::make_minimal_provenance_stamp();
        if (params.include_provenance && stamp) {
            stamp->iteration = trainer.get_current_iteration();
            stamp->strategy = params.optimization.strategy;
        }
#endif

        std::shared_ptr<const geosun::splat::core::SkyboxSHSnapshot> skybox;
        if (params.optimization.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox) {
            skybox = trainer.skybox_snapshot();
        }
        const bool has_non_black_skybox =
            skybox != nullptr && geosun::splat::core::skybox_snapshot_is_non_black(*skybox) && model.size() > 0;

        if (summary_out) {
            summary_out->has_background = false;
            summary_out->completed_iterations = trainer.get_current_iteration();
            summary_out->files.clear();
        }

        std::array<std::array<std::optional<geosun::splat::core::PreparedExportSplat>, 2>, 2> cache;
        bool logged_sog_sb_notice = false;
        std::vector<bool> bg_variants;
        if (params.export_background_variants) {
            bg_variants.push_back(false);
            if (has_non_black_skybox) {
                bg_variants.push_back(true);
            }
        } else {
            bg_variants.push_back(params.optimization.export_background);
        }

        std::string failed;
        for (const auto format : params.export_formats) {
            for (const bool include_bg : bg_variants) {
                if (stop_token.stop_requested()) {
                    return geosun::splat::Status::failure(geosun::splat::make_error(geosun::splat::ErrorInit{
                        .code = geosun::splat::ErrorCode::Cancelled,
                        .domain = geosun::splat::ErrorDomain::IO,
                        .user_message = "Final export cancelled.",
                        .detail = "Export stopped before writing variant",
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    }));
                }
                geosun::splat::core::SplatExportOptions fmt_opts{
                    .include_sb = !params.optimization.sb_strip_on_export,
                    .include_background = include_bg,
                };
                if (format == geosun::splat::core::param::OutputFormat::SOG && fmt_opts.include_sb) {
                    if (model.has_spherical_beta() && !logged_sog_sb_notice) {
                        LOG_INFO("SOG export ignores Spherical Beta lobes (SOG v2 format only stores SH)");
                        logged_sog_sb_notice = true;
                    }
                    fmt_opts.include_sb = false;
                }

                const size_t sb_idx = (fmt_opts.include_sb && model.has_spherical_beta()) ? 1u : 0u;
                const size_t bg_idx = fmt_opts.include_background ? 1u : 0u;
                auto& slot = cache[sb_idx][bg_idx];
                if (!slot) {
                    slot.emplace(geosun::splat::core::prepare_splat_for_export(model, skybox.get(), fmt_opts));
                }
                const auto& prepared = *slot;
                if (params.export_background_variants && include_bg && !prepared.merged_background) {
                    continue;
                }

                const std::string variant_suffix =
                    (params.export_background_variants && include_bg) ? "_with_background" : "";
                const std::filesystem::path path =
                    out_dir / (stem + variant_suffix + final_export_extension(format));
                const std::string file = geosun::splat::core::path_to_utf8(path);
                try {
                    if (const auto result = save_final_splat(prepared.splat, path, format, stamp, params, stop_token); !result) {
                        if (stop_token.stop_requested()) {
                            std::error_code rm_ec;
                            geosun::splat::core::native_fs::remove(path, rm_ec);
                            return geosun::splat::Status::failure(geosun::splat::make_error(geosun::splat::ErrorInit{
                                .code = geosun::splat::ErrorCode::Cancelled,
                                .domain = geosun::splat::ErrorDomain::IO,
                                .user_message = "Final export cancelled.",
                                .detail = result.error().message,
                                .detection = LFS_SOURCE_SITE_CURRENT(),
                            }));
                        }
                        LOG_ERROR("Failed to export final splat to {}: {}", file, result.error().message);
                        failed += failed.empty() ? file : ", " + file;
                        continue;
                    }
                    LOG_INFO("Exported final splat: {} (SH={}, SB={} lobes, background={})",
                             file,
                             prepared.effective_sh_degree,
                             prepared.exported_sb_lobes,
                             prepared.merged_background ? std::format("merged {}", prepared.background_count) : "none");
                    if (summary_out) {
                        if (prepared.merged_background) {
                            summary_out->has_background = true;
                        }
                        summary_out->files.push_back(ExportedSplatFile{
                            .format = format,
                            .with_background = prepared.merged_background,
                            .path = path,
                            .gaussian_count = prepared.splat.size(),
                            .foreground_count = prepared.foreground_count,
                            .background_count = prepared.background_count,
                        });
                    }
                } catch (const std::exception& e) {
                    LOG_ERROR("Failed to export final splat to {}: {}", file, e.what());
                    failed += failed.empty() ? file : ", " + file;
                }
            }
        }
        if (failed.empty()) {
            return {};
        }
        return geosun::splat::Status::failure(geosun::splat::make_error(geosun::splat::ErrorInit{
            .code = geosun::splat::ErrorCode::Internal,
            .domain = geosun::splat::ErrorDomain::IO,
            .user_message = "Final export failed.",
            .detail = std::format("Final export failed for {}", failed),
            .detection = LFS_SOURCE_SITE_CURRENT(),
        }));
    }

    geosun::splat::Status export_final_splats(const Trainer& trainer,
                                    const geosun::splat::core::param::TrainingParameters& params,
                                    ExportFinalSummary* summary_out,
                                    std::stop_token stop_token) {
        if (params.export_formats.empty()) {
            if (summary_out) {
                summary_out->has_background = false;
                summary_out->completed_iterations = trainer.get_current_iteration();
                summary_out->files.clear();
            }
            return {};
        }
        if (stop_token.stop_requested()) {
            return geosun::splat::Status::failure(geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::Cancelled,
                .domain = geosun::splat::ErrorDomain::IO,
                .user_message = "Final export cancelled.",
                .detail = "Export stopped before preparation",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        return with_final_export_model(
            trainer,
            params,
            [&](const geosun::splat::core::SplatData& model) {
                return write_final_splats(trainer, params, model, summary_out, stop_token);
            },
            /*apply_sb_strip=*/false);
    }

    std::expected<CameraSplitCounts, std::string> assign_camera_train_val_splits(
        const geosun::splat::core::param::TrainingParameters& params,
        std::vector<std::shared_ptr<geosun::splat::core::Camera>>& cameras) {
        CameraSplitCounts counts;
        const bool hold_out = params.optimization.holds_out_eval_images();
        if (!hold_out) {
            for (const auto& cam : cameras) {
                cam->set_split(geosun::splat::core::CameraSplit::Train);
            }
            counts.train_count = cameras.size();
            return counts;
        }
        if (!params.dataset.val_list_path.empty()) {
            auto val_set = geosun::splat::core::param::load_val_image_name_set(params.dataset.val_list_path);
            if (!val_set) {
                return std::unexpected(val_set.error());
            }
            for (const auto& cam : cameras) {
                const bool is_val = geosun::splat::core::param::is_image_in_val_list(*val_set, cam->image_name());
                cam->set_split(is_val ? geosun::splat::core::CameraSplit::Eval : geosun::splat::core::CameraSplit::Train);
                if (is_val) {
                    ++counts.val_count;
                } else {
                    ++counts.train_count;
                }
            }
            if (counts.val_count == 0) {
                return std::unexpected(std::format(
                    "--val-list '{}' matched 0 cameras in dataset",
                    geosun::splat::core::path_to_utf8(params.dataset.val_list_path)));
            }
            if (counts.train_count == 0 && params.eval_only_model_path.empty()) {
                return std::unexpected(std::format(
                    "--val-list '{}' matched all cameras; no training cameras remain",
                    geosun::splat::core::path_to_utf8(params.dataset.val_list_path)));
            }
            return counts;
        }
        std::sort(cameras.begin(), cameras.end(), [&](const auto& lhs, const auto& rhs) {
            if (!params.resume_checkpoint && lhs->image_name() != rhs->image_name())
                return lhs->image_name() < rhs->image_name();
            return lhs->uid() < rhs->uid();
        });
        const int test_every = std::max(1, params.dataset.test_every);
        for (size_t i = 0; i < cameras.size(); ++i) {
            const bool is_eval = (i % static_cast<size_t>(test_every)) == 0;
            cameras[i]->set_split(is_eval ? geosun::splat::core::CameraSplit::Eval : geosun::splat::core::CameraSplit::Train);
            if (is_eval) {
                ++counts.val_count;
            } else {
                ++counts.train_count;
            }
        }
        return counts;
    }

    bool training_depth_priors_enabled(const geosun::splat::core::param::OptimizationParameters& opt) {
        return opt.use_depth_loss && opt.depth_loss_weight > 0.0f;
    }

    bool training_normal_priors_enabled(const geosun::splat::core::param::OptimizationParameters& opt) {
        return opt.use_normal_loss && opt.normal_loss_weight > 0.0f;
    }

    geosun::splat::Result<std::vector<std::shared_ptr<geosun::splat::core::Camera>>> prepare_training_prior_maps(
        const geosun::splat::core::param::TrainingParameters& /*params*/,
        const std::span<const std::shared_ptr<geosun::splat::core::Camera>> train,
        const std::span<const std::shared_ptr<geosun::splat::core::Camera>> val,
        const std::span<const std::shared_ptr<geosun::splat::core::Camera>> scene) {
        using Camera = geosun::splat::core::Camera;
        std::vector<std::shared_ptr<Camera>> photographs;
        std::unordered_set<const Camera*> included;
        std::vector<std::pair<Camera*, Camera*>> views;
        size_t training_count = 0;
        const std::array splits{train, val};
        for (size_t i = 0; i < splits.size(); ++i) {
            auto groups = geosun::splat::core::group_camera_views(splits[i], scene);
            if (!groups)
                return std::move(groups).error();
            for (const auto& [photo, drawn] : *groups) {
                if (included.insert(photo.get()).second)
                    photographs.push_back(photo);
                for (const auto& camera : drawn)
                    if (camera != photo)
                        views.emplace_back(camera.get(), photo.get());
            }
            if (i == 0)
                training_count = photographs.size();
        }
        for (const auto& [view, source] : views) {
            view->set_depth_path(source->depth_path());
            view->set_normal_path(source->normal_path());
        }
        photographs.resize(training_count);
        return photographs;
    }

} // namespace geosun::splat::training
