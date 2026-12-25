/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/partition_training.hpp"

#include "app/runtime_context.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/splat_export_prepare.hpp"
#include "io/exporter.hpp"
#include "io/loader.hpp"
#include "training/splat_mesh.hpp"

#include "prepare.h"
#include "splat_merge.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <system_error>
#include <variant>

#ifdef _WIN32
#include <process.h>
#include <share.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace lfs::app {

    namespace {

        std::string part_folder_name(const int index) {
            char name[32];
            std::snprintf(name, sizeof name, "part_%03d", index);
            return name;
        }

        // 中间数据放在输出目录下的临时目录：同一卷上硬链接图像才不额外占盘。
        // 时间戳加进程号，避免两次运行互相覆盖。
        std::string scratch_name() {
            const auto now = std::chrono::system_clock::now().time_since_epoch();
            const auto secs = std::chrono::duration_cast<std::chrono::seconds>(now).count();
#ifdef _WIN32
            const long pid = static_cast<long>(_getpid());
#else
            const long pid = static_cast<long>(::getpid());
#endif
            char name[64];
            std::snprintf(name, sizeof name, "_partition_tmp_%lld_%ld",
                          static_cast<long long>(secs), pid);
            return name;
        }

        bool is_scratch_name(const std::string& name) {
            // 旧版本用的固定目录也算临时数据，一起收掉。
            return name.rfind("_partition_tmp_", 0) == 0 || name == "_partition";
        }

        // 独占锁住临时目录里的 running.lock；进程消失时系统自动释放。
        bool acquire_scratch_lock(const std::filesystem::path& dir, std::shared_ptr<void>& out) {
            const auto path = dir / "running.lock";
#ifdef _WIN32
            std::FILE* handle =
                _fsopen(lfs::core::path_to_utf8(path).c_str(), "w", _SH_DENYRW);
            if (!handle) return false;
            out = std::shared_ptr<void>(handle,
                                        [](void* p) { std::fclose(static_cast<std::FILE*>(p)); });
            return true;
#else
            const int fd = ::open(path.c_str(), O_CREAT | O_RDWR, 0644);
            if (fd < 0) return false;
            if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
                ::close(fd);
                return false;
            }
            out = std::shared_ptr<void>(
                reinterpret_cast<void*>(static_cast<intptr_t>(fd)),
                [](void* p) { ::close(static_cast<int>(reinterpret_cast<intptr_t>(p))); });
            return true;
#endif
        }

        // 打不开说明还有进程持有锁（正在跑）；只有确认空闲的目录才删。
        bool scratch_in_use(const std::filesystem::path& dir) {
            const auto path = dir / "running.lock";
#ifdef _WIN32
            errno = 0;
            std::FILE* handle =
                _fsopen(lfs::core::path_to_utf8(path).c_str(), "r", _SH_DENYRW);
            if (!handle) return errno != ENOENT;
            std::fclose(handle);
            return false;
#else
            const int fd = ::open(path.c_str(), O_RDWR);
            if (fd < 0) return false;
            const bool busy = ::flock(fd, LOCK_EX | LOCK_NB) != 0;
            if (!busy) ::flock(fd, LOCK_UN);
            ::close(fd);
            return busy;
#endif
        }

        // 上次被强杀/崩溃留下的临时目录，下次开始前清掉。
        void remove_stale_scratch(const std::filesystem::path& output) {
            std::error_code ec;
            if (!lfs::core::native_fs::is_directory(output)) return;
            for (std::filesystem::directory_iterator it(output, ec), end; !ec && it != end;
                 it.increment(ec)) {
                std::error_code type_ec;
                if (!it->is_directory(type_ec)) continue;
                const std::filesystem::path dir = it->path();
                const std::string name = lfs::core::path_to_utf8(dir.filename());
                if (!is_scratch_name(name) || scratch_in_use(dir)) continue;
                std::error_code rm;
                lfs::core::native_fs::remove_all(dir, rm);
                if (!rm) LOG_INFO("[partition] removed stale scratch {}", name);
            }
        }

        part::PartitionLog make_log() {
            return [](const std::string& message) { LOG_INFO("[partition] {}", message); };
        }

    } // namespace

    bool extract_mesh_from_merged(const lfs::core::param::TrainingParameters& params,
                                  const std::filesystem::path& merged_ply,
                                  const std::filesystem::path& mesh_ply,
                                  const std::filesystem::path& osgb_dir,
                                  const lfs::core::SplatMeshSettings& settings,
                                  std::string& error) {
        try {
            initialize_training_runtime();
            const lfs::io::LoadOptions options{
                .resize_factor = params.dataset.resize_factor,
                .max_width = params.dataset.max_width,
                .images_folder = params.dataset.images,
            };
            auto loader = lfs::io::Loader::create();
            auto scene = loader->load(params.dataset.data_path, options);
            if (!scene) {
                error = scene.error().format();
                return false;
            }
            auto* loaded = std::get_if<lfs::io::LoadedScene>(&scene->data);
            if (loaded == nullptr || loaded->cameras.empty()) {
                error = "数据集里没有可用的相机位";
                return false;
            }
            std::vector<lfs::core::Camera*> cameras;
            cameras.reserve(loaded->cameras.size());
            for (const auto& camera : loaded->cameras)
                if (camera) cameras.push_back(camera.get());

            auto model = loader->load(merged_ply);
            if (!model) {
                error = model.error().format();
                return false;
            }
            auto* splat = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&model->data);
            if (splat == nullptr || !*splat) {
                error = "无法读取合并模型: " + lfs::core::path_to_utf8(merged_ply);
                return false;
            }

            const lfs::core::ProgressCallback progress = [](float, const std::string&) {
                return true;
            };
            auto mesh = lfs::training::extract_splat_mesh(**splat, cameras, settings, {}, progress,
                                                          nullptr);
            std::error_code ec;
            if (!mesh_ply.parent_path().empty())
                lfs::core::native_fs::create_directories(mesh_ply.parent_path(), ec);
            lfs::training::write_splat_mesh_ply(mesh, mesh_ply);
            LOG_INFO("[partition] mesh: {} vertices, {} faces -> {}", mesh.vertices.size(),
                     mesh.faces.size(), lfs::core::path_to_utf8(mesh_ply));
            if (settings.bake_texture && mesh.tiled && !osgb_dir.empty()) {
                std::error_code oec;
                lfs::core::native_fs::create_directories(osgb_dir, oec);
                lfs::training::write_splat_mesh_osgb(*mesh.tiled, osgb_dir, progress, {});
                LOG_INFO("[partition] mesh: OSGB written to {}",
                         lfs::core::path_to_utf8(osgb_dir));
            }
            return true;
        } catch (const std::exception& e) {
            error = e.what();
            return false;
        }
    }

    bool export_sog_from_merged(const lfs::core::param::TrainingParameters& params,
                                const std::filesystem::path& merged_ply,
                                const std::filesystem::path& sog_path,
                                std::string& error) {
        try {
            initialize_training_runtime();
            auto loader = lfs::io::Loader::create();
            auto model = loader->load(merged_ply);
            if (!model) {
                error = model.error().format();
                return false;
            }
            auto* splat = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&model->data);
            if (splat == nullptr || !*splat) {
                error = "无法读取合并模型: " + lfs::core::path_to_utf8(merged_ply);
                return false;
            }
            const auto prepared =
                lfs::core::prepare_splat_for_export(**splat, nullptr, lfs::core::SplatExportOptions{});
            lfs::io::SogSaveOptions options;
            options.output_path = sog_path;
            options.kmeans_iterations = std::max(1, params.sog_iterations);
            options.use_gpu = true;
            options.progress_callback = [](float, const std::string&) { return true; };
            const auto saved = lfs::io::save_sog(prepared.splat, options);
            if (!saved) {
                error = saved.error().format();
                return false;
            }
            LOG_INFO("[partition] SOG written to {}", lfs::core::path_to_utf8(sog_path));
            return true;
        } catch (const std::exception& e) {
            error = e.what();
            return false;
        }
    }

    PartitionRun::~PartitionRun() = default;

    bool PartitionRun::prepare(const lfs::core::param::TrainingParameters& base,
                               const PartitionRunSettings& settings,
                               std::string& error) {
        parts_.clear();
        dataset_root_ = base.dataset.data_path;
        if (dataset_root_.empty()) {
            error = "请先打开数据集目录";
            return false;
        }

        std::filesystem::path output = base.dataset.output_path;
        if (output.empty()) {
            output = lfs::core::param::default_dataset_output_path(dataset_root_);
        }
        // 中间数据放在数据集目录下的临时目录：与图像同卷，硬链接才不额外占盘。
        // 正常结束、普通失败都会删除；进程被强杀时留到下次开始前清理。
        std::error_code ec;
        if (!settings.keep_work) {
            remove_stale_scratch(dataset_root_);
            remove_stale_scratch(output);
        }
        work_dir_ = dataset_root_ / scratch_name();
        partition_json_ = work_dir_ / "partition.json";
        lfs::core::native_fs::create_directories(work_dir_, ec);
        if (ec) {
            // 数据集目录只读/空间不足时退回输出目录，此时跨卷会退化成复制图像。
            ec.clear();
            work_dir_ = output / scratch_name();
            partition_json_ = work_dir_ / "partition.json";
            lfs::core::native_fs::create_directories(work_dir_, ec);
            if (ec) {
                error = "无法创建分块工作目录: " + lfs::core::path_to_utf8(work_dir_);
                return false;
            }
            LOG_WARN("[partition] dataset directory is not writable; scratch falls back to {}",
                     lfs::core::path_to_utf8(output));
        }
        LOG_INFO("[partition] scratch directory: {}", lfs::core::path_to_utf8(work_dir_));
        (void)acquire_scratch_lock(work_dir_, scratch_lock_);

        // prepare 失败时把临时目录一并删掉；成功后交给 merge/调用方清理。
        struct ScratchGuard {
            std::filesystem::path* dir;
            std::shared_ptr<void>* lock;
            bool keep;
            bool ok = false;
            ~ScratchGuard() {
                if (keep || ok) return;
                if (lock) lock->reset();
                std::error_code rm;
                lfs::core::native_fs::remove_all(*dir, rm);
            }
        } scratch_guard{&work_dir_, &scratch_lock_, settings.keep_work};

        const std::string data_path = lfs::core::path_to_utf8(dataset_root_);
        const std::string images_folder =
            base.dataset.images.empty() ? std::string("images") : base.dataset.images;

        int total_frames = 0;
        try {
            part::PartitionOptions options;
            if (!part::partition_method_from_name(settings.method, options.method)) {
                error = "未知的分区方法: " + settings.method;
                return false;
            }
            if (!part::covisibility_source_from_name(settings.source, options.source)) {
                error = "未知的可见性来源: " + settings.source;
                return false;
            }
            options.parts = settings.parts;
            options.max_images = std::max(1, settings.max_images);
            options.min_images = std::clamp(settings.min_images, 0, options.max_images);
            options.outside_seed_fraction =
                std::clamp(settings.outside_far_fraction, 0.0f, 1.0f);
            options.outside_near_fraction =
                std::clamp(settings.outside_near_fraction, 0.0f, 1.0f);
            options.outside_far_fraction =
                std::clamp(settings.outside_far_fraction, 0.0f, 1.0f);
            options.ring_fraction = settings.ring_fraction;
            options.ring_min_points = settings.ring_min_points;
            // 路线 1：稠密点按“实际看得见它的相机”归属；找不到稠密点云时退回稀疏点标签场。
            options.visibility_min_coverage =
                settings.visibility_ownership ? std::max(1, settings.visibility_min_coverage) : 0;
            options.coverage_ring_fraction =
                std::clamp(settings.coverage_ring_fraction, 0.0f, 4.0f);
            options.sparse_gap_factor = std::max(0.0f, settings.sparse_gap_factor);
            {
                std::error_code dense_ec;
                const std::filesystem::path candidates[] = {
                    dataset_root_ / "sparse" / "0" / "points3D.ply",
                    dataset_root_ / "points3D.ply"};
                for (const auto& path : candidates)
                    if (std::filesystem::is_regular_file(path, dense_ec)) {
                        options.dense_ply = lfs::core::path_to_utf8(path);
                        break;
                    }
            }

            const part::PartitionLog log = make_log();
            part::Dataset dataset = part::read_colmap(data_path, "", images_folder, "masks", true);
            if (dataset.num_cameras == 0) {
                error = "数据集中没有找到 COLMAP 图像";
                return false;
            }
            total_frames = static_cast<int>(dataset.num_cameras);

            const part::Covisibility covisibility = part::build_covisibility(dataset, options, log);
            partition_ = part::partition_scene(dataset, covisibility, options, log);
            if (partition_.num_parts <= 0) {
                error = "分区结果为空";
                return false;
            }
            part::write_partition(partition_, lfs::core::path_to_utf8(partition_json_), data_path);

            part::PrepareOptions prepare_options;
            prepare_options.out_dir = lfs::core::path_to_utf8(work_dir_ / "parts");
            prepare_options.image_dir = images_folder;
            prepare_options.mask_dir = "masks";
            prepare_options.mirror_sidecars = true;
            prepare_options.write_masks = settings.region_masks;
            prepare_options.copy_images = settings.copy_images;
            part::prepare_parts(lfs::core::path_to_utf8(partition_json_), data_path,
                                prepare_options, log);
        } catch (const std::exception& e) {
            error = std::string("分区失败: ") + e.what();
            return false;
        }

        int64_t total_points = 0;
        for (const auto& points : partition_.part_points) {
            total_points += static_cast<int64_t>(points.size());
        }

        // 600 images need 30k iterations (50 per image). A part also never
        // gets less than its proportional share of the full-dataset budget.
        constexpr double kIterationsPerImage = 50.0;
        const size_t base_iterations = base.optimization.iterations;

        for (int k = 0; k < partition_.num_parts; ++k) {
            const std::filesystem::path dataset_dir = work_dir_ / "parts" / part_folder_name(k);
            if (!lfs::core::native_fs::is_directory(dataset_dir / "sparse" / "0", ec)) {
                continue;
            }

            PartitionPartInfo info;
            info.index = k;
            info.dataset = dataset_dir;
            info.output = work_dir_ / "outs" / part_folder_name(k);
            info.ply = info.output / (part_folder_name(k) + ".ply");
            info.frame_count = static_cast<int>(partition_.frames_of(k).size());
            if (k < static_cast<int>(partition_.part_points.size())) {
                info.seed_points =
                    static_cast<int64_t>(partition_.part_points[static_cast<size_t>(k)].size());
            }

            info.iterations = static_cast<int>(std::min<size_t>(base_iterations,
                                                               std::numeric_limits<int>::max()));
            if (info.frame_count > 0) {
                const size_t per_image = static_cast<size_t>(
                    std::llround(kIterationsPerImage * static_cast<double>(info.frame_count)));
                size_t target = per_image;
                if (base_iterations > 0 && total_frames > 0) {
                    const size_t proportional = static_cast<size_t>(
                        std::llround(static_cast<double>(base_iterations) *
                                     static_cast<double>(info.frame_count) /
                                     static_cast<double>(total_frames)));
                    target = std::max(target, proportional);
                }
                info.iterations = static_cast<int>(std::min<size_t>(
                    target, std::numeric_limits<int>::max()));
            }

            info.max_cap = base.optimization.max_cap;
            if (info.max_cap > 0 && total_points > 0 && info.seed_points > 0) {
                const double share =
                    static_cast<double>(info.seed_points) / static_cast<double>(total_points);
                const double budget_scale =
                    std::max(1.0, static_cast<double>(settings.budget_scale));
                info.max_cap = std::max(
                    1000, static_cast<int>(std::llround(
                              static_cast<double>(info.max_cap) * share * budget_scale)));
            }

            lfs::core::native_fs::create_directories(info.output, ec);
            parts_.push_back(std::move(info));
        }

        if (parts_.empty()) {
            error = "没有可用的分块数据集";
            return false;
        }
        LOG_INFO("[partition] prepared {} parts under {}",
                 parts_.size(), lfs::core::path_to_utf8(work_dir_ / "parts"));
        scratch_guard.ok = true;
        return true;
    }

    void PartitionRun::setPartPly(const int index, const std::filesystem::path& ply) {
        for (auto& part : parts_) {
            if (part.index == index) {
                part.ply = ply;
                return;
            }
        }
    }

    void PartitionRun::applyPartParameters(lfs::core::param::TrainingParameters& params,
                                           const PartitionPartInfo& part) const {
        params.dataset.data_path = part.dataset;
        params.dataset.output_path = part.output;
        params.dataset.output_path_explicit = true;
        params.dataset.images = "images";
        // All parts must stay in the dataset's world frame for the merge.
        params.dataset.centralize_dataset = "off";
        // Keep the full dense cloud as the seed: with track filtering the
        // loader would fall back to the part's sparse points instead.
        params.dataset.min_track_length = 0;

        // MRNF derives grow_fraction/shs_lr from max_cap. If the base values
        // were auto-derived for the full-scene cap, recompute them for this
        // part's smaller cap; explicit user values are left untouched.
        const int base_cap = params.optimization.max_cap;
        const auto nearly_equal = [](const float a, const float b) {
            return std::abs(a - b) <= 1e-6f * std::max(1.0f, std::abs(b));
        };
        const float base_auto_grow =
            lfs::core::param::OptimizationParameters::auto_mrnf_grow_fraction(base_cap);
        const float base_auto_shs =
            lfs::core::param::OptimizationParameters::auto_mrnf_shs_lr(base_cap);
        const bool grow_was_auto =
            params.optimization.grow_fraction < 0.0f ||
            nearly_equal(params.optimization.grow_fraction, base_auto_grow);
        const bool shs_was_auto =
            params.optimization.shs_lr < 0.0f ||
            nearly_equal(params.optimization.shs_lr, base_auto_shs);

        params.optimization.max_cap = part.max_cap;
        if (grow_was_auto) {
            params.optimization.grow_fraction =
                lfs::core::param::OptimizationParameters::auto_mrnf_grow_fraction(part.max_cap);
        }
        if (shs_was_auto) {
            params.optimization.shs_lr =
                lfs::core::param::OptimizationParameters::auto_mrnf_shs_lr(part.max_cap);
        }

        // Bake the image-share iteration count into the whole schedule
        // (refinement window, LR/SH steps, eval steps). Keep steps_scaler at 1
        // so config/session code neither reapplies nor undoes the scaling.
        if (part.iterations > 0) {
            const size_t current = params.optimization.iterations;
            if (current > 0 && static_cast<size_t>(part.iterations) != current) {
                params.optimization.scale_steps(
                    static_cast<float>(part.iterations) / static_cast<float>(current));
            }
            params.optimization.steps_scaler = 1.0f;
        }
        // Per-part intermediate saves cost gigabytes and are not the result.
        params.optimization.save_steps.clear();
        // The merge only wants geometry; a skybox shell per part would be
        // duplicated and clipped by the label field.
        params.optimization.export_background = false;
        params.optimization.headless = false;
        params.optimization.config_file.clear();

        params.progress_file.clear();
        params.cancel_event_name.clear();
    }

    bool PartitionRun::merge(const std::filesystem::path& merged_ply,
                             const std::filesystem::path& parts_out_dir,
                             std::string& error,
                             const bool export_parts,
                             const bool delete_raw_parts) {
        if (!partition_.field) {
            error = "分区缺少归属场，无法合并";
            return false;
        }
        if (merged_ply.empty()) {
            error = "合并输出路径为空";
            return false;
        }

        std::vector<std::string> paths(static_cast<size_t>(partition_.num_parts));
        std::vector<std::string> part_outs;
        if (export_parts) {
            part_outs.resize(static_cast<size_t>(partition_.num_parts));
        }

        for (const auto& part : parts_) {
            if (part.index < 0 || part.index >= partition_.num_parts) {
                continue;
            }
            paths[static_cast<size_t>(part.index)] = lfs::core::path_to_utf8(part.ply);
            if (export_parts) {
                part_outs[static_cast<size_t>(part.index)] = lfs::core::path_to_utf8(
                    parts_out_dir / (part_folder_name(part.index) + ".ply"));
            }
        }

        try {
            const part::MergeStats stats = part::merge_partition_splats(
                partition_, paths, lfs::core::path_to_utf8(merged_ply), make_log(), part_outs,
                lfs::core::path_to_utf8(work_dir_ / "merge.body"));
            LOG_INFO("[partition] merged {} splats into {}",
                     stats.total, lfs::core::path_to_utf8(merged_ply));
        } catch (const std::exception& e) {
            error = std::string("合并失败: ") + e.what();
            return false;
        }

        if (export_parts) {
            for (auto& part : parts_) {
                if (part.index < 0 || part.index >= static_cast<int>(part_outs.size())) {
                    continue;
                }
                const std::filesystem::path raw = part.ply;
                const std::filesystem::path filtered =
                    lfs::core::utf8_to_path(part_outs[static_cast<size_t>(part.index)]);
                part.ply = filtered;
                if (delete_raw_parts && raw != filtered) {
                    std::error_code ec;
                    lfs::core::native_fs::remove(raw, ec);
                }
            }
        }
        return true;
    }

    bool PartitionRun::mergeVariant(const std::vector<std::filesystem::path>& part_plys,
                                    const std::filesystem::path& merged_ply,
                                    std::string& error) {
        if (!partition_.field) {
            error = "分区缺少归属场，无法合并";
            return false;
        }
        if (merged_ply.empty()) {
            error = "合并输出路径为空";
            return false;
        }

        std::vector<std::string> paths(static_cast<size_t>(partition_.num_parts));
        for (const auto& part : parts_) {
            if (part.index < 0 || part.index >= partition_.num_parts) {
                continue;
            }
            if (static_cast<size_t>(part.index) < part_plys.size()) {
                paths[static_cast<size_t>(part.index)] =
                    lfs::core::path_to_utf8(part_plys[static_cast<size_t>(part.index)]);
            }
        }

        try {
            // 每块的天空壳都在同一个世界里，按区域归属切分后就只有一份，
            // 不会因为块数而重复叠加。
            const part::MergeStats stats = part::merge_partition_splats(
                partition_, paths, lfs::core::path_to_utf8(merged_ply), make_log(), {},
                lfs::core::path_to_utf8(work_dir_ / "merge.body"));
            LOG_INFO("[partition] merged {} background splats into {}", stats.total,
                     lfs::core::path_to_utf8(merged_ply));
        } catch (const std::exception& e) {
            error = std::string("背景合并失败: ") + e.what();
            return false;
        }
        return true;
    }

} // namespace lfs::app
