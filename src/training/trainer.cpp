/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "trainer_step_internal.hpp"
#include "core/cuda_device.hpp"
#if defined(__linux__)
#include <sys/resource.h>
#endif
#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace geosun::splat::training {

    using namespace trainer_detail;
    geosun::splat::core::PhotoExif read_photograph_exif(const geosun::splat::core::Camera& camera,
                                              const std::filesystem::path& data_path) {
        const auto name = camera.is_undistort_prepared() && geosun::splat::core::is_view(camera.undistort_params())
                              ? geosun::splat::core::photograph_image_name(camera.image_name())
                              : camera.image_name();
        return geosun::splat::core::photo_exif_for_training_image(
            camera.image_path(), data_path, geosun::splat::core::utf8_to_path(name));
    }

    std::vector<geosun::splat::core::PhotoExif> read_photograph_exif(
        const std::span<const std::shared_ptr<geosun::splat::core::Camera>> cameras,
        const std::filesystem::path& data_path) {
        std::vector<geosun::splat::core::PhotoExif> exif(cameras.size());
        if (cameras.empty())
            return exif;
        std::atomic<size_t> next = 0;
        const auto read = [&] {
            for (size_t i = next++; i < cameras.size(); i = next++)
                exif[i] = read_photograph_exif(*cameras[i], data_path);
        };
        {
            const size_t helpers =
                std::min<size_t>(std::max(1u, std::thread::hardware_concurrency()), cameras.size()) - 1;
            std::vector<std::jthread> threads;
            threads.reserve(helpers);
            for (size_t t = 0; t < helpers; ++t)
                threads.emplace_back(read);
            read();
        }
        return exif;
    }

    std::optional<std::chrono::local_days> capture_day(const geosun::splat::core::PhotoExif& exif) {
        if (!exif.capture_time)
            return std::nullopt;
        return std::chrono::floor<std::chrono::days>(*exif.capture_time);
    }

    std::string format_capture_day(const std::chrono::local_days day) {
        const std::chrono::year_month_day date{std::chrono::sys_days{day.time_since_epoch()}};
        return std::format("{:04}-{:02}-{:02}", static_cast<int>(date.year()),
                           static_cast<unsigned>(date.month()), static_cast<unsigned>(date.day()));
    }

    geosun::splat::Status expand_camera_views(const geosun::splat::core::Scene& scene,
                                    std::vector<std::shared_ptr<geosun::splat::core::Camera>>& cameras,
                                    std::unordered_map<int, int>* legacy_uids) {
        using geosun::splat::core::Camera;
        using geosun::splat::core::kPanoramaViewCount;
        auto photographs = scene.getAllCameras();
        int64_t first = 0;
        for (const auto& camera : photographs)
            first = std::max(first, int64_t{camera->uid()} + 1);
        // Every scene photograph that is split, trained or not, takes a block of exactly its view count after the
        // largest scene uid, in ascending uid order: the ids depend on the scene alone, so a resumed run rebuilds them.
        std::ranges::sort(photographs, {}, [](const auto& camera) { return camera->uid(); });
        std::unordered_map<const Camera*, std::pair<int64_t, std::vector<geosun::splat::core::PinholeView>>> blocks;
        int64_t next = first;
        for (const auto& camera : photographs) {
            const auto model = camera->camera_model_type();
            float lens_limit = 0;
            if (model == core::CameraModelType::FISHEYE || model == core::CameraModelType::THIN_PRISM_FISHEYE)
                lens_limit = preprocessing::lens_max_angle(preprocessing::make_lens_camera(*camera));
            auto plan = plan_camera_views(*camera, lens_limit);
            if (plan.empty())
                continue;
            if (camera->uid() < 0 || next + static_cast<int64_t>(plan.size()) - 1 > std::numeric_limits<int>::max())
                return geosun::splat::Status::failure(geosun::splat::make_error({.code = geosun::splat::ErrorCode::BoundsViolation,
                                                             .domain = geosun::splat::ErrorDomain::Training,
                                                             .user_message = "View camera UIDs exceed the supported range.",
                                                             .detection = LFS_SOURCE_SITE_CURRENT()}));
            const auto count = static_cast<int64_t>(plan.size());
            blocks.emplace(camera.get(), std::pair{next, std::move(plan)});
            next += count;
        }
        std::vector<std::shared_ptr<Camera>> expanded;
        expanded.reserve(cameras.size());
        size_t sources = 0, faces = 0;
        int min_size = std::numeric_limits<int>::max(), max_size = 0;
        for (const auto& camera : cameras) {
            const auto block = blocks.find(camera.get());
            if (block == blocks.end()) {
                expanded.push_back(camera);
                continue;
            }
            const auto& [uid, plan] = block->second;
            const auto views = make_camera_views(*camera, plan, static_cast<int>(uid));
            if (legacy_uids) {
                // The ids checkpoints of earlier versions index the per-camera state of these views by.
                const int64_t legacy = first + int64_t{kPanoramaViewCount} * camera->uid();
                for (const auto& view : views)
                    if (const int64_t id = legacy + (view->uid() - uid);
                        id != view->uid() && id <= std::numeric_limits<int>::max())
                        legacy_uids->emplace(view->uid(), static_cast<int>(id));
            }
            expanded.insert(expanded.end(), views.begin(), views.end());
            for (const auto& view : views) {
                min_size = std::min({min_size, view->camera_width(), view->camera_height()});
                max_size = std::max({max_size, view->camera_width(), view->camera_height()});
            }
            ++sources;
            faces += views.size();
        }
        if (sources) {
            cameras = std::move(expanded);
            const auto size = min_size == max_size ? std::to_string(min_size) : std::format("{}-{}", min_size, max_size);
            LOG_INFO("Split {} photographs into {} pinhole views (face size {} px)", sources, faces, size);
        }
        return {};
    }

    namespace {
        [[nodiscard]] float camera_derived_frame_scale(
            const std::vector<std::shared_ptr<geosun::splat::core::Camera>>& cameras) {
            std::vector<geosun::splat::core::CameraPoseForScale> poses;
            poses.reserve(cameras.size());
            for (const auto& camera : cameras) {
                if (!camera)
                    continue;
                auto position = camera->cam_position().cpu().contiguous();
                auto rotation = camera->R().cpu().contiguous();
                poses.push_back({.center = {position.ptr<float>()[0], position.ptr<float>()[1],
                                            position.ptr<float>()[2]},
                                 .up = geosun::splat::core::camera_up_from_cv_rotation(rotation.ptr<float>())});
            }
            return static_cast<float>(geosun::splat::core::camera_frame_scale(poses));
        }

        // Datasets with at most this share of non-JPEG images take the JPEG hot path.
        constexpr float NON_JPEG_THRESHOLD = 0.1f;
        constexpr size_t JPEG_HOT_DECODER_POOL_SIZE = 1;
        // Compact 8-bit JPEG datasets decode fast enough on CPU threads without
        // holding a GPU nvJPEG decoder context and ring buffers.
        // Keep GPU decode for high-res (>2.5 MP), 16-bit, or sidecar-cached datasets.
        constexpr size_t GPU_JPEG_DECODE_MIN_PIXELS = 2'500'000;

        [[nodiscard]] bool dataset_wants_gpu_jpeg_decode(
            const std::vector<std::shared_ptr<geosun::splat::core::Camera>>& cameras,
            const bool use_16bit_color,
            const bool uses_sidecars) {
            if (use_16bit_color || uses_sidecars || cameras.empty()) {
                return true;
            }
            size_t max_pixels = 0;
            for (const auto& cam : cameras) {
                if (!cam) {
                    continue;
                }
                const int w = cam->image_width() > 0 ? cam->image_width() : cam->camera_width();
                const int h = cam->image_height() > 0 ? cam->image_height() : cam->camera_height();
                if (w > 0 && h > 0) {
                    max_pixels = std::max(
                        max_pixels,
                        geosun::splat::core::saturating_multiply(static_cast<size_t>(w), static_cast<size_t>(h)));
                }
            }
            return max_pixels == 0 || max_pixels > GPU_JPEG_DECODE_MIN_PIXELS;
        }

        [[nodiscard]] std::optional<std::string_view> first_non_finite_parameter(
            const geosun::splat::core::SplatData& model) {
            const std::array<std::pair<std::string_view, const geosun::splat::core::Tensor*>, 7> parameters{{
                {"means", &model.means()},
                {"scaling", &model.scaling_raw()},
                {"rotation", &model.rotation_raw()},
                {"opacity", &model.opacity_raw()},
                {"sh0", &model.sh0()},
                {"shN", &model.shN()},
                {"sb_params", &model.sb_params_raw()},
            }};
            for (const auto& [name, tensor] : parameters) {
                if (tensor->is_valid() && tensor->numel() > 0 &&
                    tensor->dtype() == geosun::splat::core::DataType::Float32 &&
                    (tensor->has_nan() || tensor->has_inf())) {
                    return name;
                }
            }
            return std::nullopt;
        }

        struct NormalPriorConvention {
            bool usable = false;
            bool srgb = false;
            bool flip_yz = false;
            bool world_space = false;
            std::array<float, 9> world_rotation{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
            float score = -1.0f;
            std::string description = "unresolved";
        };

        struct NormalPriorDecodedView {
            std::vector<std::array<float, 3>> normals;
            std::vector<std::array<float, 3>> rays;
            std::array<float, 9> w2c{};
        };

        [[nodiscard]] std::array<float, 9> camera_w2c_rotation_array(const geosun::splat::core::Camera& cam) {
            std::array<float, 9> result{};
            auto R_cpu = cam.R().cpu().contiguous();
            auto R_acc = R_cpu.accessor<float, 2>();
            for (size_t row = 0; row < 3; ++row) {
                for (size_t col = 0; col < 3; ++col) {
                    result[row * 3 + col] = R_acc(row, col);
                }
            }
            return result;
        }

        [[nodiscard]] std::array<float, 3> apply_rotation(
            const std::array<float, 9>& m, const std::array<float, 3>& v) {
            return {m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
                    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
                    m[6] * v[0] + m[7] * v[1] + m[8] * v[2]};
        }

        // The 24 proper signed-permutation rotations: every axis-convention
        // difference between a renderer world frame and the reconstruction
        // world frame (e.g. Blender z-up vs COLMAP y-down) is one of these.
        [[nodiscard]] std::vector<std::array<float, 9>> proper_signed_permutations() {
            constexpr int kPermutations[6][3] = {
                {0, 1, 2},
                {0, 2, 1},
                {1, 0, 2},
                {1, 2, 0},
                {2, 0, 1},
                {2, 1, 0}};
            constexpr int kPermutationSign[6] = {1, -1, -1, 1, 1, -1};
            std::vector<std::array<float, 9>> rotations;
            rotations.reserve(24);
            for (int p = 0; p < 6; ++p) {
                for (int sign_bits = 0; sign_bits < 8; ++sign_bits) {
                    const int signs[3] = {
                        (sign_bits & 1) ? -1 : 1,
                        (sign_bits & 2) ? -1 : 1,
                        (sign_bits & 4) ? -1 : 1};
                    if (kPermutationSign[p] * signs[0] * signs[1] * signs[2] != 1) {
                        continue;
                    }
                    std::array<float, 9> m{};
                    for (int row = 0; row < 3; ++row) {
                        m[row * 3 + kPermutations[p][row]] = static_cast<float>(signs[row]);
                    }
                    rotations.push_back(m);
                }
            }
            return rotations;
        }

        [[nodiscard]] std::string describe_axis_rotation(const std::array<float, 9>& m) {
            constexpr char kAxes[3] = {'x', 'y', 'z'};
            std::string out = "[";
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 3; ++col) {
                    const float v = m[row * 3 + col];
                    if (v != 0.0f) {
                        if (v < 0.0f) {
                            out += '-';
                        }
                        out += kAxes[col];
                    }
                }
                out += (row < 2) ? ", " : "]";
            }
            return out;
        }

        [[nodiscard]] float score_normal_prior_frame(
            const std::vector<NormalPriorDecodedView>& views,
            const bool flip_yz,
            const std::array<float, 9>* world_rotation) {
            size_t total = 0;
            size_t facing = 0;
            for (const auto& view : views) {
                for (size_t i = 0; i < view.normals.size(); ++i) {
                    std::array<float, 3> n = view.normals[i];
                    if (flip_yz) {
                        n[1] = -n[1];
                        n[2] = -n[2];
                    }
                    if (world_rotation) {
                        n = apply_rotation(view.w2c, apply_rotation(*world_rotation, n));
                    }
                    const auto& ray = view.rays[i];
                    ++total;
                    if (n[0] * ray[0] + n[1] * ray[1] + n[2] * ray[2] < 0.0f) {
                        ++facing;
                    }
                }
            }
            return total > 0 ? static_cast<float>(facing) / static_cast<float>(total) : -1.0f;
        }

        [[nodiscard]] NormalPriorConvention resolve_normal_prior_convention(
            const std::vector<const geosun::splat::core::Camera*>& cameras,
            const geosun::splat::core::param::NormalLossSpace forced_space) {
            constexpr size_t kProbeViews = 16;
            constexpr size_t kProbeSamplesPerView = 4096;
            constexpr float kMinValidNormSq = 0.25f;
            constexpr float kMaxUnitNormDeviation = 0.3f;
            constexpr float kMinAcceptScore = 0.9f;

            NormalPriorConvention result;

            std::vector<float> deviation_linear;
            std::vector<float> deviation_srgb;
            struct RawView {
                std::vector<geosun::splat::core::NormalPriorSample> samples;
                const geosun::splat::core::Camera* cam = nullptr;
            };

            // The probe reads decode full-resolution PNGs (~tens of ms each) and
            // are independent, so fan them out; the serial version dominated
            // training startup on large scenes.
            std::vector<const geosun::splat::core::Camera*> probe_cams;
            const size_t stride = std::max<size_t>(1, cameras.size() / kProbeViews);
            for (size_t i = 0; i < cameras.size() && probe_cams.size() < kProbeViews; i += stride) {
                const auto* cam = cameras[i];
                if (cam->camera_width() <= 0 || cam->camera_height() <= 0 ||
                    (cam->camera_model_type() != core::CameraModelType::EQUIRECTANGULAR &&
                     (cam->focal_x() <= 0.0f || cam->focal_y() <= 0.0f))) {
                    continue;
                }
                probe_cams.push_back(cam);
            }

            std::vector<std::future<std::vector<geosun::splat::core::NormalPriorSample>>> probe_futures;
            probe_futures.reserve(probe_cams.size());
            for (const auto* cam : probe_cams) {
                probe_futures.push_back(std::async(std::launch::async, [cam] {
                    return geosun::splat::core::sample_normal_prior_pixels(cam->normal_path(), kProbeSamplesPerView);
                }));
            }

            std::vector<RawView> raw_views;
            raw_views.reserve(probe_cams.size());
            for (size_t idx = 0; idx < probe_cams.size(); ++idx) {
                auto samples = probe_futures[idx].get();
                // All-zero samples are the "no normal" fill (GeosunPre), as in the training decode;
                // left in, they decode to (-1,-1,-1) and fail the unit-norm probe.
                std::erase_if(samples, [](const geosun::splat::core::NormalPriorSample& s) {
                    return s.r == 0.0f && s.g == 0.0f && s.b == 0.0f;
                });
                if (samples.empty()) {
                    continue;
                }
                for (const auto& s : samples) {
                    const float lx = s.r * 2.0f - 1.0f;
                    const float ly = s.g * 2.0f - 1.0f;
                    const float lz = s.b * 2.0f - 1.0f;
                    const float sx = geosun::splat::core::srgb_encoding_to_linear(s.r) * 2.0f - 1.0f;
                    const float sy = geosun::splat::core::srgb_encoding_to_linear(s.g) * 2.0f - 1.0f;
                    const float sz = geosun::splat::core::srgb_encoding_to_linear(s.b) * 2.0f - 1.0f;
                    const float norm_lin_sq = lx * lx + ly * ly + lz * lz;
                    const float norm_srgb_sq = sx * sx + sy * sy + sz * sz;
                    if (norm_lin_sq >= kMinValidNormSq) {
                        deviation_linear.push_back(std::abs(std::sqrt(norm_lin_sq) - 1.0f));
                    }
                    if (norm_srgb_sq >= kMinValidNormSq) {
                        deviation_srgb.push_back(std::abs(std::sqrt(norm_srgb_sq) - 1.0f));
                    }
                }
                raw_views.push_back(RawView{std::move(samples), probe_cams[idx]});
            }
            if (raw_views.empty() || (deviation_linear.empty() && deviation_srgb.empty())) {
                result.description = "no probeable normal maps";
                return result;
            }

            const auto median_of = [](std::vector<float>& values) {
                if (values.empty()) {
                    return std::numeric_limits<float>::infinity();
                }
                const size_t mid = values.size() / 2;
                std::nth_element(values.begin(), values.begin() + mid, values.end());
                return values[mid];
            };
            const float median_linear = median_of(deviation_linear);
            const float median_srgb = median_of(deviation_srgb);
            result.srgb = median_srgb < median_linear;
            const float best_deviation = result.srgb ? median_srgb : median_linear;
            if (best_deviation > kMaxUnitNormDeviation) {
                result.description = "pixels are not unit normals under linear or sRGB decoding";
                return result;
            }

            std::vector<NormalPriorDecodedView> views;
            views.reserve(raw_views.size());
            for (const auto& raw : raw_views) {
                NormalPriorDecodedView view;
                view.w2c = camera_w2c_rotation_array(*raw.cam);
                const auto lens = preprocessing::make_lens_camera(*raw.cam);
                view.normals.reserve(raw.samples.size());
                view.rays.reserve(raw.samples.size());
                std::vector<float> lens_rays;
                if (raw.cam->camera_model_type() != core::CameraModelType::PINHOLE) {
                    std::vector<float> xy;
                    xy.reserve(2 * raw.samples.size());
                    for (const auto& s : raw.samples)
                        xy.insert(xy.end(), {s.u * lens.width, s.v * lens.height});
                    const auto pixels = core::Tensor::from_vector(xy, {raw.samples.size(), 2}, core::Device::CUDA);
                    auto rays = core::Tensor::empty({raw.samples.size(), 3}, core::Device::CUDA);
                    preprocessing::lens_rays_at(lens, pixels.ptr<float>(), raw.samples.size(), rays.ptr<float>(), rays.stream());
                    lens_rays = rays.to_vector();
                }
                for (size_t i = 0; i < raw.samples.size(); ++i) {
                    if (!lens_rays.empty() && !std::isfinite(lens_rays[3 * i]))
                        continue;
                    const auto& s = raw.samples[i];
                    std::array<float, 3> n;
                    if (result.srgb) {
                        n = {geosun::splat::core::srgb_encoding_to_linear(s.r) * 2.0f - 1.0f,
                             geosun::splat::core::srgb_encoding_to_linear(s.g) * 2.0f - 1.0f,
                             geosun::splat::core::srgb_encoding_to_linear(s.b) * 2.0f - 1.0f};
                    } else {
                        n = {s.r * 2.0f - 1.0f, s.g * 2.0f - 1.0f, s.b * 2.0f - 1.0f};
                    }
                    if (n[0] * n[0] + n[1] * n[1] + n[2] * n[2] < kMinValidNormSq) {
                        continue;
                    }
                    view.normals.push_back(n);
                    if (!lens_rays.empty()) {
                        view.rays.push_back({lens_rays[3 * i], lens_rays[3 * i + 1], lens_rays[3 * i + 2]});
                    } else {
                        view.rays.push_back({(s.u * lens.width - lens.cx) / lens.fx, (s.v * lens.height - lens.cy) / lens.fy, 1.0f});
                    }
                }
                if (!view.normals.empty()) {
                    views.push_back(std::move(view));
                }
            }
            if (views.empty()) {
                result.description = "no valid normal samples";
                return result;
            }

            struct Hypothesis {
                bool flip_yz = false;
                bool world_space = false;
                std::array<float, 9> world_rotation{};
                std::string description;
            };
            std::vector<Hypothesis> hypotheses;
            if (forced_space == geosun::splat::core::param::NormalLossSpace::Auto ||
                forced_space == geosun::splat::core::param::NormalLossSpace::CameraOpenCV) {
                hypotheses.push_back({false, false, {}, "camera-space OpenCV"});
            }
            if (forced_space == geosun::splat::core::param::NormalLossSpace::Auto ||
                forced_space == geosun::splat::core::param::NormalLossSpace::CameraOpenGL) {
                hypotheses.push_back({true, false, {}, "camera-space OpenGL"});
            }
            if (forced_space == geosun::splat::core::param::NormalLossSpace::Auto ||
                forced_space == geosun::splat::core::param::NormalLossSpace::World) {
                for (const auto& rotation : proper_signed_permutations()) {
                    hypotheses.push_back({false, true, rotation,
                                          "world-space, n_world = " + describe_axis_rotation(rotation) + " of prior"});
                }
            }

            const Hypothesis* best = nullptr;
            for (const auto& hypothesis : hypotheses) {
                const float score = score_normal_prior_frame(
                    views, hypothesis.flip_yz,
                    hypothesis.world_space ? &hypothesis.world_rotation : nullptr);
                if (score > result.score) {
                    result.score = score;
                    best = &hypothesis;
                }
            }
            if (best == nullptr) {
                result.description = "no frame hypothesis evaluated";
                return result;
            }

            result.flip_yz = best->flip_yz;
            result.world_space = best->world_space;
            if (best->world_space) {
                result.world_rotation = best->world_rotation;
            }
            result.description = best->description;
            const bool forced = forced_space != geosun::splat::core::param::NormalLossSpace::Auto;
            result.usable = forced || result.score >= kMinAcceptScore;
            return result;
        }

        [[nodiscard]] const char* depth_prior_name(const kernels::DepthPriorType prior) {
            switch (prior) {
            case kernels::DepthPriorType::Disparity:
                return "ssi-disparity";
            case kernels::DepthPriorType::Depth:
                return "ssi-depth";
            case kernels::DepthPriorType::Auto:
            default:
                return "ssi";
            }
        }

        [[nodiscard]] const kernels::DepthAnchorCandidate* depth_anchor_candidate_for_prior(
            const kernels::DepthAnchor& anchor,
            const kernels::DepthPriorType prior) {
            switch (prior) {
            case kernels::DepthPriorType::Disparity:
                return &anchor.disparity;
            case kernels::DepthPriorType::Depth:
                return &anchor.depth;
            case kernels::DepthPriorType::Auto:
            default:
                return nullptr;
            }
        }

        void select_depth_anchor_candidate(
            kernels::DepthAnchor& anchor,
            const kernels::DepthPriorType prior,
            const kernels::DepthAnchorCandidate& candidate) {
            anchor.valid = candidate.valid;
            anchor.model = prior == kernels::DepthPriorType::Depth ? 1 : 0;
            anchor.scale = candidate.scale;
            anchor.shift = candidate.shift;
            anchor.corr = candidate.corr;
            anchor.samples = candidate.samples;
        }

        struct DepthAnchorCandidateStats {
            size_t count = 0;
            double abs_corr_sum = 0.0;

            void add(const kernels::DepthAnchorCandidate& candidate) {
                if (!candidate.valid) {
                    return;
                }
                ++count;
                abs_corr_sum += std::fabs(candidate.corr);
            }

            [[nodiscard]] double mean_abs_corr() const {
                return count > 0 ? abs_corr_sum / static_cast<double>(count) : 0.0;
            }
        };

        void probeMissingPriorSizes(
            const std::shared_ptr<CameraDataset>& dataset,
            const PipelinedAuxiliaryImageConfig& aux_config) {
            if (!dataset || (!aux_config.load_depths && !aux_config.load_normals)) {
                return;
            }
            for (const auto& cam : dataset->get_cameras()) {
                if (!cam) {
                    continue;
                }
                auto depth_size = cam->depth_prior_size();
                auto normal_size = cam->normal_prior_size();
                const bool need_depth =
                    aux_config.load_depths && cam->has_depth() &&
                    (depth_size.width <= 0 || depth_size.height <= 0);
                const bool need_normal =
                    aux_config.load_normals && cam->has_normal() &&
                    (normal_size.width <= 0 || normal_size.height <= 0);
                if (!need_depth && !need_normal) {
                    continue;
                }
                bool updated = false;
                if (need_depth) {
                    try {
                        const auto [w, h, c] = geosun::splat::core::get_image_info(cam->depth_path());
                        (void)c;
                        if (w > 0 && h > 0) {
                            depth_size = {w, h};
                            updated = true;
                        }
                    } catch (const std::exception& e) {
                        LOG_DEBUG("Could not probe depth prior '{}': {}",
                                  geosun::splat::core::path_to_utf8(cam->depth_path()), e.what());
                    }
                }
                if (need_normal) {
                    try {
                        const auto [w, h, c] = geosun::splat::core::get_image_info(cam->normal_path());
                        (void)c;
                        if (w > 0 && h > 0) {
                            normal_size = {w, h};
                            updated = true;
                        }
                    } catch (const std::exception& e) {
                        LOG_DEBUG("Could not probe normal prior '{}': {}",
                                  geosun::splat::core::path_to_utf8(cam->normal_path()), e.what());
                    }
                }
                if (updated) {
                    cam->set_prior_sizes(depth_size, normal_size);
                }
            }
        }

        struct PipelineMemoryEstimate {
            size_t max_slot_bytes = 0;
        };

        [[nodiscard]] PipelineMemoryEstimate estimatePipelineMemory(
            const std::shared_ptr<CameraDataset>& dataset,
            const geosun::splat::io::PipelinedLoaderConfig& config,
            const PipelinedAuxiliaryImageConfig& aux_config) {
            PipelineMemoryEstimate estimate;
            if (!dataset) {
                return estimate;
            }

            for (const auto& cam : dataset->get_cameras()) {
                if (!cam) {
                    continue;
                }
                // Size slots at the decoded training resolution, as the loader's requests do;
                // before the first request a camera still reports its source resolution.
                const int max_width = dataset->get_max_width();
                if (!cam->image_size_loaded() ||
                    (max_width > 0 && (cam->image_height() > max_width || cam->image_width() > max_width))) {
                    cam->load_image_size(dataset->get_resize_factor(), max_width);
                }

                const size_t width = static_cast<size_t>(std::max(cam->image_width(), 0));
                const size_t height = static_cast<size_t>(std::max(cam->image_height(), 0));
                if (width == 0 || height == 0) {
                    continue;
                }

                // One in-flight cold request can hold the decoded output beside its
                // upload staging. Sixteen-bit sources become float32 RGB (12 B/px)
                // while retaining a uint16 RGB staging image (6 B/px). Eight-bit
                // requests retain uint8 RGB output and staging (3 B/px each).
                size_t bytes_per_pixel = config.use_16bit_color ? size_t{18} : size_t{6};
                const bool loads_mask =
                    (aux_config.load_masks && cam->has_mask()) ||
                    (aux_config.use_alpha_as_mask && cam->has_alpha());
                if (loads_mask) {
                    bytes_per_pixel = geosun::splat::core::saturating_add(bytes_per_pixel, sizeof(float));
                }
                const size_t pixels = geosun::splat::core::saturating_multiply(width, height);
                size_t slot_bytes = geosun::splat::core::saturating_multiply(pixels, bytes_per_pixel);
                if (aux_config.load_depths && cam->has_depth()) {
                    slot_bytes = geosun::splat::core::saturating_add(
                        slot_bytes, geosun::splat::core::saturating_multiply(pipelined_prior_pixels(*cam, cam->depth_prior_size()),
                                                                   sizeof(float)));
                }
                if (aux_config.load_normals && cam->has_normal()) {
                    // Cached normal decode retains float HWC input beside float CHW output.
                    slot_bytes = geosun::splat::core::saturating_add(
                        slot_bytes, geosun::splat::core::saturating_multiply(pipelined_prior_pixels(*cam, cam->normal_prior_size()),
                                                                   size_t{6} * sizeof(float)));
                }

                estimate.max_slot_bytes = std::max(estimate.max_slot_bytes, slot_bytes);
            }

            return estimate;
        }

        [[nodiscard]] geosun::splat::io::PipelinedLoaderConfig tunePipelinedLoaderConfig(
            geosun::splat::io::PipelinedLoaderConfig config,
            const std::shared_ptr<CameraDataset>& dataset,
            const PipelinedAuxiliaryImageConfig& aux_config,
            const bool uses_sidecars,
            const size_t estimated_remaining_model_bytes = 0) {
            const auto estimate = estimatePipelineMemory(dataset, config, aux_config);
            if (estimate.max_slot_bytes == 0) {
                config.decoder_pool_size = std::min(config.decoder_pool_size, config.jpeg_batch_size);
                return config;
            }

            size_t free_bytes = 0;
            size_t total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess || free_bytes == 0 || total_bytes == 0) {
                config.decoder_pool_size = std::min(config.decoder_pool_size, config.jpeg_batch_size);
                return config;
            }

            constexpr size_t JPEG_HOT_OUTPUT_QUEUE_SIZE = 4;
            const float non_jpeg_ratio = dataset ? dataset->get_non_jpeg_ratio() : 0.0f;
            if (!uses_sidecars && non_jpeg_ratio <= NON_JPEG_THRESHOLD) {
                if (config.output_queue_size > JPEG_HOT_OUTPUT_QUEUE_SIZE) {
                    config.output_queue_size = JPEG_HOT_OUTPUT_QUEUE_SIZE;
                }
                if (config.decoder_pool_size > JPEG_HOT_DECODER_POOL_SIZE) {
                    config.decoder_pool_size = JPEG_HOT_DECODER_POOL_SIZE;
                }
            }

            constexpr size_t kSafetyReserveBytes = 2ULL << 30;
            const size_t reserved_for_training =
                geosun::splat::core::saturating_add(estimated_remaining_model_bytes, kSafetyReserveBytes);
            const size_t post_model_free =
                (free_bytes > reserved_for_training) ? (free_bytes - reserved_for_training) : 0;

            constexpr size_t MIN_PIPELINE_BUDGET_BYTES = 64ULL * 1024 * 1024;
            constexpr size_t MAX_PIPELINE_BUDGET_BYTES = 1024ULL * 1024 * 1024;
            const size_t target_pipeline_budget = std::max<size_t>(
                1,
                std::min(
                    free_bytes / 4,
                    std::clamp(post_model_free / 16, MIN_PIPELINE_BUDGET_BYTES, MAX_PIPELINE_BUDGET_BYTES)));

            const size_t max_ring_prefetch =
                (geosun::splat::io::DECODE_FRAME_RING_CAPACITY > 2) ? (geosun::splat::io::DECODE_FRAME_RING_CAPACITY - 2) : 1;
            config.prefetch_count = std::clamp<size_t>(config.prefetch_count, 1, max_ring_prefetch);
            const size_t recommended_prefetch = std::min(
                config.prefetch_count,
                std::max<size_t>(1, target_pipeline_budget / estimate.max_slot_bytes));

            if (recommended_prefetch < config.prefetch_count) {
                LOG_INFO(
                    "Reducing image pipeline depth {} -> {} (largest slot {:.1f} MB, free VRAM {:.1f} GB)",
                    config.prefetch_count,
                    recommended_prefetch,
                    estimate.max_slot_bytes / (1024.0 * 1024.0),
                    free_bytes / (1024.0 * 1024.0 * 1024.0));
                config.prefetch_count = recommended_prefetch;
            }

            config.jpeg_batch_size = std::min(
                config.jpeg_batch_size,
                std::max<size_t>(1, config.prefetch_count));
            config.output_queue_size = std::min(
                config.output_queue_size,
                std::max<size_t>(1, config.prefetch_count / 2));
            config.decoder_pool_size = std::min(
                std::max<size_t>(1, config.decoder_pool_size),
                std::max<size_t>(1, config.jpeg_batch_size));
            config.decode_frame_ring_capacity = std::clamp<size_t>(
                config.prefetch_count + 2,
                4,
                geosun::splat::io::DECODE_FRAME_RING_CAPACITY);

            return config;
        }

    } // namespace

    void Trainer::release_training_transient_state_at_boundary() {
        // These tensors are recreated lazily by train_step. Keep the model,
        // optimizer, evaluator, and source background image for resume.
        random_bg_buffer_ = {};
        sat_mask_buffer_ = {};
        camera_mean_luma_.clear();
        skybox_bg_buffer_ = {};
        legacy_solid_mask_ = {};
        eval_skybox_bg_buffer_ = {};
        skybox_black_bg_ = {};
        clearBackgroundImageCache();
        pipelined_mask_ = {};
        pipelined_depth_ = {};
        pipelined_normal_ = {};
        pipelined_prior_target_width_ = 0;
        pipelined_prior_target_height_ = 0;
        pipelined_depth_own_size_ = false;
        pipelined_normal_own_size_ = false;

        photometric_loss_ = {};
        loss_accumulator_ = {};
        fused_scale_reg_loss_ = {};
        fused_erank_reg_loss_ = {};
        fused_dc_reg_loss_ = {};
        fused_opacity_reg_loss_ = {};
        color_variance_loss_ = {};
        cropbox_view_reject_ = {};
        cropbox_score_reject_ = {};
        cropbox_roi_rows_ = {};
        cropbox_camera_centres_ = {};
        roi_camera_rays_ = {};
        depth_loss_scalar_ = {};
        depth_loss_grad_ = {};
        depth_loss_grad_alpha_ = {};
        depth_loss_partials_ = {};
        normal_loss_scalar_ = {};
        normal_loss_grad_ = {};
        normal_loss_partials_ = {};
        depth_distortion_grad_ = {};
        depth_distortion_s1_grad_ = {};
        median_depth_grad_ = {};
        free_space_limit_ = {};
        free_space_weight_ = {};
        behind_surface_limit_ = {};
        behind_surface_weight_ = {};
        normal_consistency_scalar_ = {};
        normal_consistency_partials_ = {};
        bilateral_depth_guide_ = {};
        bilateral_depth_reduce_buf_ = {};
        bilateral_depth_bounds_buf_ = {};
        roi_weight_map_ = {};
        densification_ssim_workspace_ = {};
        densification_error_map_ = {};
        gut_view_compensation_ = {};
        gut_sky_nullspace_eligible_ = {};
        clearEdgeWeightCache();
        clear_thin_structure_cache();
        gradient_residual_workspace_ = {};
        mask_preprocess_workspace_ = {};
    }

    std::optional<geosun::splat::Error> Trainer::check_invisible_iteration(const int iter) {
        ++invisible_iteration_streak_;
        if (invisible_iteration_streak_ != 1 &&
            invisible_iteration_streak_ < INVISIBLE_ITERATION_LIMIT) {
            return std::nullopt;
        }
        const auto& model = strategy_->get_model();
        if (const auto parameter = first_non_finite_parameter(model)) {
            return geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::Internal,
                .domain = geosun::splat::ErrorDomain::Training,
                .user_message = std::format("Model parameters became NaN/Inf at iteration {}", iter),
                .detail = std::format("Parameter '{}' of the {}-primitive model holds NaN/Inf at "
                                      "iteration {}; nothing is visible to train",
                                      *parameter, model.size(), iter),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        if (invisible_iteration_streak_ >= INVISIBLE_ITERATION_LIMIT) {
            return geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::Internal,
                .domain = geosun::splat::ErrorDomain::Training,
                .user_message = std::format("No primitive was visible for {} iterations", invisible_iteration_streak_),
                .detail = std::format("None of the {} primitives was visible from any camera for {} "
                                      "consecutive iterations up to iteration {}; the model degenerated",
                                      model.size(), invisible_iteration_streak_, iter),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        return std::nullopt;
    }

    Trainer::CameraLossHeatmapState::~CameraLossHeatmapState() {
        if (copy_stream) {
            LFS_CUDA_LOG_TEARDOWN(cudaStreamSynchronize(copy_stream), copy_stream,
                                  "heatmap state teardown: sync copy stream");
        }
        if (done_event) {
            LFS_CUDA_LOG_TEARDOWN(cudaEventDestroy(done_event), nullptr,
                                  "heatmap state teardown: destroy done event");
        }
        if (ready_event) {
            LFS_CUDA_LOG_TEARDOWN(cudaEventDestroy(ready_event), nullptr,
                                  "heatmap state teardown: destroy ready event");
        }
        if (copy_stream) {
            geosun::splat::core::CudaMemoryPool::instance().release_stream(copy_stream);
            LFS_CUDA_LOG_STREAM_DESTROY(copy_stream, "heatmap state teardown: destroy copy stream");
        }
    }

    void Trainer::cleanup() {
        LOG_DEBUG("Cleaning up trainer for re-initialization");

        // Stop any ongoing operations
        stop_requested_ = true;

        // Sync callback stream to avoid race conditions
        if (callback_stream_) {
            LFS_CUDA_LOG_TEARDOWN(cudaStreamSynchronize(callback_stream_), callback_stream_,
                                  "cleanup: sync callback stream");
        }
        callback_busy_ = false;

        // Reset all components
        progress_.reset();
        bilateral_grid_.reset();
        camera_light_grid_.reset();
        camera_veiling_glare_.reset();
        camera_light_slot_map_.clear();
        global_depth_bounds_ready_ = false;
        camera_light_depth_guide_ = {};
        ppisp_.reset();
        calibration_correction_.reset();
        photometric_weights_.clear();
        cached_dc_max_rgb_ = 1.0f;
        skybox_.reset();
        clear_skybox_snapshot();
        skybox_bg_buffer_ = {};
        legacy_solid_mask_ = {};
        mask_solid_band_authored_ = false;
        eval_skybox_bg_buffer_ = {};
        skybox_black_bg_ = {};
        ppisp_exif_exposure_mean_.reset();
        {
            std::lock_guard<std::mutex> lock(latest_evaluation_mutex_);
            latest_evaluation_.reset();
        }
        eval_ppisp_applied_.store(0);
        eval_ppisp_exif_.store(0);
        eval_ppisp_nearest_.store(0);
        evaluator_.reset();

        // Clear datasets (will be recreated)
        train_dataset_.reset();
        val_dataset_.reset();

        // Reset flags
        pause_requested_ = false;
        stop_requested_ = false;
        is_paused_ = false;
        {
            std::lock_guard<std::mutex> lock(params_mutex_);
            is_running_ = false;
        }
        training_complete_ = false;
        ready_to_start_ = false;
        current_iteration_ = 0;
        current_loss_ = 0.0f;
        train_dataset_size_ = 0;
        last_morton_size_ = 0;
        last_morton_iter_ = 0;
        setCameraLossHeatmap(nullptr);
        geosun::splat::core::SizeBucketedPool::instance().set_training_active(false);

        LOG_DEBUG("Trainer cleanup complete");
    }

    int Trainer::get_regular_iterations() const {
        return static_cast<int>(getParams().optimization.iterations);
    }

    int Trainer::get_total_iterations() const {
        return get_regular_iterations();
    }

    geosun::splat::core::param::OptimizationParameters Trainer::get_runtime_optimization_params() const {
        return getParams().optimization;
    }

    void Trainer::sync_strategy_optimization_params() {
        if (strategy_) {
            strategy_->set_optimization_params(get_runtime_optimization_params());
        }
    }

    Trainer::Trainer(geosun::splat::core::Scene& scene)
        : scene_(&scene) {
        LFS_ASSERT_MSG(scene.hasTrainingData(), "Scene has no cameras");

        int device_count = 0;
        LFS_CUDA_TRY(cudaGetDeviceCount(&device_count), nullptr, "CUDA device discovery");
        LFS_ASSERT_MSG(device_count > 0, "CUDA is not available - aborting");
        createCudaResources();

        // One-lock: bind Scene live-model readers to this trainer's step-boundary
        // mutex for the lifetime of the trainer. TrainerManager::setTrainer also
        // wires this; constructor covers every Trainer(Scene) path.
        scene.setLiveModelMutex(&render_mutex_);

        LOG_DEBUG("Trainer constructed from Scene with {} cameras", scene.getAllCameras().size());
    }

    void Trainer::createCudaResources() {
        try {
            LFS_CUDA_TRY(
                cudaStreamCreateWithFlags(&callback_stream_, cudaStreamNonBlocking),
                nullptr, "Trainer callback stream creation");

            // Use the default stream flags so synchronous readbacks and cold-path
            // uploads remain ordered with training work. Overlap partners use
            // non-blocking streams with explicit event edges.
            LFS_CUDA_TRY(
                cudaStreamCreate(&training_stream_), nullptr,
                "Trainer training stream creation");
            LFS_CUDA_TRY(
                cudaStreamCreateWithFlags(&metrics_stream_, cudaStreamNonBlocking),
                nullptr, "Trainer metrics stream creation");

            nvtxNameCudaStreamA(training_stream_, "lfs.train");
            nvtxNameCudaStreamA(callback_stream_, "lfs.train.callback");
            nvtxNameCudaStreamA(metrics_stream_, "lfs.metrics");
            createSyncPrimitives();
        } catch (...) {
            // A C++ destructor is not invoked when its constructor throws.
            // Roll back every member handle published by this transaction.
            destroySyncPrimitives();
            if (metrics_stream_) {
                LFS_CUDA_LOG_STREAM_DESTROY(metrics_stream_, "rollback: destroy metrics stream");
                metrics_stream_ = nullptr;
            }
            if (training_stream_) {
                LFS_CUDA_LOG_STREAM_DESTROY(training_stream_, "rollback: destroy training stream");
                training_stream_ = nullptr;
            }
            if (callback_stream_) {
                LFS_CUDA_LOG_STREAM_DESTROY(callback_stream_, "rollback: destroy callback stream");
                callback_stream_ = nullptr;
            }
            throw;
        }
    }

    void Trainer::createSyncPrimitives() {
        LFS_CUDA_TRY(
            cudaEventCreateWithFlags(&params_ready_event_, cudaEventDisableTiming),
            nullptr, "Trainer parameter-ready event creation");
        for (size_t i = 0; i < reader_done_events_.size(); ++i) {
            LFS_CUDA_TRY(
                cudaEventCreateWithFlags(&reader_done_events_[i], cudaEventDisableTiming),
                nullptr,
                ::geosun::splat::core::detail::format_cuda_safe("Trainer reader event {} creation", i));
        }
        for (size_t i = 0; i < loss_slots_.size(); ++i) {
            LFS_CUDA_TRY(
                cudaEventCreateWithFlags(&loss_slots_[i].done, cudaEventDisableTiming),
                nullptr,
                ::geosun::splat::core::detail::format_cuda_safe("Trainer loss event {} creation", i));
        }
        for (size_t i = 0; i < loss_slots_.size(); ++i) {
            loss_slots_[i].pinned = static_cast<float*>(
                geosun::splat::core::PinnedMemoryAllocator::instance().allocate(kLossSlotFloats * sizeof(float)));
            LFS_ASSERT_MSG(
                loss_slots_[i].pinned != nullptr,
                std::format("Trainer loss slot {} pinned allocation failed", i));
        }
        LFS_CUDA_TRY(
            cudaEventCreateWithFlags(&mask_norm_done_, cudaEventDisableTiming),
            nullptr, "Trainer mask-normalization event creation");
        mask_norm_pinned_ = static_cast<float*>(
            geosun::splat::core::PinnedMemoryAllocator::instance().allocate(sizeof(float)));
        LFS_ASSERT_MSG(mask_norm_pinned_ != nullptr, "Trainer mask-normalization pinned allocation failed");

        timing_events_ready_ = true;
        for (size_t i = 0; i < timing_slots_.size(); ++i) {
            auto& slot = timing_slots_[i];
            slot = StepTimingSlot{};
            const cudaError_t errs[] = {
                cudaEventCreate(&slot.start),
                cudaEventCreate(&slot.fwd_end),
                cudaEventCreate(&slot.bwd_start),
                cudaEventCreate(&slot.bwd_end),
                cudaEventCreate(&slot.densify_start),
                cudaEventCreate(&slot.densify_end),
                cudaEventCreate(&slot.end),
            };
            for (const cudaError_t err : errs) {
                if (err != cudaSuccess) {
                    LOG_WARN("Step timing profiler event creation failed ({}); disabling CUDA phase timing",
                             cudaGetErrorString(err));
                    timing_events_ready_ = false;
                    break;
                }
            }
            if (!timing_events_ready_) {
                break;
            }
        }
        if (!timing_events_ready_) {
            for (auto& slot : timing_slots_) {
                for (cudaEvent_t* ev : {&slot.start, &slot.fwd_end, &slot.bwd_start, &slot.bwd_end,
                                        &slot.densify_start, &slot.densify_end, &slot.end}) {
                    if (*ev) {
                        (void)cudaEventDestroy(*ev);
                        *ev = nullptr;
                    }
                }
                slot = StepTimingSlot{};
            }
        }
        reset_perf_state();
    }

    void Trainer::destroySyncPrimitives() {
        std::lock_guard<std::mutex> lock(stream_sync_mutex_);
        params_ready_recorded_ = false;
        reader_done_pending_ = 0;
        if (params_ready_event_) {
            LFS_CUDA_LOG_TEARDOWN(cudaEventDestroy(params_ready_event_), nullptr,
                                  "destroy params-ready event");
            params_ready_event_ = nullptr;
        }
        for (auto& event : reader_done_events_) {
            if (event) {
                LFS_CUDA_LOG_TEARDOWN(cudaEventDestroy(event), nullptr,
                                      "destroy reader-done event");
                event = nullptr;
            }
        }
        for (auto& slot : loss_slots_) {
            if (slot.done) {
                LFS_CUDA_LOG_TEARDOWN(cudaEventDestroy(slot.done), nullptr,
                                      "destroy loss-slot event");
                slot.done = nullptr;
            }
            if (slot.pinned) {
                geosun::splat::core::PinnedMemoryAllocator::instance().deallocate(slot.pinned, nullptr);
                slot.pinned = nullptr;
            }
            slot.in_flight = false;
        }
        if (mask_norm_done_) {
            LFS_CUDA_LOG_TEARDOWN(cudaEventDestroy(mask_norm_done_), nullptr,
                                  "destroy mask-normalization event");
            mask_norm_done_ = nullptr;
        }
        if (mask_norm_pinned_) {
            geosun::splat::core::PinnedMemoryAllocator::instance().deallocate(mask_norm_pinned_, nullptr);
            mask_norm_pinned_ = nullptr;
        }
        mask_norm_in_flight_ = false;
        timing_events_ready_ = false;
        active_timing_slot_ = -1;
        for (auto& slot : timing_slots_) {
            for (cudaEvent_t* ev : {&slot.start, &slot.fwd_end, &slot.bwd_start, &slot.bwd_end,
                                    &slot.densify_start, &slot.densify_end, &slot.end}) {
                if (*ev) {
                    LFS_CUDA_LOG_TEARDOWN(cudaEventDestroy(*ev), nullptr,
                                          "destroy step-timing event");
                    *ev = nullptr;
                }
            }
            slot = StepTimingSlot{};
        }
        for (const cudaEvent_t event : orphaned_sidecar_events_) {
            LFS_CUDA_LOG_TEARDOWN(cudaEventDestroy(event), nullptr,
                                  "destroy orphaned sidecar event");
        }
        orphaned_sidecar_events_.clear();
    }

    void Trainer::beginModelRead(cudaStream_t reader_stream) {
        std::lock_guard<std::mutex> lock(stream_sync_mutex_);
        if (params_ready_event_ && params_ready_recorded_) {
            LFS_CUDA_TRY(cudaStreamWaitEvent(reader_stream, params_ready_event_, 0),
                         reader_stream,
                         "begin model read: wait params-ready event");
        }
    }

    void Trainer::endModelRead(cudaStream_t reader_stream) {
        std::lock_guard<std::mutex> lock(stream_sync_mutex_);
        cudaEvent_t& slot = reader_done_events_[reader_done_head_];
        if (!slot) {
            return;
        }
        const uint32_t bit = 1u << reader_done_head_;
        if (reader_done_pending_ & bit) {
            // Ring full: the slot's previous record hasn't been consumed by a
            // step yet. Drain it host-side before reuse — re-recording would
            // drop the older reader's edge.
            LFS_CUDA_TRY(cudaEventSynchronize(slot), nullptr,
                         "end model read: drain reader-done ring");
        }
        LFS_CUDA_TRY(cudaEventRecord(slot, reader_stream), reader_stream,
                     "end model read: record reader-done event");
        reader_done_pending_ |= bit;
        reader_done_head_ = (reader_done_head_ + 1) % READER_DONE_RING;
    }

    void Trainer::recordParamsReady() {
        if (scene_)
            scene_->invalidateBounds();
        std::lock_guard<std::mutex> lock(stream_sync_mutex_);
        if (!params_ready_event_) {
            return;
        }
        // training_stream_ is a blocking stream, so the record is also ordered
        // after the legacy-stream rasterizer writes enqueued this step.
        if (cudaEventRecord(params_ready_event_, training_stream_) == cudaSuccess) {
            params_ready_recorded_ = true;
        }
    }

    void Trainer::waitForModelReaders() {
        std::lock_guard<std::mutex> lock(stream_sync_mutex_);
        if (reader_done_pending_ != 0) {
            for (size_t i = 0; i < READER_DONE_RING; ++i) {
                const uint32_t bit = 1u << i;
                if (!(reader_done_pending_ & bit)) {
                    continue;
                }
                LFS_CUDA_TRY(
                    cudaStreamWaitEvent(training_stream_, reader_done_events_[i], 0), training_stream_,
                    ::geosun::splat::core::detail::format_cuda_safe("model reader-done wait, slot {}", i));
                reader_done_pending_ &= ~bit;
            }
        }
    }

    void Trainer::flush_optimizer_lazy_steps() {
        if (!strategy_) {
            return;
        }
        (void)geosun::splat::core::bind_active_cuda_device();
        std::unique_lock<std::shared_mutex> model_write_lock(model_access_mutex_);
        waitForModelReaders();
        strategy_->get_optimizer().flush_lazy_steps();
        recordParamsReady();
    }

    // Fits each camera's depth-prior alignment against the initial point
    // cloud once, so the supervision target is absolute and multi-view
    // consistent instead of chasing the current render.
    void Trainer::fitDepthAnchors(const size_t cameras_with_depth) {
        nvtxRangePush("depth_anchors/fit");
        struct FitRange {
            ~FitRange() { nvtxRangePop(); }
        } fit_range;
        const auto fit_start = std::chrono::steady_clock::now();
        const auto phase_ms = [](std::chrono::steady_clock::time_point start) {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - start)
                .count();
        };

        depth_anchors_.clear();
        depth_anchor_fit_attempted_ = false;
        global_depth_bounds_ready_ = false;
        const auto configured_depth_prior = depth_prior_from_mode(params_.optimization.depth_loss_mode);
        resolved_depth_prior_ = configured_depth_prior;
        // Prefer a precomputed sidecar (written by `preprocess` or a prior run);
        // fall back to fitting here and write it through so the next run is fast.
        // Anchors belong to photographs: a view's prior is resampled from its photograph's map, which the estimator
        // scaled as a whole, so a view takes its photograph's anchor. Fitting the photographs also keeps the sidecar
        // the one `preprocess` writes and a run without views reads.
        std::vector<geosun::splat::core::CameraViewGroup> photographs;
        if (auto grouped = geosun::splat::core::group_camera_views(train_dataset_->get_cameras(), scene_->getAllCameras())) {
            photographs = std::move(*grouped);
        } else {
            for (const auto& cam : train_dataset_->get_cameras())
                photographs.push_back({cam, {cam}});
        }

        if (!las_prior_sidecar_ && !params_.dataset.data_path.empty()) {
            las_prior_sidecar_ = read_las_prior_sidecar(params_.dataset.data_path);
        }
        std::unordered_map<int, geosun::splat::training::kernels::DepthAnchor> metric_anchors;
        size_t matched_views = 0;
        if (las_prior_sidecar_ && las_prior_sidecar_->metric_aligned &&
            !las_prior_sidecar_->metric_depth_ranges.empty()) {
            size_t matched_photographs = 0;
            std::vector<geosun::splat::core::CameraViewGroup> remaining_photographs;
            for (auto& group : photographs) {
                const auto& photograph = group.photograph;
                const auto& drawn = group.drawn;
                std::string key = photograph->image_name();
                std::replace(key.begin(), key.end(), '\\', '/');
                const auto it = las_prior_sidecar_->metric_depth_ranges.find(key);
                bool matched_this_photo = false;
                if (it != las_prior_sidecar_->metric_depth_ranges.end()) {
                    const float min_d = it->second.min_distance_m;
                    const float max_d = it->second.max_distance_m;
                    if (min_d > 0.0f && max_d > min_d + 1.0e-4f) {
                        const float scale = (max_d - min_d) / 0.98f;
                        const float shift = min_d - (0.02f / 0.98f) * (max_d - min_d);
                        geosun::splat::training::kernels::DepthAnchor anchor;
                        anchor.valid = true;
                        anchor.metric_exact = true;
                        anchor.model = 1;
                        anchor.scale = scale;
                        anchor.shift = shift;
                        anchor.floor = std::clamp(
                            geosun::splat::training::kernels::kDepthLossFloorFraction * std::sqrt(min_d * max_d),
                            0.05f, 0.25f);
                        anchor.corr = 1.0f;
                        anchor.samples = 1;
                        anchor.depth.valid = true;
                        anchor.depth.scale = scale;
                        anchor.depth.shift = shift;
                        anchor.depth.corr = 1.0f;
                        anchor.depth.samples = 1;

                        bool any_view_has_depth = false;
                        for (const auto& cam : drawn) {
                            if (!cam || !cam->has_depth()) {
                                continue;
                            }
                            metric_anchors[cam->uid()] = anchor;
                            ++matched_views;
                            any_view_has_depth = true;
                        }
                        if (any_view_has_depth) {
                            ++matched_photographs;
                            matched_this_photo = true;
                        }
                    }
                }
                if (!matched_this_photo) {
                    const bool has_unmatched_depth = std::any_of(
                        drawn.begin(), drawn.end(),
                        [](const auto& cam) { return cam && cam->has_depth(); });
                    if (has_unmatched_depth) {
                        remaining_photographs.push_back(std::move(group));
                    }
                }
            }
            if (matched_views > 0 && remaining_photographs.empty()) {
                depth_anchors_ = std::move(metric_anchors);
                resolved_depth_prior_ = geosun::splat::training::kernels::DepthPriorType::Depth;
                depth_anchor_fit_attempted_ = true;
                LOG_INFO("Depth anchors: loaded {}/{} exact metric anchors from supervision.json ({})",
                         matched_photographs, photographs.size(), las_prior_sidecar_->depth_alignment);
                return;
            }
            if (matched_views > 0) {
                LOG_INFO("Depth anchors: loaded {}/{} exact metric anchors from supervision.json ({}); "
                         "fitting remaining {} photographs via SSI",
                         matched_photographs, photographs.size(), las_prior_sidecar_->depth_alignment,
                         remaining_photographs.size());
                photographs = std::move(remaining_photographs);
            }
        }
        const auto merge_metric_anchors = [&]() {
            if (!metric_anchors.empty()) {
                for (const auto& [uid, anchor] : metric_anchors) {
                    depth_anchors_.emplace(uid, anchor);
                }
                if (resolved_depth_prior_ == geosun::splat::training::kernels::DepthPriorType::Auto) {
                    resolved_depth_prior_ = geosun::splat::training::kernels::DepthPriorType::Depth;
                }
                depth_anchor_fit_attempted_ = true;
            }
        };

        const bool resumed = current_iteration_.load() > 0;
        std::optional<std::uint64_t> seed;
        {
            std::lock_guard lock(params_mutex_);
            seed = depth_anchor_seed_;
        }
        geosun::splat::core::Tensor means;
        const char* geometry = "initial point cloud";
        if (!resumed) {
            means = strategy_->get_model().means();
            if (!means.is_valid() || means.numel() == 0) {
                merge_metric_anchors();
                LOG_WARN("Depth anchors: no initial point cloud available; depth supervision is disabled without anchors");
                return;
            }
            seed = computeAnchorSeedFingerprint(means);
        }

        std::vector<std::shared_ptr<geosun::splat::core::Camera>> cameras;
        cameras.reserve(photographs.size());
        for (const auto& group : photographs)
            cameras.push_back(group.photograph);
        const auto sidecar = depthAnchorSidecarPath(cameras);

        const bool prior_is_ray_distance = las_prior_sidecar_ && las_prior_sidecar_->ray_distance;
        DepthAnchorFingerprint fingerprint;
        double fingerprint_ms = 0.0;
        double source_ms = 0.0;
        const auto try_cached_anchors = [&]() -> std::optional<RawDepthAnchorMap> {
            LOG_INFO("Depth anchors: validating depth files for {} photographs", cameras.size());
            {
                nvtxRangePush("depth_anchors/fingerprint");
                const FitRange fingerprint_range;
                const auto start = std::chrono::steady_clock::now();
                fingerprint = computeAnchorFingerprint(
                    *seed, cameras,
                    [](std::size_t file, std::size_t total) {
                        if (file == 1 || file == total || file % 256 == 0)
                            LOG_INFO("Depth anchors: checking depth file {}/{}", file, total);
                    },
                    prior_is_ray_distance);
                fingerprint_ms += phase_ms(start);
            }
            nvtxRangePush("depth_anchors/read_sidecar");
            const FitRange read_range;
            const auto start = std::chrono::steady_clock::now();
            auto result = readDepthAnchorSidecar(sidecar, fingerprint);
            source_ms += phase_ms(start);
            if (!result) {
                LOG_INFO("Depth anchors: cache miss after {:.1f} ms fingerprinting ({})", fingerprint_ms, result.error());
                return std::nullopt;
            }
            return std::move(*result);
        };

        auto cached = seed ? try_cached_anchors() : std::nullopt;
        if (!cached && resumed) {
            const auto saved_seed = seed;
            const auto source = getParams();
            auto loaded = loadInitialPointCloud(source, scene_->getTrainingDataOrigin());
            if (loaded && *loaded && (*loaded)->means.is_valid() && (*loaded)->means.numel() > 0) {
                means = (*loaded)->means.to(geosun::splat::core::DataType::Float32).contiguous();
                seed = computeAnchorSeedFingerprint(means);
                const auto& opt = source.optimization;
                const bool legacy_geometry_unverified =
                    !saved_seed &&
                    (opt.random || !source.add_splat_paths.empty() ||
                     (opt.max_cap > 0 && (*loaded)->size() > opt.max_cap));
                if ((saved_seed && seed != saved_seed) || legacy_geometry_unverified) {
                    geometry = "source point cloud";
                    LOG_WARN("Depth anchors: the original anchor geometry could not be verified; "
                             "using the source point cloud. A new fit can change depth supervision targets.");
                }
            } else {
                geometry = "restored model";
                means = strategy_->get_model().means();
                if (!means.is_valid() || means.numel() == 0) {
                    merge_metric_anchors();
                    LOG_WARN("Depth anchors: no source point cloud or restored geometry available; "
                             "depth supervision is disabled without anchors");
                    return;
                }
                LOG_WARN("Depth anchors: initial point cloud unavailable ({}); using the restored model. "
                         "A new fit can change depth supervision targets.",
                         loaded ? "no points found" : geosun::splat::format_for_developer(loaded.error()));
                seed = computeAnchorSeedFingerprint(means);
            }
            // An earlier resume may have written this sidecar before saving its checkpoint.
            if (seed != saved_seed)
                cached = try_cached_anchors();
        }

        RawDepthAnchorMap raw;
        if (cached) {
            raw = std::move(*cached);
            LOG_INFO("Depth anchors: loaded {} cached anchors from {}", raw.size(), geosun::splat::core::path_to_utf8(sidecar));
        } else {
            LOG_INFO("Depth anchors: no matching readable sidecar; fitting against the {}", geometry);
            const auto compute_start = std::chrono::steady_clock::now();
            {
                nvtxRangePush("depth_anchors/compute");
                const FitRange compute_range;
                raw = computeRawDepthAnchors(
                    means.to(geosun::splat::core::Device::CUDA), cameras, params_.dataset.resize_factor, params_.dataset.max_width,
                    [](std::size_t started, std::size_t total) {
                        if (started == 1 || started == total || started % 256 == 0)
                            LOG_INFO("Depth anchors: fitting photograph {}/{}", started, total);
                    },
                    prior_is_ray_distance);
            }
            source_ms = phase_ms(compute_start);
            if (!sidecar.empty() && !writeDepthAnchorSidecar(sidecar, raw, fingerprint)) {
                LOG_WARN("Depth anchors: failed to write sidecar {}", geosun::splat::core::path_to_utf8(sidecar));
            }
        }
        {
            std::lock_guard lock(params_mutex_);
            depth_anchor_seed_ = seed;
        }
        depth_anchor_fit_attempted_ = true;
        LOG_INFO("Depth anchors: fingerprint {:.1f} ms, {} {:.1f} ms",
                 fingerprint_ms, cached ? "sidecar load" : "recompute", source_ms);

        nvtxRangePush("depth_anchors/resolve");
        size_t processed = 0;
        for (const auto& [photograph, drawn] : photographs) {
            const auto it = raw.find(photograph->image_name());
            for (const auto& cam : drawn) {
                if (!cam || !cam->has_depth()) {
                    continue;
                }
                ++processed;
                if (it != raw.end()) {
                    depth_anchors_[cam->uid()] = it->second;
                }
            }
        }

        DepthAnchorCandidateStats disparity_stats;
        DepthAnchorCandidateStats depth_stats;
        for (const auto& entry : depth_anchors_) {
            disparity_stats.add(entry.second.disparity);
            depth_stats.add(entry.second.depth);
        }
        if (configured_depth_prior == geosun::splat::training::kernels::DepthPriorType::Auto) {
            if (disparity_stats.count > 0 || depth_stats.count > 0) {
                resolved_depth_prior_ =
                    disparity_stats.abs_corr_sum >= depth_stats.abs_corr_sum
                        ? geosun::splat::training::kernels::DepthPriorType::Disparity
                        : geosun::splat::training::kernels::DepthPriorType::Depth;
                LOG_INFO("Depth anchors: auto resolved dataset prior as {} "
                         "(disparity: {} candidates, mean |corr| {:.3f}; depth: {} candidates, mean |corr| {:.3f})",
                         depth_prior_name(resolved_depth_prior_),
                         disparity_stats.count, disparity_stats.mean_abs_corr(),
                         depth_stats.count, depth_stats.mean_abs_corr());
            } else {
                resolved_depth_prior_ = geosun::splat::training::kernels::DepthPriorType::Auto;
            }
        }

        size_t dropped_unusable = 0;
        size_t dropped_sign = 0;
        if (resolved_depth_prior_ != geosun::splat::training::kernels::DepthPriorType::Auto) {
            size_t positive = 0;
            size_t negative = 0;
            for (const auto& entry : depth_anchors_) {
                const auto* candidate = depth_anchor_candidate_for_prior(entry.second, resolved_depth_prior_);
                if (candidate == nullptr || !candidate->valid) {
                    continue;
                }
                (candidate->scale > 0.0f ? positive : negative) += 1;
            }
            const bool filter_sign = positive != negative && (positive + negative) > 0;
            const bool keep_positive = positive > negative;

            for (auto it = depth_anchors_.begin(); it != depth_anchors_.end();) {
                auto& anchor = it->second;
                const auto* candidate = depth_anchor_candidate_for_prior(anchor, resolved_depth_prior_);
                if (candidate == nullptr || !candidate->valid) {
                    it = depth_anchors_.erase(it);
                    ++dropped_unusable;
                    continue;
                }
                if (filter_sign && ((candidate->scale > 0.0f) != keep_positive)) {
                    it = depth_anchors_.erase(it);
                    ++dropped_sign;
                    continue;
                }
                select_depth_anchor_candidate(anchor, resolved_depth_prior_, *candidate);
                ++it;
            }
            if (dropped_unusable > 0 || dropped_sign > 0) {
                LOG_INFO("Depth anchors: dropped {} anchors without a {} fit and {} sign-inconsistent fits",
                         dropped_unusable, depth_prior_name(resolved_depth_prior_), dropped_sign);
            }
        } else {
            depth_anchors_.clear();
            global_depth_bounds_ready_ = false;
        }
        merge_metric_anchors();

        size_t reliable_anchors = 0;
        double reliable_corr_sum = 0.0;
        for (const auto& entry : depth_anchors_) {
            const auto& anchor = entry.second;
            ++reliable_anchors;
            reliable_corr_sum += std::fabs(anchor.corr);
        }
        nvtxRangePop(); // depth_anchors/resolve

        const auto fit_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - fit_start)
                                .count();
        if (reliable_anchors > 0) {
            LOG_INFO("Depth anchors: {}/{} cameras aligned "
                     "(mean |corr| {:.3f}, {} ms)",
                     reliable_anchors, processed + matched_views,
                     reliable_corr_sum / static_cast<double>(reliable_anchors), fit_ms);
        } else {
            LOG_WARN("Depth anchors: no camera could be aligned "
                     "({} cameras with depth); depth loss will be skipped for this anchored dataset",
                     cameras_with_depth);
        }
    }

    bool Trainer::fillCameraLossColors(
        const std::vector<std::shared_ptr<const geosun::splat::core::Camera>>& cameras,
        std::vector<std::array<float, 3>>& colors) const {
        constexpr std::array<float, 3> UNSEEN{1.0f, 1.0f, 1.0f};
        colors.assign(cameras.size(), UNSEEN);

        const auto heatmap = getCameraLossHeatmap();
        if (!heatmap) {
            return true;
        }

        std::shared_lock lock(heatmap->snapshot_mutex);
        if (heatmap->published_colors.empty() || heatmap->published_valid.empty()) {
            return true;
        }

        for (size_t i = 0; i < cameras.size(); ++i) {
            const auto& camera = cameras[i];
            if (!camera) {
                continue;
            }

            const auto it = heatmap->photograph_to_entry.find(camera->photograph_uid());
            if (it == heatmap->photograph_to_entry.end()) {
                continue;
            }

            const size_t entry = it->second;
            if (entry >= heatmap->published_colors.size() ||
                entry >= heatmap->published_valid.size() ||
                !heatmap->published_valid[entry]) {
                continue;
            }

            colors[i] = heatmap->published_colors[entry];
        }

        return true;
    }

    std::uint64_t Trainer::cameraLossColorGeneration() const {
        const auto heatmap = getCameraLossHeatmap();
        if (!heatmap) {
            return 0;
        }
        std::shared_lock lock(heatmap->snapshot_mutex);
        return heatmap->published_generation;
    }

    std::expected<void, std::string> Trainer::initialize_camera_loss_heatmap(
        const std::vector<std::shared_ptr<geosun::splat::core::Camera>>& cameras) {
        setCameraLossHeatmap(nullptr);

        auto heatmap = std::make_shared<CameraLossHeatmapState>();
        heatmap->camera_uids.reserve(cameras.size());
        heatmap->uid_to_slot.reserve(cameras.size());

        for (const auto& camera : cameras) {
            if (!camera) {
                continue;
            }

            const int uid = camera->uid();
            if (heatmap->uid_to_slot.contains(uid)) {
                continue;
            }

            const size_t slot = heatmap->camera_uids.size();
            heatmap->camera_uids.push_back(uid);
            heatmap->uid_to_slot.emplace(uid, slot);
            const auto entry = heatmap->photograph_to_entry.try_emplace(
                camera->photograph_uid(), heatmap->photograph_to_entry.size());
            heatmap->slot_entry.push_back(entry.first->second);
        }

        if (heatmap->camera_uids.empty()) {
            return std::unexpected("No cameras available for loss heatmap");
        }

        const geosun::splat::core::TensorShape shape{heatmap->camera_uids.size()};
        heatmap->latest_loss_gpu = geosun::splat::core::Tensor::full(shape, -1.0f, geosun::splat::core::Device::CUDA);
        heatmap->ema_loss_gpu = geosun::splat::core::Tensor::full(shape, -1.0f, geosun::splat::core::Device::CUDA);
        heatmap->ema_loss_stage_cpu = geosun::splat::core::Tensor::full(shape, -1.0f, geosun::splat::core::Device::CPU);
        heatmap->published_colors.resize(heatmap->photograph_to_entry.size());
        heatmap->published_valid.assign(heatmap->photograph_to_entry.size(), 0u);

        if (const cudaError_t err = cudaStreamCreateWithFlags(&heatmap->copy_stream, cudaStreamNonBlocking);
            err != cudaSuccess) {
            return std::unexpected(std::format("Failed to create camera-loss copy stream: {}",
                                               cudaGetErrorString(err)));
        }

        if (const cudaError_t err = cudaEventCreateWithFlags(&heatmap->ready_event, cudaEventDisableTiming);
            err != cudaSuccess) {
            return std::unexpected(std::format("Failed to create camera-loss ready event: {}",
                                               cudaGetErrorString(err)));
        }

        if (const cudaError_t err = cudaEventCreateWithFlags(&heatmap->done_event, cudaEventDisableTiming);
            err != cudaSuccess) {
            return std::unexpected(std::format("Failed to create camera-loss done event: {}",
                                               cudaGetErrorString(err)));
        }

        setCameraLossHeatmap(std::move(heatmap));
        return {};
    }

    void Trainer::update_camera_loss_heatmap(const geosun::splat::core::Camera& camera,
                                             const geosun::splat::core::Tensor& image_loss) {
        const auto heatmap = getCameraLossHeatmap();
        if (!heatmap || !image_loss.is_valid() || image_loss.numel() != 1 ||
            image_loss.device() != geosun::splat::core::Device::CUDA) {
            return;
        }

        const auto it = heatmap->uid_to_slot.find(camera.uid());
        if (it == heatmap->uid_to_slot.end()) {
            return;
        }

        const cudaStream_t stream = image_loss.stream();
        kernels::launch_update_camera_loss_heatmap(
            image_loss.ptr<float>(),
            static_cast<int>(it->second),
            CAMERA_LOSS_EMA_ALPHA,
            heatmap->latest_loss_gpu.ptr<float>(),
            heatmap->ema_loss_gpu.ptr<float>(),
            heatmap->camera_uids.size(),
            stream);

        heatmap->producer_stream = stream;
        heatmap->dirty = true;
    }

    void Trainer::publish_camera_loss_heatmap_snapshot() {
        const auto heatmap = getCameraLossHeatmap();
        if (!heatmap || !heatmap->ema_loss_stage_cpu.is_valid()) {
            return;
        }

        const float* ema_ptr = heatmap->ema_loss_stage_cpu.ptr<float>();
        // An entry's loss is the mean running loss of its slots that have one. The views of a photograph cover it
        // about evenly, so their mean stands for the whole photograph; any other camera keeps its own loss.
        const size_t count = heatmap->photograph_to_entry.size();
        std::vector<double> sums(count, 0.0);
        std::vector<int> terms(count, 0);
        for (size_t slot = 0; slot < heatmap->camera_uids.size(); ++slot) {
            const float loss = ema_ptr[slot];
            if (!std::isfinite(loss) || loss < 0.0f)
                continue;
            sums[heatmap->slot_entry[slot]] += loss;
            ++terms[heatmap->slot_entry[slot]];
        }
        std::vector<float> losses(count, -1.0f);
        for (size_t i = 0; i < count; ++i)
            if (terms[i] > 0)
                losses[i] = static_cast<float>(sums[i] / terms[i]);

        float min_loss = std::numeric_limits<float>::infinity();
        float max_loss = -std::numeric_limits<float>::infinity();
        size_t seen_count = 0;

        for (size_t i = 0; i < count; ++i) {
            const float loss = losses[i];
            if (!std::isfinite(loss) || loss < 0.0f) {
                continue;
            }
            min_loss = std::min(min_loss, loss);
            max_loss = std::max(max_loss, loss);
            ++seen_count;
        }

        std::vector<std::array<float, 3>> colors(count);
        std::vector<uint8_t> valid(count, 0u);

        if (seen_count > 0) {
            const bool degenerate_span = (max_loss - min_loss) < 1e-6f;
            const float inv_span = degenerate_span ? 0.0f : 1.0f / (max_loss - min_loss);

            for (size_t i = 0; i < count; ++i) {
                const float loss = losses[i];
                if (!std::isfinite(loss) || loss < 0.0f) {
                    continue;
                }

                const float t = degenerate_span ? 0.0f : std::clamp((loss - min_loss) * inv_span, 0.0f, 1.0f);
                colors[i] = camera_loss_color(t);
                valid[i] = 1u;
            }
        }

        std::unique_lock lock(heatmap->snapshot_mutex);
        heatmap->published_colors = std::move(colors);
        heatmap->published_valid = std::move(valid);
        ++heatmap->published_generation;
    }

    geosun::splat::core::PhotoExif Trainer::photograph_exif(const geosun::splat::core::Camera& camera) const {
        if (const auto found = photograph_exif_.find(camera.photograph_uid()); found != photograph_exif_.end())
            return found->second;
        return read_photograph_exif(camera, params_.dataset.data_path);
    }

    void write_splat_model_health(
        const geosun::splat::core::SplatData& model,
        const std::optional<TrainingCropBoxGeometry>& crop,
        const std::filesystem::path& out_path,
        const int iteration,
        const char* const stage_label) {
        try {
            const size_t n = static_cast<size_t>(model.size());
            if (n == 0)
                return;

            std::vector<uint8_t> deleted_host;
            if (model.deleted_mask_matches_size()) {
                const auto del_u8 = model.deleted().to(geosun::splat::core::DataType::UInt8).cpu().contiguous();
                if (del_u8.is_valid() && del_u8.numel() == n) {
                    const auto* p = del_u8.ptr<uint8_t>();
                    deleted_host.assign(p, p + n);
                }
            }

            std::vector<uint8_t> outside_host;
            if (crop) {
                if (const auto mask = training_cropbox_crop_mask(model, *crop)) {
                    const auto out_u8 = mask->to(geosun::splat::core::DataType::UInt8).cpu().contiguous();
                    if (out_u8.is_valid() && out_u8.numel() == n) {
                        const auto* p = out_u8.ptr<uint8_t>();
                        outside_host.assign(p, p + n);
                    }
                }
            }

            const auto means_cpu = model.means_raw().is_valid()
                                       ? model.means_raw().to(geosun::splat::core::DataType::Float32).cpu().contiguous()
                                       : geosun::splat::core::Tensor{};
            const auto opacity_cpu = model.opacity_raw().to(geosun::splat::core::DataType::Float32).cpu().contiguous();
            const auto scaling_cpu = model.scaling_raw().to(geosun::splat::core::DataType::Float32).cpu().contiguous();
            const float* means_ptr = means_cpu.is_valid() ? means_cpu.ptr<float>() : nullptr;
            const float* opac_ptr = opacity_cpu.is_valid() ? opacity_cpu.ptr<float>() : nullptr;
            const float* scale_ptr = scaling_cpu.is_valid() ? scaling_cpu.ptr<float>() : nullptr;
            const size_t means_stride = means_cpu.is_valid() && means_cpu.ndim() == 2 ? static_cast<size_t>(means_cpu.shape()[1]) : 3;
            const size_t opac_stride = opacity_cpu.ndim() == 2 ? static_cast<size_t>(opacity_cpu.shape()[1]) : 1;
            const size_t scale_stride = scaling_cpu.ndim() == 2 ? static_cast<size_t>(scaling_cpu.shape()[1]) : 3;

            std::vector<float> opacities;
            std::vector<float> s_max_vals;
            std::vector<float> s_min_vals;
            std::vector<float> aspect_vals;
            opacities.reserve(n);
            s_max_vals.reserve(n);
            s_min_vals.reserve(n);
            aspect_vals.reserve(n);

            size_t active_splats = 0;
            size_t deleted_splats = 0;
            size_t outside_cropbox = 0;
            size_t means_non_finite = 0;
            size_t opac_non_finite = 0;
            size_t opac_lt_005 = 0;
            size_t opac_gt_095 = 0;
            size_t scale_non_finite = 0;
            size_t aspect_gt_20 = 0;
            size_t giant_s1_gt_05m_op_gt_035 = 0;
            size_t giant_s1_gt_10m = 0;

            for (size_t i = 0; i < n; ++i) {
                if (!deleted_host.empty() && deleted_host[i] != 0) {
                    ++deleted_splats;
                    continue;
                }
                ++active_splats;
                if (!outside_host.empty() && outside_host[i] != 0) {
                    ++outside_cropbox;
                }
                if (means_ptr && means_stride >= 3) {
                    const float mx = means_ptr[i * means_stride + 0];
                    const float my = means_ptr[i * means_stride + 1];
                    const float mz = means_ptr[i * means_stride + 2];
                    if (!std::isfinite(mx) || !std::isfinite(my) || !std::isfinite(mz)) {
                        ++means_non_finite;
                    }
                }
                std::optional<float> op_val;
                if (opac_ptr) {
                    const float raw = opac_ptr[i * opac_stride];
                    if (!std::isfinite(raw)) {
                        ++opac_non_finite;
                    } else {
                        const float op = raw >= 0.0f
                                             ? 1.0f / (1.0f + std::exp(-raw))
                                             : std::exp(raw) / (1.0f + std::exp(raw));
                        op_val = op;
                        opacities.push_back(op);
                        if (op < 0.05f)
                            ++opac_lt_005;
                        if (op > 0.95f)
                            ++opac_gt_095;
                    }
                }
                if (scale_ptr && scale_stride >= 3) {
                    const float rx = scale_ptr[i * scale_stride + 0];
                    const float ry = scale_ptr[i * scale_stride + 1];
                    const float rz = scale_ptr[i * scale_stride + 2];
                    if (!std::isfinite(rx) || !std::isfinite(ry) || !std::isfinite(rz)) {
                        ++scale_non_finite;
                    } else {
                        const float sx = std::exp(std::clamp(rx, -30.0f, 30.0f));
                        const float sy = std::exp(std::clamp(ry, -30.0f, 30.0f));
                        const float sz = std::exp(std::clamp(rz, -30.0f, 30.0f));
                        const float smax = std::max({sx, sy, sz});
                        const float smin = std::min({sx, sy, sz});
                        const float asp = smax / std::max(smin, 1e-8f);
                        s_max_vals.push_back(smax);
                        s_min_vals.push_back(smin);
                        aspect_vals.push_back(asp);
                        if (asp > 20.0f)
                            ++aspect_gt_20;
                        if (smax > 1.0f)
                            ++giant_s1_gt_10m;
                        if (smax > 0.5f && op_val.value_or(0.0f) > 0.35f)
                            ++giant_s1_gt_05m_op_gt_035;
                    }
                }
            }

            const auto pct = [](std::vector<float>& vals, const double q) -> double {
                if (vals.empty())
                    return 0.0;
                const size_t idx = static_cast<size_t>(std::clamp(q, 0.0, 1.0) * static_cast<double>(vals.size() - 1));
                std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(idx), vals.end());
                return static_cast<double>(vals[idx]);
            };

            const double op_min = opacities.empty() ? 0.0 : static_cast<double>(*std::min_element(opacities.begin(), opacities.end()));
            const double op_max = opacities.empty() ? 0.0 : static_cast<double>(*std::max_element(opacities.begin(), opacities.end()));
            const double op_p10 = pct(opacities, 0.10);
            const double op_p50 = pct(opacities, 0.50);
            const double op_p90 = pct(opacities, 0.90);

            const double smax_p50 = pct(s_max_vals, 0.50);
            const double smax_p95 = pct(s_max_vals, 0.95);
            const double smax_p99 = pct(s_max_vals, 0.99);
            const double smax_max = s_max_vals.empty() ? 0.0 : static_cast<double>(*std::max_element(s_max_vals.begin(), s_max_vals.end()));
            const double smin_p10 = pct(s_min_vals, 0.10);
            const double smin_p50 = pct(s_min_vals, 0.50);
            const double asp_p50 = pct(aspect_vals, 0.50);
            const double asp_p95 = pct(aspect_vals, 0.95);

            const double active_denom = active_splats > 0 ? static_cast<double>(active_splats) : 1.0;
            const double outside_pct = !outside_host.empty() ? 100.0 * static_cast<double>(outside_cropbox) / active_denom : 0.0;
            const double lt005_pct = !opacities.empty() ? 100.0 * static_cast<double>(opac_lt_005) / static_cast<double>(opacities.size()) : 0.0;
            const double gt095_pct = !opacities.empty() ? 100.0 * static_cast<double>(opac_gt_095) / static_cast<double>(opacities.size()) : 0.0;
            const double asp20_pct = !aspect_vals.empty() ? 100.0 * static_cast<double>(aspect_gt_20) / static_cast<double>(aspect_vals.size()) : 0.0;

            nlohmann::json doc = {
                {"stage", stage_label ? stage_label : ""},
                {"iteration", iteration},
                {"total_slots", n},
                {"active_splats", active_splats},
                {"deleted_splats", deleted_splats},
                {"means_non_finite", means_non_finite},
                {"cropbox_checked", !outside_host.empty()},
                {"outside_cropbox", outside_cropbox},
                {"inside_cropbox", !outside_host.empty() ? (active_splats - outside_cropbox) : active_splats},
                {"outside_cropbox_pct", outside_pct},
                {"giant_s1_gt_05m_op_gt_035", giant_s1_gt_05m_op_gt_035},
                {"giant_s1_gt_10m", giant_s1_gt_10m},
                {"opacity", {
                    {"non_finite", opac_non_finite},
                    {"min", op_min},
                    {"p10", op_p10},
                    {"p50", op_p50},
                    {"p90", op_p90},
                    {"max", op_max},
                    {"frac_lt_005", lt005_pct / 100.0},
                    {"frac_gt_095", gt095_pct / 100.0},
                }},
                {"scale", {
                    {"non_finite", scale_non_finite},
                    {"s_max_p50", smax_p50},
                    {"s_max_p95", smax_p95},
                    {"s_max_p99", smax_p99},
                    {"s_max_max", smax_max},
                    {"s_min_p10", smin_p10},
                    {"s_min_p50", smin_p50},
                    {"aspect_p50", asp_p50},
                    {"aspect_p95", asp_p95},
                    {"frac_aspect_gt_20", asp20_pct / 100.0},
                }},
            };

            LOG_INFO("[ModelHealth {} iter={}] active={}/{} (deleted={}), outside_cropbox={} ({:.1f}%) | "
                     "opacity p10={:.3f} p50={:.3f} p90={:.3f} (<0.05: {:.1f}%, >0.95: {:.1f}%, nan={}) | "
                     "scale_max p50={:.4f} p95={:.4f} p99={:.4f} max={:.4f} | aspect p50={:.1f} p95={:.1f} (>20: {:.1f}%) | "
                     "giant(>0.5m&op>0.35={}, >1m={})",
                     stage_label ? stage_label : "", iteration,
                     active_splats, n, deleted_splats, outside_cropbox, outside_pct,
                     op_p10, op_p50, op_p90, lt005_pct, gt095_pct, opac_non_finite,
                     smax_p50, smax_p95, smax_p99, smax_max,
                     asp_p50, asp_p95, asp20_pct,
                     giant_s1_gt_05m_op_gt_035, giant_s1_gt_10m);

            if (model.has_spherical_beta()) {
                const int lobes = model.get_sb_lobes();
                const auto sb_cpu = model.sb_params_raw().to(geosun::splat::core::DataType::Float32).cpu().contiguous();
                if (sb_cpu.is_valid() && sb_cpu.ndim() == 2 &&
                    sb_cpu.shape()[0] == n &&
                    sb_cpu.shape()[1] == static_cast<size_t>(lobes) * geosun::splat::core::SplatData::SB_PARAMS_PER_LOBE) {
                    const float* sb_ptr = sb_cpu.ptr<float>();
                    const size_t stride = sb_cpu.shape()[1];
                    std::vector<float> sb_rgb_max;
                    std::vector<float> sb_betas;
                    sb_rgb_max.reserve(active_splats * static_cast<size_t>(lobes));
                    sb_betas.reserve(active_splats * static_cast<size_t>(lobes));
                    size_t sb_active_gt_005 = 0;
                    constexpr float kSbSoftplusBeta = 6.931471805599453f; // matches SphericalBeta.h
                    auto softplus = [kSbSoftplusBeta](const float x) {
                        const float z = x * kSbSoftplusBeta;
                        return z > 20.0f ? x : std::log1p(std::exp(std::max(z, -40.0f))) / kSbSoftplusBeta;
                    };
                    for (size_t i = 0; i < n; ++i) {
                        if (!deleted_host.empty() && deleted_host[i] != 0)
                            continue;
                        for (int l = 0; l < lobes; ++l) {
                            const float* lobe = sb_ptr + i * stride + static_cast<size_t>(l) * geosun::splat::core::SplatData::SB_PARAMS_PER_LOBE;
                            const float r = softplus(lobe[0]);
                            const float g = softplus(lobe[1]);
                            const float b = softplus(lobe[2]);
                            const float mx = std::max({r, g, b});
                            if (std::isfinite(mx)) {
                                sb_rgb_max.push_back(mx);
                                if (mx > 0.05f)
                                    ++sb_active_gt_005;
                            }
                            if (std::isfinite(lobe[5]))
                                sb_betas.push_back(lobe[5]);
                        }
                    }
                    const double sb_p50 = pct(sb_rgb_max, 0.50);
                    const double sb_p95 = pct(sb_rgb_max, 0.95);
                    const double sb_max = sb_rgb_max.empty() ? 0.0 : static_cast<double>(*std::max_element(sb_rgb_max.begin(), sb_rgb_max.end()));
                    const double sb_act_pct = !sb_rgb_max.empty() ? 100.0 * static_cast<double>(sb_active_gt_005) / static_cast<double>(sb_rgb_max.size()) : 0.0;
                    const double beta_p10 = pct(sb_betas, 0.10);
                    const double beta_p50 = pct(sb_betas, 0.50);
                    const double beta_p95 = pct(sb_betas, 0.95);
                    doc["spherical_beta"] = {
                        {"lobes", lobes},
                        {"lobe_samples", sb_rgb_max.size()},
                        {"rgb_max_p50", sb_p50},
                        {"rgb_max_p95", sb_p95},
                        {"rgb_max_max", sb_max},
                        {"frac_rgb_max_gt_005", sb_act_pct / 100.0},
                        {"beta_p10", beta_p10},
                        {"beta_p50", beta_p50},
                        {"beta_p95", beta_p95},
                    };
                    LOG_INFO("[ModelHealth {} SB] lobes={} rgb_max p50={:.4f} p95={:.4f} max={:.4f} (>0.05: {:.1f}%) | beta p10={:.2f} p50={:.2f} p95={:.2f}",
                             stage_label ? stage_label : "", lobes, sb_p50, sb_p95, sb_max, sb_act_pct,
                             beta_p10, beta_p50, beta_p95);
                }
            }

            if (!out_path.empty()) {
                std::error_code ec;
                geosun::splat::core::native_fs::create_directories(out_path.parent_path(), ec);
                std::ofstream out;
                if (geosun::splat::core::open_file_for_write(out_path, out)) {
                    out << doc.dump(2) << '\n';
                }
            }
        } catch (const std::exception& e) {
            LOG_WARN("Failed to compute model health diagnostics: {}", e.what());
        }
    }

    void Trainer::log_and_save_model_health(const std::filesystem::path& out_path,
                                            const int iteration,
                                            const char* const stage_label) const {
        if (!strategy_)
            return;
        write_splat_model_health(strategy_->get_model(), current_cropbox(), out_path, iteration, stage_label);
    }

    void Trainer::write_training_diagnostics_reports(const int terminal_iteration, const bool user_stopped) const {
        (void)user_stopped;
        std::unordered_map<int, std::string> uid_to_name;
        if (train_dataset_) {
            for (const auto& cam : train_dataset_->get_cameras()) {
                if (cam)
                    uid_to_name.emplace(cam->uid(), cam->image_name());
            }
        }

        std::unordered_map<int, float> uid_to_ev;
        if (ppisp_ && ppisp_->isFinalized()) {
            ppisp_->log_eval_diagnostics();
            const auto exposures = ppisp_->frame_exposures_by_uid();
            if (!exposures.empty()) {
                std::vector<std::pair<float, int>> ev_with_uid;
                ev_with_uid.reserve(exposures.size());
                for (const auto& [uid, ev] : exposures) {
                    uid_to_ev.emplace(uid, ev);
                    if (std::isfinite(ev))
                        ev_with_uid.emplace_back(ev, uid);
                }
                if (!ev_with_uid.empty()) {
                    std::sort(ev_with_uid.begin(), ev_with_uid.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
                    const size_t n = ev_with_uid.size();
                    const auto name_of = [&](const int uid) -> std::string {
                        if (const auto it = uid_to_name.find(uid); it != uid_to_name.end())
                            return it->second;
                        return std::format("uid={}", uid);
                    };
                    LOG_INFO("Exposure EV summary (n={}): min={:.3f} p05={:.3f} p50={:.3f} p95={:.3f} max={:.3f} | darkest={} ({:.3f} EV), brightest={} ({:.3f} EV)",
                             n,
                             ev_with_uid.front().first,
                             ev_with_uid[static_cast<size_t>(0.05 * static_cast<double>(n - 1))].first,
                             ev_with_uid[(n - 1) / 2].first,
                             ev_with_uid[static_cast<size_t>(0.95 * static_cast<double>(n - 1))].first,
                             ev_with_uid.back().first,
                             name_of(ev_with_uid.front().second), ev_with_uid.front().first,
                             name_of(ev_with_uid.back().second), ev_with_uid.back().first);
                }
            }
        }

        if (camera_light_grid_) {
            camera_light_grid_->log_eval_diagnostics("CameraLightGrid");
        }
        if (camera_veiling_glare_) {
            camera_veiling_glare_->log_eval_diagnostics();
        }
        if (bilateral_grid_ && params_.optimization.bilateral_grid_active()) {
            bilateral_grid_->log_eval_diagnostics("BilateralGrid");
        }

#ifndef GSPLAT_DELIVERY_MODE
        const auto heatmap = getCameraLossHeatmap();
        if (heatmap && train_dataset_ && !params_.dataset.output_path.empty()) {
            try {
                std::vector<float> ema_cpu;
                std::vector<float> latest_cpu;
                if (heatmap->ema_loss_gpu.is_valid())
                    ema_cpu = heatmap->ema_loss_gpu.cpu().to_vector();
                if (heatmap->latest_loss_gpu.is_valid())
                    latest_cpu = heatmap->latest_loss_gpu.cpu().to_vector();

                struct CamLossRow {
                    int uid = -1;
                    int camera_id = -1;
                    std::string image_name;
                    float ema_loss = -1.0f;
                    float latest_loss = -1.0f;
                    std::optional<float> exposure_ev;
                };
                std::vector<CamLossRow> rows;
                std::vector<float> valid_ema;
                for (const auto& cam : train_dataset_->get_cameras()) {
                    if (!cam)
                        continue;
                    const auto slot_it = heatmap->uid_to_slot.find(cam->uid());
                    if (slot_it == heatmap->uid_to_slot.end())
                        continue;
                    const size_t slot = slot_it->second;
                    const float ema = slot < ema_cpu.size() ? ema_cpu[slot] : -1.0f;
                    const float lat = slot < latest_cpu.size() ? latest_cpu[slot] : -1.0f;
                    std::optional<float> ev;
                    if (const auto ev_it = uid_to_ev.find(cam->uid()); ev_it != uid_to_ev.end())
                        ev = ev_it->second;
                    rows.push_back({cam->uid(), cam->camera_id(), cam->image_name(), ema, lat, ev});
                    if (std::isfinite(ema) && ema >= 0.0f)
                        valid_ema.push_back(ema);
                }
                std::sort(rows.begin(), rows.end(), [](const CamLossRow& a, const CamLossRow& b) {
                    return a.ema_loss > b.ema_loss;
                });
                std::sort(valid_ema.begin(), valid_ema.end());

                nlohmann::json cameras_json = nlohmann::json::array();
                for (const auto& r : rows) {
                    nlohmann::json item = {
                        {"uid", r.uid},
                        {"camera_id", r.camera_id},
                        {"image_name", r.image_name},
                        {"ema_loss", r.ema_loss},
                        {"latest_loss", r.latest_loss},
                    };
                    if (r.exposure_ev)
                        item["exposure_ev"] = *r.exposure_ev;
                    cameras_json.push_back(std::move(item));
                }

                nlohmann::json out_doc = {
                    {"iteration", terminal_iteration},
                    {"camera_count", rows.size()},
                    {"valid_count", valid_ema.size()},
                    {"cameras", std::move(cameras_json)},
                };
                if (!valid_ema.empty()) {
                    const size_t vn = valid_ema.size();
                    out_doc["summary"] = {
                        {"min", valid_ema.front()},
                        {"p50", valid_ema[(vn - 1) / 2]},
                        {"p90", valid_ema[static_cast<size_t>(0.90 * static_cast<double>(vn - 1))]},
                        {"p95", valid_ema[static_cast<size_t>(0.95 * static_cast<double>(vn - 1))]},
                        {"max", valid_ema.back()},
                    };
                    std::string top_str;
                    const size_t top_n = std::min<size_t>(5, rows.size());
                    for (size_t i = 0; i < top_n; ++i) {
                        if (rows[i].ema_loss < 0.0f)
                            break;
                        if (!top_str.empty())
                            top_str += ", ";
                        top_str += std::format("{}={:.4f}", rows[i].image_name, rows[i].ema_loss);
                    }
                    LOG_INFO("Train camera EMA loss (n={}): min={:.4f} p50={:.4f} p90={:.4f} p95={:.4f} max={:.4f} | worst5: {}",
                             vn,
                             valid_ema.front(),
                             valid_ema[(vn - 1) / 2],
                             valid_ema[static_cast<size_t>(0.90 * static_cast<double>(vn - 1))],
                             valid_ema[static_cast<size_t>(0.95 * static_cast<double>(vn - 1))],
                             valid_ema.back(),
                             top_str);
                }

                std::error_code ec;
                geosun::splat::core::native_fs::create_directories(params_.dataset.output_path, ec);
                std::ofstream out;
                if (geosun::splat::core::open_file_for_write(params_.dataset.output_path / "train_camera_loss.json", out)) {
                    out << out_doc.dump(2) << '\n';
                }
            } catch (const std::exception& e) {
                LOG_WARN("Failed to write train_camera_loss.json: {}", e.what());
            }
        }
#else
        (void)terminal_iteration;
#endif
    }

    void Trainer::maybe_publish_camera_loss_heatmap(const int iter, const bool force) {
        const auto heatmap = getCameraLossHeatmap();
        if (!heatmap) {
            return;
        }

        if (heatmap->copy_in_flight) {
            cudaError_t status = force
                                     ? cudaEventSynchronize(heatmap->done_event)
                                     : cudaEventQuery(heatmap->done_event);
            if (status == cudaSuccess) {
                publish_camera_loss_heatmap_snapshot();
                heatmap->copy_in_flight = false;
            } else if (status != cudaErrorNotReady) {
                LOG_WARN("Camera-loss snapshot query failed: {}", cudaGetErrorString(status));
                heatmap->copy_in_flight = false;
                heatmap->dirty = true;
            }
        }

        // `nullptr` is a valid CUDA default stream, so only gate on actual work state here.
        if (!heatmap->dirty || heatmap->copy_in_flight) {
            return;
        }

        if (!force && (iter % CAMERA_LOSS_PUBLISH_INTERVAL) != 0) {
            return;
        }

        const size_t bytes = heatmap->camera_uids.size() * sizeof(float);

        if (const cudaError_t err = cudaEventRecord(heatmap->ready_event, heatmap->producer_stream);
            err != cudaSuccess) {
            LOG_WARN("Camera-loss ready event failed: {}", cudaGetErrorString(err));
            return;
        }
        if (const cudaError_t err = cudaStreamWaitEvent(heatmap->copy_stream, heatmap->ready_event, 0);
            err != cudaSuccess) {
            LOG_WARN("Camera-loss stream wait failed: {}", cudaGetErrorString(err));
            return;
        }
        if (const cudaError_t err = cudaMemcpyAsync(
                heatmap->ema_loss_stage_cpu.ptr<float>(),
                heatmap->ema_loss_gpu.ptr<float>(),
                bytes,
                cudaMemcpyDeviceToHost,
                heatmap->copy_stream);
            err != cudaSuccess) {
            LOG_WARN("Camera-loss async copy failed: {}", cudaGetErrorString(err));
            return;
        }
        if (const cudaError_t err = cudaEventRecord(heatmap->done_event, heatmap->copy_stream);
            err != cudaSuccess) {
            LOG_WARN("Camera-loss done event failed: {}", cudaGetErrorString(err));
            return;
        }

        heatmap->copy_in_flight = true;
        heatmap->dirty = false;

        if (force) {
            const cudaError_t status = cudaEventSynchronize(heatmap->done_event);
            if (status == cudaSuccess) {
                publish_camera_loss_heatmap_snapshot();
                heatmap->copy_in_flight = false;
            } else {
                LOG_WARN("Camera-loss snapshot sync failed: {}", cudaGetErrorString(status));
                heatmap->dirty = true;
            }
        }
    }

    namespace {
        // The split is drawn over every photo before this, so the day keeps the full run's held-out photos.
        void keep_capture_day(std::vector<std::shared_ptr<geosun::splat::core::Camera>>& cameras,
                              const std::unordered_map<int, geosun::splat::core::PhotoExif>& exif,
                              const std::chrono::local_days day) {
            const size_t photos = cameras.size();
            std::erase_if(cameras, [&](const auto& camera) {
                const auto found = exif.find(camera->photograph_uid());
                return found == exif.end() || capture_day(found->second) != day;
            });
            LOG_INFO("{} of the {} photos were taken on {}, {} of them held out", cameras.size(), photos,
                     format_capture_day(day), std::ranges::count_if(cameras, [](const auto& camera) {
                         return camera->split() == geosun::splat::core::CameraSplit::Eval;
                     }));
        }
    } // namespace

    std::expected<void, std::string> Trainer::initialize(const geosun::splat::core::param::TrainingParameters& params) {
        auto effective_params = params;
        if (const auto validation_error = effective_params.validate(); !validation_error.empty()) {
            return std::unexpected("Invalid training parameters: " + validation_error);
        }
        if (effective_params.optimization.gut_vis_opacity_entropy_reg > 0.0f &&
            !effective_params.optimization.use_error_map) {
            LOG_WARN("gut_vis_opacity_entropy_reg ({}) is inactive: requires use_error_map=true",
                     effective_params.optimization.gut_vis_opacity_entropy_reg);
        }
        if (effective_params.optimization.bg_mode == geosun::splat::core::param::BackgroundMode::Image) {
            if (effective_params.optimization.bg_image_path.empty()) {
                return std::unexpected(
                    "Image background mode requires a background image path");
            }
            std::error_code ec;
            if (!geosun::splat::core::native_fs::is_regular_file(
                    effective_params.optimization.bg_image_path, ec)) {
                return std::unexpected(std::format(
                    "Image background file does not exist or is not a regular file: '{}'",
                    geosun::splat::core::path_to_utf8(
                        effective_params.optimization.bg_image_path)));
            }
        }

        // Thread-safe initialization using mutex
        std::lock_guard<std::mutex> lock(init_mutex_);

        // Check again after acquiring lock (double-checked locking pattern)
        if (initialized_.load()) {
            LOG_INFO("Re-initializing trainer with new parameters");
            // Clean up existing state for re-initialization
            cleanup();
        }

        LOG_INFO("Initializing trainer with {} iterations", effective_params.optimization.iterations);

        // Engage the tight training bucket-cache budget in both CLI and GUI
        // before strategy/optimizer allocations commit long-lived tensors.
        geosun::splat::core::SizeBucketedPool::instance().set_training_active(true);

        try {
            params_ = std::move(effective_params);
            depth_anchor_seed_.reset();

            // Create DatasetConfig for geosun::splat::training::CameraDataset
            geosun::splat::training::DatasetConfig dataset_config;
            dataset_config.resize_factor = params.dataset.resize_factor;
            dataset_config.max_width = params.dataset.max_width;
            dataset_config.test_every = params.dataset.test_every;
            dataset_config.sharpen = params.dataset.loading_params.sharpen;

            // Get enabled cameras with images from the scene
            std::vector<std::shared_ptr<geosun::splat::core::Camera>> source_cameras;
            std::vector<std::shared_ptr<geosun::splat::core::Camera>> train_cameras;
            std::vector<std::shared_ptr<geosun::splat::core::Camera>> val_cameras;
            if (scene_) {
                source_cameras = scene_->getActiveCameras();
                if (source_cameras.empty()) {
                    return std::unexpected("Scene has no active cameras enabled for training");
                }
                std::erase_if(source_cameras, [](const auto& camera) {
                    return !camera || !camera->has_image();
                });
                if (source_cameras.empty()) {
                    return std::unexpected(
                        "Scene has no cameras with image files available for training");
                }

                if (params.overrides.has_dataset_key("test_every") ||
                    params.overrides.has_optimization_key("enable_eval") ||
                    params.overrides.has_optimization_key("eval_all") ||
                    !params.dataset.val_list_path.empty()) {
                    if (const auto split_res = assign_camera_train_val_splits(params, source_cameras); !split_res) {
                        return std::unexpected(split_res.error());
                    }
                }

                if (params.optimization.enable_eval && params.optimization.eval_all) {
                    for (const auto& camera : source_cameras)
                        camera->set_split(geosun::splat::core::CameraSplit::Train);
                }

                if (auto result = initialize_rolling_shutter(source_cameras); !result) {
                    return std::unexpected(result.error());
                }

                photograph_exif_.clear();
                const auto exif_start = std::chrono::steady_clock::now();
                auto exif = read_photograph_exif(source_cameras, params.dataset.data_path);
                for (size_t i = 0; i < source_cameras.size(); ++i)
                    photograph_exif_.emplace(source_cameras[i]->photograph_uid(), std::move(exif[i]));
                LOG_DEBUG("Read the EXIF of {} photographs in {:.1f} ms", photograph_exif_.size(),
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - exif_start).count());

                if (const auto day = params.dataset.capture_day) {
                    const size_t photos = source_cameras.size();
                    keep_capture_day(source_cameras, photograph_exif_, *day);
                    if (source_cameras.empty())
                        return std::unexpected(std::format("None of the {} photos was taken on {} (EXIF capture time)",
                                                           photos, format_capture_day(*day)));
                }

                train_frame_scale_ = camera_derived_frame_scale(source_cameras);
                legacy_view_uids_.clear();

                if (params.optimization.holds_out_eval_images()) {
                    for (const auto& camera : source_cameras) {
                        switch (camera->split()) {
                        case geosun::splat::core::CameraSplit::Train:
                            train_cameras.push_back(camera);
                            break;
                        case geosun::splat::core::CameraSplit::Eval:
                            val_cameras.push_back(camera);
                            break;
                        default:
                            assert(false && "Camera split must be Train or Eval");
                            break;
                        }
                    }
                    assert(train_cameras.size() + val_cameras.size() == source_cameras.size());
                }
            } else {
                return std::unexpected("No camera source available");
            }

            if (auto result = initialize_camera_loss_heatmap(source_cameras); !result) {
                return std::unexpected(result.error());
            }

            // Handle dataset split based on evaluation flag
            if (params.optimization.enable_eval && params.optimization.eval_all) {
                train_dataset_ = std::make_shared<CameraDataset>(
                    source_cameras, dataset_config, CameraDataset::Split::ALL);
                val_dataset_ = std::make_shared<CameraDataset>(
                    source_cameras, dataset_config, CameraDataset::Split::ALL);
                LOG_INFO("Training on all {} images and evaluating on them", train_dataset_->size());
            } else if (params.optimization.enable_eval) {
                train_dataset_ = std::make_shared<CameraDataset>(
                    train_cameras, dataset_config, CameraDataset::Split::ALL);
                val_dataset_ = std::make_shared<CameraDataset>(
                    val_cameras, dataset_config, CameraDataset::Split::ALL);
                if (train_dataset_->size() == 0) {
                    return std::unexpected("Evaluation split leaves no training images. Increase Test Every or disable evaluation.");
                }
                if (val_dataset_->size() == 0) {
                    return std::unexpected("Evaluation is enabled but the validation split is empty. Decrease Test Every or disable evaluation.");
                }
            } else {
                // Use all images for training
                train_dataset_ = std::make_shared<CameraDataset>(
                    source_cameras, dataset_config, CameraDataset::Split::ALL);
                val_dataset_ = nullptr;

                LOG_INFO("Using all {} images for training (no evaluation)",
                         train_dataset_->size());
            }

            train_dataset_size_ = train_dataset_->size();

            // If using Scene mode and no strategy yet, create one
            if (scene_ && !strategy_) {
                auto* model = scene_->getTrainingModel();
                if (!model) {
                    return std::unexpected("Scene has no training model set");
                }

                strategy_ = std::make_unique<MRNF>(*model);
                LOG_DEBUG("Created MRNF strategy from Scene model");
            }

            auto& splat = strategy_->get_model();

            const int max_cap = params.optimization.max_cap;
            if (max_cap > 0 && max_cap < splat.size()) {
                LOG_WARN("Max cap ({}) is less than initial splat count ({}), randomly selecting {} splats",
                         max_cap, splat.size(), max_cap);
                geosun::splat::core::random_choose(splat, max_cap);
                syncTrainingSceneTopology(scene_, splat);
            }

            if (params_.optimization.sb_lobes > 0) {
                if (!splat.has_spherical_beta()) {
                    splat.init_spherical_beta(params_.optimization.sb_lobes, params_.optimization.sb_min_beta);
                } else if (splat.get_sb_lobes() != params_.optimization.sb_lobes) {
                    return std::unexpected(std::format(
                        "Loaded model has {} Spherical Beta lobes, expected {}",
                        splat.get_sb_lobes(), params_.optimization.sb_lobes));
                }
            }

            // Re-initialize strategy with new parameters
            strategy_->set_training_dataset(train_dataset_);
            strategy_->initialize(get_runtime_optimization_params());
            apply_frozen_ranges_to_optimizer(
                splat,
                strategy_->get_optimizer(),
                params_.freeze_lr_scale);
            {
                std::unique_lock<std::shared_mutex> render_lock(render_mutex_);
                if (auto result = ensureModelTensorAllocatorStorage(splat, "strategy initialization"); !result) {
                    return std::unexpected(result.error());
                }
            }
            LOG_DEBUG("Strategy initialized");

            // Initialize bilateral grid if enabled
            calibration_correction_.reset();
            if (params_.optimization.calibration_correction) {
                if (auto result = initialize_calibration_correction(); !result)
                    return std::unexpected(std::string(result.error().user_message()));
            }
            skybox_.reset();
            clear_skybox_snapshot();
            if (auto result = initialize_bilateral_grid(); !result) {
                return std::unexpected(result.error());
            }

            // Initialize PPISP if enabled
            if (auto result = initialize_ppisp(); !result) {
                return std::unexpected(result.error());
            }

            // Validate masks if mask mode is enabled
            if (auto result = validate_masks(); !result) {
                return std::unexpected(result.error());
            }

            photometric_weights_.load(params_.dataset.data_path, train_dataset_->get_cameras());

            mask_solid_band_authored_ = false;
            if (!params_.dataset.data_path.empty()) {
                if (const auto bundle = geosun::splat::io::read_scene_bundle_cached(params_.dataset.data_path / "scene.dat");
                    bundle && *bundle) {
                    mask_solid_band_authored_ =
                        ((*bundle)->flags & geosun::splat::io::SceneBundle::kFlagHasSolidMaskBand) != 0;
                }
            }

            if (params_.optimization.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox) {
                auto& sky = ensure_skybox();
                if (!params_.resume_checkpoint.has_value() && train_dataset_) {
                    const auto prior_mode =
                        params_.optimization.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore
                            ? SkyPriorMaskMode::SegmentAndIgnore
                            : (params_.optimization.mask_mode == geosun::splat::core::param::MaskMode::Segment
                                   ? SkyPriorMaskMode::Segment
                                   : SkyPriorMaskMode::None);
                    const auto summary = sky.fit_parallax_prior(
                        train_dataset_->get_cameras(),
                        prior_mode,
                        params_.optimization.use_alpha_as_mask,
                        params_.optimization.invert_masks,
                        params_.optimization.mask_threshold,
                        !mask_solid_band_authored_);
                    mask_solid_band_authored_ = mask_solid_band_authored_ || summary.has_transition_mask_band;
                }
                publish_skybox_snapshot();
            }

            // Initialize background color tensor from params
            {
                const auto& bg_color = params.optimization.bg_color;
                background_ = geosun::splat::core::Tensor::empty({3}, geosun::splat::core::Device::CPU, geosun::splat::core::DataType::Float32);
                auto* bg_ptr = background_.ptr<float>();
                bg_ptr[0] = bg_color[0];
                bg_ptr[1] = bg_color[1];
                bg_ptr[2] = bg_color[2];
                background_ = background_.to(geosun::splat::core::Device::CUDA);
            }

            // Initialize image cache loader before any code path that calls getInstance()
            auto& cache_loader = geosun::splat::io::CacheLoader::getInstance(
                params_.dataset.loading_params.use_cpu_memory);
            cache_loader.update_cache_params(
                params_.dataset.loading_params.use_cpu_memory,
                train_dataset_size_,
                params_.dataset.loading_params.min_cpu_free_GB,
                params_.dataset.loading_params.min_cpu_free_memory_ratio,
                params_.dataset.loading_params.print_cache_status,
                params_.dataset.loading_params.print_status_freq_num);

            // Load background image if specified
            if (params.optimization.bg_mode == geosun::splat::core::param::BackgroundMode::Image &&
                !params.optimization.bg_image_path.empty()) {
                try {
                    auto& loader = geosun::splat::io::CacheLoader::getInstance();
                    geosun::splat::io::LoadParams load_params{
                        .resize_factor = 1,
                        .max_width = 0, // No max width limit
                        .cuda_stream = nullptr};
                    bg_image_base_ = loader.load_cached_image(params.optimization.bg_image_path, load_params);
                    if (bg_image_base_.device() != geosun::splat::core::Device::CUDA) {
                        bg_image_base_ = bg_image_base_.to(geosun::splat::core::Device::CUDA);
                    }
                    if (bg_image_base_.shape()[0] != 3) {
                        return std::unexpected(std::format(
                            "Image background must have 3 RGB channels (got {})",
                            bg_image_base_.shape()[0]));
                    } else {
                        LOG_INFO("Background image: {} [{}x{}]",
                                 geosun::splat::core::path_to_utf8(params.optimization.bg_image_path),
                                 bg_image_base_.shape()[2], bg_image_base_.shape()[1]);
                    }
                } catch (const std::exception& e) {
                    return std::unexpected(std::format(
                        "Failed to load image background '{}': {}",
                        geosun::splat::core::path_to_utf8(
                            params.optimization.bg_image_path),
                        e.what()));
                }
            }

            // Create progress bar based on headless flag
            if (params.optimization.headless) {
                progress_ = std::make_unique<TrainingProgress>(
                    get_total_iterations(),
                    /*update_frequency=*/100);
                LOG_DEBUG("Progress bar initialized for {} total iterations", get_total_iterations());
            }

            // Initialize the evaluator - it handles all metrics internally
            evaluator_ = std::make_unique<geosun::splat::training::MetricsEvaluator>(params_);
            if (lpips_weights_preparer_)
                evaluator_->set_lpips_weights_preparer(lpips_weights_preparer_);
            const glm::vec3 origin = scene_ ? scene_->getTrainingDataOrigin() : glm::vec3{0.0f};
            evaluator_->set_training_origin({origin.x, origin.y, origin.z});
            if (!params_.optimization.eval_mask.empty()) {
                auto installed = evaluator_->install_eval_mask_source({origin.x, origin.y, origin.z});
                if (!installed)
                    return std::unexpected(std::string(installed.error().user_message()));
                if (!*installed) {
                    if (const auto splat = geosun::splat::core::param::parse_eval_mask_points(params_.optimization.eval_mask)) {
                        auto cloud = scene_ ? scene_->getInitialPointCloud() : nullptr;
                        if (!cloud || !cloud->means.is_valid() || cloud->means.numel() == 0) {
                            auto reloaded = geosun::splat::training::loadInitialPointCloud(params_, origin);
                            if (!reloaded)
                                return std::unexpected(std::format("Evaluation mask 'points' needs the points training "
                                                                   "started from: {}",
                                                                   reloaded.error().user_message()));
                            cloud = std::move(*reloaded);
                        }
                        evaluator_->set_eval_points(geosun::splat::training::EvaluationPoints{
                            .means = cloud->means.to(geosun::splat::core::Device::CUDA).to(geosun::splat::core::DataType::Float32).contiguous(),
                            .radius = (*splat)[0],
                            .close = (*splat)[1]});
                        LOG_INFO("Evaluation mask: {} initial points, radius {} px, closed by {} px",
                                 cloud->means.shape()[0], (*splat)[0], (*splat)[1]);
                    } else if (geosun::splat::core::param::is_eval_mask_cropbox(params_.optimization.eval_mask)) {
                        const auto cropbox = scene_ ? geosun::splat::training::resolve_training_cropbox_geom(*scene_) : std::nullopt;
                        if (!cropbox)
                            return std::unexpected("Evaluation mask 'cropbox' needs an enabled crop box on the training model");
                        evaluator_->set_eval_mesh(geosun::splat::training::make_evaluation_box(
                            geosun::splat::training::training_cropbox_model_corners(*cropbox), cropbox->inverse));
                        LOG_INFO("Evaluation mask: crop box{}", cropbox->inverse ? " (inverted)" : "");
                    } else {
                        LOG_INFO("Evaluation mask: {}", params_.optimization.eval_mask);
                    }
                }
            }
            reset_evaluation_appearance();
            // Held-out views are scored with the sky the run learned behind them.
            evaluator_->set_background_image([this](const geosun::splat::core::Camera& reference,
                                                    const geosun::splat::core::Camera& render_camera) -> geosun::splat::core::Tensor {
                const auto& opt = params_.optimization;
                if (opt.bg_mode != geosun::splat::core::param::BackgroundMode::Skybox || !skybox_)
                    return {};
                // A reference composited over the solid background is scored against that background.
                if (opt.mask_mode == geosun::splat::core::param::MaskMode::None && opt.use_alpha_as_mask && reference.has_alpha())
                    return {};
                // A closed-scene black lock renders exact [0, 0, 0] everywhere; avoid allocating a full-res
                // sky buffer when the solid fallback background is already black.
                if (skybox_->is_closed_black() &&
                    opt.bg_color[0] == 0.0f && opt.bg_color[1] == 0.0f && opt.bg_color[2] == 0.0f) {
                    eval_skybox_bg_buffer_ = {};
                    return {};
                }
                skybox_->render(render_camera, eval_skybox_bg_buffer_);
                return eval_skybox_bg_buffer_;
            });
            LOG_DEBUG("Metrics evaluator initialized");

            // Resume from checkpoint if provided
            if (params_.resume_checkpoint.has_value()) {
                auto resume_result = load_checkpoint(*params_.resume_checkpoint);
                if (!resume_result) {
                    return std::unexpected(std::format("Failed to resume from checkpoint: {}", resume_result.error()));
                }
                LOG_INFO("Resumed training from checkpoint at iteration {}", *resume_result);
                if (params_.cropbox.has_value() && scene_) {
                    if (auto applied = applyTrainingCropBox(params_, *scene_); !applied) {
                        return std::unexpected(std::string(applied.error().user_message()));
                    }
                    refresh_cropbox_snapshot();
                }

                // Reload bg_image if checkpoint restored different settings
                if (params_.optimization.bg_mode == geosun::splat::core::param::BackgroundMode::Image &&
                    !bg_image_base_.is_valid()) {
                    if (params_.optimization.bg_image_path.empty()) {
                        return std::unexpected(
                            "Image background mode restored from checkpoint without a path");
                    }
                    std::error_code bg_path_error;
                    if (!geosun::splat::core::native_fs::is_regular_file(
                            params_.optimization.bg_image_path,
                            bg_path_error)) {
                        return std::unexpected(std::format(
                            "Checkpoint image background file does not exist or is not a regular file: '{}'",
                            geosun::splat::core::path_to_utf8(
                                params_.optimization.bg_image_path)));
                    }
                    try {
                        auto& loader = geosun::splat::io::CacheLoader::getInstance();
                        geosun::splat::io::LoadParams load_params{.resize_factor = 1, .max_width = 0, .cuda_stream = nullptr};
                        bg_image_base_ = loader.load_cached_image(params_.optimization.bg_image_path, load_params);
                        if (bg_image_base_.device() != geosun::splat::core::Device::CUDA) {
                            bg_image_base_ = bg_image_base_.to(geosun::splat::core::Device::CUDA);
                        }
                        if (bg_image_base_.shape()[0] != 3) {
                            return std::unexpected(std::format(
                                "Checkpoint image background must have 3 RGB channels (got {})",
                                bg_image_base_.shape()[0]));
                        } else {
                            LOG_INFO("Background image from checkpoint: {} [{}x{}]",
                                     geosun::splat::core::path_to_utf8(params_.optimization.bg_image_path),
                                     bg_image_base_.shape()[2], bg_image_base_.shape()[1]);
                        }
                    } catch (const std::exception& e) {
                        return std::unexpected(std::format(
                            "Failed to load checkpoint image background '{}': {}",
                            geosun::splat::core::path_to_utf8(
                                params_.optimization.bg_image_path),
                            e.what()));
                    }
                }
            }

            // Print configuration
            LOG_INFO("Strategy: {}", params.optimization.strategy);
            if (params.optimization.mask_mode != geosun::splat::core::param::MaskMode::None) {
                static constexpr const char* MASK_MODE_NAMES[] = {"none", "segment", "ignore", "segment_and_ignore", "alpha_consistent"};
                LOG_INFO("Mask mode: {}", MASK_MODE_NAMES[static_cast<int>(params.optimization.mask_mode)]);
            }
            if (current_iteration_ > 0) {
                LOG_INFO("Starting from iteration: {}", current_iteration_.load());
            }
            if (evaluator_->is_enabled()) {
        if (camera_light_grid_) {
            camera_light_grid_->log_eval_diagnostics("CameraLightGrid");
        }
        if (camera_veiling_glare_) {
            camera_veiling_glare_->log_eval_diagnostics();
        }
        if (bilateral_grid_ && params_.optimization.bilateral_grid_active()) {
            bilateral_grid_->log_eval_diagnostics("BilateralGrid");
        }

#ifndef GSPLAT_DELIVERY_MODE
                if (write_training_config_on_start_) {
                    evaluator_->write_training_config(params_);
                }
#endif
                std::string unreachable;
                for (const size_t step : geosun::splat::training::unreachable_eval_steps(
                         params_.optimization.eval_steps, static_cast<size_t>(get_total_iterations())))
                    unreachable += (unreachable.empty() ? "" : ", ") + geosun::splat::core::format_count(step);
                if (!unreachable.empty()) {
                    LOG_WARN("Evaluation steps beyond the last iteration {} never run: {}",
                             geosun::splat::core::format_count(get_total_iterations()), unreachable);
                }
            }

            initialized_ = true;
            roi_cropped_.store(false, std::memory_order_release);
            reset_perf_state();
            update_perf_memory_cache();

            return {};
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Failed to initialize trainer: {}", e.what()));
        }
    }

    Trainer::~Trainer() {
        shutdown();
        // The step measurement must not outlive the training that made it.
        geosun::splat::core::set_measured_frame_headroom_bytes(0);
        geosun::splat::core::SizeBucketedPool::instance().set_training_active(false);
    }

    void Trainer::prewarm_image_decoders() {
        if (image_decoder_warmup_.valid() || !scene_)
            return;
        const auto cameras = scene_->getActiveCameras();
        const bool uses_sidecars =
            params_.optimization.use_depth_loss ||
            params_.optimization.use_normal_loss ||
            params_.optimization.mask_mode != geosun::splat::core::param::MaskMode::None ||
            (params_.optimization.use_alpha_as_mask && scene_->imagesHaveAlpha());
        if (non_jpeg_ratio(cameras) > NON_JPEG_THRESHOLD ||
            !dataset_wants_gpu_jpeg_decode(cameras, params_.dataset.loading_params.use_16bit_color, uses_sidecars))
            return;
        image_decoder_warmup_ = std::async(std::launch::async, [] {
            return std::make_unique<geosun::splat::io::ImageDecoderWarmup>(JPEG_HOT_DECODER_POOL_SIZE);
        });
    }

    std::shared_ptr<geosun::splat::io::PipelinedImageLoader> Trainer::getActiveImageLoader() const {
        std::lock_guard<std::mutex> lock(active_image_loader_mutex_);
        return active_image_loader_;
    }

    Trainer::GTLoadConfigSnapshot Trainer::getGTLoadConfigSnapshot() const {
        std::lock_guard<std::mutex> lock(gt_load_config_mutex_);
        return gt_load_config_snapshot_;
    }

    std::shared_ptr<Trainer::CameraLossHeatmapState> Trainer::getCameraLossHeatmap() const {
        std::lock_guard<std::mutex> lock(camera_loss_heatmap_mutex_);
        return camera_loss_heatmap_;
    }

    void Trainer::setCameraLossHeatmap(std::shared_ptr<CameraLossHeatmapState> heatmap) {
        std::lock_guard<std::mutex> lock(camera_loss_heatmap_mutex_);
        camera_loss_heatmap_ = std::move(heatmap);
    }

    std::expected<void, std::string> Trainer::ensureModelTensorAllocatorStorage(
        geosun::splat::core::SplatData& model,
        const std::string_view reason) {
        if (!splat_tensor_allocator_) {
            return {};
        }

        if (auto result = geosun::splat::training::migrateTrainingModelToAllocator(
                params_, model, splat_tensor_allocator_);
            !result) {
            return std::unexpected(std::format(
                "Failed to keep training model in Vulkan-external storage after {}: {}",
                reason,
                result.error()));
        }
        return {};
    }

    std::expected<Trainer::CameraMetricsSnapshot, std::string> Trainer::computeCameraMetrics(
        geosun::splat::core::Camera& camera,
        const bool include_ssim,
        CameraMetricsAppearanceConfig appearance) {
        if (!initialized_.load() || !strategy_) {
            return std::unexpected("trainer is not initialized");
        }
        auto params = getParams();
        const auto gt_config = getGTLoadConfigSnapshot();
        params.dataset.resize_factor = gt_config.resize_factor;
        params.dataset.max_width = gt_config.max_width;
        const auto& opt_params = params.optimization;

        const auto cache_matches = [&camera, &gt_config, &opt_params](
                                       const CameraMetricsInputCacheEntry& entry) {
            return entry.camera_uid == camera.uid() &&
                   entry.image_path == camera.image_path() &&
                   entry.mask_path == camera.mask_path() &&
                   entry.gt_config.resize_factor == gt_config.resize_factor &&
                   entry.gt_config.max_width == gt_config.max_width &&
                   entry.gt_config.undistort == gt_config.undistort &&
                   entry.mask_mode == static_cast<int>(opt_params.mask_mode) &&
                   entry.use_alpha_as_mask == opt_params.use_alpha_as_mask &&
                   entry.invert_masks == opt_params.invert_masks &&
                   entry.mask_threshold == opt_params.mask_threshold &&
                   entry.undistort_prepared == camera.is_undistort_prepared() &&
                   entry.eval_space == static_cast<int>(opt_params.eval_space) &&
                   entry.eval_bit_depth == static_cast<int>(opt_params.eval_bit_depth) &&
                   entry.bg_color == opt_params.bg_color &&
                   entry.inputs.gt_image.is_valid();
        };

        EvaluationViewInputs cached_inputs;
        {
            std::lock_guard lock(camera_metrics_input_cache_mutex_);
            const auto entry = std::find_if(
                camera_metrics_input_cache_.begin(),
                camera_metrics_input_cache_.end(),
                cache_matches);
            if (entry != camera_metrics_input_cache_.end()) {
                entry->last_used = ++camera_metrics_input_cache_clock_;
                cached_inputs = entry->inputs;
            }
        }

        const cudaStream_t reader_stream = metrics_stream_ ? metrics_stream_
                                                           : geosun::splat::core::getCurrentCUDAStream();
        std::optional<geosun::splat::core::CUDAStreamGuard> metrics_guard;
        if (metrics_stream_)
            metrics_guard.emplace(metrics_stream_);

        const auto image_loader = getActiveImageLoader();
        auto prepared = prepare_evaluation_view(
            camera, params,
            [&](geosun::splat::core::Camera& render_camera, const float dilation_scale)
                -> geosun::splat::Result<EvaluationRenderResult> {
                const std::shared_lock lock(render_mutex_);
                // Exclude the non-refining optimizer writes for the metric read window
                // so the live model cannot be mutated mid-render.
                const std::shared_lock model_read_lock(model_access_mutex_);
                const geosun::splat::core::RasterizerMemoryArena::ScopedBeginFrameTimeout arena_timeout(100);
                try {
                    beginModelRead(reader_stream);
                } catch (const std::exception& e) {
                    // LFS-CENSUS-OK(empty-catch): converted into a typed evaluation error
                    return evaluation_error(std::format("metric read window unavailable: {}", e.what()),
                                            LFS_SOURCE_SITE_CURRENT());
                }

                RenderOutput output;
                geosun::splat::core::Tensor raw_image;
                try {
                    auto& model = strategy_->get_model();
                    auto& background = background_;
                    geosun::splat::core::Tensor metric_bg_image;
                    if (opt_params.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox && skybox_ &&
                        !(opt_params.mask_mode == geosun::splat::core::param::MaskMode::None &&
                          opt_params.use_alpha_as_mask && camera.has_alpha())) {
                        skybox_->render(render_camera, metric_bg_image);
                    }
                    output = gsplat_rasterize(
                        render_camera, model, background,
                        1.0f, params.optimization.mip_filter,
                        geosun::splat::core::param::is_eval_mask_depth(params.optimization.eval_mask)
                            ? GsplatRenderMode::RGB_D
                            : GsplatRenderMode::RGB,
                        true, true, metric_bg_image);
                    (void)dilation_scale;

                    raw_image = output.image;
                    if (appearance.enabled) {
                        output.image = applyPPISPForViewport(
                            output.image, render_camera.uid(), appearance.overrides);
                    }
                } catch (const std::exception& e) {
                    try {
                        endModelRead(reader_stream);
                    } catch (const std::exception& end_error) {
                        LOG_ERROR(
                            "computeCameraMetrics: reader-done record failed during degradation: {}",
                            end_error.what());
                    }
                    return evaluation_error(std::format("metric render unavailable: {}", e.what()),
                                            LFS_SOURCE_SITE_CURRENT());
                }
                try {
                    endModelRead(reader_stream);
                } catch (const std::exception& e) {
                    // LFS-CENSUS-OK(empty-catch): converted into a typed evaluation error
                    return evaluation_error(std::format("metric read-window close failed: {}", e.what()),
                                            LFS_SOURCE_SITE_CURRENT());
                }
                return EvaluationRenderResult{
                    .output = std::move(output),
                    .raw_image = std::move(raw_image)};
            },
            cached_inputs.gt_image.is_valid() ? &cached_inputs : nullptr,
            image_loader.get(),
            evaluator_ ? evaluator_->mask_sources() : geosun::splat::training::EvaluationMaskSources{});
        if (!prepared)
            return std::unexpected(std::string(prepared.error().detail()));

        if (!cached_inputs.gt_image.is_valid()) {
            std::lock_guard lock(camera_metrics_input_cache_mutex_);
            camera_metrics_input_cache_.push_back(CameraMetricsInputCacheEntry{
                .camera_uid = camera.uid(),
                .image_path = camera.image_path(),
                .mask_path = camera.mask_path(),
                .gt_config = gt_config,
                .mask_mode = static_cast<int>(opt_params.mask_mode),
                .use_alpha_as_mask = opt_params.use_alpha_as_mask,
                .invert_masks = opt_params.invert_masks,
                .mask_threshold = opt_params.mask_threshold,
                .undistort_prepared = camera.is_undistort_prepared(),
                .eval_space = static_cast<int>(opt_params.eval_space),
                .eval_bit_depth = static_cast<int>(opt_params.eval_bit_depth),
                .bg_color = opt_params.bg_color,
                .inputs = prepared->inputs,
                .last_used = ++camera_metrics_input_cache_clock_});
            while (camera_metrics_input_cache_.size() > 4) {
                const auto lru = std::min_element(
                    camera_metrics_input_cache_.begin(),
                    camera_metrics_input_cache_.end(),
                    [](const auto& lhs, const auto& rhs) {
                        return lhs.last_used < rhs.last_used;
                    });
                camera_metrics_input_cache_.erase(lru);
            }
        }

        auto gt_image = prepared->inputs.gt_image;
        auto mask = prepared->metric_mask;
        auto rendered = prepared->output.image;

        CameraMetricsSnapshot snapshot;
        snapshot.used_mask = mask.is_valid();

        try {
            const PSNR psnr_metric(1.0f);
            snapshot.psnr = psnr_metric.compute(rendered, gt_image, mask);

            if (include_ssim) {
                SSIM ssim_metric(true);
                snapshot.ssim = ssim_metric.compute_evaluation(
                    rendered, gt_image, mask, prepared->erode_ssim_mask, camera.image_name());
            }
        } catch (const std::exception& e) {
            return std::unexpected(e.what());
        }

        if (!std::isfinite(snapshot.psnr) ||
            (snapshot.ssim.has_value() && !std::isfinite(*snapshot.ssim))) {
            return std::unexpected("metric computation produced non-finite values");
        }

        return snapshot;
    }

    void Trainer::updateGTLoadConfigSnapshot() {
        GTLoadConfigSnapshot snapshot;
        if (train_dataset_) {
            snapshot.resize_factor = std::max(1, train_dataset_->get_resize_factor());
            snapshot.max_width = train_dataset_->get_max_width();

            for (const auto& cam : train_dataset_->get_cameras()) {
                if (cam && cam->is_undistort_prepared()) {
                    snapshot.undistort = true;
                    break;
                }
            }
        }

        std::lock_guard<std::mutex> lock(gt_load_config_mutex_);
        gt_load_config_snapshot_ = snapshot;
    }

    void Trainer::setActiveImageLoader(std::shared_ptr<geosun::splat::io::PipelinedImageLoader> loader) {
        std::lock_guard<std::mutex> lock(active_image_loader_mutex_);
        active_image_loader_ = std::move(loader);
    }

    void Trainer::clearActiveImageLoader() {
        if (strategy_) {
            strategy_->set_image_loader(nullptr);
        }
        setActiveImageLoader(nullptr);
    }

    void Trainer::shutdown() {
        if (shutdown_complete_.exchange(true)) {
            return;
        }

        LOG_DEBUG("Trainer shutdown");
        if (scene_ && scene_->liveModelMutex() == &render_mutex_) {
            scene_->setLiveModelMutex(nullptr);
        }
        stop_requested_ = true;

        geosun::splat::core::image_io::wait_for_pending_saves();

        if (callback_stream_) {
            LFS_CUDA_LOG_TEARDOWN(cudaStreamSynchronize(callback_stream_), callback_stream_,
                                  "shutdown: sync callback stream");
        }

        if (training_stream_) {
            LFS_CUDA_LOG_TEARDOWN(cudaStreamSynchronize(training_stream_), training_stream_,
                                  "shutdown: sync training stream");
        }

        if (metrics_stream_) {
            LFS_CUDA_LOG_TEARDOWN(cudaStreamSynchronize(metrics_stream_), metrics_stream_,
                                  "shutdown: sync metrics stream");
        }

        LFS_CUDA_LOG_TEARDOWN(cudaDeviceSynchronize(), nullptr, "shutdown: device sync");

        const bool exiting_headless = params_.optimization.headless;
        if (callback_stream_) {
            geosun::splat::core::CudaMemoryPool::instance().release_stream(callback_stream_);
        }

        if (metrics_stream_) {
            geosun::splat::core::CudaMemoryPool::instance().release_stream(metrics_stream_);
        }

        if (training_stream_) {
            geosun::splat::core::CudaMemoryPool::instance().release_stream(training_stream_);
        }

        if (strategy_) {
            strategy_->set_image_loader(nullptr);
        }
        background_ = {};
        bg_image_base_ = {};
        bg_image_cache_.clear();
        random_bg_buffer_ = {};
        sat_mask_buffer_ = {};
        camera_mean_luma_.clear();
        pipelined_mask_ = {};
        pipelined_depth_ = {};
        pipelined_normal_ = {};
        pipelined_prior_target_width_ = 0;
        pipelined_prior_target_height_ = 0;
        pipelined_depth_own_size_ = false;
        pipelined_normal_own_size_ = false;
        photometric_loss_ = {};
        loss_accumulator_ = {};
        depth_loss_scalar_ = {};
        depth_loss_grad_ = {};
        depth_loss_grad_alpha_ = {};
        depth_loss_partials_ = {};
        normal_loss_scalar_ = {};
        normal_loss_grad_ = {};
        normal_loss_partials_ = {};
        depth_distortion_grad_ = {};
        depth_distortion_s1_grad_ = {};
        median_depth_grad_ = {};
        free_space_limit_ = {};
        free_space_weight_ = {};
        behind_surface_limit_ = {};
        behind_surface_weight_ = {};
        normal_consistency_scalar_ = {};
        normal_consistency_partials_ = {};
        densification_ssim_workspace_ = {};
        densification_error_map_ = {};
        gut_view_compensation_ = {};
        gut_sky_nullspace_eligible_ = {};
        clearEdgeWeightCache();
        clear_thin_structure_cache();
        gradient_residual_workspace_ = {};
        strategy_.reset();
        bilateral_grid_.reset();
        camera_light_grid_.reset();
        camera_veiling_glare_.reset();
        camera_light_slot_map_.clear();
        global_depth_bounds_ready_ = false;
        camera_light_depth_guide_ = {};
        ppisp_.reset();
        calibration_correction_.reset();
        skybox_.reset();
        clear_skybox_snapshot();
        skybox_bg_buffer_ = {};
        legacy_solid_mask_ = {};
        mask_solid_band_authored_ = false;
        eval_skybox_bg_buffer_ = {};
        skybox_black_bg_ = {};
        ppisp_exif_exposure_mean_.reset();
        cached_dc_max_rgb_ = 1.0f;
        eval_ppisp_applied_.store(0);
        eval_ppisp_exif_.store(0);
        eval_ppisp_nearest_.store(0);
        last_morton_size_ = 0;
        last_morton_iter_ = 0;
        evaluator_.reset();
        progress_.reset();
        train_dataset_.reset();
        val_dataset_.reset();
        setCameraLossHeatmap(nullptr);
        setActiveImageLoader(nullptr);

        if (callback_stream_) {
            LFS_CUDA_LOG_STREAM_DESTROY(callback_stream_, "shutdown: destroy callback stream");
            callback_stream_ = nullptr;
        }
        callback_busy_ = false;

        if (metrics_stream_) {
            LFS_CUDA_LOG_STREAM_DESTROY(metrics_stream_, "shutdown: destroy metrics stream");
            metrics_stream_ = nullptr;
        }

        if (training_stream_) {
            destroySyncPrimitives();
            LFS_CUDA_LOG_STREAM_DESTROY(training_stream_, "shutdown: destroy training stream");
            training_stream_ = nullptr;
        }

        if (!exiting_headless) {
            // Never let a
            // poisoned CUDA context turn arena full_reset into std::terminate.
            try {
                geosun::splat::core::Tensor::trim_memory_pool();
            } catch (const std::exception& e) {
                LOG_ERROR("Trainer::shutdown trim_memory_pool failed (continuing): {}",
                          e.what());
            } catch (...) {
                LOG_ERROR("Trainer::shutdown trim_memory_pool failed (unknown; continuing)");
            }
            try {
                geosun::splat::core::GlobalArenaManager::instance().get_arena().full_reset();
            } catch (const std::exception& e) {
                LOG_ERROR("Trainer::shutdown arena full_reset failed (continuing): {}",
                          e.what());
            } catch (...) {
                LOG_ERROR("Trainer::shutdown arena full_reset failed (unknown; continuing)");
            }
            LFS_CUDA_LOG_TEARDOWN(cudaDeviceSynchronize(), nullptr,
                                  "shutdown: post-trim device sync");
        }
        LOG_DEBUG("GPU memory released");

        initialized_ = false;
        pause_requested_ = false;
        is_paused_ = false;
        {
            std::lock_guard<std::mutex> lock(params_mutex_);
            is_running_ = false;
        }
        training_complete_ = false;
    }

    void Trainer::setParams(const geosun::splat::core::param::TrainingParameters& params) {
        auto accepted = params;
        if (const auto validation_error = accepted.validate(); !validation_error.empty()) {
            LOG_ERROR("Rejected invalid training parameter update: {}", validation_error);
            return;
        }
        bool bg_image_path_changed = false;
        {
            std::lock_guard<std::mutex> lock(params_mutex_);
            if (is_running_.load(std::memory_order_acquire)) {
                pending_params_ = accepted;
                return;
            }
            const auto& current = pending_params_ ? *pending_params_ : params_;
            bg_image_path_changed =
                accepted.optimization.bg_image_path != current.optimization.bg_image_path;
            params_ = accepted;
            pending_params_.reset();
        }
        apply_param_side_effects(accepted, bg_image_path_changed);
    }

    void Trainer::set_lpips_weights_preparer(std::function<std::optional<core::nn::WeightFile>()> preparer) {
        lpips_weights_preparer_ = std::move(preparer);
        if (evaluator_)
            evaluator_->set_lpips_weights_preparer(lpips_weights_preparer_);
    }

    void Trainer::apply_pending_params_at_safe_point() {
        std::optional<geosun::splat::core::param::TrainingParameters> update;
        bool bg_image_path_changed = false;
        {
            std::lock_guard<std::mutex> lock(params_mutex_);
            if (!pending_params_) {
                return;
            }
            update = std::move(pending_params_);
            pending_params_.reset();
            bg_image_path_changed =
                update->optimization.bg_image_path != params_.optimization.bg_image_path;
            params_ = *update;
        }
        apply_param_side_effects(*update, bg_image_path_changed);
    }

    void Trainer::apply_param_side_effects(
        const geosun::splat::core::param::TrainingParameters& params,
        const bool bg_image_path_changed) {
        // Fit any newly created skybox prior outside render_mutex_ so image/mask disk I/O
        // does not stall the viewport render thread.
        std::unique_ptr<BackgroundSH> new_skybox;
        if (initialized_ && params.optimization.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox &&
            !skybox_ && train_dataset_) {
            new_skybox = std::make_unique<BackgroundSH>();
            const auto prior_mode =
                params.optimization.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore
                    ? SkyPriorMaskMode::SegmentAndIgnore
                    : (params.optimization.mask_mode == geosun::splat::core::param::MaskMode::Segment
                           ? SkyPriorMaskMode::Segment
                           : SkyPriorMaskMode::None);
            const auto summary = new_skybox->fit_parallax_prior(
                train_dataset_->get_cameras(),
                prior_mode,
                params.optimization.use_alpha_as_mask,
                params.optimization.invert_masks,
                params.optimization.mask_threshold,
                !mask_solid_band_authored_);
            mask_solid_band_authored_ = mask_solid_band_authored_ || summary.has_transition_mask_band;
        }

        // Metrics render under render_mutex_ shared and read background_ directly.
        // Publish the parameter-dependent tensors as one exclusive update.
        const std::unique_lock<std::shared_mutex> render_lock(render_mutex_);
        if (!params.optimization.calibration_correction)
            calibration_correction_.reset();
        else if (initialized_ && !calibration_correction_) {
            if (auto result = initialize_calibration_correction(); !result)
                LOG_ERROR("{}", result.error().user_message());
        }
        // A sky learned earlier in the run is kept when the mode switches away and back.
        if (initialized_ && params.optimization.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox) {
            if (!skybox_ && new_skybox)
                skybox_ = std::move(new_skybox);
            else
                (void)ensure_skybox();
            publish_skybox_snapshot();
        } else {
            skybox_bg_buffer_ = {};
            legacy_solid_mask_ = {};
            eval_skybox_bg_buffer_ = {};
        }
        const bool bg_mode_is_image =
            params.optimization.bg_mode == geosun::splat::core::param::BackgroundMode::Image;

        // Load/reload background image if needed
        if (bg_mode_is_image && bg_image_path_changed &&
            !params.optimization.bg_image_path.empty() &&
            geosun::splat::core::native_fs::exists(params.optimization.bg_image_path)) {
            try {
                auto& loader = geosun::splat::io::CacheLoader::getInstance();
                geosun::splat::io::LoadParams load_params{
                    .resize_factor = 1,
                    .max_width = 0,
                    .cuda_stream = nullptr};
                bg_image_base_ = loader.load_cached_image(params.optimization.bg_image_path, load_params);
                if (bg_image_base_.device() != geosun::splat::core::Device::CUDA) {
                    bg_image_base_ = bg_image_base_.to(geosun::splat::core::Device::CUDA);
                }
                clearBackgroundImageCache();
                if (bg_image_base_.shape()[0] != 3) {
                    LOG_WARN("Background image has {} channels, expected 3 (RGB)", bg_image_base_.shape()[0]);
                    bg_image_base_ = {};
                    std::lock_guard<std::mutex> lock(params_mutex_);
                    params_.optimization.bg_mode = geosun::splat::core::param::BackgroundMode::SolidColor;
                } else {
                    LOG_INFO("Background image: {} [{}x{}]",
                             geosun::splat::core::path_to_utf8(params.optimization.bg_image_path),
                             bg_image_base_.shape()[2], bg_image_base_.shape()[1]);
                }
            } catch (const std::exception& e) {
                LOG_WARN("Failed to load background image: {}", e.what());
                std::lock_guard<std::mutex> lock(params_mutex_);
                params_.optimization.bg_mode = geosun::splat::core::param::BackgroundMode::SolidColor;
            }
        }

        if (!bg_mode_is_image && (bg_image_base_.is_valid() || !bg_image_cache_.empty())) {
            clearBackgroundImageCache();
            bg_image_base_ = {};
        }

        // Update background color tensor if changed
        const auto& bg_color = params.optimization.bg_color;
        if (background_.is_valid()) {
            auto bg_cpu = geosun::splat::core::Tensor::empty({3}, geosun::splat::core::Device::CPU, geosun::splat::core::DataType::Float32);
            auto* bg_ptr = bg_cpu.ptr<float>();
            bg_ptr[0] = bg_color[0];
            bg_ptr[1] = bg_color[1];
            bg_ptr[2] = bg_color[2];
            background_ = bg_cpu.to(geosun::splat::core::Device::CUDA);
        }
    }

    TrainingProgress::Phase Trainer::get_progress_phase(const int iter) const {
        if (strategy_ && strategy_->is_refining(iter)) {
            return TrainingProgress::Phase::Refine;
        }

        return TrainingProgress::Phase::Train;
    }

    void Trainer::handle_control_requests(int iter, std::stop_token stop_token) {
        apply_pending_params_at_safe_point();

        // Check stop token first
        if (stop_token.stop_requested()) {
            stop_requested_ = true;
            return;
        }

        // Handle pause/resume
        if (pause_requested_.load() && !is_paused_.load()) {
            if (strategy_) {
                std::unique_lock<std::shared_mutex> model_write_lock(model_access_mutex_);
                waitForModelReaders();
                strategy_->get_optimizer().flush_lazy_steps();
                recordParamsReady();
            }
            is_paused_ = true;
            if (progress_) {
                progress_->pause();
            }
            if (on_paused_) {
                on_paused_(get_progress_iteration());
            }
            // B3: the previous step is complete; release the production loss arena.
            photometric_loss_.arena().reset();
            resize_rasterizer_arena_at_boundary("B3 pause", true);
            LOG_INFO("Training paused at iteration {}", get_progress_iteration());
            geosun::splat::diagnostics::VramProfiler::instance().mark("training_pause");
            LOG_DEBUG("Click 'Resume Training' to continue.");
        } else if (!pause_requested_.load() && is_paused_.load()) {
            is_paused_ = false;
            if (progress_) {
                progress_->resume(
                    iter,
                    current_loss_.load(),
                    static_cast<int>(reported_gaussian_count(strategy_->get_model())),
                    get_progress_phase(iter));
            }
            LOG_INFO("Training resumed at iteration {}", iter);
            geosun::splat::diagnostics::VramProfiler::instance().mark("training_resume");
        }

        // Handle stop request - this permanently stops training
        if (stop_requested_.load()) {
            // B3: no new forward work will consume these views.
            photometric_loss_.arena().reset();
            LOG_INFO("Stopping training permanently at iteration {}...", iter);
            geosun::splat::diagnostics::VramProfiler::instance().mark("training_stop");
        }
    }

    bool Trainer::service_evaluation_controls(int iteration, std::stop_token stop_token) {
        if (!pause_requested_.load(std::memory_order_acquire) &&
            !stop_requested_.load(std::memory_order_acquire) &&
            !stop_token.stop_requested()) {
            return true;
        }

        handle_control_requests(iteration, stop_token);
        while (is_paused_.load(std::memory_order_acquire) &&
               !stop_requested_.load(std::memory_order_acquire) &&
               !stop_token.stop_requested()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            handle_control_requests(iteration, stop_token);
        }
        return !stop_requested_.load(std::memory_order_acquire) &&
               !stop_token.stop_requested();
    }

    void Trainer::reset_perf_state() noexcept {
        active_timing_slot_ = -1;
        timing_slot_head_ = 0;
        densify_total_ms_ = 0.0;
        for (auto& slot : timing_slots_) {
            slot.iter = 0;
            slot.in_flight = false;
            slot.has_bwd = false;
            slot.has_densify = false;
        }
        wall_step_ms_ema_.store(0.0, std::memory_order_relaxed);
        prefetch_wait_ms_ema_.store(0.0, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(perf_mutex_);
        perf_cache_ = PerfSnapshot{};
        latest_loss_terms_ = LossTermsSnapshot{};
    }

    void Trainer::record_timing_event(cudaEvent_t ev) const noexcept {
        if (ev && training_stream_) {
            (void)cudaEventRecord(ev, training_stream_);
        }
    }

    void Trainer::record_timing_bwd_start() noexcept {
        if (active_timing_slot_ >= 0 && timing_events_ready_) {
            auto& slot = timing_slots_[static_cast<size_t>(active_timing_slot_)];
            record_timing_event(slot.bwd_start);
            slot.has_bwd = true;
        }
    }

    void Trainer::record_timing_bwd_end() noexcept {
        if (active_timing_slot_ >= 0 && timing_events_ready_) {
            auto& slot = timing_slots_[static_cast<size_t>(active_timing_slot_)];
            if (slot.has_bwd) {
                record_timing_event(slot.bwd_end);
            }
        }
    }

    void Trainer::record_timing_densify_start() noexcept {
        if (active_timing_slot_ >= 0 && timing_events_ready_) {
            auto& slot = timing_slots_[static_cast<size_t>(active_timing_slot_)];
            record_timing_event(slot.densify_start);
            slot.has_densify = true;
        }
    }

    void Trainer::record_timing_densify_end() noexcept {
        if (active_timing_slot_ >= 0 && timing_events_ready_) {
            auto& slot = timing_slots_[static_cast<size_t>(active_timing_slot_)];
            if (slot.has_densify) {
                record_timing_event(slot.densify_end);
            }
        }
    }

    void Trainer::poll_step_timing_ring() {
        if (!timing_events_ready_) {
            return;
        }
        auto safe_elapsed = [](cudaEvent_t a, cudaEvent_t b) noexcept -> float {
            if (!a || !b) {
                return 0.0f;
            }
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess || !std::isfinite(ms)) {
                return 0.0f;
            }
            return std::max(0.0f, ms);
        };
        for (auto& slot : timing_slots_) {
            if (!slot.in_flight || !slot.end) {
                continue;
            }
            // Strictly non-blocking observer: never call cudaEventSynchronize on the hot path.
            const cudaError_t q = cudaEventQuery(slot.end);
            if (q == cudaErrorNotReady) {
                continue;
            }
            if (q != cudaSuccess) {
                slot.in_flight = false;
                continue;
            }
            const float fwd_ms = safe_elapsed(slot.start, slot.fwd_end);
            const float loss_ms = slot.has_bwd
                                      ? safe_elapsed(slot.fwd_end, slot.bwd_start)
                                      : safe_elapsed(slot.fwd_end, slot.end);
            const float bwd_ms = slot.has_bwd ? safe_elapsed(slot.bwd_start, slot.bwd_end) : 0.0f;
            const float densify_ms = slot.has_densify ? safe_elapsed(slot.densify_start, slot.densify_end) : 0.0f;
            const float post_bwd_ms = slot.has_bwd ? safe_elapsed(slot.bwd_end, slot.end) : 0.0f;
            const float optim_ms = std::max(0.0f, post_bwd_ms - densify_ms);
            const float total_ms = safe_elapsed(slot.start, slot.end);
            const int sample_iter = slot.iter;
            const bool sampled_densify = slot.has_densify;
            slot.in_flight = false;

            std::lock_guard<std::mutex> lock(perf_mutex_);
            constexpr float kEmaAlpha = 0.2f;
            if (!perf_cache_.timing_valid || perf_cache_.sample_count == 0) {
                perf_cache_.raster_fwd_ms = fwd_ms;
                perf_cache_.loss_ms = loss_ms;
                perf_cache_.raster_bwd_ms = bwd_ms;
                perf_cache_.optim_ms = optim_ms;
                perf_cache_.densify_ms = densify_ms;
                perf_cache_.total_ms = total_ms;
            } else {
                auto ema = [](float prev, float cur) noexcept {
                    return prev + kEmaAlpha * (cur - prev);
                };
                perf_cache_.raster_fwd_ms = ema(perf_cache_.raster_fwd_ms, fwd_ms);
                perf_cache_.loss_ms = ema(perf_cache_.loss_ms, loss_ms);
                perf_cache_.raster_bwd_ms = ema(perf_cache_.raster_bwd_ms, bwd_ms);
                perf_cache_.optim_ms = ema(perf_cache_.optim_ms, optim_ms);
                if (sampled_densify) {
                    perf_cache_.densify_ms = perf_cache_.densify_count > 0
                                                 ? ema(perf_cache_.densify_ms, densify_ms)
                                                 : densify_ms;
                }
                perf_cache_.total_ms = ema(perf_cache_.total_ms, total_ms);
            }
            if (sampled_densify) {
                perf_cache_.last_densify_ms = densify_ms;
                ++perf_cache_.densify_count;
                densify_total_ms_ += static_cast<double>(densify_ms);
            }
            if (sample_iter > 0) {
                perf_cache_.densify_amortized_ms =
                    static_cast<float>(densify_total_ms_ / static_cast<double>(sample_iter));
            }
            perf_cache_.timing_valid = true;
            perf_cache_.sample_iter = sample_iter;
            ++perf_cache_.sample_count;
        }
    }

    void Trainer::update_perf_memory_cache() {
        uint64_t model_bytes = 0;
        uint64_t optimizer_bytes = 0;
        uint64_t arena_bytes = 0;
        uint64_t arena_peak_bytes = 0;
        uint64_t prefetch_gpu_bytes = 0;
        uint64_t prefetch_ram_bytes = 0;
        int64_t splat_count = 0;

        if (strategy_) {
            const auto& model = strategy_->get_model();
            const auto& opt = strategy_->get_optimizer();
            const auto ledger = compute_training_state_ledger(model, &opt);
            model_bytes = static_cast<uint64_t>(ledger.params_bytes + ledger.densify_aux_bytes);
            optimizer_bytes = static_cast<uint64_t>(ledger.optimizer_bytes + ledger.gradients_or_helpers_bytes);
            splat_count = static_cast<int64_t>(ledger.live_splats);
        }
        if (auto* arena = geosun::splat::core::GlobalArenaManager::instance().try_get_arena()) {
            const auto info = arena->get_memory_info();
            arena_bytes = static_cast<uint64_t>(info.arena_capacity);
            arena_peak_bytes = static_cast<uint64_t>(info.peak_usage);
        }
        if (const auto loader = getActiveImageLoader()) {
            const auto gpu_st = loader->get_gpu_memory_stats();
            prefetch_gpu_bytes = static_cast<uint64_t>(
                gpu_st.output_image_bytes + gpu_st.output_mask_bytes +
                gpu_st.pending_image_bytes + gpu_st.pending_mask_bytes);
            const auto st = loader->get_stats();
            prefetch_ram_bytes = static_cast<uint64_t>(st.jpeg_cache_bytes);
        }

        std::lock_guard<std::mutex> lock(perf_mutex_);
        perf_cache_.valid = true;
        perf_cache_.model_bytes = model_bytes;
        perf_cache_.optimizer_bytes = optimizer_bytes;
        perf_cache_.arena_bytes = arena_bytes;
        perf_cache_.arena_peak_bytes = arena_peak_bytes;
        perf_cache_.prefetcher_gpu_bytes = prefetch_gpu_bytes;
        perf_cache_.prefetcher_ram_cache_bytes = prefetch_ram_bytes;
        perf_cache_.splat_count = splat_count;
        perf_cache_.is_roi_cropped = roi_cropped_.load(std::memory_order_acquire);
    }

    PerfSnapshot Trainer::perf_snapshot() const noexcept {
        PerfSnapshot snap{};
        {
            std::lock_guard<std::mutex> lock(perf_mutex_);
            snap = perf_cache_;
        }
        snap.wall_step_ms = wall_step_ms_ema_.load(std::memory_order_relaxed);
        snap.prefetch_wait_ms = prefetch_wait_ms_ema_.load(std::memory_order_relaxed);
        snap.is_roi_cropped = roi_cropped_.load(std::memory_order_acquire);
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (initialized_.load(std::memory_order_acquire)) {
            (void)geosun::splat::core::bind_active_cuda_device();
            if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
                snap.valid = true;
                snap.cuda_free_bytes = static_cast<uint64_t>(free_bytes);
                snap.cuda_total_bytes = static_cast<uint64_t>(total_bytes);
                const uint64_t used_bytes =
                    snap.cuda_total_bytes >= snap.cuda_free_bytes ? (snap.cuda_total_bytes - snap.cuda_free_bytes) : 0;
                const uint64_t accounted = snap.model_bytes + snap.optimizer_bytes + snap.arena_bytes;
                snap.other_bytes = used_bytes > accounted ? (used_bytes - accounted) : 0;
            }
        }
        return snap;
    }

    LossTermsSnapshot Trainer::latest_loss_terms() const noexcept {
        std::lock_guard<std::mutex> lock(perf_mutex_);
        return latest_loss_terms_;
    }

    geosun::splat::Result<Trainer::StepDisposition> Trainer::train_step(
        int iter,
        geosun::splat::core::Camera* cam,
        geosun::splat::core::Tensor gt_image,
        std::stop_token stop_token) {
        const FrameVramProbe vram_probe(iter);
        StepPhase current_phase = StepPhase::Forward;
        bool persistent_commit = false;
        bool refine_undone = false;
        const int prof_start = params_.optimization.profile_start_iter;
        const int prof_stop = params_.optimization.profile_stop_iter;
        const bool profile_window_active =
            prof_start >= 0 && prof_stop > prof_start && iter >= prof_start && iter < prof_stop;
        if (iter == prof_start)
            cudaProfilerStart();
        if (iter == prof_stop)
            cudaProfilerStop();
        NvtxIterationGuard nvtx_iter_guard;
        if (profile_window_active) {
            char range_name[32];
            std::snprintf(range_name, sizeof(range_name), "train_step:%d", iter);
            nvtxRangePushA(range_name);
            nvtx_iter_guard.active = true;
        }
        auto result = [&]() -> geosun::splat::Result<StepDisposition> {
            try {
                LFS_VRAM_SCOPE("train.step");
                LOG_VRAM_DIFF("train.step");
                if (live_vram_profiler_enabled()) {
                    auto& profiler = geosun::splat::diagnostics::VramProfiler::instance();
                    profiler.beginIteration(iter);
                    profiler.sampleCudaMemory();
                }

                if (cam->camera_model_type() == core::CameraModelType::ORTHO) {
                    return geosun::splat::make_error(geosun::splat::ErrorInit{
                        .code = geosun::splat::ErrorCode::InvalidArgument,
                        .domain = geosun::splat::ErrorDomain::Training,
                        .user_message = "Training on cameras with ortho model is not supported yet.",
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    });
                }

                current_iteration_ = iter;

                handle_control_requests(iter, stop_token);

                if (on_iteration_start_)
                    on_iteration_start_();
                apply_pending_params_at_safe_point();

                waitForModelReaders();

                refresh_cropbox_snapshot();
                if (cropbox_ && !cropbox_bounds_logged_) {
                    cropbox_bounds_logged_ = true;
                    LOG_INFO("Training cropbox active: min=({:.3f},{:.3f},{:.3f}) max=({:.3f},{:.3f},{:.3f}) inverse={} crop_on_finish={} loss_weight={:.3f} lr_scale={:.3f} growth_inside={:.2f}",
                             cropbox_->min.x, cropbox_->min.y, cropbox_->min.z,
                             cropbox_->max.x, cropbox_->max.y, cropbox_->max.z,
                             cropbox_->inverse, params_.optimization.crop_to_cropbox,
                             params_.optimization.cropbox_loss_weight, params_.optimization.cropbox_lr_scale,
                             params_.optimization.cropbox_growth_inside);
                }
                if (strategy_) {
                    auto& optimizer = strategy_->get_optimizer();
                    if (strategy_->is_refining(iter)) {
                        install_cropbox_score_damping(strategy_->get_model(), optimizer);
                    } else {
                        if (optimizer.crop_score_mask().is_valid())
                            optimizer.set_crop_score_mask({});
                        if (optimizer.crop_roi_rows().is_valid())
                            optimizer.set_crop_roi_rows({}, params_.optimization.cropbox_growth_inside);
                    }
                }

                if (stop_requested_.load() || stop_token.stop_requested()) {
                    is_paused_ = false;
                    current_iteration_ = std::max(0, iter - 1);
                    return StepDisposition::Stop;
                }

                while (is_paused_.load() && !stop_requested_.load() && !stop_token.stop_requested()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    handle_control_requests(iter, stop_token);
                }

                if (stop_requested_.load() || stop_token.stop_requested()) {
                    is_paused_ = false;
                    current_iteration_ = std::max(0, iter - 1);
                    return StepDisposition::Stop;
                }

                TrainStepContext ctx;
                ctx.iter = iter;
                ctx.cam = cam;
                ctx.gt_image = std::move(gt_image);
                ctx.stop_token = stop_token;
                ctx.current_phase = &current_phase;
                ctx.persistent_commit = &persistent_commit;
                ctx.refine_undone = &refine_undone;
                ctx.step_params_ptr = &params_.optimization;
                ctx.gaussian_optimizer = &strategy_->get_optimizer();

                // Read-only, non-blocking CUDA Event step timing observer.
                poll_step_timing_ring();
                active_timing_slot_ = -1;
                const bool eval_due_this_step =
                    evaluator_ && evaluator_->is_enabled() &&
                    evaluator_->should_evaluate(iter, get_total_iterations());
                const bool should_sample_timing =
                    timing_events_ready_ && !eval_due_this_step &&
                    (iter == 1 || (iter % 5 == 0) || (strategy_ && strategy_->is_refining(iter)));
                if (should_sample_timing) {
                    const size_t candidate = timing_slot_head_ % TIMING_RING;
                    if (!timing_slots_[candidate].in_flight) {
                        auto& slot = timing_slots_[candidate];
                        slot.iter = iter;
                        slot.has_bwd = false;
                        slot.has_densify = false;
                        active_timing_slot_ = static_cast<int>(candidate);
                        timing_slot_head_ = (candidate + 1) % TIMING_RING;
                    }
                }
                auto timing_slot_guard = makeScopeGuard([this] { active_timing_slot_ = -1; });

                if (auto bg_res = execute_step_prepare_background(ctx); !bg_res) {
                    return std::move(bg_res).error();
                }
                execute_step_prepare_regularization(ctx);

                {
                    nvtxRangePush("rasterize");
                    auto rasterize_nvtx_guard = makeScopeGuard([] { nvtxRangePop(); });
                    if (active_timing_slot_ >= 0) {
                        record_timing_event(timing_slots_[static_cast<size_t>(active_timing_slot_)].start);
                    }
                    if (auto fwd_res = execute_step_render_tile(ctx); !fwd_res) {
                        return std::move(fwd_res).error();
                    }
                    if (active_timing_slot_ >= 0) {
                        record_timing_event(timing_slots_[static_cast<size_t>(active_timing_slot_)].fwd_end);
                    }
                    auto tile_context_guard = makeScopeGuard([this, &ctx]() {
                        ctx.cleanup_tile_context(*this);
                    });
                    loss_step_scratch_ = begin_gsplat_loss_phase(*ctx.gsplat_ctx);
                    photometric_loss_.arena().bind_step_scratch(loss_step_scratch_);
                    execute_step_roi_and_wedges(ctx);

                    current_phase = StepPhase::Loss;
                    if (auto loss_res = execute_step_normal_tile_loss_and_backward(ctx); !loss_res) {
                        return std::move(loss_res).error();
                    }
                }
                if (ctx.update_gaussians_this_iter && strategy_) {
                    strategy_->post_render(iter, ctx.r_output);
                }

                if (ctx.learning_fit && ctx.tiles_processed > 0)
                    ctx.learning_fit->update();
                if (calibration_correction_ && ctx.step_params().calibration_correction &&
                    CalibrationCorrection::report_due(iter, get_total_iterations(),
                                                      ctx.step_params().calibration_correction_start_iteration()))
                    calibration_correction_->report(iter);
                if (ctx.tiles_processed == 0) {
                    if (auto degenerate = check_invisible_iteration(iter))
                        return std::move(*degenerate);
                    LOG_DEBUG("Skipping iteration {} - no visible primitives", iter);
                    return iter < get_total_iterations() && !stop_requested_.load() && !stop_token.stop_requested()
                               ? StepDisposition::Continue
                               : StepDisposition::Stop;
                }
                invisible_iteration_streak_ = 0;

                if (ctx.tiles_processed > 0) {
                    update_camera_loss_heatmap(*cam, loss_accumulator_);
                    maybe_publish_camera_loss_heatmap(iter);
                }

                if (auto commit_res = execute_step_regularize_and_commit(ctx); !commit_res) {
                    return std::move(commit_res).error();
                }

                if (active_timing_slot_ >= 0) {
                    auto& slot = timing_slots_[static_cast<size_t>(active_timing_slot_)];
                    record_timing_event(slot.end);
                    slot.in_flight = true;
                    active_timing_slot_ = -1;
                    update_perf_memory_cache();
                }

                if (live_vram_profiler_enabled() && strategy_) {
                    record_splat_vram_breakdown(strategy_->get_model());
                    record_optimizer_vram_breakdown(*ctx.gaussian_optimizer);
                    publish_training_state_ledger(strategy_->get_model(), ctx.gaussian_optimizer);
                    geosun::splat::diagnostics::VramProfiler::instance().sampleCudaMemory();
                }

                if (iter < get_total_iterations() && !stop_requested_.load() && !stop_token.stop_requested()) {
                    return StepDisposition::Continue;
                }
                return StepDisposition::Stop;
            } catch (const geosun::splat::Exception& e) {
                return e.error();
            } catch (const geosun::splat::core::MemoryAllocationError& e) {
                return geosun::splat::core::to_error(e.failure(), LFS_SOURCE_SITE_CURRENT());
            } catch (const std::exception& e) {
                return geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::Internal,
                    .domain = geosun::splat::ErrorDomain::Training,
                    .user_message = "Training step failed.",
                    .detail = std::format("Training step failed: {}", e.what()),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
        }();

        if (!result) {
            const auto phase_name = [](const StepPhase phase) constexpr -> std::string_view {
                switch (phase) {
                case StepPhase::AcquireData: return "AcquireData";
                case StepPhase::Forward: return "Forward";
                case StepPhase::Loss: return "Loss";
                case StepPhase::Backward: return "Backward";
                case StepPhase::OptimizerCommit: return "OptimizerCommit";
                case StepPhase::RefinementCommit: return "RefinementCommit";
                case StepPhase::Publish: return "Publish";
                case StepPhase::TerminalCleanup: return "TerminalCleanup";
                }
                return "Unknown";
            };
            failed_step_ = MutationStamp{static_cast<std::uint64_t>(iter), mutation_epoch_,
                                         current_phase, persistent_commit, refine_undone};
            geosun::splat::SmallFields fields;
            fields.add("iteration", static_cast<std::int64_t>(iter))
                .add("mutation_epoch", static_cast<std::int64_t>(mutation_epoch_))
                .add("step_phase", phase_name(current_phase))
                .add("persistent_commit", persistent_commit)
                .add("refine_undone", refine_undone);
            return std::move(result).error().with_context(
                "train_step", LFS_SOURCE_SITE_CURRENT(), std::move(fields));
        }
        return result;
    }
    EvalMetrics Trainer::evaluate_model(const int iteration, geosun::splat::io::PipelinedImageLoader* image_loader,
                                        std::function<bool()> on_view_boundary,
                                        const bool write_summary) {
        strategy_->get_optimizer().flush_lazy_steps();
        return evaluator_->evaluate(iteration, strategy_->get_model(), val_dataset_, background_, image_loader,
                                    std::move(on_view_boundary), write_summary);
    }

    void Trainer::evaluate_at(const int iteration, std::stop_token stop_token) {
        evaluator_->print_evaluation_header(iteration);
        geosun::splat::diagnostics::VramProfiler::instance().mark("evaluation");
        eval_ppisp_applied_.store(0);
        eval_ppisp_exif_.store(0);
        eval_ppisp_nearest_.store(0);
        const auto evaluation_image_loader = getActiveImageLoader();
        evaluation_active_.store(true, std::memory_order_release);
        auto evaluation_guard = makeScopeGuard([this] {
            evaluation_active_.store(false, std::memory_order_release);
        });
        auto metrics = evaluate_model(iteration,
                                      evaluation_image_loader.get(),
                                      [this, iteration, stop_token] {
                                          return service_evaluation_controls(iteration, stop_token);
                                      },
                                      write_eval_summary_on_eval_);
        service_evaluation_controls(iteration, stop_token);
        if (metrics.cancelled) {
            LOG_INFO("Evaluation stopped at iteration {}", iteration);
            photometric_loss_.arena().shrink_to_required();
            return;
        }
        if (!metrics.valid) {
            auto error = geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::FailedPrecondition,
                .domain = geosun::splat::ErrorDomain::Training,
                .user_message = "Evaluation produced no valid metrics.",
                .detail = std::format(
                    "Evaluation at iteration {} skipped every view or produced no valid metric values",
                    iteration),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
            LOG_ERROR("{}", geosun::splat::format_for_developer(error));
            if (!deferred_evaluation_error_)
                deferred_evaluation_error_ = std::move(error);
        }
        log_eval_appearance();
        LOG_INFO("{}", metrics.to_string());
        for (const auto& line : metrics.mask_set_summaries())
            LOG_INFO("{}", line);
        const bool was_valid = metrics.valid;
        {
            std::lock_guard<std::mutex> lock(latest_evaluation_mutex_);
            latest_evaluation_ = metrics;
        }
        if (was_valid && evaluation_callback_) {
            evaluation_callback_(metrics);
        }
        photometric_loss_.arena().shrink_to_required();
    }

    geosun::splat::Status Trainer::evaluate_current_model() {
        return evaluate_current_model({}, /*save_report=*/true, nullptr, /*write_summary=*/true);
    }

    geosun::splat::Status Trainer::evaluate_current_model(
        std::stop_token stop_token,
        const bool save_report,
        std::optional<EvalMetrics>* metrics_out,
        const bool write_summary) {
        (void)geosun::splat::core::bind_active_cuda_device();
        if (!evaluator_ || !evaluator_->is_enabled()) {
            return geosun::splat::Status::failure(geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::FailedPrecondition,
                .domain = geosun::splat::ErrorDomain::Training,
                .user_message = "Evaluation is not enabled.",
                .detail = "evaluate_current_model needs a trainer initialized with evaluation enabled",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        if (!val_dataset_ || val_dataset_->size() == 0) {
            return geosun::splat::Status::failure(geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::FailedPrecondition,
                .domain = geosun::splat::ErrorDomain::Training,
                .user_message = "No evaluation views available.",
                .detail = "evaluate_current_model has an empty validation dataset",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        deferred_evaluation_error_.reset();
        const int eval_iter = get_progress_iteration();
        evaluator_->print_evaluation_header(eval_iter);
        geosun::splat::diagnostics::VramProfiler::instance().mark("evaluation");
        eval_ppisp_applied_.store(0);
        eval_ppisp_exif_.store(0);
        eval_ppisp_nearest_.store(0);
        const auto evaluation_image_loader = getActiveImageLoader();
        evaluation_active_.store(true, std::memory_order_release);
        auto evaluation_guard = makeScopeGuard([this] {
            evaluation_active_.store(false, std::memory_order_release);
        });
        auto metrics = evaluate_model(eval_iter,
                                      evaluation_image_loader.get(),
                                      [stop_token] {
                                          return !stop_token.stop_requested();
                                      },
                                      write_summary);
        if (metrics.cancelled) {
            LOG_INFO("Evaluation cancelled at iteration {}", eval_iter);
            if (metrics_out) {
                *metrics_out = std::move(metrics);
            }
            photometric_loss_.arena().shrink_to_required();
            return {};
        }
        if (!metrics.valid) {
            auto error = geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::FailedPrecondition,
                .domain = geosun::splat::ErrorDomain::Training,
                .user_message = "Evaluation produced no valid metrics.",
                .detail = std::format(
                    "Evaluation at iteration {} skipped every view or produced no valid metric values",
                    eval_iter),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
            LOG_ERROR("{}", geosun::splat::format_for_developer(error));
            photometric_loss_.arena().shrink_to_required();
            return geosun::splat::Status::failure(std::move(error));
        }
        log_eval_appearance();
        LOG_INFO("{}", metrics.to_string());
        for (const auto& line : metrics.mask_set_summaries())
            LOG_INFO("{}", line);
        if (metrics_out) {
            *metrics_out = metrics;
        }
        {
            std::lock_guard<std::mutex> lock(latest_evaluation_mutex_);
            latest_evaluation_ = metrics;
        }
        if (evaluation_callback_) {
            evaluation_callback_(metrics);
        }
        if (save_report) {
            evaluator_->save_report();
        }
        photometric_loss_.arena().shrink_to_required();
        return {};
    }

    geosun::splat::Status Trainer::train(std::stop_token stop_token) {
        // A failed evaluation is reported by the run that recorded it.
        deferred_evaluation_error_.reset();
        const std::uint64_t train_start_epoch = mutation_epoch_;
        StepPhase train_phase = StepPhase::AcquireData;
        const auto phase_name = [](const StepPhase phase) constexpr -> std::string_view {
            switch (phase) {
            case StepPhase::AcquireData: return "AcquireData";
            case StepPhase::Forward: return "Forward";
            case StepPhase::Loss: return "Loss";
            case StepPhase::Backward: return "Backward";
            case StepPhase::OptimizerCommit: return "OptimizerCommit";
            case StepPhase::RefinementCommit: return "RefinementCommit";
            case StepPhase::Publish: return "Publish";
            case StepPhase::TerminalCleanup: return "TerminalCleanup";
            }
            return "Unknown";
        };
        const auto attach_train_stamp = [this, &train_phase, &phase_name,
                                         train_start_epoch](geosun::splat::Error error) -> geosun::splat::Error {
            geosun::splat::SmallFields fields;
            fields.add("iteration", static_cast<std::int64_t>(current_iteration_.load()))
                .add("mutation_epoch", static_cast<std::int64_t>(mutation_epoch_))
                .add("step_phase", phase_name(train_phase))
                .add("persistent_commit", mutation_epoch_ != train_start_epoch);
            return std::move(error).with_context(
                "train", LFS_SOURCE_SITE_CURRENT(), std::move(fields));
        };

        // Check if initialized
        if (!initialized_.load()) {
            return geosun::splat::Status::failure(attach_train_stamp(geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::FailedPrecondition,
                .domain = geosun::splat::ErrorDomain::Training,
                .user_message = "Trainer not initialized. Call initialize() before train().",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            })));
        }

        if (const auto warning = params_.mrnf_iteration_warning())
            LOG_WARN("{}", *warning);

        // Session colors park a finished run's moments on the host, and a failed return leaves them there.
        if (auto& optimizer = strategy_->get_optimizer(); optimizer.moments_on_host()) {
            try {
                optimizer.move_moments_to(geosun::splat::core::Device::CUDA);
            } catch (const std::exception& e) {
                return geosun::splat::Status::failure(attach_train_stamp(geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::ResourceExhausted,
                    .domain = geosun::splat::ErrorDomain::Training,
                    .user_message = "The optimizer's moments are on the host and could not return to the device.",
                    .detail = e.what(),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                })));
            }
        }

        training_complete_ = false;
        empty_ignore_mask_warned_ = false;
        loss_diag_window_ = {};
        sb_activation_logged_ = false;
        cropbox_bounds_logged_ = false;
        if (camera_light_grid_) {
            camera_light_grid_->log_eval_diagnostics("CameraLightGrid");
        }
        if (camera_veiling_glare_) {
            camera_veiling_glare_->log_eval_diagnostics();
        }
        if (bilateral_grid_ && params_.optimization.bilateral_grid_active()) {
            bilateral_grid_->log_eval_diagnostics("BilateralGrid");
        }

#ifndef GSPLAT_DELIVERY_MODE
        if (write_training_config_on_start_ && !params_.dataset.output_path.empty()) {
            std::error_code ec;
            geosun::splat::core::native_fs::create_directories(params_.dataset.output_path, ec);
            if (const auto saved = geosun::splat::core::param::save_training_parameters_to_json(
                    params_, params_.dataset.output_path / "training_config.json");
                !saved) {
                LOG_WARN("Failed to write training_config.json: {}", saved.error());
            }
        }
#endif
        ready_to_start_ = false; // Reset the flag

        ready_to_start_ = true; // Skip GUI wait for now

        {
            std::lock_guard<std::mutex> lock(params_mutex_);
            is_running_ = true; // Active setParams() calls queue from this point onward.
        }
        apply_pending_params_at_safe_point();
        geosun::splat::diagnostics::VramProfiler::instance().mark("training_start");
        auto& cache_loader = geosun::splat::io::CacheLoader::getInstance();
        std::optional<geosun::splat::Error> terminal_error;
        const auto append_terminal_error = [&terminal_error](geosun::splat::Error error) {
            if (terminal_error) {
                terminal_error = std::move(*terminal_error).with_suppressed(std::move(error));
            } else {
                terminal_error = std::move(error);
            }
        };

        try {
            cache_loader.reset_cache();
            cache_loader.update_cache_params(params_.dataset.loading_params.use_cpu_memory,
                                             train_dataset_size_,
                                             params_.dataset.loading_params.min_cpu_free_GB,
                                             params_.dataset.loading_params.min_cpu_free_memory_ratio,
                                             params_.dataset.loading_params.print_cache_status,
                                             params_.dataset.loading_params.print_status_freq_num);

            std::optional<geosun::splat::core::CUDAStreamGuard> stream_guard;
            if (training_stream_) {
                stream_guard.emplace(training_stream_);
                // initialize() ran on another thread; order all of its CUDA work
                // before the first training-stream kernel.
                LFS_CUDA_TRY(
                    cudaDeviceSynchronize(), training_stream_,
                    "order initialize() work before first training-stream kernel");
            }

            // Start from current_iteration_ (allows resume from checkpoint)
            int64_t next_iter = next_training_iteration(current_iteration_.load());
            if (progress_) {
                const int iter = static_cast<int>(std::min<int64_t>(next_iter, get_total_iterations()));
                progress_->update(
                    iter,
                    current_loss_.load(),
                    static_cast<int>(reported_gaussian_count(strategy_->get_model())),
                    get_progress_phase(iter));
            }

            // Slim GPU prefetch ring: compact 8-bit JPEG datasets decode on CPU
            // threads with zero GPU codec overhead; high-res/16-bit/sidecar
            // datasets keep nvJPEG with a slim ring.
            geosun::splat::io::PipelinedLoaderConfig pipelined_config;
            pipelined_config.jpeg_batch_size = 4;
            pipelined_config.prefetch_count = 6;
            pipelined_config.output_queue_size = 3;
            pipelined_config.io_threads = 2;
            pipelined_config.use_16bit_color = params_.dataset.loading_params.use_16bit_color;
            if (params_.dataset.loading_params.use_cpu_memory)
                pipelined_config.raw_cache_memory_ratio = params_.dataset.loading_params.raw_cache_memory_ratio;

            // Non-JPEG images (PNG, WebP) need CPU decoding - use more threads until cache warms
            constexpr size_t MIN_COLD_THREADS = 4;
            constexpr size_t COLD_PREFETCH_COUNT = 16;
            const float non_jpeg_ratio = train_dataset_->get_non_jpeg_ratio();
            if (non_jpeg_ratio > NON_JPEG_THRESHOLD) {
                const size_t cold_threads = std::max(MIN_COLD_THREADS,
                                                     static_cast<size_t>(std::thread::hardware_concurrency() / 2));
                pipelined_config.cold_process_threads = cold_threads;
                pipelined_config.prefetch_count = COLD_PREFETCH_COUNT;
                LOG_INFO("{:.0f}% non-JPEG images, using {} cold threads", non_jpeg_ratio * 100.0f, cold_threads);
            }

            const bool alpha_available = scene_ && scene_->imagesHaveAlpha();
            las_prior_sidecar_ = read_las_prior_sidecar(params_.dataset.data_path);
            if (las_prior_sidecar_) {
                for (const auto& change : apply_las_prior_defaults(params_.optimization, *las_prior_sidecar_)) {
                    LOG_INFO("Supervision priors (supervision.json): {}", change);
                }
            }
            PipelinedAuxiliaryImageConfig aux_pipeline_config;
            if (params_.optimization.use_depth_loss &&
                !depth_prior_mode_supported(params_.optimization.depth_loss_mode)) {
                LOG_WARN("Unknown depth loss mode '{}'; disabling depth loss",
                         params_.optimization.depth_loss_mode);
                params_.optimization.use_depth_loss = false;
            }
            aux_pipeline_config.load_depths = training_depth_priors_enabled(params_.optimization);
            aux_pipeline_config.load_normals = training_normal_priors_enabled(params_.optimization);
            using CameraSpan = std::span<const std::shared_ptr<geosun::splat::core::Camera>>;
            const auto training_photographs = prepare_training_prior_maps(
                params_, train_dataset_->get_cameras(), val_dataset_ ? CameraSpan(val_dataset_->get_cameras()) : CameraSpan{},
                scene_->getAllCameras());
            if (!training_photographs)
                return geosun::splat::Status::failure(training_photographs.error());
            grazing_surfel_prior_.reset();
            grazing_surfel_start_iter_ = 0;
            grazing_surfel_last_count_iter_ = -1;
            grazing_surfel_logged_active_ = false;
            if (aux_pipeline_config.load_depths) {
                size_t cameras_with_depth = 0;
                for (const auto& cam : train_dataset_->get_cameras()) {
                    if (cam->has_depth()) {
                        ++cameras_with_depth;
                    }
                }
                LOG_INFO("Depth loss enabled (mode={}, weight={}, exponential decay to {:.0f}% by end of training)",
                         depth_prior_name(depth_prior_from_mode(params_.optimization.depth_loss_mode)),
                         params_.optimization.depth_loss_weight,
                         kDepthLossFinalScale * 100.0f);
                if (cameras_with_depth == 0) {
                    LOG_WARN("Depth loss is enabled but none of the {} training cameras has a depth map — "
                             "the depth loss will be inactive. Depth files go in <dataset>/depths (or depth/) "
                             "named like the image or sharing its trailing frame number.",
                             train_dataset_->get_cameras().size());
                } else {
                    LOG_INFO("Depth maps available for {}/{} training cameras",
                             cameras_with_depth, train_dataset_->get_cameras().size());
                    fitDepthAnchors(cameras_with_depth);
                    if (current_iteration_.load() == 0 && strategy_) {
                        const bool has_exact_metric_anchor = std::ranges::any_of(
                            depth_anchors_,
                            [](const auto& entry) {
                                return entry.second.valid && entry.second.metric_exact;
                            });
                        if (has_exact_metric_anchor) {
                            const auto cropbox =
                                scene_ ? resolve_training_cropbox_geom(*scene_) : std::nullopt;
                            auto gsp = std::make_unique<GrazingSurfelPrior>();
                            if (gsp->build_from_initial_points(
                                    strategy_->get_model().means(),
                                    cropbox,
                                    strategy_->camera_free_space_capsules(),
                                    0.25f) &&
                                gsp->is_ready()) {
                                grazing_surfel_prior_ = std::move(gsp);
                                grazing_surfel_start_iter_ = std::clamp<int>(
                                    static_cast<int>(train_dataset_->get_cameras().size()),
                                    300, 1200);
                            }
                        }
                    }
                }
            }
            if (aux_pipeline_config.load_normals) {
                normal_prior_flip_yz_ = false;
                normal_prior_world_space_ = false;
                normal_prior_srgb_ = false;
                normal_prior_world_rotation_ = {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
                normal_prior_usable_ = true;
                std::vector<const geosun::splat::core::Camera*> normal_cameras;
                for (const auto& cam : *training_photographs) {
                    if (cam->has_normal()) {
                        normal_cameras.push_back(cam.get());
                    }
                }
                LOG_INFO("Normal loss enabled (weight={}, space={})",
                         params_.optimization.normal_loss_weight,
                         geosun::splat::core::param::normal_loss_space_name(params_.optimization.normal_loss_space));
                if (normal_cameras.empty()) {
                    LOG_WARN("Normal loss is enabled but none of the {} training cameras has a normal map — "
                             "the normal loss will be inactive. Normal files go in <dataset>/normals (or normal/) "
                             "named like the image or sharing its trailing frame number.",
                             train_dataset_->get_cameras().size());
                } else {
                    LOG_INFO("Normal maps available for {}/{} training cameras",
                             normal_cameras.size(), training_photographs->size());

                    nvtxRangePush("resolve_normal_prior_convention");
                    const auto normal_resolve_start = std::chrono::steady_clock::now();
                    const auto convention = resolve_normal_prior_convention(
                        normal_cameras, params_.optimization.normal_loss_space);
                    const auto normal_resolve_ms = std::chrono::duration<double, std::milli>(
                                                       std::chrono::steady_clock::now() - normal_resolve_start)
                                                       .count();
                    nvtxRangePop();
                    LOG_INFO("Normal priors: convention resolve {:.1f} ms", normal_resolve_ms);
                    normal_prior_usable_ = convention.usable;
                    normal_prior_flip_yz_ = convention.flip_yz;
                    normal_prior_world_space_ = convention.world_space;
                    normal_prior_srgb_ = convention.srgb;
                    normal_prior_world_rotation_ = convention.world_rotation;
                    if (convention.usable) {
                        LOG_INFO("Normal priors resolved as {} ({} encoding, visibility consistency {:.3f}, space='{}')",
                                 convention.description,
                                 convention.srgb ? "sRGB" : "linear",
                                 convention.score,
                                 geosun::splat::core::param::normal_loss_space_name(params_.optimization.normal_loss_space));
                        if (convention.score >= 0.0f && convention.score < 0.9f) {
                            LOG_WARN("Normal prior visibility consistency is only {:.3f} — the forced "
                                     "convention '{}' may not match the data",
                                     convention.score,
                                     geosun::splat::core::param::normal_loss_space_name(params_.optimization.normal_loss_space));
                        }
                    } else {
                        LOG_WARN("Normal prior convention could not be resolved ({}; best visibility "
                                 "consistency {:.3f}, space='{}') — normal loss disabled",
                                 convention.description, convention.score,
                                 geosun::splat::core::param::normal_loss_space_name(params_.optimization.normal_loss_space));
                    }
                }
                aux_pipeline_config.load_normals = normal_prior_usable_;
                aux_pipeline_config.normal_flip_yz = normal_prior_flip_yz_;
                aux_pipeline_config.normal_world_space = normal_prior_world_space_;
                aux_pipeline_config.normal_srgb = normal_prior_srgb_;
                aux_pipeline_config.normal_world_rotation = normal_prior_world_rotation_;
                auto& rotations = aux_pipeline_config.normal_rotation_by_source;
                rotations.reserve(train_dataset_->get_cameras().size());
                for (const auto& camera : train_dataset_->get_cameras())
                    rotations.push_back(normal_prior_rotation(*camera, normal_prior_world_space_, normal_prior_world_rotation_));
            }
            if (evaluator_) {
                evaluator_->set_normal_prior_decode({
                    .srgb = normal_prior_srgb_,
                    .flip_yz = normal_prior_flip_yz_,
                    .world_space = normal_prior_world_space_,
                    .world_rotation = normal_prior_world_rotation_,
                });
            }
            if (params_.optimization.mask_mode != geosun::splat::core::param::MaskMode::None) {
                if (auto refreshed = refresh_masks_from_dataset(); !refreshed) {
                    LOG_WARN("Mask refresh before training run reported: {}", refreshed.error().user_message());
                }
                const bool is_seg_ignore = params_.optimization.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore;
                const bool is_segment = params_.optimization.mask_mode == geosun::splat::core::param::MaskMode::Segment;
                // Keep sky pixels intact in Segment / SegmentAndIgnore so live mode switches to Skybox
                // never train the skybox on foreground-inpainted RGB; SegmentAndIgnore still fills Ignore (0).
                aux_pipeline_config.fill_masked_rgb = !is_segment;
                aux_pipeline_config.mask_keep_high_band = is_seg_ignore;
                aux_pipeline_config.mask_keep_segment_band = is_seg_ignore;
                aux_pipeline_config.invert_masks = is_seg_ignore ? false : params_.optimization.invert_masks;
                aux_pipeline_config.mask_threshold = is_seg_ignore ? 0.0f : params_.optimization.mask_threshold;
                if (params_.optimization.use_alpha_as_mask && alpha_available) {
                    aux_pipeline_config.use_alpha_as_mask = true;
                    aux_pipeline_config.load_masks = true;
                    LOG_INFO("Alpha-as-mask enabled (invert={}, threshold={})",
                             aux_pipeline_config.invert_masks, aux_pipeline_config.mask_threshold);
                } else {
                    aux_pipeline_config.load_masks = true;
                    LOG_INFO("Mask file loading enabled (invert={}, threshold={})",
                             aux_pipeline_config.invert_masks, aux_pipeline_config.mask_threshold);
                }
            }
            // Without a mask mode the alpha channel is the image's transparency: the target shows the training
            // background where the image is transparent, exactly like the render does.
            composite_target_alpha_ = params_.optimization.mask_mode == geosun::splat::core::param::MaskMode::None &&
                                      params_.optimization.use_alpha_as_mask && alpha_available;
            if (composite_target_alpha_) {
                aux_pipeline_config.alpha_is_transparency = true;
                aux_pipeline_config.use_alpha_as_mask = true;
                aux_pipeline_config.invert_masks = false;
                aux_pipeline_config.mask_threshold = 0.0f;
                LOG_INFO("Images carry alpha: targets are composited over the training background");
            }

            if (aux_pipeline_config.load_depths || aux_pipeline_config.load_normals) {
                constexpr size_t SIDECAR_COLD_THREAD_LIMIT = 8;
                constexpr size_t SIDECAR_PREFETCH_COUNT = 16;
                const size_t hw_threads = std::max<size_t>(1, std::thread::hardware_concurrency());
                const size_t sidecar_cold_threads =
                    std::max<size_t>(2, std::min(hw_threads / 2, SIDECAR_COLD_THREAD_LIMIT));
                if (pipelined_config.cold_process_threads < sidecar_cold_threads) {
                    LOG_INFO("Depth/normal sidecars active, using {} cold threads", sidecar_cold_threads);
                    pipelined_config.cold_process_threads = sidecar_cold_threads;
                }
                if (pipelined_config.prefetch_count < SIDECAR_PREFETCH_COUNT) {
                    LOG_INFO("Depth/normal sidecars active, increasing prefetch {} -> {}",
                             pipelined_config.prefetch_count,
                             SIDECAR_PREFETCH_COUNT);
                    pipelined_config.prefetch_count = SIDECAR_PREFETCH_COUNT;
                    pipelined_config.jpeg_batch_size = std::max<size_t>(pipelined_config.jpeg_batch_size, 6);
                    pipelined_config.output_queue_size = std::max<size_t>(pipelined_config.output_queue_size, 4);
                }
            }

            probeMissingPriorSizes(train_dataset_, aux_pipeline_config);
            const bool uses_sidecars =
                aux_pipeline_config.load_masks || aux_pipeline_config.use_alpha_as_mask ||
                aux_pipeline_config.load_depths || aux_pipeline_config.load_normals;
            pipelined_config.use_gpu_jpeg_decode = dataset_wants_gpu_jpeg_decode(
                train_dataset_->get_cameras(), pipelined_config.use_16bit_color, uses_sidecars);
            if (!pipelined_config.use_gpu_jpeg_decode && non_jpeg_ratio <= NON_JPEG_THRESHOLD) {
                pipelined_config.cold_process_threads = std::max(
                    pipelined_config.cold_process_threads, MIN_COLD_THREADS);
                pipelined_config.prefetch_count = std::max<size_t>(pipelined_config.prefetch_count, 4);
                pipelined_config.output_queue_size = std::max<size_t>(pipelined_config.output_queue_size, 2);
                LOG_INFO("Using CPU JPEG decode ({} threads) for compact 8-bit dataset",
                         pipelined_config.cold_process_threads);
            }

            const size_t current_model_splats =
                strategy_ ? static_cast<size_t>(std::max<int64_t>(0, strategy_->get_model().size())) : 0;
            const size_t max_cap_splats =
                params_.optimization.max_cap > 0 ? static_cast<size_t>(params_.optimization.max_cap) : 0;
            const size_t remaining_splats =
                (max_cap_splats > current_model_splats) ? (max_cap_splats - current_model_splats) : 0;
            const size_t estimated_remaining_model_bytes = remaining_splats * size_t{768};

            pipelined_config = tunePipelinedLoaderConfig(
                pipelined_config, train_dataset_, aux_pipeline_config,
                uses_sidecars, estimated_remaining_model_bytes);
            // Decoders warmed for another pool size (or unused on CPU-decode runs) would only hold VRAM.
            if (!pipelined_config.use_gpu_jpeg_decode ||
                pipelined_config.decoder_pool_size != JPEG_HOT_DECODER_POOL_SIZE)
                image_decoder_warmup_ = {};

            // Keep the camera stream stable across checkpoint resume.  The
            // loader is intentionally rebuilt after the checkpoint is loaded;
            // replaying the same seeded permutations from the saved iteration
            // prevents sidecar losses from seeing a different camera sequence.
            constexpr std::uint64_t TRAINING_SAMPLER_SEED = 0x4c46535f73616d70ULL;
            const std::uint64_t sampler_seed = params_.optimization.seed.value_or(TRAINING_SAMPLER_SEED);
            auto train_dataloader = create_infinite_pipelined_dataloader(
                train_dataset_,
                pipelined_config,
                aux_pipeline_config,
                sampler_seed,
                static_cast<size_t>(next_iter - 1));
            auto active_image_loader_guard = makeScopeGuard([this]() {
                clearActiveImageLoader();
            });
            image_decoder_warmup_ = {};
            updateGTLoadConfigSnapshot();
            setActiveImageLoader(train_dataloader->get_loader_shared());
            strategy_->set_image_loader(train_dataloader->get_loader());

            // PipelinedDataLoader prefetched its initial batch in the constructor.
            // Do not reset it here: reset() clears those requests and immediately
            // refills the queue, producing avoidable startup cancellations.

            LOG_DEBUG("Starting training iterations");
            bool logged_epoch2_loader_cache = false;
            const size_t epoch2_loader_sample_count =
                train_dataset_ ? train_dataset_->size() * size_t{2} : size_t{0};
            unsigned oom_steps_in_a_row = 0;
            while (next_iter <= get_total_iterations()) {
                if (stop_token.stop_requested() || stop_requested_.load())
                    break;
                const int iter = static_cast<int>(next_iter);
                geosun::splat::core::Tensor::set_memory_pool_iteration(iter);
                if (callback_busy_.load(std::memory_order_acquire)) {
                    const cudaError_t callback_status = cudaStreamQuery(callback_stream_);
                    if (callback_status == cudaSuccess) {
                        callback_busy_.store(false, std::memory_order_release);
                    } else if (callback_status != cudaErrorNotReady) {
                        LOG_WARN("Callback stream query failed: {}", cudaGetErrorString(callback_status));
                        callback_busy_.store(false, std::memory_order_release);
                    }
                }

                geosun::splat::core::Camera* cam = nullptr;
                geosun::splat::core::Tensor gt_image;
                train_phase = StepPhase::AcquireData;
                // Dataloader wait is outside train_step / steady_ms.
                const auto dl_wait_t0 = std::chrono::steady_clock::now();
                nvtxRangePushA("dataloader_wait");
                auto example_opt = train_dataloader->next();
                nvtxRangePop();
                const auto dl_wait_t1 = std::chrono::steady_clock::now();
                const double dl_wait_ms =
                    std::chrono::duration<double, std::milli>(dl_wait_t1 - dl_wait_t0).count();
                if (!example_opt) {
                    const std::string detail = std::format(
                        "DataLoader ended unexpectedly at iteration {}",
                        current_iteration_.load());
                    LOG_ERROR("{}", detail);
                    append_terminal_error(geosun::splat::make_error(geosun::splat::ErrorInit{
                        .code = geosun::splat::ErrorCode::Unavailable,
                        .domain = geosun::splat::ErrorDomain::Training,
                        .user_message = "Training data loader ended unexpectedly.",
                        .detail = detail,
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    }));
                    break;
                }
                auto& example = *example_opt;
                cam = example.data.camera;
                gt_image = std::move(example.data.image);

                // Keep the decoder lease alive and order its async upload before re-homing onto training_stream_.
                if (gt_image.is_valid()) {
                    gt_image.sync_to_stream(training_stream_);
                }

                for (CUevent_st** event : {&example.depth_ready_event, &example.normal_ready_event}) {
                    if (!*event) {
                        continue;
                    }
                    const auto wait_site = LFS_SOURCE_SITE_CURRENT();
                    geosun::splat::core::record_cuda_breadcrumb(
                        "cudaStreamWaitEvent(training_stream_, *event, 0)", __FILE__, __LINE__,
                        training_stream_);
                    const auto wait_state = geosun::splat::core::prepare_cuda_check(
                        "cudaStreamWaitEvent(training_stream_, *event, 0)", wait_site,
                        training_stream_);
                    const cudaError_t wait_err = cudaStreamWaitEvent(training_stream_, *event, 0);
                    const auto wait_completion =
                        geosun::splat::core::complete_cuda_check(wait_err, wait_state);
                    if (wait_completion.effective_error != cudaSuccess) {
                        orphaned_sidecar_events_.push_back(*event);
                        *event = nullptr;
                        geosun::splat::core::throw_cuda_error(
                            wait_err, wait_state, wait_completion,
                            "cudaStreamWaitEvent(training_stream_, *event, 0)",
                            ::geosun::splat::core::detail::format_cuda_safe(
                                "sidecar loader ready, iteration {}", iter),
                            wait_site);
                    }
                    LFS_CUDA_LOG_TEARDOWN(cudaEventDestroy(*event), nullptr,
                                          "destroy sidecar loader-ready event");
                    *event = nullptr;
                }
                // Store pipelined mask for use in train_step
                pipelined_mask_ = example.mask.has_value() ? std::move(*example.mask) : geosun::splat::core::Tensor();
                pipelined_depth_ = example.depth.has_value() ? std::move(*example.depth) : geosun::splat::core::Tensor();
                pipelined_normal_ = example.normal.has_value() ? std::move(*example.normal) : geosun::splat::core::Tensor();
                pipelined_prior_target_width_ = example.prior_target_width;
                pipelined_prior_target_height_ = example.prior_target_height;
                pipelined_depth_own_size_ = example.depth_own_size;
                pipelined_normal_own_size_ = example.normal_own_size;
                if (pipelined_depth_.is_valid()) {
                    pipelined_depth_.set_stream(training_stream_);
                }
                if (pipelined_normal_.is_valid()) {
                    pipelined_normal_.set_stream(training_stream_);
                }
                if (gt_image.is_valid()) {
                    gt_image.set_stream(training_stream_);
                }
                if (pipelined_mask_.is_valid()) {
                    pipelined_mask_.sync_to_stream(training_stream_);
                    pipelined_mask_.set_stream(training_stream_);
                }

                if (!logged_epoch2_loader_cache && epoch2_loader_sample_count > 0 &&
                    static_cast<size_t>(iter) >= epoch2_loader_sample_count) {
                    const auto stats = train_dataloader->get_stats();
                    LOG_DEBUG("[PipelinedImageLoader] after epoch 2: {} compressed entries, {:.1f} MiB RAM, "
                              "{} hits, {} misses",
                              stats.jpeg_cache_entries,
                              stats.jpeg_cache_bytes / (1024.0 * 1024.0),
                              stats.hot_path_hits,
                              stats.cold_path_misses);
                    logged_epoch2_loader_cache = true;
                }

                train_phase = StepPhase::Forward;
                const auto training_step_begin =
                    std::chrono::steady_clock::now();
                auto step_result = train_step(iter, cam, gt_image, stop_token);
                const double training_step_ms =
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() -
                        training_step_begin)
                        .count();
                bool repeat_iteration = false;
                if (!step_result) {
                    const auto recovery = classify_step_oom(step_result.error(), failed_step_);
                    if (recovery == StepOomRecovery::Fail) {
                        terminal_error = std::move(step_result).error();
                        break;
                    }
                    if (auto recovered = recover_from_oom(step_result.error()); !recovered) {
                        terminal_error = std::move(recovered).error();
                        break;
                    }
                    // Memory another client holds for a moment frees by itself; back
                    // off instead of spinning on the same shortfall.
                    if (oom_steps_in_a_row > 0) {
                        const auto backoff = std::chrono::milliseconds(
                            std::min(kMaxStepOomBackoffMs, 50 << std::min(oom_steps_in_a_row - 1, 6u)));
                        const auto resume_at = std::chrono::steady_clock::now() + backoff;
                        while (std::chrono::steady_clock::now() < resume_at && !stop_token.stop_requested() &&
                               !stop_requested_.load())
                            std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    }
                    ++oom_steps_in_a_row;
                    repeat_iteration = recovery == StepOomRecovery::RetryIteration;
                    // Backward may have written gradients no update consumed.
                    strategy_->get_optimizer().zero_grad(iter);
                    if (ppisp_)
                        ppisp_->zero_grad();
                    if (bilateral_grid_)
                        bilateral_grid_->zero_grad();
                    if (camera_light_grid_)
                        camera_light_grid_->zero_grad();
                    if (camera_veiling_glare_)
                        camera_veiling_glare_->zero_grad();
                    if (repeat_iteration) {
                        LOG_WARN("Iteration {} ran out of VRAM ({} in a row); retrying it on another view", iter,
                                 oom_steps_in_a_row);
                    } else if (failed_step_.refine_undone) {
                        LOG_WARN("Refinement at iteration {} ran out of VRAM; dropped its new Gaussians and "
                                 "skipped the rest of the step",
                                 iter);
                    } else {
                        LOG_WARN("Iteration {} ran out of VRAM after its update; skipped the rest of it", iter);
                    }
                    step_result = repeat_iteration || (iter < get_total_iterations() && !stop_requested_.load() &&
                                                       !stop_token.stop_requested())
                                      ? StepDisposition::Continue
                                      : StepDisposition::Stop;
                } else {
                    oom_steps_in_a_row = 0;
                    const double prev_step_ms = wall_step_ms_ema_.load(std::memory_order_relaxed);
                    wall_step_ms_ema_.store(
                        prev_step_ms <= 0.0 ? training_step_ms : (0.85 * prev_step_ms + 0.15 * training_step_ms),
                        std::memory_order_relaxed);
                    const double prev_wait_ms = prefetch_wait_ms_ema_.load(std::memory_order_relaxed);
                    prefetch_wait_ms_ema_.store(
                        prev_wait_ms <= 0.0 ? dl_wait_ms : (0.85 * prev_wait_ms + 0.15 * dl_wait_ms),
                        std::memory_order_relaxed);
                    train_dataloader->observe_training_iteration(
                        training_step_ms, dl_wait_ms, iter);
                }

                if (*step_result == StepDisposition::Stop) {
                    break;
                }

                // Launch callback for async progress update (except first iteration)
                if (iter > 1 && callback_ && !callback_busy_.load(std::memory_order_acquire)) {
                    callback_busy_.store(true, std::memory_order_release);
                    auto err = cudaLaunchHostFunc(
                        callback_stream_,
                        [](void* self) {
                            auto* trainer = static_cast<Trainer*>(self);
                            if (trainer->callback_) {
                                trainer->callback_();
                            }
                            trainer->callback_busy_.store(false, std::memory_order_release);
                        },
                        this);
                    if (err != cudaSuccess) {
                        LOG_WARN("Failed to launch callback: {}", cudaGetErrorString(err));
                        callback_busy_.store(false, std::memory_order_release);
                    }
                }

                if (repeat_iteration)
                    continue;
                if (progress_callback_) {
                    progress_callback_(iter, get_total_iterations());
                }
                ++next_iter;
                if (static_cast<size_t>(next_iter) == params_.optimization.stop_refine)
                    geosun::splat::diagnostics::VramProfiler::instance().mark("densification_stop");
            }

            // A resume at the terminal iteration starts at max+1, so there is no
            // training step in which to service an evaluation scheduled at max.
            const bool terminal_eval_due = next_iter > get_total_iterations() &&
                                           evaluator_->should_evaluate(current_iteration_.load(), get_total_iterations());
            if (!terminal_error && !stop_token.stop_requested() && !stop_requested_.load() &&
                evaluator_->is_enabled() && terminal_eval_due) {
                evaluate_at(current_iteration_.load(), stop_token);
            }

            clearActiveImageLoader();
            active_image_loader_guard.release();

            maybe_publish_camera_loss_heatmap(current_iteration_.load(), true);
            flush_empty_ignore_mask_check();

            if (auto harvested = harvestLossReadbacks(true); !harvested) {
                auto typed = geosun::splat::from_legacy_expected<void>(
                    std::move(harvested),
                    geosun::splat::LegacyErrorContext{
                        .code = geosun::splat::ErrorCode::Internal,
                        .domain = geosun::splat::ErrorDomain::Training,
                        .operation = "loss readback finalization",
                        .source = LFS_SOURCE_SITE_CURRENT(),
                    });
                append_terminal_error(std::move(typed).error());
            }
        } catch (const geosun::splat::Exception& e) {
            append_terminal_error(e.error());
        } catch (const std::exception& e) {
            const std::string_view detail = e.what();
            const bool image_read_error = detail.starts_with("Image probe failed:");
            append_terminal_error(geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::Internal,
                .domain = geosun::splat::ErrorDomain::Training,
                .user_message = image_read_error
                                    ? "A training image could not be read. Open Details for the file and decoder error."
                                    : "Training failed.",
                .detail = std::format("Training failed: {}", e.what()),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }

        if (deferred_evaluation_error_) {
            append_terminal_error(std::move(*deferred_evaluation_error_));
            deferred_evaluation_error_.reset();
        }

        if (!terminal_error && strategy_) {
            strategy_->get_optimizer().flush_lazy_steps();
            if (const auto parameter = first_non_finite_parameter(strategy_->get_model())) {
                append_terminal_error(geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::Internal,
                    .domain = geosun::splat::ErrorDomain::Training,
                    .user_message = "Training finished with NaN/Inf model parameters",
                    .detail = std::format("Parameter '{}' holds NaN/Inf after iteration {}",
                                          *parameter, current_iteration_.load()),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }
        }

        train_phase = StepPhase::TerminalCleanup;

        if (callback_busy_.load()) {
            const auto callback_status = cudaStreamSynchronize(callback_stream_);
            if (callback_status != cudaSuccess) {
                append_terminal_error(geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::Internal,
                    .domain = geosun::splat::ErrorDomain::Training,
                    .user_message = "Failed to finish the training callback.",
                    .detail = std::format("Failed to finish training callback: {}",
                                          cudaGetErrorString(callback_status)),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }
        }

        const int terminal_iteration = current_iteration_.load();
        const bool user_stopped = stop_requested_.load() || stop_token.stop_requested();
        apply_pending_params_at_safe_point();

        // Only a completed run is cropped: a stopped one saves every splat so it can resume, and its exports
        // are cropped instead (export_cropbox()).
        if (!terminal_error && strategy_) {
            log_and_save_model_health(
                params_.dataset.output_path.empty() ? std::filesystem::path{} : (params_.dataset.output_path / "model_health.json"),
                terminal_iteration,
                "pre_crop");
        }
        if (!terminal_error && !user_stopped && params_.optimization.crop_to_cropbox) {
            if (auto cropped = crop_to_training_cropbox(); !cropped) {
                append_terminal_error(std::move(cropped).error());
            } else if (strategy_) {
                roi_cropped_.store(true, std::memory_order_release);
                log_and_save_model_health(
                    params_.dataset.output_path.empty() ? std::filesystem::path{} : (params_.dataset.output_path / "model_health_post_crop.json"),
                    terminal_iteration,
                    "post_crop");
            }
        }
        if (terminal_error) {
            LOG_ERROR("Training stopped at iteration {}: {}", terminal_iteration,
                      geosun::splat::format_for_developer(*terminal_error));
        }

        // A dead train loop must not report an active pause: stale is_paused_
        // makes finished-trainer saves skip the synchronous flush and wait
        // forever on a safe point.
        pause_requested_ = false;
        is_paused_ = false;
        {
            std::lock_guard<std::mutex> lock(params_mutex_);
            is_running_ = false;
        }
        training_complete_ = true;
        clearActiveImageLoader();
        cache_loader.clear_cpu_cache();
        geosun::splat::core::image_io::wait_for_pending_saves();

        try {
            if (progress_) {
                progress_->complete(user_stopped, terminal_iteration);
            }
            if (evaluator_ && write_eval_report_on_finish_) {
                evaluator_->save_report();
            }
            write_training_diagnostics_reports(terminal_iteration, user_stopped);
            if (progress_ && strategy_) {
                progress_->print_final_summary(static_cast<int>(strategy_->get_model().size()),
                                               terminal_iteration, user_stopped);
            }
        } catch (const std::exception& e) {
            append_terminal_error(geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::Internal,
                .domain = geosun::splat::ErrorDomain::Training,
                .user_message = "Terminal training reporting failed.",
                .detail = std::format("Terminal reporting failed: {}", e.what()),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }

        // B3: training has stopped or completed; the editor may remain alive.
        release_training_transient_state_at_boundary();
        resize_rasterizer_arena_at_boundary("B3 training end", true);
        geosun::splat::core::Tensor::trim_memory_pool();

        if (terminal_error) {
            return geosun::splat::Status::failure(
                attach_train_stamp(std::move(*terminal_error)));
        }
        if (skybox_ && skybox_->step_count() > 0 &&
            params_.optimization.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox) {
            publish_skybox_snapshot();
            if (const auto snap = skybox_snapshot()) {
                const auto& raw_up = snap->up_axis;
                const double u_len = std::sqrt(
                    static_cast<double>(raw_up[0]) * raw_up[0] +
                    static_cast<double>(raw_up[1]) * raw_up[1] +
                    static_cast<double>(raw_up[2]) * raw_up[2]);
                const double ux = (u_len > 1e-6 && std::isfinite(u_len)) ? raw_up[0] / u_len : 0.0;
                const double uy = (u_len > 1e-6 && std::isfinite(u_len)) ? raw_up[1] / u_len : -1.0;
                const double uz = (u_len > 1e-6 && std::isfinite(u_len)) ? raw_up[2] / u_len : 0.0;
                const double rx = std::abs(ux) < 0.9 ? 1.0 : 0.0;
                const double ry = 0.0;
                const double rz = std::abs(ux) < 0.9 ? 0.0 : 1.0;
                double ex = ry * uz - rz * uy;
                double ey = rz * ux - rx * uz;
                double ez = rx * uy - ry * ux;
                const double e_len = std::sqrt(ex * ex + ey * ey + ez * ez);
                ex /= e_len;
                ey /= e_len;
                ez /= e_len;
                const double fx = uy * ez - uz * ey;
                const double fy = uz * ex - ux * ez;
                const double fz = ux * ey - uy * ex;

                const auto zenith = geosun::splat::core::eval_skybox_sh_rgb(
                    *snap, static_cast<float>(ux), static_cast<float>(uy), static_cast<float>(uz));
                const auto nadir = geosun::splat::core::eval_skybox_sh_rgb(
                    *snap, static_cast<float>(-ux), static_cast<float>(-uy), static_cast<float>(-uz));
                std::array<float, 3> horizon{};
                for (const auto& d : std::array<std::array<double, 3>, 4>{
                         {{ex, ey, ez}, {-ex, -ey, -ez}, {fx, fy, fz}, {-fx, -fy, -fz}}}) {
                    const auto r = geosun::splat::core::eval_skybox_sh_rgb(
                        *snap, static_cast<float>(d[0]), static_cast<float>(d[1]), static_cast<float>(d[2]));
                    for (int c = 0; c < 3; ++c)
                        horizon[c] += 0.25f * r[c];
                }
                LOG_INFO("Skybox SH{} ({} steps, up=({:.2f},{:.2f},{:.2f})) RGB: zenith=({:.3f},{:.3f},{:.3f}) horizon=({:.3f},{:.3f},{:.3f}) nadir=({:.3f},{:.3f},{:.3f})",
                         snap->degree, skybox_->step_count(),
                         static_cast<float>(ux), static_cast<float>(uy), static_cast<float>(uz),
                         zenith[0], zenith[1], zenith[2],
                         horizon[0], horizon[1], horizon[2],
                         nadir[0], nadir[1], nadir[2]);
            }
        }
        LOG_INFO("Training {}", user_stopped ? "stopped by user" : "completed successfully");
        return {};
    }

    int Trainer::completed_iteration_for_progress() const {
        const int current = current_iteration_.load();
        if (is_paused_.load() && !evaluation_active_.load() && current > 0) {
            return current - 1;
        }
        return current;
    }

    std::expected<int, std::string> Trainer::load_checkpoint(
        const std::filesystem::path& checkpoint_path) {
        std::error_code error;
        const auto source_bytes =
            geosun::splat::core::native_fs::file_size(
                checkpoint_path, error);
        if (error) {
            return std::unexpected(
                std::format(
                    "Cannot stat checkpoint '{}': {}",
                    geosun::splat::core::path_to_utf8(
                        checkpoint_path),
                    error.message()));
        }
        std::ifstream source(
            geosun::splat::core::native_fs::native_path(checkpoint_path),
            std::ios::binary);
        if (!source) {
            return std::unexpected(
                std::format(
                    "Cannot open checkpoint '{}'",
                    geosun::splat::core::path_to_utf8(
                        checkpoint_path)));
        }
        return load_checkpoint(
            source, source_bytes,
            geosun::splat::core::path_to_utf8(
                checkpoint_path));
    }

    CheckpointLoadResult Trainer::load_checkpoint(
        std::istream& source,
        const std::uint64_t source_bytes,
        const std::string_view source_name,
        geosun::splat::core::SplatData* preloaded_model) {
        if (!strategy_) {
            return std::unexpected("Cannot load checkpoint: no strategy initialized");
        }
        if (source_bytes == 0 ||
            source_bytes >
                geosun::splat::core::
                    MAX_CHECKPOINT_FILE_BYTES) {
            return std::unexpected(
                "Embedded checkpoint size is invalid");
        }

        source.clear();
        source.seekg(0, std::ios::beg);
        if (!source) {
            return std::unexpected(
                std::format(
                    "Cannot seek {} to byte zero",
                    source_name));
        }
        const auto saved_header = core::load_checkpoint_header(source, source_bytes);
        if (!saved_header)
            return std::unexpected(saved_header.error());

        const bool has_bilateral_block =
            core::has_flag(saved_header->flags, core::CheckpointFlags::HAS_BILATERAL_GRID);
        const bool has_ppisp_block =
            core::has_flag(saved_header->flags, core::CheckpointFlags::HAS_PPISP);

        const auto saved_opt_backup = params_.optimization;
        bool patched_appearance_for_load = false;
        bool rebuilt_bilateral_for_load = false;
        bool rebuilt_ppisp_for_load = false;
        if (has_bilateral_block || has_ppisp_block) {
            source.clear();
            source.seekg(0, std::ios::beg);
            if (auto peeked_params = core::load_checkpoint_params(source, source_bytes); peeked_params) {
                if (has_bilateral_block &&
                    (!params_.optimization.bilateral_grid_active() ||
                     peeked_params->optimization.use_exposure_correction !=
                         params_.optimization.use_exposure_correction)) {
                    params_.optimization.use_exposure_correction = peeked_params->optimization.use_exposure_correction;
                    params_.optimization.use_bilateral_grid = peeked_params->optimization.use_bilateral_grid;
                    params_.optimization.bilateral_grid_X = peeked_params->optimization.bilateral_grid_X;
                    params_.optimization.bilateral_grid_Y = peeked_params->optimization.bilateral_grid_Y;
                    params_.optimization.bilateral_grid_W = peeked_params->optimization.bilateral_grid_W;
                    params_.optimization.exposure_correction_grid_start_iter =
                        peeked_params->optimization.exposure_correction_grid_start_iter;
                    if (params_.optimization.use_exposure_correction) {
                        params_.optimization.use_ppisp = false;
                    }
                    patched_appearance_for_load = true;
                }
                if (has_ppisp_block && !params_.optimization.ppisp_active()) {
                    if (peeked_params->optimization.use_exposure_correction) {
                        params_.optimization.use_exposure_correction = true;
                        params_.optimization.use_ppisp = false;
                    } else {
                        params_.optimization.use_ppisp = true;
                    }
                    patched_appearance_for_load = true;
                }
            }
        }
        auto restore_appearance_on_error = makeScopeGuard([&]() {
            if (patched_appearance_for_load) {
                params_.optimization = saved_opt_backup;
            }
            if (rebuilt_bilateral_for_load) {
                bilateral_grid_.reset();
                camera_light_grid_.reset();
                camera_veiling_glare_.reset();
                camera_light_slot_map_.clear();
                if (params_.optimization.bilateral_grid_active()) {
                    (void)initialize_bilateral_grid();
                }
            }
            if (rebuilt_ppisp_for_load) {
                ppisp_.reset();
                if (params_.optimization.ppisp_active()) {
                    (void)initialize_ppisp();
                }
            }
        });

        // Create/re-parameterize bilateral grid (and camera light/glare grids) before loading if needed
        const auto expected_preload_bg_param =
            params_.optimization.use_exposure_correction
                ? BilateralGridParameterization::ExposureChroma
                : BilateralGridParameterization::Affine;
        if ((params_.optimization.bilateral_grid_active() || has_bilateral_block) &&
            (!bilateral_grid_ ||
             bilateral_grid_->parameterization() != expected_preload_bg_param)) {
            rebuilt_bilateral_for_load = true;
            if (auto init_result = initialize_bilateral_grid(); !init_result) {
                LOG_WARN("Failed to init bilateral grid for resume: {}", init_result.error());
            }
        }

        // Create PPISP before loading if needed
        if ((params_.optimization.ppisp_active() || has_ppisp_block) && !ppisp_) {
            rebuilt_ppisp_for_load = true;
            if (auto init_result = initialize_ppisp(); !init_result) {
                LOG_WARN("Failed to init PPISP for resume: {}", init_result.error());
            }
        }

        source.clear();
        source.seekg(0, std::ios::beg);
        if (!calibration_correction_ && (params_.optimization.calibration_correction ||
                                         checkpoint_has_calibration_correction(source, source_bytes, *saved_header))) {
            if (auto init = initialize_calibration_correction(); !init)
                return std::unexpected(std::string(init.error().user_message()));
        }
        const bool has_skybox_block = checkpoint_has_skybox(source, source_bytes, *saved_header);
        source.clear();
        source.seekg(0, std::ios::beg);
        // Only allocate CUDA skybox buffers when loading a skybox checkpoint or Skybox mode is active.
        if (params_.optimization.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox || has_skybox_block)
            ensure_skybox();
        auto result = geosun::splat::training::load_checkpoint(
            source, source_bytes, *strategy_, params_,
            bilateral_grid_.get(), ppisp_.get(),
            splat_tensor_allocator_, source_name, preloaded_model,
            calibration_correction_.get(), skybox_.get(),
            camera_light_grid_.get(), camera_veiling_glare_.get());
        if (!result) {
            return result;
        }
        patched_appearance_for_load = false;
        rebuilt_bilateral_for_load = false;
        rebuilt_ppisp_for_load = false;
        // The checkpoint committed its PPISP weights, even if later model setup fails.
        reset_evaluation_appearance();
        {
            std::lock_guard lock(params_mutex_);
            depth_anchor_seed_ = params_.depth_anchor_seed_v1;
        }
        adopt_legacy_view_uids();
        if (!params_.optimization.calibration_correction)
            calibration_correction_.reset();
        if (!params_.optimization.bilateral_grid_active()) {
            bilateral_grid_.reset();
        } else {
            const auto final_bg_param =
                params_.optimization.use_exposure_correction
                    ? BilateralGridParameterization::ExposureChroma
                    : BilateralGridParameterization::Affine;
            if (!bilateral_grid_ ||
                bilateral_grid_->parameterization() != final_bg_param) {
                if (auto init_result = initialize_bilateral_grid(); !init_result) {
                    return std::unexpected(std::format(
                        "Failed to reconcile bilateral grid after checkpoint override: {}", init_result.error()));
                }
            }
        }
        if (!params_.optimization.ppisp_active()) {
            ppisp_.reset();
        } else if (!ppisp_) {
            if (auto init_result = initialize_ppisp(); !init_result) {
                return std::unexpected(std::format(
                    "Failed to initialize PPISP after checkpoint override: {}", init_result.error()));
            }
        }
        if (!params_.optimization.use_exposure_correction) {
            camera_light_grid_.reset();
            camera_veiling_glare_.reset();
            camera_light_slot_map_.clear();
        }
        if (params_.optimization.bg_mode != geosun::splat::core::param::BackgroundMode::Skybox) {
            skybox_bg_buffer_ = {};
            legacy_solid_mask_ = {};
            eval_skybox_bg_buffer_ = {};
            if (skybox_ && skybox_->step_count() > 0) {
                publish_skybox_snapshot();
            } else {
                skybox_.reset();
                clear_skybox_snapshot();
            }
        } else {
            (void)ensure_skybox();
            publish_skybox_snapshot();
        }
        if (ppisp_) {
            if (params_.optimization.use_exposure_correction) {
                ppisp_->set_train_crf(false);
                ppisp_->set_train_vignetting(false);
                if (params_.optimization.ppisp_exposure_from_exif && train_dataset_) {
                    const auto uid_ev = collect_ppisp_exif_evs(
                        *train_dataset_, *ppisp_, params_.dataset.data_path);
                    ppisp_->set_exposure_prior(uid_ev);
                }
            } else {
                ppisp_->set_train_crf(true);
                ppisp_->set_train_vignetting(true);
            }
            ppisp_exif_exposure_mean_ = ppisp_->exif_exposure_mean();
            refresh_dc_max_rgb();
        }
        {
            std::unique_lock<std::shared_mutex> render_lock(render_mutex_);
            if (auto storage_result = ensureModelTensorAllocatorStorage(
                    strategy_->get_model(), "checkpoint load");
                !storage_result) {
                return std::unexpected(storage_result.error());
            }
            apply_frozen_ranges_to_optimizer(strategy_->get_model(), strategy_->get_optimizer());
            if (params_.optimization.sb_lobes > 0) {
                auto& resumed_model = strategy_->get_model();
                if (!resumed_model.has_spherical_beta()) {
                    resumed_model.init_spherical_beta(
                        params_.optimization.sb_lobes, params_.optimization.sb_min_beta);
                } else if (resumed_model.get_sb_lobes() != params_.optimization.sb_lobes) {
                    return std::unexpected(std::format(
                        "Checkpoint model has {} Spherical Beta lobes, expected {}",
                        resumed_model.get_sb_lobes(), params_.optimization.sb_lobes));
                }
            }
            strategy_->get_optimizer().set_sb_constraints(
                params_.optimization.sb_start_iter, params_.optimization.sb_min_beta,
                params_.optimization.sb_color_reg, params_.optimization.sb_chroma_reg);
        }
        sync_strategy_optimization_params();

        // A lower --max-cap than the checkpoint holds: the random cut a fresh run makes, now that the rows' state is loaded.
        {
            if (const auto over = rows_over_cap(strategy_->get_model(), params_.optimization.max_cap)) {
                LOG_WARN("Max cap ({}) is less than the {} splats of the checkpoint, randomly removing the rest",
                         params_.optimization.max_cap, strategy_->get_model().visible_count());
                std::unique_lock<std::shared_mutex> render_lock(render_mutex_);
                std::unique_lock<std::shared_mutex> model_lock(model_access_mutex_);
                waitForModelReaders();
                struct CheckpointTrimMutationGuard {
                    CheckpointTrimMutationGuard() { mark_live_model_mutation_lock_held(true); }
                    ~CheckpointTrimMutationGuard() { mark_live_model_mutation_lock_held(false); }
                    CheckpointTrimMutationGuard(const CheckpointTrimMutationGuard&) = delete;
                    CheckpointTrimMutationGuard& operator=(const CheckpointTrimMutationGuard&) = delete;
                } mutation_guard;
                ++mutation_epoch_;
                strategy_->remove_gaussians(*over);
                if (auto storage_result = ensureModelTensorAllocatorStorage(
                        strategy_->get_model(), "checkpoint max_cap trim");
                    !storage_result) {
                    return std::unexpected(storage_result.error());
                }
                syncTrainingSceneTopology(scene_, strategy_->get_model());
                recordParamsReady();
            }
        }

        current_iteration_ = *result;
        update_perf_memory_cache();

        LOG_INFO("Restored training state from checkpoint at iteration {}", *result);
        return result;
    }

} // namespace geosun::splat::training