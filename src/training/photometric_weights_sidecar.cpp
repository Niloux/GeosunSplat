/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "photometric_weights_sidecar.hpp"

#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "io/scene_bundle.hpp"

#include <algorithm>
#include <cmath>
#ifndef GSPLAT_DELIVERY_MODE
#include <fstream>
#include <nlohmann/json.hpp>
#endif

namespace geosun::splat::training {

    namespace {
        [[nodiscard]] std::string normalize_rel_name(std::string name) {
            std::replace(name.begin(), name.end(), '\\', '/');
            return name;
        }
    } // namespace

    void PhotometricWeightsSidecar::load(
        const std::filesystem::path& dataset_path,
        const std::vector<std::shared_ptr<geosun::splat::core::Camera>>& cameras) {
        clear();
        if (dataset_path.empty() || cameras.empty())
            return;

        std::unordered_map<std::string, float> by_name;
        const auto bundle_path = dataset_path / "scene.dat";
        std::error_code ec_bundle;
        if (geosun::splat::core::native_fs::is_regular_file(bundle_path, ec_bundle)) {
            const auto bundle = geosun::splat::io::read_scene_bundle_cached(bundle_path);
            if (!bundle || ((*bundle)->flags & geosun::splat::io::SceneBundle::kFlagHasBlurWeights) == 0) {
                return;
            }
            by_name.reserve((*bundle)->images.size());
            for (const auto& img : (*bundle)->images) {
                if (!std::isfinite(img.blur_weight))
                    continue;
                by_name.emplace(normalize_rel_name(img.name), std::clamp(img.blur_weight, 0.0f, 1.0f));
            }
        }
#ifndef GSPLAT_DELIVERY_MODE
        else {
            const auto manifest_path = dataset_path / "manifest.json";
            std::error_code ec;
            if (geosun::splat::core::native_fs::is_regular_file(manifest_path, ec)) {
                std::ifstream file;
                if (!geosun::splat::core::open_file_for_read(manifest_path, file)) {
                    LOG_WARN("Could not open {} for photometric blur weights", geosun::splat::core::path_to_utf8(manifest_path));
                    return;
                }
                const auto json = nlohmann::json::parse(file, nullptr, false);
                if (json.is_discarded() || !json.is_object()) {
                    LOG_WARN("Ignoring {}: not a JSON object", geosun::splat::core::path_to_utf8(manifest_path));
                    return;
                }
                const auto images_it = json.find("images");
                if (images_it == json.end() || !images_it->is_array())
                    return;

                by_name.reserve(images_it->size());
                for (const auto& item : *images_it) {
                    if (!item.is_object())
                        continue;
                    const auto name_it = item.find("name");
                    const auto bw_it = item.find("blur_weight");
                    if (name_it == item.end() || !name_it->is_string() ||
                        bw_it == item.end() || !bw_it->is_number())
                        continue;
                    const double raw_w = bw_it->get<double>();
                    if (!std::isfinite(raw_w))
                        continue;
                    const float w = static_cast<float>(std::clamp(raw_w, 0.0, 1.0));
                    by_name.emplace(normalize_rel_name(name_it->get<std::string>()), w);
                }
            }
        }
#endif
        if (by_name.empty())
            return;

        size_t attenuated_count = 0;
        float min_weight = 1.0f;
        double weight_sum = 0.0;
        for (const auto& cam : cameras) {
            if (!cam || cam->is_undistort_prepared())
                continue;
            const auto it = by_name.find(normalize_rel_name(cam->image_name()));
            if (it == by_name.end())
                continue;
            const float w = it->second;
            weights_by_uid_.emplace(cam->uid(), w);
            if (w < 0.999f)
                ++attenuated_count;
            min_weight = std::min(min_weight, w);
            weight_sum += static_cast<double>(w);
        }

        if (!weights_by_uid_.empty()) {
            const double mean_weight = weight_sum / static_cast<double>(weights_by_uid_.size());
            (void)attenuated_count;
            (void)min_weight;
            (void)mean_weight;
            LOG_INFO("Photometric blur weights loaded for {}/{} training cameras (attenuated={}, min={:.3f}, mean={:.3f})",
                     weights_by_uid_.size(), cameras.size(), attenuated_count, min_weight, mean_weight);
        }
    }

    void PhotometricWeightsSidecar::clear() {
        weights_by_uid_.clear();
    }

    std::optional<float> PhotometricWeightsSidecar::weight_for_camera(const int uid) const {
        const auto it = weights_by_uid_.find(uid);
        return it != weights_by_uid_.end() ? std::optional<float>(it->second) : std::nullopt;
    }

} // namespace geosun::splat::training
