/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "io/loader.hpp"
#include <algorithm>
#include <array>
#include <format>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace geosun::splat::io {

    // Collected from admission probes. Source/image sizes do not depend on
    // training resize settings; COLMAP merges its per-camera records serially.
    struct PriorResolutionSummary {
        std::map<std::array<int, 4>, std::array<size_t, 2>> counts;

        void add(const std::array<int, 4>& sizes, const bool normal) {
            if (sizes[0] > 0 && (sizes[0] != sizes[2] || sizes[1] != sizes[3]))
                ++counts[sizes][normal ? 1 : 0];
        }

        void log() const {
            std::string summary;
            for (const auto& [sizes, count] : counts) {
                if (!summary.empty())
                    summary += "; ";
                summary += std::format("{} depth maps / {} normal maps are {}x{} while the images are {}x{}; resampled to the training size",
                                       count[0], count[1], sizes[0], sizes[1], sizes[2], sizes[3]);
            }
            if (!summary.empty())
                LOG_INFO("{}", summary);
        }
    };

    inline bool detect_camera_alpha(const std::vector<std::shared_ptr<geosun::splat::core::Camera>>& cameras,
                                    const CancelCallback& cancel_requested = nullptr) {
        bool images_have_alpha = false;
        size_t alpha_count = 0;
        for (size_t i = 0; i < cameras.size(); ++i) {
            if (cancel_requested && (i % 64) == 0 && cancel_requested()) {
                throw LoadCancelledError("Image alpha probe cancelled");
            }

            const auto& cam = cameras[i];
            if (!cam->has_image())
                continue;
            auto ext = geosun::splat::core::path_to_utf8(cam->image_path().extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext == ".jpg" || ext == ".jpeg")
                continue;
            try {
                auto [w, h, c] = geosun::splat::core::get_image_info(cam->image_path());
                if (c == 4) {
                    cam->set_has_alpha(true);
                    images_have_alpha = true;
                    ++alpha_count;
                }
            } catch (const std::exception& e) {
                LOG_DEBUG("Failed to probe alpha for '{}': {}", cam->image_name(), e.what());
            }
        }
        if (alpha_count > 0) {
            LOG_INFO("Alpha channel detected in {}/{} images", alpha_count, cameras.size());
        }
        return images_have_alpha;
    }

} // namespace geosun::splat::io
