/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/camera.hpp"
#include <algorithm>
#include <map>
#include <optional>
#include <unordered_map>
#include <vector>

namespace geosun::splat::training {
    struct HoldoutAppearanceFrame {
        const geosun::splat::core::Camera* camera;
        bool training;
    };

    struct HoldoutAppearanceSelection {
        int left_uid;
        int right_uid;
        int camera_id;
        float fraction;
    };

    class HoldoutAppearanceIndex {
    public:
        explicit HoldoutAppearanceIndex(const std::vector<HoldoutAppearanceFrame>& capture) {
            std::map<std::pair<int, std::filesystem::path>, Group> folders;
            for (const auto& frame : capture) {
                const int id = frame.camera->camera_id();
                // The positions of all frames contribute to filename-based interpolation.
                folders[{id, frame.camera->image_path().parent_path().lexically_normal()}].push_back(&frame);
            }
            for (auto& [_, group] : folders)
                index_group(group);
        }

        [[nodiscard]] std::optional<HoldoutAppearanceSelection> lookup(int uid) const {
            const auto it = selections_.find(uid);
            if (it == selections_.end())
                return std::nullopt;
            return it->second;
        }

    private:
        using Group = std::vector<const HoldoutAppearanceFrame*>;
        std::unordered_map<int, HoldoutAppearanceSelection> selections_;

        void index_group(Group& group) {
            std::sort(group.begin(), group.end(), [](const auto* a, const auto* b) {
                if (a->camera->image_name() != b->camera->image_name())
                    return a->camera->image_name() < b->camera->image_name();
                return a->camera->uid() < b->camera->uid();
            });
            const auto end = group.size();
            size_t left = end;
            size_t right = 0;
            for (size_t i = 0; i < end; ++i) {
                const auto& query = *group[i];
                if (query.training) {
                    left = i;
                    continue;
                }
                if (right <= i) {
                    right = i + 1;
                    while (right < end && !group[right]->training)
                        ++right;
                }
                if (left == end && right == end)
                    continue;
                const auto a = left == end ? right : left;
                const auto b = right == end ? left : right;
                const float fraction = (a != b)
                                           ? static_cast<float>(i - a) / static_cast<float>(b - a)
                                           : 0.0f;
                const auto& before = *group[a];
                const auto& after = *group[b];
                selections_.emplace(query.camera->uid(), HoldoutAppearanceSelection{
                                                             before.camera->uid(), after.camera->uid(),
                                                             query.camera->camera_id(), fraction});
            }
        }
    };

    inline std::optional<HoldoutAppearanceSelection> select_holdout_appearance(
        const std::vector<HoldoutAppearanceFrame>& capture, const geosun::splat::core::Camera& query) {
        return HoldoutAppearanceIndex(capture).lookup(query.uid());
    }
} // namespace geosun::splat::training
