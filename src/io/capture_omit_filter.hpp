/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#pragma once

#include "core/scene.hpp"
#include "core/uuid.hpp"

#include <span>
#include <unordered_set>

namespace geosun::splat::io::project {

    // Closes omit roots over scene descendants once. Unresolvable roots stay
    // in the set. Transient nodes are omit roots too: they are never saved,
    // whichever capture runs. KEYFRAME exclusion is orthogonal and lives in
    // each capture.
    class CaptureOmitFilter {
    public:
        CaptureOmitFilter(
            const geosun::splat::core::Scene& scene,
            std::span<const geosun::splat::core::Uuid> omit_roots) {
            omitted_.insert(omit_roots.begin(), omit_roots.end());
            for (const auto& uuid : omit_roots) {
                const auto* node = scene.getNodeByUuid(uuid);
                if (node == nullptr) {
                    continue;
                }
                collect_descendants(scene, *node);
            }
            for (const geosun::splat::core::SceneNode* node : scene.getNodes()) {
                if (node != nullptr && node->transient) {
                    omitted_.insert(node->uuid);
                    collect_descendants(scene, *node);
                }
            }
        }

        [[nodiscard]] bool omits(
            const geosun::splat::core::Uuid& uuid) const noexcept {
            return omitted_.contains(uuid);
        }

    private:
        void collect_descendants(
            const geosun::splat::core::Scene& scene,
            const geosun::splat::core::SceneNode& node) {
            for (const geosun::splat::core::NodeId child_id : node.children) {
                const geosun::splat::core::SceneNode* child =
                    scene.getNodeById(child_id);
                if (child == nullptr) {
                    continue;
                }
                omitted_.insert(child->uuid);
                collect_descendants(scene, *child);
            }
        }

        std::unordered_set<geosun::splat::core::Uuid> omitted_;
    };

} // namespace geosun::splat::io::project
