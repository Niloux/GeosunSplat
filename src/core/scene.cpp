/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/scene.hpp"

#include <utility>

namespace geosun::splat::core {

    void Scene::setTrainingModel(std::unique_ptr<SplatData> model) {
        training_model_ = std::move(model);
    }

    void Scene::setBackgroundModel(std::unique_ptr<SplatData> model) {
        background_model_ = std::move(model);
    }

    void Scene::setInitialPointCloud(std::shared_ptr<PointCloud> point_cloud) {
        initial_point_cloud_ = std::move(point_cloud);
    }

    void Scene::setCameras(std::vector<std::shared_ptr<Camera>> cameras) {
        cameras_ = std::move(cameras);
        disabled_camera_uids_.clear();
    }

    std::vector<std::shared_ptr<Camera>> Scene::getActiveCameras() const {
        std::vector<std::shared_ptr<Camera>> active;
        active.reserve(cameras_.size());
        for (const auto& cam : cameras_) {
            if (cam && !disabled_camera_uids_.contains(cam->uid())) {
                active.push_back(cam);
            }
        }
        return active;
    }

    std::shared_ptr<Camera> Scene::getCameraByUid(const int uid) {
        for (const auto& cam : cameras_) {
            if (cam && cam->uid() == uid) {
                return cam;
            }
        }
        return nullptr;
    }

    std::shared_ptr<const Camera> Scene::getCameraByUid(const int uid) const {
        for (const auto& cam : cameras_) {
            if (cam && cam->uid() == uid) {
                return cam;
            }
        }
        return nullptr;
    }

    void Scene::setCameraTrainingEnabled(const int uid, const bool enabled) {
        if (enabled) {
            disabled_camera_uids_.erase(uid);
        } else {
            disabled_camera_uids_.insert(uid);
        }
    }

    bool Scene::hasTrainingData() const noexcept {
        for (const auto& cam : cameras_) {
            if (cam) {
                return true;
            }
        }
        return false;
    }

    void Scene::setCropBox(CropBoxData data, const glm::mat4& world_transform) {
        cropbox_ = CropBoxEntry{
            .data = std::move(data),
            .world_transform = world_transform,
        };
    }

    void Scene::setSceneCenter(Tensor scene_center) {
        scene_center_ = std::move(scene_center);
    }

    void Scene::clear() {
        training_model_.reset();
        background_model_.reset();
        initial_point_cloud_.reset();
        cameras_.clear();
        disabled_camera_uids_.clear();
        cropbox_.reset();
        scene_center_ = {};
        training_data_origin_ = glm::vec3{0.0f};
        images_have_alpha_ = false;
    }

} // namespace geosun::splat::core
