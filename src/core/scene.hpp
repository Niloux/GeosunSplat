/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/export.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"

#include <atomic>
#include <glm/glm.hpp>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <unordered_set>
#include <vector>

namespace geosun::splat::core {

    struct CropBoxData {
        glm::vec3 min{-1.0f, -1.0f, -1.0f};
        glm::vec3 max{1.0f, 1.0f, 1.0f};
        bool inverse = false;
        bool enabled = false;
        glm::vec3 color{1.0f, 1.0f, 0.0f};
        float line_width = 2.0f;
        float flash_intensity = 0.0f;
    };

    struct CropBoxEntry {
        CropBoxData data;
        glm::mat4 world_transform{1.0f};
    };

    class LFS_CORE_API Scene {
    public:
        Scene() = default;
        ~Scene() = default;

        Scene(const Scene&) = delete;
        Scene& operator=(const Scene&) = delete;
        Scene(Scene&&) = delete;
        Scene& operator=(Scene&&) = delete;

        void setTrainingModel(std::unique_ptr<SplatData> model);
        [[nodiscard]] SplatData* getTrainingModel() noexcept { return training_model_.get(); }
        [[nodiscard]] const SplatData* getTrainingModel() const noexcept { return training_model_.get(); }

        void setBackgroundModel(std::unique_ptr<SplatData> model);
        void clearBackgroundModel() noexcept { background_model_.reset(); }
        [[nodiscard]] SplatData* getBackgroundModel() noexcept { return background_model_.get(); }
        [[nodiscard]] const SplatData* getBackgroundModel() const noexcept { return background_model_.get(); }

        void setInitialPointCloud(std::shared_ptr<PointCloud> point_cloud);
        [[nodiscard]] std::shared_ptr<PointCloud> getInitialPointCloud() const noexcept {
            return initial_point_cloud_;
        }

        void setCameras(std::vector<std::shared_ptr<Camera>> cameras);
        [[nodiscard]] const std::vector<std::shared_ptr<Camera>>& getAllCameras() const noexcept {
            return cameras_;
        }
        [[nodiscard]] std::vector<std::shared_ptr<Camera>> getActiveCameras() const;
        [[nodiscard]] std::shared_ptr<Camera> getCameraByUid(int uid);
        [[nodiscard]] std::shared_ptr<const Camera> getCameraByUid(int uid) const;
        void setCameraTrainingEnabled(int uid, bool enabled);
        [[nodiscard]] bool hasTrainingData() const noexcept;

        void setCropBox(CropBoxData data, const glm::mat4& world_transform = glm::mat4{1.0f});
        void clearCropBox() noexcept { cropbox_.reset(); }
        [[nodiscard]] const std::optional<CropBoxEntry>& getCropBox() const noexcept { return cropbox_; }

        void setSceneCenter(Tensor scene_center);
        [[nodiscard]] const Tensor& getSceneCenter() const noexcept { return scene_center_; }

        void setTrainingDataOrigin(const glm::vec3& origin) noexcept { training_data_origin_ = origin; }
        [[nodiscard]] glm::vec3 getTrainingDataOrigin() const noexcept { return training_data_origin_; }

        void setImagesHaveAlpha(bool have_alpha) noexcept { images_have_alpha_ = have_alpha; }
        [[nodiscard]] bool imagesHaveAlpha() const noexcept { return images_have_alpha_; }

        void setLiveModelMutex(std::shared_mutex* mutex) noexcept {
            live_model_mutex_.store(mutex, std::memory_order_release);
        }
        [[nodiscard]] std::shared_mutex* liveModelMutex() const noexcept {
            return live_model_mutex_.load(std::memory_order_acquire);
        }

        void clear();

    private:
        std::unique_ptr<SplatData> training_model_;
        std::unique_ptr<SplatData> background_model_;
        std::shared_ptr<PointCloud> initial_point_cloud_;
        std::vector<std::shared_ptr<Camera>> cameras_;
        std::unordered_set<int> disabled_camera_uids_;
        std::optional<CropBoxEntry> cropbox_;
        Tensor scene_center_;
        glm::vec3 training_data_origin_{0.0f};
        bool images_have_alpha_ = false;
        mutable std::atomic<std::shared_mutex*> live_model_mutex_{nullptr};
    };

} // namespace geosun::splat::core
