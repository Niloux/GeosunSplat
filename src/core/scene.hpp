/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/export.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/uuid.hpp"

#include <atomic>
#include <cstdint>
#include <glm/glm.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace geosun::splat::core {

    using NodeId = int32_t;
    constexpr NodeId NULL_NODE = -1;

    [[nodiscard]] LFS_CORE_API std::string makeUniqueNodeName(
        const std::unordered_set<std::string>& existing_names,
        std::string_view base_name);

    enum class NodeType : uint8_t {
        SPLAT,
        POINTCLOUD,
        GROUP,
        CROPBOX,
        DATASET,
        CAMERA_GROUP,
        CAMERA
    };

    [[nodiscard]] inline bool isSceneNodeParentCompatible(const NodeType parent,
                                                          const NodeType child) {
        if (child == NodeType::CROPBOX) {
            return parent == NodeType::SPLAT || parent == NodeType::POINTCLOUD;
        }
        return parent == NodeType::GROUP ||
               parent == NodeType::DATASET ||
               parent == NodeType::CAMERA_GROUP;
    }

    enum class CropRole : uint8_t {
        Primary,
        Secondary
    };

    struct CropBoxData {
        glm::vec3 min{-1.0f, -1.0f, -1.0f};
        glm::vec3 max{1.0f, 1.0f, 1.0f};
        bool inverse = false;
        bool enabled = false;
        glm::vec3 color{1.0f, 1.0f, 0.0f};
        float line_width = 2.0f;
        float flash_intensity = 0.0f;
        CropRole role = CropRole::Primary;
    };

    class Scene;

    class LFS_CORE_API SceneNode {
    public:
        SceneNode() = default;

        NodeId id = NULL_NODE;
        NodeId parent_id = NULL_NODE;
        std::vector<NodeId> children;
        Uuid uuid;
        NodeType type = NodeType::SPLAT;
        std::string name;

        std::unique_ptr<geosun::splat::core::SplatData> model;
        std::shared_ptr<geosun::splat::core::PointCloud> point_cloud;
        std::unique_ptr<CropBoxData> cropbox;
        std::atomic<size_t> gaussian_count{0};
        glm::vec3 centroid{0.0f};

        std::shared_ptr<geosun::splat::core::Camera> camera;
        int camera_uid = -1;
        bool training_enabled = true;

        std::string image_path;
        std::string mask_path;
        std::string depth_path;

        glm::mat4 local_transform{1.0f};
        bool visible = true;
        bool locked = false;

        mutable glm::mat4 world_transform{1.0f};
        mutable bool transform_dirty = true;

        [[nodiscard]] std::optional<CropRole> cropRole() const {
            if (cropbox)
                return cropbox->role;
            return std::nullopt;
        }

        [[nodiscard]] const glm::mat4& transform() const { return local_transform; }

    private:
        friend class Scene;
        struct ModelBoundsCache {
            const SplatData* model = nullptr;
            const void* means = nullptr;
            size_t count = 0;
            uint64_t content_generation = 0;
            uint64_t deleted_version = 0;
            glm::vec3 min{0.0f};
            glm::vec3 max{0.0f};
            bool valid = false;
            bool has_bounds = false;
        };
        mutable std::mutex model_bounds_mutex_;
        mutable ModelBoundsCache model_bounds_cache_;
    };

    class LFS_CORE_API Scene {
    public:
        using Node = SceneNode;

        enum class MutationType : uint32_t {
            NODE_ADDED = 1 << 0,
            NODE_REMOVED = 1 << 1,
            NODE_RENAMED = 1 << 2,
            NODE_REPARENTED = 1 << 3,
            TRANSFORM_CHANGED = 1 << 4,
            VISIBILITY_CHANGED = 1 << 5,
            MODEL_CHANGED = 1 << 6,
            CLEARED = 1 << 8,
            CAMERA_TRAINING_CHANGED = 1 << 9,
            CAMERA_MASK_CHANGED = 1 << 10,
        };

        Scene() = default;
        ~Scene() = default;

        Scene(const Scene&) = delete;
        Scene& operator=(const Scene&) = delete;

        Scene(Scene&&) = default;
        Scene& operator=(Scene&&) = default;

        void notifyMutation(MutationType type, bool transient = false);

        void removeNode(std::string name, bool keep_children = false);
        void removeNodeById(NodeId id, bool keep_children = false);
        void replaceNodeModel(const std::string& name, std::unique_ptr<geosun::splat::core::SplatData> model);
        void setNodeVisibility(const std::string& name, bool visible);
        void setNodeVisibility(NodeId id, bool visible);
        void setNodeLocked(const std::string& name, bool locked);
        void setNodeTransform(const std::string& name, const glm::mat4& transform);
        void setNodeTransform(NodeId id, const glm::mat4& transform);
        [[nodiscard]] glm::mat4 getNodeTransform(const std::string& name) const;
        [[nodiscard]] glm::mat4 getNodeTransform(NodeId id) const;
        void clear(bool internal_import = false);

        NodeId addGroup(const std::string& name, NodeId parent = NULL_NODE);
        NodeId addSplat(const std::string& name, std::unique_ptr<geosun::splat::core::SplatData> model,
                        NodeId parent = NULL_NODE, Uuid* inserted_uuid = nullptr);
        NodeId addPointCloud(const std::string& name, std::shared_ptr<geosun::splat::core::PointCloud> point_cloud,
                             NodeId parent = NULL_NODE);
        NodeId addCropBox(const std::string& name, NodeId parent_id, CropRole role = CropRole::Primary);
        NodeId addDataset(const std::string& name);
        NodeId addCameraGroup(const std::string& name, NodeId parent, size_t camera_count);
        NodeId addCamera(const std::string& name, NodeId parent, std::shared_ptr<geosun::splat::core::Camera> camera);

        [[nodiscard]] const glm::mat4& getWorldTransform(NodeId node) const;
        [[nodiscard]] std::vector<NodeId> getRootNodes() const;
        [[nodiscard]] SceneNode* getNodeById(NodeId id);
        [[nodiscard]] const SceneNode* getNodeById(NodeId id) const;
        [[nodiscard]] SceneNode* getNodeByUuid(const Uuid& uuid);
        [[nodiscard]] const SceneNode* getNodeByUuid(const Uuid& uuid) const;
        [[nodiscard]] NodeId getNodeIdByUuid(const Uuid& uuid) const;
        [[nodiscard]] Uuid getNodeUuid(NodeId id) const;

        [[nodiscard]] bool isNodeEffectivelyVisible(NodeId id) const;
        [[nodiscard]] bool isNodeEffectivelyLocked(NodeId id) const;
        [[nodiscard]] bool getNodeBounds(NodeId id, glm::vec3& out_min, glm::vec3& out_max) const;

        [[nodiscard]] NodeId getCropForRole(NodeId owner_id, CropRole role, NodeType type) const;
        [[nodiscard]] NodeId getCropBoxForSplat(NodeId splat_id) const;
        [[nodiscard]] CropBoxData* getCropBoxData(NodeId cropbox_id);
        [[nodiscard]] const CropBoxData* getCropBoxData(NodeId cropbox_id) const;
        void setCropBoxData(NodeId cropbox_id, const CropBoxData& data);

        void setInitialPointCloud(std::shared_ptr<geosun::splat::core::PointCloud> point_cloud);
        void setSceneCenter(geosun::splat::core::Tensor scene_center);
        void setTrainingDataOrigin(const glm::vec3& origin) { training_data_origin_ = origin; }
        [[nodiscard]] glm::vec3 getTrainingDataOrigin() const { return training_data_origin_; }
        void setImagesHaveAlpha(bool have_alpha) { images_have_alpha_ = have_alpha; }

        [[nodiscard]] std::shared_ptr<geosun::splat::core::PointCloud> getInitialPointCloud() const {
            return initial_point_cloud_;
        }
        [[nodiscard]] const SceneNode* getDatasetPointCloudNode() const;
        [[nodiscard]] const geosun::splat::core::Tensor& getSceneCenter() const { return scene_center_; }
        [[nodiscard]] bool imagesHaveAlpha() const { return images_have_alpha_; }
        [[nodiscard]] bool hasTrainingData() const;

        [[nodiscard]] std::shared_ptr<geosun::splat::core::Camera> getCameraByUid(int uid);
        [[nodiscard]] std::shared_ptr<const geosun::splat::core::Camera> getCameraByUid(int uid) const;
        [[nodiscard]] std::vector<std::shared_ptr<geosun::splat::core::Camera>> getAllCameras() const;
        [[nodiscard]] std::vector<std::shared_ptr<geosun::splat::core::Camera>> getActiveCameras() const;
        [[nodiscard]] size_t getActiveCameraCount() const;
        void setCameraTrainingEnabled(const std::string& name, bool enabled);
        void setCameraTrainingEnabled(NodeId id, bool enabled);
        [[nodiscard]] std::unordered_set<int> getTrainingDisabledCameraUids() const;
        [[nodiscard]] bool isCameraTrainingEnabled(int uid) const;

        [[nodiscard]] geosun::splat::core::SplatData* getTrainingModel();
        [[nodiscard]] const geosun::splat::core::SplatData* getTrainingModel() const;
        [[nodiscard]] size_t getTrainingModelGaussianCount() const;

        void setTrainingModelNode(const std::string& name);
        void setTrainingModelNode(NodeId id);
        void setTrainingModelNode(const Uuid& uuid);
        [[nodiscard]] const std::string& getTrainingModelNodeName() const { return training_model_node_; }
        [[nodiscard]] const Uuid& getTrainingModelNodeUuid() const { return training_model_uuid_; }
        [[nodiscard]] NodeId getTrainingModelNodeId() const;

        void setTrainingModel(std::unique_ptr<geosun::splat::core::SplatData> splat_data, const std::string& name);
        void syncTrainingModelTopology(size_t gaussian_count, bool notify_viewport = true);

        [[nodiscard]] size_t getNodeCount() const { return nodes_.size(); }
        [[nodiscard]] std::vector<const SceneNode*> getNodes() const;
        [[nodiscard]] const SceneNode* getNode(const std::string& name) const;
        [[nodiscard]] SceneNode* getMutableNode(const std::string& name);
        [[nodiscard]] NodeId getNodeIdByName(const std::string& name) const;
        [[nodiscard]] bool hasNodes() const { return !nodes_.empty(); }

        void markTransformDirty(NodeId node);
        void invalidateBounds() noexcept {
            bounds_generation_.fetch_add(1, std::memory_order_release);
        }
        [[nodiscard]] uint64_t renderGeneration() const noexcept {
            return render_generation_.load(std::memory_order_acquire);
        }

        void setLiveModelMutex(std::shared_mutex* mutex) noexcept {
            live_model_mutex_.store(mutex, std::memory_order_release);
        }
        [[nodiscard]] std::shared_mutex* liveModelMutex() const noexcept {
            return live_model_mutex_.load(std::memory_order_acquire);
        }

        enum class MergeStorageMode {
            Clone,
            BorrowSingleIdentity,
        };

        [[nodiscard]] static std::unique_ptr<geosun::splat::core::SplatData> mergeSplatsWithTransforms(
            const std::vector<std::pair<const geosun::splat::core::SplatData*, glm::mat4>>& splats,
            MergeStorageMode storage_mode = MergeStorageMode::Clone,
            int sh_degree_limit = -1);

    private:
        [[nodiscard]] NodeId insertNode(
            std::unique_ptr<SceneNode> node,
            bool allow_duplicate_name = false,
            std::optional<NodeId> preferred_id = std::nullopt,
            Uuid* inserted_uuid = nullptr);
        void removeNodeInternal(NodeId id, bool keep_children);
        void updateWorldTransform(const SceneNode& node) const;

        std::vector<std::unique_ptr<SceneNode>> nodes_;
        std::unordered_map<NodeId, size_t> id_to_index_;
        std::unordered_map<std::string, NodeId> name_to_id_;
        std::unordered_map<Uuid, NodeId> uuid_to_id_;
        NodeId next_node_id_ = 0;

        std::atomic<uint64_t> render_generation_{0};
        std::atomic<uint64_t> bounds_generation_{1};
        mutable std::atomic<std::shared_mutex*> live_model_mutex_{nullptr};

        std::shared_ptr<geosun::splat::core::PointCloud> initial_point_cloud_;
        glm::vec3 training_data_origin_{0.0f};
        geosun::splat::core::Tensor scene_center_;
        bool images_have_alpha_ = false;
        Uuid training_model_uuid_;
        std::string training_model_node_;
    };

} // namespace geosun::splat::core
