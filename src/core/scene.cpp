/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/scene.hpp"

#include "core/cuda/sh_layout.cuh"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/splat_data_transform.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <glm/gtc/matrix_transform.hpp>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <utility>

namespace geosun::splat::core {

    std::string makeUniqueNodeName(const std::unordered_set<std::string>& existing_names,
                                   const std::string_view base_name) {
        std::string unique_name(base_name);
        int counter = 2;
        while (existing_names.contains(unique_name)) {
            unique_name = std::string(base_name) + "_" + std::to_string(counter++);
        }
        return unique_name;
    }

    namespace {

        std::string makeUniqueNodeNameFromMap(const std::unordered_map<std::string, NodeId>& existing_names,
                                             const std::string& base_name) {
            std::string unique_name = base_name;
            int counter = 2;
            while (existing_names.contains(unique_name)) {
                unique_name = base_name + "_" + std::to_string(counter++);
            }
            return unique_name;
        }

        void syncCameraNodeAssetPaths(SceneNode& node) {
            node.image_path = geosun::splat::core::path_to_utf8(node.camera->image_path());
            node.mask_path = geosun::splat::core::path_to_utf8(node.camera->mask_path());
            node.depth_path = geosun::splat::core::path_to_utf8(node.camera->depth_path());
        }

        glm::vec3 computeCentroid(const geosun::splat::core::SplatData* model) {
            if (!model || model->size() == 0) {
                return glm::vec3(0.0f);
            }
            const auto& means = model->means_raw();
            if (!means.is_valid() || means.size(0) == 0) {
                return glm::vec3(0.0f);
            }
            const auto centroid_tensor = means.mean({0}, false);
            const glm::vec3 result(
                centroid_tensor.slice(0, 0, 1).item<float>(),
                centroid_tensor.slice(0, 1, 2).item<float>(),
                centroid_tensor.slice(0, 2, 3).item<float>());
            if (std::isnan(result.x) || std::isnan(result.y) || std::isnan(result.z)) {
                return glm::vec3(0.0f);
            }
            return result;
        }

    } // namespace

    void Scene::notifyMutation(const MutationType /*type*/, const bool /*transient*/) {
        render_generation_.fetch_add(1, std::memory_order_acq_rel);
        bounds_generation_.fetch_add(1, std::memory_order_release);
    }

    NodeId Scene::insertNode(
        std::unique_ptr<SceneNode> node,
        const bool allow_duplicate_name,
        const std::optional<NodeId> preferred_id,
        Uuid* inserted_uuid) {
        if (!node) {
            LOG_WARN("Cannot add null scene node");
            return NULL_NODE;
        }
        if (node->name.empty()) {
            LOG_WARN("Cannot add node with empty name");
            return NULL_NODE;
        }
        if (!allow_duplicate_name && name_to_id_.contains(node->name)) {
            LOG_WARN("Cannot add duplicate node '{}'", node->name);
            return NULL_NODE;
        }
        if (node->parent_id != NULL_NODE) {
            const auto* parent = getNodeById(node->parent_id);
            if (!parent) {
                LOG_WARN("Cannot add node '{}': parent id {} does not exist", node->name, node->parent_id);
                return NULL_NODE;
            }
            if (!isSceneNodeParentCompatible(parent->type, node->type)) {
                LOG_WARN("Cannot add node '{}': parent is incompatible", node->name);
                return NULL_NODE;
            }
        }

        const bool minted_uuid = node->uuid.is_nil();
        if (minted_uuid) {
            node->uuid = generate_uuid_v4();
        }
        if (uuid_to_id_.contains(node->uuid)) {
            LOG_ERROR("Cannot add node '{}': duplicate live UUID {}", node->name, node->uuid.to_string());
            assert(!minted_uuid && "UUIDv4 mint collided with a live scene node");
            return NULL_NODE;
        }
        assert(!node->uuid.is_nil());

        const NodeId id = preferred_id && *preferred_id >= 0 && !id_to_index_.contains(*preferred_id)
                              ? *preferred_id
                              : next_node_id_++;
        if (id >= next_node_id_) {
            next_node_id_ = id + 1;
        }
        node->id = id;
        const NodeId parent_id = node->parent_id;
        const std::string name = node->name;

        if (parent_id != NULL_NODE) {
            auto* parent = getNodeById(parent_id);
            assert(parent);
            parent->children.push_back(id);
        }

        id_to_index_[id] = nodes_.size();
        name_to_id_.try_emplace(name, id);
        const auto [uuid_it, uuid_inserted] = uuid_to_id_.emplace(node->uuid, id);
        (void)uuid_it;
        assert(uuid_inserted);
        nodes_.push_back(std::move(node));
        if (inserted_uuid) {
            *inserted_uuid = nodes_.back()->uuid;
        }
        notifyMutation(MutationType::NODE_ADDED);
        return id;
    }

    void Scene::removeNode(std::string name, const bool keep_children) {
        removeNodeById(getNodeIdByName(name), keep_children);
    }

    void Scene::removeNodeById(const NodeId id, const bool keep_children) {
        if (!getNodeById(id)) {
            return;
        }
        removeNodeInternal(id, keep_children);
    }

    void Scene::removeNodeInternal(const NodeId id, const bool keep_children) {
        auto idx_it = id_to_index_.find(id);
        if (idx_it == id_to_index_.end()) {
            return;
        }
        SceneNode* node = nodes_[idx_it->second].get();
        const NodeId parent_id = node->parent_id;

        if (parent_id != NULL_NODE) {
            if (auto* parent = getNodeById(parent_id)) {
                auto& children = parent->children;
                children.erase(std::remove(children.begin(), children.end(), id), children.end());
            }
        }

        if (keep_children) {
            for (const NodeId child_id : node->children) {
                if (auto* child = getNodeById(child_id)) {
                    child->parent_id = parent_id;
                    child->transform_dirty = true;
                    if (parent_id != NULL_NODE) {
                        if (auto* new_parent = getNodeById(parent_id)) {
                            new_parent->children.push_back(child_id);
                        }
                    }
                }
            }
        } else {
            const std::vector<NodeId> children_copy = node->children;
            for (const NodeId child_id : children_copy) {
                removeNodeInternal(child_id, false);
            }
        }

        idx_it = id_to_index_.find(id);
        if (idx_it == id_to_index_.end()) {
            return;
        }
        const size_t removed_index = idx_it->second;
        node = nodes_[removed_index].get();

        const std::string name_copy = node->name;
        const Uuid uuid_copy = node->uuid;
        const bool removed_training_model = (training_model_uuid_ == uuid_copy);

        const auto name_it = name_to_id_.find(name_copy);
        assert(name_it != name_to_id_.end());
        if (name_it != name_to_id_.end() && name_it->second == id) {
            name_to_id_.erase(name_it);
        }
        const size_t erased_uuids = uuid_to_id_.erase(uuid_copy);
        assert(erased_uuids == 1);
        static_cast<void>(erased_uuids);
        id_to_index_.erase(id);
        nodes_.erase(nodes_.begin() + static_cast<ptrdiff_t>(removed_index));
        if (!name_to_id_.contains(name_copy)) {
            const auto replacement = std::ranges::find(
                nodes_, name_copy,
                [](const std::unique_ptr<SceneNode>& candidate) { return candidate->name; });
            if (replacement != nodes_.end()) {
                name_to_id_.emplace(name_copy, (*replacement)->id);
            }
        }

        for (auto& [node_id, index] : id_to_index_) {
            if (index > removed_index) {
                --index;
            }
        }

        if (removed_training_model ||
            (!training_model_uuid_.is_nil() && getNodeByUuid(training_model_uuid_) == nullptr)) {
            training_model_uuid_ = {};
            training_model_node_.clear();
        }

        const bool has_point_cloud_nodes = std::any_of(
            nodes_.begin(), nodes_.end(),
            [](const std::unique_ptr<SceneNode>& n) { return n->type == NodeType::POINTCLOUD && n->point_cloud; });
        if (!has_point_cloud_nodes) {
            initial_point_cloud_.reset();
        }

        notifyMutation(MutationType::NODE_REMOVED);
    }

    void Scene::replaceNodeModel(const std::string& name, std::unique_ptr<geosun::splat::core::SplatData> model) {
        if (!model) {
            LOG_WARN("replaceNodeModel: model for node '{}' is null", name);
            return;
        }
        auto* node = getMutableNode(name);
        if (!node) {
            LOG_WARN("replaceNodeModel: node '{}' not found", name);
            return;
        }
        if (node->type != NodeType::SPLAT) {
            LOG_WARN("replaceNodeModel: node '{}' is not a splat node", name);
            return;
        }
        const size_t gaussian_count = static_cast<size_t>(model->size());
        const glm::vec3 centroid = computeCentroid(model.get());
        node->model = std::move(model);
        node->gaussian_count.store(gaussian_count, std::memory_order_release);
        node->centroid = centroid;
        notifyMutation(MutationType::MODEL_CHANGED);
    }

    void Scene::setNodeVisibility(const std::string& name, const bool visible) {
        const auto it = name_to_id_.find(name);
        if (it != name_to_id_.end()) {
            setNodeVisibility(it->second, visible);
        }
    }

    void Scene::setNodeVisibility(const NodeId id, const bool visible) {
        if (auto* node = getNodeById(id); node && node->visible != visible) {
            node->visible = visible;
            notifyMutation(MutationType::VISIBILITY_CHANGED);
        }
    }

    void Scene::setNodeLocked(const std::string& name, const bool locked) {
        if (auto* node = getMutableNode(name); node && node->locked != locked) {
            node->locked = locked;
            notifyMutation(MutationType::TRANSFORM_CHANGED);
        }
    }

    void Scene::setNodeTransform(const std::string& name, const glm::mat4& transform) {
        setNodeTransform(getNodeIdByName(name), transform);
    }

    void Scene::setNodeTransform(const NodeId id, const glm::mat4& transform) {
        auto* node = getNodeById(id);
        if (node && !isNodeEffectivelyLocked(id)) {
            node->local_transform = transform;
            markTransformDirty(id);
            notifyMutation(MutationType::TRANSFORM_CHANGED);
        } else if (node) {
            LOG_WARN("Cannot transform '{}': node is locked", node->name);
        }
    }

    glm::mat4 Scene::getNodeTransform(const std::string& name) const {
        return getNodeTransform(getNodeIdByName(name));
    }

    glm::mat4 Scene::getNodeTransform(const NodeId id) const {
        const auto* node = getNodeById(id);
        return node ? node->local_transform : glm::mat4(1.0f);
    }

    void Scene::clear(const bool /*internal_import*/) {
        nodes_.clear();
        id_to_index_.clear();
        name_to_id_.clear();
        uuid_to_id_.clear();
        initial_point_cloud_.reset();
        scene_center_ = {};
        training_data_origin_ = glm::vec3{0.0f};
        images_have_alpha_ = false;
        training_model_uuid_ = {};
        training_model_node_.clear();
        notifyMutation(MutationType::CLEARED);
    }

    NodeId Scene::addGroup(const std::string& name, const NodeId parent) {
        if (parent != NULL_NODE) {
            const auto* parent_node = getNodeById(parent);
            if (!parent_node || !isSceneNodeParentCompatible(parent_node->type, NodeType::GROUP)) {
                return NULL_NODE;
            }
        }
        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent;
        node->type = NodeType::GROUP;
        node->name = name;
        return insertNode(std::move(node));
    }

    NodeId Scene::addSplat(const std::string& name, std::unique_ptr<geosun::splat::core::SplatData> model,
                           const NodeId parent, Uuid* inserted_uuid) {
        if (!model) {
            LOG_WARN("Cannot add splat node '{}': model is null", name);
            return NULL_NODE;
        }
        if (parent != NULL_NODE) {
            const auto* parent_node = getNodeById(parent);
            if (!parent_node || !isSceneNodeParentCompatible(parent_node->type, NodeType::SPLAT)) {
                return NULL_NODE;
            }
        }
        if (getNodeIdByName(name) != NULL_NODE) {
            LOG_WARN("Cannot add duplicate splat node '{}'", name);
            return NULL_NODE;
        }

        const size_t gaussian_count = static_cast<size_t>(model->size());
        const glm::vec3 centroid = computeCentroid(model.get());

        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent;
        node->type = NodeType::SPLAT;
        node->name = name;
        node->model = std::move(model);
        node->gaussian_count.store(gaussian_count, std::memory_order_release);
        node->centroid = centroid;
        return insertNode(std::move(node), false, std::nullopt, inserted_uuid);
    }

    NodeId Scene::addPointCloud(const std::string& name, std::shared_ptr<geosun::splat::core::PointCloud> point_cloud,
                                const NodeId parent) {
        if (!point_cloud) {
            LOG_WARN("Cannot add point cloud node '{}': point cloud is null", name);
            return NULL_NODE;
        }
        if (parent != NULL_NODE) {
            const auto* parent_node = getNodeById(parent);
            if (!parent_node || !isSceneNodeParentCompatible(parent_node->type, NodeType::POINTCLOUD)) {
                return NULL_NODE;
            }
        }

        const size_t point_count = point_cloud->size();
        const glm::vec3 centroid = [&]() {
            if (point_count == 0) {
                return glm::vec3(0.0f);
            }
            auto means_cpu = point_cloud->means.cpu();
            auto acc = means_cpu.accessor<float, 2>();
            glm::vec3 sum(0.0f);
            for (size_t i = 0; i < point_count; ++i) {
                sum.x += acc(i, 0);
                sum.y += acc(i, 1);
                sum.z += acc(i, 2);
            }
            return sum / static_cast<float>(point_count);
        }();

        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent;
        node->type = NodeType::POINTCLOUD;
        node->name = name;
        node->point_cloud = std::move(point_cloud);
        node->gaussian_count.store(point_count, std::memory_order_release);
        node->centroid = centroid;
        return insertNode(std::move(node));
    }

    NodeId Scene::addCropBox(const std::string& name, const NodeId parent_id, const CropRole role) {
        assert(parent_id != NULL_NODE && "CropBox must have a parent splat node");
        const auto* parent = getNodeById(parent_id);
        if (!parent || !isSceneNodeParentCompatible(parent->type, NodeType::CROPBOX)) {
            return NULL_NODE;
        }
        if (const NodeId existing = getCropForRole(parent_id, role, NodeType::CROPBOX); existing != NULL_NODE) {
            return existing;
        }

        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent_id;
        node->type = NodeType::CROPBOX;
        node->name = makeUniqueNodeNameFromMap(name_to_id_, name);
        node->cropbox = std::make_unique<CropBoxData>();
        node->cropbox->role = role;

        glm::vec3 bounds_min, bounds_max;
        if (getNodeBounds(parent_id, bounds_min, bounds_max)) {
            const glm::vec3 center = (bounds_min + bounds_max) * 0.5f;
            const glm::vec3 half_size = glm::max((bounds_max - bounds_min) * 0.5f, glm::vec3(1e-4f));
            node->cropbox->min = -half_size;
            node->cropbox->max = half_size;
            node->local_transform = glm::translate(glm::mat4(1.0f), center);
        }
        return insertNode(std::move(node));
    }

    NodeId Scene::addDataset(const std::string& name) {
        auto node = std::make_unique<SceneNode>();
        node->parent_id = NULL_NODE;
        node->type = NodeType::DATASET;
        node->name = name;
        return insertNode(std::move(node));
    }

    NodeId Scene::addCameraGroup(const std::string& name, const NodeId parent, const size_t camera_count) {
        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent;
        node->type = NodeType::CAMERA_GROUP;
        node->name = name;
        node->gaussian_count.store(camera_count, std::memory_order_release);
        return insertNode(std::move(node));
    }

    NodeId Scene::addCamera(const std::string& name, const NodeId parent,
                            std::shared_ptr<geosun::splat::core::Camera> camera) {
        assert(camera && "Camera object cannot be null");
        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent;
        node->type = NodeType::CAMERA;
        node->name = makeUniqueNodeNameFromMap(name_to_id_, name);
        node->camera = std::move(camera);
        node->camera_uid = node->camera->uid();
        syncCameraNodeAssetPaths(*node);
        return insertNode(std::move(node));
    }

    const glm::mat4& Scene::getWorldTransform(const NodeId node_id) const {
        const auto* node = getNodeById(node_id);
        if (!node) {
            static const glm::mat4 IDENTITY{1.0f};
            return IDENTITY;
        }
        updateWorldTransform(*node);
        return node->world_transform;
    }

    std::vector<NodeId> Scene::getRootNodes() const {
        std::vector<NodeId> roots;
        for (const auto& node : nodes_) {
            if (node->parent_id == NULL_NODE) {
                roots.push_back(node->id);
            }
        }
        return roots;
    }

    SceneNode* Scene::getNodeById(const NodeId id) {
        const auto it = id_to_index_.find(id);
        return it == id_to_index_.end() ? nullptr : nodes_[it->second].get();
    }

    const SceneNode* Scene::getNodeById(const NodeId id) const {
        const auto it = id_to_index_.find(id);
        return it == id_to_index_.end() ? nullptr : nodes_[it->second].get();
    }

    SceneNode* Scene::getNodeByUuid(const Uuid& uuid) {
        return getNodeById(getNodeIdByUuid(uuid));
    }

    const SceneNode* Scene::getNodeByUuid(const Uuid& uuid) const {
        return getNodeById(getNodeIdByUuid(uuid));
    }

    NodeId Scene::getNodeIdByUuid(const Uuid& uuid) const {
        const auto it = uuid_to_id_.find(uuid);
        return it == uuid_to_id_.end() ? NULL_NODE : it->second;
    }

    Uuid Scene::getNodeUuid(const NodeId id) const {
        const auto* node = getNodeById(id);
        return node ? node->uuid : Uuid{};
    }

    std::vector<const SceneNode*> Scene::getNodes() const {
        std::vector<const SceneNode*> result;
        result.reserve(nodes_.size());
        for (const auto& node : nodes_) {
            result.push_back(node.get());
        }
        return result;
    }

    const SceneNode* Scene::getNode(const std::string& name) const {
        const auto it = name_to_id_.find(name);
        return it == name_to_id_.end() ? nullptr : getNodeById(it->second);
    }

    SceneNode* Scene::getMutableNode(const std::string& name) {
        const auto it = name_to_id_.find(name);
        if (it == name_to_id_.end()) {
            return nullptr;
        }
        render_generation_.fetch_add(1, std::memory_order_acq_rel);
        return getNodeById(it->second);
    }

    NodeId Scene::getNodeIdByName(const std::string& name) const {
        const auto it = name_to_id_.find(name);
        return it == name_to_id_.end() ? NULL_NODE : it->second;
    }

    bool Scene::isNodeEffectivelyVisible(const NodeId id) const {
        const auto* node = getNodeById(id);
        if (!node || !node->visible) {
            return false;
        }
        return node->parent_id == NULL_NODE || isNodeEffectivelyVisible(node->parent_id);
    }

    bool Scene::isNodeEffectivelyLocked(NodeId id) const {
        while (const auto* node = getNodeById(id)) {
            if (node->locked) {
                return true;
            }
            id = node->parent_id;
        }
        return false;
    }

    void Scene::markTransformDirty(const NodeId node_id) {
        auto* node = getNodeById(node_id);
        if (!node || node->transform_dirty) {
            return;
        }
        node->transform_dirty = true;
        for (const NodeId child_id : node->children) {
            markTransformDirty(child_id);
        }
    }

    void Scene::updateWorldTransform(const SceneNode& node) const {
        if (!node.transform_dirty) {
            return;
        }
        if (node.parent_id == NULL_NODE) {
            node.world_transform = node.local_transform;
        } else if (const auto* parent = getNodeById(node.parent_id)) {
            updateWorldTransform(*parent);
            node.world_transform = parent->world_transform * node.local_transform;
        } else {
            node.world_transform = node.local_transform;
        }
        node.transform_dirty = false;
    }

    bool Scene::getNodeBounds(const NodeId id, glm::vec3& out_min, glm::vec3& out_max) const {
        const auto* node = getNodeById(id);
        if (!node) {
            return false;
        }

        bool has_bounds = false;
        glm::vec3 total_min(std::numeric_limits<float>::max());
        glm::vec3 total_max(std::numeric_limits<float>::lowest());

        const auto expand_bounds = [&](const glm::vec3& min_b, const glm::vec3& max_b) {
            total_min = glm::min(total_min, min_b);
            total_max = glm::max(total_max, max_b);
            has_bounds = true;
        };

        if (node->model && node->model->size() > 0) {
            const auto generation = bounds_generation_.load(std::memory_order_acquire);
            const auto* means = node->model->means_raw().data_ptr();
            const auto count = node->model->size();
            const auto deleted_version = node->model->deleted_mask_version();
            std::lock_guard lock(node->model_bounds_mutex_);
            auto& cached = node->model_bounds_cache_;
            if (!cached.valid || cached.model != node->model.get() ||
                cached.means != means || cached.count != count ||
                cached.content_generation != generation ||
                cached.deleted_version != deleted_version) {
                cached.valid = false;
                cached.has_bounds = geosun::splat::core::compute_bounds(*node->model, cached.min, cached.max);
                cached.model = node->model.get();
                cached.means = means;
                cached.count = count;
                cached.content_generation = generation;
                cached.deleted_version = deleted_version;
                cached.valid = true;
            }
            if (cached.has_bounds) {
                expand_bounds(cached.min, cached.max);
            }
        }

        if (node->point_cloud && node->point_cloud->size() > 0) {
            auto means_cpu = node->point_cloud->means.cpu();
            auto acc = means_cpu.accessor<float, 2>();
            glm::vec3 pc_min(std::numeric_limits<float>::max());
            glm::vec3 pc_max(std::numeric_limits<float>::lowest());
            for (int64_t i = 0; i < node->point_cloud->size(); ++i) {
                pc_min.x = std::min(pc_min.x, acc(i, 0));
                pc_min.y = std::min(pc_min.y, acc(i, 1));
                pc_min.z = std::min(pc_min.z, acc(i, 2));
                pc_max.x = std::max(pc_max.x, acc(i, 0));
                pc_max.y = std::max(pc_max.y, acc(i, 1));
                pc_max.z = std::max(pc_max.z, acc(i, 2));
            }
            expand_bounds(pc_min, pc_max);
        }

        if (node->type == NodeType::CROPBOX && node->cropbox) {
            expand_bounds(node->cropbox->min, node->cropbox->max);
        }

        for (const NodeId child_id : node->children) {
            const auto* child_node = getNodeById(child_id);
            if (child_node && child_node->type == NodeType::CROPBOX) {
                continue;
            }
            glm::vec3 child_min, child_max;
            if (getNodeBounds(child_id, child_min, child_max) && child_node) {
                const glm::mat4& child_transform = child_node->local_transform;
                const glm::vec3 corners[8] = {
                    {child_min.x, child_min.y, child_min.z},
                    {child_max.x, child_min.y, child_min.z},
                    {child_min.x, child_max.y, child_min.z},
                    {child_max.x, child_max.y, child_min.z},
                    {child_min.x, child_min.y, child_max.z},
                    {child_max.x, child_min.y, child_max.z},
                    {child_min.x, child_max.y, child_max.z},
                    {child_max.x, child_max.y, child_max.z}};
                for (const auto& corner : corners) {
                    const glm::vec3 transformed = glm::vec3(child_transform * glm::vec4(corner, 1.0f));
                    expand_bounds(transformed, transformed);
                }
            }
        }

        if (has_bounds) {
            out_min = total_min;
            out_max = total_max;
        }
        return has_bounds;
    }

    NodeId Scene::getCropForRole(const NodeId owner_id, const CropRole role, const NodeType type) const {
        const auto* owner = getNodeById(owner_id);
        if (!owner) {
            return NULL_NODE;
        }
        for (const NodeId id : owner->children) {
            const auto* child = getNodeById(id);
            if (child && child->type == type && child->cropRole() == role) {
                return id;
            }
        }
        return NULL_NODE;
    }

    NodeId Scene::getCropBoxForSplat(const NodeId splat_id) const {
        return getCropForRole(splat_id, CropRole::Primary, NodeType::CROPBOX);
    }

    CropBoxData* Scene::getCropBoxData(const NodeId cropbox_id) {
        auto* node = getNodeById(cropbox_id);
        return (!node || node->type != NodeType::CROPBOX) ? nullptr : node->cropbox.get();
    }

    const CropBoxData* Scene::getCropBoxData(const NodeId cropbox_id) const {
        const auto* node = getNodeById(cropbox_id);
        return (!node || node->type != NodeType::CROPBOX) ? nullptr : node->cropbox.get();
    }

    void Scene::setCropBoxData(const NodeId cropbox_id, const CropBoxData& data) {
        auto* node = getNodeById(cropbox_id);
        if (!node || node->type != NodeType::CROPBOX || !node->cropbox) {
            return;
        }
        const CropRole role = node->cropbox->role;
        *node->cropbox = data;
        node->cropbox->role = role;
    }

    bool Scene::hasTrainingData() const {
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera) {
                return true;
            }
        }
        return false;
    }

    const SceneNode* Scene::getDatasetPointCloudNode() const {
        if (initial_point_cloud_) {
            for (const auto& node : nodes_) {
                if (node->type == NodeType::POINTCLOUD && node->point_cloud == initial_point_cloud_) {
                    return node.get();
                }
            }
        }
        for (const auto& node : nodes_) {
            if (node->type != NodeType::POINTCLOUD || !node->point_cloud) {
                continue;
            }
            for (auto* parent = getNodeById(node->parent_id); parent; parent = getNodeById(parent->parent_id)) {
                if (parent->type == NodeType::DATASET) {
                    return node.get();
                }
            }
        }
        return nullptr;
    }

    void Scene::setInitialPointCloud(std::shared_ptr<geosun::splat::core::PointCloud> point_cloud) {
        initial_point_cloud_ = std::move(point_cloud);
    }

    void Scene::setSceneCenter(geosun::splat::core::Tensor scene_center) {
        scene_center_ = std::move(scene_center);
    }

    std::shared_ptr<geosun::splat::core::Camera> Scene::getCameraByUid(const int uid) {
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera && node->camera->uid() == uid) {
                return node->camera;
            }
        }
        return nullptr;
    }

    std::shared_ptr<const geosun::splat::core::Camera> Scene::getCameraByUid(const int uid) const {
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera && node->camera->uid() == uid) {
                return node->camera;
            }
        }
        return nullptr;
    }

    std::vector<std::shared_ptr<geosun::splat::core::Camera>> Scene::getAllCameras() const {
        std::vector<std::shared_ptr<geosun::splat::core::Camera>> cameras;
        cameras.reserve(nodes_.size());
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera) {
                cameras.push_back(node->camera);
            }
        }
        return cameras;
    }

    std::vector<std::shared_ptr<geosun::splat::core::Camera>> Scene::getActiveCameras() const {
        std::vector<std::shared_ptr<geosun::splat::core::Camera>> result;
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera && node->training_enabled) {
                result.push_back(node->camera);
            }
        }
        return result;
    }

    size_t Scene::getActiveCameraCount() const {
        size_t count = 0;
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera && node->training_enabled) {
                ++count;
            }
        }
        return count;
    }

    void Scene::setCameraTrainingEnabled(const std::string& name, const bool enabled) {
        const NodeId id = getNodeIdByName(name);
        if (id != NULL_NODE) {
            setCameraTrainingEnabled(id, enabled);
        }
    }

    void Scene::setCameraTrainingEnabled(const NodeId id, const bool enabled) {
        auto* node = getNodeById(id);
        if (node && node->type == NodeType::CAMERA && node->training_enabled != enabled) {
            node->training_enabled = enabled;
            notifyMutation(MutationType::CAMERA_TRAINING_CHANGED);
        }
    }

    std::unordered_set<int> Scene::getTrainingDisabledCameraUids() const {
        std::unordered_set<int> result;
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera && !node->training_enabled) {
                result.insert(node->camera->uid());
            }
        }
        return result;
    }

    bool Scene::isCameraTrainingEnabled(const int uid) const {
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera && node->camera->uid() == uid) {
                return node->training_enabled;
            }
        }
        return true;
    }

    void Scene::setTrainingModelNode(const std::string& name) {
        if (name.empty()) {
            setTrainingModelNode(Uuid{});
            return;
        }
        const auto* node = getNode(name);
        if (!node) {
            LOG_ERROR("Cannot set training model node: display label '{}' does not resolve", name);
            setTrainingModelNode(Uuid{});
            return;
        }
        setTrainingModelNode(node->uuid);
    }

    void Scene::setTrainingModelNode(const NodeId id) {
        if (id == NULL_NODE) {
            setTrainingModelNode(Uuid{});
            return;
        }
        const auto* node = getNodeById(id);
        if (!node) {
            LOG_ERROR("Cannot set training model node: NodeId {} does not resolve", id);
            setTrainingModelNode(Uuid{});
            return;
        }
        setTrainingModelNode(node->uuid);
    }

    void Scene::setTrainingModelNode(const Uuid& uuid) {
        if (uuid.is_nil()) {
            training_model_uuid_ = {};
            training_model_node_.clear();
            return;
        }
        const auto* node = getNodeByUuid(uuid);
        if (!node) {
            LOG_ERROR("Cannot set training model node: UUID {} does not resolve", uuid.to_string());
            training_model_uuid_ = {};
            training_model_node_.clear();
            return;
        }
        training_model_uuid_ = uuid;
        training_model_node_ = node->name;
    }

    NodeId Scene::getTrainingModelNodeId() const {
        return training_model_uuid_.is_nil() ? NULL_NODE : getNodeIdByUuid(training_model_uuid_);
    }

    void Scene::setTrainingModel(std::unique_ptr<geosun::splat::core::SplatData> splat_data, const std::string& name) {
        if (const NodeId existing_id = getNodeIdByName(name); existing_id != NULL_NODE) {
            const auto* existing = getNodeById(existing_id);
            if (!existing || existing->type != NodeType::SPLAT) {
                LOG_WARN("Cannot set training model '{}': existing node is not a splat", name);
                return;
            }
            replaceNodeModel(name, std::move(splat_data));
            setTrainingModelNode(existing_id);
            return;
        }
        const NodeId id = addSplat(name, std::move(splat_data));
        if (id != NULL_NODE) {
            setTrainingModelNode(id);
        }
    }

    void Scene::syncTrainingModelTopology(const size_t gaussian_count, const bool notify_viewport) {
        if (auto* const node = getNodeByUuid(training_model_uuid_)) {
            node->gaussian_count.store(gaussian_count, std::memory_order_release);
        }
        invalidateBounds();
        if (notify_viewport) {
            render_generation_.fetch_add(1, std::memory_order_acq_rel);
        }
    }

    geosun::splat::core::SplatData* Scene::getTrainingModel() {
        SceneNode* node = getNodeByUuid(training_model_uuid_);
        return node ? node->model.get() : nullptr;
    }

    const geosun::splat::core::SplatData* Scene::getTrainingModel() const {
        const auto* node = getNodeByUuid(training_model_uuid_);
        return node ? node->model.get() : nullptr;
    }

    size_t Scene::getTrainingModelGaussianCount() const {
        const auto* node = getNodeByUuid(training_model_uuid_);
        if (!node || !node->model) {
            return 0;
        }
        const size_t count = node->gaussian_count.load(std::memory_order_acquire);
        return count - std::min(count, node->model->deleted_count());
    }

    std::unique_ptr<geosun::splat::core::SplatData> Scene::mergeSplatsWithTransforms(
        const std::vector<std::pair<const geosun::splat::core::SplatData*, glm::mat4>>& splats,
        const MergeStorageMode storage_mode,
        const int sh_degree_limit) {
        if (splats.empty()) {
            return nullptr;
        }

        if (sh_degree_limit < -1 || sh_degree_limit > 3)
            throw std::invalid_argument("SH degree limit must be -1 or between 0 and 3.");

        const auto has_lod_tree = [](const auto& entry) {
            return entry.first->lod_tree && entry.first->lod_tree->has_tree();
        };
        const bool keeps_lod_tree = storage_mode == MergeStorageMode::BorrowSingleIdentity &&
                                    splats.size() == 1 && splats.front().second == glm::mat4{1.0f} &&
                                    !splats.front().first->has_deleted_mask();
        if (!keeps_lod_tree && std::any_of(splats.begin(), splats.end(), has_lod_tree)) {
            std::vector<geosun::splat::core::SplatData> leaves;
            leaves.reserve(splats.size());
            std::vector<std::pair<const geosun::splat::core::SplatData*, glm::mat4>> flat_splats;
            flat_splats.reserve(splats.size());
            for (const auto& entry : splats) {
                if (!has_lod_tree(entry)) {
                    flat_splats.push_back(entry);
                    continue;
                }
                auto extracted = geosun::splat::core::extract_lod_leaves(*entry.first);
                if (!extracted) {
                    LOG_ERROR("Cannot merge an LOD model: {}", extracted.error().detail());
                    return nullptr;
                }
                if (extracted->size() == 0)
                    continue;
                leaves.push_back(std::move(*extracted));
                flat_splats.emplace_back(&leaves.back(), entry.second);
            }
            if (flat_splats.empty())
                return nullptr;
            const auto flat_mode = flat_splats.size() == 1 && !leaves.empty()
                                       ? MergeStorageMode::BorrowSingleIdentity
                                       : storage_mode;
            return mergeSplatsWithTransforms(flat_splats, flat_mode, sh_degree_limit);
        }

        const auto storage_degree = [sh_degree_limit](const geosun::splat::core::SplatData& model) {
            return sh_degree_limit < 0 ? model.get_max_sh_degree()
                                       : std::min({sh_degree_limit, model.get_active_sh_degree(), model.get_max_sh_degree()});
        };
        const auto limit_degree = [sh_degree_limit, &storage_degree](std::unique_ptr<geosun::splat::core::SplatData> result) {
            if (result && sh_degree_limit >= 0) {
                const int effective = storage_degree(*result);
                if (result->get_max_sh_degree() > effective)
                    result->set_sh_degree(effective);
            }
            return result;
        };

        int max_sh = 0;
        int max_active_sh = 0;
        for (const auto& [model, _] : splats) {
            max_sh = std::max(max_sh, storage_degree(*model));
            max_active_sh = std::max(max_active_sh, std::min(model->get_active_sh_degree(), storage_degree(*model)));
        }

        static const glm::mat4 IDENTITY{1.0f};
        const bool all_identity = std::all_of(
            splats.begin(), splats.end(),
            [](const auto& entry) { return entry.second == IDENTITY; });

        const auto shN_requires_float_materialize = [](const geosun::splat::core::SplatData& src) {
            return src.shN_raw().is_valid() && src.shN_raw().numel() > 0 &&
                   (src.shN_raw().dtype() != geosun::splat::core::DataType::Float32 ||
                    src.shN_value_quantized() || src.shN_ieee_f16());
        };

        const auto clone_filtered_swizzled = [&](const geosun::splat::core::SplatData& src)
            -> std::unique_ptr<geosun::splat::core::SplatData> {
            if (!src.has_deleted_mask()) {
                const int active_sh = src.get_active_sh_degree();
                auto result = std::make_unique<geosun::splat::core::SplatData>(
                    src.get_max_sh_degree(),
                    src.means_raw().clone(),
                    src.sh0_raw().clone(),
                    src.shN_raw().is_valid() ? src.shN_raw().clone() : geosun::splat::core::Tensor{},
                    src.scaling_raw().clone(),
                    src.rotation_raw().clone(),
                    src.opacity_raw().clone(),
                    src.get_scene_scale(),
                    geosun::splat::core::SplatData::ShNLayout::Swizzled);
                result->set_active_sh_degree(
                    active_sh,
                    (src.shN_value_quantized() && src.shN_value_bounds().is_valid())
                        ? src.shN_value_bounds().clone()
                        : geosun::splat::core::Tensor{});
                if (src.has_spherical_beta()) {
                    result->set_sb_params(src.sb_params_raw().clone(), src.get_sb_lobes());
                }
                return limit_degree(std::move(result));
            }

            const auto keep_mask = src.deleted().logical_not();
            const size_t visible = static_cast<size_t>(keep_mask.sum_scalar());
            if (visible == 0) {
                return nullptr;
            }

            const int active_sh = src.get_active_sh_degree();
            const auto layout_rest = static_cast<std::uint32_t>(src.max_sh_coeffs_rest());

            if (layout_rest > 0 && src.shN_raw().is_valid() && src.shN_raw().numel() > 0 &&
                shN_requires_float_materialize(src)) {
                auto kept_indices = keep_mask.nonzero();
                if (kept_indices.ndim() == 2) {
                    kept_indices = kept_indices.squeeze(1);
                }
                kept_indices = kept_indices.to(geosun::splat::core::DataType::Int32)
                                   .to(geosun::splat::core::Device::CPU);
                auto shN_canon = src.shN_canonical_cpu_rows(kept_indices);
                auto result = std::make_unique<geosun::splat::core::SplatData>(
                    src.get_max_sh_degree(),
                    src.means_raw().index_select(0, keep_mask).contiguous(),
                    src.sh0_raw().index_select(0, keep_mask).contiguous(),
                    std::move(shN_canon),
                    src.scaling_raw().index_select(0, keep_mask).contiguous(),
                    src.rotation_raw().index_select(0, keep_mask).contiguous(),
                    src.opacity_raw().index_select(0, keep_mask).contiguous(),
                    src.get_scene_scale(),
                    geosun::splat::core::SplatData::ShNLayout::Canonical);
                result->set_active_sh_degree(active_sh);
                if (src.has_spherical_beta()) {
                    result->set_sb_params(
                        src.sb_params_raw().index_select(0, keep_mask).contiguous(),
                        src.get_sb_lobes());
                }
                return limit_degree(std::move(result));
            }

            geosun::splat::core::Tensor shN;
            if (layout_rest > 0 && src.shN_raw().is_valid() && src.shN_raw().numel() > 0) {
                auto kept_indices = keep_mask.nonzero();
                if (kept_indices.ndim() == 2) {
                    kept_indices = kept_indices.squeeze(1);
                }
                kept_indices = kept_indices.to(geosun::splat::core::DataType::Int32);
                shN = geosun::splat::core::Tensor::zeros_direct(
                    geosun::splat::core::TensorShape({geosun::splat::core::sh_swizzled_float_count(visible, layout_rest)}),
                    geosun::splat::core::sh_swizzled_float_count(visible, layout_rest),
                    geosun::splat::core::Device::CUDA);
                geosun::splat::core::shN_swizzled_gather_self(
                    src.shN_raw().ptr<float>(),
                    shN.ptr<float>(),
                    kept_indices.ptr<int>(),
                    visible,
                    0,
                    layout_rest,
                    shN.stream());
            }

            auto result = std::make_unique<geosun::splat::core::SplatData>(
                src.get_max_sh_degree(),
                src.means_raw().index_select(0, keep_mask).contiguous(),
                src.sh0_raw().index_select(0, keep_mask).contiguous(),
                std::move(shN),
                src.scaling_raw().index_select(0, keep_mask).contiguous(),
                src.rotation_raw().index_select(0, keep_mask).contiguous(),
                src.opacity_raw().index_select(0, keep_mask).contiguous(),
                src.get_scene_scale(),
                geosun::splat::core::SplatData::ShNLayout::Swizzled);
            result->set_active_sh_degree(active_sh);
            if (src.has_spherical_beta()) {
                result->set_sb_params(
                    src.sb_params_raw().index_select(0, keep_mask).contiguous(),
                    src.get_sb_lobes());
            }
            return limit_degree(std::move(result));
        };

        const auto ensure_float_swizzled_shN = [&](geosun::splat::core::SplatData& piece) {
            if (!shN_requires_float_materialize(piece))
                return;
            geosun::splat::core::Tensor canonical = piece.shN_canonical();
            piece.shN_set_from_canonical(canonical, piece.means().capacity());
        };

        if (all_identity) {
            if (splats.size() == 1) {
                const auto* const src = splats[0].first;

                if (storage_mode == MergeStorageMode::BorrowSingleIdentity && !src->has_deleted_mask()) {
                    const int active_sh = src->get_active_sh_degree();
                    auto result = std::make_unique<geosun::splat::core::SplatData>(
                        src->get_max_sh_degree(),
                        src->means_raw(),
                        src->sh0_raw(),
                        src->shN_raw().is_valid() ? src->shN_raw() : geosun::splat::core::Tensor{},
                        src->scaling_raw(),
                        src->rotation_raw(),
                        src->opacity_raw(),
                        src->get_scene_scale(),
                        geosun::splat::core::SplatData::ShNLayout::Swizzled);
                    result->set_active_sh_degree(
                        active_sh,
                        (src->shN_value_quantized() && src->shN_value_bounds().is_valid())
                            ? src->shN_value_bounds()
                            : geosun::splat::core::Tensor{});
                    if (src->lod_tree) {
                        result->lod_tree =
                            std::make_unique<geosun::splat::core::SplatLodTree>(
                                *src->lod_tree);
                    }
                    if (src->has_spherical_beta()) {
                        result->set_sb_params(src->sb_params_raw(), src->get_sb_lobes());
                    }
                    return limit_degree(std::move(result));
                }

                return clone_filtered_swizzled(*src);
            }

            size_t total_visible = 0;
            int max_active_sh_identity = 0;
            int max_storage_sh = 0;
            bool has_shN = false;
            int max_sb_lobes = 0;
            float total_scale = 0.0f;
            const auto device = splats.front().first->means_raw().device();

            for (const auto& [model, _] : splats) {
                const size_t visible = model->has_deleted_mask()
                                           ? static_cast<size_t>(model->visible_count())
                                           : static_cast<size_t>(model->size());
                total_visible += visible;
                total_scale += model->get_scene_scale();
                max_active_sh_identity = std::max(max_active_sh_identity, std::min(model->get_active_sh_degree(), storage_degree(*model)));
                max_storage_sh = std::max(max_storage_sh, storage_degree(*model));
                has_shN = has_shN || (storage_degree(*model) > 0 &&
                                      model->shN_raw().is_valid() && model->shN_raw().numel() > 0);
                if (model->has_spherical_beta()) {
                    max_sb_lobes = std::max(max_sb_lobes, model->get_sb_lobes());
                }
            }

            if (total_visible == 0) {
                return nullptr;
            }

            const auto dst_layout_rest = sh_rest_coefficients_for_degree(max_storage_sh);
            geosun::splat::core::Tensor means = geosun::splat::core::Tensor::empty({total_visible, 3}, device);
            geosun::splat::core::Tensor sh0 = geosun::splat::core::Tensor::empty({total_visible, 1, 3}, device);
            geosun::splat::core::Tensor scaling = geosun::splat::core::Tensor::empty({total_visible, 3}, device);
            geosun::splat::core::Tensor rotation = geosun::splat::core::Tensor::empty({total_visible, 4}, device);
            geosun::splat::core::Tensor opacity = geosun::splat::core::Tensor::empty({total_visible, 1}, device);
            geosun::splat::core::Tensor shN = has_shN
                                        ? geosun::splat::core::Tensor::zeros_direct(
                                              geosun::splat::core::TensorShape({geosun::splat::core::sh_swizzled_float_count(total_visible, dst_layout_rest)}),
                                              geosun::splat::core::sh_swizzled_float_count(total_visible, dst_layout_rest),
                                              geosun::splat::core::Device::CUDA)
                                        : geosun::splat::core::Tensor{};
            geosun::splat::core::Tensor merged_sb_identity;
            if (max_sb_lobes > 0) {
                merged_sb_identity = geosun::splat::core::Tensor::zeros(
                    {total_visible, static_cast<size_t>(max_sb_lobes * geosun::splat::core::SplatData::SB_PARAMS_PER_LOBE)},
                    device);
                for (int l = 0; l < max_sb_lobes; ++l) {
                    const size_t base = static_cast<size_t>(l * geosun::splat::core::SplatData::SB_PARAMS_PER_LOBE);
                    merged_sb_identity.slice(1, base, base + 3).fill_(-10.0f);
                }
            }

            size_t offset = 0;
            for (const auto& [model, _] : splats) {
                auto piece = clone_filtered_swizzled(*model);
                if (!piece || piece->size() == 0) {
                    continue;
                }
                ensure_float_swizzled_shN(*piece);
                const size_t visible = static_cast<size_t>(piece->size());

                means.slice(0, offset, offset + visible).copy_from(piece->means_raw());
                sh0.slice(0, offset, offset + visible).copy_from(piece->sh0_raw());
                scaling.slice(0, offset, offset + visible).copy_from(piece->scaling_raw());
                rotation.slice(0, offset, offset + visible).copy_from(piece->rotation_raw());
                opacity.slice(0, offset, offset + visible).copy_from(piece->opacity_raw());

                const auto src_layout_rest = static_cast<std::uint32_t>(piece->max_sh_coeffs_rest());
                if (shN.is_valid() && src_layout_rest > 0 && piece->shN_raw().is_valid() &&
                    piece->shN_raw().numel() > 0) {
                    geosun::splat::core::shN_swizzled_copy_contiguous(
                        piece->shN_raw().ptr<float>(),
                        shN.ptr<float>(),
                        visible,
                        offset,
                        src_layout_rest,
                        dst_layout_rest,
                        shN.stream());
                }
                if (merged_sb_identity.is_valid() && piece->has_spherical_beta()) {
                    const size_t src_cols = static_cast<size_t>(
                        piece->get_sb_lobes() * geosun::splat::core::SplatData::SB_PARAMS_PER_LOBE);
                    merged_sb_identity.slice(0, offset, offset + visible)
                        .slice(1, 0, src_cols)
                        .copy_from(piece->sb_params_raw());
                }

                offset += visible;
            }

            auto result = std::make_unique<geosun::splat::core::SplatData>(
                max_storage_sh,
                std::move(means),
                std::move(sh0),
                std::move(shN),
                std::move(scaling),
                std::move(rotation),
                std::move(opacity),
                total_scale / static_cast<float>(splats.size()),
                geosun::splat::core::SplatData::ShNLayout::Swizzled);
            result->set_active_sh_degree(max_active_sh_identity);
            if (max_sb_lobes > 0 && merged_sb_identity.is_valid()) {
                result->set_sb_params(std::move(merged_sb_identity), max_sb_lobes);
            }
            return limit_degree(std::move(result));
        }

        const int shN_coeffs = static_cast<int>(sh_rest_coefficients_for_degree(max_sh));
        std::vector<geosun::splat::core::Tensor> means_list, sh0_list, shN_list, scaling_list, rotation_list, opacity_list;
        std::vector<geosun::splat::core::Tensor> sb_list;
        std::vector<size_t> piece_sizes;
        means_list.reserve(splats.size());
        sh0_list.reserve(splats.size());
        scaling_list.reserve(splats.size());
        rotation_list.reserve(splats.size());
        opacity_list.reserve(splats.size());
        sb_list.reserve(splats.size());
        piece_sizes.reserve(splats.size());
        if (shN_coeffs > 0)
            shN_list.reserve(splats.size());
        std::vector<size_t> shN_sizes;
        if (shN_coeffs > 0)
            shN_sizes.reserve(splats.size());
        std::vector<std::uint32_t> shN_layout_rests;
        if (shN_coeffs > 0)
            shN_layout_rests.reserve(splats.size());

        float total_scale = 0.0f;
        size_t total_count = 0;
        int max_sb_lobes = 0;

        for (const auto& [model, world_transform] : splats) {
            auto transformed = clone_filtered_swizzled(*model);
            if (!transformed || transformed->size() == 0) {
                total_scale += model->get_scene_scale();
                continue;
            }

            try {
                geosun::splat::core::transform(*transformed, world_transform);
            } catch (const std::exception& e) {
                LOG_ERROR("Failed to transform splat data while merging scene nodes: {}", e.what());
                return nullptr;
            }

            ensure_float_swizzled_shN(*transformed);

            means_list.push_back(transformed->means_raw().clone());
            sh0_list.push_back(transformed->sh0_raw().clone());
            scaling_list.push_back(transformed->scaling_raw().clone());
            rotation_list.push_back(transformed->rotation_raw().clone());
            opacity_list.push_back(transformed->opacity_raw().clone());
            piece_sizes.push_back(static_cast<size_t>(transformed->size()));
            if (transformed->has_spherical_beta()) {
                max_sb_lobes = std::max(max_sb_lobes, transformed->get_sb_lobes());
                sb_list.push_back(transformed->sb_params_raw().clone());
            } else {
                sb_list.emplace_back();
            }

            if (shN_coeffs > 0) {
                shN_sizes.push_back(static_cast<size_t>(transformed->size()));
                shN_layout_rests.push_back(static_cast<std::uint32_t>(transformed->max_sh_coeffs_rest()));
                shN_list.push_back(transformed->shN_raw().is_valid()
                                       ? transformed->shN_raw().clone()
                                       : geosun::splat::core::Tensor{});
            }

            total_count += static_cast<size_t>(transformed->size());
            total_scale += model->get_scene_scale();
        }

        if (means_list.empty() || total_count == 0) {
            return nullptr;
        }

        geosun::splat::core::Tensor merged_shN;
        if (shN_coeffs > 0) {
            merged_shN = geosun::splat::core::Tensor::zeros_direct(
                geosun::splat::core::TensorShape({geosun::splat::core::sh_swizzled_float_count(total_count, shN_coeffs)}),
                geosun::splat::core::sh_swizzled_float_count(total_count, shN_coeffs),
                geosun::splat::core::Device::CUDA);

            size_t offset = 0;
            for (size_t i = 0; i < shN_list.size(); ++i) {
                const size_t count = shN_sizes[i];
                const auto src_layout_rest = shN_layout_rests[i];
                if (src_layout_rest > 0 && shN_list[i].is_valid() && shN_list[i].numel() > 0) {
                    geosun::splat::core::shN_swizzled_copy_contiguous(
                        shN_list[i].ptr<float>(),
                        merged_shN.ptr<float>(),
                        count,
                        offset,
                        src_layout_rest,
                        static_cast<std::uint32_t>(shN_coeffs),
                        merged_shN.stream());
                }
                offset += count;
            }
        }

        auto result = std::make_unique<geosun::splat::core::SplatData>(
            max_sh,
            geosun::splat::core::Tensor::cat(means_list, 0),
            geosun::splat::core::Tensor::cat(sh0_list, 0),
            std::move(merged_shN),
            geosun::splat::core::Tensor::cat(scaling_list, 0),
            geosun::splat::core::Tensor::cat(rotation_list, 0),
            geosun::splat::core::Tensor::cat(opacity_list, 0),
            total_scale / static_cast<float>(splats.size()),
            geosun::splat::core::SplatData::ShNLayout::Swizzled);
        result->set_active_sh_degree(max_active_sh);
        if (max_sb_lobes > 0) {
            geosun::splat::core::Tensor merged_sb = geosun::splat::core::Tensor::zeros(
                {total_count, static_cast<size_t>(max_sb_lobes * geosun::splat::core::SplatData::SB_PARAMS_PER_LOBE)},
                result->means_raw().device());
            for (int l = 0; l < max_sb_lobes; ++l) {
                const size_t base = static_cast<size_t>(l * geosun::splat::core::SplatData::SB_PARAMS_PER_LOBE);
                merged_sb.slice(1, base, base + 3).fill_(-10.0f);
            }
            size_t offset = 0;
            for (size_t i = 0; i < piece_sizes.size(); ++i) {
                const size_t count = piece_sizes[i];
                if (sb_list[i].is_valid() && sb_list[i].numel() > 0) {
                    const size_t src_cols = static_cast<size_t>(sb_list[i].size(1));
                    merged_sb.slice(0, offset, offset + count)
                        .slice(1, 0, src_cols)
                        .copy_from(sb_list[i]);
                }
                offset += count;
            }
            result->set_sb_params(std::move(merged_sb), max_sb_lobes);
        }

        return limit_degree(std::move(result));
    }

} // namespace geosun::splat::core
