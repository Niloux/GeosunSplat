/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "core/mapped_file.hpp"
#include "core/point_cloud.hpp"
#include "core/tensor.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <glm/glm.hpp>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace geosun::splat::geometry {
    class BoundingBox;
}

namespace geosun::splat::core {

    namespace param {
        struct TrainingParameters;
    }

    inline constexpr std::uint32_t kShChannels = 3u;
    inline constexpr std::uint32_t kShMaxCoeffsRest = 15u;

    [[nodiscard]] inline constexpr std::uint32_t sh_rest_coefficients_for_degree(int degree) noexcept {
        if (degree <= 0) {
            return 0u;
        }
        const auto d = std::min<std::uint32_t>(static_cast<std::uint32_t>(degree), 3u);
        return (d + 1u) * (d + 1u) - 1u;
    }

    [[nodiscard]] inline constexpr int sh_degree_for_rest_coefficients(std::uint32_t active_coeffs_rest) noexcept {
        if (active_coeffs_rest >= 15u)
            return 3;
        if (active_coeffs_rest >= 8u)
            return 2;
        if (active_coeffs_rest >= 3u)
            return 1;
        return 0;
    }

    // Per-node tree metadata in the exact layouts the GPU traversal consumes.
    struct NodeBoundsRecord {
        float x = 0.0f, y = 0.0f, z = 0.0f, size = 0.0f;
    };
    struct NodeLinksRecord {
        uint32_t child_start = 0;
        // child_count:16 | level:8 | flags:8 (bit0 leaf, bit1 root, bit2 lodOpacity)
        uint32_t packed = 0;
        uint32_t parent = 0xFFFFFFFFu;
        uint32_t logical = 0xFFFFFFFFu;

        [[nodiscard]] uint32_t childCount() const { return packed & 0xffffu; }
        [[nodiscard]] uint32_t level() const { return (packed >> 16u) & 0xffu; }
    };
    static_assert(sizeof(NodeBoundsRecord) == 16);
    static_assert(sizeof(NodeLinksRecord) == 16);

    // On-disk .rad.meta sidecar records (20 B/node): bounds quantized against
    // a per-chunk frame so 1B-leaf trees fit a ~34 GB cache. Centers are u16
    // against the chunk AABB (error ≤ extent/65535); sizes are u16 over the
    // chunk's log-size range (relative error ≤ range/65535).
    struct RadMetaBoundsQ {
        uint16_t qx = 0, qy = 0, qz = 0, qsize = 0;
    };
    struct RadMetaLinksQ {
        uint32_t child_start = 0;
        // Same encoding as NodeLinksRecord::packed; logical is derived as
        // chunk * kChunkSplats + offset at expansion time.
        uint32_t packed = 0;
        uint32_t parent = 0xFFFFFFFFu;
    };
    // Per-chunk payload range + dequantization frame (sidecar chunk table).
    struct RadMetaChunkRecord {
        uint64_t payload_offset = 0;
        uint64_t payload_bytes = 0;
        float bbox_min[3] = {0.0f, 0.0f, 0.0f};
        float bbox_extent[3] = {0.0f, 0.0f, 0.0f};
        float log_size_min = 0.0f;
        float log_size_range = 0.0f;

        [[nodiscard]] glm::vec3 dequantCenter(const RadMetaBoundsQ& q) const {
            constexpr float kInv = 1.0f / 65535.0f;
            return {bbox_min[0] + static_cast<float>(q.qx) * kInv * bbox_extent[0],
                    bbox_min[1] + static_cast<float>(q.qy) * kInv * bbox_extent[1],
                    bbox_min[2] + static_cast<float>(q.qz) * kInv * bbox_extent[2]};
        }
        [[nodiscard]] float dequantSize(const RadMetaBoundsQ& q) const {
            constexpr float kInv = 1.0f / 65535.0f;
            return std::exp(log_size_min + static_cast<float>(q.qsize) * kInv * log_size_range);
        }
    };
    static_assert(sizeof(RadMetaBoundsQ) == 8);
    static_assert(sizeof(RadMetaLinksQ) == 12);
    static_assert(sizeof(RadMetaChunkRecord) == 48);

    struct SplatLodTree {
        static constexpr std::size_t kChunkSplats = 2'048;
        static constexpr uint32_t kInvalidPage = 0xFFFFFFFFu;

        struct ChunkFileRange {
            uint64_t file_offset = 0;
            uint64_t file_bytes = 0;
            uint64_t payload_offset = 0;
            uint64_t payload_bytes = 0;
            uint64_t file_base = 0;
            uint64_t file_count = 0;
            uint64_t base = 0;
            uint64_t count = 0;
        };

        struct RadSource {
            std::filesystem::path path;
            uint32_t chunk_size = static_cast<uint32_t>(kChunkSplats);
            uint64_t metadata_bytes = 0;
            std::vector<ChunkFileRange> chunks;

            [[nodiscard]] bool valid() const { return !path.empty() && !chunks.empty(); }
        };

        // Memory-mapped per-node metadata from a .rad.meta sidecar; replaces
        // the in-RAM vectors for out-of-core models (23 B/node does not scale
        // to billions of nodes). Copies share the mapping.
        struct NodeMetaView {
            std::shared_ptr<MappedFile> file;
            const RadMetaBoundsQ* bounds = nullptr;
            const RadMetaLinksQ* links = nullptr;
            const RadMetaChunkRecord* chunks = nullptr;
            std::size_t node_count = 0;
            std::size_t chunk_count = 0;
            std::size_t leaf_count = 0;

            [[nodiscard]] bool valid() const {
                return file != nullptr && bounds != nullptr && links != nullptr &&
                       chunks != nullptr && node_count > 0;
            }
            [[nodiscard]] const RadMetaChunkRecord& chunkOf(const std::size_t node) const {
                return chunks[node / kChunkSplats];
            }
        };

        std::vector<uint16_t> child_count;
        std::vector<uint32_t> child_start;
        std::vector<uint8_t> lod_level;
        std::vector<glm::vec3> centers;
        std::vector<float> sizes;
        std::vector<uint32_t> page_to_chunk;
        std::vector<uint32_t> chunk_to_page;
        RadSource rad_source;
        NodeMetaView meta_view;
        bool lod_opacity_encoded = false;

        size_t total_nodes() const {
            return meta_view.valid() ? meta_view.node_count : child_count.size();
        }
        size_t chunk_count() const { return (total_nodes() + kChunkSplats - 1) / kChunkSplats; }
        bool has_tree() const { return total_nodes() > 0; }
        // True when the per-node vectors are materialized in RAM (legacy and
        // in-core models); false when only the sidecar view backs the tree.
        bool nodes_in_memory() const { return !child_count.empty(); }

        [[nodiscard]] uint32_t child_start_at(const std::size_t i) const {
            return meta_view.valid() ? meta_view.links[i].child_start : child_start[i];
        }
        [[nodiscard]] uint16_t child_count_at(const std::size_t i) const {
            return meta_view.valid() ? static_cast<uint16_t>(meta_view.links[i].packed & 0xffffu)
                                     : child_count[i];
        }
        [[nodiscard]] uint8_t level_at(const std::size_t i) const {
            return meta_view.valid()
                       ? static_cast<uint8_t>((meta_view.links[i].packed >> 16u) & 0xffu)
                       : (i < lod_level.size() ? lod_level[i] : 0);
        }
        [[nodiscard]] glm::vec3 center_at(const std::size_t i) const {
            return meta_view.valid() ? meta_view.chunkOf(i).dequantCenter(meta_view.bounds[i])
                                     : centers[i];
        }
        [[nodiscard]] float size_at(const std::size_t i) const {
            return meta_view.valid() ? meta_view.chunkOf(i).dequantSize(meta_view.bounds[i])
                                     : sizes[i];
        }
    };

    /**
     * @brief Core data structure for Gaussian splat representation
     *
     * Contains the fundamental attributes of a Gaussian splat scene:
     * - Positions (means)
     * - Spherical harmonics coefficients (sh0, shN)
     * - Scaling factors
     * - Rotation quaternions
     * - Opacity values
     *
     * Note: Gradients are managed by AdamOptimizer, not SplatData.
     */
    class LFS_CORE_API SplatData {
    public:
        SplatData() = default;
        ~SplatData();

        // Delete copy operations
        SplatData(const SplatData&) = delete;
        SplatData& operator=(const SplatData&) = delete;

        // Custom move operations
        SplatData(SplatData&& other) noexcept;
        SplatData& operator=(SplatData&& other) noexcept;

        // Constructor (shN is canonical contiguous float32 [N, K_rest, 3] or empty for SH0)
        SplatData(int sh_degree,
                  Tensor means,
                  Tensor sh0,
                  Tensor shN,
                  Tensor scaling,
                  Tensor rotation,
                  Tensor opacity,
                  float scene_scale);

        // Deep-copies scalars and tensors. Skips capacity hook,
        // LOD tree, and layout generation.
        [[nodiscard]] SplatData clone() const;

        // Deep-copy tensor state onto an already-created CUDA stream. Device
        // copies remain ordered on `stream`; callers synchronize before using
        // the returned snapshot from another thread. CPU tensors are copied
        // synchronously because they do not participate in CUDA transfers.
        [[nodiscard]] SplatData clone_async(cudaStream_t stream) const;

        // clone() onto another device.
        [[nodiscard]] SplatData to(Device device) const;

        // ========== Computed getters ==========
        Tensor get_means() const;
        Tensor get_opacity() const;  // Returns sigmoid(opacity_raw)
        Tensor get_rotation() const; // Returns normalized quaternions
        Tensor get_scaling() const;  // Returns exp(scaling_raw)
        Tensor get_shs() const;      // Returns concatenated sh0 + shN

        struct FrozenTailSnapshot {
            Tensor means;
            Tensor sh0;
            Tensor scaling;
            Tensor rotation;
            Tensor opacity;
            std::size_t count = 0;

            [[nodiscard]] bool empty() const noexcept { return count == 0u; }
        };

        // ========== Simple inline getters ==========
        int get_active_sh_degree() const { return _active_sh_degree; }
        int get_max_sh_degree() const { return _max_sh_degree; }
        float get_scene_scale() const { return _scene_scale; }
        void set_scene_scale(float scene_scale) { _scene_scale = scene_scale; }
        unsigned long size() const { return static_cast<unsigned long>(_means.shape()[0]); }
        [[nodiscard]] std::size_t active_trainable_count() const noexcept {
            const std::size_t total = static_cast<std::size_t>(size());
            return (_active_trainable_count > 0u && _active_trainable_count < total)
                       ? _active_trainable_count
                       : total;
        }
        [[nodiscard]] bool has_frozen_tail() const noexcept {
            const std::size_t total = static_cast<std::size_t>(size());
            return _active_trainable_count > 0u && _active_trainable_count < total;
        }
        [[nodiscard]] std::size_t frozen_tail_count() const noexcept {
            return has_frozen_tail() ? (static_cast<std::size_t>(size()) - _active_trainable_count) : 0u;
        }
        void set_active_trainable_count(const std::size_t count) noexcept {
            const std::size_t total = static_cast<std::size_t>(size());
            _active_trainable_count = (count > 0u && count < total) ? count : 0u;
        }

        // Appends diffuse SH0 external proxy splats onto [active_trainable_count, N_total) without
        // expanding sb_params or shN. The appended tail renders in exact depth-sorted order and
        // propagates transmittance gradients onto [0, active_trainable_count) while receiving zero
        // parameter gradients and zero Adam/MRNF state.
        void append_frozen_tail(const SplatData& proxy_sh0);
        // Temporarily detaches [active_trainable_count, N_total) into a compact GPU snapshot so
        // topology mutations (MRNF refine/prune, Morton reorder) touch strictly [0, N_active).
        [[nodiscard]] FrozenTailSnapshot detach_frozen_tail();
        // Re-attaches a detached frozen tail onto the end of [0, N_active) and restores active count.
        void reattach_frozen_tail(FrozenTailSnapshot&& tail);
        // Permanently drops the frozen tail, leaving only [0, active_trainable_count).
        void strip_frozen_tail();

        class ScopedFrozenTailDetach {
        public:
            explicit ScopedFrozenTailDetach(SplatData* model)
                : model_(model) {
                if (model_ && model_->has_frozen_tail()) {
                    tail_ = model_->detach_frozen_tail();
                }
            }
            ~ScopedFrozenTailDetach() {
                if (model_ && !tail_.empty()) {
                    model_->reattach_frozen_tail(std::move(tail_));
                }
            }
            ScopedFrozenTailDetach(const ScopedFrozenTailDetach&) = delete;
            ScopedFrozenTailDetach& operator=(const ScopedFrozenTailDetach&) = delete;

        private:
            SplatData* model_ = nullptr;
            FrozenTailSnapshot tail_{};
        };

        // ========== Raw tensor access (for optimization) ==========
        inline Tensor& means() { return _means; }
        inline const Tensor& means() const { return _means; }
        inline Tensor& means_raw() { return _means; }
        inline const Tensor& means_raw() const { return _means; }
        inline Tensor& opacity_raw() { return _opacity; }
        inline const Tensor& opacity_raw() const { return _opacity; }
        inline Tensor& rotation_raw() { return _rotation; }
        inline const Tensor& rotation_raw() const { return _rotation; }
        inline Tensor& scaling_raw() { return _scaling; }
        inline const Tensor& scaling_raw() const { return _scaling; }
        inline Tensor& sh0() { return _sh0; }
        inline const Tensor& sh0() const { return _sh0; }
        inline Tensor& sh0_raw() { return _sh0; }
        inline const Tensor& sh0_raw() const { return _sh0; }

        static constexpr int MAX_SB_LOBES = 8;
        static constexpr int SB_PARAMS_PER_LOBE = 6;

        inline Tensor& sb_params() { return _sb_params; }
        inline const Tensor& sb_params() const { return _sb_params; }
        inline Tensor& sb_params_raw() { return _sb_params; }
        inline const Tensor& sb_params_raw() const { return _sb_params; }
        [[nodiscard]] int get_sb_lobes() const { return _sb_lobes; }
        [[nodiscard]] bool has_spherical_beta() const {
            return _sb_lobes > 0 && _sb_params.is_valid() &&
                   _sb_params.ndim() == 2 &&
                   (_sb_params.shape()[0] == size() || _sb_params.shape()[0] == active_trainable_count()) &&
                   _sb_params.shape()[1] == static_cast<size_t>(_sb_lobes) * SB_PARAMS_PER_LOBE;
        }
        void set_sb_params(Tensor sb_params, int sb_lobes);
        void init_spherical_beta(int sb_lobes, float min_beta = 0.0f);
        void clear_spherical_beta();
        void reserve_spherical_beta(size_t capacity);
        [[nodiscard]] static Tensor make_spherical_beta_rows(size_t n, int sb_lobes, uint32_t seed, float min_beta = 0.0f);

        // shN is either invalid/empty (for SH0 training/export models) or a
        // canonical contiguous float32 tensor of shape [N, K_rest, 3] (for
        // external SH1-3 viewing and offline evaluation).
        inline Tensor& shN() { return _shN; }
        inline const Tensor& shN() const { return _shN; }
        inline Tensor& shN_raw() { return _shN; }
        inline const Tensor& shN_raw() const { return _shN; }

        // Non-SH display attrs (rotation / log-scale / logit opacity) as IEEE f16.
        // Means stay Float32.
        [[nodiscard]] bool non_sh_attrs_f16() const {
            return _rotation.is_valid() && _rotation.dtype() == DataType::Float16 &&
                   _scaling.is_valid() && _scaling.dtype() == DataType::Float16 &&
                   _opacity.is_valid() && _opacity.dtype() == DataType::Float16;
        }

        // Materialise a contiguous [N, K, 3] float32 copy of resident shN storage where
        // K = sh_rest_coeffs of the max SH degree. Always allocates a new tensor — not a view.
        Tensor shN_canonical() const;

        // Host-side copy of canonical [N, K, 3] float32 SH-rest storage.
        Tensor shN_canonical_cpu() const;

        // Gather resident canonical Float32 rows into owned canonical Float32 CPU storage.
        // Indices must be rank-1 CPU integers; call at a model read boundary.
        // The one-argument form includes all stored SH bands.
        Tensor shN_canonical_cpu_rows(const Tensor& row_indices) const;
        Tensor shN_canonical_cpu_rows(const Tensor& row_indices, int degree) const;

        // Host-side variant for export paths (delegates to shN_canonical_cpu()).
        Tensor shN_canonical_cpu_gpu_decoded() const;

        // Host-side PLY variant. Copies resident canonical SH storage into the
        // final [N, 3*K] channel-major PLY rest layout.
        Tensor shN_ply_rest_cpu() const;

        // Clone resident SH storage while retaining capacity headroom.
        [[nodiscard]] Tensor clone_shN_storage() const;

        // Synchronize every unique non-null CUDA home stream, then re-home all valid CUDA
        // tensor members onto the default stream. Call before a trainer destroys its streams.
        void detach_from_streams();

        // Replace _shN with a canonical contiguous float32 [N, K_rest, 3] tensor.
        // `canonical` may be [N, K, 3] or [N, K*3]; K may be 0 for SH degree 0.
        void shN_set_from_canonical(const Tensor& canonical, size_t capacity = 0);

        // Number of "rest" SH coefficients implied by the current active SH degree
        // (0 / 3 / 8 / 15 for degree 0 / 1 / 2 / 3).
        size_t active_sh_coeffs_rest() const;

        // Number of resident "rest" SH coefficients implied by the current max SH degree.
        size_t max_sh_coeffs_rest() const;

        // ========== Soft deletion (for undo/redo crop support) ==========
        Tensor& deleted() { return _deleted; }
        [[nodiscard]] const Tensor& deleted() const { return _deleted; }
        [[nodiscard]] bool has_deleted_mask() const { return _deleted.is_valid(); }
        [[nodiscard]] unsigned long visible_count() const;

        // Cached count of deleted gaussians, refreshed by the owner (trainer) on its
        // own thread/stream via refresh_deleted_count(). Lets other threads (e.g. the
        // Vulkan viewer) decide whether the soft-delete path is needed with a plain
        // atomic read — no GPU reduction on the shared mask, which would race the
        // strategy's writes and can deadlock against the render interop handshake.
        [[nodiscard]] std::size_t deleted_count() const {
            return _deleted_count.load(std::memory_order_relaxed);
        }
        [[nodiscard]] std::uint64_t deleted_mask_version() const {
            return _deleted_mask_version.load(std::memory_order_relaxed);
        }
        void refresh_deleted_count();

        // Mark gaussians as deleted, returns newly deleted mask for undo
        Tensor soft_delete(const Tensor& mask);
        void undelete(const Tensor& mask);
        void clear_deleted();

        // VkSplat (and other consumers) require: if a deleted mask is present it
        // must be a contiguous CUDA bool tensor of numel == size(). Call this
        // after any N-mutating path (densify grow, compact, load, random_choose)
        // that may have left the mask stale. Legal outcomes:
        //   - mask matches the contract (possibly rebuilt / resized in place)
        //   - mask cleared (has_deleted_mask()==false)
        // Bumps deleted_mask_version() when the mask storage or content changes.
        void reconcile_deleted_mask();

        // True when has_deleted_mask() and the packer contract holds.
        [[nodiscard]] bool deleted_mask_matches_size() const;

        // Bump deleted_mask_version after external writers replace/mutate
        // deleted() storage (strategies, compact gathers).
        void notify_deleted_mask_changed();

        // Permanently remove deleted gaussians (compacts data)
        // Returns number of gaussians removed
        size_t apply_deleted();

        // ========== Capacity management ==========
        // Reserve capacity for parameter tensors (for MCMC densification)
        void reserve_capacity(size_t capacity);

        // ========== SH degree management ==========
        void increment_sh_degree();
        void set_active_sh_degree(int sh_degree);
        void set_max_sh_degree(int sh_degree);
        bool set_sh_degree(int sh_degree);

        // ========== Serialization ==========
        void serialize(std::ostream& os) const;
        void deserialize(std::istream& is);
        // Advance `is` by one serialized SplatData without allocating tensors.
        // Leaves the stream at the same position deserialize() would.
        static void skip_serialized(std::istream& is);

        [[nodiscard]] static geosun::splat::Result<std::unique_ptr<SplatData>>
        from_raw_tensors(int active_sh_degree, int max_sh_degree,
                         float scene_scale, Tensor means, Tensor sh0,
                         Tensor shN_canonical, Tensor scaling, Tensor rotation,
                         Tensor opacity, Tensor deleted, Tensor densification);

        // Optional hook for external storage growth.
        // When densification needs more rows than the committed block,
        // AdamOptimizer calls this before falling back to Tensor::cat.
        // Returns true if capacity >= needed.
        using CapacityEnsureFn = std::function<bool(std::size_t needed_rows)>;
        void set_capacity_ensure(CapacityEnsureFn fn) {
            _capacity_ensure = std::move(fn);
        }
        // Full-model rebuilds must transfer and reinstall this hook. A fresh
        // SplatData has none, so densification would otherwise abort when its
        // committed capacity is exhausted.
        [[nodiscard]] bool has_capacity_ensure() const noexcept {
            return static_cast<bool>(_capacity_ensure);
        }
        [[nodiscard]] CapacityEnsureFn release_capacity_ensure() {
            return std::move(_capacity_ensure);
        }
        // Bumped when densify/reorder code invalidates cached Tensor& locals.
        [[nodiscard]] std::uint64_t param_layout_generation() const noexcept {
            return _param_layout_generation;
        }
        void note_param_layout_changed() noexcept {
            ++_param_layout_generation;
            invalidate_chunk_aabb();
        }
        // Per-256-splat world AABB cache ([n_blocks, 8] float32 = float4[2] min/max per block)
        // for conservative hierarchical culling in compact UT projection.
        // Guarded by _chunk_aabb_mutex so shared-lock readers (GUI viewport / metrics) can
        // safely snapshot a valid Tensor without racing training's lock-free forward rebuild.
        static constexpr std::size_t kChunkAabbBlockSize = 256u;
        [[nodiscard]] bool has_valid_chunk_aabb(std::size_t n) const noexcept {
            std::scoped_lock lock(_chunk_aabb_mutex);
            return has_valid_chunk_aabb_unlocked(n);
        }
        [[nodiscard]] Tensor snapshot_valid_chunk_aabb(std::size_t n) const noexcept {
            std::scoped_lock lock(_chunk_aabb_mutex);
            return has_valid_chunk_aabb_unlocked(n) ? _chunk_aabb : Tensor{};
        }
        [[nodiscard]] std::size_t chunk_aabb_bytes() const noexcept {
            std::scoped_lock lock(_chunk_aabb_mutex);
            return (_chunk_aabb.is_valid() && _chunk_aabb.device() == Device::CUDA)
                       ? _chunk_aabb.bytes()
                       : 0u;
        }
        [[nodiscard]] float* chunk_aabb_ptr_if_valid(std::size_t n) noexcept {
            std::scoped_lock lock(_chunk_aabb_mutex);
            return has_valid_chunk_aabb_unlocked(n) ? _chunk_aabb.ptr<float>() : nullptr;
        }
        [[nodiscard]] const float* chunk_aabb_ptr_if_valid(std::size_t n) const noexcept {
            std::scoped_lock lock(_chunk_aabb_mutex);
            return has_valid_chunk_aabb_unlocked(n) ? _chunk_aabb.ptr<float>() : nullptr;
        }
        [[nodiscard]] Tensor& chunk_aabb_tensor() noexcept { return _chunk_aabb; }
        [[nodiscard]] const Tensor& chunk_aabb_tensor() const noexcept { return _chunk_aabb; }
        float* ensure_chunk_aabb(std::size_t n, cudaStream_t stream);
        void mark_chunk_aabb_valid(std::size_t n, cudaStream_t stream = nullptr) noexcept {
            std::scoped_lock lock(_chunk_aabb_mutex);
            if (n > 0 && _chunk_aabb.is_valid()) {
                if (stream != nullptr) {
                    _chunk_aabb.set_stream(stream);
                }
                _chunk_aabb_n = n;
                _chunk_aabb_valid = true;
            } else {
                _chunk_aabb_n = 0;
                _chunk_aabb_valid = false;
            }
        }
        void invalidate_chunk_aabb() noexcept {
            std::scoped_lock lock(_chunk_aabb_mutex);
            _chunk_aabb_valid = false;
            _chunk_aabb_n = 0;
            _chunk_max_log_scale_valid = false;
            _chunk_max_log_scale_n = 0;
        }
        // Per-256-splat max log-scale cache ([n_blocks] float32) paired with _chunk_aabb
        // for conservative hierarchical culling in proj_ut and culled front screen-share scans.
        [[nodiscard]] bool has_valid_chunk_max_log_scale(std::size_t n) const noexcept {
            std::scoped_lock lock(_chunk_aabb_mutex);
            return has_valid_chunk_max_log_scale_unlocked(n);
        }
        [[nodiscard]] Tensor snapshot_valid_chunk_max_log_scale(std::size_t n) const noexcept {
            std::scoped_lock lock(_chunk_aabb_mutex);
            return has_valid_chunk_max_log_scale_unlocked(n) ? _chunk_max_log_scale : Tensor{};
        }
        [[nodiscard]] float* chunk_max_log_scale_ptr_if_valid(std::size_t n) noexcept {
            std::scoped_lock lock(_chunk_aabb_mutex);
            return has_valid_chunk_max_log_scale_unlocked(n) ? _chunk_max_log_scale.ptr<float>() : nullptr;
        }
        [[nodiscard]] const float* chunk_max_log_scale_ptr_if_valid(std::size_t n) const noexcept {
            std::scoped_lock lock(_chunk_aabb_mutex);
            return has_valid_chunk_max_log_scale_unlocked(n) ? _chunk_max_log_scale.ptr<float>() : nullptr;
        }
        [[nodiscard]] Tensor& chunk_max_log_scale_tensor() noexcept { return _chunk_max_log_scale; }
        [[nodiscard]] const Tensor& chunk_max_log_scale_tensor() const noexcept { return _chunk_max_log_scale; }
        float* ensure_chunk_max_log_scale(std::size_t n, cudaStream_t stream);
        void mark_chunk_max_log_scale_valid(std::size_t n, cudaStream_t stream = nullptr) noexcept {
            std::scoped_lock lock(_chunk_aabb_mutex);
            if (n > 0 && _chunk_max_log_scale.is_valid()) {
                if (stream != nullptr) {
                    _chunk_max_log_scale.set_stream(stream);
                }
                _chunk_max_log_scale_n = n;
                _chunk_max_log_scale_valid = true;
            } else {
                _chunk_max_log_scale_n = 0;
                _chunk_max_log_scale_valid = false;
            }
        }
        void invalidate_chunk_max_log_scale() noexcept {
            std::scoped_lock lock(_chunk_aabb_mutex);
            _chunk_max_log_scale_valid = false;
            _chunk_max_log_scale_n = 0;
        }
        // needed_rows growth hook. When layout_changed is non-null, sets it true
        // iff the hook rebased parameter tensors (generation advanced). Callers
        // that held Tensor& across the call MUST re-fetch via get_param / means_raw.
        [[nodiscard]] bool ensure_param_capacity(std::size_t needed_rows,
                                                 bool* layout_changed = nullptr) {
            if (layout_changed) {
                *layout_changed = false;
            }
            if (means_raw().is_valid() && means_raw().capacity() >= needed_rows) {
                return true;
            }
            if (!_capacity_ensure) {
                return false;
            }
            const std::uint64_t gen0 = _param_layout_generation;
            const bool ok = _capacity_ensure(needed_rows);
            if (layout_changed) {
                *layout_changed = (_param_layout_generation != gen0);
            }
            return ok;
        }

    public:
        // Holds the magnitude of the screen space gradient (used for densification).
        // [rows >= 2, N] is a weight row, then an error row. [N] is the error
        // row alone, for strategies that never read the weight.
        Tensor _densification_info;
        struct DensificationRows {
            float* weight = nullptr;
            float* error = nullptr;
        };
        // The rows of _densification_info covering n splats; none when it does not.
        [[nodiscard]] DensificationRows densification_rows(std::size_t n);
        // Per-splat max screen-share over the current refine window. [N] fp32.
        Tensor _max_screen_share;

        // Optional LOD tree (populated by RAD loader, null for training/non-RAD scenes)
        std::unique_ptr<SplatLodTree> lod_tree;

    private:
        template <typename CopyTensor>
        [[nodiscard]] SplatData copy_with(const CopyTensor& copy_tensor) const;

        int _active_sh_degree = 0;
        int _max_sh_degree = 0;
        float _scene_scale = 0.f;

        // Parameters — any new Tensor member must be added to detach_from_streams().
        Tensor _means;
        Tensor _sh0;
        // Canonical contiguous Float32 [N, K_rest, 3] for external SH1-3 viewing/eval;
        // invalid/empty for SH0 training and export models.
        Tensor _shN;
        Tensor _scaling;
        Tensor _rotation;
        Tensor _opacity;
        // Spherical Beta lobes, dense Float16 [N_active, _sb_lobes * 6]; empty when disabled.
        Tensor _sb_params;
        int _sb_lobes = 0;
        // 0 means all size() rows are trainable; (0 < _active_trainable_count < size()) marks
        // [_active_trainable_count, size()) as a frozen SH0 external coarse proxy tail.
        std::size_t _active_trainable_count = 0;

        // Soft deletion mask: bool tensor [N], true = hidden from rendering
        Tensor _deleted;
        // Cached nonzero count of _deleted; see refresh_deleted_count(). Atomic so
        // the render thread can read it without a data race on the writer.
        std::atomic<std::size_t> _deleted_count{0};
        // Monotonic content revision for the soft-delete mask. The renderer uses
        // this to refresh per-ring opacity copies when the mask is updated in place.
        std::atomic<std::uint64_t> _deleted_mask_version{0};

        CapacityEnsureFn _capacity_ensure;
        // Monotonic; advanced when layout changes rewrite param tensors.
        std::uint64_t _param_layout_generation = 0;

        [[nodiscard]] bool has_valid_chunk_aabb_unlocked(std::size_t n) const noexcept {
            if (!_chunk_aabb_valid || _chunk_aabb_n != n || n == 0 ||
                !_chunk_aabb.is_valid() || _chunk_aabb.device() != Device::CUDA ||
                _chunk_aabb.dtype() != DataType::Float32 || !_chunk_aabb.is_contiguous()) {
                return false;
            }
            const std::size_t need_blocks = (n + kChunkAabbBlockSize - 1u) / kChunkAabbBlockSize;
            return _chunk_aabb.numel() >= need_blocks * 8u;
        }
        [[nodiscard]] bool has_valid_chunk_max_log_scale_unlocked(std::size_t n) const noexcept {
            if (!_chunk_max_log_scale_valid || _chunk_max_log_scale_n != n || n == 0 ||
                !_chunk_max_log_scale.is_valid() || _chunk_max_log_scale.device() != Device::CUDA ||
                _chunk_max_log_scale.dtype() != DataType::Float32 || !_chunk_max_log_scale.is_contiguous()) {
                return false;
            }
            const std::size_t need_blocks = (n + kChunkAabbBlockSize - 1u) / kChunkAabbBlockSize;
            return _chunk_max_log_scale.numel() >= need_blocks;
        }

        // Per-256-splat world AABB cache ([cap_blocks, 8] float32 = float4 min/max pairs).
        mutable std::mutex _chunk_aabb_mutex;
        Tensor _chunk_aabb;
        std::size_t _chunk_aabb_n = 0;
        bool _chunk_aabb_valid = false;
        // Per-256-splat max log-scale cache ([cap_blocks] float32).
        Tensor _chunk_max_log_scale;
        std::size_t _chunk_max_log_scale_n = 0;
        bool _chunk_max_log_scale_valid = false;

        // Allow free functions in splat_data_transform.cpp to access private members
        friend LFS_CORE_API SplatData& transform(SplatData&, const glm::mat4&);
        friend LFS_CORE_API SplatData crop_by_cropbox(const SplatData&, const geosun::splat::geometry::BoundingBox&, bool);
        friend LFS_CORE_API SplatData extract_by_mask(const SplatData&, const Tensor&);
        friend LFS_CORE_API void random_choose(SplatData&, int, int);
    };

    // ========== Free function: Factory ==========

    /**
     * @brief Create SplatData from a PointCloud
     * @param params Training parameters (SH degree, init settings)
     * @param scene_center Center of the scene
     * @param point_cloud Source point cloud
     * @param capacity If > 0, pre-allocate for this many gaussians (bypasses memory pool)
     * @return SplatData on success, error string on failure
     */
    LFS_CORE_API std::expected<SplatData, std::string> init_model_from_pointcloud(
        const param::TrainingParameters& params,
        Tensor scene_center,
        const PointCloud& point_cloud,
        int capacity = 0);

} // namespace geosun::splat::core
