/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace geosun::splat::core {

    class Tensor;
    struct LazyExprState;

    namespace internal {

        enum class LazyPointwiseOpKind : uint8_t {
            AddScalar = 0,
            SubScalar = 1,
            MulScalar = 2,
            DivScalar = 3,
            // 4-7: same-shape tensor binary stages (second operand via LazyPointwiseOp::rhs)
            AddTensor = 4,
            SubTensor = 5,
            MulTensor = 6,
            DivTensor = 7,
            // 8-9 reserved
            Abs = 10,
            Neg = 11,
            Exp = 12,
            Log = 13,
            Sqrt = 14,
            Sigmoid = 15,
            Relu = 16,
            Square = 17,
            Tanh = 18,
            Rsqrt = 19,
            Sign = 20,
            Reciprocal = 21,
            Floor = 22,
            Ceil = 23,
            Round = 24
        };

        struct LazyPointwiseOp {
            LazyPointwiseOpKind kind = LazyPointwiseOpKind::AddScalar;
            float scalar = 0.0f;
            // Optional second operand for AddTensor/SubTensor/MulTensor/DivTensor.
            // Held by shared_ptr so fusion recipes keep storage alive until launch.
            std::shared_ptr<Tensor> rhs = {};
        };

        struct LazyPlanNodeDebug {
            uint64_t node_id = 0;
            std::vector<uint64_t> input_ids;
        };

        struct LazyExecutionPlanDebug {
            bool has_root = false;
            uint64_t root_node_id = 0;
            std::vector<LazyPlanNodeDebug> topo_nodes;
        };

        // Size heuristic threshold: skip deferral for tiny tensors where overhead dominates.
        inline constexpr size_t kLazySizeHeuristicThreshold = 4096;

        // Retain eager operands when a graph is deferred. The returned cell is detached only
        // if the source storage is subsequently exposed for mutation.
        LFS_CORE_API std::shared_ptr<Tensor> lazy_executor_snapshot_operand(const Tensor& source);

        // Build topological execution plan metadata for a root tensor.
        LFS_CORE_API LazyExecutionPlanDebug lazy_planner_build_plan_for_tensor(const Tensor& output);

        // Execute planned deferred nodes and resolve the root tensor materialization.
        LFS_CORE_API Tensor lazy_planner_execute_plan_for_tensor(const Tensor& output,
                                                                 std::function<Tensor()> materializer);

        // Register/de-register deferred-node materializers for topo-driven planner execution.
        LFS_CORE_API void lazy_executor_register_deferred_materializer(uint64_t node_id,
                                                                       std::function<Tensor()> materializer,
                                                                       std::weak_ptr<LazyExprState> owner);
        LFS_CORE_API void lazy_executor_register_pointwise_fusion_op(uint64_t node_id,
                                                                     uint64_t parent_node_id,
                                                                     const Tensor& source_tensor,
                                                                     LazyPointwiseOp op,
                                                                     std::weak_ptr<LazyExprState> owner);

        LFS_CORE_API void lazy_executor_unregister_deferred_materializer(uint64_t node_id);

        // Per-execution node-materialization cache (active only inside planner execution).
        LFS_CORE_API bool lazy_executor_context_active();
        LFS_CORE_API bool lazy_executor_lookup_cached_materialization(uint64_t node_id, Tensor& materialized);
        LFS_CORE_API void lazy_executor_cache_materialization(uint64_t node_id, const Tensor& materialized);

        // Consume a pending pointwise fusion recipe for producer fusion (e.g. fused transform-reduce).
        // Returns true if a recipe was found and consumed. Writes to out_source and out_ops.
        LFS_CORE_API bool lazy_executor_try_consume_pointwise_fusion(
            uint64_t node_id, Tensor* out_source, std::vector<LazyPointwiseOp>* out_ops);

        inline bool lazy_size_heuristic_should_defer(const size_t byte_count) noexcept {
            return byte_count >= kLazySizeHeuristicThreshold;
        }

    } // namespace internal

} // namespace geosun::splat::core
