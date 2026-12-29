/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include <cstdint>
#include <optional>
#include <vector>

namespace geosun::splat::core {

    class Tensor;

    namespace internal {

        struct LazyIrTensorAccess {
            static void set_registered(const Tensor& tensor, bool registered) noexcept;
        };

        struct LazyExprNodeInfo {
            uint64_t node_id = 0;
            std::vector<uint64_t> input_ids;
        };

        LFS_CORE_API void lazy_ir_unregister_tensor(size_t tensor_id);

        LFS_CORE_API std::optional<LazyExprNodeInfo> lazy_ir_node_info(uint64_t node_id);
        LFS_CORE_API std::vector<LazyExprNodeInfo> lazy_ir_collect_topological_subgraph(uint64_t root_node_id);
        // Update an existing node's dependency edges. Used to wire deferred pointwise chains.
        LFS_CORE_API bool lazy_ir_set_node_inputs(uint64_t node_id, const std::vector<uint64_t>& input_ids);

        LFS_CORE_API uint64_t lazy_ir_record_deferred(const Tensor& output,
                                                      const std::vector<uint64_t>& input_ids = {});

    } // namespace internal

} // namespace geosun::splat::core
