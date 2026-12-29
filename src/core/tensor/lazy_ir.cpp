/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "internal/lazy_ir.hpp"

#include "internal/tensor_impl.hpp"
#include <algorithm>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace geosun::splat::core::internal {

    namespace {

        struct LazyExprNode {
            uint64_t node_id = 0;
            std::vector<uint64_t> input_ids;
            size_t tensor_owners = 0;
            size_t dependents = 0;
        };

        struct LazyIrRuntime {
            std::mutex mutex;
            uint64_t next_node_id = 1;
            std::unordered_map<uint64_t, LazyExprNode> nodes;
            std::unordered_map<size_t, uint64_t> tensor_to_node;
        };

        LazyIrRuntime& lazy_ir_runtime() {
            static LazyIrRuntime runtime;
            return runtime;
        }

        constexpr size_t kDefaultLazyIrNodeLimit = 65'536;

        void collect_unreferenced_node_locked(LazyIrRuntime& runtime, const uint64_t initial_node_id) {
            std::vector<uint64_t> pending{initial_node_id};
            while (!pending.empty()) {
                const uint64_t node_id = pending.back();
                pending.pop_back();

                const auto node_it = runtime.nodes.find(node_id);
                if (node_it == runtime.nodes.end() ||
                    node_it->second.tensor_owners != 0 ||
                    node_it->second.dependents != 0) {
                    continue;
                }

                const std::vector<uint64_t> inputs = std::move(node_it->second.input_ids);
                runtime.nodes.erase(node_it);
                for (const uint64_t input_id : inputs) {
                    const auto input_it = runtime.nodes.find(input_id);
                    if (input_it == runtime.nodes.end() || input_it->second.dependents == 0) {
                        continue;
                    }
                    --input_it->second.dependents;
                    if (input_it->second.tensor_owners == 0 && input_it->second.dependents == 0) {
                        pending.push_back(input_id);
                    }
                }
            }
        }

        void unregister_tensor_locked(LazyIrRuntime& runtime, const size_t tensor_id) {
            const auto mapping_it = runtime.tensor_to_node.find(tensor_id);
            if (mapping_it == runtime.tensor_to_node.end()) {
                return;
            }

            const uint64_t node_id = mapping_it->second;
            runtime.tensor_to_node.erase(mapping_it);
            const auto node_it = runtime.nodes.find(node_id);
            if (node_it != runtime.nodes.end() && node_it->second.tensor_owners != 0) {
                --node_it->second.tensor_owners;
            }
            collect_unreferenced_node_locked(runtime, node_id);
        }

        std::vector<uint64_t> normalize_inputs_locked(const LazyIrRuntime& runtime,
                                                      const uint64_t output_node_id,
                                                      const std::vector<uint64_t>& inputs) {
            std::vector<uint64_t> normalized;
            normalized.reserve(inputs.size());
            for (const uint64_t input_id : inputs) {
                if (input_id == 0 || input_id == output_node_id ||
                    runtime.nodes.find(input_id) == runtime.nodes.end() ||
                    std::find(normalized.begin(), normalized.end(), input_id) != normalized.end()) {
                    continue;
                }
                normalized.push_back(input_id);
            }
            return normalized;
        }

        uint64_t register_node_locked(LazyIrRuntime& runtime,
                                      size_t tensor_id,
                                      std::vector<uint64_t> inputs,
                                      const Tensor& tensor) {
            unregister_tensor_locked(runtime, tensor_id);
            LazyIrTensorAccess::set_registered(tensor, false);
            if (runtime.nodes.size() >= kDefaultLazyIrNodeLimit) {
                // Lazy execution is an optimization: an unregistered deferred tensor
                // still owns its direct materializer and remains fully functional.
                return 0;
            }

            const uint64_t node_id = runtime.next_node_id++;
            inputs = normalize_inputs_locked(runtime, node_id, inputs);
            for (const uint64_t input_id : inputs) {
                ++runtime.nodes.at(input_id).dependents;
            }
            runtime.nodes.emplace(node_id, LazyExprNode{
                                               node_id,
                                               std::move(inputs),
                                               1,
                                               0});
            runtime.tensor_to_node[tensor_id] = node_id;
            LazyIrTensorAccess::set_registered(tensor, true);
            return node_id;
        }

        LazyExprNodeInfo to_node_info(const LazyExprNode& node) {
            return LazyExprNodeInfo{node.node_id, node.input_ids};
        }

    } // namespace

    void LazyIrTensorAccess::set_registered(const Tensor& tensor, const bool registered) noexcept {
        tensor.lazy_ir_registered_ = registered;
    }

    void lazy_ir_unregister_tensor(const size_t tensor_id) {
        if (tensor_id == 0) {
            return;
        }
        auto& runtime = lazy_ir_runtime();
        std::lock_guard<std::mutex> lock(runtime.mutex);
        unregister_tensor_locked(runtime, tensor_id);
    }

    std::optional<LazyExprNodeInfo> lazy_ir_node_info(uint64_t node_id) {
        if (node_id == 0) {
            return std::nullopt;
        }
        auto& runtime = lazy_ir_runtime();
        std::lock_guard<std::mutex> lock(runtime.mutex);
        const auto it = runtime.nodes.find(node_id);
        if (it == runtime.nodes.end()) {
            return std::nullopt;
        }
        const auto& node = it->second;
        return to_node_info(node);
    }

    std::vector<LazyExprNodeInfo> lazy_ir_collect_topological_subgraph(uint64_t root_node_id) {
        if (root_node_id == 0) {
            return {};
        }

        auto& runtime = lazy_ir_runtime();
        std::lock_guard<std::mutex> lock(runtime.mutex);

        std::vector<LazyExprNodeInfo> topo;
        topo.reserve(16);
        std::unordered_set<uint64_t> visited;

        const auto visit = [&](auto&& self, uint64_t node_id) -> void {
            if (node_id == 0 || !visited.insert(node_id).second) {
                return;
            }
            const auto it = runtime.nodes.find(node_id);
            if (it == runtime.nodes.end()) {
                return;
            }
            for (uint64_t input_id : it->second.input_ids) {
                self(self, input_id);
            }
            topo.push_back(to_node_info(it->second));
        };

        visit(visit, root_node_id);
        return topo;
    }

    bool lazy_ir_set_node_inputs(uint64_t node_id, const std::vector<uint64_t>& input_ids) {
        // Allowed whenever a deferred/fusion node exists (not gated by eager IR flag).
        if (node_id == 0) {
            return false;
        }

        auto& runtime = lazy_ir_runtime();
        std::lock_guard<std::mutex> lock(runtime.mutex);
        const auto it = runtime.nodes.find(node_id);
        if (it == runtime.nodes.end()) {
            return false;
        }

        std::vector<uint64_t> normalized_inputs = normalize_inputs_locked(runtime, node_id, input_ids);
        const std::vector<uint64_t> previous_inputs = it->second.input_ids;

        for (const uint64_t input_id : previous_inputs) {
            const auto input_it = runtime.nodes.find(input_id);
            if (input_it != runtime.nodes.end() && input_it->second.dependents != 0) {
                --input_it->second.dependents;
            }
        }
        for (const uint64_t input_id : normalized_inputs) {
            ++runtime.nodes.at(input_id).dependents;
        }
        it->second.input_ids = std::move(normalized_inputs);

        for (const uint64_t input_id : previous_inputs) {
            collect_unreferenced_node_locked(runtime, input_id);
        }
        return true;
    }

    uint64_t lazy_ir_record_deferred(const Tensor& output,
                                     const std::vector<uint64_t>& input_ids) {
        if (output.debug_id() == 0) {
            return 0;
        }
        auto& runtime = lazy_ir_runtime();
        std::lock_guard<std::mutex> lock(runtime.mutex);
        return register_node_locked(runtime, output.debug_id(), input_ids, output);
    }

} // namespace geosun::splat::core::internal
