/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mesh/mesh_types.hpp"

#include <cstddef>
#include <cstdint>
#include <stop_token>
#include <unordered_set>

namespace geosun::splat::mesh {

    // Extracts closed boundary loops using a compact boundary-vertex-only map and fills
    // loops with <= max_hole_edges using ear-clipping (with centroid-fan fallback).
    // Any loop sharing an undirected edge_key with `protected_rim_edges` is left untouched.
    // Returns the number of holes filled.
    std::size_t fill_small_mesh_holes(
        TriangleMesh& mesh,
        int max_hole_edges,
        const std::unordered_set<std::uint64_t>* protected_rim_edges = nullptr,
        std::stop_token stop = {});

} // namespace geosun::splat::mesh
