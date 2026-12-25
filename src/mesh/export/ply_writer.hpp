/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mesh/mesh_types.hpp"

#include <expected>
#include <filesystem>
#include <string>

namespace geosun::splat::mesh {

    // Atomically writes a little-endian binary PLY mesh (XYZ + optional normals + optional RGB).
    // Writes to a sibling `.tmp` file using Unicode-safe filesystem APIs, validates stream errors
    // after open/write/flush/close, and atomically replaces `output_path`.
    [[nodiscard]] std::expected<void, std::string> write_binary_ply_atomic(
        const std::filesystem::path& output_path,
        const TriangleMesh& mesh);

} // namespace geosun::splat::mesh
