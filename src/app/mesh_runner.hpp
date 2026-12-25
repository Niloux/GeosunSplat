/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#ifdef GSPLAT_ENABLE_MESH

#include "app/cli_parser.hpp"

namespace geosun::splat::app {

    int run_headless_mesh(const ParsedCli& cli, int min_sm);

} // namespace geosun::splat::app

#endif
