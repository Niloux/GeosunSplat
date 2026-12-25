/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#ifdef GSPLAT_ENABLE_MESH

namespace geosun::splat::gui {
    struct GuiAppContext;
    void open_mesh_modal(GuiAppContext& ctx);
    void draw_mesh_modal(GuiAppContext& ctx);
} // namespace geosun::splat::gui

#endif
