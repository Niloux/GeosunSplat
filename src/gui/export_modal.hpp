/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

namespace geosun::splat::gui {

    struct GuiAppContext;

    void open_export_modal(GuiAppContext& ctx, int initial_format_idx = 0);
    void draw_export_modal(GuiAppContext& ctx);

} // namespace geosun::splat::gui
