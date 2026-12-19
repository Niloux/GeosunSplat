/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

namespace geosun::splat::gui {
    struct GuiAppContext;
    void draw_status_bar(GuiAppContext& ctx, float status_bar_y, float status_bar_h);
    void draw_shortcuts_modal(GuiAppContext& ctx);
} // namespace geosun::splat::gui
