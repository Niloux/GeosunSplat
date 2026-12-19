/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

namespace geosun::splat::gui {
    struct GuiAppContext;
    void open_export_modal(GuiAppContext& ctx, int initial_format_idx = 0);
    void draw_export_modal(GuiAppContext& ctx);
} // namespace geosun::splat::gui
