/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

namespace geosun::splat::gui {

struct GuiAppContext;

void draw_sidebar_panel(
    GuiAppContext& ctx,
    float body_y,
    float body_h,
    float cur_sidebar_w,
    float target_sidebar_w);

}  // namespace geosun::splat::gui
