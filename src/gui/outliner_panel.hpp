/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

namespace geosun::splat::gui {

struct GuiAppContext;

void draw_outliner_panel(
    GuiAppContext& ctx,
    float body_y,
    float body_h,
    float cur_left_w,
    float target_left_w);

}  // namespace geosun::splat::gui
