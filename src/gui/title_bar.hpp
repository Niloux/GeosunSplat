/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

namespace geosun::splat::gui {

struct GuiAppContext;

void draw_title_bar(
    GuiAppContext& ctx,
    float top_bar_h,
    float cur_left_w,
    float cur_right_w);

}  // namespace geosun::splat::gui
