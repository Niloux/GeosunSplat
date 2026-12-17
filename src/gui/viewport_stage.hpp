/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

namespace geosun::splat::gui {

struct GuiAppContext;

void draw_center_stage(
    GuiAppContext& ctx,
    float center_x,
    float body_y,
    float center_w,
    float body_h);

}  // namespace geosun::splat::gui
