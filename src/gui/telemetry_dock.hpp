/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

namespace geosun::splat::gui {

struct GuiAppContext;

void update_unread_logs(GuiAppContext& ctx);

void draw_telemetry_dock(
    GuiAppContext& ctx,
    float dock_y,
    float cur_dock_h,
    float target_dock_h);

}  // namespace geosun::splat::gui
