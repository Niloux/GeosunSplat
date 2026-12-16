/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "gui/d3d11_host.hpp"

namespace geosun::splat::gui {

struct GuiAppContext;

void update_unread_logs(GuiAppContext& ctx);
void draw_log_drawer(GuiAppContext& ctx, float body_y, float body_h, float actual_log_h);

}  // namespace geosun::splat::gui
