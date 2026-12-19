/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "app_context.hpp"

namespace geosun::splat::gui {

    void draw_sidebar_panel(
        GuiAppContext& ctx, float body_y, float body_h, float cur_sidebar_w, float target_sidebar_w);

} // namespace geosun::splat::gui
