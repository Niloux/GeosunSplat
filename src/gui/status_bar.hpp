/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "app_context.hpp"

namespace geosun::splat::gui {

    void draw_status_bar(GuiAppContext& ctx, float status_bar_y, float status_bar_h);
    void draw_shortcuts_modal(GuiAppContext& ctx);

} // namespace geosun::splat::gui
