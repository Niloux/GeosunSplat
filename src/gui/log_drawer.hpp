/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "app_context.hpp"

namespace geosun::splat::gui {

    void update_unread_logs(GuiAppContext& ctx);
    void draw_log_drawer(GuiAppContext& ctx, float body_y, float body_h, float actual_log_h);

} // namespace geosun::splat::gui
