/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include <filesystem>

namespace geosun::splat::gui {
    struct GuiAppContext;
    void open_start_train_modal(
        GuiAppContext& ctx,
        bool settings_only = false,
        const std::filesystem::path& prefill_resume_ckpt = {});
    void draw_start_train_modal(GuiAppContext& ctx);
} // namespace geosun::splat::gui
