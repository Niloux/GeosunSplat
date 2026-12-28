/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include <filesystem>

namespace geosun::splat::app {
    enum class PartitionRunMode : int;
}

namespace geosun::splat::gui {
    struct GuiAppContext;
    void open_start_train_modal(
        GuiAppContext& ctx,
        bool settings_only = false,
        const std::filesystem::path& prefill_resume_ckpt = {});
    void apply_start_train_partition_mode(
        GuiAppContext& ctx,
        app::PartitionRunMode chosen_mode);
    void draw_start_train_modal(GuiAppContext& ctx);
} // namespace geosun::splat::gui
