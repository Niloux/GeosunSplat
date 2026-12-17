/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/gui_entry.hpp"

#include "app/runtime_context.hpp"
#include "app/training_session.hpp"
#include "base/log.hpp"
#include "base/platform.hpp"
#include "gui/app_context.hpp"
#include "gui/cuda_renderer.hpp"
#include "gui/d3d11_host.hpp"
#include "gui/export_modal.hpp"
#include "gui/gui_helpers.hpp"
#include "gui/image_compare.hpp"
#include "gui/log_drawer.hpp"
#include "gui/nav_camera.hpp"
#include "gui/params_panel.hpp"
#include "gui/sidebar_panel.hpp"
#include "gui/status_bar.hpp"
#include "gui/theme.hpp"
#include "gui/title_bar.hpp"
#include "gui/ui_state.hpp"
#include "gui/viewport_bridge.hpp"
#include "gui/viewport_stage.hpp"

#include <cuda_runtime.h>
#include <imgui.h>
#include <imgui_impl_dx11.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <string>

namespace geosun::splat::gui {

int run_gui(GuiLaunchOptions options) {
  detachOwnedConsoleIfExplorerLaunch();

  log::init(log::Level::Info);
  app::apply_process_tuning();

  const auto gpu_preflight = app::preflight_gpu(options.min_sm, options.gpu_device);
  if (!gpu_preflight.ok) {
    MessageBoxW(
        nullptr,
        utf8_to_wstring("CUDA / GPU 初始化失败:\n\n" + gpu_preflight.error).c_str(),
        L"Geosun Splat",
        MB_OK | MB_ICONERROR);
    return 1;
  }

  UiState ui_state = loadUiState();

  D3D11Host host;
  HostConfig host_cfg{};
  host_cfg.title = L"Geosun Splat";
  host_cfg.width = ui_state.win_width;
  host_cfg.height = ui_state.win_height;
  host_cfg.start_maximized = ui_state.win_maximized;
  host_cfg.vsync = true;

  if (!host.create(host_cfg)) {
    MessageBoxW(
        nullptr,
        L"创建 D3D11 窗口失败。",
        L"Geosun Splat",
        MB_OK | MB_ICONERROR);
    return 1;
  }

  theme::applyGraphiteStyle();
  const theme::Fonts fonts = theme::loadFonts(executable_dir());

  float applied_dpi_scale = 0.0f;
  auto sync_dpi_scale = [&](float target_dpi) {
    target_dpi = std::clamp(target_dpi, 1.0f, 2.5f);
    if (std::abs(target_dpi - applied_dpi_scale) > 0.01f) {
      if (applied_dpi_scale > 0.0f) {
        ImGui::GetStyle() = ImGuiStyle{};
        theme::applyGraphiteStyle();
      }
      theme::applyDpiScale(target_dpi);
      ImGui_ImplDX11_InvalidateDeviceObjects();
      ImGui_ImplDX11_CreateDeviceObjects();
      applied_dpi_scale = target_dpi;
    }
  };
  sync_dpi_scale(host.dpiScale());

  std::string err;
  app::TrainingSession session;
  if (!session.initializeRuntime(err)) {
    log::error("Runtime initialization warning: {}", err);
  }
  if (!options.config_path.empty()) {
    std::string cfg_err;
    if (!session.loadConfigJson(options.config_path, cfg_err)) {
      log::warn("Initial config load failed: {}", cfg_err);
    }
  }
  if (!options.output_path.empty()) {
    session.setOutputPath(options.output_path, options.output_path_explicit);
  }

  ViewportBridge viewport_bridge;
  CudaViewportRenderer renderer;
  if (!renderer.initialize()) {
    log::warn("CudaViewportRenderer initialization failed; viewport will retry on demand.");
  }
  CudaD3D11Texture viewport_tex;
  NavCamera nav;
  RenderSettings render_settings;
  ParamsPanel params_panel;
  ImageComparePanel compare_panel;
  const std::string gpu_label = gpu_preflight.display_label();

  GuiAppContext ctx{
      .session = session,
      .viewport_bridge = viewport_bridge,
      .host = host,
      .renderer = renderer,
      .viewport_tex = viewport_tex,
      .nav = nav,
      .render_settings = render_settings,
      .ui_state = ui_state,
      .fonts = fonts,
      .params_panel = params_panel,
      .compare_panel = compare_panel,
      .gpu_label = gpu_label,
  };
  ctx.sidebar_open = ui_state.sidebar_open;
  ctx.sidebar_width = ui_state.sidebar_width;
  ctx.sidebar_anim = ui_state.sidebar_open ? 1.0f : 0.0f;
  ctx.log_drawer_open = ui_state.log_drawer_open;
  ctx.log_drawer_height = ui_state.log_drawer_height;
  render_settings.show_frustums = ui_state.show_frustums;
  render_settings.show_cropbox = ui_state.show_cropbox;
  ctx.show_gizmo = ui_state.show_gizmo;
  ctx.show_hud = ui_state.show_hud;

  host.setDropCallback([&](const std::vector<std::filesystem::path>& paths) {
    for (const auto& dropped : paths) {
      std::error_code ec;
      if (std::filesystem::is_directory(dropped, ec)) {
        ctx.openDataset(dropped, true);
      } else if (dropped.extension() == ".json") {
        ctx.openConfig(dropped);
      } else {
        ctx.openFile(dropped);
      }
    }
  });

  host.setMinimizedTickCallback([&](float dt) {
    session.pollUpdates(static_cast<double>(dt));
  });

  host.setCloseCheckCallback([&]() -> bool {
    const auto st = session.stats().state;
    if (st == app::SessionState::Training || st == app::SessionState::Paused) {
      const int ans = MessageBoxW(
          host.hwnd(),
          L"当前仍有训练正在运行，确定要停止训练并退出吗？",
          L"确认退出",
          MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2);
      return ans == IDYES;
    }
    if (session.isExporting()) {
      const int ans = MessageBoxW(
          host.hwnd(),
          L"当前正在导出模型，确定要中止并退出吗？",
          L"确认退出",
          MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2);
      return ans == IDYES;
    }
    if (session.hasUnexportedResult()) {
      const int ans = MessageBoxW(
          host.hwnd(),
          L"当前训练结果尚未导出，确定要直接退出吗？",
          L"确认退出",
          MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2);
      return ans == IDYES;
    }
    return true;
  });

  if (!options.data_path.empty()) {
    ctx.openDataset(options.data_path, options.config_path.empty());
  } else if (!options.view_path.empty()) {
    ctx.openFile(options.view_path);
  }

  host.run([&](float dt, float dpi_scale) {
    sync_dpi_scale(dpi_scale);
    ctx.frame_dt = dt;
    ctx.dpi_scale = applied_dpi_scale;

    session.pollUpdates(static_cast<double>(dt));

    const auto load_done = session.consumeCompletedLoad();
    if (load_done.completed) {
      if (load_done.success) {
        pushRecent(ctx.ui_state, load_done.path, load_done.is_dataset);
        viewport_bridge.syncFromSession(session);
        viewport_bridge.syncRenderSettingsFromConfig(
            session.config(), session.lockedClosedBlack(), render_settings);
        viewport_bridge.frameLoadedContent(session, nav, render_settings);
        compare_panel.resetResources();
        ctx.sidebar_tab = load_done.is_dataset ? 0 : 1;
        if (!load_done.is_dataset) {
          ctx.main_tab = 0;
        }
        ctx.banner_error.clear();
      } else if (!load_done.error.empty()) {
        ctx.banner_error = load_done.error;
      }
    }

    ctx.stats = session.stats();
    ctx.export_status = session.exportStatus();
    ctx.loading_status = session.loadingStatus();

    const double now_sec = ImGui::GetTime();
    if (ctx.prev_export_active && !ctx.export_status.active && !ctx.export_status.last_message.empty()) {
      ctx.showToast(ctx.export_status.last_message, now_sec,
                    ctx.export_status.last_error ? ToastLevel::Error : ToastLevel::Success);
    }
    ctx.prev_export_active = ctx.export_status.active;
    if (!ctx.export_toast.empty() && now_sec >= ctx.export_toast_expire_sec) {
      ctx.export_toast.clear();
    }

    if (now_sec - ctx.last_vram_poll_sec >= 1.0) {
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
        constexpr double kInvGiB = 1.0 / (1024.0 * 1024.0 * 1024.0);
        ctx.vram_total_gb = static_cast<double>(total_b) * kInvGiB;
        ctx.vram_used_gb = static_cast<double>(total_b - free_b) * kInvGiB;
      }
      ctx.last_vram_poll_sec = now_sec;
    }

    const std::string src_title = session.sourceTitle();
    std::string desired_title = src_title.empty() ? "Geosun Splat" : (src_title + " - Geosun Splat");
    if ((ctx.stats.state == app::SessionState::Training ||
         ctx.stats.state == app::SessionState::Paused) &&
        ctx.stats.total_iterations > 0) {
      const int pct = std::clamp(
          static_cast<int>((static_cast<long long>(ctx.stats.iteration) * 100LL) /
                           static_cast<long long>(ctx.stats.total_iterations)),
          0, 100);
      desired_title = std::format("[{}%] {}", pct, desired_title);
    }
    if (desired_title != ctx.last_window_title) {
      host.setTitle(utf8_to_wstring(desired_title));
      ctx.last_window_title = desired_title;
    }

    update_unread_logs(ctx);
    theme::beginFrame(dt);

    const ImGuiIO& cur_io = ImGui::GetIO();
    const bool any_popup = ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId);
    if (!cur_io.WantTextInput && !any_popup) {
      if (cur_io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_B)) {
        ctx.sidebar_open = !ctx.sidebar_open;
      }
      if (cur_io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_F)) {
        ctx.sidebar_open = true;
        ctx.sidebar_tab = 0;
        params_panel.requestSearchFocus();
      }
      if (ImGui::IsKeyPressed(ImGuiKey_F1) ||
          (cur_io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_Slash))) {
        ctx.show_shortcuts_modal = true;
      }
      if (!ImGui::IsAnyItemActive()) {
        if (ImGui::IsKeyPressed(ImGuiKey_GraveAccent)) {
          ctx.log_drawer_open = !ctx.log_drawer_open;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Tab) && !viewport_bridge.cameras().empty()) {
          ctx.main_tab = (ctx.main_tab == 0) ? 1 : 0;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Space) &&
            (!session.dataPath().empty() || session.hasTrainer())) {
          if (ctx.stats.state == app::SessionState::Training ||
              ctx.stats.state == app::SessionState::Paused) {
            session.pauseTraining();
          } else {
            ctx.startTraining();
          }
        }
        if (ctx.main_tab == 0) {
          if (ImGui::IsKeyPressed(ImGuiKey_1)) { render_settings.display_mode = DisplayMode::RGB; nav.markDirty(); }
          if (ImGui::IsKeyPressed(ImGuiKey_2)) { render_settings.display_mode = DisplayMode::Depth; nav.markDirty(); }
          if (ImGui::IsKeyPressed(ImGuiKey_3)) { render_settings.display_mode = DisplayMode::Normal; nav.markDirty(); }
          if (ImGui::IsKeyPressed(ImGuiKey_4)) { render_settings.display_mode = DisplayMode::Alpha; nav.markDirty(); }
          if (ImGui::IsKeyPressed(ImGuiKey_5)) { render_settings.display_mode = DisplayMode::PointCloud; nav.markDirty(); }
        }
      }
    }

    if (ctx.main_tab == 1 && ctx.prev_main_tab != 1 && nav.lockedCameraIndex() >= 0) {
      compare_panel.syncCameraIndex(nav.lockedCameraIndex());
    }
    ctx.prev_main_tab = ctx.main_tab;

    if (ctx.stats.state != ctx.prev_session_state) {
      if (ctx.stats.state == app::SessionState::Completed ||
          ctx.stats.state == app::SessionState::Stopped) {
        nav.markDirty();
        compare_panel.markDirty();
      }
      ctx.prev_session_state = ctx.stats.state;
    }

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    const float dpi = ctx.dpi_scale;
    const float top_bar_h = 44.0f * dpi;
    const float status_bar_h = 28.0f * dpi;

    ctx.sidebar_anim = theme::smoothDamp(ctx.sidebar_anim, ctx.sidebar_open ? 1.0f : 0.0f, 16.0f, dt);
    const float target_sidebar_w = std::clamp(ctx.sidebar_width * dpi, 280.0f * dpi, vp->Size.x * 0.55f);
    const float cur_sidebar_w = target_sidebar_w * ctx.sidebar_anim;

    const float max_log_h = std::max(110.0f * dpi, (vp->Size.y - top_bar_h - status_bar_h) * 0.5f);
    const float actual_log_h = ctx.log_drawer_open ? std::clamp(ctx.log_drawer_height * dpi, 110.0f * dpi, max_log_h) : 0.0f;
    const float body_y = vp->Pos.y + top_bar_h;
    const float body_h = std::max(120.0f, vp->Size.y - top_bar_h - status_bar_h - actual_log_h);
    const float status_bar_y = vp->Pos.y + vp->Size.y - status_bar_h;

    draw_title_bar(ctx, top_bar_h, cur_sidebar_w);
    draw_sidebar_panel(ctx, body_y, body_h, cur_sidebar_w, target_sidebar_w);
    draw_center_stage(ctx, body_y, body_h, cur_sidebar_w);
    if (ctx.log_drawer_open) {
      draw_log_drawer(ctx, body_y, body_h, actual_log_h);
    }
    draw_status_bar(ctx, status_bar_y, status_bar_h);
    draw_export_modal(ctx);
    draw_shortcuts_modal(ctx);
  });

  host.windowRestoredSize(ctx.ui_state.win_width, ctx.ui_state.win_height);
  ctx.ui_state.win_maximized = host.isMaximized();
  ctx.ui_state.sidebar_open = ctx.sidebar_open;
  ctx.ui_state.sidebar_width = ctx.sidebar_width;
  ctx.ui_state.log_drawer_open = ctx.log_drawer_open;
  ctx.ui_state.log_drawer_height = ctx.log_drawer_height;
  ctx.ui_state.show_frustums = render_settings.show_frustums;
  ctx.ui_state.show_cropbox = render_settings.show_cropbox;
  ctx.ui_state.show_gizmo = ctx.show_gizmo;
  ctx.ui_state.show_hud = ctx.show_hud;
  saveUiState(ctx.ui_state);

  session.shutdown();
  viewport_tex.reset();
  compare_panel.resetResources();
  renderer.shutdown();
  host.shutdown();
  return 0;
}

}  // namespace geosun::splat::gui
