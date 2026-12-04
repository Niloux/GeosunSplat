/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "cuda_renderer.hpp"
#include "d3d11_host.hpp"
#include "image_compare.hpp"
#include "nav_camera.hpp"
#include "params_panel.hpp"
#include "session.hpp"
#include "theme.hpp"

#include "core/abi.hpp"
#include "core/crash_handler.hpp"
#include "core/cuda_version.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/session_breadcrumb.hpp"
#include "core/tensor.hpp"
#include "git_version.h"
#include "lfs_core_abi_stamp.h"

#include <cuda_runtime.h>
#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <print>
#include <string>
#include <string_view>
#include <vector>

#ifndef LFS_MIN_SM
#define LFS_MIN_SM 75
#endif

namespace {

    void applyCudaContextTuning() {
        _putenv_s("CUDA_MODULE_LOADING", "LAZY");
    }

    bool preflightGpu(std::string& gpu_label_out) {
        const auto info = lfs::core::check_cuda_version();
        if (!info.query_failed && !info.supported) {
            LOG_ERROR("CUDA {}.{} is below minimum required CUDA 12.8", info.major, info.minor);
            return false;
        }
        cudaDeviceProp prop{};
        if (const cudaError_t err = cudaGetDeviceProperties(&prop, 0); err != cudaSuccess) {
            LOG_ERROR("No usable NVIDIA GPU found ({})", cudaGetErrorString(err));
            return false;
        }
        const int sm = prop.major * 10 + prop.minor;
        if (sm < LFS_MIN_SM) {
            LOG_ERROR("GPU {} (SM {}.{}) is below SM {}.{}", prop.name, prop.major, prop.minor, LFS_MIN_SM / 10, LFS_MIN_SM % 10);
            return false;
        }
        gpu_label_out = std::format("{} ({:.1f} GB)", prop.name, static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
        return true;
    }

    struct CliOptions {
        bool show_help = false;
        bool show_version = false;
        std::filesystem::path data_path;
        std::filesystem::path config_path;
        std::filesystem::path view_path;
        std::filesystem::path output_path;
    };

    bool parseCli(const std::vector<std::string>& args, CliOptions& out, std::string& err) {
        for (size_t i = 1; i < args.size(); ++i) {
            const auto& a = args[i];
            if (a == "--version" || a == "-V") {
                out.show_version = true;
            } else if (a == "--help" || a == "-h") {
                out.show_help = true;
            } else if ((a == "-d" || a == "--data-path") && i + 1 < args.size()) {
                out.data_path = lfs::core::utf8_to_path(args[++i]);
            } else if ((a == "--config" || a == "-c") && i + 1 < args.size()) {
                out.config_path = lfs::core::utf8_to_path(args[++i]);
            } else if ((a == "-v" || a == "--view") && i + 1 < args.size()) {
                out.view_path = lfs::core::utf8_to_path(args[++i]);
            } else if ((a == "-o" || a == "--output-path") && i + 1 < args.size()) {
                out.output_path = lfs::core::utf8_to_path(args[++i]);
            } else if (!a.empty() && a[0] != '-') {
                const auto p = lfs::core::utf8_to_path(a);
                std::error_code ec;
                if (std::filesystem::is_directory(p, ec))
                    out.data_path = p;
                else if (p.extension() == ".json")
                    out.config_path = p;
                else
                    out.view_path = p;
            } else {
                err = std::format("Unknown or incomplete option: {}", a);
                return false;
            }
        }
        return true;
    }

    const char* stateLabel(const lfs::slim::SessionState st) {
        switch (st) {
        case lfs::slim::SessionState::Idle:
            return "空闲";
        case lfs::slim::SessionState::DatasetReady:
            return "数据集就绪";
        case lfs::slim::SessionState::StandaloneReady:
            return "模型已加载";
        case lfs::slim::SessionState::Training:
            return "训练中";
        case lfs::slim::SessionState::Paused:
            return "已暂停";
        case lfs::slim::SessionState::Completed:
            return "训练完成";
        case lfs::slim::SessionState::Stopped:
            return "已停止";
        case lfs::slim::SessionState::Failed:
            return "错误";
        }
        return "";
    }

    ImVec4 stateColor(const lfs::slim::SessionState st) {
        switch (st) {
        case lfs::slim::SessionState::Training:
            return lfs::slim::theme::colors::kSuccess;
        case lfs::slim::SessionState::Paused:
            return lfs::slim::theme::colors::kWarning;
        case lfs::slim::SessionState::Completed:
            return lfs::slim::theme::colors::kInfo;
        case lfs::slim::SessionState::Failed:
            return lfs::slim::theme::colors::kDanger;
        default:
            return lfs::slim::theme::colors::kTextSecondary;
        }
    }

    std::string formatDuration(const double sec) {
        const int total = static_cast<int>(std::max(0.0, sec));
        const int h = total / 3600;
        const int m = (total % 3600) / 60;
        const int s = total % 60;
        if (h > 0)
            return std::format("{:02d}:{:02d}:{:02d}", h, m, s);
        return std::format("{:02d}:{:02d}", m, s);
    }

    bool containsCaseInsensitive(std::string_view haystack, std::string_view needle) {
        if (needle.empty())
            return true;
        const auto it = std::search(
            haystack.begin(), haystack.end(),
            needle.begin(), needle.end(),
            [](const unsigned char a, const unsigned char b) {
                return std::tolower(a) == std::tolower(b);
            });
        return it != haystack.end();
    }

    std::string truncateUtf8ToWidth(const std::string& text, const float max_width) {
        if (max_width <= 0.0f)
            return "";
        if (ImGui::CalcTextSize(text.c_str()).x <= max_width)
            return text;
        const float ell_w = ImGui::CalcTextSize("...").x;
        if (max_width <= ell_w)
            return "";

        size_t best_len = 0;
        size_t i = 0;
        while (i < text.size()) {
            const unsigned char c = static_cast<unsigned char>(text[i]);
            size_t char_len = 1;
            if ((c & 0xE0) == 0xC0)
                char_len = 2;
            else if ((c & 0xF0) == 0xE0)
                char_len = 3;
            else if ((c & 0xF8) == 0xF0)
                char_len = 4;
            const size_t next = std::min(text.size(), i + char_len);
            const std::string candidate = text.substr(0, next) + "...";
            if (ImGui::CalcTextSize(candidate.c_str()).x > max_width)
                break;
            best_len = next;
            i = next;
        }
        return best_len > 0 ? (text.substr(0, best_len) + "...") : "";
    }

    std::filesystem::path executableDir() {
        std::wstring buf(MAX_PATH, L'\0');
        DWORD len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        while (len == buf.size()) {
            buf.resize(buf.size() * 2);
            len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        }
        buf.resize(len);
        return std::filesystem::path(buf).parent_path();
    }

    int runGui(const CliOptions& cli) {
        applyCudaContextTuning();

        std::string gpu_label = "CUDA GPU";
        if (!preflightGpu(gpu_label)) {
            MessageBoxW(nullptr, L"未检测到可用的 NVIDIA CUDA GPU 或驱动版本过低。", L"LichtFeld Slim", MB_ICONERROR | MB_OK);
            lfs::core::teardown_gpu_before_exit();
            return 1;
        }

        lfs::slim::D3D11Host host;
        if (!host.create({L"LichtFeld Slim", 1500, 940, true})) {
            MessageBoxW(nullptr, L"无法初始化 Direct3D 11 窗口。", L"LichtFeld Slim", MB_ICONERROR | MB_OK);
            lfs::core::teardown_gpu_before_exit();
            return 1;
        }

        lfs::slim::theme::applyGraphiteStyle();
        const auto fonts = lfs::slim::theme::loadFonts(executableDir());
        lfs::slim::theme::applyDpiScale(host.dpiScale());

        lfs::slim::CudaViewportRenderer renderer;
        if (!renderer.initialize()) {
            host.shutdown();
            lfs::core::teardown_gpu_before_exit();
            return 1;
        }

        lfs::slim::CudaD3D11Texture viewport_tex;
        lfs::slim::NavCamera nav;
        lfs::slim::RenderSettings render_settings{};
        lfs::slim::SlimSession session;

        std::string banner_error;
        if (!session.initializeRuntime(banner_error)) {
            LOG_ERROR("Runtime init failed: {}", banner_error);
        }

        if (!cli.output_path.empty()) {
            session.params().dataset.output_path = cli.output_path;
            session.params().dataset.output_path_explicit = true;
        }
        if (!cli.config_path.empty()) {
            std::string err;
            if (!session.loadConfigJson(cli.config_path, err))
                banner_error = err;
        }
        if (!cli.data_path.empty()) {
            std::string err;
            if (!session.loadDataset(cli.data_path, nav, render_settings, err))
                banner_error = err;
        } else if (!cli.view_path.empty()) {
            std::string err;
            if (!session.loadStandaloneFile(cli.view_path, nav, render_settings, err))
                banner_error = err;
        }

        auto handleOpenDataset = [&](const std::filesystem::path& dir) {
            if (dir.empty())
                return;
            std::string err;
            if (session.loadDataset(dir, nav, render_settings, err)) {
                banner_error.clear();
            } else {
                banner_error = err;
            }
        };

        auto handleOpenConfig = [&](const std::filesystem::path& file) {
            if (file.empty())
                return;
            std::string err;
            if (session.loadConfigJson(file, err)) {
                banner_error.clear();
            } else {
                banner_error = err;
            }
        };

        auto handleOpenFile = [&](const std::filesystem::path& file) {
            if (file.empty())
                return;
            std::string err;
            if (session.loadStandaloneFile(file, nav, render_settings, err)) {
                banner_error.clear();
            } else {
                banner_error = err;
            }
        };

        host.setDropCallback([&](const std::vector<std::filesystem::path>& paths) {
            if (paths.empty())
                return;
            const auto& p = paths.front();
            std::error_code ec;
            if (std::filesystem::is_directory(p, ec)) {
                handleOpenDataset(p);
            } else if (p.extension() == ".json") {
                handleOpenConfig(p);
            } else {
                handleOpenFile(p);
            }
        });

        host.setCloseCheckCallback([&]() -> bool {
            const auto st = session.stats().state;
            if (st == lfs::slim::SessionState::Training || st == lfs::slim::SessionState::Paused) {
                const int ans = MessageBoxW(
                    host.hwnd(),
                    L"当前仍有训练正在运行，确定要停止训练并退出吗？",
                    L"确认退出",
                    MB_YESNO | MB_ICONQUESTION);
                return ans == IDYES;
            }
            return true;
        });

        bool sidebar_open = true;
        float sidebar_width = 350.0f;
        bool log_drawer_open = false;
        float log_drawer_height = 175.0f;
        int main_tab = 0; // 0 = 3D 视口, 1 = 图像对比
        int prev_main_tab = 0;
        int last_render_w = 0;
        int last_render_h = 0;
        double last_render_ms = 0.0;
        char cam_filter[128]{};
        lfs::slim::ParamsPanel params_panel;
        lfs::slim::ImageComparePanel compare_panel;
        std::string export_toast;
        double export_toast_expire_sec = 0.0;
        bool prev_export_active = false;
        std::string last_window_title;

        host.run([&](const float dt, const float dpi_scale) {
            lfs::slim::theme::applyDpiScale(dpi_scale);
            session.pollUpdates(dt);
            nav.update(dt);

            if (main_tab == 1 && prev_main_tab != 1) {
                if (nav.lockedCameraIndex() >= 0)
                    compare_panel.syncCameraIndex(nav.lockedCameraIndex());
                compare_panel.markDirty();
            }
            prev_main_tab = main_tab;

            const auto st = session.stats();
            const auto exp_st = session.exportStatus();
            if (prev_export_active && !exp_st.active && !exp_st.last_message.empty()) {
                export_toast = exp_st.last_message;
                export_toast_expire_sec = ImGui::GetTime() + 6.0;
            }
            prev_export_active = exp_st.active;
            if (!exp_st.active && !export_toast.empty() && ImGui::GetTime() > export_toast_expire_sec) {
                export_toast.clear();
            }

            const std::string src_title = session.sourceTitle();
            const float title_progress = (st.total_iterations > 0)
                                             ? std::clamp(static_cast<float>(st.iteration) / static_cast<float>(st.total_iterations), 0.0f, 1.0f)
                                             : 0.0f;
            std::string desired_title = "LichtFeld Slim";
            if (st.state == lfs::slim::SessionState::Training && st.total_iterations > 0) {
                desired_title = std::format("[{:.0f}%] {} - LichtFeld Slim", title_progress * 100.0f, src_title);
            } else if (st.state == lfs::slim::SessionState::Paused && st.total_iterations > 0) {
                desired_title = std::format("[已暂停 {:.0f}%] {} - LichtFeld Slim", title_progress * 100.0f, src_title);
            } else if (session.hasRenderableContent() || !session.params().dataset.data_path.empty()) {
                desired_title = std::format("{} - LichtFeld Slim", src_title);
            }
            if (desired_title != last_window_title) {
                host.setTitle(lfs::core::utf8_to_wstring(desired_title));
                last_window_title = desired_title;
            }

            const ImGuiViewport* vp = ImGui::GetMainViewport();
            const ImGuiStyle& ui_style = ImGui::GetStyle();
            const ImU32 hairline_col = lfs::slim::theme::colors::u32(lfs::slim::theme::colors::kBorderSubtle);

            const float cur_sidebar_w = sidebar_open
                                            ? std::clamp(sidebar_width * dpi_scale, 280.0f * dpi_scale, 480.0f * dpi_scale)
                                            : 0.0f;

            const float top_bar_pad_x = 12.0f * dpi_scale;
            const float top_bar_pad_y = 6.0f * dpi_scale;
            const float top_bar_h = std::max(40.0f * dpi_scale, ImGui::GetFrameHeight() + top_bar_pad_y * 2.0f);
            const float status_bar_pad_x = 10.0f * dpi_scale;
            const float status_bar_pad_y = 4.0f * dpi_scale;
            const float log_btn_h = ImGui::GetTextLineHeight() + 6.0f * dpi_scale;
            const float status_bar_h = std::max(28.0f * dpi_scale, log_btn_h + status_bar_pad_y * 2.0f);
            const float actual_log_h = log_drawer_open ? (log_drawer_height * dpi_scale) : 0.0f;
            const float body_y = vp->Pos.y + top_bar_h;
            const float body_h = std::max(100.0f, vp->Size.y - top_bar_h - status_bar_h - actual_log_h);

            // 1. Unified Single-Row Custom Titlebar & Toolbar
            ImGui::SetNextWindowPos(vp->Pos);
            ImGui::SetNextWindowSize(ImVec2(vp->Size.x, top_bar_h));
            ImGui::PushStyleColor(ImGuiCol_WindowBg, lfs::slim::theme::colors::kBgSurface);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(top_bar_pad_x, top_bar_pad_y));
            ImGui::Begin("##TopBar", nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoScrollbar |
                             ImGuiWindowFlags_NoSavedSettings);
            {
                std::vector<RECT> titlebar_rects;
                auto recordTitlebarItem = [&]() {
                    const ImVec2 rmin = ImGui::GetItemRectMin();
                    const ImVec2 rmax = ImGui::GetItemRectMax();
                    titlebar_rects.push_back(RECT{
                        static_cast<LONG>(std::floor(rmin.x - vp->Pos.x)),
                        static_cast<LONG>(std::floor(rmin.y - vp->Pos.y)),
                        static_cast<LONG>(std::ceil(rmax.x - vp->Pos.x)),
                        static_cast<LONG>(std::ceil(rmax.y - vp->Pos.y)),
                    });
                };

                const float bar_item_y = (top_bar_h - ImGui::GetFrameHeight()) * 0.5f;
                const float win_btn_w = 44.0f * dpi_scale;
                const float win_ctrl_w = win_btn_w * 3.0f;

                ImGui::SetCursorPos(ImVec2(top_bar_pad_x, bar_item_y));
                if (lfs::slim::theme::ghostIconButton("##ToggleSidebar", lfs::slim::theme::IconType::SidebarLeft,
                                                      "展开/收起侧边栏", sidebar_open)) {
                    sidebar_open = !sidebar_open;
                }
                recordTitlebarItem();

                ImGui::SameLine();
                ImGui::SetCursorPosY(bar_item_y);
                if (fonts.ui_semibold)
                    ImGui::PushFont(fonts.ui_semibold);
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted("LichtFeld Slim");
                if (fonts.ui_semibold)
                    ImGui::PopFont();
                ImGui::SameLine(0.0f, 0.0f);
                ImGui::SetCursorPosY(bar_item_y);
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(lfs::slim::theme::colors::kTextMuted, "  /  ");

                const float right_group_w =
                    lfs::slim::theme::iconTextButtonWidth("打开数据集") +
                    lfs::slim::theme::iconTextButtonWidth("加载配置") +
                    lfs::slim::theme::iconTextButtonWidth("打开模型") +
                    lfs::slim::theme::iconTextButtonWidth("导出") +
                    ui_style.ItemSpacing.x * 3.0f;
                const float toggle_w = lfs::slim::theme::segmentedToggle2Width("3D 视口", "图像对比");
                const float right_actions_start_x = vp->Size.x - win_ctrl_w - 14.0f * dpi_scale - right_group_w;
                const float ideal_center_x = cur_sidebar_w + std::max(0.0f, vp->Size.x - cur_sidebar_w) * 0.5f - toggle_w * 0.5f;

                ImGui::SameLine(0.0f, 0.0f);
                const float title_start_x = ImGui::GetCursorPosX();
                const float min_center_x = title_start_x + 12.0f * dpi_scale;
                const float max_center_x = std::max(min_center_x, right_actions_start_x - toggle_w - 12.0f * dpi_scale);
                const float target_center_x = std::clamp(ideal_center_x, min_center_x, max_center_x);

                const float avail_title_w = std::max(0.0f, target_center_x - title_start_x - 12.0f * dpi_scale);
                const std::string disp_title = truncateUtf8ToWidth(src_title, avail_title_w);
                if (!disp_title.empty()) {
                    ImGui::SetCursorPosY(bar_item_y);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(lfs::slim::theme::colors::kTextSecondary, "%s", disp_title.c_str());
                    if (disp_title != src_title && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
                        ImGui::SetTooltip("%s", src_title.c_str());
                    }
                } else {
                    ImGui::Dummy(ImVec2(0.0f, ImGui::GetFrameHeight()));
                }

                // Center [3D 视口 | 图像对比] segmented pill aligned over the 3D stage
                ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.0f * dpi_scale, target_center_x));
                ImGui::SetCursorPosY(bar_item_y);
                lfs::slim::theme::segmentedToggle2("##MainTab", "3D 视口", "图像对比", &main_tab);
                recordTitlebarItem();

                // Right ghost action buttons
                ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.0f * dpi_scale, right_actions_start_x));
                ImGui::SetCursorPosY(bar_item_y);
                if (lfs::slim::theme::ghostIconTextButton("打开数据集", lfs::slim::theme::IconType::Folder)) {
                    handleOpenDataset(lfs::slim::D3D11Host::pickFolder(host.hwnd(), L"选择 COLMAP 数据集目录"));
                    compare_panel.resetResources();
                }
                recordTitlebarItem();

                ImGui::SameLine();
                ImGui::SetCursorPosY(bar_item_y);
                if (lfs::slim::theme::ghostIconTextButton("加载配置", lfs::slim::theme::IconType::File)) {
                    handleOpenConfig(lfs::slim::D3D11Host::pickOpenFile(
                        host.hwnd(), L"加载 trainer.json", L"JSON 配置文件 (*.json)", L"*.json"));
                }
                recordTitlebarItem();

                ImGui::SameLine();
                ImGui::SetCursorPosY(bar_item_y);
                if (lfs::slim::theme::ghostIconTextButton("打开模型", lfs::slim::theme::IconType::Eye)) {
                    handleOpenFile(lfs::slim::D3D11Host::pickOpenFile(
                        host.hwnd(), L"打开 PLY / SOG / Checkpoint",
                        L"3DGS / PointCloud / Checkpoint", L"*.ply;*.sog;*.spz;*.resume"));
                    compare_panel.resetResources();
                }
                recordTitlebarItem();

                ImGui::SameLine();
                ImGui::SetCursorPosY(bar_item_y);
                if (lfs::slim::theme::ghostIconTextButton("导出", lfs::slim::theme::IconType::Export)) {
                    ImGui::OpenPopup("##ExportPopup");
                }
                recordTitlebarItem();

                if (ImGui::BeginPopup("##ExportPopup")) {
                    const bool can_splat = session.hasSplats() && !exp_st.active;
                    const bool can_ckpt = session.hasTrainer() && !exp_st.active;
                    const auto* shot_tex = (main_tab == 1 && compare_panel.primaryExportTexture())
                                               ? compare_panel.primaryExportTexture()
                                               : &viewport_tex;
                    const bool can_shot = (shot_tex != nullptr && shot_tex->valid());

                    if (ImGui::MenuItem("导出 PLY (.ply)", nullptr, false, can_splat)) {
                        if (auto dst = lfs::slim::D3D11Host::pickSaveFile(
                                host.hwnd(), L"导出 3DGS PLY", L"PLY 点云/高斯 (*.ply)", L"*.ply", L"ply", L"splat.ply");
                            !dst.empty()) {
                            std::string err;
                            if (!session.startExportPly(dst, err))
                                banner_error = err;
                        }
                    }
                    if (ImGui::MenuItem("导出 SOG (.sog)", nullptr, false, can_splat)) {
                        if (auto dst = lfs::slim::D3D11Host::pickSaveFile(
                                host.hwnd(), L"导出压缩 SOG", L"SOG 档案 (*.sog)", L"*.sog", L"sog", L"splat.sog");
                            !dst.empty()) {
                            std::string err;
                            if (!session.startExportSog(dst, err))
                                banner_error = err;
                        }
                    }
                    if (ImGui::MenuItem("保存训练 Checkpoint (.resume)", nullptr, false, can_ckpt)) {
                        if (auto dst = lfs::slim::D3D11Host::pickSaveFile(
                                host.hwnd(), L"保存训练 Checkpoint", L"Checkpoint (*.resume)", L"*.resume", L"resume", L"checkpoint.resume");
                            !dst.empty()) {
                            std::string err;
                            if (session.saveCheckpoint(dst, err)) {
                                export_toast = "已保存 Checkpoint: " + lfs::core::path_to_utf8(dst);
                                export_toast_expire_sec = ImGui::GetTime() + 6.0;
                            } else {
                                banner_error = err;
                            }
                        }
                    }
                    ImGui::Separator();
                    if (ImGui::MenuItem("保存当前截图 (.png)", nullptr, false, can_shot)) {
                        if (auto dst = lfs::slim::D3D11Host::pickSaveFile(
                                host.hwnd(), L"保存当前视口截图", L"PNG 图像 (*.png)", L"*.png", L"png", L"screenshot.png");
                            !dst.empty()) {
                            std::string err;
                            if (session.saveScreenshotPng(*shot_tex, dst, err)) {
                                export_toast = "已保存截图: " + lfs::core::path_to_utf8(dst);
                                export_toast_expire_sec = ImGui::GetTime() + 6.0;
                            } else {
                                banner_error = err;
                            }
                        }
                    }
                    ImGui::EndPopup();
                }

                // Subtle vertical divider before native window controls
                ImDrawList* top_dl = ImGui::GetWindowDrawList();
                const float div_x = vp->Pos.x + vp->Size.x - win_ctrl_w - 7.0f * dpi_scale;
                top_dl->AddLine(
                    ImVec2(div_x, vp->Pos.y + 10.0f * dpi_scale),
                    ImVec2(div_x, vp->Pos.y + top_bar_h - 10.0f * dpi_scale),
                    hairline_col, 1.0f);

                // Flush-right window caption buttons (Minimize / Maximize-Restore / Close)
                ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0f, 0.0f));
                ImGui::SetCursorPos(ImVec2(vp->Size.x - win_ctrl_w, 0.0f));
                if (lfs::slim::theme::windowControlButton(
                        "##WinMin", lfs::slim::theme::IconType::WinMinimize, "最小化", win_btn_w, top_bar_h)) {
                    host.minimizeWindow();
                }
                recordTitlebarItem();

                ImGui::SameLine();
                const bool maximized = host.isMaximized();
                if (lfs::slim::theme::windowControlButton(
                        "##WinMax",
                        maximized ? lfs::slim::theme::IconType::WinRestore : lfs::slim::theme::IconType::WinMaximize,
                        maximized ? "向下还原" : "最大化",
                        win_btn_w, top_bar_h)) {
                    host.toggleMaximizeWindow();
                }
                recordTitlebarItem();

                ImGui::SameLine();
                if (lfs::slim::theme::windowControlButton(
                        "##WinClose", lfs::slim::theme::IconType::WinClose, "关闭", win_btn_w, top_bar_h, true)) {
                    host.requestClose();
                }
                recordTitlebarItem();
                ImGui::PopStyleVar();

                // Single-pixel bottom hairline across full width
                top_dl->AddLine(
                    ImVec2(vp->Pos.x, vp->Pos.y + top_bar_h - 1.0f),
                    ImVec2(vp->Pos.x + vp->Size.x, vp->Pos.y + top_bar_h - 1.0f),
                    hairline_col, 1.0f);

                const bool any_popup_open = ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup);
                host.setTitleBarHitRegion(static_cast<int>(std::round(top_bar_h)), std::move(titlebar_rects), !any_popup_open);
            }
            ImGui::End();
            ImGui::PopStyleVar(2);
            ImGui::PopStyleColor();

            // 2. Left Collapsible Resizable Sidebar
            if (sidebar_open) {
                ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, body_y));
                ImGui::SetNextWindowSize(ImVec2(cur_sidebar_w, body_h));
                ImGui::PushStyleColor(ImGuiCol_WindowBg, lfs::slim::theme::colors::kBgSurface);
                ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
                ImGui::Begin("##Sidebar", nullptr,
                             ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                 ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings |
                                 ImGuiWindowFlags_NoScrollbar);

                const float line_h = ImGui::GetTextLineHeightWithSpacing();
                const float base_card_h = 266.0f * dpi_scale + (st.last_eval.has_value() ? line_h : 0.0f);
                const float train_card_h = std::min(base_card_h, std::max(140.0f * dpi_scale, body_h * 0.48f));
                const float scroll_h = std::max(120.0f, ImGui::GetContentRegionAvail().y - train_card_h - 8.0f * dpi_scale);

                ImGui::BeginChild("##SidebarScroll", ImVec2(-1.0f, scroll_h), ImGuiChildFlags_None);
                {
                    auto& ds = session.params().dataset;

                    lfs::slim::theme::sectionLabel("数据集与输出");
                    ImGui::TextColored(lfs::slim::theme::colors::kTextSecondary, "输入:");
                    ImGui::SameLine();
                    ImGui::TextWrapped("%s", ds.data_path.empty() ? "未选择 (支持直接拖拽目录)" : lfs::core::path_to_utf8(ds.data_path).c_str());

                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(lfs::slim::theme::colors::kTextSecondary, "输出:");
                    ImGui::SameLine();
                    std::string out_buf = lfs::core::path_to_utf8(ds.output_path);
                    out_buf.resize(512, '\0');
                    const float browse_w = std::max(56.0f * dpi_scale,
                                                    ImGui::CalcTextSize("浏览").x + ui_style.FramePadding.x * 2.0f);
                    ImGui::SetNextItemWidth(-(browse_w + ui_style.ItemSpacing.x));
                    if (ImGui::InputTextWithHint("##OutputDir", "输出目录（留空则自动生成）", out_buf.data(), out_buf.size())) {
                        ds.output_path = lfs::core::utf8_to_path(out_buf.c_str());
                        ds.output_path_explicit = !ds.output_path.empty();
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("浏览", ImVec2(-1.0f, 0.0f))) {
                        if (auto p = lfs::slim::D3D11Host::pickFolder(host.hwnd(), L"选择输出目录"); !p.empty()) {
                            ds.output_path = p;
                            ds.output_path_explicit = true;
                        }
                    }

                    ImGui::TextColored(lfs::slim::theme::colors::kTextSecondary,
                                       "相机: %d 训练 / %d 验证", session.trainCameraCount(), session.valCameraCount());
                    if (session.cropboxGeom().has_value()) {
                        ImGui::SameLine();
                        ImGui::TextColored(lfs::slim::theme::colors::kWarning, "  [Auto-CropBox]");
                    }

                    const bool lock_core = (st.state == lfs::slim::SessionState::Training ||
                                            st.state == lfs::slim::SessionState::Paused);
                    bool params_nav_dirty = false;
                    params_panel.draw(
                        session.params(),
                        render_settings,
                        lock_core,
                        dpi_scale,
                        [&]() {
                            if (auto dst = lfs::slim::D3D11Host::pickSaveFile(
                                    host.hwnd(), L"保存训练配置", L"JSON 文件 (*.json)", L"*.json", L"json", L"trainer.json");
                                !dst.empty()) {
                                std::string err;
                                if (!session.saveConfigJson(dst, err)) {
                                    banner_error = err;
                                } else {
                                    export_toast = "已保存配置: " + lfs::core::path_to_utf8(dst);
                                    export_toast_expire_sec = ImGui::GetTime() + 6.0;
                                }
                            }
                        },
                        params_nav_dirty);
                    if (params_nav_dirty)
                        nav.markDirty();
                }
                ImGui::EndChild();

                // Pinned bottom training control + live Loss chart card
                bool request_reset_modal = false;
                ImGui::PushStyleColor(ImGuiCol_ChildBg, lfs::slim::theme::colors::kBgElevated);
                ImGui::BeginChild("##TrainingCard", ImVec2(-1.0f, -1.0f), ImGuiChildFlags_Borders);
                {
                    lfs::slim::theme::statusBadge(stateLabel(st.state), stateColor(st.state));
                    const float progress = (st.total_iterations > 0)
                                               ? std::clamp(static_cast<float>(st.iteration) / static_cast<float>(st.total_iterations), 0.0f, 1.0f)
                                               : 0.0f;
                    const std::string prog_text = (st.total_iterations > 0)
                                                      ? std::format("{} / {}", st.iteration, st.total_iterations)
                                                      : std::format("待开始 · 目标 {} 步", session.params().optimization.iterations);
                    ImGui::ProgressBar(progress, ImVec2(-1.0f, 16.0f * dpi_scale), prog_text.c_str());

                    const bool running = (st.state == lfs::slim::SessionState::Training);
                    const bool paused = (st.state == lfs::slim::SessionState::Paused);
                    const float avail_w = ImGui::GetContentRegionAvail().x;
                    const float stop_w = std::max(64.0f * dpi_scale, lfs::slim::theme::iconTextButtonWidth("停止"));
                    const float rst_w = std::max(64.0f * dpi_scale, lfs::slim::theme::iconTextButtonWidth("重置"));
                    const float primary_w = std::max(68.0f * dpi_scale, avail_w - stop_w - rst_w - ui_style.ItemSpacing.x * 2.0f);

                    if (!running)
                        lfs::slim::theme::pushPrimaryButtonColors();
                    const char* primary_lbl = running ? "暂停" : (paused ? "继续训练" : "开始训练");
                    const auto primary_icon = running ? lfs::slim::theme::IconType::Pause : lfs::slim::theme::IconType::Play;
                    if (lfs::slim::theme::iconTextButton(primary_lbl, primary_icon, ImVec2(primary_w, 0.0f))) {
                        if (running || paused) {
                            session.pauseTraining();
                        } else {
                            std::string err;
                            if (!session.startTraining(render_settings, err))
                                banner_error = err;
                        }
                    }
                    if (!running)
                        lfs::slim::theme::popButtonColors();

                    ImGui::SameLine();
                    ImGui::BeginDisabled(!running && !paused);
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, lfs::slim::theme::colors::kDanger);
                    ImGui::PushStyleColor(ImGuiCol_ButtonActive, lfs::slim::theme::colors::kDangerActive);
                    if (lfs::slim::theme::iconTextButton("停止", lfs::slim::theme::IconType::Stop, ImVec2(stop_w, 0.0f))) {
                        session.stopTraining();
                    }
                    ImGui::PopStyleColor(2);
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
                        ImGui::SetTooltip("停止训练（保留当前模型以便查看或导出）");
                    ImGui::EndDisabled();

                    ImGui::SameLine();
                    const bool can_reset = session.hasTrainer() || session.hasRenderableContent();
                    ImGui::BeginDisabled(!can_reset);
                    if (lfs::slim::theme::iconTextButton("重置", lfs::slim::theme::IconType::Reset, ImVec2(rst_w, 0.0f))) {
                        if (running || paused || st.iteration > 0) {
                            request_reset_modal = true;
                        } else {
                            std::string err;
                            if (!session.resetTraining(nav, render_settings, err))
                                banner_error = err;
                            else
                                compare_panel.resetResources();
                        }
                    }
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
                        ImGui::SetTooltip("重置训练状态并重新加载数据集");
                    ImGui::EndDisabled();

                    if (fonts.mono)
                        ImGui::PushFont(fonts.mono);
                    ImGui::Text("Loss: %.5f   Splats: %lld",
                                st.loss,
                                static_cast<long long>(st.splat_count));
                    const double iters_per_sec = (st.elapsed_seconds > 0.5 && st.iteration > 0)
                                                     ? (static_cast<double>(st.iteration) / st.elapsed_seconds)
                                                     : 0.0;
                    if (running && iters_per_sec > 0.01 && st.total_iterations > st.iteration) {
                        const double eta_sec = static_cast<double>(st.total_iterations - st.iteration) / iters_per_sec;
                        ImGui::TextColored(lfs::slim::theme::colors::kTextSecondary,
                                           "已耗时 %s  ·  %.1f it/s  ·  ETA %s",
                                           formatDuration(st.elapsed_seconds).c_str(),
                                           iters_per_sec,
                                           formatDuration(eta_sec).c_str());
                    } else {
                        ImGui::TextColored(lfs::slim::theme::colors::kTextSecondary,
                                           "已耗时 %s",
                                           formatDuration(st.elapsed_seconds).c_str());
                    }
                    if (st.last_eval.has_value()) {
                        if (st.last_eval->lpips.has_value()) {
                            ImGui::TextColored(lfs::slim::theme::colors::kInfo,
                                               "Eval PSNR: %.2f dB  SSIM: %.4f  LPIPS: %.4f",
                                               st.last_eval->psnr, st.last_eval->ssim, *st.last_eval->lpips);
                        } else {
                            ImGui::TextColored(lfs::slim::theme::colors::kInfo,
                                               "Eval PSNR: %.2f dB  SSIM: %.4f",
                                               st.last_eval->psnr, st.last_eval->ssim);
                        }
                    }
                    if (fonts.mono)
                        ImGui::PopFont();

                    const auto& iters = session.lossIters();
                    const auto& vals = session.lossValues();
                    if (iters.empty()) {
                        ImGui::PushStyleColor(ImGuiCol_ChildBg, lfs::slim::theme::colors::kBgCanvas);
                        ImGui::BeginChild("##LossPlaceholder", ImVec2(-1.0f, -1.0f),
                                          ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);
                        {
                            const char* msg = "开始训练后显示实时 Loss 曲线";
                            const ImVec2 msg_sz = ImGui::CalcTextSize(msg);
                            const ImVec2 box_sz = ImGui::GetContentRegionAvail();
                            ImGui::SetCursorPos(ImVec2(
                                ImGui::GetCursorPosX() + std::max(0.0f, (box_sz.x - msg_sz.x) * 0.5f),
                                ImGui::GetCursorPosY() + std::max(0.0f, (box_sz.y - msg_sz.y) * 0.5f)));
                            ImGui::TextColored(lfs::slim::theme::colors::kTextMuted, "%s", msg);
                        }
                        ImGui::EndChild();
                        ImGui::PopStyleColor();
                    } else if (ImPlot::BeginPlot("##LossPlot", ImVec2(-1.0f, -1.0f),
                                                 ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect)) {
                        ImPlot::SetupAxes(nullptr, nullptr,
                                          ImPlotAxisFlags_AutoFit | ImPlotAxisFlags_NoTickLabels,
                                          ImPlotAxisFlags_AutoFit);
                        ImPlotSpec spec;
                        spec.LineColor = lfs::slim::theme::colors::kAccent;
                        spec.LineWeight = 1.8f;
                        ImPlot::PlotLine("Loss", iters.data(), vals.data(), static_cast<int>(iters.size()), spec);
                        ImPlot::EndPlot();
                    }
                }
                ImGui::EndChild();
                ImGui::PopStyleColor();

                if (request_reset_modal) {
                    ImGui::OpenPopup("确认重置训练##ConfirmReset");
                }
                ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
                if (ImGui::BeginPopupModal("确认重置训练##ConfirmReset", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
                    ImGui::TextWrapped("确定要重置当前训练吗？\n当前已完成 %d / %d 步训练，重置后进度将被清空并重新加载数据集。",
                                       st.iteration, st.total_iterations);
                    ImGui::Spacing();
                    const float modal_btn_w = 110.0f * dpi_scale;
                    if (ImGui::Button("取消", ImVec2(modal_btn_w, 0.0f))) {
                        ImGui::CloseCurrentPopup();
                    }
                    ImGui::SameLine();
                    lfs::slim::theme::pushDangerButtonColors();
                    if (ImGui::Button("确认重置", ImVec2(modal_btn_w, 0.0f))) {
                        std::string err;
                        if (!session.resetTraining(nav, render_settings, err))
                            banner_error = err;
                        else
                            compare_panel.resetResources();
                        ImGui::CloseCurrentPopup();
                    }
                    lfs::slim::theme::popButtonColors();
                    ImGui::EndPopup();
                }

                ImGui::GetWindowDrawList()->AddLine(
                    ImVec2(vp->Pos.x + cur_sidebar_w - 1.0f, body_y),
                    ImVec2(vp->Pos.x + cur_sidebar_w - 1.0f, body_y + body_h),
                    hairline_col, 1.0f);
                ImGui::End();
                ImGui::PopStyleVar();
                ImGui::PopStyleColor();

                // Sidebar vertical splitter handle
                const float splitter_w = 4.0f;
                ImGui::SetNextWindowPos(ImVec2(vp->Pos.x + cur_sidebar_w - splitter_w * 0.5f, body_y));
                ImGui::SetNextWindowSize(ImVec2(splitter_w, body_h));
                ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
                ImGui::Begin("##SidebarSplit", nullptr,
                             ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                 ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoSavedSettings);
                ImGui::InvisibleButton("##SplitDrag", ImVec2(splitter_w, body_h));
                if (ImGui::IsItemHovered() || ImGui::IsItemActive())
                    ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
                if (ImGui::IsItemActive())
                    sidebar_width = std::clamp(sidebar_width + ImGui::GetIO().MouseDelta.x / dpi_scale, 280.0f, 480.0f);
                ImGui::End();
                ImGui::PopStyleVar();
            }

            // 3. Center Viewport / ImageCompare Area
            const float center_x = vp->Pos.x + cur_sidebar_w;
            const float center_w = std::max(100.0f, vp->Size.x - cur_sidebar_w);
            ImGui::SetNextWindowPos(ImVec2(center_x, body_y));
            ImGui::SetNextWindowSize(ImVec2(center_w, body_h));
            ImGui::PushStyleColor(ImGuiCol_WindowBg, lfs::slim::theme::colors::kBgCanvas);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
            ImGui::Begin("##CenterStage", nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoScrollbar |
                             ImGuiWindowFlags_NoSavedSettings);
            {
                const ImVec2 rect_min = ImGui::GetCursorScreenPos();
                const ImVec2 avail = ImGui::GetContentRegionAvail();
                const ImVec2 rect_max(rect_min.x + avail.x, rect_min.y + avail.y);

                if (main_tab == 1) {
                    compare_panel.draw(
                        host.device(),
                        renderer,
                        session,
                        render_settings,
                        dpi_scale,
                        ImGui::GetTime(),
                        banner_error);
                } else {
                    // Invisible canvas receiver for mouse/keyboard navigation
                    ImGui::InvisibleButton("##ViewportCanvas", avail,
                                           ImGuiButtonFlags_MouseButtonLeft |
                                               ImGuiButtonFlags_MouseButtonRight |
                                               ImGuiButtonFlags_MouseButtonMiddle);
                    const bool vp_hovered = ImGui::IsItemHovered();
                    const bool vp_active = ImGui::IsItemActive();
                    const bool vp_focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);

                    nav.handleInput(vp_hovered, vp_active, vp_focused, avail, dt);

                    // Keyboard shortcuts for camera stepping ([ / ]) and Home (H)
                    if (!ImGui::GetIO().WantTextInput) {
                        if (ImGui::IsKeyPressed(ImGuiKey_LeftBracket))
                            nav.stepCamera(session.cameras(), -1);
                        if (ImGui::IsKeyPressed(ImGuiKey_RightBracket))
                            nav.stepCamera(session.cameras(), 1);
                        if (ImGui::IsKeyPressed(ImGuiKey_H))
                            nav.resetHome();
                    }

                    const float scale = nav.renderScale(dt);
                    const int target_w = std::max(64, static_cast<int>(avail.x * scale));
                    const int target_h = std::max(64, static_cast<int>(avail.y * scale));
                    const bool size_changed = (target_w != last_render_w || target_h != last_render_h);
                    const bool nav_dirty = nav.consumeDirty();
                    const bool train_dirty = session.consumeTrainingRenderDirty();

                    if (session.hasRenderableContent() && (size_changed || nav_dirty || train_dirty || !viewport_tex.valid())) {
                        const double t0 = ImGui::GetTime();
                        std::string render_err;
                        if (session.renderViewport(
                                renderer, host.device(), viewport_tex, nav, target_w, target_h, render_settings, render_err)) {
                            last_render_w = target_w;
                            last_render_h = target_h;
                            last_render_ms = (ImGui::GetTime() - t0) * 1000.0;
                        } else if (!render_err.empty()) {
                            banner_error = render_err;
                        }
                    }

                    ImDrawList* dl = ImGui::GetWindowDrawList();
                    if (viewport_tex.valid() && session.hasRenderableContent()) {
                        dl->AddImage(reinterpret_cast<ImTextureID>(viewport_tex.imguiTexId()), rect_min, rect_max);
                    }

                    // Draw camera frustums + auto-CropBox overlay
                    nav.drawOverlays(
                        dl,
                        rect_min,
                        rect_max,
                        session.cameras(),
                        render_settings.show_frustums,
                        session.cropboxGeom(),
                        render_settings.show_cropbox);

                    if (!session.hasRenderableContent()) {
                        static float onboard_card_h = 0.0f;
                        const float card_w = std::min(480.0f * dpi_scale, std::max(260.0f * dpi_scale, avail.x - 40.0f * dpi_scale));
                        const float est_h = onboard_card_h > 0.0f ? onboard_card_h : (188.0f * dpi_scale);
                        ImGui::SetCursorScreenPos(ImVec2(
                            rect_min.x + std::max(0.0f, (avail.x - card_w) * 0.5f),
                            rect_min.y + std::max(0.0f, (avail.y - est_h) * 0.5f)));
                        ImGui::PushStyleColor(ImGuiCol_ChildBg, lfs::slim::theme::colors::kBgSurface);
                        ImGui::PushStyleColor(ImGuiCol_Border, lfs::slim::theme::colors::kBorderStrong);
                        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(28.0f * dpi_scale, 22.0f * dpi_scale));
                        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 10.0f * dpi_scale);
                        ImGui::BeginChild("##EmptyOnboarding", ImVec2(card_w, 0.0f),
                                          ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY, ImGuiWindowFlags_NoScrollbar);
                        {
                            const float start_inner_x = ImGui::GetCursorPosX();
                            const float inner_w = ImGui::GetContentRegionAvail().x;
                            auto centeredOrWrapped = [&](const char* txt, const ImVec4& col) {
                                const float w = ImGui::CalcTextSize(txt).x;
                                ImGui::PushStyleColor(ImGuiCol_Text, col);
                                if (w <= inner_w) {
                                    ImGui::SetCursorPosX(start_inner_x + (inner_w - w) * 0.5f);
                                    ImGui::TextUnformatted(txt);
                                } else {
                                    ImGui::TextWrapped("%s", txt);
                                }
                                ImGui::PopStyleColor();
                            };

                            const float icon_sz = 26.0f * dpi_scale;
                            const ImVec2 icon_pos = ImGui::GetCursorScreenPos();
                            ImGui::Dummy(ImVec2(inner_w, icon_sz + 2.0f * dpi_scale));
                            lfs::slim::theme::drawIcon(
                                ImGui::GetWindowDrawList(),
                                lfs::slim::theme::IconType::Folder,
                                ImVec2(icon_pos.x + inner_w * 0.5f, icon_pos.y + icon_sz * 0.5f),
                                icon_sz,
                                lfs::slim::theme::colors::u32(lfs::slim::theme::colors::kTextSecondary));

                            ImGui::Spacing();
                            const char* title = "未加载 3D 场景";
                            if (fonts.ui_semibold)
                                ImGui::PushFont(fonts.ui_semibold);
                            const ImVec2 title_sz = ImGui::CalcTextSize(title);
                            ImGui::SetCursorPosX(start_inner_x + std::max(0.0f, (inner_w - title_sz.x) * 0.5f));
                            ImGui::TextUnformatted(title);
                            if (fonts.ui_semibold)
                                ImGui::PopFont();

                            ImGui::Spacing();
                            centeredOrWrapped(
                                "拖放 COLMAP 数据集目录，或 .ply / .sog / .resume 文件到此窗口",
                                lfs::slim::theme::colors::kTextSecondary);

                            ImGui::Spacing();
                            ImGui::Spacing();
                            const float ds_btn_w = lfs::slim::theme::iconTextButtonWidth("打开数据集");
                            const float mdl_btn_w = lfs::slim::theme::iconTextButtonWidth("打开模型");
                            const float btns_w = ds_btn_w + ui_style.ItemSpacing.x + mdl_btn_w;
                            ImGui::SetCursorPosX(start_inner_x + std::max(0.0f, (inner_w - btns_w) * 0.5f));

                            lfs::slim::theme::pushPrimaryButtonColors();
                            if (lfs::slim::theme::iconTextButton("打开数据集##OnboardDs", lfs::slim::theme::IconType::Folder, ImVec2(ds_btn_w, 0.0f))) {
                                handleOpenDataset(lfs::slim::D3D11Host::pickFolder(host.hwnd(), L"选择 COLMAP 数据集目录"));
                                compare_panel.resetResources();
                            }
                            lfs::slim::theme::popButtonColors();
                            ImGui::SameLine();
                            if (lfs::slim::theme::iconTextButton("打开模型##OnboardMdl", lfs::slim::theme::IconType::Eye, ImVec2(mdl_btn_w, 0.0f))) {
                                handleOpenFile(lfs::slim::D3D11Host::pickOpenFile(
                                    host.hwnd(), L"打开 PLY / SOG / Checkpoint",
                                    L"3DGS / PointCloud / Checkpoint", L"*.ply;*.sog;*.spz;*.resume"));
                                compare_panel.resetResources();
                            }

                            ImGui::Spacing();
                            ImGui::Separator();
                            ImGui::Spacing();
                            centeredOrWrapped(
                                "左键旋转 · 中键/Shift+左键平移 · 右键环视 · WASD/QE 漫游 · H 归位",
                                lfs::slim::theme::colors::kTextMuted);

                            onboard_card_h = ImGui::GetWindowHeight();
                        }
                        ImGui::EndChild();
                        ImGui::PopStyleVar(2);
                        ImGui::PopStyleColor(2);
                    } else {
                        // Top-left compact viewport HUD
                        ImGui::SetCursorScreenPos(ImVec2(rect_min.x + 12.0f * dpi_scale, rect_min.y + 10.0f * dpi_scale));
                        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.08f, 0.09f, 0.11f, 0.78f));
                        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f * dpi_scale, 5.0f * dpi_scale));
                        ImGui::BeginChild("##VpHud", ImVec2(0.0f, 0.0f),
                                          ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeX | ImGuiChildFlags_AutoResizeY,
                                          ImGuiWindowFlags_NoScrollbar);
                        if (fonts.mono)
                            ImGui::PushFont(fonts.mono);
                        ImGui::Text("%dx%d  %.1fms  %s",
                                    last_render_w, last_render_h, last_render_ms,
                                    scale < 0.99f ? "Preview" : "Full");
                        if (fonts.mono)
                            ImGui::PopFont();
                        ImGui::EndChild();
                        ImGui::PopStyleVar();
                        ImGui::PopStyleColor();
                    }

                    // Bottom floating Spirula-style Camera Jump Bar
                    if (!session.cameras().empty()) {
                        const auto& cams = session.cameras();
                        const int active_idx = nav.lockedCameraIndex();
                        const float bar_w = std::min(430.0f * dpi_scale, avail.x - 24.0f * dpi_scale);
                        const float pad_x = 6.0f * dpi_scale;
                        const float pad_y = 5.0f * dpi_scale;
                        const float bar_h = ImGui::GetFrameHeight() + pad_y * 2.0f;
                        const float icon_w = ImGui::GetFrameHeight();
                        const float combo_w = std::max(
                            100.0f * dpi_scale,
                            bar_w - pad_x * 2.0f - icon_w * 3.0f - ui_style.ItemSpacing.x * 3.0f);
                        const ImVec2 bar_pos(
                            rect_min.x + (avail.x - bar_w) * 0.5f,
                            rect_max.y - bar_h - 14.0f * dpi_scale);

                        ImGui::SetCursorScreenPos(bar_pos);
                        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.11f, 0.12f, 0.15f, 0.92f));
                        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 8.0f * dpi_scale);
                        ImGui::BeginChild("##CameraJumpBar", ImVec2(bar_w, bar_h),
                                          ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);
                        {
                            ImGui::SetCursorPos(ImVec2(pad_x, pad_y));
                            if (lfs::slim::theme::iconButton("##PrevCam", lfs::slim::theme::IconType::Prev, "上一张相机 [")) {
                                nav.stepCamera(cams, -1);
                            }
                            ImGui::SameLine();

                            const std::string preview = (active_idx >= 0 && active_idx < static_cast<int>(cams.size()))
                                                            ? std::format("#{} {} {}", active_idx, cams[active_idx].is_val ? "[Val]" : "", cams[active_idx].name)
                                                            : std::format("自由视角 (共 {} 个相机)", cams.size());
                            ImGui::SetNextItemWidth(combo_w);
                            if (ImGui::BeginCombo("##CamSelect", preview.c_str(), ImGuiComboFlags_HeightLarge)) {
                                ImGui::SetNextItemWidth(-1.0f);
                                ImGui::InputTextWithHint("##CamFilter", "搜索相机名称...", cam_filter, sizeof(cam_filter));
                                for (size_t i = 0; i < cams.size(); ++i) {
                                    const auto& c = cams[i];
                                    if (cam_filter[0] != '\0' && !containsCaseInsensitive(c.name, cam_filter))
                                        continue;
                                    const std::string item_lbl = std::format("#{:<4d} {} {}", static_cast<int>(i), c.is_val ? "[Val]" : "     ", c.name);
                                    const bool selected = (static_cast<int>(i) == active_idx);
                                    if (ImGui::Selectable(item_lbl.c_str(), selected)) {
                                        nav.jumpToCamera(c, static_cast<int>(i));
                                    }
                                    if (selected)
                                        ImGui::SetItemDefaultFocus();
                                }
                                ImGui::EndCombo();
                            }

                            ImGui::SameLine();
                            if (lfs::slim::theme::iconButton("##NextCam", lfs::slim::theme::IconType::Next, "下一张相机 ]")) {
                                nav.stepCamera(cams, 1);
                            }
                            ImGui::SameLine();
                            if (lfs::slim::theme::iconButton("##HomeCam", lfs::slim::theme::IconType::Home, "回到全景视角 (H)")) {
                                nav.resetHome();
                            }
                        }
                        ImGui::EndChild();
                        ImGui::PopStyleVar();
                        ImGui::PopStyleColor();
                    }
                }

                // Dismissible global error toast banner (visible on both 3D Viewport and ImageCompare)
                const std::string active_err = !st.last_error.empty() ? st.last_error : banner_error;
                if (!active_err.empty()) {
                    const float err_pad_x = 12.0f * dpi_scale;
                    const float err_pad_y = 10.0f * dpi_scale;
                    const float err_w = std::min(460.0f * dpi_scale, avail.x - 24.0f * dpi_scale);
                    const float text_wrap_w = std::max(80.0f * dpi_scale, err_w - err_pad_x * 2.0f);
                    const float text_h = ImGui::CalcTextSize(active_err.c_str(), nullptr, false, text_wrap_w).y;
                    const float err_h = std::clamp(
                        text_h + ImGui::GetFrameHeight() + err_pad_y * 2.0f + ui_style.ItemSpacing.y + 4.0f * dpi_scale,
                        64.0f * dpi_scale,
                        200.0f * dpi_scale);
                    ImGui::SetCursorScreenPos(ImVec2(rect_max.x - err_w - 12.0f * dpi_scale, rect_min.y + 10.0f * dpi_scale));
                    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.32f, 0.10f, 0.10f, 0.94f));
                    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(err_pad_x, err_pad_y));
                    ImGui::BeginChild("##ErrToast", ImVec2(err_w, err_h), ImGuiChildFlags_Borders);
                    ImGui::TextWrapped("%s", active_err.c_str());
                    if (ImGui::SmallButton("关闭")) {
                        banner_error.clear();
                        session.clearError();
                    }
                    ImGui::EndChild();
                    ImGui::PopStyleVar();
                    ImGui::PopStyleColor();
                }
            }
            ImGui::End();
            ImGui::PopStyleVar(2);
            ImGui::PopStyleColor();

            // 4. Optional Collapsible Monospace Log Drawer
            if (log_drawer_open) {
                const float log_y = vp->Pos.y + vp->Size.y - status_bar_h - actual_log_h;
                ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, log_y));
                ImGui::SetNextWindowSize(ImVec2(vp->Size.x, actual_log_h));
                ImGui::PushStyleColor(ImGuiCol_WindowBg, lfs::slim::theme::colors::kBgSurface);
                ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
                ImGui::Begin("##LogDrawer", nullptr,
                             ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                 ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings);
                if (ImGui::SmallButton("清空日志"))
                    session.clearLogs();
                ImGui::SameLine();
                ImGui::TextColored(lfs::slim::theme::colors::kTextSecondary, "实时日志 (%zu 条)", session.logs().size());
                ImGui::Separator();

                ImGui::BeginChild("##LogScroll", ImVec2(-1.0f, -1.0f));
                if (fonts.mono)
                    ImGui::PushFont(fonts.mono);
                for (const auto& entry : session.logs()) {
                    ImVec4 col = lfs::slim::theme::colors::kTextSecondary;
                    if (entry.level == lfs::core::LogLevel::Error || entry.level == lfs::core::LogLevel::Critical)
                        col = lfs::slim::theme::colors::kDanger;
                    else if (entry.level == lfs::core::LogLevel::Warn)
                        col = lfs::slim::theme::colors::kWarning;
                    else if (entry.level == lfs::core::LogLevel::Info)
                        col = lfs::slim::theme::colors::kTextPrimary;
                    ImGui::TextColored(col, "%s", entry.text.c_str());
                }
                if (ImGui::GetScrollY() >= ImGui::GetScrollMaxY())
                    ImGui::SetScrollHereY(1.0f);
                if (fonts.mono)
                    ImGui::PopFont();
                ImGui::EndChild();
                ImGui::GetWindowDrawList()->AddLine(
                    ImVec2(vp->Pos.x, log_y),
                    ImVec2(vp->Pos.x + vp->Size.x, log_y),
                    hairline_col, 1.0f);
                ImGui::End();
                ImGui::PopStyleVar();
                ImGui::PopStyleColor();
            }

            // 5. Thin Bottom Status Bar
            const float status_y = vp->Pos.y + vp->Size.y - status_bar_h;
            ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, status_y));
            ImGui::SetNextWindowSize(ImVec2(vp->Size.x, status_bar_h));
            ImGui::PushStyleColor(ImGuiCol_WindowBg, lfs::slim::theme::colors::kBgElevated);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(status_bar_pad_x, status_bar_pad_y));
            ImGui::Begin("##StatusBar", nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoScrollbar |
                             ImGuiWindowFlags_NoSavedSettings);
            {
                const char* log_lbl = log_drawer_open ? "隐藏日志" : "日志输出";
                const float btn_w = lfs::slim::theme::iconTextButtonWidth(log_lbl, log_btn_h);
                const float log_btn_x = vp->Size.x - btn_w - status_bar_pad_x;
                const float text_y = status_bar_pad_y + (log_btn_h - ImGui::GetTextLineHeight()) * 0.5f;

                ImGui::SetCursorPosY(text_y);
                if (fonts.mono)
                    ImGui::PushFont(fonts.mono);
                ImGui::TextColored(lfs::slim::theme::colors::kTextSecondary,
                                   "%s  ·  UI %.0f FPS  ·  高斯点数: %lld",
                                   gpu_label.c_str(),
                                   ImGui::GetIO().Framerate,
                                   static_cast<long long>(st.splat_count));
                if (fonts.mono)
                    ImGui::PopFont();

                if (exp_st.active) {
                    ImGui::SameLine(0.0f, 18.0f * dpi_scale);
                    ImGui::SetCursorPosY(text_y);
                    const float avail_toast_w = std::max(0.0f, log_btn_x - ImGui::GetCursorPosX() - 12.0f * dpi_scale);
                    const std::string msg = std::format("{} ({:.0f}%)", exp_st.label, exp_st.progress * 100.0f);
                    const std::string clipped = truncateUtf8ToWidth(msg, avail_toast_w);
                    if (!clipped.empty()) {
                        ImGui::TextColored(lfs::slim::theme::colors::kAccent, "%s", clipped.c_str());
                    }
                } else if (!export_toast.empty()) {
                    ImGui::SameLine(0.0f, 18.0f * dpi_scale);
                    ImGui::SetCursorPosY(text_y);
                    const float avail_toast_w = std::max(0.0f, log_btn_x - ImGui::GetCursorPosX() - 12.0f * dpi_scale);
                    const std::string clipped = truncateUtf8ToWidth(export_toast, avail_toast_w);
                    if (!clipped.empty()) {
                        ImGui::TextColored(exp_st.last_error ? lfs::slim::theme::colors::kDanger
                                                             : lfs::slim::theme::colors::kSuccess,
                                           "%s", clipped.c_str());
                        if (clipped != export_toast && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
                            ImGui::SetTooltip("%s", export_toast.c_str());
                        }
                    }
                }

                ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.0f * dpi_scale, log_btn_x));
                ImGui::SetCursorPosY(status_bar_pad_y);
                if (lfs::slim::theme::iconTextButton(log_lbl, lfs::slim::theme::IconType::Terminal, ImVec2(btn_w, log_btn_h))) {
                    log_drawer_open = !log_drawer_open;
                }
            }
            ImGui::GetWindowDrawList()->AddLine(
                ImVec2(vp->Pos.x, status_y),
                ImVec2(vp->Pos.x + vp->Size.x, status_y),
                hairline_col, 1.0f);
            ImGui::End();
            ImGui::PopStyleVar(2);
            ImGui::PopStyleColor();
        });

        // Deterministic GPU/D3D11 shutdown order.
        session.shutdown();
        compare_panel.resetResources();
        viewport_tex.reset();
        renderer.shutdown();
        host.shutdown();

        lfs::core::teardown_gpu_before_exit();
        lfs::core::mark_clean_exit();
        return 0;
    }

} // namespace

int wmain(int argc, wchar_t* wide_argv[]) {
    std::vector<std::string> utf8_args;
    utf8_args.reserve(argc);
    for (int i = 0; i < argc; ++i)
        utf8_args.push_back(lfs::core::wstring_to_utf8(wide_argv[i]));

    CliOptions cli;
    std::string parse_err;
    if (!parseCli(utf8_args, cli, parse_err)) {
        std::println(stderr, "Error: {}", parse_err);
        return 1;
    }

    if (cli.show_version) {
        std::println("LichtFeld Slim {} ({})", GIT_TAGGED_VERSION, GIT_COMMIT_HASH_SHORT);
        return 0;
    }
    if (cli.show_help) {
        std::println("LichtFeld Slim {} ({})\n"
                     "Usage: LichtFeld-Slim [options] [dataset_dir | model_file | trainer.json]\n"
                     "  -d, --data-path <dir>     Load COLMAP dataset directory\n"
                     "  -c, --config <file>       Load trainer.json parameters\n"
                     "  -v, --view <file>         Open standalone .ply / .sog / .resume\n"
                     "  -o, --output-path <dir>   Override output directory\n"
                     "  -h, --help                Show help\n"
                     "      --version             Show version",
                     GIT_TAGGED_VERSION, GIT_COMMIT_HASH_SHORT);
        return 0;
    }

    const char* const loaded_core_stamp = lfs_core_abi_stamp();
    if (loaded_core_stamp == nullptr || !lfs_core_abi_matches(LFS_CORE_ABI_STAMP)) {
        std::println(stderr,
                     "Fatal: runtime ABI mismatch. Expected '{}' but loaded '{}'.",
                     LFS_CORE_ABI_STAMP,
                     loaded_core_stamp != nullptr ? loaded_core_stamp : "<null>");
        return 2;
    }

    lfs::core::install_crash_handlers();
    lfs::core::record_session_start();
    lfs::core::initialize_cuda_diagnostics();

    return lfs::core::run_with_exception_firewall([&cli] { return runGui(cli); });
}
