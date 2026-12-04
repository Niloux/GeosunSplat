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
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <print>
#include <string>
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
        float sidebar_width = 330.0f;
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
        bool prev_export_active = false;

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
            }
            prev_export_active = exp_st.active;
            const ImGuiViewport* vp = ImGui::GetMainViewport();

            const float top_bar_h = 44.0f * dpi_scale;
            const float status_bar_h = 26.0f * dpi_scale;
            const float actual_log_h = log_drawer_open ? (log_drawer_height * dpi_scale) : 0.0f;
            const float body_y = vp->Pos.y + top_bar_h;
            const float body_h = std::max(100.0f, vp->Size.y - top_bar_h - status_bar_h - actual_log_h);

            // 1. Top Header Bar
            ImGui::SetNextWindowPos(vp->Pos);
            ImGui::SetNextWindowSize(ImVec2(vp->Size.x, top_bar_h));
            ImGui::PushStyleColor(ImGuiCol_WindowBg, lfs::slim::theme::colors::kBgSurface);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f, 7.0f));
            ImGui::Begin("##TopBar", nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoScrollbar |
                             ImGuiWindowFlags_NoSavedSettings);
            {
                if (lfs::slim::theme::iconButton("##ToggleSidebar", lfs::slim::theme::IconType::SidebarLeft,
                                                 "展开/收起侧边栏", sidebar_open)) {
                    sidebar_open = !sidebar_open;
                }
                ImGui::SameLine();
                if (fonts.ui_semibold)
                    ImGui::PushFont(fonts.ui_semibold);
                ImGui::AlignTextToFramePadding();
                ImGui::Text("LichtFeld Slim");
                if (fonts.ui_semibold)
                    ImGui::PopFont();
                ImGui::SameLine();
                ImGui::TextColored(lfs::slim::theme::colors::kTextSecondary, "  |  %s", session.sourceTitle().c_str());

                // Center [3D 视口 | 图像对比] toggle
                const float toggle_est_w = 210.0f * dpi_scale;
                ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 12.0f, (vp->Size.x - toggle_est_w) * 0.5f));
                lfs::slim::theme::segmentedToggle2("##MainTab", "3D 视口", "图像对比", &main_tab);

                // Right action buttons
                const float right_group_w = 372.0f * dpi_scale;
                ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 12.0f, vp->Size.x - right_group_w));
                if (ImGui::Button("打开数据集")) {
                    handleOpenDataset(lfs::slim::D3D11Host::pickFolder(host.hwnd(), L"选择 COLMAP 数据集目录"));
                    compare_panel.resetResources();
                }
                ImGui::SameLine();
                if (ImGui::Button("加载配置")) {
                    handleOpenConfig(lfs::slim::D3D11Host::pickOpenFile(
                        host.hwnd(), L"加载 trainer.json", L"JSON 配置文件 (*.json)", L"*.json"));
                }
                ImGui::SameLine();
                if (ImGui::Button("打开模型")) {
                    handleOpenFile(lfs::slim::D3D11Host::pickOpenFile(
                        host.hwnd(), L"打开 PLY / SOG / Checkpoint",
                        L"3DGS / PointCloud / Checkpoint", L"*.ply;*.sog;*.spz;*.resume"));
                    compare_panel.resetResources();
                }
                ImGui::SameLine();
                if (ImGui::Button("导出 ▾")) {
                    ImGui::OpenPopup("##ExportPopup");
                }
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
                            if (session.saveCheckpoint(dst, err))
                                export_toast = "已保存 Checkpoint: " + lfs::core::path_to_utf8(dst);
                            else
                                banner_error = err;
                        }
                    }
                    ImGui::Separator();
                    if (ImGui::MenuItem("保存当前截图 (.png)", nullptr, false, can_shot)) {
                        if (auto dst = lfs::slim::D3D11Host::pickSaveFile(
                                host.hwnd(), L"保存当前视口截图", L"PNG 图像 (*.png)", L"*.png", L"png", L"screenshot.png");
                            !dst.empty()) {
                            std::string err;
                            if (session.saveScreenshotPng(*shot_tex, dst, err))
                                export_toast = "已保存截图: " + lfs::core::path_to_utf8(dst);
                            else
                                banner_error = err;
                        }
                    }
                    ImGui::EndPopup();
                }
            }
            ImGui::End();
            ImGui::PopStyleVar();
            ImGui::PopStyleColor();

            // 2. Left Collapsible Resizable Sidebar
            float cur_sidebar_w = 0.0f;
            if (sidebar_open) {
                cur_sidebar_w = std::clamp(sidebar_width * dpi_scale, 260.0f * dpi_scale, 460.0f * dpi_scale);
                ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, body_y));
                ImGui::SetNextWindowSize(ImVec2(cur_sidebar_w, body_h));
                ImGui::PushStyleColor(ImGuiCol_WindowBg, lfs::slim::theme::colors::kBgSurface);
                ImGui::Begin("##Sidebar", nullptr,
                             ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                 ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings |
                                 ImGuiWindowFlags_NoScrollbar);

                const float train_card_h = 255.0f * dpi_scale;
                const float scroll_h = std::max(120.0f, ImGui::GetContentRegionAvail().y - train_card_h - 8.0f);

                ImGui::BeginChild("##SidebarScroll", ImVec2(-1.0f, scroll_h), ImGuiChildFlags_None);
                {
                    auto& ds = session.params().dataset;

                    lfs::slim::theme::sectionLabel("数据集与输出");
                    ImGui::TextColored(lfs::slim::theme::colors::kTextSecondary, "输入:");
                    ImGui::SameLine();
                    ImGui::TextWrapped("%s", ds.data_path.empty() ? "未选择 (支持直接拖拽目录)" : lfs::core::path_to_utf8(ds.data_path).c_str());

                    std::string out_buf = lfs::core::path_to_utf8(ds.output_path);
                    out_buf.resize(512, '\0');
                    ImGui::SetNextItemWidth(-60.0f * dpi_scale);
                    if (ImGui::InputText("##OutputDir", out_buf.data(), out_buf.size())) {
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
                                if (!session.saveConfigJson(dst, err))
                                    banner_error = err;
                                else
                                    export_toast = "已保存配置: " + lfs::core::path_to_utf8(dst);
                            }
                        },
                        params_nav_dirty);
                    if (params_nav_dirty)
                        nav.markDirty();
                }
                ImGui::EndChild();

                // Pinned bottom training control + live Loss chart card
                ImGui::PushStyleColor(ImGuiCol_ChildBg, lfs::slim::theme::colors::kBgElevated);
                ImGui::BeginChild("##TrainingCard", ImVec2(-1.0f, -1.0f), ImGuiChildFlags_Borders);
                {
                    lfs::slim::theme::statusBadge(stateLabel(st.state), stateColor(st.state));
                    const float progress = (st.total_iterations > 0)
                                               ? std::clamp(static_cast<float>(st.iteration) / static_cast<float>(st.total_iterations), 0.0f, 1.0f)
                                               : 0.0f;
                    const std::string prog_text = std::format("{} / {}", st.iteration, st.total_iterations);
                    ImGui::ProgressBar(progress, ImVec2(-1.0f, 16.0f * dpi_scale), prog_text.c_str());

                    const bool running = (st.state == lfs::slim::SessionState::Training);
                    const bool paused = (st.state == lfs::slim::SessionState::Paused);
                    const float avail_w = ImGui::GetContentRegionAvail().x;
                    const float stop_w = 58.0f * dpi_scale;
                    const float rst_w = 58.0f * dpi_scale;
                    const float primary_w = std::max(60.0f, avail_w - stop_w - rst_w - ImGui::GetStyle().ItemSpacing.x * 2.0f);

                    ImGui::PushStyleColor(ImGuiCol_Button, running ? lfs::slim::theme::colors::kBgInteractive : lfs::slim::theme::colors::kAccent);
                    const char* primary_lbl = running ? "暂停" : (paused ? "继续训练" : "开始训练");
                    if (ImGui::Button(primary_lbl, ImVec2(primary_w, 0.0f))) {
                        if (running || paused) {
                            session.pauseTraining();
                        } else {
                            std::string err;
                            if (!session.startTraining(render_settings, err))
                                banner_error = err;
                        }
                    }
                    ImGui::PopStyleColor();

                    ImGui::SameLine();
                    ImGui::BeginDisabled(!running && !paused);
                    if (ImGui::Button("停止", ImVec2(stop_w, 0.0f))) {
                        session.stopTraining();
                    }
                    ImGui::EndDisabled();

                    ImGui::SameLine();
                    if (ImGui::Button("重置", ImVec2(rst_w, 0.0f))) {
                        std::string err;
                        if (!session.resetTraining(nav, render_settings, err))
                            banner_error = err;
                    }

                    if (fonts.mono)
                        ImGui::PushFont(fonts.mono);
                    ImGui::Text("Loss: %.5f   Splats: %lld   %s",
                                st.loss,
                                static_cast<long long>(st.splat_count),
                                formatDuration(st.elapsed_seconds).c_str());
                    if (st.last_eval.has_value()) {
                        ImGui::TextColored(lfs::slim::theme::colors::kInfo,
                                           "Eval PSNR: %.2f dB   SSIM: %.4f",
                                           st.last_eval->psnr, st.last_eval->ssim);
                    }
                    if (fonts.mono)
                        ImGui::PopFont();

                    const auto& iters = session.lossIters();
                    const auto& vals = session.lossValues();
                    if (ImPlot::BeginPlot("##LossPlot", ImVec2(-1.0f, -1.0f),
                                          ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect)) {
                        ImPlot::SetupAxes(nullptr, nullptr,
                                          ImPlotAxisFlags_AutoFit | ImPlotAxisFlags_NoTickLabels,
                                          ImPlotAxisFlags_AutoFit);
                        if (!iters.empty()) {
                            ImPlotSpec spec;
                            spec.LineColor = lfs::slim::theme::colors::kAccent;
                            spec.LineWeight = 1.8f;
                            ImPlot::PlotLine("Loss", iters.data(), vals.data(), static_cast<int>(iters.size()), spec);
                        }
                        ImPlot::EndPlot();
                    }
                }
                ImGui::EndChild();
                ImGui::PopStyleColor();

                ImGui::End();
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
                    sidebar_width = std::clamp(sidebar_width + ImGui::GetIO().MouseDelta.x / dpi_scale, 260.0f, 460.0f);
                ImGui::End();
                ImGui::PopStyleVar();
            }

            // 3. Center Viewport / ImageCompare Area
            const float center_x = vp->Pos.x + cur_sidebar_w;
            const float center_w = std::max(100.0f, vp->Size.x - cur_sidebar_w);
            ImGui::SetNextWindowPos(ImVec2(center_x, body_y));
            ImGui::SetNextWindowSize(ImVec2(center_w, body_h));
            ImGui::PushStyleColor(ImGuiCol_WindowBg, lfs::slim::theme::colors::kBgCanvas);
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
                    const bool vp_focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);

                    nav.handleInput(vp_hovered, vp_focused, avail, dt);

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
                        const char* hint = "拖放 COLMAP 数据集目录或 PLY / SOG / Checkpoint 到窗口，或点击右上角“打开数据集”";
                        const ImVec2 tsz = ImGui::CalcTextSize(hint);
                        ImGui::SetCursorScreenPos(ImVec2(
                            rect_min.x + (avail.x - tsz.x) * 0.5f,
                            rect_min.y + (avail.y - tsz.y) * 0.5f));
                        ImGui::TextColored(lfs::slim::theme::colors::kTextSecondary, "%s", hint);
                    } else {
                        // Top-left compact viewport HUD
                        ImGui::SetCursorScreenPos(ImVec2(rect_min.x + 12.0f, rect_min.y + 10.0f));
                        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.08f, 0.09f, 0.11f, 0.78f));
                        ImGui::BeginChild("##VpHud", ImVec2(235.0f * dpi_scale, 28.0f * dpi_scale),
                                          ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);
                        if (fonts.mono)
                            ImGui::PushFont(fonts.mono);
                        ImGui::Text("%dx%d  %.1fms  %s",
                                    last_render_w, last_render_h, last_render_ms,
                                    scale < 0.99f ? "Preview" : "Full");
                        if (fonts.mono)
                            ImGui::PopFont();
                        ImGui::EndChild();
                        ImGui::PopStyleColor();
                    }

                    // Bottom floating Spirula-style Camera Jump Bar
                    if (!session.cameras().empty()) {
                        const auto& cams = session.cameras();
                        const int active_idx = nav.lockedCameraIndex();
                        const float bar_w = std::min(430.0f * dpi_scale, avail.x - 24.0f);
                        const float bar_h = 38.0f * dpi_scale;
                        const ImVec2 bar_pos(
                            rect_min.x + (avail.x - bar_w) * 0.5f,
                            rect_max.y - bar_h - 14.0f * dpi_scale);

                        ImGui::SetCursorScreenPos(bar_pos);
                        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.11f, 0.12f, 0.15f, 0.92f));
                        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 8.0f);
                        ImGui::BeginChild("##CameraJumpBar", ImVec2(bar_w, bar_h),
                                          ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);
                        {
                            ImGui::SetCursorPos(ImVec2(8.0f, 5.0f));
                            if (lfs::slim::theme::iconButton("##PrevCam", lfs::slim::theme::IconType::Prev, "上一张相机 [")) {
                                nav.stepCamera(cams, -1);
                            }
                            ImGui::SameLine();

                            const std::string preview = (active_idx >= 0 && active_idx < static_cast<int>(cams.size()))
                                                            ? std::format("#{} {} {}", active_idx, cams[active_idx].is_val ? "[Val]" : "", cams[active_idx].name)
                                                            : std::format("自由视角 (共 {} 个相机)", cams.size());
                            ImGui::SetNextItemWidth(bar_w - 118.0f * dpi_scale);
                            if (ImGui::BeginCombo("##CamSelect", preview.c_str(), ImGuiComboFlags_HeightLarge)) {
                                ImGui::SetNextItemWidth(-1.0f);
                                ImGui::InputTextWithHint("##CamFilter", "搜索相机名称...", cam_filter, sizeof(cam_filter));
                                for (size_t i = 0; i < cams.size(); ++i) {
                                    const auto& c = cams[i];
                                    if (cam_filter[0] != '\0' && c.name.find(cam_filter) == std::string::npos)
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

                    // Dismissible error toast banner (top-right inside viewport)
                    const std::string active_err = !st.last_error.empty() ? st.last_error : banner_error;
                    if (!active_err.empty()) {
                        const float err_w = std::min(460.0f * dpi_scale, avail.x - 24.0f);
                        ImGui::SetCursorScreenPos(ImVec2(rect_max.x - err_w - 12.0f, rect_min.y + 10.0f));
                        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.32f, 0.10f, 0.10f, 0.92f));
                        ImGui::BeginChild("##ErrToast", ImVec2(err_w, 54.0f * dpi_scale), ImGuiChildFlags_Borders);
                        ImGui::TextWrapped("%s", active_err.c_str());
                        if (ImGui::SmallButton("关闭")) {
                            banner_error.clear();
                        }
                        ImGui::EndChild();
                        ImGui::PopStyleColor();
                    }
                }
            }
            ImGui::End();
            ImGui::PopStyleVar();
            ImGui::PopStyleColor();

            // 4. Optional Collapsible Monospace Log Drawer
            if (log_drawer_open) {
                ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, vp->Pos.y + vp->Size.y - status_bar_h - actual_log_h));
                ImGui::SetNextWindowSize(ImVec2(vp->Size.x, actual_log_h));
                ImGui::PushStyleColor(ImGuiCol_WindowBg, lfs::slim::theme::colors::kBgSurface);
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
                ImGui::End();
                ImGui::PopStyleColor();
            }

            // 5. Thin Bottom Status Bar (26px)
            ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, vp->Pos.y + vp->Size.y - status_bar_h));
            ImGui::SetNextWindowSize(ImVec2(vp->Size.x, status_bar_h));
            ImGui::PushStyleColor(ImGuiCol_WindowBg, lfs::slim::theme::colors::kBgElevated);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 3.0f));
            ImGui::Begin("##StatusBar", nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoScrollbar |
                             ImGuiWindowFlags_NoSavedSettings);
            {
                if (fonts.mono)
                    ImGui::PushFont(fonts.mono);
                ImGui::TextColored(lfs::slim::theme::colors::kTextSecondary,
                                   "%s   |   UI %.0f FPS   |   高斯点数: %lld",
                                   gpu_label.c_str(),
                                   ImGui::GetIO().Framerate,
                                   static_cast<long long>(st.splat_count));
                if (fonts.mono)
                    ImGui::PopFont();

                if (exp_st.active) {
                    ImGui::SameLine(0.0f, 18.0f);
                    ImGui::TextColored(lfs::slim::theme::colors::kAccent,
                                       "%s (%.0f%%)", exp_st.label.c_str(), exp_st.progress * 100.0f);
                } else if (!export_toast.empty()) {
                    ImGui::SameLine(0.0f, 18.0f);
                    ImGui::TextColored(exp_st.last_error ? lfs::slim::theme::colors::kDanger
                                                         : lfs::slim::theme::colors::kSuccess,
                                       "%s", export_toast.c_str());
                }

                const float btn_w = 82.0f * dpi_scale;
                ImGui::SameLine(vp->Size.x - btn_w - 12.0f);
                if (ImGui::SmallButton(log_drawer_open ? "隐藏日志" : "日志输出")) {
                    log_drawer_open = !log_drawer_open;
                }
            }
            ImGui::End();
            ImGui::PopStyleVar();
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
