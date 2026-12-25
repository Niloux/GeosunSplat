/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "partition_flow.hpp"

#include "app_context.hpp"

#include "core/cuda_device.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#include <imgui.h>

#include <algorithm>
#include <format>
#include <system_error>
#include <utility>

namespace lfs::gui {

    namespace {
        constexpr const char* kMethods[] = {"viewgraph", "graph", "voronoi"};
        constexpr const char* kSources[] = {"auto", "tracks", "projection", "proximity"};

        int index_of(const char* const* values, const int count, const std::string& value) {
            for (int i = 0; i < count; ++i) {
                if (value == values[i]) {
                    return i;
                }
            }
            return 0;
        }
    } // namespace

    PartitionFlow::~PartitionFlow() {
        joinWorker();
    }

    bool PartitionFlow::active() const noexcept {
        return phase_ == Phase::Preparing || phase_ == Phase::Training ||
               phase_ == Phase::Exporting || phase_ == Phase::Merging;
    }

    void PartitionFlow::joinWorker() {
        if (worker_.joinable()) {
            worker_.request_stop();
            worker_.join();
        }
        worker_done_.store(false);
    }

    void PartitionFlow::fail(std::string message) {
        error_message_ = std::move(message);
        status_message_ = error_message_;
        phase_ = Phase::Failed;
    }

    void PartitionFlow::abort(GuiAppContext& ctx, std::string message) {
        joinWorker();
        ctx.session.stopTraining();
        if (!base_params_.dataset.data_path.empty()) {
            ctx.session.params() = base_params_;
        }
        fail(std::move(message));
    }

    void PartitionFlow::start(GuiAppContext& ctx) {
        error_message_.clear();
        mesh_path_.clear();
        mesh_error_.clear();
        sog_path_.clear();
        sog_error_.clear();
        if (active()) {
            return;
        }
        if (ctx.session.stats().state == lfs::app::SessionState::Training ||
            ctx.session.stats().state == lfs::app::SessionState::Paused ||
            ctx.session.isLoading()) {
            fail("当前有训练或加载正在进行");
            return;
        }
        base_params_ = ctx.session.params();
        if (base_params_.dataset.data_path.empty()) {
            fail("请先打开数据集目录");
            return;
        }

        joinWorker();
        phase_ = Phase::Preparing;
        status_message_ = "正在分区并准备分块数据集...";
        const auto base = base_params_;
        const auto settings = settings_;
        worker_kind_ = WorkerKind::Prepare;
        worker_done_.store(false);
        worker_ = std::jthread([this, base, settings](std::stop_token) {
            static_cast<void>(lfs::core::bind_active_cuda_device());
            std::string error;
            const bool ok = run_.prepare(base, settings, error);
            worker_error_ = std::move(error);
            worker_ok_.store(ok);
            worker_done_.store(true);
        });
    }

    void PartitionFlow::cancel(GuiAppContext& ctx) {
        abort(ctx, "分块训练已停止");
    }

    void PartitionFlow::startPart(GuiAppContext& ctx, const std::size_t index) {
        part_index_ = index;
        const auto& part = run_.parts()[index];
        // Start every part from the untouched user parameters so the previous
        // part's scaled iteration count does not leak into this one.
        ctx.session.params() = base_params_;
        run_.applyPartParameters(ctx.session.params(), part);

        std::string error;
        if (!ctx.session.startTraining(error)) {
            abort(ctx, std::format("第 {} 块训练启动失败: {}", index + 1, error));
            return;
        }

        // A new part dataset replaces the cameras and seed cloud; refresh the
        // viewport exactly like a normal dataset load.
        ctx.viewport_bridge.syncFromSession(ctx.session);
        ctx.viewport_bridge.syncRenderSettingsFromParams(ctx.session.params(), ctx.render_settings);
        ctx.viewport_bridge.frameLoadedContent(ctx.session, ctx.nav, ctx.render_settings);
        ctx.compare_panel.resetResources();

        phase_ = Phase::Training;
        status_message_ = std::format("正在训练第 {}/{} 块（{} 帧，{} 迭代，{} 种子点，预算 {}）",
                                      index + 1, run_.parts().size(), part.frame_count,
                                      part.iterations, part.seed_points, part.max_cap);
    }

    void PartitionFlow::startMerge(GuiAppContext& ctx) {
        (void)ctx;
        std::filesystem::path output = base_params_.dataset.output_path;
        if (output.empty()) {
            output = lfs::core::param::default_dataset_output_path(base_params_.dataset.data_path);
        }
        const std::string stem = base_params_.dataset.output_name.empty()
                                     ? "splat_" + std::to_string(base_params_.optimization.iterations)
                                     : base_params_.dataset.output_stem();
        merged_path_ = output / (stem + ".ply");
        parts_out_dir_ = output / "parts";

        phase_ = Phase::Merging;
        status_message_ = "正在合并各块模型...";
        const auto merged = merged_path_;
        const auto parts_out = parts_out_dir_;
        const bool export_parts = settings_.export_parts;
        const bool keep_work = settings_.keep_work;
        const bool mesh_after_merge = settings_.mesh_after_merge;
        const bool mesh_osgb = settings_.mesh_osgb;
        joinWorker();
        worker_kind_ = WorkerKind::Merge;
        worker_done_.store(false);
        worker_ = std::jthread([this, merged, parts_out, export_parts, keep_work, mesh_after_merge,
                                mesh_osgb](std::stop_token) {
            static_cast<void>(lfs::core::bind_active_cuda_device());
            std::string error;
            const bool ok =
                run_.merge(merged, parts_out, error, export_parts, export_parts);
            // 只留合并后的模型：默认删掉 parts/outs 等中间数据。
            if (ok && !keep_work) {
                run_.releaseScratchLock();
                std::error_code ec;
                lfs::core::native_fs::remove_all(run_.workDir(), ec);
            }
            // 合并成功后，需要的话接着用同一份数据集相机位出 mesh / OSGB。
            if (ok && mesh_after_merge) {
                const auto mesh_ply = merged.parent_path() / "mesh.ply";
                const auto osgb = mesh_osgb ? merged.parent_path() / "osgb"
                                            : std::filesystem::path{};
                std::string mesh_error;
                if (lfs::app::extract_mesh_from_merged(base_params_, merged, mesh_ply, osgb,
                                                       lfs::core::SplatMeshSettings{}, mesh_error))
                    mesh_path_ = mesh_ply;
                else
                    mesh_error_ = std::move(mesh_error);
            }
            // 导出格式选了 SOG 时，合并后额外写一份 SOG（PLY 仍保留用于查看）。
            if (ok) {
                const auto& formats = base_params_.export_formats;
                if (std::find(formats.begin(), formats.end(),
                              lfs::core::param::OutputFormat::SOG) != formats.end()) {
                    const auto sog = merged.parent_path() / (merged.stem().string() + ".sog");
                    std::string sog_error;
                    if (lfs::app::export_sog_from_merged(base_params_, merged, sog, sog_error))
                        sog_path_ = sog;
                    else
                        sog_error_ = std::move(sog_error);
                }
            }
            worker_error_ = std::move(error);
            worker_ok_.store(ok);
            worker_done_.store(true);
        });
    }

    void PartitionFlow::tick(GuiAppContext& ctx) {
        if (worker_.joinable() && worker_done_.load()) {
            worker_.join();
            const bool ok = worker_ok_.load();
            const auto kind = worker_kind_;
            if (!ok) {
                abort(ctx, worker_error_.empty() ? std::string("分块任务失败") : worker_error_);
                return;
            }
            if (kind == WorkerKind::Prepare) {
                part_index_ = 0;
                startPart(ctx, 0);
            } else {
                phase_ = Phase::Done;
                status_message_ = "分块训练完成: " + lfs::core::path_to_utf8(merged_path_);
                std::string error;
                ctx.session.params() = base_params_;
                if (ctx.session.loadStandaloneFile(merged_path_, error)) {
                    ctx.viewport_bridge.syncFromSession(ctx.session);
                    ctx.viewport_bridge.syncRenderSettingsFromParams(ctx.session.params(),
                                                                     ctx.render_settings);
                    ctx.viewport_bridge.frameLoadedContent(ctx.session, ctx.nav, ctx.render_settings);
                    ctx.compare_panel.resetResources();
                    ctx.showToast("分块训练完成，已加载合并模型", ImGui::GetTime(),
                                  ToastLevel::Success);
                } else {
                    ctx.showToast("合并完成但加载失败: " + error, ImGui::GetTime(),
                                  ToastLevel::Error);
                }
                if (!mesh_path_.empty()) {
                    ctx.showToast("Mesh 已输出: " + lfs::core::path_to_utf8(mesh_path_),
                                  ImGui::GetTime(), ToastLevel::Success);
                } else if (!mesh_error_.empty()) {
                    ctx.showToast("Mesh 生成失败: " + mesh_error_, ImGui::GetTime(),
                                  ToastLevel::Warning);
                }
                if (!sog_path_.empty()) {
                    ctx.showToast("SOG 已输出: " + lfs::core::path_to_utf8(sog_path_),
                                  ImGui::GetTime(), ToastLevel::Success);
                } else if (!sog_error_.empty()) {
                    ctx.showToast("SOG 导出失败: " + sog_error_, ImGui::GetTime(),
                                  ToastLevel::Warning);
                }
            }
            return;
        }

        if (phase_ == Phase::Training) {
            const auto state = ctx.session.stats().state;
            if (state == lfs::app::SessionState::Completed) {
                const auto& part = run_.parts()[part_index_];
                std::string error;
                if (!ctx.session.startExportPly(part.ply, error)) {
                    abort(ctx, std::format("第 {} 块导出失败: {}", part_index_ + 1, error));
                    return;
                }
                phase_ = Phase::Exporting;
                status_message_ = std::format("正在导出第 {}/{} 块...", part_index_ + 1,
                                              run_.parts().size());
            } else if (state == lfs::app::SessionState::Failed) {
                abort(ctx, std::format("第 {} 块训练失败: {}", part_index_ + 1,
                                       ctx.session.stats().last_error));
            } else if (state == lfs::app::SessionState::Stopped) {
                abort(ctx, "分块训练已停止");
            }
        } else if (phase_ == Phase::Exporting) {
            const auto export_status = ctx.session.exportStatus();
            if (export_status.active) {
                return;
            }
            if (export_status.last_error) {
                abort(ctx, std::format("第 {} 块导出失败: {}", part_index_ + 1,
                                       export_status.last_message));
                return;
            }
            ++part_index_;
            if (part_index_ < run_.parts().size()) {
                startPart(ctx, part_index_);
            } else {
                startMerge(ctx);
            }
        }
    }

    void PartitionFlow::drawModal(GuiAppContext& ctx) {
        if (!open_) {
            return;
        }
        const float scale = std::max(1.0f, ctx.dpi_scale);
        ImGui::SetNextWindowSize(ImVec2(560.0f * scale, 520.0f * scale), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("分块训练", &open_, ImGuiWindowFlags_NoCollapse)) {
            ImGui::End();
            return;
        }

        const bool running = active();
        ImGui::TextWrapped("把当前 COLMAP 数据集按相机分区，逐块训练后合并。所有块保持同一世界坐标，"
                           "相机模型、mask 与深度/法线 sidecar 不变。");
        ImGui::TextWrapped("相机数超过 %d 时，命令行训练会自动改走分块；GUI 不会自动切换，"
                           "需要分块时从这里手动开始。",
                           lfs::app::kAutoPartitionCameraThreshold);
        ImGui::Separator();

        ImGui::BeginDisabled(running);
        ImGui::InputInt("分块数量（0=按每块图像数）", &settings_.parts);
        settings_.parts = std::max(0, settings_.parts);
        ImGui::InputInt("每块最大图像数", &settings_.max_images);
        settings_.max_images = std::max(1, settings_.max_images);
        ImGui::InputInt("每块最小图像数", &settings_.min_images);
        settings_.min_images = std::clamp(settings_.min_images, 1, settings_.max_images);
        ImGui::TextWrapped("每块迭代次数 = max(50 × 本块图像数, 总迭代 × 本块图像占比)，"
                           "即 600 张=30000、300 张=15000；不足最小图像数的块会并入最近的相邻块。");
        ImGui::TextWrapped("“每块最大图像数”是本块核心相机的硬上限，超出会继续二分；"
                           "ring 借用相机不计入上限，所以每块文件夹里的照片数可能略多一些。");
        ImGui::SliderFloat("区域外近处保留比例", &settings_.outside_near_fraction, 0.0f, 1.0f,
                           "%.2f");
        ImGui::SliderFloat("区域外远处保留比例", &settings_.outside_far_fraction, 0.0f, 1.0f,
                           "%.2f");
        ImGui::TextWrapped("本块区域内的 LAS 点全部保留，区域外按到本块区域的距离由近到远渐变"
                           "抽稀：近处多、远处少，整场范围仍然保留。");
        ImGui::SliderFloat("高斯预算倍率", &settings_.budget_scale, 1.0f, 6.0f, "%.2f");
        int method = index_of(kMethods, 3, settings_.method);
        if (ImGui::Combo("分区方法", &method, kMethods, 3)) {
            settings_.method = kMethods[method];
        }
        int source = index_of(kSources, 4, settings_.source);
        if (ImGui::Combo("可见性来源", &source, kSources, 4)) {
            settings_.source = kSources[source];
        }
        ImGui::Checkbox("复制图像（默认硬链接）", &settings_.copy_images);
        ImGui::Checkbox("写入区域 mask", &settings_.region_masks);
        ImGui::Checkbox("保留每块独立模型", &settings_.export_parts);
        ImGui::Checkbox("保留中间数据（临时目录）", &settings_.keep_work);
        ImGui::Checkbox("合并后生成 Mesh", &settings_.mesh_after_merge);
        ImGui::SameLine();
        ImGui::BeginDisabled(!settings_.mesh_after_merge);
        ImGui::Checkbox("同时烘焙 OSGB", &settings_.mesh_osgb);
        ImGui::EndDisabled();
        ImGui::TextWrapped("默认只留合并后的模型：中间数据放在数据集目录下的临时目录里，"
                           "训练完或失败都会删掉，异常中断的残留会在下次开始时清理。");
        ImGui::EndDisabled();

        ImGui::Spacing();
        if (!running) {
            if (ImGui::Button("开始分块训练", ImVec2(160.0f * scale, 0.0f))) {
                start(ctx);
            }
        } else if (ImGui::Button("停止", ImVec2(120.0f * scale, 0.0f))) {
            cancel(ctx);
        }

        if (!status_message_.empty()) {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.75f, 0.78f, 0.82f, 1.0f), "%s", status_message_.c_str());
        }
        if (!error_message_.empty()) {
            ImGui::TextColored(ImVec4(1.0f, 0.42f, 0.42f, 1.0f), "%s", error_message_.c_str());
        }

        ImGui::Separator();
        if (phase_ == Phase::Preparing || phase_ == Phase::Merging) {
            ImGui::TextDisabled(phase_ == Phase::Preparing ? "正在准备分块数据集..."
                                                           : "正在合并各块模型...");
        } else if (run_.parts().empty()) {
            ImGui::TextDisabled("尚未准备分块。");
        } else {
            ImGui::Text("分块列表 (%zu)", run_.parts().size());
            if (ImGui::BeginChild("##PartitionParts", ImVec2(0.0f, 0.0f), ImGuiChildFlags_Borders)) {
                for (const auto& part : run_.parts()) {
                    ImGui::PushID(part.index);
                    const bool current = running && part.index == static_cast<int>(part_index_);
                    ImGui::Text("part_%03d  %d 帧  %d 迭代  %lld 种子点  预算 %d", part.index,
                                part.frame_count, part.iterations,
                                static_cast<long long>(part.seed_points), part.max_cap);
                    std::error_code ec;
                    if (!running && phase_ != Phase::Preparing &&
                        lfs::core::native_fs::is_regular_file(part.ply, ec)) {
                        ImGui::SameLine();
                        if (ImGui::SmallButton("查看")) {
                            std::string error;
                            if (ctx.session.loadStandaloneFile(part.ply, error)) {
                                ctx.viewport_bridge.syncFromSession(ctx.session);
                                ctx.viewport_bridge.syncRenderSettingsFromParams(
                                    ctx.session.params(), ctx.render_settings);
                                ctx.viewport_bridge.frameLoadedContent(
                                    ctx.session, ctx.nav, ctx.render_settings);
                                ctx.compare_panel.resetResources();
                                ctx.showToast("已加载 " +
                                                  lfs::core::path_to_utf8(part.ply.filename()),
                                              ImGui::GetTime(), ToastLevel::Info);
                            } else {
                                ctx.showToast("加载失败: " + error, ImGui::GetTime(),
                                              ToastLevel::Error);
                            }
                        }
                    }
                    if (current) {
                        ImGui::SameLine();
                        ImGui::TextColored(ImVec4(0.45f, 0.80f, 1.0f, 1.0f), "训练中");
                    }
                    ImGui::PopID();
                }
            }
            ImGui::EndChild();
        }
        ImGui::End();
    }

} // namespace lfs::gui
