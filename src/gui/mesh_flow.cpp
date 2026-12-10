/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh_flow.hpp"

#include "app_context.hpp"
#include "theme.hpp"

#include "core/cuda_device.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "training/dataset.hpp"
#include "training/splat_mesh.hpp"
#include "training/trainer.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstdio>
#include <format>
#include <stdexcept>
#include <system_error>

namespace lfs::gui {

    namespace {
        constexpr const char* kDefaultMeshName = "mesh.ply";
    } // namespace

    MeshFlow::MeshFlow() = default;

    MeshFlow::~MeshFlow() {
        cancel();
        joinWorker();
    }

    void MeshFlow::joinWorker() {
        if (worker_.joinable())
            worker_.join();
    }

    void MeshFlow::cancel() {
        if (worker_.joinable())
            worker_.request_stop();
    }

    void MeshFlow::start(GuiAppContext& ctx) {
        if (active_.load())
            return;

        auto* trainer = ctx.session.trainerPtr();
        if (trainer == nullptr || !ctx.session.hasSplats()) {
            ctx.showToast("先训练或加载一个带数据集相机位的模型", ImGui::GetTime(), ToastLevel::Warning);
            return;
        }
        auto& model = trainer->get_strategy_mutable().get_model();
        if (model.size() == 0) {
            ctx.showToast("当前模型没有高斯点", ImGui::GetTime(), ToastLevel::Warning);
            return;
        }

        std::vector<lfs::core::Camera*> cameras;
        if (const auto& dataset = trainer->train_dataset()) {
            cameras.reserve(dataset->size());
            for (size_t i = 0; i < dataset->size(); ++i)
                cameras.push_back(dataset->get_camera(i));
        }
        if (cameras.empty()) {
            ctx.showToast("没有可用的相机位姿，Mesh 需要训练数据集", ImGui::GetTime(), ToastLevel::Warning);
            return;
        }

        if (output_path_.empty()) {
            ctx.showToast("先选择输出 PLY 路径", ImGui::GetTime(), ToastLevel::Warning);
            return;
        }
        if (settings_.bake_texture && osgb_path_.empty()) {
            ctx.showToast("先选择 OSGB 输出目录，或关闭纹理烘焙", ImGui::GetTime(), ToastLevel::Warning);
            return;
        }

        auto* ppisp = trainer->hasPPISP() ? trainer->getPPISP() : nullptr;
        const auto settings = settings_;
        const auto output = lfs::core::utf8_to_path(output_path_);
        const auto osgb = lfs::core::utf8_to_path(osgb_path_);

        done_.store(false);
        ok_.store(false);
        progress_.store(0.0f);
        {
            std::scoped_lock lock(status_mutex_);
            status_ = "准备中…";
            error_.clear();
        }
        active_.store(true);

        worker_ = std::jthread([this, &model, cameras = std::move(cameras), ppisp, settings, output, osgb](
                                   const std::stop_token stop) {
            // A fresh thread has no CUDA context current; without this every runtime call,
            // including the tensor pool's exit cleanup, fails with cudaErrorInitializationError.
            static_cast<void>(lfs::core::bind_active_cuda_device());
            try {
                const lfs::core::ProgressCallback progress =
                    [this, &stop](const float value, const std::string& stage) {
                        progress_.store(std::clamp(value, 0.0f, 1.0f));
                        {
                            std::scoped_lock lock(status_mutex_);
                            status_ = stage;
                        }
                        return !stop.stop_requested();
                    };
                auto mesh = lfs::training::extract_splat_mesh(
                    model, cameras, settings, stop, progress, ppisp, output.parent_path());
                if (stop.stop_requested())
                    throw std::runtime_error("已取消");
                std::error_code ec;
                if (!output.parent_path().empty())
                    lfs::core::native_fs::create_directories(output.parent_path(), ec);
                lfs::training::write_splat_mesh_ply(mesh, output);
                if (settings.bake_texture && mesh.tiled)
                    lfs::training::write_splat_mesh_osgb(*mesh.tiled, osgb, progress, stop);
                {
                    std::scoped_lock lock(status_mutex_);
                    status_ = std::format("完成：{} 顶点，{} 面{}", mesh.vertices.size(), mesh.faces.size(),
                                          settings.bake_texture ? "，已输出 OSGB" : "");
                }
                ok_.store(true);
            } catch (const std::exception& e) {
                {
                    std::scoped_lock lock(status_mutex_);
                    error_ = e.what();
                    status_ = "失败";
                }
                ok_.store(false);
            }
            done_.store(true);
        });
    }

    void MeshFlow::tick(GuiAppContext& ctx) {
        if (!done_.load())
            return;
        if (worker_.joinable())
            worker_.join();
        done_.store(false);
        active_.store(false);
        if (ok_.load()) {
            ctx.showToast("Mesh 已生成: " + output_path_, ImGui::GetTime());
        } else {
            std::string error;
            {
                std::scoped_lock lock(status_mutex_);
                error = error_;
            }
            ctx.showToast("Mesh 生成失败: " + (error.empty() ? std::string("未知错误") : error),
                          ImGui::GetTime(), ToastLevel::Error);
        }
    }

    void MeshFlow::drawModal(GuiAppContext& ctx) {
        if (!open_)
            return;

        if (output_path_.empty()) {
            const auto& params = ctx.session.params();
            const auto default_path = params.dataset.output_path.empty()
                                          ? std::filesystem::path(kDefaultMeshName)
                                          : params.dataset.output_path / kDefaultMeshName;
            output_path_ = lfs::core::path_to_utf8(default_path);
        }
        std::snprintf(output_buf_, sizeof(output_buf_), "%s", output_path_.c_str());
        std::snprintf(osgb_buf_, sizeof(osgb_buf_), "%s", osgb_path_.c_str());

        const float scale = std::max(1.0f, ctx.dpi_scale);
        ImGui::SetNextWindowSize(ImVec2(520.0f * scale, 720.0f * scale), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("生成 Mesh", &open_, ImGuiWindowFlags_NoCollapse)) {
            ImGui::End();
            return;
        }

        const bool running = active_.load();
        ImGui::BeginDisabled(running);

        if (ImGui::CollapsingHeader("表面提取", ImGuiTreeNodeFlags_DefaultOpen)) {
            const char* methods[] = {"自适应（更贴合表面）", "均匀体素"};
            int method = settings_.surface_method == lfs::core::SurfaceMethod::Uniform ? 1 : 0;
            if (ImGui::Combo("表面方法", &method, methods, IM_ARRAYSIZE(methods)))
                settings_.surface_method = method == 1 ? lfs::core::SurfaceMethod::Uniform
                                                       : lfs::core::SurfaceMethod::Adaptive;

            ImGui::InputFloat("体素大小（0 = 自动）", &settings_.voxel_size, 0.0f, 0.0f, "%.4f");
            settings_.voxel_size = std::max(0.0f, settings_.voxel_size);
            if (settings_.surface_method == lfs::core::SurfaceMethod::Adaptive) {
                ImGui::SliderFloat("Iso 阈值", &settings_.iso_threshold, 0.1f, 0.9f, "%.2f");
                ImGui::InputFloat("自适应带宽（像素）", &settings_.adaptive_band_pixels, 0.0f, 0.0f, "%.2f");
                settings_.adaptive_band_pixels = std::max(0.0f, settings_.adaptive_band_pixels);
            } else {
                ImGui::InputInt("最少可见视图", &settings_.min_views);
                settings_.min_views = std::clamp(settings_.min_views, 1, 65535);
                ImGui::InputFloat("全权重范围（0 = 所有视图等权）", &settings_.full_weight_range, 0.0f, 0.0f,
                                  "%.3f");
                settings_.full_weight_range = std::max(0.0f, settings_.full_weight_range);
            }
            ImGui::InputInt("视图步长", &settings_.view_stride);
            settings_.view_stride = std::max(1, settings_.view_stride);

            ImGui::Spacing();
            if (ImGui::TreeNode("高级融合参数")) {
                if (settings_.surface_method == lfs::core::SurfaceMethod::Uniform) {
                    ImGui::InputInt("块体素数", &settings_.block_voxels);
                    settings_.block_voxels = std::clamp(settings_.block_voxels, 2, 32);
                }
                ImGui::InputInt("颜色步长", &settings_.color_stride);
                settings_.color_stride = std::max(1, settings_.color_stride);
                if (settings_.surface_method == lfs::core::SurfaceMethod::Uniform) {
                    ImGui::InputFloat("截断梯度", &settings_.trunc_gradient, 0.0f, 0.0f, "%.2f");
                    settings_.trunc_gradient = std::max(0.0f, settings_.trunc_gradient);
                    ImGui::InputFloat("截断上限（0 = 自动）", &settings_.trunc_cap, 0.0f, 0.0f, "%.4f");
                    settings_.trunc_cap = std::max(0.0f, settings_.trunc_cap);
                }
                ImGui::InputInt("图像宽度上限", &settings_.max_width);
                settings_.max_width = std::max(16, settings_.max_width);
                ImGui::TreePop();
            }
        }

        if (ImGui::CollapsingHeader("简化与清理", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::InputFloat("简化容差（0 = 自动）", &settings_.simplify_error, 0.0f, 0.0f, "%.4f");
            settings_.simplify_error = std::max(0.0f, settings_.simplify_error);
            ImGui::SliderFloat("颜色权重", &settings_.simplify_color_weight, 0.0f, 1.0f, "%.2f");
            ImGui::Checkbox("简化接缝细化", &settings_.simplify_seam_thinning);
            ImGui::Checkbox("重投影顶点色", &settings_.reproject_vertex_colors);

            ImGui::Spacing();
            ImGui::Checkbox("拓扑清理", &settings_.clean_topology);
            ImGui::Checkbox("非流形清理", &settings_.clean_non_manifold);
            ImGui::Checkbox("去除尖刺", &settings_.remove_spikes);
        }

        if (ImGui::CollapsingHeader("离群面与孤立部件", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::InputFloat("离群边因子（0 = 关闭）", &settings_.spurious_edge_factor, 0.0f, 0.0f, "%.1f");
            settings_.spurious_edge_factor = std::max(0.0f, settings_.spurious_edge_factor);
            ImGui::InputFloat("离群组件因子（0 = 关闭）", &settings_.spurious_component_factor, 0.0f, 0.0f,
                              "%.1f");
            settings_.spurious_component_factor = std::max(0.0f, settings_.spurious_component_factor);
            bool remove_isolated = settings_.remove_isolated_small_components != 0;
            if (ImGui::Checkbox("移除孤立小部件", &remove_isolated))
                settings_.remove_isolated_small_components = remove_isolated ? 1 : 0;
            ImGui::BeginDisabled(settings_.remove_isolated_small_components == 0);
            ImGui::InputInt("孤立部件最大面数", &settings_.isolated_component_max_faces);
            settings_.isolated_component_max_faces = std::max(0, settings_.isolated_component_max_faces);
            ImGui::InputFloat("孤立部件邻域（体素）", &settings_.isolated_component_neighbor_radius, 0.0f, 0.0f,
                              "%.1f");
            settings_.isolated_component_neighbor_radius =
                std::max(0.0f, settings_.isolated_component_neighbor_radius);
            ImGui::EndDisabled();
        }

        if (ImGui::CollapsingHeader("补洞", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::InputInt("耳切补洞边数（0 = 只用扇形）", &settings_.ear_cut_holes);
            settings_.ear_cut_holes = std::max(0, settings_.ear_cut_holes);
            ImGui::InputFloat("补洞周长（0 = 自动，50×体素）", &settings_.fill_hole_perimeter, 0.0f, 0.0f, "%.4f");
            settings_.fill_hole_perimeter = std::max(0.0f, settings_.fill_hole_perimeter);
        }

        if (ImGui::CollapsingHeader("纹理与 OSGB", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Checkbox("烘焙纹理并输出 OSGB", &settings_.bake_texture);
            if (settings_.bake_texture) {
                ImGui::InputFloat("纹素大小（0 = 自动）", &settings_.texel_size, 0.0f, 0.0f, "%.4f");
                settings_.texel_size = std::max(0.0f, settings_.texel_size);
                constexpr int kPageSizes[] = {1024, 2048, 4096, 8192};
                const char* kPageNames[] = {"1024", "2048", "4096", "8192"};
                int page = 2;
                for (int i = 0; i < 4; ++i)
                    if (settings_.texture_size == kPageSizes[i])
                        page = i;
                if (ImGui::Combo("纹理页大小", &page, kPageNames, IM_ARRAYSIZE(kPageNames)))
                    settings_.texture_size = kPageSizes[page];
                ImGui::SliderInt("LOD 层数", &settings_.lod_levels, 1, 8);
                ImGui::SliderFloat("纹理锐化", &settings_.texture_sharpen, 0.0f, 1.0f, "%.2f");
                ImGui::Checkbox("丢弃未观测面", &settings_.drop_unobserved_faces);
            }
        }

        ImGui::EndDisabled();

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::TextUnformatted("输出 PLY");
        const float browse_w = 64.0f * scale;
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - browse_w - ImGui::GetStyle().ItemSpacing.x);
        if (ImGui::InputText("##mesh_output", output_buf_, sizeof(output_buf_)))
            output_path_ = output_buf_;
        ImGui::SameLine();
        if (ImGui::Button("浏览##ply", ImVec2(browse_w, 0.0f))) {
            if (auto dst = D3D11Host::pickSaveFile(
                    ctx.host.hwnd(), L"保存 Mesh", L"PLY Mesh (*.ply)", L"*.ply", L"ply", L"mesh.ply");
                !dst.empty()) {
                output_path_ = lfs::core::path_to_utf8(dst);
            }
        }

        if (settings_.bake_texture) {
            ImGui::Spacing();
            ImGui::TextUnformatted("OSGB 输出目录");
            ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - browse_w - ImGui::GetStyle().ItemSpacing.x);
            if (ImGui::InputText("##osgb_output", osgb_buf_, sizeof(osgb_buf_)))
                osgb_path_ = osgb_buf_;
            ImGui::SameLine();
            if (ImGui::Button("浏览##osgb", ImVec2(browse_w, 0.0f))) {
                if (auto dst = D3D11Host::pickFolder(ctx.host.hwnd(), L"选择 OSGB 输出目录"); !dst.empty())
                    osgb_path_ = lfs::core::path_to_utf8(dst);
            }
        }

        ImGui::Spacing();
        if (running) {
            ImGui::ProgressBar(progress_.load(), ImVec2(-1.0f, 0.0f));
            std::scoped_lock lock(status_mutex_);
            ImGui::TextUnformatted(status_.c_str());
            if (ImGui::Button("取消", ImVec2(100.0f * scale, 0.0f)))
                cancel();
        } else {
            if (ImGui::Button("开始生成", ImVec2(120.0f * scale, 0.0f)))
                start(ctx);
            ImGui::SameLine();
            if (ImGui::Button("恢复默认", ImVec2(120.0f * scale, 0.0f)))
                settings_ = lfs::core::SplatMeshSettings{};
            ImGui::SameLine();
            if (ImGui::Button("关闭", ImVec2(90.0f * scale, 0.0f)))
                open_ = false;
            if (!ctx.session.hasSplats())
                ImGui::TextDisabled("需要先训练或加载模型");
        }
        ImGui::End();
    }

} // namespace lfs::gui
