/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include "gui/mesh_viewer/mesh_render_types.hpp"
#include "gui/mesh_viewer/osgb_lod_streamer.hpp"
#include "mesh/reader/osgb_reader.hpp"
#include "mesh/reader/ply_mesh_reader.hpp"

#include <d3d11.h>
#include <wrl/client.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace geosun::splat::gui {

    class D3D11MeshRenderer : public IGpuTileUploader {
    public:
        D3D11MeshRenderer() = default;
        ~D3D11MeshRenderer() override;

        D3D11MeshRenderer(const D3D11MeshRenderer&) = delete;
        D3D11MeshRenderer& operator=(const D3D11MeshRenderer&) = delete;

        bool initialize(ID3D11Device* device, ID3D11DeviceContext* context, std::string& error_out);
        void shutdown();
        [[nodiscard]] bool initialized() const noexcept;

        std::expected<GpuTileHandle, std::string> upload_ply(
            const mesh::LoadedPlyMesh& ply,
            std::size_t& out_gpu_bytes);
        std::expected<GpuTileHandle, std::string> upload_tile(
            mesh::OsgbParsedTile&& tile,
            std::size_t& out_gpu_bytes) override;
        void release_tile(GpuTileHandle handle) override;
        void release_all_tiles();

        bool render(
            const MeshCameraParams& cam,
            const MeshRenderSettings& settings,
            std::span<const OsgbDrawItem> draws,
            std::string& error_out);

        bool readback_rgba8(std::vector<std::uint8_t>& out_rgba, int& out_w, int& out_h) const;
        bool save_screenshot_png(const std::filesystem::path& path, std::string& error_out) const;

        [[nodiscard]] ID3D11ShaderResourceView* srv() const noexcept { return resolved_srv_.Get(); }
        [[nodiscard]] void* imgui_tex_id() const noexcept {
            return reinterpret_cast<void*>(resolved_srv_.Get());
        }
        [[nodiscard]] int width() const noexcept { return width_; }
        [[nodiscard]] int height() const noexcept { return height_; }
        [[nodiscard]] float uv_max_x() const noexcept;
        [[nodiscard]] float uv_max_y() const noexcept;
        [[nodiscard]] bool valid() const noexcept {
            return resolved_srv_ != nullptr && width_ > 0 && height_ > 0;
        }
        [[nodiscard]] std::size_t total_gpu_bytes() const noexcept {
            return offscreen_gpu_bytes_ + resident_tile_gpu_bytes_;
        }
        [[nodiscard]] std::size_t last_rendered_triangles() const noexcept {
            return last_rendered_triangles_;
        }

    private:
        struct GpuTexture {
            Microsoft::WRL::ComPtr<ID3D11Texture2D> texture;
            Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv;
            std::size_t gpu_bytes = 0;
        };

        struct GpuBatch {
            Microsoft::WRL::ComPtr<ID3D11Buffer> vb;
            Microsoft::WRL::ComPtr<ID3D11Buffer> ib;
            UINT index_count = 0;
            int texture_index = -1;
            bool has_vertex_colors = false;
            glm::dmat4 world_transform{1.0};
            std::size_t gpu_bytes = 0;
        };

        struct GpuTile {
            std::vector<GpuTexture> textures;
            std::vector<GpuBatch> batches;
            std::size_t gpu_bytes = 0;
        };

        bool ensure_targets(int width, int height, std::string& error_out);
        void reset_targets() noexcept;
        std::expected<GpuTexture, std::string> upload_texture(const mesh::OsgbTexturePayload& tex);

        Microsoft::WRL::ComPtr<ID3D11Device> device_;
        Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
        bool initialized_ = false;

        // Pipeline state.
        Microsoft::WRL::ComPtr<ID3D11VertexShader> vs_;
        Microsoft::WRL::ComPtr<ID3D11PixelShader> ps_main_;
        Microsoft::WRL::ComPtr<ID3D11PixelShader> ps_wire_;
        Microsoft::WRL::ComPtr<ID3D11InputLayout> input_layout_;
        Microsoft::WRL::ComPtr<ID3D11Buffer> cb_frame_;
        Microsoft::WRL::ComPtr<ID3D11Buffer> cb_batch_;
        Microsoft::WRL::ComPtr<ID3D11SamplerState> sampler_aniso_;
        Microsoft::WRL::ComPtr<ID3D11RasterizerState> rs_solid_cull_none_;
        Microsoft::WRL::ComPtr<ID3D11RasterizerState> rs_solid_cull_back_;
        Microsoft::WRL::ComPtr<ID3D11RasterizerState> rs_wire_cull_none_;
        Microsoft::WRL::ComPtr<ID3D11RasterizerState> rs_wire_cull_back_;
        Microsoft::WRL::ComPtr<ID3D11DepthStencilState> dss_reversed_z_;
        Microsoft::WRL::ComPtr<ID3D11DepthStencilState> dss_reversed_z_readonly_;
        Microsoft::WRL::ComPtr<ID3D11BlendState> bs_opaque_;
        Microsoft::WRL::ComPtr<ID3D11BlendState> bs_wire_alpha_;

        // Offscreen targets (128-px bucketed).
        int width_ = 0;
        int height_ = 0;
        int tex_width_ = 0;
        int tex_height_ = 0;
        UINT sample_count_ = 1u;
        UINT sample_quality_ = 0u;
        Microsoft::WRL::ComPtr<ID3D11Texture2D> msaa_color_tex_;
        Microsoft::WRL::ComPtr<ID3D11RenderTargetView> msaa_rtv_;
        Microsoft::WRL::ComPtr<ID3D11Texture2D> resolved_tex_;
        Microsoft::WRL::ComPtr<ID3D11RenderTargetView> direct_rtv_;
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> resolved_srv_;
        Microsoft::WRL::ComPtr<ID3D11Texture2D> depth_tex_;
        Microsoft::WRL::ComPtr<ID3D11DepthStencilView> dsv_;
        std::size_t offscreen_gpu_bytes_ = 0;

        // Resident tiles.
        std::unordered_map<GpuTileHandle, GpuTile> tiles_;
        GpuTileHandle next_handle_ = 1u;
        std::size_t resident_tile_gpu_bytes_ = 0;
        std::size_t last_rendered_triangles_ = 0;
    };

} // namespace geosun::splat::gui
