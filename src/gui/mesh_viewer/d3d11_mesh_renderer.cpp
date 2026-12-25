/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/mesh_viewer/d3d11_mesh_renderer.hpp"

#include "core/image_codecs.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#include <d3dcompiler.h>
#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <optional>
#include <utility>

namespace geosun::splat::gui {

    namespace {

        struct GpuMeshVertex {
            float pos[3];
            float normal[3];
            float uv[2];
            std::uint32_t rgba8;
        };
        static_assert(sizeof(GpuMeshVertex) == 36u);

        struct alignas(16) FrameConstants {
            int display_mode = 0;
            float pad0[3]{0.0f, 0.0f, 0.0f};
            float r_c2w_row0[4]{1.0f, 0.0f, 0.0f, 0.0f};
            float r_c2w_row1[4]{0.0f, 1.0f, 0.0f, 0.0f};
            float r_c2w_row2[4]{0.0f, 0.0f, 1.0f, 0.0f};
        };
        static_assert(sizeof(FrameConstants) % 16u == 0u);

        struct alignas(16) BatchConstants {
            float clip_mat[16]{};
            float cam_mat[16]{};
            float tile_rot_inv_t_row0[4]{1.0f, 0.0f, 0.0f, 0.0f};
            float tile_rot_inv_t_row1[4]{0.0f, 1.0f, 0.0f, 0.0f};
            float tile_rot_inv_t_row2[4]{0.0f, 0.0f, 1.0f, 0.0f};
            float cam_rot_inv_t_row0[4]{1.0f, 0.0f, 0.0f, 0.0f};
            float cam_rot_inv_t_row1[4]{0.0f, 1.0f, 0.0f, 0.0f};
            float cam_rot_inv_t_row2[4]{0.0f, 0.0f, 1.0f, 0.0f};
            int has_texture = 0;
            int has_vertex_color = 0;
            int lod_depth = 0;
            float pad0 = 0.0f;
        };
        static_assert(sizeof(BatchConstants) % 16u == 0u);

        constexpr char kMeshShaderSource[] = R"HLSL(
cbuffer FrameCB : register(b0) {
    int u_display_mode;
    float3 u_frame_pad;
    float4 u_r_c2w_row0;
    float4 u_r_c2w_row1;
    float4 u_r_c2w_row2;
};

cbuffer BatchCB : register(b1) {
    column_major float4x4 u_clip_mat;
    column_major float4x4 u_cam_mat;
    float4 u_tile_rot_inv_t_row0;
    float4 u_tile_rot_inv_t_row1;
    float4 u_tile_rot_inv_t_row2;
    float4 u_cam_rot_inv_t_row0;
    float4 u_cam_rot_inv_t_row1;
    float4 u_cam_rot_inv_t_row2;
    int u_has_texture;
    int u_has_vertex_color;
    int u_lod_depth;
    float u_batch_pad;
};

Texture2D<float4> g_tex : register(t0);
SamplerState g_sampler : register(s0);

struct VSIn {
    float3 pos : POSITION;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD0;
    float4 color : COLOR0;
};

struct VSOut {
    float4 pos_clip : SV_POSITION;
    float3 cam_pos : TEXCOORD0;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD1;
    float4 color : COLOR0;
};

VSOut VSMain(VSIn input) {
    VSOut o;
    float4 p = float4(input.pos, 1.0);
    o.pos_clip = mul(u_clip_mat, p);
    o.cam_pos = mul(u_cam_mat, p).xyz;
    o.normal = input.normal;
    o.uv = input.uv;
    o.color = input.color;
    return o;
}

float3 ComputeStudioLight(float3 n_cam, float3 view_dir) {
    float3 key_dir = normalize(float3(0.45, -0.55, -0.70));
    float3 hemi_up = float3(0.0, -1.0, 0.0);
    float ndl = saturate(dot(n_cam, key_dir));
    float hemi = 0.5 + 0.5 * dot(n_cam, hemi_up);
    float rim = pow(1.0 - saturate(dot(n_cam, view_dir)), 2.5);
    float intensity = 0.28 + 0.56 * ndl + 0.18 * hemi + 0.10 * rim;
    return float3(intensity, intensity, intensity);
}

float3 LodPalette(int depth) {
    int idx = clamp(depth, 0, 7);
    if (idx == 0) return float3(0.90, 0.25, 0.22);
    if (idx == 1) return float3(0.95, 0.60, 0.15);
    if (idx == 2) return float3(0.92, 0.88, 0.22);
    if (idx == 3) return float3(0.25, 0.82, 0.36);
    if (idx == 4) return float3(0.18, 0.80, 0.86);
    if (idx == 5) return float3(0.28, 0.48, 0.96);
    if (idx == 6) return float3(0.68, 0.35, 0.92);
    return float3(0.94, 0.38, 0.72);
}

float4 PSMain(VSOut input) : SV_TARGET {
    float v_len = length(input.cam_pos);
    float3 view_dir = (v_len > 1e-6) ? (-input.cam_pos / v_len) : float3(0.0, 0.0, -1.0);

    float3 face_raw = cross(ddx(input.cam_pos), ddy(input.cam_pos));
    float face_len = length(face_raw);
    float3 face_n_cam = (face_len > 1e-8) ? (face_raw / face_len) : view_dir;
    if (dot(face_n_cam, view_dir) < 0.0) {
        face_n_cam = -face_n_cam;
    }

    bool has_vnorm = (length(input.normal) >= 0.1);
    float3 n_cam = face_n_cam;
    if (has_vnorm) {
        float3 n_c = float3(
            dot(u_cam_rot_inv_t_row0.xyz, input.normal),
            dot(u_cam_rot_inv_t_row1.xyz, input.normal),
            dot(u_cam_rot_inv_t_row2.xyz, input.normal));
        float n_c_len = length(n_c);
        if (n_c_len > 1e-8) {
            n_cam = n_c / n_c_len;
            if (dot(n_cam, view_dir) < 0.0) {
                n_cam = -n_cam;
            }
        }
    }

    float3 clay = float3(0.78, 0.77, 0.75);
    float3 studio_light = ComputeStudioLight(n_cam, view_dir);

    if (u_display_mode == 0) {
        if (u_has_texture != 0) {
            float4 texel = g_tex.Sample(g_sampler, input.uv);
            float3 vc = (u_has_vertex_color != 0) ? input.color.rgb : float3(1.0, 1.0, 1.0);
            return float4(texel.rgb * vc, 1.0);
        }
        if (u_has_vertex_color != 0) {
            return float4(input.color.rgb, 1.0);
        }
        return float4(clay * studio_light, 1.0);
    }

    if (u_display_mode == 1) {
        return float4(clay * studio_light, 1.0);
    }

    if (u_display_mode == 2) {
        float3 n_world;
        if (has_vnorm) {
            n_world = float3(
                dot(u_tile_rot_inv_t_row0.xyz, input.normal),
                dot(u_tile_rot_inv_t_row1.xyz, input.normal),
                dot(u_tile_rot_inv_t_row2.xyz, input.normal));
        } else {
            n_world = float3(
                dot(u_r_c2w_row0.xyz, face_n_cam),
                dot(u_r_c2w_row1.xyz, face_n_cam),
                dot(u_r_c2w_row2.xyz, face_n_cam));
        }
        float nw_len = length(n_world);
        n_world = (nw_len > 1e-8) ? (n_world / nw_len) : float3(0.0, 0.0, 1.0);
        return float4(saturate(n_world * 0.5 + 0.5), 1.0);
    }

    return float4(LodPalette(u_lod_depth) * studio_light, 1.0);
}

float4 PSWire(VSOut input) : SV_TARGET {
    return float4(0.06, 0.07, 0.09, 0.55);
}
)HLSL";

        [[nodiscard]] std::uint32_t pack_rgba8(
            const std::uint8_t r,
            const std::uint8_t g,
            const std::uint8_t b,
            const std::uint8_t a) noexcept {
            return static_cast<std::uint32_t>(r) |
                   (static_cast<std::uint32_t>(g) << 8u) |
                   (static_cast<std::uint32_t>(b) << 16u) |
                   (static_cast<std::uint32_t>(a) << 24u);
        }

        [[nodiscard]] std::string format_hr(const HRESULT hr) {
            return std::format("0x{:08X}", static_cast<std::uint32_t>(hr));
        }

        [[nodiscard]] bool compile_hlsl(
            const char* entry,
            const char* target,
            Microsoft::WRL::ComPtr<ID3DBlob>& out_blob,
            std::string& error_out) {
            Microsoft::WRL::ComPtr<ID3DBlob> errors;
            const UINT flags = D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3;
            const HRESULT hr = D3DCompile(
                kMeshShaderSource,
                std::strlen(kMeshShaderSource),
                "d3d11_mesh_renderer.hlsl",
                nullptr,
                nullptr,
                entry,
                target,
                flags,
                0u,
                &out_blob,
                &errors);
            if (FAILED(hr) || !out_blob) {
                std::string detail;
                if (errors && errors->GetBufferPointer() && errors->GetBufferSize() > 0u) {
                    detail.assign(
                        static_cast<const char*>(errors->GetBufferPointer()),
                        errors->GetBufferSize());
                }
                error_out = std::format(
                    "HLSL compile failed for {} ({}): {} {}",
                    entry,
                    target,
                    format_hr(hr),
                    detail);
                return false;
            }
            return true;
        }

        [[nodiscard]] glm::dmat3 normal_matrix_3x3(const glm::dmat3& m) noexcept {
            const double det = glm::determinant(m);
            if (!std::isfinite(det) || std::abs(det) <= 1e-12) {
                return glm::dmat3(1.0);
            }
            return glm::transpose(glm::inverse(m));
        }

        void store_dmat3_rows(const glm::dmat3& m, float row0[4], float row1[4], float row2[4]) noexcept {
            row0[0] = static_cast<float>(m[0][0]);
            row0[1] = static_cast<float>(m[1][0]);
            row0[2] = static_cast<float>(m[2][0]);
            row0[3] = 0.0f;
            row1[0] = static_cast<float>(m[0][1]);
            row1[1] = static_cast<float>(m[1][1]);
            row1[2] = static_cast<float>(m[2][1]);
            row1[3] = 0.0f;
            row2[0] = static_cast<float>(m[0][2]);
            row2[1] = static_cast<float>(m[1][2]);
            row2[2] = static_cast<float>(m[2][2]);
            row2[3] = 0.0f;
        }

        [[nodiscard]] int bucket128(const int v) noexcept {
            return ((v + 127) / 128) * 128;
        }

        struct ScopedD3D11StateGuard {
            ID3D11DeviceContext* ctx = nullptr;
            Microsoft::WRL::ComPtr<ID3D11RenderTargetView> rtv;
            Microsoft::WRL::ComPtr<ID3D11DepthStencilView> dsv;
            Microsoft::WRL::ComPtr<ID3D11DepthStencilState> dss;
            UINT stencil_ref = 0u;
            Microsoft::WRL::ComPtr<ID3D11BlendState> bs;
            FLOAT blend_factor[4]{0.0f, 0.0f, 0.0f, 0.0f};
            UINT sample_mask = 0xFFFFFFFFu;
            Microsoft::WRL::ComPtr<ID3D11RasterizerState> rs;
            D3D11_VIEWPORT viewports[D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE]{};
            UINT viewport_count = D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE;
            D3D11_PRIMITIVE_TOPOLOGY topology = D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED;
            Microsoft::WRL::ComPtr<ID3D11InputLayout> input_layout;
            Microsoft::WRL::ComPtr<ID3D11VertexShader> vs;
            Microsoft::WRL::ComPtr<ID3D11PixelShader> ps;
            Microsoft::WRL::ComPtr<ID3D11Buffer> vs_cb0;
            Microsoft::WRL::ComPtr<ID3D11Buffer> vs_cb1;
            Microsoft::WRL::ComPtr<ID3D11Buffer> ps_cb0;
            Microsoft::WRL::ComPtr<ID3D11Buffer> ps_cb1;
            Microsoft::WRL::ComPtr<ID3D11SamplerState> ps_sampler0;

            explicit ScopedD3D11StateGuard(ID3D11DeviceContext* c) : ctx(c) {
                if (!ctx) {
                    return;
                }
                ctx->OMGetRenderTargets(1u, &rtv, &dsv);
                ctx->OMGetDepthStencilState(&dss, &stencil_ref);
                ctx->OMGetBlendState(&bs, blend_factor, &sample_mask);
                ctx->RSGetState(&rs);
                ctx->RSGetViewports(&viewport_count, viewports);
                ctx->IAGetPrimitiveTopology(&topology);
                ctx->IAGetInputLayout(&input_layout);
                ctx->VSGetShader(&vs, nullptr, nullptr);
                ctx->PSGetShader(&ps, nullptr, nullptr);
                ctx->VSGetConstantBuffers(0u, 1u, &vs_cb0);
                ctx->VSGetConstantBuffers(1u, 1u, &vs_cb1);
                ctx->PSGetConstantBuffers(0u, 1u, &ps_cb0);
                ctx->PSGetConstantBuffers(1u, 1u, &ps_cb1);
                ctx->PSGetSamplers(0u, 1u, &ps_sampler0);
            }

            ~ScopedD3D11StateGuard() {
                if (!ctx) {
                    return;
                }
                ID3D11ShaderResourceView* null_srv = nullptr;
                ctx->PSSetShaderResources(0u, 1u, &null_srv);

                ID3D11RenderTargetView* rtv_ptr = rtv.Get();
                ctx->OMSetRenderTargets(1u, &rtv_ptr, dsv.Get());
                ctx->OMSetDepthStencilState(dss.Get(), stencil_ref);
                ctx->OMSetBlendState(bs.Get(), blend_factor, sample_mask);
                ctx->RSSetState(rs.Get());
                if (viewport_count > 0u) {
                    ctx->RSSetViewports(viewport_count, viewports);
                }
                ctx->IASetPrimitiveTopology(topology);
                ctx->IASetInputLayout(input_layout.Get());
                ctx->VSSetShader(vs.Get(), nullptr, 0u);
                ctx->PSSetShader(ps.Get(), nullptr, 0u);
                ID3D11Buffer* vs_cbs[2] = {vs_cb0.Get(), vs_cb1.Get()};
                ctx->VSSetConstantBuffers(0u, 2u, vs_cbs);
                ID3D11Buffer* ps_cbs[2] = {ps_cb0.Get(), ps_cb1.Get()};
                ctx->PSSetConstantBuffers(0u, 2u, ps_cbs);
                ID3D11SamplerState* samp = ps_sampler0.Get();
                ctx->PSSetSamplers(0u, 1u, &samp);
            }

            ScopedD3D11StateGuard(const ScopedD3D11StateGuard&) = delete;
            ScopedD3D11StateGuard& operator=(const ScopedD3D11StateGuard&) = delete;
        };

    } // namespace

    D3D11MeshRenderer::~D3D11MeshRenderer() {
        shutdown();
    }

    bool D3D11MeshRenderer::initialize(
        ID3D11Device* device,
        ID3D11DeviceContext* context,
        std::string& error_out) {
        shutdown();
        if (!device || !context) {
            error_out = "D3D11MeshRenderer::initialize called with null device or context";
            return false;
        }

        device_ = device;
        context_ = context;

        Microsoft::WRL::ComPtr<ID3DBlob> vs_blob;
        Microsoft::WRL::ComPtr<ID3DBlob> ps_blob;
        Microsoft::WRL::ComPtr<ID3DBlob> ps_wire_blob;
        if (!compile_hlsl("VSMain", "vs_5_0", vs_blob, error_out) ||
            !compile_hlsl("PSMain", "ps_5_0", ps_blob, error_out) ||
            !compile_hlsl("PSWire", "ps_5_0", ps_wire_blob, error_out)) {
            shutdown();
            return false;
        }

        HRESULT hr = device_->CreateVertexShader(
            vs_blob->GetBufferPointer(), vs_blob->GetBufferSize(), nullptr, &vs_);
        if (FAILED(hr)) {
            error_out = "CreateVertexShader failed: " + format_hr(hr);
            shutdown();
            return false;
        }
        hr = device_->CreatePixelShader(
            ps_blob->GetBufferPointer(), ps_blob->GetBufferSize(), nullptr, &ps_main_);
        if (FAILED(hr)) {
            error_out = "CreatePixelShader(PSMain) failed: " + format_hr(hr);
            shutdown();
            return false;
        }
        hr = device_->CreatePixelShader(
            ps_wire_blob->GetBufferPointer(), ps_wire_blob->GetBufferSize(), nullptr, &ps_wire_);
        if (FAILED(hr)) {
            error_out = "CreatePixelShader(PSWire) failed: " + format_hr(hr);
            shutdown();
            return false;
        }

        const D3D11_INPUT_ELEMENT_DESC layout[] = {
            {"POSITION", 0u, DXGI_FORMAT_R32G32B32_FLOAT, 0u, 0u, D3D11_INPUT_PER_VERTEX_DATA, 0u},
            {"NORMAL", 0u, DXGI_FORMAT_R32G32B32_FLOAT, 0u, 12u, D3D11_INPUT_PER_VERTEX_DATA, 0u},
            {"TEXCOORD", 0u, DXGI_FORMAT_R32G32_FLOAT, 0u, 24u, D3D11_INPUT_PER_VERTEX_DATA, 0u},
            {"COLOR", 0u, DXGI_FORMAT_R8G8B8A8_UNORM, 0u, 32u, D3D11_INPUT_PER_VERTEX_DATA, 0u},
        };
        hr = device_->CreateInputLayout(
            layout,
            static_cast<UINT>(std::size(layout)),
            vs_blob->GetBufferPointer(),
            vs_blob->GetBufferSize(),
            &input_layout_);
        if (FAILED(hr)) {
            error_out = "CreateInputLayout failed: " + format_hr(hr);
            shutdown();
            return false;
        }

        auto make_cb = [&](const UINT byte_width, Microsoft::WRL::ComPtr<ID3D11Buffer>& out_cb) {
            D3D11_BUFFER_DESC desc{};
            desc.ByteWidth = byte_width;
            desc.Usage = D3D11_USAGE_DYNAMIC;
            desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            return device_->CreateBuffer(&desc, nullptr, &out_cb);
        };
        if (FAILED(hr = make_cb(sizeof(FrameConstants), cb_frame_)) ||
            FAILED(hr = make_cb(sizeof(BatchConstants), cb_batch_))) {
            error_out = "CreateBuffer(constant buffer) failed: " + format_hr(hr);
            shutdown();
            return false;
        }

        D3D11_SAMPLER_DESC samp{};
        samp.Filter = D3D11_FILTER_ANISOTROPIC;
        samp.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
        samp.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
        samp.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        samp.MaxAnisotropy = 8u;
        samp.ComparisonFunc = D3D11_COMPARISON_NEVER;
        samp.MinLOD = 0.0f;
        samp.MaxLOD = D3D11_FLOAT32_MAX;
        if (FAILED(hr = device_->CreateSamplerState(&samp, &sampler_aniso_))) {
            error_out = "CreateSamplerState failed: " + format_hr(hr);
            shutdown();
            return false;
        }

        auto make_rs = [&](
                           const D3D11_FILL_MODE fill,
                           const D3D11_CULL_MODE cull,
                           const INT depth_bias,
                           const float slope_bias,
                           Microsoft::WRL::ComPtr<ID3D11RasterizerState>& out_rs) {
            D3D11_RASTERIZER_DESC rs{};
            rs.FillMode = fill;
            rs.CullMode = cull;
            // OpenCV (+X right, +Y down, +Z forward) maps directly onto the top-down render
            // target, so outward right-handed CCW triangles (normal toward -Z_cam) remain CCW.
            rs.FrontCounterClockwise = TRUE;
            rs.DepthBias = depth_bias;
            rs.DepthBiasClamp = 0.0f;
            rs.SlopeScaledDepthBias = slope_bias;
            rs.DepthClipEnable = TRUE;
            rs.ScissorEnable = FALSE;
            rs.MultisampleEnable = TRUE;
            rs.AntialiasedLineEnable = FALSE;
            return device_->CreateRasterizerState(&rs, &out_rs);
        };
        if (FAILED(hr = make_rs(D3D11_FILL_SOLID, D3D11_CULL_NONE, 0, 0.0f, rs_solid_cull_none_)) ||
            FAILED(hr = make_rs(D3D11_FILL_SOLID, D3D11_CULL_BACK, 0, 0.0f, rs_solid_cull_back_)) ||
            FAILED(hr = make_rs(D3D11_FILL_WIREFRAME, D3D11_CULL_NONE, 16, 1.0f, rs_wire_cull_none_)) ||
            FAILED(hr = make_rs(D3D11_FILL_WIREFRAME, D3D11_CULL_BACK, 16, 1.0f, rs_wire_cull_back_))) {
            error_out = "CreateRasterizerState failed: " + format_hr(hr);
            shutdown();
            return false;
        }

        D3D11_DEPTH_STENCIL_DESC dss{};
        dss.DepthEnable = TRUE;
        dss.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
        dss.DepthFunc = D3D11_COMPARISON_GREATER_EQUAL;
        dss.StencilEnable = FALSE;
        if (FAILED(hr = device_->CreateDepthStencilState(&dss, &dss_reversed_z_))) {
            error_out = "CreateDepthStencilState(write) failed: " + format_hr(hr);
            shutdown();
            return false;
        }
        dss.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
        if (FAILED(hr = device_->CreateDepthStencilState(&dss, &dss_reversed_z_readonly_))) {
            error_out = "CreateDepthStencilState(readonly) failed: " + format_hr(hr);
            shutdown();
            return false;
        }

        D3D11_BLEND_DESC bs{};
        bs.AlphaToCoverageEnable = FALSE;
        bs.IndependentBlendEnable = FALSE;
        bs.RenderTarget[0].BlendEnable = FALSE;
        bs.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
        if (FAILED(hr = device_->CreateBlendState(&bs, &bs_opaque_))) {
            error_out = "CreateBlendState(opaque) failed: " + format_hr(hr);
            shutdown();
            return false;
        }
        bs.RenderTarget[0].BlendEnable = TRUE;
        bs.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
        bs.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
        bs.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
        bs.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ZERO;
        bs.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ONE;
        bs.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
        if (FAILED(hr = device_->CreateBlendState(&bs, &bs_wire_alpha_))) {
            error_out = "CreateBlendState(wire) failed: " + format_hr(hr);
            shutdown();
            return false;
        }

        UINT color_q = 0u;
        UINT depth_q = 0u;
        if (SUCCEEDED(device_->CheckMultisampleQualityLevels(DXGI_FORMAT_R8G8B8A8_UNORM, 4u, &color_q)) &&
            SUCCEEDED(device_->CheckMultisampleQualityLevels(DXGI_FORMAT_D32_FLOAT, 4u, &depth_q)) &&
            color_q > 0u &&
            depth_q > 0u) {
            sample_count_ = 4u;
            sample_quality_ = 0u;
        } else {
            sample_count_ = 1u;
            sample_quality_ = 0u;
        }

        initialized_ = true;
        return true;
    }

    void D3D11MeshRenderer::shutdown() {
        release_all_tiles();
        reset_targets();
        bs_wire_alpha_.Reset();
        bs_opaque_.Reset();
        dss_reversed_z_readonly_.Reset();
        dss_reversed_z_.Reset();
        rs_wire_cull_back_.Reset();
        rs_wire_cull_none_.Reset();
        rs_solid_cull_back_.Reset();
        rs_solid_cull_none_.Reset();
        sampler_aniso_.Reset();
        cb_batch_.Reset();
        cb_frame_.Reset();
        input_layout_.Reset();
        ps_wire_.Reset();
        ps_main_.Reset();
        vs_.Reset();
        context_.Reset();
        device_.Reset();
        sample_count_ = 1u;
        sample_quality_ = 0u;
        last_rendered_triangles_ = 0u;
        initialized_ = false;
    }

    bool D3D11MeshRenderer::initialized() const noexcept {
        return initialized_ && device_ != nullptr && context_ != nullptr;
    }

    float D3D11MeshRenderer::uv_max_x() const noexcept {
        if (tex_width_ <= 0) {
            return 1.0f;
        }
        if (width_ < tex_width_ && width_ > 1) {
            return (static_cast<float>(width_) - 0.5f) / static_cast<float>(tex_width_);
        }
        return static_cast<float>(width_) / static_cast<float>(tex_width_);
    }

    float D3D11MeshRenderer::uv_max_y() const noexcept {
        if (tex_height_ <= 0) {
            return 1.0f;
        }
        if (height_ < tex_height_ && height_ > 1) {
            return (static_cast<float>(height_) - 0.5f) / static_cast<float>(tex_height_);
        }
        return static_cast<float>(height_) / static_cast<float>(tex_height_);
    }

    void D3D11MeshRenderer::reset_targets() noexcept {
        dsv_.Reset();
        depth_tex_.Reset();
        resolved_srv_.Reset();
        direct_rtv_.Reset();
        resolved_tex_.Reset();
        msaa_rtv_.Reset();
        msaa_color_tex_.Reset();
        width_ = 0;
        height_ = 0;
        tex_width_ = 0;
        tex_height_ = 0;
        offscreen_gpu_bytes_ = 0u;
    }

    bool D3D11MeshRenderer::ensure_targets(const int width, const int height, std::string& error_out) {
        if (!initialized()) {
            error_out = "D3D11MeshRenderer is not initialized";
            return false;
        }
        if (width <= 0 || height <= 0) {
            error_out = std::format("Invalid render target dimensions {}x{}", width, height);
            return false;
        }
        if (width <= tex_width_ && height <= tex_height_ && resolved_tex_ && resolved_srv_ && dsv_ &&
            ((sample_count_ > 1u && msaa_rtv_) || (sample_count_ == 1u && direct_rtv_))) {
            width_ = width;
            height_ = height;
            return true;
        }

        const int alloc_w = std::max(bucket128(width), tex_width_);
        const int alloc_h = std::max(bucket128(height), tex_height_);
        reset_targets();

        const UINT uw = static_cast<UINT>(alloc_w);
        const UINT uh = static_cast<UINT>(alloc_h);
        HRESULT hr = S_OK;

        if (sample_count_ > 1u) {
            D3D11_TEXTURE2D_DESC msaa_desc{};
            msaa_desc.Width = uw;
            msaa_desc.Height = uh;
            msaa_desc.MipLevels = 1u;
            msaa_desc.ArraySize = 1u;
            msaa_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            msaa_desc.SampleDesc.Count = sample_count_;
            msaa_desc.SampleDesc.Quality = sample_quality_;
            msaa_desc.Usage = D3D11_USAGE_DEFAULT;
            msaa_desc.BindFlags = D3D11_BIND_RENDER_TARGET;
            if (FAILED(hr = device_->CreateTexture2D(&msaa_desc, nullptr, &msaa_color_tex_)) ||
                FAILED(hr = device_->CreateRenderTargetView(msaa_color_tex_.Get(), nullptr, &msaa_rtv_))) {
                error_out = "Failed to create MSAA color target: " + format_hr(hr);
                reset_targets();
                return false;
            }
        }

        D3D11_TEXTURE2D_DESC res_desc{};
        res_desc.Width = uw;
        res_desc.Height = uh;
        res_desc.MipLevels = 1u;
        res_desc.ArraySize = 1u;
        res_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        res_desc.SampleDesc.Count = 1u;
        res_desc.SampleDesc.Quality = 0u;
        res_desc.Usage = D3D11_USAGE_DEFAULT;
        res_desc.BindFlags = D3D11_BIND_SHADER_RESOURCE |
                             (sample_count_ == 1u ? D3D11_BIND_RENDER_TARGET : 0u);
        if (FAILED(hr = device_->CreateTexture2D(&res_desc, nullptr, &resolved_tex_))) {
            error_out = "Failed to create resolved color texture: " + format_hr(hr);
            reset_targets();
            return false;
        }
        D3D11_SHADER_RESOURCE_VIEW_DESC srv_desc{};
        srv_desc.Format = res_desc.Format;
        srv_desc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        srv_desc.Texture2D.MipLevels = 1u;
        if (FAILED(hr = device_->CreateShaderResourceView(resolved_tex_.Get(), &srv_desc, &resolved_srv_))) {
            error_out = "Failed to create resolved color SRV: " + format_hr(hr);
            reset_targets();
            return false;
        }
        if (sample_count_ == 1u) {
            if (FAILED(hr = device_->CreateRenderTargetView(resolved_tex_.Get(), nullptr, &direct_rtv_))) {
                error_out = "Failed to create direct color RTV: " + format_hr(hr);
                reset_targets();
                return false;
            }
        }

        D3D11_TEXTURE2D_DESC depth_desc{};
        depth_desc.Width = uw;
        depth_desc.Height = uh;
        depth_desc.MipLevels = 1u;
        depth_desc.ArraySize = 1u;
        depth_desc.Format = DXGI_FORMAT_D32_FLOAT;
        depth_desc.SampleDesc.Count = sample_count_;
        depth_desc.SampleDesc.Quality = sample_quality_;
        depth_desc.Usage = D3D11_USAGE_DEFAULT;
        depth_desc.BindFlags = D3D11_BIND_DEPTH_STENCIL;
        if (FAILED(hr = device_->CreateTexture2D(&depth_desc, nullptr, &depth_tex_)) ||
            FAILED(hr = device_->CreateDepthStencilView(depth_tex_.Get(), nullptr, &dsv_))) {
            error_out = "Failed to create D32_FLOAT depth target: " + format_hr(hr);
            reset_targets();
            return false;
        }

        const std::size_t base_bytes = static_cast<std::size_t>(alloc_w) * static_cast<std::size_t>(alloc_h) * 4u;
        const std::size_t msaa_bytes = (sample_count_ > 1u) ? (base_bytes * sample_count_) : 0u;
        const std::size_t depth_bytes = base_bytes * sample_count_;
        offscreen_gpu_bytes_ = base_bytes + msaa_bytes + depth_bytes;
        tex_width_ = alloc_w;
        tex_height_ = alloc_h;
        width_ = width;
        height_ = height;
        return true;
    }

    std::expected<D3D11MeshRenderer::GpuTexture, std::string> D3D11MeshRenderer::upload_texture(
        const mesh::OsgbTexturePayload& tex) {
        if (tex.width == 0u || tex.height == 0u) {
            return std::unexpected(std::format(
                "Invalid texture '{}' dimensions {}x{}", tex.source_name, tex.width, tex.height));
        }
        if (tex.mips.empty()) {
            return std::unexpected(std::format(
                "Texture '{}' has no mipmap levels", tex.source_name));
        }

        GpuTexture out{};
        if (tex.format == mesh::OsgbTextureFormat::Rgba8) {
            const mesh::OsgbMipLevel& mip0 = tex.mips[0];
            if (mip0.width != tex.width || mip0.height != tex.height) {
                return std::unexpected(std::format(
                    "Rgba8 texture '{}' mip 0 dimensions {}x{} do not match {}x{}",
                    tex.source_name, mip0.width, mip0.height, tex.width, tex.height));
            }
            const std::size_t min_pitch = static_cast<std::size_t>(tex.width) * 4u;
            if (mip0.row_pitch < min_pitch) {
                return std::unexpected(std::format(
                    "Rgba8 texture '{}' row_pitch {} < minimum {}",
                    tex.source_name, mip0.row_pitch, min_pitch));
            }
            if (static_cast<std::size_t>(tex.height) > 0u &&
                static_cast<std::size_t>(mip0.row_pitch) >
                    (std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(tex.height))) {
                return std::unexpected(std::format("Rgba8 texture '{}' size overflow", tex.source_name));
            }
            const std::size_t required_bytes =
                static_cast<std::size_t>(mip0.row_pitch) * static_cast<std::size_t>(tex.height);
            if (mip0.byte_size < required_bytes ||
                mip0.byte_offset > tex.bytes.size() ||
                mip0.byte_size > tex.bytes.size() - mip0.byte_offset) {
                return std::unexpected(std::format(
                    "Rgba8 texture '{}' mip 0 payload out of bounds", tex.source_name));
            }

            D3D11_TEXTURE2D_DESC desc{};
            desc.Width = tex.width;
            desc.Height = tex.height;
            desc.MipLevels = 0u;
            desc.ArraySize = 1u;
            desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            desc.SampleDesc.Count = 1u;
            desc.SampleDesc.Quality = 0u;
            desc.Usage = D3D11_USAGE_DEFAULT;
            desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
            desc.MiscFlags = D3D11_RESOURCE_MISC_GENERATE_MIPS;

            HRESULT hr = device_->CreateTexture2D(&desc, nullptr, &out.texture);
            if (FAILED(hr)) {
                return std::unexpected(std::format(
                    "CreateTexture2D(Rgba8 '{}') failed: {}", tex.source_name, format_hr(hr)));
            }
            D3D11_SHADER_RESOURCE_VIEW_DESC srv_desc{};
            srv_desc.Format = desc.Format;
            srv_desc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            srv_desc.Texture2D.MostDetailedMip = 0u;
            srv_desc.Texture2D.MipLevels = static_cast<UINT>(-1);
            hr = device_->CreateShaderResourceView(out.texture.Get(), &srv_desc, &out.srv);
            if (FAILED(hr)) {
                return std::unexpected(std::format(
                    "CreateShaderResourceView(Rgba8 '{}') failed: {}", tex.source_name, format_hr(hr)));
            }

            context_->UpdateSubresource(
                out.texture.Get(),
                0u,
                nullptr,
                tex.bytes.data() + mip0.byte_offset,
                mip0.row_pitch,
                0u);
            context_->GenerateMips(out.srv.Get());

            out.gpu_bytes =
                static_cast<std::size_t>(tex.width) * static_cast<std::size_t>(tex.height) * 4u * 4u / 3u;
            return out;
        }

        if (tex.format == mesh::OsgbTextureFormat::Bc1 || tex.format == mesh::OsgbTextureFormat::Bc3) {
            if ((tex.width % 4u) != 0u || (tex.height % 4u) != 0u) {
                return std::unexpected(std::format(
                    "Compressed texture '{}' dimensions {}x{} must be multiples of 4",
                    tex.source_name, tex.width, tex.height));
            }
            const std::size_t block_bytes =
                (tex.format == mesh::OsgbTextureFormat::Bc1) ? 8u : 16u;
            const DXGI_FORMAT dxgi_fmt =
                (tex.format == mesh::OsgbTextureFormat::Bc1) ? DXGI_FORMAT_BC1_UNORM : DXGI_FORMAT_BC3_UNORM;

            std::vector<D3D11_SUBRESOURCE_DATA> subresources;
            subresources.reserve(tex.mips.size());
            std::size_t total_bytes = 0u;
            std::uint32_t expected_w = tex.width;
            std::uint32_t expected_h = tex.height;

            for (std::size_t i = 0u; i < tex.mips.size(); ++i) {
                const mesh::OsgbMipLevel& mip = tex.mips[i];
                if (mip.width != expected_w || mip.height != expected_h) {
                    return std::unexpected(std::format(
                        "Compressed texture '{}' mip {} dimensions {}x{} != expected {}x{}",
                        tex.source_name, i, mip.width, mip.height, expected_w, expected_h));
                }
                const std::size_t blocks_x = (static_cast<std::size_t>(mip.width) + 3u) / 4u;
                const std::size_t blocks_y = (static_cast<std::size_t>(mip.height) + 3u) / 4u;
                const std::size_t min_pitch = blocks_x * block_bytes;
                if (mip.row_pitch < min_pitch) {
                    return std::unexpected(std::format(
                        "Compressed texture '{}' mip {} row_pitch {} < minimum {}",
                        tex.source_name, i, mip.row_pitch, min_pitch));
                }
                if (blocks_y > 0u &&
                    static_cast<std::size_t>(mip.row_pitch) >
                        (std::numeric_limits<std::size_t>::max() / blocks_y)) {
                    return std::unexpected(std::format(
                        "Compressed texture '{}' mip {} size overflow", tex.source_name, i));
                }
                const std::size_t required_bytes = static_cast<std::size_t>(mip.row_pitch) * blocks_y;
                if (mip.byte_size < required_bytes ||
                    mip.byte_offset > tex.bytes.size() ||
                    mip.byte_size > tex.bytes.size() - mip.byte_offset) {
                    return std::unexpected(std::format(
                        "Compressed texture '{}' mip {} payload out of bounds", tex.source_name, i));
                }

                D3D11_SUBRESOURCE_DATA sd{};
                sd.pSysMem = tex.bytes.data() + mip.byte_offset;
                sd.SysMemPitch = mip.row_pitch;
                sd.SysMemSlicePitch = static_cast<UINT>(mip.byte_size);
                subresources.push_back(sd);
                total_bytes += mip.byte_size;

                expected_w = std::max(1u, expected_w >> 1u);
                expected_h = std::max(1u, expected_h >> 1u);
            }

            D3D11_TEXTURE2D_DESC desc{};
            desc.Width = tex.width;
            desc.Height = tex.height;
            desc.MipLevels = static_cast<UINT>(subresources.size());
            desc.ArraySize = 1u;
            desc.Format = dxgi_fmt;
            desc.SampleDesc.Count = 1u;
            desc.SampleDesc.Quality = 0u;
            desc.Usage = D3D11_USAGE_IMMUTABLE;
            desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            desc.MiscFlags = 0u;

            HRESULT hr = device_->CreateTexture2D(&desc, subresources.data(), &out.texture);
            if (FAILED(hr)) {
                return std::unexpected(std::format(
                    "CreateTexture2D(BC '{}') failed: {}", tex.source_name, format_hr(hr)));
            }
            D3D11_SHADER_RESOURCE_VIEW_DESC srv_desc{};
            srv_desc.Format = dxgi_fmt;
            srv_desc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            srv_desc.Texture2D.MostDetailedMip = 0u;
            srv_desc.Texture2D.MipLevels = desc.MipLevels;
            hr = device_->CreateShaderResourceView(out.texture.Get(), &srv_desc, &out.srv);
            if (FAILED(hr)) {
                return std::unexpected(std::format(
                    "CreateShaderResourceView(BC '{}') failed: {}", tex.source_name, format_hr(hr)));
            }

            out.gpu_bytes = total_bytes;
            return out;
        }

        return std::unexpected(std::format(
            "Unsupported texture format {} for '{}'", static_cast<int>(tex.format), tex.source_name));
    }

    std::expected<GpuTileHandle, std::string> D3D11MeshRenderer::upload_ply(
        const mesh::LoadedPlyMesh& ply,
        std::size_t& out_gpu_bytes) {
        out_gpu_bytes = 0u;
        if (!initialized()) {
            return std::unexpected("D3D11MeshRenderer is not initialized");
        }
        const auto& src = ply.mesh;
        if (src.vertices.empty() || src.faces.empty()) {
            return std::unexpected("Cannot upload empty PLY mesh");
        }
        const std::size_t nv = src.vertices.size();
        const std::size_t nf = src.faces.size();
        if (nf > (std::numeric_limits<std::size_t>::max() / 3u)) {
            return std::unexpected("PLY face count overflows index buffer size");
        }
        const std::size_t idx_count = nf * 3u;
        if (nv > (std::numeric_limits<UINT>::max() / sizeof(GpuMeshVertex)) ||
            idx_count > (std::numeric_limits<UINT>::max() / sizeof(std::uint32_t))) {
            return std::unexpected("PLY mesh exceeds D3D11 32-bit buffer byte-width limit");
        }

        const bool has_normals = (src.normals.size() == nv);
        const bool has_uvs = (ply.has_uvs && src.uvs.size() == nv);
        const bool has_colors = (ply.has_vertex_colors && src.colors.size() == nv);

        std::vector<GpuMeshVertex> verts;
        verts.resize(nv);
        for (std::size_t i = 0u; i < nv; ++i) {
            const glm::vec3& p = src.vertices[i];
            const glm::vec3 n = has_normals ? src.normals[i] : glm::vec3(0.0f);
            const glm::vec2 uv = has_uvs ? src.uvs[i] : glm::vec2(0.0f);
            const std::uint32_t col = has_colors
                                          ? pack_rgba8(src.colors[i].r, src.colors[i].g, src.colors[i].b, 255u)
                                          : 0xFFFFFFFFu;
            verts[i] = GpuMeshVertex{
                .pos = {p.x, p.y, p.z},
                .normal = {n.x, n.y, n.z},
                .uv = {uv.x, uv.y},
                .rgba8 = col,
            };
        }

        std::vector<std::uint32_t> indices;
        indices.resize(idx_count);
        for (std::size_t i = 0u; i < nf; ++i) {
            const glm::uvec3& f = src.faces[i];
            if (static_cast<std::size_t>(f.x) >= nv ||
                static_cast<std::size_t>(f.y) >= nv ||
                static_cast<std::size_t>(f.z) >= nv) {
                return std::unexpected(std::format(
                    "PLY face {} references out-of-range vertex index ({}, {}, {}) >= {}",
                    i, f.x, f.y, f.z, nv));
            }
            indices[i * 3u + 0u] = f.x;
            indices[i * 3u + 1u] = f.y;
            indices[i * 3u + 2u] = f.z;
        }

        GpuBatch batch{};
        batch.index_count = static_cast<UINT>(indices.size());
        batch.texture_index = -1;
        batch.has_vertex_colors = has_colors;
        batch.world_transform = glm::dmat4(1.0);

        const UINT vb_bytes = static_cast<UINT>(verts.size() * sizeof(GpuMeshVertex));
        const UINT ib_bytes = static_cast<UINT>(indices.size() * sizeof(std::uint32_t));
        D3D11_BUFFER_DESC vb_desc{};
        vb_desc.ByteWidth = vb_bytes;
        vb_desc.Usage = D3D11_USAGE_IMMUTABLE;
        vb_desc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
        D3D11_SUBRESOURCE_DATA vb_init{.pSysMem = verts.data(), .SysMemPitch = 0u, .SysMemSlicePitch = 0u};
        HRESULT hr = device_->CreateBuffer(&vb_desc, &vb_init, &batch.vb);
        if (FAILED(hr)) {
            return std::unexpected("CreateBuffer(PLY VB) failed: " + format_hr(hr));
        }

        D3D11_BUFFER_DESC ib_desc{};
        ib_desc.ByteWidth = ib_bytes;
        ib_desc.Usage = D3D11_USAGE_IMMUTABLE;
        ib_desc.BindFlags = D3D11_BIND_INDEX_BUFFER;
        D3D11_SUBRESOURCE_DATA ib_init{.pSysMem = indices.data(), .SysMemPitch = 0u, .SysMemSlicePitch = 0u};
        hr = device_->CreateBuffer(&ib_desc, &ib_init, &batch.ib);
        if (FAILED(hr)) {
            return std::unexpected("CreateBuffer(PLY IB) failed: " + format_hr(hr));
        }

        batch.gpu_bytes = static_cast<std::size_t>(vb_bytes) + static_cast<std::size_t>(ib_bytes);
        GpuTile tile{};
        tile.gpu_bytes = batch.gpu_bytes;
        tile.batches.push_back(std::move(batch));

        const GpuTileHandle handle = next_handle_++;
        out_gpu_bytes = tile.gpu_bytes;
        resident_tile_gpu_bytes_ += tile.gpu_bytes;
        tiles_.emplace(handle, std::move(tile));
        return handle;
    }

    std::expected<GpuTileHandle, std::string> D3D11MeshRenderer::upload_tile(
        mesh::OsgbParsedTile&& tile,
        std::size_t& out_gpu_bytes) {
        out_gpu_bytes = 0u;
        if (!initialized()) {
            return std::unexpected("D3D11MeshRenderer is not initialized");
        }

        GpuTile gpu_tile{};
        gpu_tile.textures.reserve(tile.textures.size());
        for (const mesh::OsgbTexturePayload& tex : tile.textures) {
            auto uploaded = upload_texture(tex);
            if (!uploaded.has_value()) {
                return std::unexpected(std::move(uploaded.error()));
            }
            gpu_tile.gpu_bytes += uploaded->gpu_bytes;
            gpu_tile.textures.push_back(std::move(*uploaded));
        }

        gpu_tile.batches.reserve(tile.batches.size());
        std::vector<GpuMeshVertex> verts;
        for (std::size_t bi = 0u; bi < tile.batches.size(); ++bi) {
            const mesh::OsgbDrawBatch& src = tile.batches[bi];
            if (src.positions.empty() || src.indices.empty()) {
                continue;
            }
            if ((src.indices.size() % 3u) != 0u) {
                return std::unexpected(std::format(
                    "OSGB batch {} index count {} is not a multiple of 3", bi, src.indices.size()));
            }
            if (src.texture_index >= 0 &&
                static_cast<std::size_t>(src.texture_index) >= gpu_tile.textures.size()) {
                return std::unexpected(std::format(
                    "OSGB batch {} texture_index {} out of range ({} textures)",
                    bi, src.texture_index, gpu_tile.textures.size()));
            }
            const std::size_t nv = src.positions.size();
            const std::size_t ni = src.indices.size();
            if (nv > (std::numeric_limits<UINT>::max() / sizeof(GpuMeshVertex)) ||
                ni > (std::numeric_limits<UINT>::max() / sizeof(std::uint32_t))) {
                return std::unexpected(std::format(
                    "OSGB batch {} exceeds D3D11 32-bit buffer byte-width limit", bi));
            }
            for (std::size_t k = 0u; k < ni; ++k) {
                if (static_cast<std::size_t>(src.indices[k]) >= nv) {
                    return std::unexpected(std::format(
                        "OSGB batch {} index {} out of range ({} >= {})",
                        bi, k, src.indices[k], nv));
                }
            }

            const bool has_normals = (src.normals.size() == nv);
            const bool has_uvs = (src.uvs.size() == nv);
            const bool has_colors = (src.has_vertex_colors && src.colors.size() == nv);

            verts.resize(nv);
            for (std::size_t i = 0u; i < nv; ++i) {
                const glm::vec3& p = src.positions[i];
                const glm::vec3 n = has_normals ? src.normals[i] : glm::vec3(0.0f);
                const glm::vec2 uv = has_uvs ? src.uvs[i] : glm::vec2(0.0f);
                const std::uint32_t col = has_colors
                                              ? pack_rgba8(src.colors[i].r, src.colors[i].g, src.colors[i].b, src.colors[i].a)
                                              : 0xFFFFFFFFu;
                verts[i] = GpuMeshVertex{
                    .pos = {p.x, p.y, p.z},
                    .normal = {n.x, n.y, n.z},
                    .uv = {uv.x, uv.y},
                    .rgba8 = col,
                };
            }

            GpuBatch batch{};
            batch.index_count = static_cast<UINT>(ni);
            batch.texture_index = src.texture_index;
            batch.has_vertex_colors = has_colors;
            batch.world_transform = src.world_transform;

            const UINT vb_bytes = static_cast<UINT>(nv * sizeof(GpuMeshVertex));
            const UINT ib_bytes = static_cast<UINT>(ni * sizeof(std::uint32_t));
            D3D11_BUFFER_DESC vb_desc{};
            vb_desc.ByteWidth = vb_bytes;
            vb_desc.Usage = D3D11_USAGE_IMMUTABLE;
            vb_desc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
            D3D11_SUBRESOURCE_DATA vb_init{.pSysMem = verts.data(), .SysMemPitch = 0u, .SysMemSlicePitch = 0u};
            HRESULT hr = device_->CreateBuffer(&vb_desc, &vb_init, &batch.vb);
            if (FAILED(hr)) {
                return std::unexpected(std::format("CreateBuffer(OSGB VB {}) failed: {}", bi, format_hr(hr)));
            }

            D3D11_BUFFER_DESC ib_desc{};
            ib_desc.ByteWidth = ib_bytes;
            ib_desc.Usage = D3D11_USAGE_IMMUTABLE;
            ib_desc.BindFlags = D3D11_BIND_INDEX_BUFFER;
            D3D11_SUBRESOURCE_DATA ib_init{.pSysMem = src.indices.data(), .SysMemPitch = 0u, .SysMemSlicePitch = 0u};
            hr = device_->CreateBuffer(&ib_desc, &ib_init, &batch.ib);
            if (FAILED(hr)) {
                return std::unexpected(std::format("CreateBuffer(OSGB IB {}) failed: {}", bi, format_hr(hr)));
            }

            batch.gpu_bytes = static_cast<std::size_t>(vb_bytes) + static_cast<std::size_t>(ib_bytes);
            gpu_tile.gpu_bytes += batch.gpu_bytes;
            gpu_tile.batches.push_back(std::move(batch));
        }

        const GpuTileHandle handle = next_handle_++;
        out_gpu_bytes = gpu_tile.gpu_bytes;
        resident_tile_gpu_bytes_ += gpu_tile.gpu_bytes;
        tiles_.emplace(handle, std::move(gpu_tile));
        return handle;
    }

    void D3D11MeshRenderer::release_tile(const GpuTileHandle handle) {
        const auto it = tiles_.find(handle);
        if (it == tiles_.end()) {
            return;
        }
        if (resident_tile_gpu_bytes_ >= it->second.gpu_bytes) {
            resident_tile_gpu_bytes_ -= it->second.gpu_bytes;
        } else {
            resident_tile_gpu_bytes_ = 0u;
        }
        tiles_.erase(it);
    }

    void D3D11MeshRenderer::release_all_tiles() {
        tiles_.clear();
        resident_tile_gpu_bytes_ = 0u;
    }

    bool D3D11MeshRenderer::render(
        const MeshCameraParams& cam,
        const MeshRenderSettings& settings,
        const std::span<const OsgbDrawItem> draws,
        std::string& error_out) {
        last_rendered_triangles_ = 0u;
        if (!ensure_targets(cam.width, cam.height, error_out)) {
            return false;
        }

        ScopedD3D11StateGuard state_guard(context_.Get());

        ID3D11RenderTargetView* target_rtv = (sample_count_ > 1u) ? msaa_rtv_.Get() : direct_rtv_.Get();
        const float clear_rgba[4] = {settings.bg_rgb[0], settings.bg_rgb[1], settings.bg_rgb[2], 1.0f};
        context_->OMSetRenderTargets(1u, &target_rtv, dsv_.Get());
        context_->ClearRenderTargetView(target_rtv, clear_rgba);
        context_->ClearDepthStencilView(dsv_.Get(), D3D11_CLEAR_DEPTH, 0.0f, 0u);

        D3D11_VIEWPORT vp{};
        vp.TopLeftX = 0.0f;
        vp.TopLeftY = 0.0f;
        vp.Width = static_cast<float>(cam.width);
        vp.Height = static_cast<float>(cam.height);
        vp.MinDepth = 0.0f;
        vp.MaxDepth = 1.0f;
        context_->RSSetViewports(1u, &vp);

        // Update per-frame constant buffer.
        const glm::dmat3 r_w2c = detail::w2c_row_major_to_dmat3(cam.r_w2c);
        const glm::dmat3 r_c2w = glm::transpose(r_w2c);
        FrameConstants frame_cb{};
        frame_cb.display_mode = static_cast<int>(settings.display_mode);
        store_dmat3_rows(r_c2w, frame_cb.r_c2w_row0, frame_cb.r_c2w_row1, frame_cb.r_c2w_row2);
        {
            D3D11_MAPPED_SUBRESOURCE mapped{};
            const HRESULT hr = context_->Map(cb_frame_.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped);
            if (FAILED(hr) || !mapped.pData) {
                error_out = "Map(cb_frame) failed: " + format_hr(hr);
                return false;
            }
            std::memcpy(mapped.pData, &frame_cb, sizeof(frame_cb));
            context_->Unmap(cb_frame_.Get(), 0u);
        }

        context_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        context_->IASetInputLayout(input_layout_.Get());
        context_->VSSetShader(vs_.Get(), nullptr, 0u);
        ID3D11Buffer* cbs[2] = {cb_frame_.Get(), cb_batch_.Get()};
        context_->VSSetConstantBuffers(0u, 2u, cbs);
        context_->PSSetConstantBuffers(0u, 2u, cbs);
        ID3D11SamplerState* samp = sampler_aniso_.Get();
        context_->PSSetSamplers(0u, 1u, &samp);

        const float blend_zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        auto draw_pass = [&](const bool wireframe) -> bool {
            context_->PSSetShader(wireframe ? ps_wire_.Get() : ps_main_.Get(), nullptr, 0u);
            context_->OMSetDepthStencilState(
                wireframe ? dss_reversed_z_readonly_.Get() : dss_reversed_z_.Get(), 0u);
            context_->OMSetBlendState(
                wireframe ? bs_wire_alpha_.Get() : bs_opaque_.Get(), blend_zero, 0xFFFFFFFFu);
            ID3D11RasterizerState* rs = wireframe
                                            ? (settings.backface_culling ? rs_wire_cull_back_.Get() : rs_wire_cull_none_.Get())
                                            : (settings.backface_culling ? rs_solid_cull_back_.Get() : rs_solid_cull_none_.Get());
            context_->RSSetState(rs);

            const UINT stride = sizeof(GpuMeshVertex);
            const UINT offset = 0u;
            for (const OsgbDrawItem& item : draws) {
                const auto it = tiles_.find(item.gpu_handle);
                if (it == tiles_.end()) {
                    continue;
                }
                const GpuTile& tile = it->second;
                for (const GpuBatch& batch : tile.batches) {
                    if (!batch.vb || !batch.ib || batch.index_count == 0u) {
                        continue;
                    }
                    const glm::mat4 clip_mat = build_tile_clip_matrix(cam, batch.world_transform);
                    const glm::mat4 cam_mat = build_tile_cam_matrix(cam, batch.world_transform);
                    const glm::dmat3 tile_rot(batch.world_transform);
                    const glm::dmat3 tile_norm = normal_matrix_3x3(tile_rot);
                    const glm::dmat3 cam_norm = normal_matrix_3x3(r_w2c * tile_rot);

                    BatchConstants bcb{};
                    std::memcpy(bcb.clip_mat, &clip_mat[0][0], sizeof(bcb.clip_mat));
                    std::memcpy(bcb.cam_mat, &cam_mat[0][0], sizeof(bcb.cam_mat));
                    store_dmat3_rows(tile_norm, bcb.tile_rot_inv_t_row0, bcb.tile_rot_inv_t_row1, bcb.tile_rot_inv_t_row2);
                    store_dmat3_rows(cam_norm, bcb.cam_rot_inv_t_row0, bcb.cam_rot_inv_t_row1, bcb.cam_rot_inv_t_row2);

                    ID3D11ShaderResourceView* tex_srv = nullptr;
                    if (!wireframe && batch.texture_index >= 0 &&
                        static_cast<std::size_t>(batch.texture_index) < tile.textures.size()) {
                        tex_srv = tile.textures[static_cast<std::size_t>(batch.texture_index)].srv.Get();
                    }
                    bcb.has_texture = (tex_srv != nullptr) ? 1 : 0;
                    bcb.has_vertex_color = batch.has_vertex_colors ? 1 : 0;
                    bcb.lod_depth = item.lod_depth;

                    D3D11_MAPPED_SUBRESOURCE mapped{};
                    const HRESULT hr = context_->Map(cb_batch_.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped);
                    if (FAILED(hr) || !mapped.pData) {
                        error_out = "Map(cb_batch) failed: " + format_hr(hr);
                        return false;
                    }
                    std::memcpy(mapped.pData, &bcb, sizeof(bcb));
                    context_->Unmap(cb_batch_.Get(), 0u);

                    ID3D11Buffer* vb_ptr = batch.vb.Get();
                    context_->IASetVertexBuffers(0u, 1u, &vb_ptr, &stride, &offset);
                    context_->IASetIndexBuffer(batch.ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
                    if (!wireframe) {
                        context_->PSSetShaderResources(0u, 1u, &tex_srv);
                    }
                    context_->DrawIndexed(batch.index_count, 0u, 0);
                    if (!wireframe) {
                        last_rendered_triangles_ += static_cast<std::size_t>(batch.index_count / 3u);
                    }
                }
            }
            return true;
        };

        if (!draw_pass(false)) {
            return false;
        }
        if (settings.wireframe_overlay) {
            if (!draw_pass(true)) {
                return false;
            }
        }

        if (sample_count_ > 1u) {
            context_->ResolveSubresource(
                resolved_tex_.Get(), 0u, msaa_color_tex_.Get(), 0u, DXGI_FORMAT_R8G8B8A8_UNORM);
        }
        return true;
    }

    bool D3D11MeshRenderer::readback_rgba8(
        std::vector<std::uint8_t>& out_rgba,
        int& out_w,
        int& out_h) const {
        if (!valid() || !device_ || !context_ || !resolved_tex_) {
            return false;
        }

        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = static_cast<UINT>(width_);
        desc.Height = static_cast<UINT>(height_);
        desc.MipLevels = 1u;
        desc.ArraySize = 1u;
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.SampleDesc.Count = 1u;
        desc.SampleDesc.Quality = 0u;
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = 0u;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;

        Microsoft::WRL::ComPtr<ID3D11Texture2D> staging;
        if (FAILED(device_->CreateTexture2D(&desc, nullptr, &staging)) || !staging) {
            return false;
        }

        D3D11_BOX src_box{};
        src_box.left = 0u;
        src_box.top = 0u;
        src_box.front = 0u;
        src_box.right = static_cast<UINT>(width_);
        src_box.bottom = static_cast<UINT>(height_);
        src_box.back = 1u;
        context_->CopySubresourceRegion(
            staging.Get(), 0u, 0u, 0u, 0u, resolved_tex_.Get(), 0u, &src_box);

        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(context_->Map(staging.Get(), 0u, D3D11_MAP_READ, 0u, &mapped)) || !mapped.pData) {
            return false;
        }

        const std::size_t row_bytes = static_cast<std::size_t>(width_) * 4u;
        out_rgba.resize(row_bytes * static_cast<std::size_t>(height_));
        const auto* src = static_cast<const std::uint8_t*>(mapped.pData);
        for (int y = 0; y < height_; ++y) {
            std::memcpy(
                out_rgba.data() + static_cast<std::size_t>(y) * row_bytes,
                src + static_cast<std::size_t>(y) * mapped.RowPitch,
                row_bytes);
        }
        context_->Unmap(staging.Get(), 0u);
        out_w = width_;
        out_h = height_;
        return true;
    }

    bool D3D11MeshRenderer::save_screenshot_png(
        const std::filesystem::path& path,
        std::string& error_out) const {
        if (path.empty()) {
            error_out = "Screenshot output path is empty";
            return false;
        }
        std::vector<std::uint8_t> rgba;
        int w = 0;
        int h = 0;
        if (!readback_rgba8(rgba, w, h) || w <= 0 || h <= 0) {
            error_out = "Failed to read back rendered mesh viewport";
            return false;
        }
        if (const auto parent = path.parent_path(); !parent.empty()) {
            std::error_code ec;
            core::native_fs::create_directories(parent, ec);
            if (ec) {
                error_out = std::format(
                    "Failed to create screenshot directory '{}': {}",
                    core::path_to_utf8(parent),
                    ec.message());
                return false;
            }
        }
        return core::image_codecs::write_png(
            path, rgba.data(), w, h, 4, 8, 6, std::nullopt, error_out);
    }

} // namespace geosun::splat::gui
