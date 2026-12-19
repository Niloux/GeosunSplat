/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <Windows.h>
#include <cuda_runtime.h>
#include <d3d11.h>
#include <wrl/client.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace geosun::splat::gui {

    struct HostConfig {
        std::wstring title = L"Geosun Splat";
        int width = 1520;
        int height = 960;
        bool vsync = true;
        bool start_maximized = false;
    };

    class D3D11Host;

    // Zero-copy CUDA -> D3D11 RGBA8 texture for viewport and comparison images.
    class CudaD3D11Texture {
    public:
        CudaD3D11Texture() = default;
        ~CudaD3D11Texture();

        CudaD3D11Texture(const CudaD3D11Texture&) = delete;
        CudaD3D11Texture& operator=(const CudaD3D11Texture&) = delete;
        CudaD3D11Texture(CudaD3D11Texture&& other) noexcept;
        CudaD3D11Texture& operator=(CudaD3D11Texture&& other) noexcept;

        // Ensure texture + CUDA staging buffer + interop resource match width x height.
        bool ensureSize(ID3D11Device* device, int width, int height);
        void reset();

        // Linear CUDA uchar4 buffer [width * height] -> D3D11 texture on `stream`.
        // Caller should synchronize `stream` after unmapping (or call unmapAndSync) before D3D11 draws it.
        uchar4* deviceStagingPtr() const noexcept { return d_staging_; }
        bool uploadFromStaging(cudaStream_t stream);

        // Upload tightly packed host RGBA8 bytes into D3D11 texture directly.
        bool uploadHostRgba8(ID3D11Device* device, int width, int height, const uint8_t* rgba);

        // Read back current CUDA staging RGBA8 buffer to host memory (for PNG screenshot export).
        bool readbackRgba8(std::vector<uint8_t>& out_rgba, int& out_w, int& out_h) const;

        ID3D11ShaderResourceView* srv() const noexcept { return srv_.Get(); }
        void* imguiTexId() const noexcept { return reinterpret_cast<void*>(srv_.Get()); }
        int width() const noexcept { return width_; }
        int height() const noexcept { return height_; }
        bool valid() const noexcept { return srv_ != nullptr && width_ > 0 && height_ > 0; }

    private:
        int width_ = 0;
        int height_ = 0;
        Microsoft::WRL::ComPtr<ID3D11Texture2D> texture_;
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv_;
        Microsoft::WRL::ComPtr<ID3D11DeviceContext> fallback_ctx_;
        cudaGraphicsResource_t cuda_res_ = nullptr;
        uchar4* d_staging_ = nullptr;
        uchar4* h_fallback_ = nullptr;
        size_t staging_pixels_ = 0;
        bool registered_ = false;
    };

    class D3D11Host {
    public:
        using DropCallback = std::function<void(const std::vector<std::filesystem::path>&)>;
        using FrameCallback = std::function<void(float dt_seconds, float dpi_scale)>;
        using MinimizedTickCallback = std::function<void(float dt_seconds)>;
        using CloseCheckCallback = std::function<bool()>;

        D3D11Host() = default;
        ~D3D11Host();

        D3D11Host(const D3D11Host&) = delete;
        D3D11Host& operator=(const D3D11Host&) = delete;

        bool create(const HostConfig& cfg);
        void shutdown();

        int run(const FrameCallback& on_frame);

        void setDropCallback(DropCallback cb) { on_drop_ = std::move(cb); }
        void setMinimizedTickCallback(MinimizedTickCallback cb) { on_minimized_tick_ = std::move(cb); }
        void setCloseCheckCallback(CloseCheckCallback cb) { on_close_check_ = std::move(cb); }
        void requestClose();
        void minimizeWindow();
        void toggleMaximizeWindow();
        bool isMaximized() const noexcept;
        void windowRestoredSize(int& w, int& h) const noexcept;
        void setTitleBarHitRegion(int height_px, std::vector<RECT> interactive_rects, bool drag_enabled = true);
        void setTitle(const std::wstring& title);

        HWND hwnd() const noexcept { return hwnd_; }
        ID3D11Device* device() const noexcept { return device_.Get(); }
        ID3D11DeviceContext* context() const noexcept { return context_.Get(); }
        ID3D11SamplerState* pointSampler() const noexcept { return point_sampler_.Get(); }
        float dpiScale() const noexcept { return dpi_scale_; }
        bool vsync() const noexcept { return vsync_; }
        void setVsync(bool enabled) noexcept { vsync_ = enabled; }

        // Native Windows COM file/folder pickers.
        static std::filesystem::path pickFolder(HWND owner, const wchar_t* title);
        static std::filesystem::path pickOpenFile(HWND owner, const wchar_t* title, const wchar_t* filter_desc, const wchar_t* filter_spec);
        static std::filesystem::path pickSaveFile(HWND owner, const wchar_t* title, const wchar_t* filter_desc, const wchar_t* filter_spec, const wchar_t* default_ext, const wchar_t* default_name);

    private:
        static LRESULT CALLBACK wndProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);
        LRESULT handleMessage(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);

        bool createDeviceD3D();
        void cleanupDeviceD3D();
        void createRenderTarget();
        void cleanupRenderTarget();
        void resizeSwapChain(UINT width, UINT height);

        HWND hwnd_ = nullptr;
        WNDCLASSEXW wc_{};
        Microsoft::WRL::ComPtr<ID3D11Device> device_;
        Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
        Microsoft::WRL::ComPtr<IDXGISwapChain> swap_chain_;
        Microsoft::WRL::ComPtr<ID3D11RenderTargetView> rtv_;
        Microsoft::WRL::ComPtr<ID3D11SamplerState> point_sampler_;

        bool swap_chain_occluded_ = false;
        UINT pending_width_ = 0;
        UINT pending_height_ = 0;
        float dpi_scale_ = 1.0f;
        bool vsync_ = true;
        bool com_initialized_ = false;
        bool imgui_initialized_ = false;

        DropCallback on_drop_;
        MinimizedTickCallback on_minimized_tick_;
        CloseCheckCallback on_close_check_;

        int titlebar_height_px_ = 0;
        std::vector<RECT> titlebar_interactive_rects_;
        bool titlebar_drag_enabled_ = true;
    };

} // namespace geosun::splat::gui
