/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/d3d11_host.hpp"

#include "core/logger.hpp"
#include "core/path_utils.hpp"

#include <cuda_d3d11_interop.h>
#include <dwmapi.h>
#include <dxgi.h>
#include <imgui.h>
#include <imgui_impl_dx11.h>
#include <imgui_impl_win32.h>
#include <implot.h>
#include <shellapi.h>
#include <shobjidl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <utility>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

#ifndef DWMWA_USE_IMMERSIVE_DARK_MODE
#define DWMWA_USE_IMMERSIVE_DARK_MODE 20
#endif
#ifndef DWMWA_WINDOW_CORNER_PREFERENCE
#define DWMWA_WINDOW_CORNER_PREFERENCE 33
#endif
#ifndef DWMWA_BORDER_COLOR
#define DWMWA_BORDER_COLOR 34
#endif

namespace geosun::splat::gui {

    namespace {
        constexpr wchar_t kWindowClassName[] = L"GeosunSplatWindowClass";

        float queryWindowDpiScale(HWND hwnd) {
            const UINT dpi = GetDpiForWindow(hwnd);
            return dpi > 0 ? static_cast<float>(dpi) / 96.0f : 1.0f;
        }
    } // namespace

    CudaD3D11Texture::~CudaD3D11Texture() {
        reset();
    }

    CudaD3D11Texture::CudaD3D11Texture(CudaD3D11Texture&& other) noexcept
        : width_(std::exchange(other.width_, 0)),
          height_(std::exchange(other.height_, 0)),
          tex_width_(std::exchange(other.tex_width_, 0)),
          tex_height_(std::exchange(other.tex_height_, 0)),
          alloc_count_(std::exchange(other.alloc_count_, 0)),
          texture_(std::move(other.texture_)),
          srv_(std::move(other.srv_)),
          d3d_ctx_(std::move(other.d3d_ctx_)),
          d_staging_(std::exchange(other.d_staging_, nullptr)),
          h_pinned_(std::exchange(other.h_pinned_, nullptr)),
          staging_pixels_(std::exchange(other.staging_pixels_, 0)) {}

    CudaD3D11Texture& CudaD3D11Texture::operator=(CudaD3D11Texture&& other) noexcept {
        if (this != &other) {
            reset();
            width_ = std::exchange(other.width_, 0);
            height_ = std::exchange(other.height_, 0);
            tex_width_ = std::exchange(other.tex_width_, 0);
            tex_height_ = std::exchange(other.tex_height_, 0);
            alloc_count_ = std::exchange(other.alloc_count_, 0);
            texture_ = std::move(other.texture_);
            srv_ = std::move(other.srv_);
            d3d_ctx_ = std::move(other.d3d_ctx_);
            d_staging_ = std::exchange(other.d_staging_, nullptr);
            h_pinned_ = std::exchange(other.h_pinned_, nullptr);
            staging_pixels_ = std::exchange(other.staging_pixels_, 0);
        }
        return *this;
    }

    void CudaD3D11Texture::reset() {
        if (d_staging_ != nullptr) {
            cudaFree(d_staging_);
            d_staging_ = nullptr;
            staging_pixels_ = 0;
        }
        if (h_pinned_ != nullptr) {
            cudaFreeHost(h_pinned_);
            h_pinned_ = nullptr;
        }
        d3d_ctx_.Reset();
        srv_.Reset();
        texture_.Reset();
        width_ = 0;
        height_ = 0;
        tex_width_ = 0;
        tex_height_ = 0;
    }

    bool CudaD3D11Texture::ensureSize(ID3D11Device* device, const int width, const int height) {
        if (!device || width <= 0 || height <= 0)
            return false;
        if (width <= tex_width_ && height <= tex_height_ && texture_ && srv_ && d3d_ctx_ &&
            d_staging_ != nullptr && h_pinned_ != nullptr) {
            width_ = width;
            height_ = height;
            return true;
        }

        auto bucket128 = [](const int v) { return ((v + 127) / 128) * 128; };
        const int alloc_w = std::max(bucket128(width), tex_width_);
        const int alloc_h = std::max(bucket128(height), tex_height_);
        reset();
        ++alloc_count_;

        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = static_cast<UINT>(alloc_w);
        desc.Height = static_cast<UINT>(alloc_h);
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.SampleDesc.Count = 1;
        desc.SampleDesc.Quality = 0;
        desc.Usage = D3D11_USAGE_DYNAMIC;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;

        if (FAILED(device->CreateTexture2D(&desc, nullptr, &texture_))) {
            LOG_ERROR("Failed to create D3D11 dynamic texture {}x{}", alloc_w, alloc_h);
            reset();
            return false;
        }

        D3D11_SHADER_RESOURCE_VIEW_DESC srv_desc{};
        srv_desc.Format = desc.Format;
        srv_desc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        srv_desc.Texture2D.MipLevels = 1;
        if (FAILED(device->CreateShaderResourceView(texture_.Get(), &srv_desc, &srv_))) {
            LOG_ERROR("Failed to create D3D11 SRV {}x{}", alloc_w, alloc_h);
            reset();
            return false;
        }

        const size_t pixels = static_cast<size_t>(alloc_w) * static_cast<size_t>(alloc_h);
        if (const cudaError_t err = cudaMalloc(&d_staging_, pixels * sizeof(uchar4)); err != cudaSuccess) {
            LOG_ERROR("cudaMalloc staging {}x{} failed: {}", alloc_w, alloc_h, cudaGetErrorString(err));
            reset();
            return false;
        }
        if (const cudaError_t host_err = cudaMallocHost(&h_pinned_, pixels * sizeof(uchar4));
            host_err != cudaSuccess) {
            LOG_ERROR("cudaMallocHost pinned {}x{} failed: {}", alloc_w, alloc_h, cudaGetErrorString(host_err));
            reset();
            return false;
        }
        staging_pixels_ = pixels;
        device->GetImmediateContext(&d3d_ctx_);

        tex_width_ = alloc_w;
        tex_height_ = alloc_h;
        width_ = width;
        height_ = height;
        return true;
    }

    bool CudaD3D11Texture::uploadFromStaging(cudaStream_t stream) {
        if (!d_staging_ || !h_pinned_ || !d3d_ctx_ || !texture_ || width_ <= 0 || height_ <= 0)
            return false;

        // Avoid cudaGraphicsMapResources/UnmapResources WDDM cross-engine fence stalls during
        // concurrent CUDA training: transfer RGBA8 via async PCIe DMA to pinned host memory and
        // rename the dynamic D3D11 texture with D3D11_MAP_WRITE_DISCARD.
        const size_t row_bytes = static_cast<size_t>(width_) * sizeof(uchar4);
        const size_t bytes = row_bytes * static_cast<size_t>(height_);
        if (const cudaError_t err = cudaMemcpyAsync(h_pinned_, d_staging_, bytes, cudaMemcpyDeviceToHost, stream);
            err != cudaSuccess) {
            LOG_ERROR("Pinned D3D11 staging D2H memcpy failed: {}", cudaGetErrorString(err));
            return false;
        }
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            LOG_ERROR("Pinned D3D11 staging sync failed: {}", cudaGetErrorString(err));
            return false;
        }

        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(d3d_ctx_->Map(texture_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)) || !mapped.pData) {
            LOG_ERROR("D3D11 Map(WRITE_DISCARD) failed for {}x{}", width_, height_);
            return false;
        }
        auto* dst = static_cast<uint8_t*>(mapped.pData);
        const auto* src = reinterpret_cast<const uint8_t*>(h_pinned_);
        if (mapped.RowPitch == row_bytes) {
            std::memcpy(dst, src, bytes);
        } else {
            for (int y = 0; y < height_; ++y) {
                std::memcpy(dst + static_cast<size_t>(y) * mapped.RowPitch,
                            src + static_cast<size_t>(y) * row_bytes,
                            row_bytes);
            }
        }
        d3d_ctx_->Unmap(texture_.Get(), 0);
        return true;
    }

    bool CudaD3D11Texture::uploadHostRgba8(ID3D11Device* device, const int width, const int height, const uint8_t* rgba) {
        if (!device || !rgba || width <= 0 || height <= 0)
            return false;

        if (width > tex_width_ || height > tex_height_ || !texture_ || !srv_ || !d3d_ctx_) {
            const int alloc_w = std::max(width, tex_width_);
            const int alloc_h = std::max(height, tex_height_);
            reset();
            ++alloc_count_;
            D3D11_TEXTURE2D_DESC desc{};
            desc.Width = static_cast<UINT>(alloc_w);
            desc.Height = static_cast<UINT>(alloc_h);
            desc.MipLevels = 1;
            desc.ArraySize = 1;
            desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            desc.SampleDesc.Count = 1;
            desc.Usage = D3D11_USAGE_DYNAMIC;
            desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;

            if (FAILED(device->CreateTexture2D(&desc, nullptr, &texture_))) {
                reset();
                return false;
            }
            D3D11_SHADER_RESOURCE_VIEW_DESC srv_desc{};
            srv_desc.Format = desc.Format;
            srv_desc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            srv_desc.Texture2D.MipLevels = 1;
            if (FAILED(device->CreateShaderResourceView(texture_.Get(), &srv_desc, &srv_))) {
                reset();
                return false;
            }
            device->GetImmediateContext(&d3d_ctx_);
            tex_width_ = alloc_w;
            tex_height_ = alloc_h;
        }

        width_ = width;
        height_ = height;
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(d3d_ctx_->Map(texture_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)) || !mapped.pData) {
            return false;
        }
        const size_t row_bytes = static_cast<size_t>(width) * 4u;
        auto* dst = static_cast<uint8_t*>(mapped.pData);
        if (mapped.RowPitch == row_bytes) {
            std::memcpy(dst, rgba, row_bytes * static_cast<size_t>(height));
        } else {
            for (int y = 0; y < height; ++y) {
                std::memcpy(dst + static_cast<size_t>(y) * mapped.RowPitch,
                            rgba + static_cast<size_t>(y) * row_bytes,
                            row_bytes);
            }
        }
        d3d_ctx_->Unmap(texture_.Get(), 0);
        return true;
    }

    bool CudaD3D11Texture::readbackRgba8(std::vector<uint8_t>& out_rgba, int& out_w, int& out_h) const {
        if (!d_staging_ || width_ <= 0 || height_ <= 0)
            return false;
        const size_t bytes = static_cast<size_t>(width_) * static_cast<size_t>(height_) * sizeof(uchar4);
        out_rgba.resize(bytes);
        if (const cudaError_t err = cudaMemcpy(out_rgba.data(), d_staging_, bytes, cudaMemcpyDeviceToHost);
            err != cudaSuccess) {
            LOG_ERROR("readbackRgba8 cudaMemcpy failed: {}", cudaGetErrorString(err));
            return false;
        }
        out_w = width_;
        out_h = height_;
        return true;
    }

    D3D11Host::~D3D11Host() {
        shutdown();
    }

    bool D3D11Host::create(const HostConfig& cfg) {
        vsync_ = cfg.vsync;

        const HRESULT com_hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        com_initialized_ = SUCCEEDED(com_hr);

        ImGui_ImplWin32_EnableDpiAwareness();

        wc_ = {};
        wc_.cbSize = sizeof(WNDCLASSEXW);
        wc_.style = CS_CLASSDC;
        wc_.lpfnWndProc = &D3D11Host::wndProc;
        wc_.hInstance = GetModuleHandleW(nullptr);
        wc_.hIcon = static_cast<HICON>(LoadImageW(
            wc_.hInstance, L"IDI_ICON1", IMAGE_ICON,
            GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON),
            LR_DEFAULTCOLOR | LR_SHARED));
        wc_.hIconSm = static_cast<HICON>(LoadImageW(
            wc_.hInstance, L"IDI_ICON1", IMAGE_ICON,
            GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON),
            LR_DEFAULTCOLOR | LR_SHARED));
        wc_.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
        wc_.lpszClassName = kWindowClassName;
        class_registered_ = (RegisterClassExW(&wc_) != 0);

        const float main_scale = ImGui_ImplWin32_GetDpiScaleForMonitor(
            MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY));

        const int init_w = static_cast<int>(static_cast<float>(cfg.width) * main_scale);
        const int init_h = static_cast<int>(static_cast<float>(cfg.height) * main_scale);

        hwnd_ = CreateWindowExW(
            WS_EX_ACCEPTFILES,
            kWindowClassName,
            cfg.title.c_str(),
            WS_OVERLAPPEDWINDOW,
            CW_USEDEFAULT, CW_USEDEFAULT,
            init_w, init_h,
            nullptr, nullptr, wc_.hInstance, this);
        if (!hwnd_) {
            LOG_ERROR("CreateWindowExW failed");
            return false;
        }

        const BOOL dark_mode = TRUE;
        DwmSetWindowAttribute(hwnd_, DWMWA_USE_IMMERSIVE_DARK_MODE, &dark_mode, sizeof(dark_mode));

        const DWORD corner_pref = 2; // DWMWCP_ROUND on Windows 11
        DwmSetWindowAttribute(hwnd_, DWMWA_WINDOW_CORNER_PREFERENCE, &corner_pref, sizeof(corner_pref));
        const COLORREF border_col = RGB(38, 42, 51);
        DwmSetWindowAttribute(hwnd_, DWMWA_BORDER_COLOR, &border_col, sizeof(border_col));

        const MARGINS margins{0, 0, 1, 0};
        DwmExtendFrameIntoClientArea(hwnd_, &margins);
        SetWindowPos(hwnd_, nullptr, 0, 0, 0, 0,
                     SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);

        if (!createDeviceD3D()) {
            cleanupDeviceD3D();
            DestroyWindow(hwnd_);
            hwnd_ = nullptr;
            if (class_registered_) {
                UnregisterClassW(kWindowClassName, wc_.hInstance);
                class_registered_ = false;
            }
            return false;
        }

        dpi_scale_ = queryWindowDpiScale(hwnd_);

        ShowWindow(hwnd_, cfg.start_maximized ? SW_SHOWMAXIMIZED : SW_SHOWDEFAULT);
        UpdateWindow(hwnd_);

        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImPlot::CreateContext();

        ImGuiIO& io = ImGui::GetIO();
#ifdef ImGuiConfigFlags_DockingEnable
        io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
#endif
        io.IniFilename = nullptr; // Clean deterministic Graphite Neutral layout

        ImGui_ImplWin32_Init(hwnd_);
        ImGui_ImplDX11_Init(device_.Get(), context_.Get());
        imgui_initialized_ = true;
        return true;
    }

    void D3D11Host::shutdown() {
        if (imgui_initialized_) {
            ImGui_ImplDX11_Shutdown();
            ImGui_ImplWin32_Shutdown();
            ImPlot::DestroyContext();
            ImGui::DestroyContext();
            imgui_initialized_ = false;
        }
        cleanupDeviceD3D();
        if (hwnd_) {
            captureWindowPlacement();
            DestroyWindow(hwnd_);
            hwnd_ = nullptr;
        }
        if (class_registered_) {
            UnregisterClassW(kWindowClassName, wc_.hInstance);
            class_registered_ = false;
        }
        if (com_initialized_) {
            CoUninitialize();
            com_initialized_ = false;
        }
    }

    void D3D11Host::requestClose() {
        if (hwnd_)
            PostMessageW(hwnd_, WM_CLOSE, 0, 0);
    }

    void D3D11Host::minimizeWindow() {
        if (hwnd_)
            ShowWindow(hwnd_, SW_MINIMIZE);
    }

    void D3D11Host::toggleMaximizeWindow() {
        if (hwnd_)
            ShowWindow(hwnd_, IsZoomed(hwnd_) ? SW_RESTORE : SW_MAXIMIZE);
    }

    void D3D11Host::captureWindowPlacement() noexcept {
        if (!hwnd_ || !IsWindow(hwnd_))
            return;
        WINDOWPLACEMENT wp{};
        wp.length = sizeof(WINDOWPLACEMENT);
        if (GetWindowPlacement(hwnd_, &wp)) {
            cached_maximized_ =
                (wp.showCmd == SW_SHOWMAXIMIZED) ||
                (wp.showCmd == SW_SHOWMINIMIZED && (wp.flags & WPF_RESTORETOMAXIMIZED) != 0);
            const float s = std::max(0.5f, dpi_scale_);
            const int rw = static_cast<int>(std::lround(static_cast<float>(wp.rcNormalPosition.right - wp.rcNormalPosition.left) / s));
            const int rh = static_cast<int>(std::lround(static_cast<float>(wp.rcNormalPosition.bottom - wp.rcNormalPosition.top) / s));
            if (rw >= 640 && rh >= 480) {
                cached_restored_w_ = rw;
                cached_restored_h_ = rh;
            }
        } else {
            cached_maximized_ = (IsZoomed(hwnd_) != FALSE);
        }
    }

    bool D3D11Host::isMaximized() const noexcept {
        if (hwnd_ != nullptr && IsWindow(hwnd_))
            return IsZoomed(hwnd_) != FALSE;
        return cached_maximized_;
    }

    void D3D11Host::windowRestoredSize(int& w, int& h) const noexcept {
        if (hwnd_ != nullptr && IsWindow(hwnd_)) {
            WINDOWPLACEMENT wp{};
            wp.length = sizeof(WINDOWPLACEMENT);
            if (GetWindowPlacement(hwnd_, &wp)) {
                const float s = std::max(0.5f, dpi_scale_);
                const int rw = static_cast<int>(std::lround(static_cast<float>(wp.rcNormalPosition.right - wp.rcNormalPosition.left) / s));
                const int rh = static_cast<int>(std::lround(static_cast<float>(wp.rcNormalPosition.bottom - wp.rcNormalPosition.top) / s));
                if (rw >= 640 && rh >= 480) {
                    w = rw;
                    h = rh;
                    return;
                }
            }
        }
        if (cached_restored_w_ >= 640 && cached_restored_h_ >= 480) {
            w = cached_restored_w_;
            h = cached_restored_h_;
        }
    }

    void D3D11Host::setTitleBarHitRegion(int height_px, std::vector<RECT> interactive_rects, bool drag_enabled) {
        titlebar_height_px_ = std::max(0, height_px);
        titlebar_interactive_rects_ = std::move(interactive_rects);
        titlebar_drag_enabled_ = drag_enabled;
    }

    void D3D11Host::setTitle(const std::wstring& title) {
        if (hwnd_)
            SetWindowTextW(hwnd_, title.c_str());
    }

    int D3D11Host::run(const FrameCallback& on_frame) {
        using clock = std::chrono::steady_clock;
        auto last_time = clock::now();

        bool done = false;
        while (!done) {
            MSG msg{};
            while (PeekMessageW(&msg, nullptr, 0U, 0U, PM_REMOVE)) {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
                if (msg.message == WM_QUIT)
                    done = true;
            }
            if (done)
                break;

            const bool minimized = (IsIconic(hwnd_) != 0);
            const bool occluded = swap_chain_occluded_ && swap_chain_->Present(0, DXGI_PRESENT_TEST) == DXGI_STATUS_OCCLUDED;
            if (minimized || occluded) {
                const auto now = clock::now();
                const float dt = std::clamp(
                    std::chrono::duration<float>(now - last_time).count(), 1.0e-4f, 0.25f);
                last_time = now;
                if (on_minimized_tick_)
                    on_minimized_tick_(dt);
                Sleep(minimized ? 100 : 10);
                continue;
            }
            swap_chain_occluded_ = false;

            if (pending_width_ != 0 && pending_height_ != 0) {
                resizeSwapChain(pending_width_, pending_height_);
                pending_width_ = 0;
                pending_height_ = 0;
            }

            const auto now = clock::now();
            const float dt = std::clamp(
                std::chrono::duration<float>(now - last_time).count(), 1.0e-4f, 0.25f);
            last_time = now;

            if (on_pre_frame_)
                on_pre_frame_(dpi_scale_);

            ImGui_ImplDX11_NewFrame();
            ImGui_ImplWin32_NewFrame();
            ImGui::NewFrame();

            if (on_frame)
                on_frame(dt, dpi_scale_);

            ImGui::Render();
            const float clear_rgba[4] = {0.051f, 0.059f, 0.067f, 1.0f}; // #0D0F11
            if (rtv_) {
                ID3D11RenderTargetView* rtv_ptr = rtv_.Get();
                context_->OMSetRenderTargets(1, &rtv_ptr, nullptr);
                context_->ClearRenderTargetView(rtv_ptr, clear_rgba);
                ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
            }

            const HRESULT hr = swap_chain_->Present(vsync_ ? 1 : 0, 0);
            swap_chain_occluded_ = (hr == DXGI_STATUS_OCCLUDED);
        }

        return 0;
    }

    bool D3D11Host::createDeviceD3D() {
        Microsoft::WRL::ComPtr<IDXGIAdapter1> chosen_adapter;
        Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
        int target_cuda_dev = 0;
        if (cudaGetDevice(&target_cuda_dev) != cudaSuccess) {
            target_cuda_dev = 0;
        }
        if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
            for (UINT i = 0;; ++i) {
                Microsoft::WRL::ComPtr<IDXGIAdapter1> cand;
                if (factory->EnumAdapters1(i, &cand) == DXGI_ERROR_NOT_FOUND)
                    break;
                DXGI_ADAPTER_DESC1 desc{};
                cand->GetDesc1(&desc);
                if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)
                    continue;
                int cuda_dev = -1;
                if (cudaD3D11GetDevice(&cuda_dev, cand.Get()) == cudaSuccess) {
                    if (!chosen_adapter || cuda_dev == target_cuda_dev) {
                        chosen_adapter = cand;
                        if (cuda_dev == target_cuda_dev)
                            break;
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }
        }

        if (chosen_adapter) {
            DXGI_ADAPTER_DESC1 desc{};
            chosen_adapter->GetDesc1(&desc);
            LOG_INFO("D3D11 selected CUDA-capable DXGI adapter: {}",
                      geosun::splat::core::wstring_to_utf8(desc.Description));
        } else {
            LOG_WARN("No CUDA-matched DXGI adapter found, falling back to default D3D11 hardware adapter");
        }

        DXGI_SWAP_CHAIN_DESC sd{};
        sd.BufferCount = 2;
        sd.BufferDesc.Width = 0;
        sd.BufferDesc.Height = 0;
        sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        sd.BufferDesc.RefreshRate.Numerator = 60;
        sd.BufferDesc.RefreshRate.Denominator = 1;
        sd.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH;
        sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        sd.OutputWindow = hwnd_;
        sd.SampleDesc.Count = 1;
        sd.SampleDesc.Quality = 0;
        sd.Windowed = TRUE;
        sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;

        UINT flags = 0;
        constexpr D3D_FEATURE_LEVEL levels[2] = {D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0};
        D3D_FEATURE_LEVEL out_level{};

        HRESULT hr = D3D11CreateDeviceAndSwapChain(
            chosen_adapter.Get(),
            chosen_adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE,
            nullptr, flags,
            levels, 2, D3D11_SDK_VERSION, &sd,
            &swap_chain_, &device_, &out_level, &context_);
        if (FAILED(hr) && chosen_adapter) {
            hr = D3D11CreateDeviceAndSwapChain(
                nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, flags,
                levels, 2, D3D11_SDK_VERSION, &sd,
                &swap_chain_, &device_, &out_level, &context_);
        }
        if (FAILED(hr))
            return false;

        Microsoft::WRL::ComPtr<IDXGIDevice1> dxgi_dev;
        if (SUCCEEDED(device_.As(&dxgi_dev)) && dxgi_dev) {
            dxgi_dev->SetMaximumFrameLatency(1);
            Microsoft::WRL::ComPtr<IDXGIAdapter> adapter;
            if (SUCCEEDED(dxgi_dev->GetAdapter(&adapter)) && adapter) {
                (void)adapter.As(&dxgi_adapter3_);
            }
        }

        D3D11_SAMPLER_DESC samp_desc{};
        samp_desc.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
        samp_desc.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
        samp_desc.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
        samp_desc.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        samp_desc.ComparisonFunc = D3D11_COMPARISON_NEVER;
        samp_desc.MaxLOD = D3D11_FLOAT32_MAX;
        device_->CreateSamplerState(&samp_desc, &point_sampler_);

        createRenderTarget();
        return true;
    }

    void D3D11Host::cleanupDeviceD3D() {
        cleanupRenderTarget();
        dxgi_adapter3_.Reset();
        point_sampler_.Reset();
        swap_chain_.Reset();
        context_.Reset();
        device_.Reset();
    }

    D3D11Host::ProcessVramInfo D3D11Host::queryProcessVram() const noexcept {
        ProcessVramInfo out{};
        if (!dxgi_adapter3_) {
            return out;
        }
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (SUCCEEDED(dxgi_adapter3_->QueryVideoMemoryInfo(
                0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
            out.valid = true;
            out.current_usage_bytes = static_cast<uint64_t>(info.CurrentUsage);
            out.budget_bytes = static_cast<uint64_t>(info.Budget);
        }
        return out;
    }

    void D3D11Host::createRenderTarget() {
        Microsoft::WRL::ComPtr<ID3D11Texture2D> back_buffer;
        if (SUCCEEDED(swap_chain_->GetBuffer(0, IID_PPV_ARGS(&back_buffer)))) {
            device_->CreateRenderTargetView(back_buffer.Get(), nullptr, &rtv_);
        }
    }

    void D3D11Host::cleanupRenderTarget() {
        rtv_.Reset();
    }

    void D3D11Host::resizeSwapChain(const UINT width, const UINT height) {
        if (!swap_chain_ || width == 0 || height == 0)
            return;
        cleanupRenderTarget();
        if (SUCCEEDED(swap_chain_->ResizeBuffers(0, width, height, DXGI_FORMAT_UNKNOWN, 0))) {
            createRenderTarget();
        } else {
            LOG_WARN("DXGI ResizeBuffers({}x{}) failed", width, height);
        }
    }

    LRESULT CALLBACK D3D11Host::wndProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
        if (msg == WM_NCCREATE) {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lparam);
            auto* self = static_cast<D3D11Host*>(cs->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
            return DefWindowProcW(hwnd, msg, wparam, lparam);
        }
        auto* self = reinterpret_cast<D3D11Host*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        if (self)
            return self->handleMessage(hwnd, msg, wparam, lparam);
        return DefWindowProcW(hwnd, msg, wparam, lparam);
    }

    LRESULT D3D11Host::handleMessage(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
        if (ImGui_ImplWin32_WndProcHandler(hwnd, msg, wparam, lparam))
            return 1;

        switch (msg) {
        case WM_NCCALCSIZE:
            if (wparam == TRUE) {
                auto* params = reinterpret_cast<NCCALCSIZE_PARAMS*>(lparam);
                if (IsZoomed(hwnd)) {
                    const UINT dpi = GetDpiForWindow(hwnd);
                    const int fx = GetSystemMetricsForDpi(SM_CXSIZEFRAME, dpi) + GetSystemMetricsForDpi(SM_CXPADDEDBORDER, dpi);
                    const int fy = GetSystemMetricsForDpi(SM_CYSIZEFRAME, dpi) + GetSystemMetricsForDpi(SM_CXPADDEDBORDER, dpi);
                    params->rgrc[0].left += fx;
                    params->rgrc[0].right -= fx;
                    params->rgrc[0].top += fy;
                    params->rgrc[0].bottom -= fy;
                }
                return 0;
            }
            break;
        case WM_NCHITTEST: {
            const POINT pt_screen{
                static_cast<LONG>(static_cast<short>(LOWORD(lparam))),
                static_cast<LONG>(static_cast<short>(HIWORD(lparam)))};
            RECT wr{};
            GetWindowRect(hwnd, &wr);
            const bool zoomed = (IsZoomed(hwnd) != FALSE);
            if (!zoomed) {
                const int border = std::max(5, static_cast<int>(std::round(6.0f * dpi_scale_)));
                const int top_border = std::max(3, static_cast<int>(std::round(4.0f * dpi_scale_)));
                const bool left = pt_screen.x < wr.left + border;
                const bool right = pt_screen.x >= wr.right - border;
                const bool top = pt_screen.y < wr.top + top_border;
                const bool bottom = pt_screen.y >= wr.bottom - border;
                if (top && left)
                    return HTTOPLEFT;
                if (top && right)
                    return HTTOPRIGHT;
                if (bottom && left)
                    return HTBOTTOMLEFT;
                if (bottom && right)
                    return HTBOTTOMRIGHT;
                if (left)
                    return HTLEFT;
                if (right)
                    return HTRIGHT;
                if (top)
                    return HTTOP;
                if (bottom)
                    return HTBOTTOM;
            }
            if (titlebar_drag_enabled_ && titlebar_height_px_ > 0) {
                POINT pt_client = pt_screen;
                ScreenToClient(hwnd, &pt_client);
                if (pt_client.y >= 0 && pt_client.y < titlebar_height_px_) {
                    bool on_interactive = false;
                    for (const RECT& r : titlebar_interactive_rects_) {
                        if (pt_client.x >= r.left && pt_client.x <= r.right &&
                            pt_client.y >= r.top && pt_client.y <= r.bottom) {
                            on_interactive = true;
                            break;
                        }
                    }
                    if (!on_interactive)
                        return HTCAPTION;
                }
            }
            return HTCLIENT;
        }
        case WM_SIZE:
            if (wparam == SIZE_MINIMIZED)
                return 0;
            pending_width_ = LOWORD(lparam);
            pending_height_ = HIWORD(lparam);
            return 0;
        case WM_DPICHANGED: {
            const UINT new_dpi = HIWORD(wparam);
            dpi_scale_ = new_dpi > 0 ? static_cast<float>(new_dpi) / 96.0f : 1.0f;
            const auto* suggested = reinterpret_cast<const RECT*>(lparam);
            SetWindowPos(
                hwnd, nullptr,
                suggested->left, suggested->top,
                suggested->right - suggested->left,
                suggested->bottom - suggested->top,
                SWP_NOZORDER | SWP_NOACTIVATE);
            return 0;
        }
        case WM_DROPFILES: {
            auto drop = reinterpret_cast<HDROP>(wparam);
            if (on_drop_) {
                const UINT count = DragQueryFileW(drop, 0xFFFFFFFF, nullptr, 0);
                std::vector<std::filesystem::path> paths;
                paths.reserve(count);
                for (UINT i = 0; i < count; ++i) {
                    const UINT len = DragQueryFileW(drop, i, nullptr, 0);
                    std::wstring buf(len + 1, L'\0');
                    if (DragQueryFileW(drop, i, buf.data(), len + 1) > 0) {
                        buf.resize(len);
                        paths.emplace_back(buf);
                    }
                }
                DragFinish(drop);
                on_drop_(paths);
            } else {
                DragFinish(drop);
            }
            return 0;
        }
        case WM_SYSCOMMAND:
            if ((wparam & 0xfff0) == SC_KEYMENU)
                return 0;
            break;
        case WM_CLOSE:
            if (on_close_check_ && !on_close_check_())
                return 0;
            captureWindowPlacement();
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            hwnd_ = nullptr;
            PostQuitMessage(0);
            return 0;
        default:
            break;
        }
        return DefWindowProcW(hwnd, msg, wparam, lparam);
    }

    std::filesystem::path D3D11Host::pickFolder(HWND owner, const wchar_t* title) {
        Microsoft::WRL::ComPtr<IFileOpenDialog> dlg;
        if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_ALL, IID_PPV_ARGS(&dlg))))
            return {};

        DWORD opts = 0;
        dlg->GetOptions(&opts);
        dlg->SetOptions(opts | FOS_PICKFOLDERS | FOS_PATHMUSTEXIST | FOS_FORCEFILESYSTEM);
        if (title)
            dlg->SetTitle(title);

        if (FAILED(dlg->Show(owner)))
            return {};

        Microsoft::WRL::ComPtr<IShellItem> item;
        if (FAILED(dlg->GetResult(&item)))
            return {};

        PWSTR raw_path = nullptr;
        std::filesystem::path result;
        if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &raw_path)) && raw_path) {
            result = std::filesystem::path(raw_path);
            CoTaskMemFree(raw_path);
        }
        return result;
    }

    std::filesystem::path D3D11Host::pickOpenFile(
        HWND owner, const wchar_t* title, const wchar_t* filter_desc, const wchar_t* filter_spec) {
        Microsoft::WRL::ComPtr<IFileOpenDialog> dlg;
        if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_ALL, IID_PPV_ARGS(&dlg))))
            return {};

        DWORD opts = 0;
        dlg->GetOptions(&opts);
        dlg->SetOptions(opts | FOS_FILEMUSTEXIST | FOS_FORCEFILESYSTEM);
        if (title)
            dlg->SetTitle(title);
        if (filter_desc && filter_spec) {
            const COMDLG_FILTERSPEC spec[] = {{filter_desc, filter_spec}, {L"All Files", L"*.*"}};
            dlg->SetFileTypes(2, spec);
        }

        if (FAILED(dlg->Show(owner)))
            return {};

        Microsoft::WRL::ComPtr<IShellItem> item;
        if (FAILED(dlg->GetResult(&item)))
            return {};

        PWSTR raw_path = nullptr;
        std::filesystem::path result;
        if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &raw_path)) && raw_path) {
            result = std::filesystem::path(raw_path);
            CoTaskMemFree(raw_path);
        }
        return result;
    }

    std::filesystem::path D3D11Host::pickSaveFile(
        HWND owner, const wchar_t* title, const wchar_t* filter_desc,
        const wchar_t* filter_spec, const wchar_t* default_ext, const wchar_t* default_name) {
        Microsoft::WRL::ComPtr<IFileSaveDialog> dlg;
        if (FAILED(CoCreateInstance(CLSID_FileSaveDialog, nullptr, CLSCTX_ALL, IID_PPV_ARGS(&dlg))))
            return {};

        DWORD opts = 0;
        dlg->GetOptions(&opts);
        dlg->SetOptions(opts | FOS_OVERWRITEPROMPT | FOS_FORCEFILESYSTEM);
        if (title)
            dlg->SetTitle(title);
        if (filter_desc && filter_spec) {
            const COMDLG_FILTERSPEC spec[] = {{filter_desc, filter_spec}, {L"All Files", L"*.*"}};
            dlg->SetFileTypes(2, spec);
        }
        if (default_ext)
            dlg->SetDefaultExtension(default_ext);
        if (default_name)
            dlg->SetFileName(default_name);

        if (FAILED(dlg->Show(owner)))
            return {};

        Microsoft::WRL::ComPtr<IShellItem> item;
        if (FAILED(dlg->GetResult(&item)))
            return {};

        PWSTR raw_path = nullptr;
        std::filesystem::path result;
        if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &raw_path)) && raw_path) {
            result = std::filesystem::path(raw_path);
            CoTaskMemFree(raw_path);
        }
        return result;
    }

}  // namespace geosun::splat::gui
