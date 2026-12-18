/* Copyright (c) 2026 Geosun. All rights reserved. */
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
#include <dxgi1_4.h>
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

class CudaD3D11Texture {
 public:
  CudaD3D11Texture() = default;
  ~CudaD3D11Texture();

  CudaD3D11Texture(const CudaD3D11Texture&) = delete;
  CudaD3D11Texture& operator=(const CudaD3D11Texture&) = delete;
  CudaD3D11Texture(CudaD3D11Texture&& other) noexcept;
  CudaD3D11Texture& operator=(CudaD3D11Texture&& other) noexcept;

  bool ensureSize(ID3D11Device* device, int width, int height);
  void reset();

  uchar4* deviceStagingPtr() const noexcept { return d_staging_; }
  bool uploadFromStaging(cudaStream_t stream);
  bool uploadHostRgba8(ID3D11Device* device, int width, int height, const uint8_t* rgba);
  bool readbackRgba8(std::vector<uint8_t>& out_rgba, int& out_w, int& out_h) const;

  ID3D11ShaderResourceView* srv() const noexcept { return srv_.Get(); }
  void* imguiTexId() const noexcept { return reinterpret_cast<void*>(srv_.Get()); }
  int width() const noexcept { return width_; }
  int height() const noexcept { return height_; }
  int textureWidth() const noexcept { return tex_width_; }
  int textureHeight() const noexcept { return tex_height_; }
  float uvMaxX() const noexcept {
    if (tex_width_ <= 0) return 1.0f;
    if (width_ < tex_width_ && width_ > 1) {
      return (static_cast<float>(width_) - 0.5f) / static_cast<float>(tex_width_);
    }
    return static_cast<float>(width_) / static_cast<float>(tex_width_);
  }
  float uvMaxY() const noexcept {
    if (tex_height_ <= 0) return 1.0f;
    if (height_ < tex_height_ && height_ > 1) {
      return (static_cast<float>(height_) - 0.5f) / static_cast<float>(tex_height_);
    }
    return static_cast<float>(height_) / static_cast<float>(tex_height_);
  }
  uint64_t allocationCount() const noexcept { return alloc_count_; }
  bool valid() const noexcept { return srv_ != nullptr && width_ > 0 && height_ > 0; }
  size_t cudaStagingBytes() const noexcept {
    return d_staging_ != nullptr ? (staging_pixels_ * sizeof(uchar4)) : 0u;
  }
  size_t d3dTextureBytes() const noexcept {
    return (texture_ != nullptr && tex_width_ > 0 && tex_height_ > 0)
               ? (static_cast<size_t>(tex_width_) * static_cast<size_t>(tex_height_) * 4u)
               : 0u;
  }

 private:
  int width_ = 0;
  int height_ = 0;
  int tex_width_ = 0;
  int tex_height_ = 0;
  uint64_t alloc_count_ = 0;
  Microsoft::WRL::ComPtr<ID3D11Texture2D> texture_;
  Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv_;
  Microsoft::WRL::ComPtr<ID3D11DeviceContext> d3d_ctx_;
  uchar4* d_staging_ = nullptr;
  uchar4* h_pinned_ = nullptr;
  size_t staging_pixels_ = 0;
};

class D3D11Host {
 public:
  using DropCallback = std::function<void(const std::vector<std::filesystem::path>&)>;
  using PreFrameCallback = std::function<void(float dpi_scale)>;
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
  void setPreFrameCallback(PreFrameCallback cb) { on_pre_frame_ = std::move(cb); }
  void setMinimizedTickCallback(MinimizedTickCallback cb) { on_minimized_tick_ = std::move(cb); }
  void setCloseCheckCallback(CloseCheckCallback cb) { on_close_check_ = std::move(cb); }
  void requestClose();
  void minimizeWindow();
  void toggleMaximizeWindow();
  bool isMaximized() const noexcept;
  void windowRestoredSize(int& w, int& h) const noexcept;
  void setTitleBarHitRegion(int height_px, std::vector<RECT> interactive_rects, bool drag_enabled = true);
  void setTitle(const std::wstring& title);

  struct ProcessVramInfo {
    bool valid = false;
    uint64_t current_usage_bytes = 0;
    uint64_t budget_bytes = 0;
  };

  HWND hwnd() const noexcept { return hwnd_; }
  ID3D11Device* device() const noexcept { return device_.Get(); }
  ID3D11DeviceContext* context() const noexcept { return context_.Get(); }
  ID3D11SamplerState* pointSampler() const noexcept { return point_sampler_.Get(); }
  ProcessVramInfo queryProcessVram() const noexcept;
  float dpiScale() const noexcept { return dpi_scale_; }
  bool vsync() const noexcept { return vsync_; }
  void setVsync(bool enabled) noexcept { vsync_ = enabled; }

  static std::filesystem::path pickFolder(HWND owner, const wchar_t* title);
  static std::filesystem::path pickOpenFile(HWND owner, const wchar_t* title,
                                            const wchar_t* filter_desc, const wchar_t* filter_spec);
  static std::filesystem::path pickSaveFile(HWND owner, const wchar_t* title,
                                            const wchar_t* filter_desc, const wchar_t* filter_spec,
                                            const wchar_t* default_ext, const wchar_t* default_name);

 private:
  static LRESULT CALLBACK wndProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);
  LRESULT handleMessage(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);

  bool createDeviceD3D();
  void cleanupDeviceD3D();
  void createRenderTarget();
  void cleanupRenderTarget();
  void resizeSwapChain(UINT width, UINT height);
  void captureWindowPlacement() noexcept;

  HWND hwnd_ = nullptr;
  WNDCLASSEXW wc_{};
  bool class_registered_ = false;
  int cached_restored_w_ = 0;
  int cached_restored_h_ = 0;
  bool cached_maximized_ = false;
  Microsoft::WRL::ComPtr<ID3D11Device> device_;
  Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
  Microsoft::WRL::ComPtr<IDXGISwapChain> swap_chain_;
  Microsoft::WRL::ComPtr<IDXGIAdapter3> dxgi_adapter3_;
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
  PreFrameCallback on_pre_frame_;
  MinimizedTickCallback on_minimized_tick_;
  CloseCheckCallback on_close_check_;

  int titlebar_height_px_ = 0;
  std::vector<RECT> titlebar_interactive_rects_;
  bool titlebar_drag_enabled_ = true;
};

}  // namespace geosun::splat::gui
