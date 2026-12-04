# Agent Guide (`LichtFeld-Studio-slim`)

This repository is the slimmed Windows/CUDA branch of LichtFeld Studio focused on fast Gaussian Splatting training and a lightweight native GUI.

## Targets & Architecture

- **`LichtFeld-Slim.exe`** (Windows) / **`LichtFeld-Slim`** (Linux) (`src/app/`, optional `src/gui/`): Unified desktop trainer & viewer and headless CLI executable. Built with `-DLFS_ENABLE_GUI=ON` on Windows for the Win32 + Direct3D 11 + Dear ImGui + ImPlot GUI (`lfs_gui`) using CUDA-D3D11 interop directly with the CUDA/gsplat rasterizer (`gsplat_backend_lfs`), or with `-DLFS_ENABLE_GUI=OFF` for a headless-only build (zero GUI dependencies).

## Module Map

- `src/app/`: Unified executable entrypoint (`LichtFeld-Slim`), CLI parser, runtime context, training session, and headless runner (`lfs_app`).
- `src/gui/`: Win32/D3D11 host, Graphite Neutral theme, Spirula-style navigation camera, live training session, searchable parameters panel, and ImageCompare view (`lfs_gui`, built when `LFS_ENABLE_GUI=ON`).
- `src/training/`: Trainer loop, strategies (`mrnf`, `mcmc`, `default`), losses, PPISP, CropBox mask, metrics (PSNR/SSIM/LPIPS), and exporters (PLY/SOG/checkpoint).
- `src/io/`: Dataset loaders, nvImageCodec pipelined loader, checkpoints, PLY/SOG/SPZ/USD I/O.
- `src/core/`: Tensor runtime, CUDA kernels, memory arena, LPIPS evaluation kernels, parameters, logger, crash handler.
- `src/geometry/`: `EuclideanTransform`, `BoundingBox`, and geometry utilities.
- `src/diagnostics/`: Structured diagnostic reporting.

## Build & Smoke Verification (Windows)

On Chinese Windows systems, initialize MSVC and switch the console code page to UTF-8 (`chcp 65001`) with compiler cache disabled so Ninja tracks `/showIncludes` header dependencies properly.

- **Build GUI + run smoke test (`windows-release`)**:
  ```cmd
  scripts\build-windows-release.cmd
  ```
  Or manually inside an MSVC x64 UTF-8 (`chcp 65001`) shell:
  ```cmd
  cmake --preset windows-release -DENABLE_COMPILER_CACHE=OFF
  cmake --build build-windows-release --target LichtFeld-Slim
  build-windows-release\LichtFeld-Slim.exe --version
  build-windows-release\LichtFeld-Slim.exe --headless --help
  ```

- **Build Headless (`windows-headless`)**:
  ```cmd
  cmake --preset windows-headless -DENABLE_COMPILER_CACHE=OFF
  cmake --build build-windows-headless --target LichtFeld-Slim
  build-windows-headless\LichtFeld-Slim.exe --version
  build-windows-headless\LichtFeld-Slim.exe --headless --help
  ```
