# Geosun Splat

Copyright (c) 2026 Geosun. All rights reserved.

Native C++23 / CUDA 3D Gaussian Splatting (3DGUT) trainer and Win32 / Direct3D 11 desktop viewer purpose-built for `GeosunPre` dual-fisheye + LAS `SceneBundle v3` / `supervision.pack` datasets.

## Features

- **Clean-room 3DGUT + Spherical Beta engine** (`src/engine/`):
  - Fused forward & backward tile-based CUDA rasterizer (`src/engine/raster/`) supporting OpenCV Fisheye (`model_id=5`) with optional rolling shutter and Pinhole (`model_id=1`) viewport navigation.
  - 4-stage `PhysicalAppearanceChain` (per-frame affine exposure/WB, global camera light grid, bilateral grid, non-negative veiling glare).
  - 4-band semantic mask, metric depth Huber, camera-space normal, depth distortion, grazing-angle surfel prior, and MRNF densification with Morton reordering.
  - Deterministic `DiffuseEvaluator` stripping appearance and SB lobes for cross-run diffuse metric comparability.
- **Direct SceneBundle v3 & Zero-Copy Prefetcher** (`src/io/`):
  - Native `scene.dat` v3 + `supervision.pack` v1 reader with `scene_policy` automatic parameter derivation (`室内`/`室外`/`闭黑` detection, `OrientedCropBox`, VRAM budget capping).
  - Pipelined `nvJPEG` GPU + `libjpeg-turbo` fallback decoder (`NvJpegDecoder`) and pinned-memory `FramePrefetcher`.
  - Exports `.ply` (standard 3DGS SH0 or optional SB specular attributes), `.sog` v2 quantized archives (WebP + zlib), foreground + optional `*_with_background.{ply,sog}` shell splats, and `.gsckpt` / `.resume` checkpoints.
- **CLI & Delivery Mode (`gs_train`)** (`src/app/`):
  - Full headless CLI with JSONL progress streaming (`--progress-file`), Win32 `--cancel-event`, and `--skip-export-on-cancel` for `GeosunPre` SDK integration.
- **Desktop GUI** (`src/gui/`):
  - Win32 + Direct3D 11 + Dear ImGui + ImPlot + CUDA-D3D11 interop viewport with `ImageCompare` (separate/split-wipe/blend, GT/Render depth & normal, error heatmap, 4-band mask overlay) and 2-tier parameter panel.

## Quick Build (Windows x64)

Run inside an MSVC x64 UTF-8 (`chcp 65001`) prompt:

```cmd
scripts\build-windows-release.cmd
```

Headless, OEM delivery (`gs_train.exe`), and unit/integration test builds:

```cmd
cmake --preset windows-headless
cmake --build build-windows-headless --target GeosunSplat

cmake --preset windows-delivery
cmake --build build-windows-delivery --target GeosunSplat

cmake --preset windows-headless -B build-tests -DGSPLAT_BUILD_TESTS=ON
cmake --build build-tests --target geosunsplat_tests
ctest --test-dir build-tests --output-on-failure
```
