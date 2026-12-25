# GeosunSplat 协作约定

原生 C++23/CUDA 3D Gaussian Splatting 训练器与轻量 Win32/D3D11 查看器，衍生自 LichtFeld Studio，面向 Windows x64 下 3DGUT + MRNF 高效训练与交互浏览，消费上游 `GeosunPre` 交付目录。

## 目标产物与运行约定
- **`GeosunSplat.exe`**（`windows-release`，`GSPLAT_ENABLE_GUI=ON`）：统一桌面 GUI 查看器（CUDA-D3D11 互操作）与 `--headless` CLI；多卡通过 `--gpu` / `GEOSUN_GPU_DEVICE` / `GSPLAT_GPU_DEVICE` 指定。
- **`gs_train.exe`**（`windows-delivery`，`GSPLAT_DELIVERY_MODE=ON` + `GSPLAT_ENABLE_GUI=OFF`）：无 GUI、多 SM（PTX 80+ / SASS 86, 89, 120）的 OEM 交付训练器。
- **直接工作流**：`dataset（scene.dat + 内置调优默认值，可选 --config 覆盖）-> output（.ply / .sog / .resume）`；另支持 `GeosunSplat.exe mesh` / `gs_train.exe mesh` 导出带纹理 PLY 与 OSGB 分块网格。无 `.licht` 工程文件，严禁读写 `%USERPROFILE%/.lichtfeld` 或 `%LOCALAPPDATA%`。
- **日志路径解析**：`--log-file` → `GSPLAT_LOG_DIR` → `<output>/logs` → `<exe_dir>/logs` → 仅控制台降级；`--version` 与 `--help` 不初始化文件日志。

## 模块地图与代码约定
- `src/app/`（`gsplat_app`）：统一入口、CLI 解析、多 GPU 选择、运行时上下文、训练会话与无头执行器。
- `src/gui/`（`gsplat_gui`，`GSPLAT_ENABLE_GUI=ON`）：Win32/D3D11 宿主、Graphite Neutral 主题、Spirula 风格导航相机、实时训练/参数面板与 ImageCompare。
- `src/training/`（`gsplat_training`、`gsplat_training_kernels`、`gsplat_adam_cuda`、`gsplat_depth_anchor`、`gsplat_raster_backend`）：训练主循环、MRNF 策略、损失与几何栈、PPISP/曝光矫正、CropBox、指标评估（PSNR/SSIM/LPIPS/FLIP）与 PLY/SOG/Checkpoint 导出。
- `src/mesh/`（`gsplat_mesh`、`gsplat_mesh_cuda`，`GSPLAT_ENABLE_MESH`）：Splat-to-Mesh 重建、纹理烘焙、四叉树 HLOD 与 PLY/OSGB（v91/v92）导出。
- `src/io/`（`gsplat_io`、`gsplat_io_cuda`）：数据集与 nvJPEG 流水线加载、`scene.dat` / `scene_policy`、PLY/SOG/Checkpoint I/O。
- `src/core/`（`gsplat_core`、`gsplat_core_cuda`、`gsplat_tensor_kernels`、`gsplat_nn_kernels`、`gsplat_logger`）与 `src/geometry/`（`gsplat_geometry`）：Tensor 运行时、CUDA/LPIPS 核、参数、日志、路径解析与几何工具。
- `cmake/vcpkg-overlays/`（`nlohmann-json`、`zlib` 覆写端口）与 `tests/`（`geosunsplat_tests`，CTest/GTest 回归集）。
- 内部命名空间统一 `geosun::splat::*`；保留既有导出宏（`LFS_CORE_API` 等）、`src/` 目录布局与 GPLv3/SPDX 头，便于对照合入上游修复。

## 构建与冒烟验证
- 日常开发（统一 `build-windows-release`，脚本自动初始化 MSVC x64 并切 `chcp 65001` 保障 Ninja `/showIncludes` 依赖追踪）：
  ```cmd
  scripts\build-windows-release.cmd
  scripts\build-windows-release.cmd test
  ```
- 冒烟检查：`build-windows-release\GeosunSplat.exe --version`、`build-windows-release\GeosunSplat.exe --headless --help`、`ctest --test-dir build-windows-release --output-on-failure`。
- OEM 交付打包：`scripts\package-windows-trainer.cmd [output-dir]`（或仅编译 `cmake --preset windows-delivery` + `cmake --build build-windows-delivery --target GeosunSplat`）。

## 专项按需规则
- 涉及上游 `GeosunPre` 交付协议、`scene.dat`/`scene_policy`、掩码/天空盒或稀疏 LAS 几何监督栈时，遵循 `.agents/rules/pre-contract-and-geometry.md`。
- 涉及 `windows-delivery` OEM 打包、交付态裁剪、许可合规或上游 `LichtFeld-Studio` 同步时，遵循 `.agents/rules/delivery-and-upstream.md`。
