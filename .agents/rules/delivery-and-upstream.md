---
trigger: model_decision
description: "当执行 GeosunSplat OEM 交付构建/打包（windows-delivery / gs_train.exe）、修改交付态裁剪与静默输出逻辑、处理许可证，或对照/合并上游 MrNeRF/LichtFeld-Studio 提交时适用。"
---

# OEM 交付打包与上游同步规范

## 1. OEM 交付态构建与打包（`windows-delivery`）
- `windows-delivery` Preset 强约束：`GSPLAT_DELIVERY_MODE=ON`、`GSPLAT_ENABLE_GUI=OFF`、`GSPLAT_BUILD_TESTS=OFF`、`CMAKE_BUILD_TYPE=Release`、多 SM（`BUILD_CUDA_PTX_ONLY=ON`，`80-virtual;86-real;89-real;120-real`）。`GSPLAT_DELIVERY_MODE=ON` 与 `GSPLAT_ENABLE_GUI=ON` 互斥（CMake 硬拒绝）。
- 打包入口为 `scripts\package-windows-trainer.cmd [output-dir] [-AllowDirty] [clean] [reconfigure]`（底层调用 `scripts\package-windows-trainer.ps1`）：
  - 正式交付必须保持工作树干净，且编译写入的 `include/git_version.h` 短哈希与当前 `HEAD` 一致；`-AllowDirty` 仅限本地测试。
  - 不得复用已有输出目录或压缩包路径；产物包含 `bin/gs_train.exe`、`.zip` 与 `.zip.sha256`。
  - 交付态严禁泄露内部调试信息、敏感元数据、明文配置与 `.pdb` 符号；打包脚本会清理 `.pdb` 及交付剔除清单中的附带文档目录。

## 2. 上游同步与许可合规
- `upstream` 指向 `MrNeRF/LichtFeld-Studio`（push 已禁用）。合入上游改动前，先评估其对 3DGUT、MRNF、稀疏 LAS 监督、原生 Win32/D3D11 GUI 及无 `.lichtfeld`/`.licht` 路径约定的影响，防止重新引入旧架构耦合。
- 仓库遵循 `GPL-3.0-or-later` 与 LichtFeld Studio NVIDIA GPU Library Exception v1.0；新增或修改源文件保持既有 SPDX 版权头与导出宏约定，不破坏 `LICENSE`、`LICENSE-EXCEPTION.txt`、`THIRD_PARTY_LICENSES.md`。
