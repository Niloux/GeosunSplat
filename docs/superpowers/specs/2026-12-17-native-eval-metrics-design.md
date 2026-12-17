# GeosunSplat 原生 CUDA 多维重建质量评测体系设计规范

- **日期**: 2026-12-17
- **目标工程**: `GeosunSplat`（C++23 / CUDA）
- **状态**: 已确认（2026-12-17）
- **关联背景**: 3DGS 重建质量评测调研（PSNR/SSIM 局限性、LPIPS/DISTS/FLIP 感知指标、几何深度与空洞验收）

---

## 1. 设计意图与背景（Intent & Why）

当前 `GeosunSplat` 的 [DiffuseEvaluator](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/eval/evaluator.hpp#L59-L88) 仅输出 `PSNR`、`SSIM`、`L1`、`bias` 与 `psnr_photo_aligned`。在真实双鱼眼 + LAS 监督的 3DGS 调参实践中，纯像素光度指标存在三个核心盲区：

1. **偏爱模糊（Blur Bias）**：L2/MSE 容易奖励边缘发糊的平均预测，无法区分“PSNR 涨了但草木/文字变糊”的假提升。
2. **忽视浮空点与空洞**：半透明近景浮空噪点（floaters）和小面积前景穿洞对整图 PSNR 影响微弱，却严重破坏漫游观感与几何可用性。
3. **缺少直观感知误差定位**：GUI [ImageComparePanel](file:///c:/Users/youwu/Documents/GeosunSplat/src/gui/image_compare.hpp) 当前仅提供 `L1 × gain` 误差热图，缺乏符合人眼视觉对比敏感度（HVS）的误差定位能力。

同时，用户明确要求**不引入离线 Python 评测脚本**，也不希望引入数百 MB 的第三方深度学习运行时（`nvinfer_10.dll` / `cublasLt64_12.dll` / `onnxruntime` / `libtorch`）破坏 `GeosunSplat` 现有的轻量化单二进制与 OEM 交付体系（`gs_train.exe`）。

本设计的目标是在 `GeosunSplat` 内部构建一套 **100% 原生 C++/CUDA、零 Python 运行时、零新增第三方 DLL** 的多维质量评测体系，一站式输出：
- **感知质量**：`LPIPS (VGG-16)`、`DISTS (VGG-16 + L2Pool)`、`LDR-FLIP (mean / p95)`；
- **几何与完整度**：基于 `median_depth` 的 `depth_mae_m` / `depth_absrel` / `depth_rmse_m`、浮空差 `depth_floater_gap_m = mean(|expected_depth / alpha - median_depth|)`、前景不透明度与空洞率 `alpha_mean` / `hole_ratio_95` / `hole_ratio_50`；
- **全链路透出**：覆盖训练期周期评估、终态评估、`--eval-only`、`eval_summary.json`、`TelemetryDock` 与 `ImageComparePanel`（FLIP 热图模式）。

---

## 2. 目标、非目标与反目标

### Goals（目标）
1. **深度几何与前景空洞评估零额外依赖接入**：复用 `rasterize_forward` 已支持的 `alpha` / `expected_depth` / `median_depth` 与 `FrameBatchGpu` 已预取的 `depth_u16` / `mask_band`，单核融合计算前景空洞率、深度误差与浮空差。
2. **原生 CUDA LDR-FLIP 指标与可视化闭环**：严格对齐 NVIDIA `NVlabs/flip`（Andersson et al. HPG 2020）算法，支持 `mask_band` 前景屏蔽与加权统计，输出 `flip_mean`、`flip_p95` 以及供 GUI `ImageComparePanel` 使用的 Magma 误差热图。
3. **纯 CUDA 原生 VGG-16 共享引擎同时计算 LPIPS 与 DISTS**：手写 SM80+ FP16 Tensor Core（`nvcuda::wmma`）`3×3` 卷积推理内核，不依赖 `cuBLAS`/`cuDNN`/`TensorRT`/`ONNX Runtime`；一份 ~29.5 MB 单文件权重（`perceptual_vgg16_fp16.bin`）同时驱动 LPIPS 与 DISTS，并在 Stage 1 共享卷积特征图。
4. **严格适配双鱼眼四态掩码（`MaskBand`）与曝光对齐（PPISP）**：确保双鱼眼无效黑角与动态遮挡不会把 FLIP / LPIPS / DISTS 指标人为稀释；在启用 PPISP 时感知指标评估在曝光对齐后的图上。
5. **保持 `gs_train.exe` OEM 交付包极简体积与接口稳定**：`GSPLAT_DELIVERY_MODE=1` 默认不打包 29.5 MB VGG 权重文件、在 CLI 中同样拒绝 `--eval-weights`（与 `--eval-only`/`--config` 一致），且不改动既有 OEM 控制台日志与 `train_progress.jsonl` 契约；评估库层面的深度误差、空洞率、FLIP 全版本零外部依赖可用，权重缺失时 LPIPS/DISTS 优雅标记为不可用。
6. **数值口径一次性锁定与 CTest 自动化回归**：以离线一次性导出的 PyTorch 参考真值为基线，在 `geosunsplat_tests` 中锁定 FLIP、LPIPS、DISTS 与官方实现的数值一致性；此后构建、运行、单测全程零 Python。

### Non-Goals（非目标）
- **不将 LPIPS / DISTS / FLIP 作为训练期反向传播 Loss**（本设计仅限前向评估，不涉及反向求导）。
- **不引入**离线 Python 评测脚本、PyTorch/ONNX/TensorRT 运行时或 `cuBLAS` DLL 依赖。
- **不实现**需要大模型（MLLM / CLIP / DINOv2）的无参考指标（如 Q-Align、DreamSim、CMMD）或自动离轨视频渲染评测。
- **不修改**下游 `.ply` / `.sog` / `SceneBundle v3` / `supervision.pack` 契约格式。

### Anti-Goals（反目标 — 出现即视为设计失败）
- 引入任何新增动态库（如 `cublas64_12.dll`、`cublasLt64_12.dll`、`nvinfer_10.dll`、`onnxruntime.dll`）导致分发包膨胀或破坏 `DeployRuntimeDeps.cmake` / `package-windows-trainer.ps1`。
- 训练主循环常驻数百 MB 评测显存（评测中间缓冲必须复用 `PhaseArena`，权重按需加载或有界释放）。
- 双鱼眼黑边 / `Ignore` 区域参与分母平均，导致不同遮罩比例场景的 LPIPS / DISTS / FLIP 失真或跨版本不可比。
- 权重文件损坏、版本不匹配或 SHA256 校验失败时静默产出垃圾数值（必须明确报错并拒绝加载）。

---

## 3. 工程约束

- **语言与构建**：C++23 / CUDA 20，MSVC x64 + Ninja Release，必须通过全部四个预设构建且 `/W4` 无新增警告：
  - `windows-release`（GUI + Headless，打包权重）
  - `windows-headless`（CLI，打包权重）
  - `windows-delivery`（OEM `gs_train.exe`，`GSPLAT_DELIVERY_MODE=1`，不打包权重）
  - `build-tests`（`geosunsplat_tests` CTest 套件）
- **目标 GPU 架构**：`GEOSUNSPLAT_CUDA_ARCH="80-virtual;86-real;89-real;120-real"`（`GSPLAT_MIN_SM=80`，支持 Ampere/Ada/Blackwell 的 `wmma::mma_sync` FP16→FP32 矩阵乘指令）。
- **显存有界与同步安全**：
  - 评测期间所有大尺寸中间特征图与 FLIP 滤波缓冲优先从调用方传入的 `PhaseArena`（默认 4 GiB VMM 预留）分配，不增加 `Trainer` 训练期常驻显存。
  - VGG-16 权重文件（~29.5 MB FP16）仅在首次执行感知评估时加载，评估结束支持显式释放或由评测器析构释放；在 `Trainer::evaluate()` 中与现有 `model_access_mutex_` / `stream` 同步模型保持一致。
  - GUI `ImageComparePanel` 仅在用户选择 FLIP 误差图模式时在 `viewer_stream_` 上运行轻量的 LDR-FLIP（不跑 VGG-16），不卡顿交互帧率。
- **许可证合规**：
  - `NVlabs/flip` 算法与参考实现：BSD-3-Clause；
  - `LPIPS` 线性头权重（Richard Zhang）：BSD-2-Clause；
  - `DISTS` 通道权重（Keyan Ding）：MIT；
  - `VGG-16` ImageNet 预训练卷积权重（Oxford VGG / torchvision）：CC-BY 4.0。
  - 非 delivery 包须在 `THIRD_PARTY_LICENSES.md` 中补齐归属声明；`GSPLAT_DELIVERY_MODE=1` 不分发权重文件。

---

## 4. 方案比选（Approaches Considered）

针对如何“在零 Python 下原生计算 LPIPS 与 DISTS”，我们评估了三种方案（深度/空洞与 FLIP 在三方案中均为纯 CUDA，无分歧）：

| 方案 | 核心机制 | 额外依赖与体积 | 跨 GPU 与维护成本 | 权衡结论 |
| :--- | :--- | :--- | :--- | :--- |
| **方案 1（已选定）**：纯 CUDA 原生 VGG-16（SM80+ WMMA `3×3` 卷积）+ 单文件 FP16 共享权重 | 针对 VGG-16 极规整的 13 层 `3×3` 卷积手写隐式 GEMM WMMA 内核，一套权重同时驱动 LPIPS（MaxPool）与 DISTS（L2Pool），Stage 1 复用 | **0 MB DLL** + **~29.5 MB** 单权重文件（`gs_train.exe` 可不带） | 随现有 `CUDA_ARCHITECTURES` 编译，跨 30/40/50 系免重建引擎；~500 行 `.cu` | **选定**。最契合 `GeosunSplat` 极简无框架架构，零运行时膨胀，30 帧评测仅需 ~2–3 秒。 |
| **方案 2**：链接 CUDA 自带 `cuBLAS`（`im2col + cublasGemmEx`） | 手写 `im2col` + 池化，卷积调 `cublasGemmEx` | `cublas64_12.dll` (108 MB) + `cublasLt64_12.dll` (660 MB) ≈ **768 MB** | 代码量更少，但分发包体积暴涨近 1 GB | 放弃。与 `GeosunSplat` 轻量交付定位冲突。 |
| **方案 3**：复用 `GeosunPre` 的 TensorRT 10.13（`nvinfer_10.dll`） | ONNX 导出 + TRT 引擎推理 | `nvinfer_10.dll` **414.5 MB** + GPU 绑定引擎 | 需维护引擎构建/缓存与动态分辨率 profile，重度耦合 GPU 型号 | 放弃。仅为 VGG-16 引入整套 TRT 体系杀鸡用牛刀。 |

---

## 5. 详细架构设计

### 5.1 模块与文件布局

所有新增评测实现收敛在 `src/engine/eval/` 下，保持对外接口单一：

```text
src/engine/eval/
├── evaluator.hpp            # 扩展 EvalViewMetrics / EvalSummary / EvalOptions / DiffuseEvaluator
├── evaluator.cu             # 整合光度、深度/空洞、FLIP 与 VGG 感知评测编排
├── eval_geom_alpha.cuh/.cu  # 前景空洞率 + 深度误差 + 浮空差融合 CUDA kernel
├── eval_flip.hpp/.cu        # 原生 CUDA LDR-FLIP（支持 mask_band、p95 与 Magma RGBA8 热图）
├── eval_vgg_perceptual.hpp/.cu  # 纯 CUDA WMMA VGG-16 共享引擎（LPIPS + DISTS + 权重加载/SHA256 校验）
resources/weights/
└── perceptual_vgg16_fp16.bin    # 一次性冻结导出的 ~29.5 MB 共享权重（.gitignore 排除，不打入 delivery 包）
tools/
└── export_perceptual_weights.py # 仅开发者离线运行一次的权重打包 & 单测真值导出工具（已被 .gitignore 的 !tools/*.py 放行，不参与构建与运行）
src/base/
└── sha256.{hpp,cpp}             # ~100 行纯 C++ 无依赖 SHA-256 校验工具
```

> **设计决策（我的建议，便于审校）**：
> - 权重校验用 `src/base/sha256.{hpp,cpp}` 纯 C++ 实现，零系统库耦合且便于单测。
> - 权重托管（对应审校问题 1，暂按推荐方案 **1A** 写入，供你审阅确认）：`resources/weights/*.bin` 加入 `.gitignore` 不污染 Git 体积；本次实施利用本机已有 `GeosunPre/.cache/model-prepare/venv` 一次性运行 `tools/export_perceptual_weights.py` 在本地生成 `resources/weights/perceptual_vgg16_fp16.bin`，并把小尺寸确定性参考真值固化为纯 C++ 常量写进 `tests/`；干净机器若尚未放置该 `.bin`，CTest 的 LPIPS/DISTS 精度对齐用例执行 `GTEST_SKIP()`，而深度/空洞/FLIP/权重损坏校验用例强制必过。

---

### 5.2 指标口径与数学定义

#### 5.2.1 几何深度与前景空洞率（`eval_geom_alpha`）

调用 `rasterize_forward` 时同时传入 `fout.alpha`、`fout.expected_depth`、`fout.median_depth`。注意当 `model_.num_sb_lobes > 0` 触发第二遍 Full(SB) 评估时，几何不变，**跳过重复的深度与空洞计算**（仅主 Diffuse 遍计算）。

1. **前景不透明度与空洞率**：
   - 像素筛选集合 $\Omega_{\text{solid}}$：若 `use_mask && mask_band != nullptr`，取 `mask_band == MaskBand::Solid`（不含 `Sky`、`Ignore`、`Transition`，避免天空/边缘过渡带混淆真实表面穿洞）；否则取全图像素。
   - 统计量（双精度规约）：
     - `alpha_mean` $= \frac{1}{|\Omega_{\text{solid}}|}\sum_{p \in \Omega_{\text{solid}}} \alpha(p)$
     - `hole_ratio_95` $= \frac{1}{|\Omega_{\text{solid}}|}\sum_{p \in \Omega_{\text{solid}}} \mathbb{I}[\alpha(p) < 0.95]$
     - `hole_ratio_50` $= \frac{1}{|\Omega_{\text{solid}}|}\sum_{p \in \Omega_{\text{solid}}} \mathbb{I}[\alpha(p) < 0.50]$
   - 若 $|\Omega_{\text{solid}}| = 0$，`has_alpha_metrics = false`。

2. **深度误差与浮空差**：
   - 前提：`batch.depth_u16 != nullptr && batch.sup_w > 0 && batch.sup_h > 0 && batch.depth_max_m > batch.depth_min_m`。
   - 有效像素集合 $\Omega_{\text{depth}}$：满足全部条件：
     1. 属于前景（`!use_mask || !mask_band || mask_band == Solid`）；
     2. 复用 [geometry_losses.cu](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/losses/geometry_losses.cu#L34-L69) 的 `sample_depth_bilinear_edge_aware` 成功解码出 $d_{\text{gt}}(p) > 0$；
     3. 复用 `is_boundary_deadzone`（3×3 邻域深度跃变超过 $\max(0.05, 0.05\,d_{\text{gt}})$ 剔除），避免物体剪影边界处的双线性/栅格化采样毛刺污染深度误差；
     4. 渲染表面有效：$d_{\text{med}}(p) > 0$ 且 $\alpha(p) \ge 0.50$（低于 0.50 的像素本质是空洞，由 `hole_ratio_50` 单独反映，不混入深度均差）。
   - 统计量（基于 `median_depth` $d_{\text{med}}$ 与归一化期望深度 $d_{\text{exp,norm}} = d_{\text{exp}} / \alpha$；注：`raster_forward.cu` 写出的 `out.expected_depth` 为未除 $\alpha$ 的预乘量 $\sum w_i \tau_i$，此处与 `geometry_losses.cu`、`cuda_renderer_kernels.cu` 一致先除以 $\alpha \ge 0.50$ 再参与比较，避免把半透明单层表面误判为浮空差）：
     - `depth_mae_m` $= \frac{1}{|\Omega_{\text{depth}}|}\sum |d_{\text{med}} - d_{\text{gt}}|$
     - `depth_absrel` $= \frac{1}{|\Omega_{\text{depth}}|}\sum \frac{|d_{\text{med}} - d_{\text{gt}}|}{d_{\text{gt}}}$
     - `depth_rmse_m` $= \sqrt{\frac{1}{|\Omega_{\text{depth}}|}\sum (d_{\text{med}} - d_{\text{gt}})^2}$
     - `depth_floater_gap_m` $= \frac{1}{|\Omega_{\text{depth}}|}\sum |d_{\text{exp}} / \alpha - d_{\text{med}}|$（当 $d_{\text{exp}} > 0$、$\alpha \ge 0.50$ 且 $d_{\text{med}} > 0$）
     - `depth_valid_pixels` $= |\Omega_{\text{depth}}|$；若为 0 则 `has_depth_metrics = false`。

#### 5.2.2 原生 CUDA LDR-FLIP（`eval_flip`）

严格遵循 Andersson et al. (HPG 2020) / `NVlabs/flip` 算法实现：
- **输入图像**：当 `ppisp_override && ppisp_override->active` 时，取曝光对齐后的 `corrected_rgb_`；否则取 `render_rgb_`。与 `batch.rgb_chw` 均钳位到 `[0, 1]`（sRGB 空间）。
- **掩码隔离**：定义前景有效掩码 $M(p)$（`!use_mask || !mask_band || mask_band == Transition || mask_band == Solid`，与现有 `PSNR/SSIM` 口径完全一致）。在进入颜色空间变换前，对 $M(p)=0$ 的像素令 `pred(p) = gt(p)`，消除双鱼眼黑角及掩码边界的伪色/伪边缘扩散。
- **固定视角参数**：`PPD = 67.0179f`（对应 0.7 m 视距观察 0.7 m 宽 3840 px 显示器，即 `NVlabs/flip` 标准默认值），写入 `eval_summary.json` 的 `flip_ppd` 字段锁定口径。
- **流水线（全部在 `PhaseArena` 临时缓冲上执行）**：
  1. sRGB → Linear RGB → CIE XYZ (D65) → `YCxCz` 对立色空间；
  2. **色彩通道**：在 `Y`（单高斯）与 `Cx, Cz`（双高斯加权和，含修正后的 $b_{21} = 10^{-5}$）上执行可分离 1D 水平/垂直卷积（边界 clamp-to-edge）→ 转回 Linear RGB 并钳位 `[0, 1]` → 转 CIELAB + Hunt 适应调整 → 计算 `HyAB` 距离并按 $q_c = 0.7, c_{\max} = 203$ 映射到 $\Delta E_c \in [0, 1]$；
  3. **特征通道**：在未滤波的归一化亮度 `Y` 上用可分离 1D 高斯一阶导（边缘）与二阶导（点特征）滤波器提取水平/垂直响应，按 $q_f = 0.5$ 计算特征差 $\Delta E_f \in [0, 1]$；
  4. **合成逐像素误差图**：$\text{FLIP}(p) = (\Delta E_c(p))^{1 - \Delta E_f(p)} \in [0, 1]$；
  5. **统计与可视化**：
     - 仅在 $M(p)=1$ 上双精度累加得 `flip_mean`；
     - 同步写入 1024-bin GPU 直方图（覆盖 `[0, 1]`），Host 端精确求第 95 百分位 `flip_p95`（精度 $\le 0.001$，无排序开销）；
     - 可选输出 `uchar4* out_magma_rgba8`：采用标准 256 项 Magma LUT 渲染热图，并遵循 GUI `mask_show_mode`（`0=Dim excluded`、`1=Unmarked`、`2=Hide excluded`）供 `ImageComparePanel` 直接上传 D3D11 纹理。

#### 5.2.3 纯 CUDA WMMA VGG-16 共享引擎（LPIPS + DISTS，`eval_vgg_perceptual`）

1. **统一预处理与分辨率策略**：
   - **输入选择**：同 FLIP，开启 PPISP 时使用 `corrected_rgb_`，否则使用 `render_rgb_`。
   - **长边上限（防 12MPix 爆显存与感受野失调）**：默认 `perceptual_max_side = 1536`（写入 `eval_summary.json` 锁定口径）。
     - 若 $\max(W, H) \le 1536$（涵盖绝大多数 `resize_factor=2` 场景）：**原分辨率直通，不做缩放**；
     - 若 $\max(W, H) > 1536$：保持宽高比做 GPU 区域平均/双线性下采样使长边等于 `1536`（宽高向下取 2 的倍数），同时将 `valid_mask` 同步下采样为浮点权重 $m_0 \in [0, 1]$。
   - **双鱼眼有效区掩码处理**：
     - 在进入卷积前，令 `pred_in = (m_0 > 0.5) ? pred : gt`，消除无效区差异与黑角边界伪响应；
     - 同步保留各 stage 对应分辨率的掩码图 $m_s$（$s \in \{0,1,2,3,4,5\}$，逐级用 `2×2 avg_pool` 下采样），用于**掩码加权空间聚合**。当全图有效（$m_s \equiv 1$）时，数学上严格退化为官方无掩码 LPIPS 与 DISTS。
   - **ImageNet 标准化**：两者均在 `[0, 1]` RGB 上做 `(x - mean) / std`（`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`）。注：验证 LPIPS `v0.1` 的 `shift=[-0.030, -0.088, -0.188]`, `scale=[0.458, 0.448, 0.450]` 在 `[-1, 1]` 上的映射与 torchvision ImageNet 归一化的微小差异——**为保证与官方 `lpips(net='vgg')` 数值误差 $< 10^{-3}$，权重导出脚本会精确核对两者归一化系数**：若存在小数位差异，LPIPS 与 DISTS 在 Stage 0 输入归一化上各自采用官方精确常量，仅当误差验证在 $< 10^{-3}$ 内时合并 Stage 1（否则 LPIPS 与 DISTS 分别做 Stage 1 归一化与 Conv1，多 ~15 ms/帧换取 100% 严格对齐官方数值——此项在导出校验时实测确定，以数值对齐为准）。

2. **网络结构与两分支差异**：
   - 共享 13 层卷积权重（`vgg16.features`：`conv1_1`..`conv5_3`，全部 `3×3, pad=1, stride=1` + `bias` + `ReLU`）：
     - Stage 1（`64 ch`, `H×W`）：`conv1_1 (3→64)` → `conv1_2 (64→64)`
     - Stage 2（`128 ch`, `H/2×W/2`）：`conv2_1 (64→128)` → `conv2_2 (128→128)`
     - Stage 3（`256 ch`, `H/4×W/4`）：`conv3_1 (128→256)` → `conv3_2` → `conv3_3`
     - Stage 4（`512 ch`, `H/8×W/8`）：`conv4_1 (256→512)` → `conv4_2` → `conv4_3`
     - Stage 5（`512 ch`, `H/16×W/16`）：`conv5_1 (512→512)` → `conv5_2` → `conv5_3`
   - **LPIPS 分支（`net='vgg', v0.1`）**：
     - 阶段间池化：`MaxPool2d(kernel=2, stride=2, ceil_mode=false)`。
     - 每个 stage $k \in \{1..5\}$ 的输出特征 $F_k(x), F_k(y)$：
       1. 通道维 L2 单位归一化：$\hat{F}_{k,c}(p) = F_{k,c}(p) / \sqrt{\sum_{c'} F_{k,c'}(p)^2 + 10^{-10}}$；
       2. 加权平方差：$d_k(p) = \sum_{c} w_{k,c} (\hat{F}_{k,c}^{\text{pred}}(p) - \hat{F}_{k,c}^{\text{gt}}(p))^2$；
       3. 掩码空间加权均值：$\text{LPIPS}_k = \frac{\sum_p m_k(p) d_k(p)}{\max(\sum_p m_k(p), 10^{-6})}$；
       4. 总分：$\text{LPIPS} = \sum_{k=1}^{5} \text{LPIPS}_k$。
   - **DISTS 分支（`dingkeyan93/DISTS`）**：
     - 阶段间池化：`L2Pool2d(filter_size=5, stride=2)`——使用 1D Hanning 窗 `hanning(7)[1:-1] = [0.25, 0.75, 1.0, 0.75, 0.25]` 外积归一化得到的 5×5 低通核（可分离为两次 1D 5-tap 滤波，极快且零额外权重），先 `x^2`（反射填充 `pad=2`），做 5×5 深度卷积（stride 2），再 `sqrt(max(val, 0) + 1e-12)`。
     - 统计层级 $k \in \{0, 1, 2, 3, 4, 5\}$（其中 $k=0$ 为归一化前的原输入 RGB `[0, 1]`，总通道数 $3 + 64 + 128 + 256 + 512 + 512 = 1475$）：
       1. 对每个通道 $c$ 计算掩码加权空间统计（双精度规约防大分辨率精度漂移）：
          $$\mu_x = \frac{\sum m_k x}{\sum m_k},\quad \mu_y = \frac{\sum m_k y}{\sum m_k}$$
          $$\sigma_x^2 = \max\!\left(\frac{\sum m_k (x - \mu_x)^2}{\sum m_k}, 0\right),\quad \sigma_y^2 = \max\!\left(\frac{\sum m_k (y - \mu_y)^2}{\sum m_k}, 0\right),\quad \sigma_{xy} = \frac{\sum m_k (x - \mu_x)(y - \mu_y)}{\sum m_k}$$
       2. 结构与纹理相似度（$c_1 = c_2 = 10^{-6}$）：
          $$S_1 = \frac{2\mu_x\mu_y + c_1}{\mu_x^2 + \mu_y^2 + c_1},\quad S_2 = \frac{2\sigma_{xy} + c_2}{\sigma_x^2 + \sigma_y^2 + c_2}$$
       3. 使用导出时已全局归一化（$\sum(\alpha + \beta) = 1$）的权重 $\alpha_{k,c}, \beta_{k,c}$：
          $$\text{DISTS} = 1 - \sum_{k=0}^{5}\sum_{c} (\alpha_{k,c} S_{1,k,c} + \beta_{k,c} S_{2,k,c})$$

3. **CUDA 卷积内核与显存布局（核心性能与显存设计）**：
   - **特征图布局采用 NHWC (`[H, W, C]`, FP16)**：
     - 所有中间层通道数 `C ∈ {64, 128, 256, 512}` 均是 64 的倍数，NHWC 下每个像素的通道向量天然 128-bit 对齐，极利于 SM80+ `wmma::load_matrix_sync` 合并访存，且不需要显式分配巨大的 `im2col` 全局内存！
   - **两个简洁卷积内核**：
     1. `conv3x3_rgb_to_c64_kernel`（仅用于 `conv1_1`, `Cin=3, Cout=64`）：轻量直接卷积（FP32 累加 + Bias + ReLU → 写出 FP16 NHWC）。
     2. `conv3x3_wmma_nhwc_kernel`（用于其余全部 12 层，`Cin, Cout ∈ {64, 128, 256, 512}`）：
        - 隐式 GEMM（Implicit GEMM）：把输出空间维度 `N_pix = H * W` 当作矩阵行 `M`，把 `Cout` 当作列 `N`，把 `Cin * 9` 当作规约维 `K`；
        - 按 `BM=64, BN=64, BK=16`（或 `32`）分块，每个线程块用 `wmma::fragment` (`16×16×16`, `half × half → float`) 在 Shared Memory 中完成 tiles 累加 + FP32 Bias + ReLU，最后写出 FP16 NHWC。
        - 权重在 `.bin` 加载到 GPU 时即按 `[Cout, 9, Cin]`（或转置 `[9 * Cin, Cout]` 匹配 WMMA B-tile 行主序）排布，无需推理期重排。
   - **锁步逐级执行与峰值显存预算**：
     - 同一时间仅需容纳当前 Stage 的 3 份特征图缓冲（`pred_out`, `gt_tmp`, `gt_out`），算完当前 Stage 的 LPIPS / DISTS 标量并池化到下一 Stage 后立即复位复用 `PhaseArena` 偏移！
     - 峰值工作显存估算（最坏情况方形 `1536×1536`）：
       - Stage 1：`3 × 1536 × 1536 × 64 × 2 B ≈ 906 MB`（典型 4:3 `1536×1152` 仅 `~680 MB`）；
       - Stage 2 起降至 `≤ 453 MB`，Stage 3 `≤ 226 MB`；
       - 完全落在 `PhaseArena` 现有 4 GiB VMM 预留内，评测结束后 `arena.reset()` 归零。
     - 权重 GPU 显存：`~29.5 MB`（`perceptual_vgg16_fp16.bin`）。在 `Trainer::evaluate()` / `run_headless_eval_only()` 结束时支持释放或按评测器生命周期管理，保证训练期零常驻占用。

---

### 5.3 单文件权重格式与查找策略

#### 二进制文件格式：`perceptual_vgg16_fp16.bin`（~29.5 MB）

| 偏移 / 区块 | 内容 | 说明 |
| :--- | :--- | :--- |
| Header (64 B) | `magic[8] = "GSPRCP01"`、`uint32 version = 1`、`uint32 flags`、`uint64 payload_bytes`、`uint8 sha256[32]`、`uint8 reserved[12]` | 读取后先校验 Magic、版本、文件总长度与完整 Payload SHA-256；任意不符均返回 `Error` |
| Payload: VGG-16 Conv (13 层) | 按顺序存放 13 层的 `weight`（`float16`, `[Cout, 3, 3, Cin]` 或预排布布局）与 `bias`（`float32`, `[Cout]`） | `14,714,688 × 2 B + 4,224 × 4 B ≈ 29.45 MB` |
| Payload: LPIPS Head | 5 层通道权重（`float32`, `64+128+256+512+512 = 1,472`）+ 输入归一化常量 `shift[3], scale[3]` | `~5.9 KB` |
| Payload: DISTS Head | 已全局归一化的 `alpha[1475]` 与 `beta[1475]`（`float32`）+ ImageNet `mean[3], std[3]` | `~11.8 KB` |

#### 运行时路径查找、启动期预检与失败策略（解耦“Host 预检”与“GPU 延迟上传”）
1. **路径查找优先级**：
   - CLI 显式参数 `--eval-weights <path>`（仅非 delivery 构建开放；`#ifdef GSPLAT_DELIVERY_MODE` 下直接拒绝，与 `--eval-only`/`--config` 保持一致）；
   - 环境变量 `GSPLAT_EVAL_WEIGHTS`（非 delivery 构建）；
   - 默认自动探测：`executable_dir() / "assets" / "weights" / "perceptual_vgg16_fp16.bin"`，以及开发态回退 `executable_dir() / ".." / "resources" / "weights" / "perceptual_vgg16_fp16.bin"`。
2. **启动期 Fail-Fast 预检（与 GPU 延迟加载解耦）**：
   - 评测器提供独立的 Host 侧预检接口 `preflight_perceptual_weights(...)`，在训练启动前（`run_headless_train` 开启 `--enable-eval`、`run_headless_eval_only`、以及 `TrainingSession` 初始化时）完成路径解析、Header/版本校验与完整 Payload SHA-256 校验，避免跑完 20 分钟训练在终态才发现权重损坏；
   - **明确失败 vs 优雅跳过边界**：
     - 显式指定 `--eval-weights` 或 `GSPLAT_EVAL_WEIGHTS` 但文件缺失或校验失败 → **直接 Fail-Fast 报错退出**；
     - 默认自动探测到的文件**存在但校验失败（损坏/篡改）** → headless CLI / `--eval-only` **直接 Fail-Fast 报错退出**（绝不静默吞掉损坏资产），GUI 记录 `log::error` 并在界面告警、拒绝加载（`has_perceptual = false`）；
     - 默认自动探测**未找到文件** → `GSPLAT_DELIVERY_MODE=1` 静默跳过；非 delivery 构建打印一条 `log::warn("Perceptual weights not found ...; skipping LPIPS/DISTS")`，其余指标照常运行。
   - **GPU 显存生命周期**：预检只验证磁盘文件、不占 GPU 显存；首次进入 `evaluate()` 时才上传 29.5 MB 权重到 GPU，评估结束调用 `release_perceptual_gpu()` 释放，保证训练主循环零常驻感知显存。

#### CMake 打包与安装规则（[DeployRuntimeDeps.cmake](file:///c:/Users/youwu/Documents/GeosunSplat/cmake/DeployRuntimeDeps.cmake)）
- 新增选项 `GSPLAT_DEPLOY_EVAL_WEIGHTS`（当 `NOT GSPLAT_DELIVERY_MODE` 且 `resources/weights/perceptual_vgg16_fp16.bin` 存在时默认为 `ON`，`GSPLAT_DELIVERY_MODE=ON` 时强制 `OFF`）。
- Post-build 与 `install(COMPONENT runtime)` 自动将权重复制到 `$<TARGET_FILE_DIR>/assets/weights/perceptual_vgg16_fp16.bin`（与现有 `assets/fonts` 同级目录规范一致），并同时复制到 `build-tests` 测试目录供 CTest 使用。

---

### 5.4 数据结构、CLI、日志与 JSON 透出

#### 1. `EvalViewMetrics` & `EvalSummary`（[evaluator.hpp](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/eval/evaluator.hpp)）
在保留现有全部字段的前提下新增：
- **每视角 (`EvalViewMetrics`)**：
  - `float flip_mean = 0.0f;`、`float flip_p95 = 0.0f;`、`bool has_flip = false;`
  - `float lpips = 0.0f;`、`float dists = 0.0f;`、`bool has_perceptual = false;`
  - `float alpha_mean = 0.0f;`、`float hole_ratio_95 = 0.0f;`、`float hole_ratio_50 = 0.0f;`、`bool has_alpha = false;`
  - `float depth_mae_m = 0.0f;`、`float depth_absrel = 0.0f;`、`float depth_rmse_m = 0.0f;`、`float depth_floater_gap_m = 0.0f;`、`uint64_t depth_valid_pixels = 0;`、`bool has_depth = false;`
- **汇总 (`EvalSummary`)**：
  - 对应 `mean_flip`、`mean_flip_p95`、`mean_lpips`、`mean_dists`、`mean_alpha`、`mean_hole_ratio_95`、`mean_hole_ratio_50`、`mean_depth_mae_m`、`mean_depth_absrel`、`mean_depth_rmse_m`、`mean_depth_floater_gap_m`；
  - 有效视角计数 `num_flip_views`、`num_perceptual_views`、`num_alpha_views`、`num_depth_views`（深度按有效视角求平均，避免无深度帧拉低统计）；
  - 口径元数据：`float flip_ppd = 67.0179f;`、`int perceptual_max_side = 1536;`。

#### 2. `EvalOptions` 控制
- 给 `DiffuseEvaluator::evaluate_view` 新增轻量 `EvalOptions`（默认值保持现有单测向后兼容：`compute_geom_alpha = true`、`compute_flip = true`、`compute_perceptual = true`、`perceptual_max_side = 1536`、`flip_ppd = 67.0179f`）。
- 在 `Trainer::evaluate` 的第二遍 `Full(SB)` 评估中设置 `compute_geom_alpha = false`（几何与空洞不随 SB 改变），避免重复耗时；且 `Full(SB)` 可同时汇报 `mean_full_flip` / `mean_full_lpips` / `mean_full_dists`（仅当 `num_sb_lobes > 0`）。
- **`--eval-only` 与 `Trainer::evaluate()` 统一评估口径（用户已确认 2A）**：
  - 将 `Trainer::evaluate()` 中基于训练邻帧插值 `exposure_ev` / `color_offset` 的 `build_eval_override` 与 Diffuse / Full(SB) 汇总逻辑抽取为共享评估入口（例如 `evaluate_views(...)`）；
  - `--eval-only`（[headless_runner.cpp](file:///c:/Users/youwu/Documents/GeosunSplat/src/app/headless_runner.cpp#L643-L760)）评测带 `has_appearance_state` 的 `.gsckpt` 时，直接读取 `ckpt->appearance.exposure_ev` / `color_offset` 走与训练终态完全一致的 **PPISP 曝光插值 + Diffuse 主评估 + Full(SB) 副评估**；评测 `.ply` / `.sog` 时保持无 PPISP 单遍 Diffuse；
  - `--eval-only` 输出 JSON 时写入独立的 `eval_only_summary.json`（不覆盖训练产物目录中原有的 `eval_summary.json`）。
- **OEM 交付包（`GSPLAT_DELIVERY_MODE=1`）输出契约不变**：保持现有 `headless_runner.cpp` 中 `#ifndef GSPLAT_DELIVERY_MODE` 对 `eval_summary.json` 的隔离以及 `log::info` 静音行为不变，避免改变外部 OEM 调度器对 `gs_train.exe` 日志/JSONL/产物目录的预期。

#### 3. 日志与 `eval_summary.json`（[headless_runner.cpp](file:///c:/Users/youwu/Documents/GeosunSplat/src/app/headless_runner.cpp)）
- 控制台日志拆为清晰两行（避免单行过长难以肉眼扫描）：
  - 行 1（光度与感知）：`PSNR`, `SSIM`, `L1`, `PhotoAligned PSNR`, `FLIP (p95)`, `LPIPS`, `DISTS`；
  - 行 2（几何与空洞，仅当有效时打印）：`Alpha`, `Hole<0.95`, `Hole<0.50`, `Depth MAE / AbsRel / RMSE`, `FloaterGap`。
- `eval_summary.json` 写出全部标量指标、有效视角计数与口径字段（`flip_ppd`, `perceptual_max_side`, `perceptual_available`），以及可选的 `per_view` 数组（按视角 `uid` 记录核心指标，便于定位最差视角）。

---

### 5.5 GUI 联动设计（[ImageComparePanel](file:///c:/Users/youwu/Documents/GeosunSplat/src/gui/image_compare.hpp) + [TelemetryDock](file:///c:/Users/youwu/Documents/GeosunSplat/src/gui/telemetry_dock.cpp)）

1. **`ImageComparePanel` 增加 FLIP 误差图模式**：
   - 新增 `enum class ErrorMapMode : int { L1 = 0, Flip = 1 };`（默认 `L1` 保持习惯，工具栏 Error 开关旁提供紧凑分段切换 `[L1 | FLIP]`）。
   - 切到 `FLIP` 时：
     - `CudaViewportRenderer::recomputeErrorHeatmap` 调用原生 CUDA `compute_ldr_flip`（使用 `viewer_stream_` 与临时缓冲），直接生成标准 Magma LUT 的 `tex_error`，并把单帧 `cap.flip_mean`、`cap.flip_p95` 缓存进 `CompareCapture` 显示在面板标题栏（例如 `误差热图 (FLIP 0.082 · p95 0.241)`）；
     - 误差色条图例同步切换为 `FLIP [0.00 -> 1.00]`（Magma 渐变，隐藏仅适用于 L1 的 `error_gain` 滑块）。
   - 性能控制：`FLIP` 计算在 `viewer_stream_` 上仅随画面刷新/切换相机触发（非每 GUI 帧重算），单帧 1080p 耗时约 2–4 ms，交互完全无感。

2. **`TelemetryDock` 与 `TrainingSession` 扩展**：
   - `EvalResultSummary` 与 `EvalHistoryPoint`（[training_session.hpp](file:///c:/Users/youwu/Documents/GeosunSplat/src/app/training_session.hpp#L39-L51)）补充 `lpips`、`dists`、`flip_mean`、`depth_mae_m`、`hole_ratio_95` 及对应 `has_*` 标志。
   - `TelemetryDock` 的 `Chart 2 (验证集 Eval)`：
     - 顶部汇总栏简洁展示 `PSNR · LPIPS · DISTS · FLIP`（缺权重时自动隐去 LPIPS/DISTS）；
     - 提供小芯片切换曲线维度（`PSNR` / `LPIPS` / `DISTS` / `FLIP`），默认显示 `PSNR`；
     - 悬停 Tooltip 完整展示该迭代点的全部指标（`PSNR / SSIM / LPIPS / DISTS / FLIP(p95) / Depth MAE / Hole<95%`）。
   - `SidebarPanel` 现有单值 KPI 保持 `Eval PSNR` 不变（悬停可看完整摘要），不破坏侧边栏布局密度。

---

### 5.6 验证与单测策略（`geosunsplat_tests`）

所有测试均在 `build-tests/geosunsplat_tests.exe` 内纯 C++/CUDA 独立运行，不依赖 Python：

1. **深度与空洞单测**：
   - 构造合成 `render_alpha_`、`expected_depth`、`median_depth`、`depth_u16`、`mask_band`（含空洞像素、天空像素、边界深度跃变死区、故意偏移的浮空差），验证 `alpha_mean`、`hole_ratio_95/50`、`depth_mae_m/absrel/rmse_m`、`depth_floater_gap_m` 精确命中解析解（误差 `< 1e-5`）。
2. **LDR-FLIP 单测**：
   - 同图测试：`FLIP(x, x) == 0`；
   - 单调性与掩码隔离：验证无效区大幅篡改在 `use_mask=true` 时不影响 `flip_mean` / `flip_p95`；
   - **官方数值对齐**：用一次性离线生成的 3 组小尺寸确定性合成测试图（梯度、棋盘格、色块+噪声，如 `128×128`）与 `NVlabs/flip` 官方参考值硬编码进单测，验证 `|mean_diff| < 1e-3`、`max_pixel_diff < 5e-3`。
3. **纯 CUDA WMMA VGG-16（LPIPS + DISTS）单测**：
   - 零误差性：`LPIPS(x, x) < 1e-5`、`DISTS(x, x) < 1e-5`；
   - 对称性与单调性：模糊/噪声越重分数越高；掩码区篡改不污染结果；
   - **PyTorch 官方数值对齐**：使用 `tools/export_perceptual_weights.py` 一次性生成的 3 组确定性合成图像（如 `128×128`、`192×128` 覆盖非方形与非 64 倍数空间尺寸）及官方 `lpips(net='vgg')` + `DISTS_pytorch` 真值（硬编码进 C++ 测试），验证 C++/CUDA FP16 WMMA 输出误差满足：
     - `|lpips_cuda - lpips_torch| < 2e-3`
     - `|dists_cuda - dists_torch| < 2e-3`
     - 若干净构建环境尚未生成/放置 `perceptual_vgg16_fp16.bin`，该对齐用例执行 `GTEST_SKIP()`（本机已放权重时完整跑通）。
   - 权重校验安全单测（不依赖外部 29.5 MB 文件，使用内存/临时最小合成二进制包）：篡改任意 1 字节验证 SHA-256 校验明确失败并返回可读错误信息；缺文件时默认探测优雅回退而显式 `--eval-weights` 明确报错。
4. **全构建矩阵验证**：
   - 编译通过 `windows-release`、`windows-headless`、`windows-delivery`、`build-tests`，确认 `/W4` 无新增警告、`windows-delivery` 安装树不包含 `perceptual_vgg16_fp16.bin` 且 `gs_train.exe` 零新增 DLL。

---

## 6. 留给实施阶段（Builder）自主决定的事项

以下底层实现细节不改变外部接口、数值口径与打包边界，由实施计划与编码阶段择优确定：
- `conv3x3_wmma_nhwc_kernel` 的具体 tile 尺寸（`BM×BN×BK`）、shared memory padding 防 bank conflict 策略以及 warp 排布；
- `eval_flip.cu` 中可分离高斯滤波的 shared memory 半径分段阈值（针对小/大核选择共享内存或纹理/L1 缓存）；
- `perceptual_vgg16_fp16.bin` 内部层权重是否预先转置为 `[9 * Cin, Cout]` 以匹配 WMMA B-fragment 行主序（仅需导出脚本与 C++ 加载器约定一致）；
- `TelemetryDock` 曲线切换芯片的配色与排版微调（遵循 `theme.hpp` 现有色板）。
