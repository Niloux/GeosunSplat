# Anchored-MRNF v2: GeosunSplat 2.0 统一密度控制设计规范

- **日期**: 2026-12-17
- **分支 / 目标工程**: `GeosunSplat` (`refactor/clean-room-2.0`)
- **状态**: 设计草案（待审校与确认）
- **关联调研**: 对标 Spirula Studio (VkSplat, EG 2026)、LichtFeld Studio (MRNF 2026.12 主线)、Brush (PR #479/#546)、Speedy-Splat (CVPR 2025)

---

## 1. 设计意图与核心哲学（Intent & Why）

当前 `GeosunSplat 2.0` 的 [mrnf_controller.cu](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/density/mrnf_controller.cu) 被过度简化，且存在多项严重缺陷：`keep_covered` 语义反置（将所有活跃球误判为背板，衰减被削弱 85% 并锁死退休与换血）、`at_cap` 严格不等式导致每剪枝 1 个死球就整轮跳过退休与换血、缺失 3k 成熟鬼影清理与终态/ROI 裁剪、`max_screen_share_accum` 完全闲置、探索噪声退化为无门控 `(1-o)^2` 抖动正常表面、`behind_distrust` 单窗口清零导致跨视角虚像无法收敛、且依赖 `target_cap_ > 64` 绕过真实逻辑。

与此同时，我们**明确拒绝**走回 `master` 4,200 行 `mrnf.cpp` 的老路（不断叠加面向特定场景的补丁与开关）。

本设计的核心哲学是 **“面向真实重建物理，但零场景分支、零补丁堆叠”**：
Geosun 的典型输入是 **稠密高精度 LAS 初始点云 + 160° 双鱼眼 3DGUT + 校准深度/法向 + 四态语义掩码（`Solid`/`Transition`/`Sky`/`Ignore`）+ 300~4,300 视角轨迹 + 1.5M~9M 固定预算**。本设计的任务不是给室内/室外/公园/变电站分别写规则，而是建立 **5 条普适物理与统计不变量**，让不同场景下的理想行为从同一套简洁方程中自然涌现。

---

## 2. 目标、非目标与反目标

### Goals（目标）
1. **彻底用联合边际敏感度 $M_i$ 取代 `reach + keep_covered`**：基于精确渲染移除微扰（色彩 Jacobian + 空洞暴露项 + 前向透射率破对称），在不打洞的前提下自动回收稠密平坦面冗余 LAS 球，将预算重分配给高误差细结构、文字与边缘。
2. **用实时 `L1 + SSIM-CS + Laplacian` 误差图替代独立 `EdgeMap`**：完全做减法，不引入外部或缓存边缘图管线，配合每帧 $e^{0.2}$ 压缩与 $\text{NEED}^3$ 驱动生长。
3. **建立完整的全生命周期剪枝与预算闭环**：覆盖死球、NaN/退化、`d10` 自适应相机胶囊、成熟鬼影、跨窗口 `behind_ema` 墙后虚像、长期未渲染淘汰、Cap 态边际敏感度退休/换血、`stop_refine` 清理、`final_iter` 清理以及评测后 `roi_cropbox` 裁剪。
4. **解决广角近景大球弹窗与掠射角保形**：激活已有 `max_screen_share_accum`，引入 Brush 平滑协方差感知分裂 + 15% 专用 Oversize 分裂通道 + 连续 `Transition` 语义调制的针状长径比抑制。
5. **全规模视角无关与全链路 $O(N_{\text{vis}})$ 每步开销**：300 视角与 4,300+ 视角共用一套按视角数 $V$ 无量纲化的时间常数；每步统计归并、敏感度累积与探索噪声全部融合在已有稀疏 `vis_gids` 后处理核中，不增加全量 $O(N)$ 每步遍历。
6. **高可观测性与诚实单元测试**：结构化输出每次 Refine 的 `MrnfRefineStats`；彻底删除 `is_real_scene = (target_cap_ > 64)` 绕过开关，使小规模单测直接覆盖真实主路径。

### Non-Goals（非目标）
- **不做**训练后极限稀疏化压缩（如 LichtFeld 的 POPSpa / KISS-GS ADMM）。
- **不做**训练期高斯合并（Gaussian Merge）。
- **不做**外部 `EdgeMap` 预计算、周期性 `BlobSeeder` 撒点或全局 `Opacity Reset`。
- **不修改**下游 `.ply` / `.sog` 二进制交付格式、`SceneBundle v3` 输入契约或 `JointAdamOptimizer` 的优化器算法本身。

### Anti-Goals（反目标 — 出现即视为设计失败）
- 出现任何场景类型分支或手工档位（如 `if (indoor)`、`if (outdoor)`、`if (is_park)`、`if (lidar_surfel_mode)`、`if (is_real_scene)`）。
- 仅凭 Loss 梯度（$\partial\mathcal{L}/\partial\alpha_i$）排序剪枝导致已收敛高反差细节被误删。
- 复用同一套衰减或屏占比约束在两个模块重复叠加（例如 `GrazingSurfelPrior` 与 `JointAdamOptimizer` 同时施加冲突的屏占比缩放）。

---

## 3. 工程约束

- **语言与构建**：C++23 / CUDA，MSVC x64 + Ninja Release（`windows-release` / `windows-headless` / `windows-delivery` / `build-tests`），保持零新增编译警告，不破坏 `GSPLAT_DELIVERY_MODE=1` 交付编译。
- **性能与显存**：用户明确接受方案 A 在 `raster_backward` 中为精确 fp32 敏感度增加的合理耗时开销；总显存增量严格有界（持久化状态净增 +28 B/splat，每帧临时缓冲复用稀疏清零，同步更新 [scene_policy.cpp](file:///c:/Users/youwu/Documents/GeosunSplat/src/io/scene_policy.cpp#L94) 的 `kBytesPerSplat` 估算）。
- **内存与同步安全**：所有新增设备缓冲在 `init` / `ensure_splat_buffers` 预分配，不在 `refine` 或每步循环内反复 `cudaMalloc`/`cudaFree`；所有持久化 per-splat 状态在 `morton_reorder` 中随 `new_to_old` 同步置换，在分裂时按契约继承/清零；与 GUI 读取线程共用 `model_access_mutex_` 和 `params_ready_event_` 同步原语。
- **Checkpoint 兼容性**：`CheckpointData` 当前不序列化 `MrnfController` 内部瞬态状态；`restore_from_checkpoint` 恢复 `start_iter_` 后，必须重设 `MrnfController` 内部状态使已有活跃球获得合理的初始宽限（避免续训首个 refine 窗口因 `sens_ema == 0` 误杀已有球）。

---

## 4. 方案比选（Approaches Considered）

| 方案 | 核心机制 | 权衡结论 |
| :--- | :--- | :--- |
| **方案 A（已选定）**：反向内核常驻内联精确 fp32 联合边际敏感度 | 在 `BackwardSmemBase` 增加 `pix_A_after[64][3]`（768B）与 `pix_T_final[64]`（256B），总计 +1 KB/block（`BackwardSmemWithNormal` 由 7.04 KB 升至 8.06 KB，在 100 KB SM 上仍保持 12 blocks/SM）。每帧反向直接计算精确移除微扰 $M_i$。 | **选定**。数学精确、全帧覆盖无抽样方差（对 4,300 视角 1% 可见率场景至关重要）、无模板变体膨胀、实现最简洁；用户确认反向小幅耗时增加完全可接受。 |
| **方案 B**：窗口末段采样敏感度（`<..., bool TrackSensitivity>` 模板隔离） | 仅在 refine 前最后 $K$ 帧启用敏感度追踪，其余帧跑零增量内核。 | 放弃。4,300 视角下低可见率球会被进一步漏采，且模板变体翻倍（4→8）拖慢编译。 |
| **方案 C**：用反向已有 `v_alpha`（$\partial\mathcal{L}/\partial\alpha_i$）近似色彩敏感度 | 省去 `pix_A_after[64][3]`，仅存 `pix_T_final[64]`。 | 否决。存在致命数学缺陷：已收敛的高反差电线、文字残差归零，导致 $\partial\mathcal{L}/\partial\alpha_i \to 0$ 而被优先误杀。 |

---

## 5. 详细架构设计

### 5.1 五条普适物理与统计不变量（“零补丁”核心映射）

| 现实挑战 | 统一第一性原理机制 | 为何无需场景分支 |
| :--- | :--- | :--- |
| 稠密白墙冗余 vs 单层防穿洞 vs 细电线/文字保命 | **联合边际移除微扰 $M_i$**：色彩移除误差 + 空洞暴露误差，乘以 $(0.25 + 0.75 T_i)$ 破除双层对称 | 同色重叠白墙后层 $M_i \to 0$ 自动让出预算；单层墙靠空洞项自动保命；高反差电线/文字靠色彩项自动保命 |
| 300 视角小场景 vs 4,308 视角大公园 | **视角数 $V$ 无量纲时钟 + Rendered-Only + 2% 自适应退避** | 所有半衰期/保护期/未渲染阈值均由 $V$ 连续推导，换血分母钳制在 $[1, 12]$ |
| 广角近景大球弹窗 vs 扁平 Surfel 保形 vs 细长针分裂 | **Brush 平滑协方差感知分裂 + 15% Oversize 专用通道 + 已有扁平保持软铰链** | 同一公式 $k_j = 1 - r_j(1 - k_{\max})$ 自动对针沿长轴拆、对圆盘沿切面拆且保厚度 $s_{\min}$、对大球精准拆至上限以下 |
| 普通针状飞刺 vs 架空细电线/细树枝 | **连续 `Transition` 语义占比 $f_{\text{trans},i} \in [0,1]$ 调制长径比上限** | 室内纯 `Solid` 自动 $f_{\text{trans}}=0 \implies R_{\max}=6.0$；室外电线自动 $f_{\text{trans}}\approx 1 \implies R_{\max}=18.0$，零场景判断 |
| 狭小门框防切墙 vs 空旷路径防遮挡 / 室内反光鬼影 | **点云局部 $d_{10}$ 自适应相机胶囊 + 跨窗口 `behind_ema`/`front_ema`** | 胶囊半径由初始点云近邻自动收缩；后方虚像仅在 `Solid` 内部积累跨窗口铁证后触发 |

---

### 5.2 光度误差图升级（[photometric_losses.hpp](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/losses/photometric_losses.hpp) / [photometric_losses.cu](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/losses/photometric_losses.cu)）

**目标**：在不新增外部 `EdgeMap` 与额外帧缓冲的前提下，将结构对比度误差（SSIM-CS）注入已有 `pixel_error_map`。

1. `l1_and_error_map_kernel` 与 `ssim_forward_pass_kernel` 采用凸组合避免放大总误差量纲：
   - 启用 `ssim_cs_error_weight`（默认 `0.22f`，与 `lambda_dssim = 0.22f` 对齐）时，L1 项按 `1 - eff_cs_err_w` 缩放，SSIM 结构对比度误差 `e_cs = clamp(1 - B/D, 0, 1)` 按 `eff_cs_err_w / 3.0f` 累加进 `pixel_error_map`：
     $$E(p) = w_{\text{roi}}(p)\!\left((1 - w_{\text{cs}})\cdot\frac{1}{3}\sum_{c=0}^2 |I_c - \hat{I}_c|\cdot r_{\text{ridge}}(p) + w_{\text{cs}}\cdot\frac{1}{3}\sum_{c=0}^2 \operatorname{clamp}\!\left(1 - \frac{B_c}{D_c}, 0, 1\right) + 0.05\cdot\frac{1}{3}\sum_{c=0}^2 |\Delta\hat{I}_c(p)| + w_{\text{hole}}\cdot h_{5\times 5}(p)\right)$$
   - **说明**：`Sky` 与 `Ignore` 像素的 `roi_weights[idx] == 0`，天然贡献为 0；`1 - B/D` 剥离了已由曝光/双边网格补偿的亮度分量 `A/C`，精准响应缺失的边缘、文字和纹理细节，且保持与 `solid_hole_boost` 原始尺度一致。

---

### 5.3 反向光栅器精确联合边际敏感度与语义统计（[raster_api.hpp](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/raster/raster_api.hpp) / [raster_backward.cu](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/raster/raster_backward.cu)）

#### 5.3.1 数学推导（精确移除微扰恒等式）
对于像素 $p$ 的前向 Alpha 合成，在从后往前遍历至第 $i$ 个高斯时，定义其后方已累积加权颜色（含背景）：
$$\mathbf{A}_{\text{after}}(p) = \sum_{j > i} T_j \alpha_j \mathbf{c}_j + T_{\text{final}}(p)\,\mathbf{C}_{\text{bg}}(p)$$
若将高斯 $i$ 从该像素中**完全移除**（$\alpha_i(p) \to 0$），可由 Alpha 合成线性递推严格推导出**精确有限差分改变量**（无需一阶近似截断）：
$$\Delta \mathbf{C}_i(p) = \mathbf{C}_{\text{without }i}(p) - \mathbf{C}(p) = -\alpha_i(p)\left(T_i\,\mathbf{c}_i - \frac{\mathbf{A}_{\text{after}}(p)}{1 - \alpha_i(p)}\right)$$
$$\Delta T_{\text{final}, i}(p) = T_{\text{final, without }i}(p) - T_{\text{final}}(p) = +\alpha_i(p)\,\frac{T_{\text{final}}(p)}{1 - \alpha_i(p)}$$
（注意：`alpha <= kMaxAlpha = 0.99f`，故 `one_m_alpha = 1 - alpha >= 0.01f`；且 $\mathbf{A}_{\text{after}} \le T_i(1-\alpha_i)\max(\mathbf{c}, \mathbf{C}_{\text{bg}})$，除法与现有行 522 的 `S_cur / one_m_alpha` 完全同构、严格数值有界。）

**防双层同步剥离的对称性破缺**：
当两层完全同色且高不透明的 LAS 球（$\alpha_1=\alpha_2=0.9, \mathbf{c}_1=\mathbf{c}_2$）重合在同一墙面时，两者的精确移除量 $\Delta\mathbf{C}$ 与 $\Delta T_{\text{final}}$ 对称相等。为保证每轮只剥离背层、绝不同步抽空前后两层导致瞬时破洞，直接乘以前向透射率 $T_i(p)$（零魔法常数：前层 $T_1=1.0$ 保持全权，背层 $T_2=0.1$ 稳定低 $10\times$，完全遮挡层 $T \to 0$ 归零）：
$$m_i(p) = \left(\frac{1}{3}\|\Delta \mathbf{C}_i(p)\|_2^2 + \lambda_{\text{hole}}\cdot\big(\Delta T_{\text{final}, i}(p)\big)^2\right)\cdot T_i(p)$$
其中默认 $\lambda_{\text{hole}} = 1.0$（与归一化 RGB 均方误差同量纲：1 像素从不透明穿洞到全透的代价等价于 1 像素纯黑变纯白）。

**前景与 `Transition` 像素识别（解耦深度与梯度收敛态）**：
经核查 [geometry_losses.cu](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/losses/geometry_losses.cu#L154-L190) 与 [photometric_losses.cu](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/losses/photometric_losses.cu#L265-L308)，不能从 `d_prior < 0` 或 `v_rgb != 0` 间接反推语义（`geometry_losses.cu` 从未向 `prior_surface_depth` 写入负值，且高反差细电线常位于深度失效或 `boundary_deadzone`；同时已收敛或高光截断的纯白墙像素会出现 `v_rgb == 0 && err_p == 0`）。
因此，在 `RasterBackwardIn` 中直接传入已有设备指针 `const uint8_t* mask_band = nullptr;`（`nullptr` 时默认所有像素为 `MaskBand::Solid`）：
- `is_fg = (band == MaskBand::Solid || band == MaskBand::Transition)`；
- `is_trans = (band == MaskBand::Transition)`；
- 当 `grad_out.frame_marginal_sens != nullptr` 时，在 `has_pix_sup` 中保留 `is_fg`（确保已收敛/截断的白墙与无深度电线仍持续累积精确的移除微扰敏感度）；`Ignore` 像素因 `is_fg == false` 且无监督仍被跳过，`Sky` 像素因 `is_fg == false` 不会奖励挡天浮噪。
- 仅当 `is_fg && !suppress_ghost_meta` 时累加 `g_sens += m_i(p)` 与前景分母权重 `g_fg_w += w_i`；仅当 `is_trans && !suppress_ghost_meta` 时累加 `g_trans += w_i`（完全不受邻近 `Sky` 像素稀释）。

#### 5.3.2 共享内存布局与接口变更
1. **`BackwardSmemBase`** 新增（并将 `fg_mask_bits` / `trans_mask_bits` 直接驻留 warp 寄存器、`kMaxSurvBwd = 64`）：
   ```cpp
   float pix_A_after[kMaxMicroPixels][3]; // +768 B，初值 T_final * bg_{r,g,b}，每步 += w_i * c_{r,g,b}
   float pix_T_final[kMaxMicroPixels];    // +256 B，初值 T_final（只读）
   ```
   总大小：`BackwardSmemBase` = `7,680 B`，`BackwardSmemWithNormal` = `8,448 B`（`66 × 128 B` 对齐，12 blocks × 8,448 B = `101,376 B <= 100 KiB`，编译期 `static_assert` 守卫，稳保 `__launch_bounds__(32, 12)` 满占用）。
2. **`RasterBackwardIn`** 新增：
   ```cpp
   const uint8_t* mask_band = nullptr; // [H * W] MaskBand (nullptr => all Solid)
   ```
3. **`GaussianGradOut`** 新增每帧稀疏清零缓冲（在 `rasterize_backward` 中按 tile 写回，与现有 `frame_blend_weight` 同生命周期）：
   ```cpp
   float* frame_splat_error = nullptr;       // [N] 本帧 sum_p (w_i * err_p)，用于稀疏核按帧取 pow(e, 0.2)
   float* frame_marginal_sens = nullptr;     // [N] 本帧 sum_{p in fg} m_i(p)
   float* frame_transition_weight = nullptr; // [N] 本帧 sum_{p in Transition} w_i
   float* frame_fg_weight = nullptr;         // [N] 本帧 sum_{p in fg} w_i（作 trans_frac 分母，避免被 Sky 稀释）
   ```
   - 保留现有 `splat_error_accum` 字段兼容单测（若 `frame_splat_error != nullptr` 则反向写 `frame_splat_error`，否则回退写 `splat_error_accum`）；现有 `frame_blend_weight` 保持总权重（供 `sky_nullspace_reg` 等使用）。
   - `zero_vis_grads_kernel` 保持只清零梯度缓冲；新增每帧缓冲由步末稀疏后处理核随 `vis_gids` 清零（初始化时整体 zero 一次即可）。

---

### 5.4 每步稀疏后处理与正则去重（[grazing_surfel_prior.hpp](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/losses/grazing_surfel_prior.hpp) / [.cu](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/losses/grazing_surfel_prior.cu) / [trainer.cpp](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/trainer.cpp)）

#### 5.4.1 融合每步稀疏后处理核 `launch_post_step_density_update`（$O(N_{\text{vis}})$）
扩展并取代原有的 `launch_clear_vis_frame_state`，在 `optimizer_.step(...)` 之后、`record_params_ready(stream)` 之前，仅遍历 `saved.vis_gids[0 .. vis_count - 1]`：
对每个可见活跃球 `g = vis_gids[t]`：
1. **逐帧误差 $e^{0.2}$ 压缩归并**（与 LichtFeld MRNF 一致）：
   ```cpp
   const float fe = frame_splat_error[g];
   if (fe > 0.0f && isfinite(fe)) {
     splat_error_accum[g] += powf(fe, 0.2f);
     error_view_count_accum[g] += 1u;
   }
   ```
2. **敏感度与 `Transition` 权重归并**：
   ```cpp
   if (splat_touched[g] != 0u) {
     marginal_sens_accum[g] += frame_marginal_sens[g];
     sens_view_count_accum[g] += 1u;
     transition_weight_accum[g] += frame_transition_weight[g];
     transition_total_weight_accum[g] += frame_fg_weight[g];
   }
   ```
3. **每步可见 + 不透明度双门控探索噪声**（仅当 `iter < noise_stop_iter && noise_gain > 0`）：
   - `noise_stop_iter = int(0.85f * stop_refine)`，线性退火 $\text{taper} = \max(0,\; 1 - \text{iter} / \text{noise\_stop\_iter})$。
   - 仅当 `splat_touched[g] != 0u`：计算 `op = sigmoid(logit_opacities[g])`、`gate = powf(fmaxf(1.0f - op, 0.0f), 150.0f)`。
   - **快路径**：`if (gate >= 1e-7f)` 才进入 RNG（95%+ 的实心 LAS 球直接跳过）。
   - 用确定性无状态 hash RNG（key = `(seed, iter, g)`）+ Box-Muller 生成 $\boldsymbol{\epsilon} \sim \mathcal{N}(0, \mathbf{I}_3)$，按 **线性尺度 $\boldsymbol{\sigma}_g = \exp(\text{log\_scales}[g])$**（Spirula 范式，尺度不变、非 $\sigma^2$）与四元数旋转 $\mathbf{R}_g$ 映射到世界空间：
     $$\Delta \boldsymbol{\mu}_g = \mathbf{R}_g \operatorname{diag}(\boldsymbol{\sigma}_g)\boldsymbol{\epsilon}\cdot\big(\text{noise\_gain}\cdot\text{gate}\cdot\text{taper}\big)$$
     默认 `noise_gain = 0.25f`，单轴步长钳制在 $\pm 0.5\cdot s_{\max, g}$（且若 `cropbox.enabled` 不跨越盒界外推）。
4. **清零本帧稀疏暂存**：
   `frame_screen_share[g] = 0; splat_touched[g] = 0; frame_blend_weight[g] = 0; frame_fg_weight[g] = 0; frame_splat_error[g] = 0; frame_marginal_sens[g] = 0; frame_transition_weight[g] = 0;`

#### 5.4.2 清理正则重叠 & 统一跨窗口 `behind_distrust` 单调阶梯
1. **去除重复屏占比梯度**：在 [grazing_surfel_prior.cu](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/losses/grazing_surfel_prior.cu#L523-L534) 中将 `max_screen_share_weight` 默认置为 `0.0f`（移除该重复各向同性分支），使每步屏占比软约束唯一归口到 [joint_adam_optimizer.cu](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/optim/joint_adam_optimizer.cu#L187-L200) 的**保持扁平按轴加权软铰链**，周期分裂归口到 `MrnfController` 的 Oversize 通道。
2. **统一的跨窗口不信任映射（消除边界假阳性与阈值倒挂）**：
   `MrnfController` 额外持久化 `obs_ema_`（总观测权重 `log1pf(splat_weight_accum)` 的跨窗口 EMA），`launch_prepare_behind_firewall` 在每步读取持久化 `(behind_ema_, front_ema_, obs_ema_)` 与当前窗口累积量，合成连续证据：
   $$b_{\text{tot}} = \text{behind\_ema}[g] + \ln(1 + \text{behind\_acc}[g]), \quad f_{\text{tot}} = \text{front\_ema}[g] + \ln(1 + \text{front\_acc}[g]), \quad w_{\text{tot}} = \text{obs\_ema}[g] + \ln(1 + w_{\text{acc}}[g])$$
   - **证据门槛**：仅当 $b_{\text{tot}} \ge 0.5 \land w_{\text{tot}} \ge 0.5 \land f_{\text{tot}} < 0.5\,b_{\text{tot}}$ 时非零（防止边缘无深度像素单次遮挡时 `front_tot == 0` 触发误杀）；
   - **双分母保守比值**：$r_{\text{eff}} = \min\!\left(\dfrac{b_{\text{tot}}}{\max(w_{\text{tot}}, 10^{-4})},\; \dfrac{b_{\text{tot}}}{\max(b_{\text{tot}} + f_{\text{tot}}, 10^{-4})}\right)$（必须同时压倒总观测与前方确认）；
   - **连续输出**：$\text{out\_behind\_distrust}[g] = \operatorname{clamp}\!\left(\dfrac{r_{\text{eff}} - 0.50}{0.85 - 0.50},\; 0.0,\; 1.0\right)$。
   - **三消费者严格单调对齐**：
     1. $r_{\text{eff}} \in (0.50, 0.7625)$：反向温柔压低后方不透明度（`bk_kill_scale ∈ (0, 0.75)`）；
     2. $r_{\text{eff}} > 0.7625$（`distrust > 0.75`）：激活 [raster_backward.cu](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/raster/raster_backward.cu#L486) 的 `suppress_ghost_meta` 停止污染元数据；
     3. $r_{\text{eff}} \ge 0.85$（`distrust == 1.0` 且 `b_tot >= 1.0f && total_renders >= 5`）：进入 Phase 2 硬剪枝；
     4. `GrazingSurfelPrior::accumulate` 直接读取已算好的 `const float* behind_distrust` 计算 `trust_weight = 1.0f - behind_distrust[i]`，不再重复推导比值。

---

### 5.5 统一 `MrnfController` 架构（[mrnf_controller.hpp](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/density/mrnf_controller.hpp) / [.cu](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/density/mrnf_controller.cu)）

#### 5.5.1 持久化 Per-Splat 状态表（36 B/splat）
以下 9 个缓冲全部由 `MrnfController` 拥有，在 `morton_reorder` 中随 `new_to_old` 同步重排，并在分裂时按规定初始化/继承：

| 成员名 | 类型 | 初值（LAS 初始点） | 分裂父球 `src` 更新 | 分裂子球 `dst` 初始化 |
| :--- | :--- | :--- | :--- | :--- |
| `peak_blend_` | `float` | `0.5f`（或初始 `op`） | `*= o_new / max(o_old, 1e-4)` | `o_new` |
| `sens_ema_` | `float` | `0.0f` | 保持 `*= 0.5f` | `0.0f` |
| `sens_views_ema_` | `float` | `0.0f` | 保持 | `0.0f` |
| `behind_ema_` | `float` | `0.0f` | 保持 | `0.0f` |
| `front_ema_` | `float` | `0.0f` | 保持 | `0.0f` |
| `obs_ema_` | `float` | `0.0f` | 保持 | `0.0f` |
| `trans_frac_ema_` | `float` | `0.0f` | 保持 | 继承父球 `trans_frac_ema_[src]` |
| `birth_iter_` | `int32_t` | `0` | 设为 `iter`（给予新生儿保护） | 设为 `iter` |
| `visit_state_` | `uint32_t` | `0` | 低16位清零，高16位清零 | `0` |

> **说明**：`visit_state_` 打包格式为 `(unrendered_streak << 16) | total_renders`（两个 `uint16_t` 均饱和截断至 `65535`）；`MrnfController` 暴露只读设备指针 `behind_ema_data()`、`front_ema_data()`、`obs_ema_data()` 供 `Trainer` 每步传入 `launch_prepare_behind_firewall`。

#### 5.5.2 视角自适应时间常数（全场景统一）
令 $V = \max(\text{num\_views\_},\; 1)$，$\Delta t = \max(\text{cfg.refine\_every},\; 1)$：
- 峰值半衰期：$H_{\text{peak}}(V) = \max(800.0,\; 1.5\,V)$
- 敏感度/后方证据半衰期：$H_{\text{ema}}(V) = \max(600.0,\; 1.0\,V)$
- 新生儿宽限步数：$\text{grace\_iters}(V) = \max(500,\; V)$（或累计 `total_renders >= 30` 提前解锁）
- 成熟鬼影起剪步数：$\text{ghost\_start}(V) = \max(3000,\; V)$（受 `total_iterations` 上限缩放：若 `total_iterations < 3000`，则按 `min(ghost_start, total_iterations / 2)` 适配短单测，无需 `target_cap > 64` 开关！）
- 长期未渲染判死步数：$\text{stale\_steps}(V) = \max(2000,\; 2\,V)$
- 敏感度平滑观测分母：$k(V) = \operatorname{clamp}(\operatorname{round}(0.05\,V),\; 1,\; 12)$
- Cap 换血热身步数：$\text{exchange\_warmup}(V) = \max(3\cdot\Delta t,\; V)$

#### 5.5.3 `d10` 自适应相机胶囊构建（`MrnfController::init`）
1. `Trainer::init` 按 `(camera_id, image_path, uid)` 分镜头排序构建有序轨迹段，避免双鱼眼左右镜头交错连线。
2. `MrnfController::init` 新增可选参数 `const float* init_means_dev = nullptr`（当有初始点云且 `initial_count > 0` 时）：
   - 对每条候选轨迹段 $(a_k, b_k)$（段长 $\le 2.0\text{ m}$）在 GPU 上扫描初始点云（每胶囊 1 block 并行规约前 10 小距离，仅几百到数千胶囊，启动耗时 < 1 ms），求得到该线段距离第 10 近的点距 $d_{10}(k)$；
   - 计算该胶囊自适应半径：$r_k = \operatorname{clamp}(0.45\cdot d_{10}(k),\; 0.03\text{ m},\; r_{\max})$（$r_{\max} = \text{cfg.camera\_capsule\_radius\_m} = 0.15\text{ m}$）；若 $d_{10}(k) < 0.06\text{ m}$ 则禁用该段（$r_k = 0$），防止在极端贴墙/狭小门框处切穿墙面。
   - 若 `init_means_dev == nullptr`（独立合成单测），直接采用 $r_k = r_{\max}$。
3. 胶囊缓冲存储 7 个 float `(ax, ay, az, bx, by, bz, r_k)`，Chunk AABB 保持 32 段/chunk 外扩最大半径。

#### 5.5.4 `refine(...)` 统一模式与 6 阶段流水线
定义显式运行模式 `enum class MrnfRefineMode { Full, CleanupOnly, FinalCleanup };`：
- **常规周期**（`iter > 0 && iter % refine_every == 0 && iter < stop_refine`）：`Full`（执行全部 6 阶段）。
- **停止增密点**（`iter == stop_refine`）：`CleanupOnly`（执行 Phase 1 + Phase 2 + Phase 6，随后由 `Trainer` 触发一次 `morton_reorder`，保证最后 1,500 步精调期拓扑纯净紧凑）。
- **最终迭代**（`iter == total_iterations - 1`）：`FinalCleanup`（仅清理透明 `o < 1/255`、NaN/退化、长期未渲染与已确认鬼影，随后 `morton_reorder` 压缩；**不裁 ROI**，留待 `evaluate()` 之后执行）。

**`Full` 模式 6 阶段精确流程**：

- **Phase 1 — 跨窗口状态更新 (`update_state_kernel`)**：
  - 按 $H_{\text{peak}}(V)$、$H_{\text{ema}}(V)$ 衰减 `peak_blend_`、`sens_ema_`、`sens_views_ema_`、`behind_ema_`、`front_ema_`、`obs_ema_`；
  - 融合本窗口累积量：`peak_blend_ = max(decayed, blend_peak_accum)`、`sens_ema_ += marginal_sens_accum`、`sens_views_ema_ += float(sens_view_count_accum)`、`behind_ema_ += log1pf(behind_distrust_accum)`、`front_ema_ += log1pf(front_confirm_accum)`、`obs_ema_ += log1pf(splat_weight_accum)`；
  - 若 `transition_total_weight_accum[i] > 1e-4f`，更新 `trans_frac_ema_[i] = 0.7f * trans_frac_ema_[i] + 0.3f * clamp(trans_w / total_w, 0, 1)`；
  - 更新 `visit_state_[i]`（有渲染则累加低 16 位并清零高 16 位；无渲染则高 16 位加 $\Delta t$）；
  - 同时统计 `active_before_prune` 与每个活跃球的 `view_err[i] = error_view_count > 0 ? splat_error_accum / error_view_count : 0`。

- **Phase 2 — 普适硬剪枝 (`hard_prune_kernel`)**：
  - `at_cap = (active_before_prune >= int(0.98f * float(target_cap_)))`（彻底解决删 1 球即死锁的 Bug！）。
  - 任一条件满足即置 `free_mask[i] = 1`、`quats[i] = 0`（统计分类计数）：
    1. **非有限/退化/超界**：任意参数非有限、`q_norm2 < 1e-12f`、或 `max_scale > max_world_scale_frac * scene_scale`（**绝不按最小尺度删球**，保护扁平 surfel）；
    2. **透明**：`op < 1.0f / 255.0f`；
    3. **自适应相机胶囊**：命中任一有效段 `dist(mean, seg_k) < r_k`；
    4. **成熟鬼影**（`iter >= ghost_start`）：`op < 0.04f && peak_blend_[i] < 0.04f && total_renders >= 30 && (iter - birth_iter_[i]) >= grace_iters(V)`；
    5. **跨窗口确认墙后虚像**（`iter >= behind_start_iter + refine_every`）：与 5.4.2 完全同源的保守比值 `r_eff >= 0.85f && behind_ema_[i] >= 1.0f && obs_ema_[i] >= 0.5f && front_ema_[i] < 0.5f * behind_ema_[i] && total_renders >= 5`；
    6. **长期未渲染**（`iter >= stale_steps(V)`）：`unrendered_streak >= stale_steps(V)`。
  - 收集所有空槽至 `free_slots_`（数量 `n_free_after_prune`），记本步硬剪枝总数 `n_pruned`、剪枝后活跃数 `active_after_prune = active_before_prune - n_pruned`、尾部未分配容量 `tail_room = max(0, target_cap_ - model.count)`。

- **Phase 3 — 先定父球需求（两通道平滑协方差分裂规划，仅当 `iter < grow_until_iter`）**：
  - 先计算全场景活跃球 `view_err` 的正均值 $\bar{e}$，得到每球 $\text{NEED}_i = \min(e_i / \max(\bar{e}, 10^{-8}),\; 20.0)^3$。
  - **预算自适应上限**：单轮增长上限随预算缩放：`max_grow = (cfg.max_grow_per_step > 0) ? cfg.max_grow_per_step : max(1, int(ceil(0.05f * target_cap_)))`（默认 `cfg.max_grow_per_step = 0` 表示自动 5%，消除 3M–9M 场景下 50k 硬编码上限导致的容量失血！）。
  - **不淘汰活球前提下的自有余量**（保证 `target_cap_` 顶部 2% 在任何阶段均可达，无热身期盲区）：
    `free_cap = min(n_free_after_prune + tail_room, max(0, target_cap_ - active_after_prune))`
  - **计算本轮换血上限与期望分裂总数 `n_desired_grow`**：
    - 未达 Cap 或未过热身期（`!at_cap || iter < exchange_warmup(V)`）：
      `Q_exchange_max = 0`，`n_desired_grow = min({max_grow, int(0.05f * active_after_prune) + n_pruned, free_cap})`。
    - 达 Cap 且已过热身期（`at_cap && iter >= exchange_warmup(V)`）：
      $$Q_{\text{churn}} = \operatorname{round}\!\left(N_{\text{active}} \cdot q_{\max} \cdot \frac{1}{2}\left(1 + \cos\!\left(\pi\cdot\frac{\text{iter}}{\text{grow\_until\_iter}}\right)\right)\right)$$
      （默认 $q_{\max} = 0.025$），防雪崩上限：
      $$Q_{\text{exchange\_max}} = \operatorname{clamp}\!\left(Q_{\text{churn}} - \frac{n_{\text{pruned}}}{2},\; 0,\; \min\!\left(\lfloor 0.02\cdot N_{\text{active}}\rfloor,\; \max\!\big(0,\; \lfloor 0.04\cdot N_{\text{active}}\rfloor - n_{\text{pruned}}\big)\right)\right)$$
      `n_desired_grow = min(max_grow, free_cap + Q_exchange_max)`。
  - **两通道无放回父球抽取**（清零 `is_parent_flag_`，记录实际抽出的父球数 `n_actual_parents <= n_desired_grow`）：
    - **通道 A — 超屏占比大球拆解（最多占 `n_desired_grow` 的 `15%`）**：
      - 资格：活跃、`op >= min_split_opacity (0.05)`、`max_screen_share_accum[i] > cfg.max_screen_share`；
      - 权重：$w_A(i) = \log_2(\text{share}_i / L_{\text{share}}) \cdot (\text{NEED}_i + 0.1)$；GPU Gumbel-top-k 抽取并置 `is_parent_flag_[i] = 1`。
    - **通道 B — $\text{NEED}^3$ 误差驱动分裂（剩余 `n_desired_grow - n_oversize`）**：
      - 资格：活跃、`!is_parent_flag_[i]`、`error_view_count > 0`、`op >= min_split_opacity (0.05)`、`max_scale >= min_split_scale (1e-4)`；
      - 权重：$w_B(i) = \text{NEED}_i$；若 `cropbox.enabled`，按 `cropbox_growth_inside`（`0.95`）拆分为盒内/盒外两组分别 Gumbel-top-k 抽取（任一组不足时剩余额度自然让渡给另一组），并置 `is_parent_flag_[i] = 1`。

- **Phase 4 — 按需 1:1 匹配退休换血 + 执行平滑协方差感知分裂**：
  - **4a. 死区无条件退休（`peak_blend_ < 0.01f`）**：
    - 在 `iter < stop_refine` 且 `at_cap` 时，对满足 `free_mask[i] == 0 && !is_parent_flag_[i] && peak_blend_[i] < 0.01f` 且已过新生儿宽限的不可见死区球按 `peak_blend_` 升序退休，上限 `min(int(0.01 * active_after_prune), max(0, int(0.04 * active_after_prune) - n_pruned))`，记实际退休数 `n_dead_retired`，其槽位追加进 `free_slots_`（停长精调期 `grow_until_iter <= iter < stop_refine` 只执行此步，不执行 4b/4c）。
  - **4b. 活球精确 1:1 补差换血（仅 `iter < grow_until_iter && at_cap && iter >= exchange_warmup(V)`）**：
    - 计算实际父球需求相对已有空余容量（`n_free_after_prune + n_dead_retired + tail_room`）的精确缺口：
      `n_exchange_needed = max(0, n_actual_parents - (n_free_after_prune + n_dead_retired + tail_room))`
      `n_exchange_cap = min(n_exchange_needed, max(0, Q_exchange_max - n_dead_retired))`
    - 仅当 `n_exchange_cap > 0` 时，在所有满足 `free_mask[i] == 0 && !is_parent_flag_[i]`、已过新生儿宽限（`(iter - birth_iter_[i]) >= grace_iters(V) || total_renders >= 30`）且非高需求（`NEED_i < 4.0f`）的活跃球中，按联合边际敏感度升序排序：
      $$\text{key}_i = \tilde{M}_i = \frac{\text{sens\_ema\_}[i]}{\max\big(\text{sens\_views\_ema\_}[i],\; k(V)\big)}$$
      精确淘汰前 `n_exchange = min(n_exchange_cap, eligible_victim_count)` 个最低敏感度受害者，追加进 `free_slots_`。
    - **数学不变量保证**：绝不出现“先删 12 万活球、后面只分裂 5 万球导致活跃数持续失血”的震荡，且被选中的父球 100% 不会被当作受害者误杀。
  - **4c. 槽位分配与 Brush 平滑协方差感知反相关分裂核 (`smooth_cov_split_kernel`)**：
    - 实际执行分裂数 `n_exec = min(n_actual_parents, n_free_after_prune + n_dead_retired + n_exchange + tail_room)`；优先复用 `free_slots_`，余量顺序分配尾部槽位（`new_count <= target_cap_`）。
    - 对每个被选中的父球 `p` 与分配的目标子槽 `dst`：
      1. 读出 $\mathbf{s} = \exp(\text{log\_scales}[p])$，$s_{\max} = \max(s_0, s_1, s_2)$，$r_j = s_j^2 / \max(s_{\max}^2, 10^{-16})$；
      2. $k_{\max} = (\text{share}_p > L_{\text{share}}) ? \operatorname{clamp}(L_{\text{share}} / \text{share}_p,\; 0.35,\; 1/\sqrt{2}) : 1/\sqrt{2}$；
      3. 各轴缩放：$k_j = 1.0 - r_j(1.0 - k_{\max})$，$\log s'_j = \log s_j + \ln(k_j)$；
      4. 质量守恒局部偏移：$\Delta_{\text{local}, j} = \text{sign}_j \sqrt{\max(1.0 - k_j^2, 0.0)}\cdot s_j$（$\text{sign}_0 = +1$，$\text{sign}_1, \text{sign}_2 \in \{-1, +1\}$ 由 `(iter, p)` 确定性 hash 生成，保持期望各向同性且对薄盘满足 $\Delta_{\text{normal}} \approx 0$ 严格共面！），世界空间偏移 $\boldsymbol{\Delta}_w = \mathbf{R}_p \boldsymbol{\Delta}_{\text{local}}$；
      5. 父球移至 $\boldsymbol{\mu}_p - \boldsymbol{\Delta}_w$，子球置于 $\boldsymbol{\mu}_p + \boldsymbol{\Delta}_w$；
      6. 分离补偿不透明度：$o_{\text{new}} = 1 - (1 - o)^{1/\sqrt{2}}$（在 logit 空间用 `log1p`/`expm1` 稳定计算）；
      7. 子球复制 `quats`、`sh0`、`sb_lobes`、新 `log_scales` 与 `logit(o_new)`，清零 `free_mask[dst] = 0`；
      8. 按 5.5.1 表更新双方 MRNF 持久状态；将 `p` 和 `dst` 均写入 `out_reset_slots`（重置双方 Adam 动量避免位移/透明度跳变后的过冲）；在 `out_surfel_gather_map` 中设置 `map[dst] = p`（继承平面 LAS surfel 锚点与法向）。

- **Phase 5 — Rendered-Only 温和衰减 + 连续语义针状治理 (`post_refine_decay_and_clamp_kernel`)**：
  - **严格门控**：仅对 `free_mask[i] == 0 && rendered_count_accum[i] > 0 && birth_iter_[i] != iter` 的活跃球生效！
  - **实心减免的线性退火不透明度衰减**：
    $$\text{progress} = \operatorname{clamp}\!\left(\frac{\text{iter}}{\max(\text{total\_iterations}, 1)},\; 0,\; 1\right)$$
    $$\text{solid\_relief}(o) = 0.25 + 0.75\,(1 - o)^2$$
    $$o' = \max\!\big(o - d_{\text{opac}} \cdot (1 - \text{progress}) \cdot \text{solid\_relief}(o),\; 10^{-5}\big)$$
    （默认 `d_opac = 0.004f`；半透明浮噪受全额衰减，实心墙面仅受 25% 温和稀疏压力。）
  - **温和对数尺度衰减 + 超屏占比 1.5× 最长轴硬截断兜底**：
    - 对 3 个轴减去 `d_scale * (1 - progress)`（默认 `d_scale = 0.002f`，仅作用于 `ls > -12.0f`）；
    - 若 `max_screen_share_accum[i] > cfg.max_screen_share`：
      `clip_step = logf(fminf(share / L_share, 1.5f))`，按 `expf(2.0f * (ls_d - ls_max))` 权重从 `ls_d` 扣除，仅压长轴保扁平。
  - **连续 `Transition` 语义调制针状治理 (`max_elongation_ratio`)**：
    - 排序三轴 `ls_min <= ls_mid <= ls_max`；
    - $R_{\max, i} = R_{\text{solid}} + (R_{\text{trans}} - R_{\text{solid}}) \cdot \text{trans\_frac\_ema\_}[i]$（默认 $R_{\text{solid}} = 6.0$，$R_{\text{trans}} = 18.0$）；
    - $R_{\text{soft}, i} = 1.0 + 0.5\,(R_{\max, i} - 1.0)$；
    - 软拉回：若 `ls_max > ls_mid + log(R_soft)`，`ls_max -= 0.12f * (ls_max - (ls_mid + log(R_soft)))`；
    - 硬上限：若 `ls_max > ls_mid + log(R_max)`，`ls_max = ls_mid + log(R_max)`（计数入 `stats.clamped_needles`，并可加入 `out_reset_slots` 或仅清零对应球 scale 动量——后者更轻，建议将针状硬截断超标球仅置回边界，不破坏其颜色/位置 Adam 状态）。

- **Phase 6 — 窗口累积器清零与统计回读**：
  - 清零所有窗口累积缓冲；仅回读 1 次固定大小 pinned 整型数组（`PinnedBuffer<int>`，12 个 int）填充完整 `MrnfRefineStats`。

#### 5.5.5 `morton_reorder` 与 `crop_to_roi`
- `morton_reorder` 压缩活跃球至 `[0 .. active_count - 1]` 并按 63-bit Morton 码排序时，**必须同步按 `new_to_old` 置换全部 9 个持久化 MRNF 状态缓冲**（`peak_blend_`、`sens_ema_`、`sens_views_ema_`、`behind_ema_`、`front_ema_`、`obs_ema_`、`trans_frac_ema_`、`birth_iter_`、`visit_state_`）以及所有窗口累积缓冲，确保重排后状态零错位。
- 新增 `MrnfController::crop_to_roi(const OrientedCropBox& cropbox, MrnfModelBuffers& model, GpuBuffer<int>& out_new_to_old, cudaStream_t stream)`：标记盒外球 `free_mask = 1` 并立即调用 `morton_reorder` 压缩，返回裁剪后活跃球数。

---

### 5.6 Trainer 生命周期、Checkpoint 与配置契约

1. **训练主循环触发点（[trainer.cpp](file:///c:/Users/youwu/Documents/GeosunSplat/src/engine/trainer.cpp)）**：
   - `iter > 0 && iter % refine_every == 0 && iter < stop_refine`：`mrnf_.refine(..., Full)`，记录结构化日志：
     `[MRNF iter={}] active={} (cap={}, at_cap={}) | pruned: dead={}, cap={}, ghost={}, behind={}, stale={} | reclaimed={} | split: oversize={}, need={} | needles={}`
   - `iter == stop_refine`（且 `stop_refine > 0 && stop_refine < iterations`）：`mrnf_.refine(..., CleanupOnly)` + `morton_reorder`。
   - `iter == iterations - 1`：`mrnf_.refine(..., FinalCleanup)` + `morton_reorder`。
   - `Trainer::run()` 在完成 `evaluate()` 之后（且 `!stopped && cfg_.crop_to_cropbox && cropbox_.enabled`）：调用 `crop_to_roi` 并同步 `model_.resize` / `optimizer_.permute_state` / `surfel_prior_.gather_from_indices` + `record_params_ready(stream)`，并打印裁剪前后活跃球数日志。
   - 这样保证：① 终评 `evaluate()` 保留完整外部上下文不虚降 PSNR；② Headless 导出（`.ply`/`.sog`）与 GUI 终态展示自动拿到干净 ROI 裁切模型。
2. **Checkpoint 续训安全（`Trainer::restore_from_checkpoint`）**：
   - 续训恢复 `start_iter_` 后调用 `mrnf_.on_checkpoint_restore(start_iter_, int(model_.count()), stream)`：重置 `birth_iter_` 为 `start_iter_`、`visit_state_` 清零、`peak_blend_` 复位为 `0.5f`、`sens_ema_` / `sens_views_ema_` / `behind_ema_` / `front_ema_` / `obs_ema_` 清零，避免续训首个 refine 窗口把已有收敛球当作“零敏感度”误删。
3. **配置与内存预算（[train_config.def](file:///c:/Users/youwu/Documents/GeosunSplat/src/model/train_config.def) & [scene_policy.cpp](file:///c:/Users/youwu/Documents/GeosunSplat/src/io/scene_policy.cpp)）**：
   - `train_config.def` **无需新增任何用户侧场景开关**，保持交付 CLI 接口完全稳定！`MrnfConfig` 内部持有干净的物理常数默认值（`max_grow_per_step = 0` 即自动 5% 预算、`hole_sens_weight = 1.0f`、`oversize_split_fraction = 0.15f`、`reclaim_max_fraction = 0.025f`、`reclaim_step_cap = 0.02f`、`solid_elongation_ratio = 6.0f`、`transition_elongation_ratio = 18.0f`、`noise_gain = 0.25f`），便于单元测试覆盖。
   - [scene_policy.cpp](file:///c:/Users/youwu/Documents/GeosunSplat/src/io/scene_policy.cpp#L94) 的 `kBytesPerSplat` 从 `280` 上调至 `328`（准确计入新增的 9 个持久化状态与稀疏帧缓冲，确保 12 GB 显卡满编不 OOM）。

---

### 5.7 交由实现者自主裁决的工程细节（Left to the Builder）
- CUDA 核函数的 blockDim（默认 256）与 CUB 临时缓冲扩容策略（复用已有 `cub_tmp_`）。
- 确定性无状态 hash 混合函数（如 PCG/Murmur3 finalizer）与 Box-Muller 的具体实现。
- `MrnfController` 内部 scratch 缓冲命名与辅助函数拆分（保持单文件清晰或按 `init/prune/split/morton` 分段）。
- 日志打印频率节流（建议每次 refine 打 `debug`、每 5 次 refine 及 `stop_refine`/`final_iter` 打 `info`，避免刷屏）。

---

## 6. 验证策略

### 6.1 单元测试（`tests/test_train.cpp` + `tests/test_raster.cpp`，CTest 全绿）
删除所有 `target_cap > 64` 绕过路径后，新增针对性确定性单测：
1. **精确移除微扰单测（`test_raster.cpp`）**：
   - 构造两层同色高不透明重叠球 + 单层黑底墙球（包括 `v_rgb == 0 && err_p == 0` 收敛态） + 高反差细线球 + 天空像素浮噪球；验证反向输出的 `frame_marginal_sens` 满足：单层防洞球 >> 重叠背层球，前层球 $\approx 3\times$ 背层球，高反差细线 >> 重叠背层球，收敛态白墙仍保有空洞敏感度，天空浮噪球 $= 0$；验证 `mask_band == Transition` 准确累加 `frame_transition_weight` 与前景分母 `frame_fg_weight` 且不被邻近 `Sky` 像素稀释。
2. **`MrnfController` 核心不变量单测（`test_train.cpp`）**：
   - `at_cap` 防死锁测试：满编状态下同时存在死球与低敏感度球，验证剪枝与换血/分裂在同一 refine 内正常协同，活跃数稳定在 `target_cap_`；
   - 联合敏感度回收测试：验证低敏感度冗余球被优先回收，高空洞敏感度单层球受保护；
   - 平滑协方差分裂测试：验证针状球只缩长轴、扁平圆盘厚度轴 $s_{\min}$ 保持不变且子球严格共面、超 `max_screen_share` 大球精准缩至阈值以下；
   - 连续语义针状上限测试：验证 `trans_frac_ema = 0` 钳制至 `6.0`、`trans_frac_ema = 1` 放宽至 `18.0`；
   - `d10` 自适应相机胶囊测试：验证近墙处半径自动收缩不误删墙面点，空旷处正常清除路径内浮噪；
   - 跨窗口 `behind_ema` 与 `front_ema` 对抗剪枝测试、`CleanupOnly`/`FinalCleanup`/`crop_to_roi` 与 `morton_reorder` 全状态置换一致性测试。

### 6.2 实景全链路回归验收（结果追加至 `GeosunPre/docs/experiments.md`）
使用统一默认配置（**零场景调参**）在四类代表场景跑完整训练与评测：
- `展厅`（588 视图，室内白墙 + 反光地面 + 近景弹窗）
- `电力`（740 视图，`Transition` 架空细电线 + 砾石地防空洞）
- `树林`（635 视图，高频枝叶与前景遮挡）
- `公园`（4,308 视图，超长轨迹低可见率与半衰期稳定性）

验收维度：Diffuse(PPISP) PSNR/SSIM/LPIPS、`max_screen_share > 0.08` 残留球数、出口模型 `op < 0.01` 幽灵占比、掠射角与砾石地目视空洞检查、总训练耗时及反向耗时增量记录。
