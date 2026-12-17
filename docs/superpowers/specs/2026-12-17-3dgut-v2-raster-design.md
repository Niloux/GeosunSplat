# GeosunSplat 3DGUT 2.0 光栅化内核稳健升级设计文档

- **日期**：2026-12-17
- **范围**：`src/engine/raster/`、`src/model/train_config.def`、`src/engine/trainer.cpp`、`src/engine/eval/`、`src/app/headless_runner.cpp`、`src/gui/`、`tests/test_raster.cpp`
- **关联背景**：在不破坏 `GeosunSplat` 既有 Clean-Room 3DGUT 单底座（160° Kannala-Brandt 双鱼眼 + `SO(3)` 卷帘快门 + LiDAR 深度/法向/free-space/behind-surface 监督 + Anchored-MRNF v2 + 1-warp 脉动波前反向核 `STACK=0`）的前提下，吸收 2024–2026 年经过验证的三项底层渲染增强。

---

## 1. 目标、非目标与硬约束

### 目标
1. **消除大斜视角/近景扁平高斯排序倒挂（Popping）**：将 16×16 Tile 排序键由全局相机中心欧氏距 `r_sort` 升级为 **Per-Tile 精确射线峰值深度 $\tau_{\text{tile}}$**（StopThePop Level 1/2 思想）。
2. **鱼眼雅可比标定 2D 横向 Mip 滤波**：以闭式 $2\times 2$ 伪逆替换现有各向同性 3D 平滑 `v_mip = 0.1 * r^2 / f_avg^2`（GOFish Sec. 4.2 思想），精确建模 160° 鱼眼中心到边缘的径向/切向采样各向异性，**零视线方向深度吹厚**、截断虚假沿射线位置梯度，并从前/反向像素内循环彻底消除 `q_mip[3]` 开销。
3. **保守边缘越界兜底 + 鱼眼二阶曲率余量 + 3D 椭球-Tile 视锥预剔除**：修补大高斯中心略越 `max_theta` 时的整颗丢弃漏洞，对高曲率边缘足迹补充二阶曲率与弧矢（banana sagitta）余量，并用无矩阵求逆的 4 平面 3D 椭球支撑函数剔除空 Tile（GOFish + SimULi 思想）。
4. **独立 A/B 开关与契约完整**：三项升级在 `GaussianViewPod`、`TrainConfig`（CLI & JSON）、`DiffuseEvaluator`、`--eval-only` 与 GUI `RenderSettings` 中均具备独立布尔开关，便于在 `室内` / `小场景` 上做逐项定量消融。

### 非目标与反目标
- **不重写脉动波前反向核**（不引入训练期逐像素乱序 $k$-buffer，守住 `sm_120` `STACK=0` 与 `~4.4–7.4 ms` 反向吞吐）。
- **不改动 `.ply` / `.sog v2` 导出格式**（播放端已明确可支持 `eval3d`）。
- **不引入 OptiX / Vulkan 跨栈依赖**，不触及训练期反光吸收（线 2 留待后续独立设计）。
- **不破坏已有 13 项光栅单测及 Split-K / RGB-Fast 一致性**。

---

## 2. 方案对比与选型结论

| 方案 | 核心思路 | 权衡与取舍结论 |
| --- | --- | --- |
| **方案 1（已选定）** | **零破坏脉动波前全栈 3DGUT 2.0**：每帧预计算 `TileFrustum[num_tiles]`（80B/Tile），共享服务 Per-Tile 精确射线 $\tau_{\text{tile}}$ 排序与 4 平面 3D 椭球视锥剔除；将闭式 `GOFish` 标定横向 Mip 折叠进 `PrecompSplat::M[9]` 与 `ps.opac` | **最优**：反向脉动波前零改动、像素内循环更精简、`PrecompSplat` 反降为 `96B`（-14.3% 显存带宽）、前反向严格一致、每项可独立 A/B |
| 方案 2 | 训练期真·逐像素 $k$-buffer（StopThePop Level 3） | 必须推翻 1-warp 脉动波前反向核改回逐像素线程反向，预期反向变慢 +40%–120% 且易寄存器溢出，不适合近期稳健路线 |
| 方案 3 | 仅做标定 Mip 与边界修补，不动排序 | 保留了斜视贴墙/地板高斯的中心距倒挂，而方案 1 的 Per-Tile $\tau_{\text{tile}}$ 排序借助 `TileFrustum` 几乎零额外成本 |

---

## 3. 详细数学与核设计

### 3.1 共享基础：每帧预计算 `TileFrustum[num_tiles]`
新增轻量 CUDA 核 `precompute_tile_frustums_kernel`（共 `num_tiles` 个线程，1600×1600 下仅 10,000 线程、耗时 ~0.01 ms、占 ~800 KB 临时显存，常驻 L2）：
```cpp
struct alignas(16) TileFrustum {
    float o_w[3];         // Tile 中心射线世界系起点（含 SO(3) 卷帘平移）
    float rs_origin_pad;  // Tile 内 9 个采样射线起点相对 o_w 的最大欧氏偏移（全局快门为 0）
    float d_w[3];         // Tile 中心单位射线世界系方向（含 SO(3) 卷帘旋转）
    uint32_t valid_mask;  // 低 4 位标记 4 个侧平面是否有效（极低分辨率超大张角回退保护）
    float planes[4][3];   // 4 个外法向单位向量 n_m（满足 Tile 内全部采样射线 n_m · d <= 0）
}; // 80 bytes (5 x float4)
```
对每个 16×16 Tile，取有效像素矩形 `[x0, x1] × [y0, y1]` 的 **4 角 + 4 边中点 + 中心共 9 点**，调用统一的 `generate_uv_ray(cam, u, v, o_k, d_k)`：
- 四条边初始法向 $\mathbf{n}_m = \text{normalize}(\mathbf{d}_a \times \mathbf{d}_b)$，强制 $\mathbf{n}_m \cdot \mathbf{d}_c < 0$（指向 Tile 外部）；
- 若因鱼眼桶形曲率导致边中点出现 $\max_k (\mathbf{n}_m \cdot \mathbf{d}_k) > -10^{-4}$，则沿 $-\mathbf{d}_c$ 微倾外展至全部 9 条射线严格满足 $\mathbf{n}_m \cdot \mathbf{d}_k \le 0$（带 $10^{-3}$ 曲率余量）；若单 Tile 张角退化过大（$\min_k \mathbf{d}_c \cdot \mathbf{d}_k \le 0.25$），置该侧平面无效（保守放行）。

---

### 3.2 模块 1：Per-Tile 精确射线峰值深度 $\tau_{\text{tile}}$ 排序（`tile_ray_sort`）
在 `bake_vis_splats_and_emit_keys_kernel` 发射 `(tile_id, depth_bits)` 时，若 `gaussians.tile_ray_sort == true`：
1. 读取 L2 缓存的 `tf = tile_frustums[tile_id]`；
2. 利用已烘焙的 `ps.M` 与 `ps.mean_w` 计算：
   $$\mathbf{o}_g = \mathbf{M}(\mathbf{o}_t - \boldsymbol{\mu}_w), \qquad \mathbf{d}_g = \mathbf{M}\mathbf{d}_t, \qquad \tau_{\text{tile}} = -\frac{\mathbf{o}_g \cdot \mathbf{d}_g}{\max(\mathbf{d}_g \cdot \mathbf{d}_g,\ k_{\text{MinRaySq}})}$$
   （全局快门下 $\mathbf{o}_g$ 在 Tile 循环外只算一次）；
3. **物理范围安全钳制（防掠射平行射线产生负值或无穷大）**：
   任何真实穿过 $k_\sigma$ 椭球的交点必然满足三角不等式 $\tau \in [\max(\text{near\_plane},\ r_{\text{sort}} - r_{\text{bound}}),\ r_{\text{sort}} + r_{\text{bound}}]$。若 $\tau_{\text{tile}}$ 非有限或 $\le 0$，回退为沿中心射线投影距离 $\max(\text{near\_plane}, (\boldsymbol{\mu}_w - \mathbf{o}_t)\cdot \mathbf{d}_t)$ 再钳制入该区间，确保写入 `uint32_t` 基数排序键的浮点值严格非负有限、绝对单调。

---

### 3.3 模块 2：`GOFish` 闭式鱼眼/针孔标定 2D 横向 Mip 滤波（`mip_filter`）

#### 前向构造（FP64 内部求解，零 QR 循环）
对相机快门坐标系点 $\mathbf{p} = \text{mean\_c\_s}$：
1. 构造垂直于视线 $\mathbf{e}_{\text{ray}} = \mathbf{p}/\|\mathbf{p}\|$ 的正交基 $\mathbf{E}_{\text{cam}} = [\mathbf{e}_{\text{rad}}, \mathbf{e}_{\text{tan}}]$；
2. 分别解析计算针孔或 Kannala-Brandt 鱼眼 $2\times 3$ 雅可比 $\mathbf{J}_{\text{cam}}$，投影到正交基得满秩 $2\times 2$ 矩阵 $\mathbf{A} = \mathbf{J}_{\text{cam}}\mathbf{E}_{\text{cam}}$；
3. 转回世界系（含 `SO(3)` 卷帘逆旋 $\mathbf{R}_{\text{c2w}} = \mathbf{R}_{\text{w2c}}^\top \operatorname{Exp}(-s[\boldsymbol{\omega}]_\times)$）：
   $$\mathbf{J}_w = \mathbf{A}\,[\mathbf{e}_{1,w}, \mathbf{e}_{2,w}]^\top, \qquad [\mathbf{u}_1, \mathbf{u}_2] = \mathbf{J}_w^+ = [\mathbf{e}_{1,w}, \mathbf{e}_{2,w}]\,\mathbf{A}^{-1}$$
   $$\mathbf{F}_w = \gamma\,(\mathbf{u}_1\mathbf{u}_1^\top + \mathbf{u}_2\mathbf{u}_2^\top) \quad (\gamma = k_{\text{MipFilterVar}} = 0.1\,\text{px}^2)$$
   特性：**$\mathbf{F}_w \mathbf{e}_{\text{ray},w} = \mathbf{0}$**（严格秩-2 横向滤波，零深度吹厚），在 160° 鱼眼边缘精确反映 $\theta_d'(\theta)$ 与 $\sin\theta/\theta_d(\theta)$ 的各向异性；在针孔光轴上严格退化为 $\operatorname{diag}(z^2/f_x^2, z^2/f_y^2, 0)$。
4. 构造 $\mathbf{C}_w = \boldsymbol{\Sigma}_w + \mathbf{F}_w$，计算 2D 投影协方差 $\mathbf{S} = \mathbf{J}_w \boldsymbol{\Sigma}_w \mathbf{J}_w^\top$，由于 $\mathbf{J}_w\mathbf{F}_w\mathbf{J}_w^\top = \gamma I_2$，能量补偿标量直接闭式得到：
   $$m_{i,v} = \sqrt{\frac{\det(\mathbf{S})}{\det(\mathbf{S} + \gamma I_2)}} \in [0, 1]$$
5. 在 `bake_vis_splats_and_emit_keys_kernel` 中对 3×3 SPD 矩阵 $\mathbf{C}_w$ 做 FP64 Cholesky 分解 $\mathbf{C}_w = \mathbf{L}\mathbf{L}^\top$，写入 `ps.M = L^{-1}`（满足 $\mathbf{M}^\top\mathbf{M} = \mathbf{C}_w^{-1}$）、`ps.opac = opac * m_iv`、`ps.mip_scale = m_iv`。
6. **像素内循环与内存瘦身**：`PrecompSplat` 移除 `q_mip[3]`，由 `112B` 降至 **`96B`（`6 × float4`）**；`SharedFwdSplat`、`SharedSplatRgbFast`、全部 4 个前向核及反向像素内循环彻底移除 `q_mip` / `c_mip` 分支，实现 **开 Mip 与不开 Mip 像素循环等速**。

#### 反向 VJP（`raster_backward_kernel`，截断 $\mathbf{J}_w, \mathbf{F}_w$ 对 `mean` 梯度）
像素循环外（每个活跃高斯仅执行一次，全标量寄存器无栈数组，保 `STACK=0`）：
- `g_logit_opac = (g_opac_photo + g_opac_dir) * m_iv * opac * (1 - opac)`；
- 由 $\mathbf{M}^\top\mathbf{M} = \mathbf{Q} = \mathbf{C}_w^{-1}$ 严格推导（已对标量、3D 对角/非对称 Cholesky 与交叉项验证因子 $\frac{1}{2}$）：
  $$\mathbf{H} = \mathbf{M}^\top \mathbf{G}_M, \qquad \mathbf{G}_C = -\frac{1}{4}\!\left(\mathbf{H}\mathbf{Q} + (\mathbf{H}\mathbf{Q})^\top\right)$$
- 能量补偿项对 $\boldsymbol{\Sigma}_w$ 的精确梯度（$v_m = g_{\text{opac\_photo}}\cdot\text{opac}$）：
  $$\mathbf{G}_S = \frac{v_m \cdot m_{i,v}}{2}\!\left(\mathbf{S}^{-1} - (\mathbf{S} + \gamma I_2)^{-1}\right), \qquad \mathbf{G}_\Sigma = \mathbf{G}_C + \mathbf{J}_w^\top \mathbf{G}_S \mathbf{J}_w$$
- 拉回 `log_scales` 与 `R_g`（叠加法向梯度后调用 `quat_to_rotmat_vjp`）：
  $$\mathbf{W} = \mathbf{G}_\Sigma \mathbf{R}_g, \qquad g_{\log s_k} = 2 s_k^2 (\mathbf{r}_k^\top \mathbf{W}_{:,k}), \qquad \mathbf{G}_{R,:,k} = 2 s_k^2 \mathbf{W}_{:,k}$$

---

### 3.4 模块 3：保守边缘越界兜底 + 曲率余量 + 4 平面 3D 椭球视锥剔除（`conservative_bounds`）
1. **鱼眼中心越界恢复**：当 `cam.model_id == 5` 且通过 `in_fisheye_fov` 检验、但严格 `project_cam0_point_rs(..., false)` 失败时，以 `clamp_to_max_theta = true` 重试；成功后不再使用退化 UT 切椭圆，改由球锥角半径构造保守包围盒交由 3D 视锥剔除精筛（针孔 `mean_c_s.z > near_plane` 裁剪语义保持不变）。
2. **二阶鱼眼曲率与弧矢余量**：对未越界鱼眼高斯，按真实角跨度补充 $\Delta_{\text{curv}} = f_{\text{avg}}(\frac{1}{2}|\theta_d''(\theta)|\Delta\theta_{\text{eff}}^2 + \theta_d(\theta)(1-\cos\Delta\phi_{\text{eff}}))$ 像素余量（上限 `0.25 * max(ext_x, ext_y)`），小高斯近零膨胀，边缘大弯曲足迹不漏 Tile。
3. **4 平面 3D 椭球支撑函数剔除**：对任一候选 Tile 平面 $m$（有效位为 1），若
   $$\mathbf{n}_m \cdot (\boldsymbol{\mu}_w - \mathbf{o}_t) - k_\sigma \sqrt{\mathbf{n}_m^\top \mathbf{C}_w \mathbf{n}_m} \;>\; r_{\text{rs\_pad}}$$
   则整颗 3D 椭球严格位于视锥外侧，安全剔除。公式**仅依赖正向协方差 $\mathbf{C}_w$、永不对 $s_{\min}$ 求逆**，对 0.5 mm 超薄贴墙 surfel 同样严密无数值爆炸；`project_count_kernel` 与 `bake_vis_splats_and_emit_keys_kernel` 共享完全相同的内联判定函数保证 `tile_counts` 与发射键严格一致。

---

## 4. 配置、调用链与验证清单

### 开关默认值与传递链
| `TrainConfig` 字段 | CLI 参数 | 默认值 | `GaussianViewPod` | GUI `RenderSettings` |
| --- | --- | :---: | --- | --- |
| `use_mip_filter` | `--use-mip-filter` | `false`（待实景 A/B 后决定是否默认开启） | `mip_filter` | `mip_filter`（复用现有 `vp_mip`） |
| `raster_tile_ray_sort` | `--raster-tile-ray-sort` | `true` | `tile_ray_sort` | `tile_ray_sort` |
| `raster_conservative_bounds` | `--raster-conservative-bounds` | `true` | `conservative_bounds` | `conservative_bounds` |

三项全部透传至 `Trainer::step_frame()`、`Trainer::evaluate()`、`DiffuseEvaluator::evaluate_view()`、`run_headless_eval_only()` 与 `CudaViewportRenderer`。

### 单元测试与实景 A/B 验收计划（待用户通知后执行）
1. 回归 `geosunsplat_tests` 全量单测（含新增 4 项专项单测：斜视排序翻转修复与旋转不变性、标定鱼眼 Mip 各向异性/零深度吹厚/中心差分验证、越界中心恢复与 3D 椭球视锥剔除、RGB-Fast 与 Split-K 一致性）。
2. `windows-release` `/W4` 零警告构建、`ptxas` 核查 `STACK=0` 与寄存器占用。
3. 在 `室内` 与 `小场景` 上跑四组 A/B（基线 vs `+tile_ray_sort` vs `+conservative_bounds` vs `+use_mip_filter`），对比 `Diffuse(PPISP)` PSNR/SSIM、`normal_angle_deg`、`depth_absrel`、单步 `fwd/bwd ms` 与峰值显存，结论记入 `GeosunPre/docs/experiments.md`。
