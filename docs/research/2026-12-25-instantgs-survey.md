# InstantGS 技术调研与 GeosunSplat 借鉴评估

- **调研日期**：2026-12-25
- **对象仓库**：[jonggul2/InstantGS](https://github.com/jonggul2/InstantGS)（Apache-2.0，主分支 `main`）
- **对应论文**：*InstantGS: Redesigning 3D Gaussian Splatting for Subsecond Training*（Jongyoon Kim, Jungdam Won，首尔大学，[arXiv:2612.29510](https://arxiv.org/abs/2612.29510)）
- **对标代码基线**：`GeosunSplat` @ `9970164a0`（2026-12-25，3DGUT + MRNF + SH0/Spherical Beta + 稀疏 LAS 几何监督）

---

## 1. 核心结论

1. **适用范围**：对上游 `GeosunPre`（双鱼眼 + LAS 预处理）直接参考价值较低；对下游 `GeosunSplat` 有较高参考价值。
2. **已有积累**：`GeosunSplat` 已自行实现了 InstantGS 的相当一部分系统优化（块量化 Adam + 随机舍入、`SH0 + 2 SB` 绕过高阶 SH 带宽、收缩空间 Morton 重排、LPT tile 调度、32-bit 子 tile 掩码排序键、4×8 warp 蝶形规约 + 128B 对齐写入、颜色端/MRNF 后处理融合）。
3. **高 ROI 补强项（与 3DGUT 正交）**：
   - 优化器 Fisher 二阶剪枝分数 $\Delta \mathcal{L}_i \approx \frac{1}{2}\frac{v_i}{(1 - o_i)^2}$（零额外渲染，极低改动成本）。
   - 重 tile 沿高斯列表分段并行（Forward 多 Block + 段边界 checkpoint；Backward 多 Warp 动态队列领段），缓解高重叠区域尾延迟。
   - 单 Pass 滑窗直出图像 Loss 梯度，消除 3 张全尺寸 FP16 `dm_*` 中间偏导图读写。
   - 将几何端 Adam 更新进一步融合进 `visible_splat_aos_vjp_scatter_kernel`，消除紧凑几何梯度的写/读/清零往返。
   - Device 侧计数 Radix Sort（彻底消除每步 D2H 同步）、渐进分辨率（ResGS）及 PTX 弱序归约 / L2 Prefetch（需先 Profiling 确认瓶颈占比）。
4. **不建议照搬项**：2D 针孔投影 + `half2` Cholesky 椭圆 + Tensor Core MMA 矩归约（与 3DGUT 世界光线求交及鱼眼/卷帘快门不兼容）、SAD-GS 结构张量网格分裂、3×3 SSIM + 强 $L_2$ 极少步数配方、激进固定预分配（忽略低显存与 OOM 退避）。

---

## 2. InstantGS 性能与真实加速来源拆解

### 2.1 基准成绩（单卡 RTX 5090，Linux，CUDA 12.9）

注：Mip-NeRF360 室外为 4× 降采样、室内为 2× 降采样；训练时间不含 4 ms（已融合 CUDA 核）的 2D 结构张量预处理。

| 配置 | 数据集 | Time (s) | PSNR | SSIM | LPIPS | FPS | 高斯数 N |
|---|---|---:|---:|---:|---:|---:|---:|
| InstantGS (Fast, 1000 iter, B=4→2) | Mip-NeRF360 | 0.60 | 27.32 | 0.822 | 0.217 | 6765 | 1.5M |
| | Tanks&Temples | 0.53 | 23.58 | 0.857 | 0.172 | 6810 | 0.8M |
| | Deep Blending | 0.31 | 30.22 | 0.910 | 0.252 | 11214 | 0.8M |
| InstantGS (Quality, 1600 iter, B=8→2) | Mip-NeRF360 | 2.41 | 28.17 | 0.834 | 0.195 | 3683 | 3.3M |
| | Tanks&Temples | 1.91 | 24.66 | 0.874 | 0.146 | 3671 | 1.8M |
| | Deep Blending | 1.07 | 30.45 | 0.914 | 0.233 | 7567 | 1.6M |

### 2.2 逐项消融与 GPU Profile（Mip-NeRF360，论文 Table 2 & Table 3）

| 阶段 | 核心改动 | 耗时 (s) | 阶段倍率 | GPU Idle (ms) | 显存流量 (TB) | Warp 指令数 | 点数 N |
|---|---|---:|---:|---:|---:|---:|---:|
| 基线 SAD-GS | 结构张量引导分裂 | 40.8 | — | 2875 | 34.93 | 15.41T | 3.5M |
| 1. Base Pipeline | Long-Axis Split + GDAGS + LiteGS（Morton/LPT/16×8/FP16）+ Taming 可见更新 + ResGS 渐进分辨率 + SuGaR 二值熵 | 26.0 | 1.57× | 2774 | 22.40 | 6.54T | 2.5M |
| 2. Evidence-Guided Density Control | 3×3×3 探针选点分裂 + 优化器 Fisher 剪枝 | 22.1 | 1.18× | 3025 | 16.74 | 5.65T | 1.8M |
| 3. Overhead Reduction | CUDA 核融合 + 去 D2H 同步 + **CUDA Graph 原地更新节点** + 视锥外跳过投影 + 张量复用 | 12.2 | **1.81×** | **385** | 10.39 | 4.22T | 1.8M |
| 4. Storage & Updates | MXINT8 转置 `[45,N]` SH-rest + MXFP8 32-点块 Adam + **反向内融合更新** + 预留容量 | 7.65 | **1.60×** | 302 | **4.06 (-61%)** | 4.01T | 1.8M |
| 5. Rasterization & Loss | **Device 侧计数 Onesweep Radix Sort（64-bit key-only）** + **多视角合批** + **重 tile 分段并行 + Tensor Core MMA 归约** + `half2` 双高斯 + **单核直出 Loss 梯度**（3×3 SSIM） | **1.78** | **4.30×** | **12** | **1.50 (-63%)** | **1.49T** | 1.7M |
| 6. Training Recipe | 1000 iter、batch 4→2、4×→2×→1× 降采样、$L_1 + \text{DSSIM} + \lambda_2 L_2$、$\beta_1=0.6$ | **0.60** | **2.97×** | 4 | 0.48 | 0.55T | 1.5M |

**关键洞察**：算法控点只贡献 1.18×，系统工程重构（阶段 3–5）合计贡献 **~12.5×**（显存流量从 16.74 TB 降至 1.50 TB，Idle 从 3025 ms 降至 12 ms），再叠加少迭代大 Batch 配方（2.97×）才达到亚秒级。

### 2.3 InstantGS 核心源码索引（便于后续定点查阅）

| 模块 | 源码文件 | 关键实现细节 |
|---|---|---|
| CUDA Graph 原地更新 | `instantgs/common/launch_graph.h` | 6 槽拓扑缓存 + `cudaGraphExecKernelNodeSetParams` 原地更新 grid/参数（CUDA 12+）+ 前/后台节点优先级 |
| 量化存储与编码 | `instantgs/common/formats.h`, `quantization.cuh` | 32-Gaussian 块 MXFP8 E4M3（`m`, `sqrt(v)`）+ `sqrt(v)` 随机舍入；SH-rest MXINT8 转置 `[45, N]` |
| Device 侧计数排序 | `instantgs/common/radix_sort.cu`, `rasterizer/pairs.h` | 直接读取显存中的 `n_isects` 执行 Onesweep Radix Sort，64-bit key-only（无 value 数组），配合异步溢出重放 |
| 近似重优先 Tile 调度 | `instantgs/rasterizer/tile_schedule.cuh` | 基于 `__clz` 的对数分桶直方图 + 扫描重排，近似 LPT 且低开销 |
| 前向重 Tile 切分与 `half2` | `instantgs/rasterizer/forward.cu` | Cholesky 扫描线线性化 + `half2` 双高斯同步混合 + 超长重 tile 多 Block 切分 + 段边界 `(T, color)` checkpoint |
| 反向多 Warp 分段与 MMA | `instantgs/rasterizer/backward.cu` | 动态 `work_counter` 按段认领桶 + Tensor Core `mma.sync` 像素矩归约 + `red.relaxed.gpu.global.add.f32` + 前向差分 |
| 反向融合优化器 | `instantgs/rasterizer/backward_step.cu`, `training/adam.cuh` | 投影反传 + 正则化 + MXFP8 Adam 更新合并单核 + warp 级 `prefetch.global.L2` |
| 单核直出 Loss 梯度 | `instantgs/training/loss.cu` | 纵向条带（strip）+ warp shuffle 滚动窗口，单核直出 `dL/dpx`（不落盘中间张量、不算标量 loss），3×3 SSIM |
| 证据引导密度控制 | `instantgs/training/densification/densification_kernels.cu` | 3×3×3 探针选点分裂 + 优化器二阶矩 Fisher 剪枝 |

---

## 3. 与 GeosunSplat 现状逐项对标

| 维度 | InstantGS | GeosunSplat 现状（关键源码） | 差距与结论 |
|---|---|---|---|
| **Adam 量化 + 随机舍入** | 32-点块 MXFP8 E4M3（`m`, `sqrt(v)`）+ 随机舍入 | 已有 8/16-bit 块量化 `(u, log_s)` + 随机舍入（`GSPLAT_ADAM_SR`）+ `lazy_step`（`src/training/joint_adam_codec.hpp`）；SB 采用 16-bit shrank（`src/training/optimizer/cuda/src/adam_sb_joint.cu`） | **基本拉平**（`log_s` 动态范围覆盖更稳） |
| **高阶 SH 带宽** | MXINT8 + 转置 `[45, N]` | 架构级绕过：固定 `SH0 + 2 Spherical Beta` 并在导出时剥离为纯 `SH0` | **无需借鉴** |
| **Morton 重排** | 密度事件后执行 | 已有收缩空间 Morton 重排且零额外显存借用空闲 Rasterizer Arena（`src/training/morton_reorder.cpp`） | **已有** |
| **排序与 LPT 调度** | 分桶近似 LPT + 64-bit key-only + Device 侧计数 Onesweep | 已有精确 LPT（`use_lpt_tile_order`）、32-bit 紧凑键 + 8×8 子 tile 掩码（`isect_keys32`）、推测性异步 D2H（`src/training/rasterization/gsplat/Intersect.cpp`），但仍依赖 host 侧 `spec_cap`/等待及独立 `flatten_ids` | **可补强（去 host 计数同步）** |
| **重 Tile 并行度** | Forward 多 Block 切分 + 段 checkpoint；Backward 多 Warp 动态队列领段 | 单 tile / sub-tile 内串行遍历完整高斯列表（`RasterizeToPixelsFromWorld3DGSFwdImpl.cuh`, `RasterizeToPixelsFromWorld3DGSBwdMicro.cuh`）；微核已有 4×8 warp 蝶形规约 + 128B sector 对齐写入 `CompactVjpLine` | **明显缺口（高重叠尾延迟）** |
| **反向参数更新融合** | `backward_step.cu` 一步完成反传 + 正则 + Adam | 颜色端已融合 `SH0`/`SB`（`step_gut_fused_sh0` / `step_gut_fused_sb` in `adam_optimizer.cpp`），MRNF 折叠已融合进 `visible_splat_aos_vjp_scatter_kernel`（`RasterizeToPixelsFromWorld3DGSBwdCdim3.cu`），但几何端仍写 `CompactVjpLine` → `adam_step_joint_contiguous_batched` → `clear_compact_geom_aos_kernel` | **可继续融合几何端** |
| **图像 Loss 梯度** | 单核滑窗直出 `dL/dpx`，无中间图、无标量归约 | `FusedL1SSIMWorkspace` / `DecoupledFusedL1SSIMWorkspace` 两趟执行，读写 3 张全尺寸 FP16 `dm_*` 偏导图（`src/training/kernels/ssim.cuh`） | **明显缺口（高分辨率带宽）** |
| **剪枝准则** | 优化器 Fisher 二阶近似 $\frac{1}{2}\frac{v_i}{(1-o_i)^2}$ | MRNF `retire`/`exchange` 基于 `blend_peak`、覆盖度面积与 `NEED` 保护（`src/training/strategies/mrnf_retire.cpp`, `mrnf_growth.cpp`） | **低成本高价值候选** |
| **批大小 / Graph / 渐进分辨率** | `B=2~8` + CUDA Graph + `4×→2×→1×` | 单视角 `C=1`、无 CUDA Graph、无渐进分辨率；`scene_policy.cpp` 按视角数推导 `20k–120k` 步与最高 `24M` 上限 | **视 Profiling 条件引入** |

---

## 4. 建议借鉴与落地路线（按 ROI 分级）

### Tier 1：低成本高确定性，优先验证

1. **优化器 Fisher 剪枝分数融入 MRNF / 末期压缩**
   - **公式**：将移除第 $i$ 个高斯（$o_i \to 0$）的损失增量用 Fisher 近似展开，利用 $\partial o_i / \partial \tilde{o}_i = o_i(1 - o_i)$ 化简为：
     $$\Delta \mathcal{L}_i \approx \frac{1}{2}\frac{\mathbb{E}[(\partial \mathcal{L}/\partial \tilde{o}_i)^2] \, o_i^2}{o_i^2(1 - o_i)^2} \approx \frac{1}{2}\frac{v_i}{(1 - o_i)^2}$$
   - **论文消融（Fig. 6）**：删除 25% 高斯时，PSNR 与需全视角重渲染的 Speedy-Splat 敏感度评分基本持平（27.32 vs 27.33），显著优于纯不透明度剪枝（27.19），且无额外渲染时间。
   - **GeosunSplat 落地点**：`Opacity` 参数的 `joint_adam_codec` 已维护 $\log(\sqrt{v_i})$，反解成本极低。可作为 `MRNF::exchange` 淘汰排序因子（与 `NEED` 保护结合）或 `postprocess_compaction` 剪枝依据做 A/B 消融。

### Tier 2：与 3DGUT 正交的中大型内核红利（先做 Profiling 确认占比）

2. **重 Tile 沿高斯列表分段并行（Forward 多 Block + Backward 多 Warp 动态领段）**
   - **解决痛点**：植被、复杂建筑或大 `max_cap` 场景中极少数超长重 tile 造成的尾延迟（同时影响训练反向与 GUI 推理帧率）。
   - **与 3DGUT 兼容性**：分段机制只作用于排序后的 tile 高斯链表，与 3DGUT 世界空间光线求交正交；优先在纯光度 `CDIM=3` 路径试点（带 `median_depth` 路径需额外记录段间透射率越过 0.5 的边界状态）。

3. **单 Pass 滑窗直出图像 Loss 梯度**
   - **解决痛点**：高分辨率双鱼眼图下 `dm_dmu1`、`dm_dsigma1_sq`、`dm_dsigma12` 三张偏导图的显存容量与带宽开销。
   - **GeosunSplat 适配要点**：保留当前 11×11（及 blur-tolerant）窗口、4 段语义掩码权重与 decoupled appearance 逻辑，仅在非日志上报步（`LOSS_SYNC_INTERVAL = 10` 之外的 90% 步）走无标量归约、shared memory 环缓冲滑窗单趟直出 `dL/dpx` 快路径。

4. **几何端 Adam 更新融合进 `visible_splat_aos_vjp_scatter_kernel`**
   - **解决痛点**：消除可见 splat 几何梯度在 `CompactVjpLine` 与 `adam_step_joint_contiguous_batched` 之间的显存写/读/清零往返。
   - **需注意**：`joint_adam_codec` 按连续块动态维护 `min/max` 编码界，融合时需解决稀疏 `vis_gids` 跨块更新与块极值重标定的同步问题（或评估仅对块内全部可见/延迟重标定场景启用）。

### Tier 3：条件性优化（依赖实测瓶颈）

5. **Device 侧计数 Radix Sort**：借鉴 `instantgs/common/radix_sort.cu`，避免 `Intersect.cpp` 超 `spec_cap` 或非推测路径下的 host 计数同步。
6. **渐进分辨率（ResGS）**：前 15%–20% 步使用 `1/2` 分辨率快速收敛外观与大结构（上游已有高精度米制 LAS 初始点云，几何不易塌陷），需核对稀疏 LAS 深度/法向坐标缩放与 `exposure_correction_grid_start_iter` 联动。
7. **微指令试探**：在 `RasterizeToPixelsFromWorld3DGSBwdMicro.cuh` 与优化器内核上对 `red.relaxed.gpu.global.add.f32` 与 warp 级 `prefetch.global.L2` 做 `test_phase1_perf` 微基准测试。
8. **CUDA Graph（原地更新节点参数）**：仅当 Nsight Systems 显示 CPU launch gap 占比 > 10% 时再考虑，否则会显著抬高动态掩码、PPISP 与 OOM 恢复路径的维护复杂度。

---

## 5. 明确不建议照搬的部分

1. **2D 针孔投影 + `half2` Cholesky 椭圆 + Tensor Core `mma.sync` 反向归约**：强绑定针孔 2D EWA 投影假设，破坏 `GeosunSplat` 对原生 `OPENCV_FISHEYE` 双鱼眼、卷帘快门逐行插值与世界光线几何正则（视线深度、中位深度、射线交厚法向平整度、自由空间）的支持。
2. **SAD-GS 结构张量 + 3×3×3 探针一次性分裂**：面向无先验稀疏 SfM 点云的 1000 步极速增密，与上游实测 LAS 点云 + MRNF 受控容量 `max_cap` 路线冲突。
3. **3×3 SSIM 窗口、强 $L_2$（$\lambda_2 \in [6, 50]$）与 1000 步极速配方**：牺牲位置收敛精度与跨场景鲁棒性，在含运动模糊与曝光波动的实景采集数据上容易放大噪声与曝光残差。
4. **激进固定显存预分配**：InstantGS 针对 Linux + 32 GB RTX 5090 + ~200 张小图；`GeosunSplat` 需兼顾 Windows x64、8–24 GB 显卡（SM 86/89/120）与数千张高分辨率大图，不可放弃现有 VMM Arena 与 OOM 恢复机制。

---

## 6. 产品形态延伸备注

若后续在 `GeosunSplat` GUI 中需要提供**“极速草图预览模式”**（采集/预处理后数秒出可浏览粗模，供用户框选 ROI CropBox、检查空洞或遮挡），可单独设计轻量配方（`1/2` 或 `1/4` 降采样 + 关闭高成本几何精修正则 + 少迭代），与当前的测绘级高精度交付模式形成双档位，不干扰主线质量契约。
