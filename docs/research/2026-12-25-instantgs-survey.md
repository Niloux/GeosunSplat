# InstantGS 技术调研与 GeosunSplat 实证评估

- **初版调研日期**：2026-12-25（文献与初版代码对标，`GeosunSplat @ 9970164a0`）
- **深度核查日期**：2026-12-26（双方完整源码核查 + RTX 4090 实景 Profiling / Nsight Systems / A/B 对照 / PTX-SASS 微基准，`GeosunSplat @ 1e923a18c`）
- **对象仓库**：[jonggul2/InstantGS](https://github.com/jonggul2/InstantGS)（Apache-2.0，主分支 `main`）
- **对应论文**：*InstantGS: Redesigning 3D Gaussian Splatting for Subsecond Training*（Jongyoon Kim, Jungdam Won，首尔大学，[arXiv:2612.29510](https://arxiv.org/abs/2612.29510)）

---

## 1. 核心结论（2026-12-26 实证复核定论）

**总判断：InstantGS 对当前 `GeosunSplat` 主线没有颠覆性加速空间；初版（2026-12-25）调研明显高估了其可借鉴收益。**

1. **主线系统效率已接近硬件稳态上限**：RTX 4090 实景 Nsight Systems 抓包显示，`GeosunSplat` 在纯稳态训练步中 GPU 忙碌率已达 **91.14%（室内 1.9M）– 95.18%（树林 7.56M）**，真实 GPU Idle 仅 **`0.78–0.81 ms/步`**，且分散在数十个 `20–60 us` 细碎缝隙中，已不存在大块主机同步或启动空泡。
2. **初版标注的多数高 ROI 候选经源码与实测证伪**：
   - **Fisher 二阶剪枝（原 Tier 1）→ 明确不采纳**：平方梯度 $v_i=\mathbb{E}[g_i^2]$ 对符号盲视，会反向保护正被 LAS 自由空间/天空带负梯度压低的浮空噪点；且 `lazy_step` 的 $\beta_2^{\text{gap}}$ 衰减破坏视角频率不变性，与 MRNF 架构冲突；末期压缩已有更精确的 `GaussianPOP`。
   - **重 Tile Split-K（原 Tier 2）→ Forward 已内置且实测负优化，Backward 性价比极低**：`GeosunSplat` 已有 `GSPLAT_GUT_SPLITK` 且默认关闭；在 `树林 7.56M`（`abs_max=22.8k`）开启后 `raster_fwd` 反而慢 **+19.5%**；即便在最极端的 `公园 24M`（`abs_max=68.7k`），前向仅快 `-0.199 ms`，却因破坏精确 4×8 warp 剪枝导致 `raster_bwd` 暴涨 **`+1.174 ms`（+24.6%）**，净退化 `+0.975 ms`。同时 `LPT=0/1` 对照表明精确 LPT 已消化主要尾延迟，反传分段需要为 `CDIM=8` + `cv_buf` + `median_depth` 落盘约 `36–40 B/像素/段` checkpoint，工程得不偿失。
   - **单 Pass 滑窗 Loss（原 Tier 2）→ 数学不兼容且上限极小**：InstantGS 硬编码 3×3 SSIM（halo=2，28/32 有效 lane）；`GeosunSplat` 为模糊容忍预滤波（R=2~3）+ 11×11 解耦掩码 SSIM（总 halo 达 16，超出 32-lane warp 半宽），且 `blurTolerant` 前后向三趟总耗时仅 **`0.629 ms`（3.88%）**，消除中间偏导图的理论上限不足 `1.5%`。
   - **几何端 Adam 融合进 `vjp_scatter`（原 Tier 2）→ 索引域冲突且上限极小**：`vjp_scatter` 按紧凑 `vid ∈ [0, nnz)` 乱序散射到 `g = vis_gids[vid]`，而块量化 Adam 需要按连续 32-splat 块（`bidx = g >> 5`）维护块极值与 `chunk_aabb`；当前 `vjp_scatter` 已原地覆写 `CompactVjpLine`，`clear_compact_geom_aos_kernel` 仅占 **`0.122 ms`（0.75%）**。
   - **Device 侧 Radix Sort / 对数分桶 LPT / CUDA Graph / `red.relaxed` / `prefetch.L2`（原 Tier 3）→ 均无实质收益**：
     - 推测性 `intersect_tile` 命中率 ~100%（`isect_count_scan = 0.000 ms`），全部 5 次 Onesweep 排序合计仅 `0.295 ms`（1.82%），精确 LPT 仅 `0.021 ms`（0.13%）。
     - `cuobjdump` 实证 `red.relaxed.gpu.global.add.f32` 在 **Ada (`sm_89`) 与 Blackwell (`sm_120`) 均编译为与 `atomicAdd` 完全一致的 `STRONG.GPU` 机器码**，收益严格为 **0%**。
     - `prefetch.global.L2`（`CCTL.E.PF2`）仅在人工纯随机满压模型下有效；加入真实 8-warp/tile Morton 局部性后 `BwdMicro` 反而慢 **+4.7% ~ +7.4%**，在只写散射 `vjp_scatter` 上更暴慢 **+43% ~ +52%**。
3. **唯一被初版遗漏、且经实测证实有明确工程 ROI 的借鉴项**：
   - **8-bit（`2 B/cell`）块量化 Adam + 零值保留码 + 边界滞回 / 未变写跳过**：初版误以为 `GeosunSplat` 在 8-bit Adam 上已与 InstantGS 拉平；源码核查发现 `adam_optimizer.cpp:1268` 与 `adam_api.cu:177` 实际将全部 5 组主参数（`Means/Sh0/Scaling/Rotation/Opacity`，共 14 标量/splat）硬编码为 **16-bit（`4 B/cell` = `56 B/splat`）**，尽管 `DeviceCodec<8>` 与随机舍入 `GSPLAT_ADAM_SR` 已写好。
   - **量化收益**：在 `24M` 大场景下，对非 `means` 4 组（11 标量）或全部 5 组（14 标量）切换到 `2 B/cell` 可实打实节省 **`504–641 MiB` 显存**（直接缓解 8–16 GB OEM 交付卡显存压力）；RTX 4090 微基准实测 `2 B/cell` 带宽耗时降 **`-27.0%`**，叠加未变写跳过降 **`-31.8%`**，对应真实训练步中 `opt_adam_batch + bwd_fused_sh0`（占 `24M` 场景 GPU 耗时 12%–18%）约 `0.4–0.9 ms/步` 收益。

---

## 2. InstantGS 性能与真实加速来源拆解（论文基准）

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

**关键洞察**：InstantGS 从 40.8s 压到 0.60s 依赖的是**低分辨率针孔 2D 投影 + `half2` Cholesky 椭圆 + Tensor Core MMA 归约（阶段 5 占 4.30×）**、**极简 1000 步大 Batch 降采样配方（阶段 6 占 2.97×）**，以及**把 PyTorch 级基线的 3025ms GPU Idle 和 34.93 TB 流量做成了原生 C++/CUDA 融合管线**。`GeosunSplat` 已是原生 C++23/CUDA 管线且面向原生双鱼眼 3DGUT + 稀疏 LAS 几何监督 + 最高 24M 测绘级重建，两者起跑线与约束条件截然不同。

### 2.3 InstantGS 核心源码索引（本地核查记录）

| 模块 | 源码文件 | 核查到的关键实现细节 |
|---|---|---|
| CUDA Graph 原地更新 | `instantgs/common/launch_graph.h` | 6 槽拓扑缓存 + `cudaGraphExecKernelNodeSetParams` 原地更新（要求所有核节点签名固定） |
| 量化存储与编码 | `instantgs/common/formats.h`, `quantization.cuh` | 32-Gaussian 块 MXFP8 E4M3（`m`, `sqrt(v)`）+ `sqrt(v)` 随机舍入 + `storeParamIfChanged` + 未变 block exponent/word 跳过写回 |
| Device 侧计数排序 | `instantgs/common/radix_sort.cu`, `rasterizer/pairs.cpp` | 读取显存中 `n_isects` 执行 64-bit key-only Onesweep Radix Sort，配合异步溢出重放 |
| 近似重优先 Tile 调度 | `instantgs/rasterizer/tile_schedule.cuh` | 基于 `__clz` 的对数分桶直方图 + 扫描重排近似 LPT |
| 前向重 Tile 切分与 `half2` | `instantgs/rasterizer/forward.cu` | 2D Cholesky 扫描线 + `half2` 双高斯 + 重 tile 多 Block 切分 + 段边界 `(T, RGB)` 8B/像素 checkpoint |
| 反向多 Warp 分段与 MMA | `instantgs/rasterizer/backward.cu` | 动态 `work_counter` 领段 + Tensor Core `mma.sync` + `red.relaxed.gpu.global.add.f32` |
| 反向融合优化器 | `instantgs/rasterizer/backward_step.cu`, `training/adam.cuh` | 按全量 `N` 的 32-点连续 warp 块并行读梯度/做投影反传/直接更新 MXFP8 Adam + warp 级 `prefetch.global.L2` |
| 单核直出 Loss 梯度 | `instantgs/training/loss.cu` | 纵向条带（strip）+ warp shuffle 滚动窗口，硬编码 `kWindowRadius=1`（3×3 SSIM）、`kStripHalo=2`、28/32 有效 lane、18 寄存器 |
| 证据引导密度控制 | `instantgs/training/densification/densification_kernels.cu`, `prune_select.cuh` | 3×3×3 探针选点分裂 + 优化器二阶矩 Fisher 剪枝 $\frac{1}{2}\frac{v_i}{(1-o_i)^2}$ |

---

## 3. RTX 4090 实景 Profiling 与底层实证（2026-12-26）

测试环境：Windows 11 x64，单卡 RTX 4090 (24 GB, `sm_89`)，CUDA 12.8，`GeosunSplat.exe` (`1e923a18c` Release)。测试数据取自 `D:\Dev\GeosunPre\work\regression-20261226\` 三档实景双鱼眼 + LAS 交付包（只读输入）：
- **小规模封闭室内**：`室内`（`1.90M` splats，276 视角，1272×1276，完整回归均速 `102.1 it/s = 9.8 ms/it`）
- **中规模室外植被**：`树林`（`7.56M` splats，635 视角，1408×1416，完整回归均速 `58.9 it/s = 17.0 ms/it`）
- **大规模室外公园**：`公园`（`23.84M–24.0M` splats，4308 视角，完整回归均速 `43.0 it/s = 23.3 ms/it`）

### 3.1 三尺度 `GSPLAT_GUT_PROFILE=1` 逐阶段 GPU 耗时

| 阶段 / 指标 | `室内` (1.90M, n=2100) | `树林` (7.51M, n=2700) | `公园` (23.84M, `gy-base` 无 refine, n=300) | 备注 |
|---|---:|---:|---:|---|
| `avg_nnz` / `avg_n_isects` | 0.68M / 2.31M | 3.01M / 4.59M | 5.09M / 6.94M | 24M 下可见率约 21%（12%–21%） |
| `chunk_cull` / `adam_active_blk` | 18.3% / 46.8% | 21.3% / 74.6% | 45.6% / 28.5% | 256-splat AABB 剔除与 32-splat 活跃块掩码已生效 |
| `proj_ut` | 0.414 ms | 1.591 ms | **3.958 ms** | 随 $N$ 线性增长，24M 场景第 2 大核 |
| `sh_geom_fwd` | 0.096 ms | 0.436 ms | 0.945 ms | |
| `isect_depth_sort` | 0.098 ms | 0.225 ms | 0.532 ms | 24-bit 深度排序 |
| `isect_count_scan` | **0.000 ms** | **0.000 ms** | **0.000 ms** | 推测性零预同步路径 100% 命中 |
| `isect_fill_sort` | 0.386 ms | 1.139 ms | 1.913 ms | 含 32-bit Onesweep Radix Sort + LPT |
| `raster_fwd` | 1.137 ms | 2.131 ms | **4.256 ms** | |
| `raster_bwd` | **4.747 ms** | **5.762 ms** | **4.773 ms** | 三档场景稳态第 1 大瓶颈（`室内` 占 50%） |
| `geom_sh_bwd`（含 `sh0`+`sb`+`screen_sh`） | 0.271 ms | 1.025 ms | 1.520 ms | `sh0=0.537`, `sb=0.846`（1000 步 `gongyuan-24m` 为 `2.036 ms`） |
| `loss_photo`（blur-tolerant SSIM+L1） | 0.735 ms | 1.025 ms | 0.939 ms | 不随 $N$ 增长 |
| `loss_depth + normal + distort + err` | 0.478 ms | 0.563 ms | 0.471 ms | LAS 几何正则开销稳定在 ~0.5 ms |
| `loss_appear_fwd` | 0.117 ms | 0.458 ms | *2.869 ms*\* | \*600 步短跑每步均为新视角首次访问，触发一次 `bilateral_grid_init_exposure_accum_kernel`（~3.2ms），60k 全程均摊后 < 0.25 ms |
| `opt_adam_batch`（4 几何组批量 Adam） | 0.357 ms | 1.573 ms | **2.359 ms** | `gongyuan-24m` 达 **3.776 ms**；加 `bwd_fused_sh0` 合计占 24M 场景 12%–18% |
| `tiles`（`med / mean / p95 / avg_max / abs_max`） | 281 / 451 / 1.4k / 7.0k / 16.8k | 276 / 729 / 2.9k / 20.7k / 44.0k | 167 / 1211 / 6.4k / 44.3k / **68.7k** | |

### 3.2 Nsight Systems 2025.1 纯稳态步（剔除 Refine）硬件利用率与热点核

使用 `nsys profile --trace=cuda --sample=none --cpuctxsw=none` 抓取稳态窗口，在 SQLite 中剔除密度更新步后聚合所有 GPU 活动（Kernel + Memcpy + Memset）：

| 指标 | `室内 1.9M`（174 稳态步） | `树林 7.56M`（224 稳态步） |
|---|---:|---:|
| 平均单步跨度（`avg_span`） | `9.018 ms` | `16.212 ms` |
| GPU 实际忙碌时间（`All-GPU busy`） | `8.219 ms` (**91.14%**) | `15.431 ms` (**95.18%**) |
| **真实 GPU Idle** | **`0.799 ms`（8.86%）** | **`0.781 ms`（4.82%）** |
| 每步 Kernel 启动数 / `cudaStreamSynchronize` 次数 | `100.3` / `1.0` | `120.6` / `1.0` |

`树林 7.56M` 单步 Top Kernel 实测分解（`avg_span = 16.212 ms`）：
- `bwd_micro_kernel`：`4.122 ms`（**25.43%**）
- `fwd_micro_vs_kernel`：`1.688 ms`（**10.41%**）
- `adam_step_joint_contiguous_batched_cu`：`1.651 ms`（**10.19%**，其中 `gridY=1` SH0 `0.309 ms` + `gridY=4` 几何 `1.328 ms`）
- `projection_ut_3dgs_fused_kernel`：`1.555 ms`（**9.59%**）
- `visible_splat_aos_vjp_scatter_kernel`：`1.114 ms`（**6.87%**）
- `adam_step_sb_shrank_from_color_cu`：`0.517 ms`（**3.19%**）
- `intersect_tile_kernel`：`0.402 ms`（**2.48%**）
- `blurTolerantBackwardCUDA` (2 passes) + `blurTolerantForwardCUDA` (1 pass)：`0.365 + 0.264 = 0.629 ms`（**3.88%**）
- `DeviceRadixSortOnesweepKernel`（每步 5 次调用合计）：**`0.295 ms`（1.82%）**
- `clear_compact_geom_aos_kernel`：**`0.122 ms`（0.75%）**（`室内` 为 `0.037 ms / 0.41%`）
- `sort_tiles_by_count_descending`（精确 LPT）：**`0.021 ms`（0.13%）**

对 141 个 `11–20 ms` 稳态步的 GPU Idle 缝隙做按事件对聚合（总均 Idle `812.6 us/步`）：最大单对仅 **`59.0 us/步`**（`[memcpy] --> adam_step_sb_shrank_from_color_cu`，占步长 `0.36%`），其后依次为 `47.3 / 45.4 / 41.1 / 34.5 / 32.8 us/步`，全为细碎启动与小回读缝隙，无集中式主机阻塞。

### 3.3 `SPLITK` 与 `LPT` 实景三组对照 A/B（`bench_norefine.json` 固定 600 稳态步）

| 场景 & Tile 极值 | 配置 | `raster_fwd` | `raster_bwd` | `fwd + bwd` 合计 | 相对基线 |
|---|---|---:|---:|---:|---:|
| **`树林 7.56M`** (`avg_max=17.0k`, `abs_max=22.8k`) | 基线（`SPLITK=0, LPT=1`） | `1.577 ms` | `4.640 ms` | `6.217 ms` | — |
| | `GSPLAT_GUT_SPLITK=1, LPT=1` | `1.884 ms` (+19.5%) | `4.787 ms` (+3.2%) | `6.671 ms` | **`+0.454 ms` 退化** |
| | `SPLITK=0, LPT=0` | `1.808 ms` (+0.231) | `5.032 ms` (+0.392) | `6.840 ms` | `+0.623 ms` 退化 |
| **`公园 24M`** (`avg_max=44.3k`, `abs_max=68.7k`) | 基线（`SPLITK=0, LPT=1`） | `4.256 ms` | `4.773 ms` | `9.029 ms` | — |
| | `GSPLAT_GUT_SPLITK=1, LPT=1` | `4.057 ms` (-0.199) | **`5.947 ms` (+24.6%)** | `10.004 ms` | **`+0.975 ms` 退化** |
| | `SPLITK=0, LPT=0` | `4.643 ms` (+0.387) | `5.498 ms` (+0.725) | `10.141 ms` | `+1.112 ms` 退化 |

**两项关键机制证伪**：
1. **为什么 `SPLITK=1` 在 24M 下反而让反向暴慢 `+1.174 ms`（+24.6%）？** 因为开启前向 Split-K 会绕过 `fwd_micro_vs_kernel` 的精确 4×8 warp 贡献者剪枝（`tile_keys32_exact_4x8`），导致反向 4×8 warp 被迫多遍历大量无效高斯。这同时证明 `GeosunSplat` 现有的精确 4×8 剪枝在 24M 场景下价值高达 **`~1.17 ms/步`**。
2. **为什么反向 Split-K 的实际收益天花板很低？** 记总工作量耗时为 $W$，最重单 4×8 warp 耗时为 $T_{\max}$。在 `LPT=1` 下总耗时为 $\max(W, T_{\max})$，在 `LPT=0` 下为 $\max(W, uW + T_{\max})$（重 tile 落于帧中后部 $u \in [0.5, 0.9]$）。即便在 `abs_max = 68,748` 的 `公园 24M` 上，关闭 LPT 仅让 `raster_bwd` 增加 `+0.725 ms`（`树林` 仅 `+0.392 ms`），结合 `tile_keys32_exact_4x8` 与透射率早退 `last_ids`，可反推出最重单 warp $T_{\max}$ 明显小于 $W = 4.77\text{ ms}$，即 **`LPT=1` 已将最重 warp 几乎完全掩盖在总工作量之内**，剩余尾延迟极小。

### 3.4 RTX 4090 (`sm_89`) 与 Blackwell (`sm_120`) PTX / SASS 独立微基准

| 测试项 | 变体 | 实测耗时 / SASS 结果 | 相对基线 | 结论 |
|---|---|---|---:|---|
| **PTX `red.relaxed.gpu`**（3M `CompactVjpLine`, 48k warps） | `atomicAdd` vs `red.relaxed.gpu.global.add.f32` | `1.527 ms` vs `1.539 ms`；`cuobjdump` 显示 `sm_89` 均生成 `RED.E.ADD.F32.FTZ.RN.STRONG.GPU`，`sm_120` 均生成 `REDG.E.ADD.F32.FTZ.RN.STRONG.GPU` | **+0.8%（0% 收益）** | **证伪**：Ada 与 Blackwell 机器码完全相同 |
| **`prefetch.global.L2`（合成纯随机 384MB）** | `red.relaxed` + `prefetch.L2` | `1.527 ms` → `1.185 ms`（生成 `CCTL.E.PF2`） | -22.37% | 仅在 0% L2 命中率人工场景有效 |
| **`prefetch.global.L2`（真实 8-warp/tile Morton 局部性 `BwdMicro`）** | 20 FMAs/splat / 100 FMAs/splat | `0.532 → 0.557 ms` / `0.767 → 0.824 ms` | **+4.65% / +7.41% 退化** | **证伪**：同 tile 8 个 warp 重复发 `CCTL.E.PF2` 抢占 LSU/L2 队列 |
| **`prefetch.global.L2`（`vjp_scatter` 5M→24M 只写 48B）** | 单调 `vis_gids` / 随机 `vis_gids` | `1.208 → 1.841 ms` / `1.522 → 2.180 ms` | **+52.41% / +43.22% 退化** | **证伪**：只写目标预取触发无用 DRAM 读分配（RFO） |
| **Adam 动量带宽（24M × 3 attr, 30% 活跃块, 40% 活跃 lane）** | `4 B/cell` (`Codec16`) | `0.322 ms` | — | 当前生产实现 |
| | `2 B/cell` (`Codec8` / MXFP8) | **`0.235 ms`** | **`-27.00%`** | **唯一正向实测收益项** |
| | `2 B/cell` + 未变 lane 跳过写回 | **`0.220 ms`** | **`-31.81%`** | 叠加滞回重标定进一步降写流量与漂移 |

---

## 4. 与 GeosunSplat 现状逐项复核对标（修正初版认知）

| 维度 | InstantGS | GeosunSplat 现状（源码实证） | 初版判断 | **复核定论** |
|---|---|---|---|---|
| **Adam 量化存储** | 全部主参数 32-点块 **MXFP8 (`2 B/cell`)** + SR + 未变跳过 | `joint_adam_codec.hpp` 虽已实现 `Codec<8>` + `GSPLAT_ADAM_SR`，但 `adam_optimizer.cpp:1268` 与 `adam_api.cu:177` 仍将 `Means/Sh0/Scaling/Rotation/Opacity` 全部硬编码为 **16-bit (`4 B/cell`)**，且活跃块无条件重写全 32 lane（`adam_kernels.cuh:864-904`）；仅 `SbParams` 使用 `4 B/lobe` SHrank | 误判为“基本拉平” | **★ 真正存在的高确定性借鉴缺口（省显存 504–641 MiB + 降 Adam 带宽 27%–32%）** |
| **高阶 SH 带宽** | MXINT8 + 转置 `[45, N]` | 架构级绕过：固定 `SH0 + 2 SB`（导出剥离为纯 `SH0`） | 无需借鉴 | **无需借鉴** |
| **Morton 重排** | 密度事件后执行 | 已有收缩空间 Morton 重排，零额外显存复用 Rasterizer Arena（`morton_reorder.cpp`） | 已有 | **已有** |
| **排序与 LPT 调度** | 对数分桶近似 LPT + Device 侧计数 Onesweep | 推测性零同步路径 100% 命中（`isect_count_scan=0.000 ms`）；5 次 Onesweep 合计 `0.295 ms`（1.82%）；精确 LPT 仅 `0.021 ms`（0.13%） | 可补强 | **无需投入（收益上限 < 1%）** |
| **重 Tile Split-K** | Forward 多 Block + 8B/px checkpoint；Backward 多 Warp 动态队列 | Forward Split-K **已存在**（`RasterizeToPixelsFromWorld3DGSFwdImpl.cuh:1515`, `GSPLAT_GUT_SPLITK` 默认关），开启会破坏精确 4×8 剪枝导致反向慢 +24.6%；`LPT=1` 已消除主要反向尾延迟，且 3DGUT `CDIM=8`+`cv_buf`+`median_depth` 段检查点高达 ~36–40 B/px | 明显缺口（原 Tier 2） | **不建议投入（前向负优化、反向低 ROI 高复杂度）** |
| **反向几何更新融合** | `backward_step.cu` 按全量 `N` 块融合反传+Adam | 颜色端（`SH0`/`SB`）与 MRNF 折叠已融合；`vjp_scatter` 已原地覆写 `CompactVjpLine` 并免读 `VisibleSplat`（`BwdCdim3.cu:328`），`clear_compact_geom_aos_kernel` 仅 `0.122 ms`（0.75%）；且 `vjp_scatter` 按紧凑 `vid` 散射与块量化 Adam 连续 `bidx` 索引域冲突 | 可继续融合（原 Tier 2） | **不建议投入（架构冲突且天花板 < 1%）** |
| **图像 Loss 梯度** | 3×3 SSIM 单核滑窗（halo=2）直出 `dL/dpx` | 11×11 模糊容忍预滤波（R=2~3）解耦掩码 SSIM（总 halo 达 16 > 半 warp，无法单 warp 滑窗），且需输出 `ssim_map/cs_map` 给 `densify_error_map`；全部 3 趟 `blurTolerant` 合计仅 `0.629 ms`（3.88%） | 明显缺口（原 Tier 2） | **不建议投入（数学不兼容且上限 < 1.5%）** |
| **剪枝准则** | Fisher 二阶近似 $\frac{1}{2}\frac{v_i}{(1-o_i)^2}$ | MRNF `eff_reach`/`blend_peak` + `NEED` 保护（视角频率不变）+ 末期精确 `GaussianPOP`（`PopScores.cu`） | 低成本高价值（原 Tier 1） | **明确不采纳（符号盲视误保浮空噪点 + `lazy_step` 破坏视角不变性）** |
| **微指令 / CUDA Graph / ResGS** | `red.relaxed` + `prefetch.L2` + Graph + `4×→2×→1×` | `red.relaxed` 零收益；`prefetch.L2` 实测负优化；稳态 GPU Idle 仅 `4.8%–8.9%`；ResGS 仅覆盖早期低 $N$ 阶段（总时长占比 ~12%–15%），扣除缓存重载后净收益仅 ~4%–5% 且破坏尺度相关阈值与标定矫正 | 视 Profiling 引入（原 Tier 3） | **均不建议投入主线** |

---

## 5. 修订后的最终决策清单（Go / No-Go）

### 唯一推荐落地项（Go）

1. **主参数 8-bit (`2 B/cell`) 块量化 Joint Adam + 零值保留码 + 边界滞回 / 未变写跳过**
   - **改动面小、基础设施已就绪**：`joint_adam_codec.hpp` / `joint_adam_codec.cuh` 及 `adam_kernels.cuh`（`BITS == 8` 的 `uint2` 向量化读写路径）均已存在，只需扩展 `adam_api.cu` 实例化 `BITS=8` 并放开 `adam_optimizer.cpp:1268` 按参数组选位宽。
   - **关键精度设计（避免 8-bit 零值拉宽量程）**：
     - 现有 `Codec<8>` 对块内 32 个 splat 的 `log_s` 线性量化；若块内 1 个未激活点 `log_s = 0` 而其余 31 个活跃点 `log_s ≈ 27`，线性步长会劣化到 `27/255 ≈ 11.2%`。
     - 改进方案：**保留码字 `0` 表示精确零值（`v = 0`）**，将码字 `1..255` 映射到非零活跃点的 `[s_min_nz, s_max]`（通常跨度 ≤ 4），相对步长降至 **`~1.5%`**（精度反而优于 InstantGS 的 MXFP8 E4M3 6.25% 尾数步长）。
     - 叠加 **边界滞回（仅在越界或区间收缩 > 2× 时重标定块 `bounds`）+ 未变 lane/param 跳过写回**，消除非活跃 lane 的反复重量化漂移并进一步降写流量。
   - **分步验证策略**：先保留 `Means[3]` 为 16-bit（确保米制 LAS 亚毫米定位精度），将 `Rotation[4] / Scaling[3] / Opacity[1] / Sh0[3]`（11 标量）切为 8-bit（**24M 场景省 504 MiB 显存**），在 `室内 / 树林 / 公园` 跑完整 PSNR/SSIM/LPIPS + 几何深度误差回归确认无损后，再评估 `Means[3]` 是否也降 8-bit（总省 **641 MiB**）。

### 明确放弃项（No-Go）

- **优化器 Fisher 二阶剪枝**：
  1. 符号盲视：$v_i = \mathbb{E}[g_i^2]$ 无法区分“正被光度拉高”与“正被 `free_space` / 天空带 `128` / 熵正则 `0.9` 压死”的浮空噪点，反而给待清除浮空点赋予高分（Fisher 展开以局部极值点 $\mathbb{E}[g_i]\approx 0$ 为前提）。
  2. 破坏视角频率不变性：`lazy_step` 会对久未出镜区域按 $\beta_2^{\text{gap}} = 0.999^{\text{gap}}$ 衰减 $v_i$，在 500–4308 视角长轨迹上稀疏房间/角落的 $v_i$ 会掉到主干道的 ~0.1×，直接违背 MRNF 视角频率无关保护（`mrnf_growth.cpp:357`）。
  3. 遮挡不透明误保：$1/(1-o_i)^2 \to 10^4$ 会保护墙体背后被完全遮挡的高不透明度 splat，而 MRNF `eff_reach` 与末期 `GaussianPOP` 均可精准剔除。
- **重 Tile Forward/Backward Split-K**：Forward 已内置且实测净退化（+0.45 ~ +0.98 ms）；Backward 在精确 LPT + 4×8 精确剪枝后剩余尾延迟极小，且 3DGUT `CDIM=8` + `cv_buf` + `median_depth` 检查点开销是 InstantGS 的 5×。
- **单 Pass 3×3 SSIM Loss**：与 11×11 模糊容忍解耦掩码 SSIM 数学不兼容，且 `blurTolerant` 仅占 3.9% 步长。
- **几何 Adam 融合进 `vjp_scatter`**：紧凑 `vid` 散射与 32-splat 连续块量化索引域冲突，强行按全量 `N` 遍历反而惩罚 24M 场景（`nnz` 仅 12%–21%），而可消除的清零核仅占 0.75%。
- **Device 侧 Radix Sort / 对数分桶 LPT / CUDA Graph / PTX `red.relaxed` & `prefetch.L2` / 主线 ResGS**：逐项经实测或源码证伪，收益在 0%–4% 之间或为负收益，不值得引入维护复杂度与回归风险。
- **2D 针孔投影 + `half2` Cholesky + Tensor Core MMA + SAD-GS 结构张量分裂 + 激进固定预分配**：与原生双鱼眼 3DGUT、卷帘快门、LAS 几何监督及 Windows 8–24 GB 显存退避体系根本冲突。

---

## 6. 延伸方向（非 InstantGS 路线，附注）

1. **产品形态双档位**：若 GUI 后续需要**“极速草图预览模式”**（采集/预处理后数秒出粗模供框选 CropBox 与排查空洞），可独立做轻量配方（1/2 或 1/4 降采样 + 关闭高成本几何精修 + 少步数），与测绘级高精度主线解耦。
2. **如果后续真的要继续压缩 `GeosunSplat` 主线耗时，真正的优化抓手在哪里？**
   结合第 3 节实景 Profiling，当前主线耗时高度集中在三个自有核心上（合计占 GPU 时间 55%–65%），与 InstantGS 论文主打的外围开销完全不同：
   - **`bwd_micro_kernel`（25%–50%）**：3DGUT 世界空间射线-高斯反传计算密度本身（算术密集 + `CDIM=8` 多通道）；
   - **`projection_ut_3dgs_fused_kernel`（`@ 1e923a18c` 基线 24M 场景 4.0 ms）**：随 $N$ 线性增长，主要开销集中在卷帘鱼眼 UT 投影算力、寄存器溢出与标量访存（180°+ 双鱼眼几何可视域占半空间以上，现有 256-splat `chunk_aabb` 45.6% 已接近 ~48% 的锥面剔除上限）；
   - **`opt_adam_batch` + `bwd_fused_sh0`（24M 场景 2.9–4.4 ms）**：即本文第 5 节唯一推荐的 **8-bit (`2 B/cell`) 块量化 Adam + 未变跳过**。
