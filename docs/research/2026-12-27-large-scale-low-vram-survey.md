# 大规模 3DGS 低显存训练与流式 OSGB 导出技术调研与架构评估

- **调研日期**：2026-12-27
- **目标硬件下限**：**8 GB VRAM**（Windows WDDM 实际可安全支配 ~6.2–6.8 GiB）+ **32 GB 系统内存**（扣除 OS、解码缓存后可用 ~18–20 GiB，Windows WDDM 锁页内存安全红线 ~12–16 GiB）+ NVMe SSD
- **业务场景约束**：原生 C++23/CUDA（3DGUT + MRNF + `SH0 + 2 SB` 导出剥离 + 零初值 PPISP / 双边残差网格 + 稀疏米制 LAS 深度/法向 + 4 段语义掩码 & Skybox）、**180°+ 双鱼眼地面/移动采集（含卷帘快门）**，覆盖园区、公里级街区/道路与室内外复杂场景，并需完整打通 **训练 → 实时浏览 → 水密四叉树 OSGB 导出** 闭环
- **对标代码基线**：`GeosunSplat v2` 与上游 `GeosunPre`（源码实证审计）

---

## 1. 顶层结论（Executive Summary）

**面向“8 GB 显存 + 32 GB 内存”跑通绝大多数大场景（20M–200M 高斯、公里级、万张双鱼眼）且保证质量、稳定与线性训练速度，没有任何单一学术方案可直接照搬；最优终局是洁净室自研「底座瘦身 + 全局轻粗底锚定 + 内容感知空间分块精修 + 瓦片化流式 OSGB/LoD 构建」四层一体化架构。**

核心判据如下：
1. **单卡纯显存压缩（8-bit Adam / FP16 属性）只能扩 1.5×–2×，破不了 $O(S^2)$ 速度墙与导出墙**：当前 `GeosunSplat` 训练态已极其紧凑（`~265–275 B/splat` 常驻，`CompactGeomGradBinding` 已实现零常驻 `[N]` 几何梯度），进一步压缩的理论极限仍在 `~115–130 B/splat`，在 8 GB 卡上无法原生容纳 50M–200M 高斯，更无法避免单步 `proj_ut`/全局维护随 $N$ 线性变慢叠加步数增长导致的 **$O(S^2)$ 总耗时爆炸**。
2. **纯视锥裁剪主机换出（CLM-GS / GS-Scale）会被 180°+ 双鱼眼击穿**：针孔相机单帧可见率仅 2%–10%，而 180°+ 双鱼眼覆盖整个半球（实测 `公园 24M` 可见率 12%–21%，开阔街景可达 30%–55%），大场景下单帧可见工作集本身就会撑爆 8 GB 显存与 Windows PCIe 3.0/4.0 带宽；且不解决 OSGB 导出阶段的全量显存与 32 GB RAM 崩溃问题。
3. **传统航拍硬分块（VastGaussian / CityGaussian / BlockGaussian）不能直接照搬到地面双鱼眼**：180° 鱼眼一眼看穿 300 m 外多个区块，若按 BlockGaussian 引入块外可训练辅助点会立刻冲爆 8 GB 显存并使算力退化为 $O(S^{1.5}\text{–}S^2)$；各块独立训 PPISP/双边网格会产生明显色阶断层；均匀 2D 网格会切碎室内走廊与多层建筑。
4. **我们的三大天然优势 + 现有隐藏底座**：
   - 上游 `GeosunPre` 已提供**精准米制 LAS 点云、稀疏实测 LAS 深度与全局源头匀光**，使得“LAS 驱动的内容感知分区 + 按米制命中分配 $O(1)$ 局部相机 + LAS 锚定全局粗底”比纯视觉开源方案稳健一个数量级；
   - `GeosunSplat` 已具备可复用的核心地基：`crop_damping_mask`/`crop_roi_rows` 区域学习率阻尼机制、`BilateralGrid` 全量 CPU 驻留 + GPU 槽位分页、Geogram `SOS_LEXICO` 世界坐标字典序精确破平、`mesh_clipper` 位一致双精度平面裁切、`quadtree_hlod` 锁定外轮廓四叉树、`OsgbLodStreamer` 网格流式浏览，以及 `splat_data.hpp` 中已预留的 `SplatLodTree`/`NodeMetaView`（`MappedFile`）分页 LoD 结构；
   - **合规硬红线**：调研覆盖的所有大场景 3DGS 开源仓（CityGaussian/V2、Hierarchical-3DGS、Horizon-GS、BlockGaussian、DoGaussian、Octree-GS、Momentum-GS 底层光栅器）均受 **Inria/MPII 非商用协议或 CC BY-NC-SA** 限制，严禁引入代码，必须 **100% 洁净室（Clean-Room）** 在 `GeosunSplat` 原生底座上自研。

---

## 2. 现有两仓硬件账本与瓶颈实证审计

### 2.1 `GeosunSplat` 训练态逐项精确字节账（基于源码核实）

结合 [scene_policy.cpp](../../src/io/scene_policy.cpp)、[splat_data.hpp](../../src/core/splat_data.hpp)、[adam_optimizer.hpp](../../src/training/optimizer/adam_optimizer.hpp)、[mrnf.hpp](../../src/training/strategies/mrnf.hpp)、[ray_depth_step.cuh](../../src/training/ray_depth_step.cuh) 与 [bilateral_grid.cpp](../../src/training/components/bilateral_grid.cpp) 的源码逐字段核算：

| 内存域 / 模块 | 当前实现构成（源码实证） | 当前单高斯常驻字节 | 8-bit Adam + 紧凑化后 | 极限压缩（+FP16 非位置 w/ SR） |
|---|---|---:|---:|---:|
| **`SplatData` 模型参数** | `means` 12B + `sh0` 12B + `scaling` 12B + `rotation` 16B + `opacity` 4B + `sb_params`(2 lobes) 48B + `deleted` 1B + `_max_screen_share` 4B + `_densification_info`/`chunk_aabb` ~10B | **~119 B** | **~119 B** | **~73 B**（`means` 保持 FP32 12B，其余 23 float 转 FP16 46B） |
| **`AdamOptimizer` 状态** | 5 组主参数 14 标量 × 16-bit Joint (`4 B/cell` = 56B) + `sb_shrank`(2 lobes × 4B = 8B) + `joint_bounds`/`lazy_step`/masks (~5B) + **0 B 常驻几何梯度**（`CompactGeomGradBinding` 复用光栅器 AoS 按 `nnz` 分配） | **~69 B** | **~41 B**（主参数改 8-bit `2 B/cell` + 零值保留码） | **~34–41 B**（8-bit Joint 或通道池化二阶矩） |
| **`MRNF` 辅助缓冲** | `_rendered_count` / `_refine_weight_max` / `_edge_*`(4×4B) + `_ray_depth_state` (`kStateStride=6`, 24B) + Exchange (6×FP16 + 2×FP32 = 20B) + Retire (`_blend_peak`/`_renders` FP16 + `_step_blend_peak` FP32 = 8B) + masks (2B) | **~78–86 B** | **~45–55 B**（压缩非关键统计为 FP16/按需释放） | **~30–40 B** |
| **单高斯 `[N]` 常驻合计** | 上述三项之和 | **~266–274 B** | **~205–215 B** | **~137–154 B**（不含 MRNF 核心仅 ~107–114 B） |
| **与 `N` 弱相关的常驻/瞬态显存** | Windows WDDM + CUDA Context (~0.8–1.2 GB) + `PipelinedImageLoader` 在途队列 (~0.3–0.6 GB) + `BilateralGrid` GPU 驻留槽 (`0.128–1.0 GB`，全量图放 CPU) + **3DGUT 光栅化 Arena / `CompactGeomGradBinding` / 排序工作区**（按 `nnz` & `n_isects`，1.0–3.5 GB）+ Refine 双缓冲/安全预留 (`512 MiB`) | **8 GB 卡留给 `[N]` 仅 ~2.5–3.2 GiB** | **8 GB 卡留给 `[N]` 约 ~3.0–3.5 GiB** | **8 GB 卡单块上限仍受 `nnz` 工作区约束** |

**与线上代码实测吻合度验证**：
- [scene_policy.cpp](../../src/io/scene_policy.cpp) 中 `cap_vram = clamp((vram_gb - 2.5) * 1.8M, 4M, 24M)`：8 GB 卡给定 `9.9M`（按 ~270 B/splat 计常驻 ~2.5 GiB + 瞬态/光栅化/WDDM 恰好逼近 7.2–7.6 GiB 红线）；24 GB 卡封顶 `24M`。
- **主机 RAM 亮点与隐忧**：
  - `BilateralGrid` 已把全量逐图网格与动量放在 CPU（每图 `9 × 8 × 16 × 16 × 4 B ≈ 73 KB`，10,000 张图仅 ~730 MB，加动量 ~1.5 GB），不会撑爆显存；
  - `PipelinedImageLoader` 默认占用最多 `55%` 物理内存并支持自动磁盘 spill（在 32 GB 机上若要给 Out-of-Core 高斯留空间，需主动收紧图像缓存上限至 `4–6 GB`）。

### 2.2 训练速度随规模的超线性（近似 $O(S^2)$）恶化实证

依据 [2026-12-25-instantgs-survey.md](2026-12-25-instantgs-survey.md) 中 RTX 4090 三档实景 Profiling：

| 实景规模 | 高斯数 $N$ | 视角数 $V$ | `avg_nnz` (可见率) | `proj_ut` | `opt_adam_batch` | 含 Refine 均速 | 推演至 $100\text{M}$ 全局扁平模型 |
|---|---:|---:|---:|---:|---:|---:|---|
| `室内` | 1.90M | 276 | 0.68M (35.8%) | 0.414 ms | 0.357 ms | 9.8 ms/步 | — |
| `树林` | 7.56M | 635 | 3.01M (39.8%) | 1.591 ms | 1.573 ms | 17.0 ms/步 | — |
| `公园` | 24.0M | 4,308 | 5.09M (21.2%) | 3.958 ms | 2.36–3.78 ms | 23.3 ms/步 | 若 $N=100\text{M}, V=15,000$：单步 `proj_ut` 升至 ~16 ms、单步均速升至 ~55–80 ms，且维持同等 epoch 需 3.5× 步数 → **总耗时恶化约 10×–15×（近似 $O(S^2)$）** |

**根因**：双鱼眼 180° 视场覆盖超半个空间，现有 `256-splat chunk_aabb` 剔除率（45.6%）已接近半球视锥剔除理论上限（~48%）；不引入**空间局部工作集截断 + 远距粗代理**，远在数百米外的高密建筑仍要全量进入 `proj_ut`、深度排序乃至光栅化，且每轮 `refine`/Morton 重排/`chunk_aabb` 重建均为 $O(N)$ 全量扫描。

### 2.3 `src/mesh/`（Splat-to-Mesh & OSGB）在 8 GB VRAM + 32 GB RAM 下的三道硬墙

审阅 [mesh_pipeline.cpp](../../src/mesh/mesh_pipeline.cpp)、[adaptive_extractor.cpp](../../src/mesh/extraction/adaptive_extractor.cpp)、[delaunay_surface.cpp](../../src/mesh/extraction/delaunay_surface.cpp)、[quadtree_hlod.cpp](../../src/mesh/lod/quadtree_hlod.cpp) 与 [texture_bake.cpp](../../src/mesh/texture/texture_bake.cpp) 后，确认其单场景防爆已做得极扎实（不构造 `Trainer`、BAND 按 45% 空闲显存分批、纹理按 55% 空闲显存分批、`PageStore` 使用 `FILE_FLAG_DELETE_ON_CLOSE` 零泄漏暂存），但跨入 **50M–200M 高斯、公里级大场景** 时存在三道架构级硬墙：
1. **整场模型常驻显存墙**：`mesh_input` 将整场 `.ply`/`.sog` 一次性加载进 GPU 并构建整场 Karras LBVH。100M–200M 纯漫反射 `SH0` 高斯仅几何+颜色参数（56 B/splat）即需 **5.6–11.2 GB VRAM**，加上 LBVH 和 3DGUT BAND / `RGB_D` 渲染工作区，8 GB 卡直接 OOM。
2. **全场景 `TriangleMesh` 常驻 32 GB RAM 墙**：尽管 `delaunay_surface.cpp` 已按 50% 可用 RAM（~480 B/点）自动切块 Delaunay，但提取出的全场景网格仍先合并进单一 `TriangleMesh` 执行全局清理、视角评分、补洞与法向计算，再调用 `build_smart3d_quadtree_hlod` 切分；公里级高密网格（30M–100M+ 三角面）在 `mesh_cleanup`/`drop_unseen_patches` 阶段轻易突破 32 GB RAM。
3. **缺少宏观瓦片之上的上层金字塔**：当前 `quadtree_hlod.cpp` 止步于 `level = 0` 的 `macro_roots`（200–360 m 宏观瓦片）；对于 100 块宏观瓦片的 2 km × 2 km 场景，需要 Out-of-Core 两阶段合并生成宏观瓦片之上的顶层 `PagedLOD`，避免拉远景时同时绘制 100 个根节点。

### 2.4 上游 `GeosunPre` 的大场景协同边界

审阅 [GeosunPre/docs/output.md](../../../GeosunPre/docs/output.md)、[GeosunPre/docs/reconstruction.md](../../../GeosunPre/docs/reconstruction.md) 与 [GeosunPre/src/io/las.cpp](../../../GeosunPre/src/io/las.cpp)：
- **已有良好扩展性**：`LasPointCache` 已支持显存自适应 + 磁盘双缓冲流式投影；`gpu_ba` 在 `schur_cols > 6000` 或显存不足时已支持 `GPU_ITERATIVE_SCHUR` + `BorderedClusterJacobiCore`；坐标 `float32` 精度护栏允许半径 `16,777 m`（33 km 跨度，满足绝大多数测绘任务）。
- **需协同突破点**：`ExportLasPly` 默认将 `points3D.ply` 封顶在 **`250 万点`**（[las.cpp:1186](../../../GeosunPre/src/io/las.cpp#L1186)），面向 1 km²+ 分块训练时，全场景仅 250 万初始点摊到每块过于稀疏，需要为下游分块提供更高密度的局部初始化点云来源（详见第 5.5 节）。

---

## 3. 前沿技术方案横向调研（2024–2026）

### 3.1 路线 A：空间分块、由粗到细与层级表示

| 系统 / 论文 | 会议 / 年份 | 核心机制 | 跨块远景处理 | 跨块外观一致 | 核实指标（规模 / 显存 / 速度） | 开源协议红线 |
|---|---|---|---|---|---|---|
| **VastGaussian** ([arXiv:2402.17427](https://arxiv.org/abs/2402.17427)) | CVPR 2024 | 渐进式数据分区 + 空气空间可见性选相机（投影覆盖 ~25%）+ 块中心硬裁剪合并 | 扩展包围盒引入可见块外相机与点云，合并裁除 | 每块独立轻量 CNN 解耦外观（推理丢弃） | Campus 总计 **27.4M** 高斯，并行多卡约 **~3h** | 社区实现受 3DGS NC 约束 |
| **CityGaussian** ([arXiv:2404.01133](https://arxiv.org/abs/2404.01133)) & **V2** ([arXiv:2411.00771](https://arxiv.org/abs/2411.00771)) | ECCV 2024 / ICLR 2025 | Stage-1 全局粗糙模型 → 分治细化；V2 改 **2DGS + DGD 分解梯度增密 + Elongation Filter** + 分块 TSDF 出网 | 全局粗糙先验 + SSIM 视角筛选 + 深度回归 | 全局粗模预训练锚定整体色度 | V2 较前代：**显存降 50%**、**耗时降 ≥25%**、**最高 10× 压缩**，强化几何 F1 | **CC BY-NC-SA 4.0 + Inria NC**（严禁复用代码） |
| **BlockGaussian** ([GitHub](https://github.com/SunshineWYC/BlockGaussian)) | arXiv 2025 | **内容感知自适应分区** + 可见性感知块优化 + 伪视角几何约束抑制边界浮空物 | 块内训练挂接可优化的 **Auxiliary Points（辅助点）** 对齐块外监督，融合时剔除 | 独立块优化（未见显式全局外观协同） | **单卡 24 GB VRAM** 重建城市级（Mill-19/UrbanScene3D），提速 **~5×**，平均 **+1.21 dB PSNR** | 依赖学术 3DGS 光栅器（按 NC 处理） |
| **Momentum-GS** ([GitHub](https://github.com/Jixuan-Fan/Momentum-GS)) | ICCV 2025 | 混合锚点 + **动量 EMA 全局 Teacher Decoder 自蒸馏** + 误差引导块加权，**块数与 GPU 数彻底解耦** | 全局 Teacher Decoder 跨块提供空间先验 | 全局 EMA Teacher 统一隐空间解码，显著抑色差 | 相比 CityGaussian **LPIPS 降 12.8%–18.7%**，支持单卡顺序轮训任意多块 | 外层 MIT，底层绑 **Inria NC** |
| **Horizon-GS** ([GitHub](https://github.com/Sage-PhysicalAI/HorizonGS)) | **CVPR 2025** | 空地一体（航拍+街景）分块 + LoD 结构化锚点 + **Coarse 全局 → Fine 局部**两阶段 | Coarse 全局建立空地低频上下文 | Coarse 全局锚定空地跨视角外观 | MatrixCity 及空地一体场景，多卡数小时级 | **Inria/MPII NC** |
| **Hierarchical-3DGS** ([GitHub](https://github.com/graphdeco-inria/hierarchical-3d-gaussians)) | SIGGRAPH 2024 | 街景 **50m×50m** / 车载 **100m×100m** 分块 + **全局粗糙支架（Coarse Scaffold）+ Skybox** + 自底向上合并 LoD 树 | **冻结全局粗糙支架 + Skybox** 顶住块外远景 | 内置逐帧曝光优化 + 全局支架防长轨迹漂移 | 支持数万张图、公里级、数百万至数十亿高斯，运行时流式渲染 >30 FPS | **Inria/MPII NC** |
| **DoGaussian** ([GitHub](https://github.com/AIBluefisher/DOGS)) | NeurIPS 2024 | $K$ 块空间分解 + **ADMM 主从共识优化** | Master 全局共识 | ADMM 隐式对齐重叠区 | Mill-19 / UrbanScene3D 较单体 **≥6× 加速**（需维系全局主模型+对偶变量，不适 8 GB 单卡） | **Inria NC** |
| **Octree-GS** ([GitHub](https://github.com/city-super/Octree-GS)) | TPAMI 2025 | 多分辨率八叉树锚点（Scaffold-GS 家族）按视距动态激活 LoD | 连续八叉树远景粗层，无硬块界 | 全局共享锚点 MLP 解码器 | 大场景缩放渲染提速最高 **10×**（不兼容显式 3DGUT/BAND 底座） | **Inria/MPII NC** |

**对我们 180° 双鱼眼场景的关键启示**：
- **纯航拍视角选择与可训练辅助点在 180° 鱼眼上失效**：地面 180° 鱼眼平视穿透 300 m 覆盖大量区块；若用 VastGaussian 25% 包围盒覆盖或 BlockGaussian 全量可训练辅助点，单块活跃基元与分配相机数会膨胀成 $O(\sqrt{S}) \sim O(S)$，直接击穿 8 GB 显存和 $O(S)$ 速度。
- **唯一能同时守住 8 GB VRAM 与 $O(S)$ 速度的跨块远景方案**，是 **Hierarchical-3DGS 的「冻结全局粗糙支架 + 共享 Skybox」+「窄可训练 Halo 裙边（5–15 m）」+「基于米制 LAS 命中的局部 $O(1)$ 相机分配」**；同时借鉴 **CityGaussianV2 的 Elongation Filter**（边界限长轴防裁剪裂纹）与 **Momentum-GS 的块数-GPU 解耦及按误差动态配额**。

---

### 3.2 路线 B：单卡 Out-of-Core、主机/SSD Offloading 与上下文合成

| 系统 / 论文 | 发表 / 年份 | 核心机制 | 核实指标（VRAM / 规模 / 速度） | 面向 `8 GB VRAM + 32 GB RAM + 180° 双鱼眼 + Windows` 的致命制约 |
|---|---|---|---|---|
| **CLM / CLM-GS** ([arXiv:2511.04951](https://arxiv.org/abs/2511.04951), [GitHub](https://github.com/nyu-systems/CLM-GS)) | ASPLOS 2026 | 全量参数与 Adam 状态放主机 RAM，预视锥剔除 + 视角重排提升缓存命中 + 细粒度 PCIe 异步流水 | 单张 24 GB RTX 4090 训至 **~100M–102M 高斯** | ① 常规 SH3 需 >70 GB 主机 RAM（远超 32 GB）；② **180° 双鱼眼半球视场使单帧可见率达 20%–55%**，50M 场景单帧可见 ~15M 高斯直接撑爆 8 GB 显存与 PCIe 3.0/4.0（传 10M 高斯约 1.2–2.1 GB/步 → PCIe 3.0 停顿 100–170 ms/步）；③ 不解决 OSGB 导出 |
| **GS-Scale / GS-Offload** ([arXiv:2509.15645](https://arxiv.org/abs/2509.15645)) | Late 2025 / Google Research | 选择性换出（几何留 GPU 剔除，SH/Adam 放 CPU）+ 参数前递隐藏 CPU 更新延迟 + 零梯度延迟更新 | 峰值显存降 **3.3×–5.6×**；**8 GB RTX 4070 Mobile 从 4M 扩至 18M**，LPIPS 提升 23%–35% | 对 **中等规模（15M–35M）** 是优秀的无缝扩容思路，但 100M 场景连纯几何常驻 GPU（~56 B × 100M = 5.6 GB）就已撑爆 8 GB VRAM；且单步耗时仍受大视场 $N_{\text{vis}}$ 拖累 |
| **TideGS** ([arXiv:2605.20150](https://arxiv.org/abs/2605.20150), [GitHub](https://github.com/sponge-lab/TideGS)) | May 2026 | **NVMe SSD – CPU RAM – GPU VRAM 三级流式**：块虚拟化几何（通过 CPU 缓存把随机更新转为顺序 SSD 追加写）+ 轨迹自适应差分流式（TSP 轨迹排序） | 单张 24 GB GPU 训 **>10 亿高斯** | 证明了“按空间块存盘 + 轨迹滑窗流转”在单卡上的可行性；但 TSP 严格顺序遍历会引发 **Adam 动量自相关、PPISP/Skybox 曝光漂移、180° 边缘灾难性遗忘、以及 MRNF 窗口退休统计失真**，须配合微打乱与块级访问计数门控，工程与稳定性风险高于粗底分块 |
| **CC-GS**（CPU-GPU Block-Wise Context Compositing） | arXiv Dec 2026 | **直击大视场 Offloading 死穴**：每视角两趟——Pass 1 流式前向扫描非目标可见块缓存每像素 `(color, residual_transmittance)`；Pass 2 仅载入**单个容量受限目标块**，与缓存上下文合成算**精确全图 Loss**并反传 | 峰值 VRAM **< 2 GB**，全数据集慢 **≤ 1.54×**，画质等价全局 3DGS | **极有启发价值的机制**：严格 $O(1)$ VRAM 且 100% 免疫 180° 广角、零块缝！但直接套用到 `GeosunSplat` 的 `3DGUT + median_depth + depth_distortion + 11×11 模糊容忍 SSIM` 双 Pass 精确反传实现极重，且百块大场景每步 Pass 1 若扫大量远景块仍拖慢速度（须叠加远景粗代理） |
| **A LoD of Gaussians** | arXiv Feb 2026 | 训练期即维护 Out-of-Core 层级 LoD 树（Sequential Point Trees）+ 时序连贯视角调度，远景直接以粗节点参与训练 | 单卡 ≤24 GB 实现无缝空地一体超大场景训练与渲染 | 印证了**“远景在训练期就必须折叠为粗代理，不能把百万亚像素远景高密点送进光栅器”**的铁律 |

**Windows 32 GB 主机内存实测约束（极重要工程红线）**：
- Windows WDDM 对非分页/锁页内存（`cudaHostAlloc`）有严格上限（超过物理内存 ~50% 即 **12–16 GB** 极易分配失败或拖垮系统）。任何 Out-of-Core / Offloading 方案**严禁将全量主机高斯表分配为 pinned memory**，必须存放在普通可分页 RAM 或内存映射文件中，仅通过 **256–512 MB 锁页 DMA 环形缓冲槽**做异步 `cudaMemcpyAsync`！
- 另一方面，得益于 `GeosunSplat` 没有高阶 `SH1-3`（改用 `SH0 + 2 SB`），如果进一步落实 **8-bit Adam + FP16 非位置参数（w/ SR）** 将单点降到 `~115–130 B`，那么 **100M 高斯全量状态放主机 RAM 也仅占 11.5–13 GB**（远小于 CLM 论文 SH3 的 70.8 GB），在 32 GB 机上甚至无需频繁落盘 SSD！

---

### 3.3 路线 C：瓦片化流式 Splat-to-Mesh / OSGB 与大场景 3DGS 浏览格式

1. **大规模瓦片化网格重建与水密接缝（2024–2026 & 测绘工业标准）**：
   - **GOF** (SIGGRAPH Asia'24) / **MILo** (SIGGRAPH Asia'25)：基于射线不透明度场 + 3D Delaunay + Marching Tets（与我们现有 `3DGUT BAND + Geogram Delaunay` 同源，但参考实现均为全局内存内单块，无法支撑 50M–200M）。
   - **CityGaussianV2** / **PGSR**：采用分块 TSDF 融合出网，显存有界但受限于固定体素分辨率，不如自适应 Delaunay 在近景细结构与大尺度场景间的分辨率伸缩性好。
   - **分布式精确 3D Delaunay（IGN LiDAR HD / Marot / Brédif）+ Bentley ContextCapture (Smart3D) 工业范式**：按 **200–250 m 宏观瓦片 + 安全 Halo** 独立运行精确谓词 3D Delaunay（外接球严格落入 `tile ∪ halo` 内的四面体数学上等价于全局 Delaunay）→ 清理/算光滑法向 → 精确双精度平面裁切 → 构建局部四叉树并沿开放边界添加**向内裙边（Skirts，~2–4% 面数）**消除 `PagedLOD` 邻块异步切换时的 T-junction 缝隙 → 仅保留轻量 `macro_root`（~15k–30k 面）进入第二阶段自底向上合并生成上层金字塔与 `Model.osgb`。
   - **本地源码关键核实**：经核查 [external/geogram_delaunay/Delaunay_psm.cpp:19572-19576](../../external/geogram_delaunay/Delaunay_psm.cpp#L19572-L19576)，`GEO::PCK::SOS_LEXICO`（且已在 [delaunay_surface.cpp:96](../../src/mesh/extraction/delaunay_surface.cpp#L96) 启用）严格按 **3D 世界坐标字典序 `lexico_compare_3d`** 破平，与内存地址和局部索引无关！这意味着只要相邻瓦片在 Halo 内的自适应采样点确定性一致，即可实现**零全局合并、逐比特一致的跨瓦片无缝 Delaunay**！

2. **50M–200M 高斯在 8 GB 显卡上的流式浏览格式对标**：

| 格式 / 体系 | 层级与分页粒度 | 存储与运行时开销 | 8 GB VRAM 适配性（50M–200M） | 对 `GeosunSplat` 的定位 |
|---|---|---|---|---|
| **Spark 2.0 `.rad` / `.radc`** ([docs](https://sparkjs.dev/)) | `RAD0` 头 + **64K-splat `RADC` 页**，Chunk 0 为全局最粗根 | 列式 SoA + Zstd/LZ4；运行时 `PackedSplats` **16 B/splat**（配合每 64K 页 `double3 chunk_origin` 可在公里级保持亚厘米精度）或 `ExtSplats` 32 B | **极佳**：固定 64–128 页虚拟显存池（4M–8M 活跃高斯）仅占 **0.25–0.6 GB 几何 + 1–2 GB 光栅化**（总计 < 3 GB） | **★ 原生 C++/CUDA 查看器首选蓝图**，且与 [splat_data.hpp](../../src/core/splat_data.hpp#L58-L185) 既有 `SplatLodTree` / `NodeMetaView` 接口天然对齐 |
| **PlayCanvas Streamed SOG** (`lod-meta.json`) | 空间八叉树 + 分块 SOG 目录 | Morton 序 2D WebP 纹理（比 PLY 小 10–20×） | 磁盘小，但快速移动时 WebP CPU 解码延迟高于原生 LZ4/Zstd 二进制页 | **Web 端轻量化交付导出格式**（已有 `sogs.cpp` + `morton_encoding.cu`） |
| **3D Tiles + `KHR_gaussian_splatting` (SPZ v2)** | 标准 `tileset.json` + glTF/GLB | SPZ 压缩约 10× vs PLY | GIS 生态通用，`REPLACE` 块级切换略易 popping | **GIS / Cesium / OEM 行业标准互通格式** |
| **Hierarchical-3DGS LoD Tree** | 50–100 m 块 BVH + `GaussianHierarchyMerger` | 显式层级高斯 + 父子插值链接 | 连续树切分无 popping，但离线内节点联合微调较重 | **借鉴其 Bhattacharyya/矩匹配融合数学**做自底向上 Out-of-Core LoD 构建 |

---

## 4. 三大候选总架构对标（针对 8 GB VRAM + 32 GB RAM 目标下限）

把所有路线落回我们的真实目标——**8 GB 显卡 + 32 GB 内存、质量不妥协、运行稳定、训练速度严格 $O(S)$、直接打通 OSGB 导出与大场景浏览**：

| 评估维度 | 方案 1：底座压缩 + 逐帧 CPU Offloading（CLM / GS-Scale 路线） | 方案 2：粗底 + 轨迹滑窗 + CC-GS 上下文合成（无缝 Out-of-Core） | **方案 3（推荐主线）：底座压缩 + 全局轻粗底锚定 + 内容感知分块精修 + 瓦片流式 OSGB/LoD** |
|---|---|---|---|
| **8 GB VRAM 稳定性（180° 双鱼眼）** | ❌ 差（开阔街景单帧可见集易爆 8 GB） | ✅ 极佳（VRAM 恒定 < 3–4 GB） | ✅ **极佳（单块恒定 3M–5M，峰值严格 < 5.5–6.5 GB）** |
| **32 GB RAM 稳定性（50M–200M）** | ⚠️ 中（压缩到 ~120 B 可勉强塞 100M，200M 必爆） | ✅ 佳（需配合 TideGS 级 SSD 顺序追加落盘） | ✅ **极佳（单块常驻 RAM 仅 3–8 GB，天然支持无限规模）** |
| **总训练时间扩展性** | ❌ 差（PCIe 换出 + 远景过绘，接近 $O(S^{1.5}\text{–}S^2)$） | ⚠️ 中偏良（Pass 1 扫描与跨轮扫全场景引入 1.5×–2× 开销，且难多卡零通信并行） | ✅ **最优：单步恒定 $O(1)$，总时间严格 $O(S)$；多卡天然线性 $O(S/P)$** |
| **重建质量与边界一致性** | ✅ 全局联合无接缝 | ✅ 理论上无硬接缝，但轨迹聚类调度易干扰 MRNF 退休/Adam 动量与 PPISP 稳定性 | ✅ **极高**：全局粗底锁死 `PPISP`+`Skybox`+300 m 远景背景，窄 Halo + 边界 Elongation Cap + 可选 Seam-Strip 微调抹平高斯缝，OSGB 靠 Halo Delaunay + 精确平面裁切实现**亚毫米水密无缝** |
| **与 3DGUT / MRNF / LAS 契合度** | ⚠️ 高（无算法破坏） | ❌ 改造极深（需重写 3DGUT 双 Pass 上下文反传、重构 MRNF 块级访问门控与 SSD 事务存储） | ✅ **极高（直接复用现有 3DGUT + MRNF + `crop_damping_mask` + 稀疏 LAS 监督，几乎零算法魔改）** |
| **与 OSGB 导出 & 大场景浏览闭环** | ❌ 割裂（导出端仍需另起炉灶做空间分片） | ⚠️ 需额外把块存储转成宏观瓦片格式 | ✅ **天然同构**：训练空间分片直接对齐 OSGB 宏观瓦片，一块一练、一块一网、一块一 `.rad` 子树 |
| **断点续训 / 运维鲁棒性** | ❌ 差（单巨型状态崩溃代价大） | ⚠️ 中（需 WAL 日志防写回损坏） | ✅ **极佳（块级原子 `.pending` 落盘，单块失败隔离重试，支持增量补训）** |

**结论**：**以方案 3 为 `GeosunSplat v2` 大场景核心主线**，并定点吸收方案 1/2 的两项高性价比技术红利：
1. 从方案 1 吸收 **8-bit 块量化 Adam + MRNF 缓冲瘦身**（先拉高单卡单块容量，使中小场景 10M–15M 仍走极简零分块直跑，只有超单卡容量阈值时才自动切入多块流水线）；
2. 从方案 2 吸收 **Windows 安全分页主机存储 + 256–512 MB 锁页 DMA 环形缓冲**与**远景粗代理（A LoD of Gaussians 思想）**；把 **CC-GS 双 Pass 上下文合成**保留为未来可选的“极端超高密单块兜底研究项”，不作为一期必选阻塞。

---

## 5. 推荐目标架构详细蓝图（`GeosunSplat v2` + `GeosunPre` 协同）

```mermaid
flowchart TD
    Pre["GeosunPre 交付包<br/>(images + masks + .gsd/.gsn + scene.dat + 高密分片/全量LAS初始化)"]
    Router{"场景规模 & 显存预算评估<br/>(scene_policy)"}
    Single["标准单块直跑路径<br/>(8GB 卡稳跑 ≤12-15M 高斯)"]
    
    S1["Stage 1: 全局轻粗底 & 光度定锚<br/>(≤2M SH0 粗模 + 全局唯一 PPISP + Skybox<br/>8GB 卡数分钟完成)"]
    Part["Stage 2a: LAS 驱动内容感知分区<br/>(对齐 OSGB 宏观瓦片网格 / 多层支持 3D 切分<br/>按米制 LAS 命中分配 O(1) 局部相机)"]
    S2["Stage 2b: 单卡顺序 / 多卡并行 逐块精修<br/>(Core 3-5M + 5-15m Halo + 冻结外部粗代理 0.3-0.5M<br/>+ 冻结 PPISP/Skybox + 边界 Elongation Cap)<br/>→ 原子落盘 Tile Shard"]
    Seam["可选 Stage 2c: 接缝窄带微调<br/>(±2-3m Seam-Strip 1-2k iter)"]
    
    MeshP1["OSGB Phase 1: 逐宏观瓦片流式出网<br/>(加载 Tile + 15-25m Halo SH0 → 确定性 7pt 采样<br/>→ Geogram SOS_LEXICO Delaunay → 清理/算光滑法向<br/>→ 精确双精度平面裁切 → 局部四叉树+裙边+烘焙)<br/>→ 写出 Data/Tile_+xxx_+yyy/ & 仅留轻量 macro_root"]
    MeshP2["OSGB Phase 2: 上层宏观金字塔合并<br/>(所有 macro_root 仅 ~100-300MB RAM<br/>2×2 自底向上焊接简化 → Model.osgb)"]
    
    RadB["Out-of-Core .rad 分页 LoD 构建<br/>(逐 Tile 裁剪核心 → 64K-splat Zstd 页 + double3 原点<br/>→ 汇总每块 1-4K 根代理合并 Chunk 0)<br/>→ 8GB GPU 实时漫游亿级高斯"]

    Pre --> Router
    Router -->|"小/中场景"| Single
    Router -->|"大场景 (超过单卡预算)"| S1
    S1 --> Part --> S2 --> Seam
    S2 --> MeshP1 --> MeshP2
    Seam --> RadB
    Single --> MeshP1
```

### 5.1 Layer 0：底座瘦身（单块吞吐与容量翻倍的必经前置）
1. **落地 8-bit 块量化 Joint Adam（[2026-12-25-instantgs-survey.md](2026-12-25-instantgs-survey.md) 已实证）**：
   - 保留码字 `0` 表精确零值，码字 `1..255` 映射非零 `[s_min_nz, s_max]`（相对步长 ~1.5%，优于 MXFP8 的 6.25%），叠加边界滞回（越界或收缩 >2× 才重标定）与未变 lane 写跳过；
   - 率先在 `Rotation/Scaling/Opacity/Sh0`（11 标量）启用，回归无损后评估 `Means[3]`。单 24M 场景省 504–641 MiB，Adam 耗时降 27%–32%。
2. **MRNF 辅助缓冲瘦身与按需生命周期**：
   - 将非高精度累计量收紧至 FP16 / 按 refine 窗口复用临时缓冲，非活跃阶段释放瞬时 scratch，目标把 `[N]` 常驻压至 **~195–210 B/splat**（如需进一步支撑极端单块，可后续评估非位置属性 FP16 + 随机舍入下探至 ~135 B/splat）。
3. **32 GB 主机 RAM 预算协同**：
   - 在大场景模式下主动将 `PipelinedImageLoader` 主机内存缓存上限收紧至 `min(6 GiB, 25% RAM)`，并强制禁用超过 `512 MiB` 的大块 CUDA pinned 分配，保障 Windows WDDM 零抖动。

### 5.2 Layer 1：Stage-1 全局轻量粗底与光度定锚
- **输入**：`GeosunPre` 交付的抽稀 `points3D.ply`（1.5M–2.0M 点）+ 下采样训练图（如最长边 800–1024 px，显著压缩磁盘读图与光栅化时间）。
- **配置**：`max_cap` 硬封顶 `2.0M–2.5M`（8 GB 显卡仅占 ~2.5–3.0 GB VRAM，稳态速度 >100 it/s，数分钟完成）；启用 `SH0`（可关闭或轻配 `sb_lobes`）、完整稀疏 LAS 深度/法向监督、4 段掩码 + `background_sh` Skybox（封闭室内自动锁 `closed_scene = true`）以及全局唯一 `PPISP`。
- **产出**：
  1. `coarse_proxy.gsb`：纯漫反射 `SH0` 全局粗模（1.5M–2.5M 点，每点仅 56 B，总体积 ~85–140 MB）；
  2. `global_appearance.gsb`：冻结的逐帧 `PPISP` 参数与全局 `SkyboxSH` 系数。

### 5.3 Layer 2：内容感知分块 + 冻结远景代理精修（严守 8 GB VRAM 与 $O(S)$ 速度）
1. **LAS 驱动的内容感知自适应分区**：
   - 基于上游高精度 LAS 分布与相机轨迹执行加权空间分割，**主网格切平面优先对齐 OSGB 宏观瓦片坐标网格**（如 200–250 m 宏观瓦片或其 `1/2`、`1/4` 子网格，避免训练块界与 OSGB 宏观瓦片界错位叠加重复边界）；
   - 按块内预计 LAS 复杂度（`geom_point_count` 与局部视角密度）自适应细分，确保每块目标活跃基元严控在 **`3.0M–5.0M` 高斯**；
   - 对多层室内/立体交通（Z 向出现多峰值分层且单柱超预算），自动触发 Z 轴 3D 切分；室内优先把切面微调对齐到低点云密度瓶颈（门洞/走廊转角）。
2. **$O(1)$ 局部相机分配（彻底封死 180° 双鱼眼 $O(S^2)$ 退化）**：
   - **严禁使用纯视锥投影面积分配相机**；
   - 改用**米制有效命中准则**：仅当相机满足“距块核心+Halo 包络 `<= 50 m`（或自适应近景射程），且其稀疏 LAS 有效深度像素或初始化点落入本块 `Core ∪ Halo` 内的像素占比 `>= τ_vis`（如 5%–10%）”时纳入该块训练集；
   - 如此每张双鱼眼图平均仅落入 **1–4 个邻近块**，每块相机数 $N_{\text{block}} = O(1)$，全场景总迭代步数与墙钟时间严格满足 **$O(S)$ 线性扩展**，多卡直接线性降至 **$O(S / P)$**。
3. **三层融合光栅化（3DGUT 原生零近似物理遮挡）**：
   - 在 `SplatData` 中将单块张量组织为两段连续前缀/尾缀：
     - **`[0, N_active)`**：本块 `Core` + 宽度 `5–15 m` 的可训练 `Halo Skirt`（`3.0M–5.0M` 高斯，拥有完整 Adam / MRNF / `SB` 状态；利用现有 `crop_damping_mask` 对 Halo 区施以轻度阻尼，并在距核心边界 $\pm d_{\text{seam}}$ 内引入 **CityGaussianV2 风格的 Elongation Filter / 最大长轴限制**，阻止超大扁平高斯横跨切面）；
     - **`[N_active, N_active + N_proxy)`**：从 `coarse_proxy` 中剔除落入 `Core ∪ Halo` 内的部分，再对块外区域按距本块距离做层级抽稀（近块 50–100 m 保留较密，100–500 m 强抽稀合并），得到 **`0.3M–0.5M` 冻结外部 `SH0` 粗代理**。
   - **内核改造要点**：在 `ProjectionUT3DGSFused` 与前向光栅化中对全部 `N_active + N_proxy` 执行统一深度排序渲染（保证相机在块外向块内看时的前景遮挡与 180° 远景背景**物理零近似**）；在反向 `vjp_scatter`、Adam 与 MRNF 中对 `gid >= N_active` 直接跳过（**零梯度、零 Adam、零 MRNF、零 SB**，50 万外部代理仅占 **~28 MB 显存**与 **~0.2–0.3 ms/步** 算力！）。
   - **外观锁定**：加载并**冻结 Stage-1 的 `PPISP` 与 `Skybox`**；若启用双边残差网格，必须叠加**强 Zero-DC（零均值）+ L2 正则**，防止跨块曝光基线漂移。
   - **块级原子落盘与调度**：单卡按块顺序训练（支持 Momentum-GS 风格的误差权重配额微调），每块完成后保存核心+Halo 精修分片（纯漫反射 `SH0`，剥离 `SB`，仅 `56 B/splat`）并完整释放 GPU/CPU 资源；如遇中断可直接跳过已完成分片续跑。

### 5.4 Layer 3：瓦片化流式 Splat-to-Mesh 与两阶段水密 OSGB HLOD

直接改造 [src/mesh/](../../docs/superpowers/specs/2026-12-25-splat-to-mesh-osgb-design.md) 为两阶段流式架构，80% 既有几何与烘焙代码可直接复用：

1. **输入适配（空间分片源）**：
   - 直接消费 Layer 2 产出的 Tile Shard 清单（`tiles_manifest.json`）；若用户传入传统单文件大 `.ply`/`.sog`（如 > 20M 高斯），先执行一遍 `~2 GB RAM` 有界流式 Morton/宏观网格分桶落盘。
2. **Phase 1 — 逐宏观瓦片独立建网与烘焙（每块峰值 < 3.5 GB VRAM + < 10 GB RAM）**：
   - 对每个 200–250 m 宏观瓦片 `Tile_+xxx_+yyy`：
     1. 仅加载落入 `Tile ∪ Halo(15–25 m)` 的核心精修高斯（从本块及相邻分片读取，典型 1M–4M 纯 `SH0` 高斯 ≈ `60–220 MB VRAM`）+ 轻量远景代理（供遮挡一致性参考）+ 相关局部相机；
     2. **严格遵守跨瓦片水密无缝 5 不变式**：
        - Halo 覆盖 `max(3σ_max, D_circumsphere, D_hole, r_smooth)`，并复用 `delaunay_surface.cpp` 已有外接球越界检测；
        - 7 点自适应采样严格仅依赖世界坐标与全局相机可见性（禁用瓦片局部点上限或局部随机数）；
        - 利用已核实的 Geogram `SOS_LEXICO` 世界坐标字典序精确破平（输入前按世界坐标去重排序）；
        - 在带 Halo 的局部网格上完成 `MarchingTets → 误差有界简化 → 拓扑清理/不可见剔除/补洞 → 光滑顶点法向计算`，随后用 [mesh_clipper.cpp](../../src/mesh/lod/mesh_clipper.cpp) 按宏观瓦片精确双精度边界平面裁切（边界交点坐标、边拓扑与光滑法向逐比特一致）；
     3. 调用现有 [quadtree_hlod.cpp](../../src/mesh/lod/quadtree_hlod.cpp) 构建该宏观瓦片内部四叉树（锁定宏观瓦片外轮廓顶点），并对非叶节点与宏观瓦片开放边界挤出**向内裙边（Skirts，深约 2–4× 节点几何误差，继承边缘 UV，~2–4% 面数开销）**消除跨块异步 LOD 切换裂纹；
     4. 执行 `xatlas` UV 展开 + [texture_bake.cpp](../../src/mesh/texture/texture_bake.cpp) 遮挡安全双源线性光 `SH0` 锚定烘焙（全局一致 `SH0` 保障跨块零色缝）→ 原子写出 `Data/Tile_+xxx_+yyy/*.osgb`；
     5. 仅持久化该宏观瓦片的轻量根节点 `macro_root`（~15k–30k 面，~1–3 MB）至暂存目录，随后**彻底释放该瓦片全部内存与显存**。
3. **Phase 2 — 宏观瓦片之上顶层金字塔合并（`Model.osgb`）**：
   - 加载全部宏观瓦片的轻量 `macro_root`（100 块 = 2 km × 2 km 仅 ~1.5M–3M 面 ≈ **100–300 MB RAM**；超过 500 块时逐层 2×2 流式合并）；
   - 复用 `weld_child_meshes` + 解锁内缝 + 锁定父外轮廓 + `simplify_mesh_local_origin` + 裙边，自底向上构建宏观瓦片之上的上层 `PagedLOD` `.osgb` 直至单一根入口 `Model.osgb`（同时完整保留 `Data/Tile_+xxx_+yyy/Tile_+xxx_+yyy.osgb` 兼容行业目录扫描工具）。

### 5.5 Layer 4：大场景 Out-of-Core 高斯浏览闭环与上游 `GeosunPre` 协同

1. **大场景高斯流式浏览（`.rad` 分页 LoD 树 + 现有 `OsgbLodStreamer`）**：
   - OSGB 网格浏览：已有 [osgb_lod_streamer.hpp](../../src/gui/mesh_viewer/osgb_lod_streamer.hpp) 原生支持 VRAM 预算与 LRU 异步分页浏览；
   - 亿级高斯浏览：直接复用 [splat_data.hpp](../../src/core/splat_data.hpp#L58-L185) 预留的 `SplatLodTree` / `NodeMetaView` 接口，实现 4 阶段 **Out-of-Core `.rad` 构建器**（峰值仅 **2–4 GB RAM**）：
     - 逐 Tile Shard 裁剪严格归属核心（去重）→ 3D Morton 排序 + 矩匹配/Bhattacharyya 距离自底向上建局部子树 → 按 **64K-splat 页** + **`double3 chunk_origin` + `16 B/splat` 压缩几何** + Zstd/LZ4 写盘，仅保留每块 ~1K–4K 粗根代理 → 汇总所有块根代理（100 块仅 ~15–25 MB）合并建全局顶层至 **Chunk 0**；
     - 运行时在 8 GB 卡上仅预留 **64–128 页固定显存池（4M–8M 活跃高斯 ≈ < 2.5 GB VRAM）**，通过后台线程 + 256 MB 锁页 DMA 缓冲异步换入与 LRU 驱逐，即可在 8 GB 显卡流畅漫游 1–2 亿高斯场景。
   - 外部互通：按需提供 Streamed SOG（Web）与 3D Tiles `KHR_gaussian_splatting` + SPZ（GIS/Cesium）流式导出器。
2. **上游 `GeosunPre` 最小必要协同**：
   - **高密初始化源**：保持 `sparse/0/points3D.ply`（≤ 250 万点）作为单场景与 Stage-1 粗底初始化不变；对大场景增加可选高密初始化分片（如 `init_tiles/` 或放宽无损分块导出，保留 `2.5–5 cm` 覆盖优先漫反射重着色 LAS 点），供 Stage-2 各块直接拉取本块密集 LAS 初始化，省去块内从稀疏点漫长增密的时间与空洞风险；
   - **零 I/O 分区元数据**：`scene.dat` 增量扩展块级空间点云直方图或相机-LAS 空间覆盖摘要，使 `GeosunSplat` 启动分块规划时无需回扫数十 GB 原始 LAS 或解码全量深度图。

---

## 6. 8 GB VRAM + 32 GB RAM 全链路定量预算核验

以典型 **1 km × 1 km 园区/街区（10,000 张双鱼眼，约 25 块 200 m 宏观瓦片，最终 ~80M–100M 高斯）** 与 **2 km × 2 km 城市级（20,000+ 张双鱼眼，100 块 200 m 宏观瓦片，~200M 高斯）** 为压力测试靶子：

| 阶段 | 峰值 GPU VRAM（目标 ≤ 6.5 GiB 安全线） | 峰值主机 RAM（目标 ≤ 22 GiB 安全线） | 单卡时间复杂度 |
|---|---|---|---|
| **Stage 1：全局轻粗底（2M 高斯）** | **~2.8–3.5 GiB**（2M × 210B ≈ 0.42 GB + 光栅化 ~1.2 GB + 预取/WDDM ~1.5 GB） | **~6–8 GiB**（受控图像 LRU 缓存 + CPU BilateralGrid） | $O(V_{\text{sub}})$，约 **3–8 分钟** |
| **Stage 2：逐块精修（4M Core+Halo + 0.4M 冻结粗代理）** | **~4.5–5.8 GiB**（4M × 210B ≈ 0.84 GB + 0.4M 粗代理 0.025 GB + 光栅化 ~2.0 GB + 预取/WDDM/预留 ~2.0 GB） | **~6–10 GiB**（仅加载当前块相机缓存 + 局部元数据） | **严格 $O(S)$**（单步恒定 ~12–16 ms，多卡 $O(S/P)$） |
| **OSGB Phase 1：逐宏观瓦片抽网 & 烘焙（200 m + 20 m Halo）** | **~2.0–3.5 GiB**（单瓦片 2M–4M SH0 仅 ~0.2 GB + BAND/RGB_D + 55% 显存分批烘焙） | **~6–12 GiB**（单瓦片 3M–10M 采样点 Delaunay + 局部清理/四叉树，单块超限时已有 KD-block Delaunay 兜底） | **严格 $O(S)$** |
| **OSGB Phase 2：上层宏观金字塔合并（100 块）** | **~1.5–2.5 GiB**（仅对上层粗节点烘焙或图集重打包） | **~2–4 GiB**（100 × 20K 面 `macro_root` 仅 ~200 MB） | $O(T_{\text{macro}})$，数分钟内 |
| **`.rad` Out-of-Core 构建 & 8 GB 浏览** | 构建 **0–1 GiB**；浏览 **< 2.8 GiB**（64–128 页池） | 构建 **~2–4 GiB**；浏览 **~1–2 GiB**（`MappedFile` 按需映射） | 构建 $O(S)$；浏览 **恒定 $O(1)$** |

---

## 7. 分阶段落地路线图（面向 `GeosunSplat v2` 开发版）

按“风险最低先见效 → 补齐导出端流式墙 → 打通训练端分块闭环 → 补齐大场景浏览”的工程顺序推进，每个里程碑可独立验收：

| 里程碑 | 核心交付内容 | 独立收益与验收门槛 |
|---|---|---|
| **M0：训练底座瘦身** | ① 8-bit (`2 B/cell`) 块量化 Joint Adam（零值保留码 + 滞回 + 写跳过）；② MRNF 非关键辅助缓冲压缩；③ 32 GB 机图像缓存配额治理与 WDDM 锁页红线守护 | 零架构破坏；8 GB 卡单块容量从 ~9.9M 提至 **13M–15M**，24M 场景 Adam 降耗 27%–32%，三档实景回归 PSNR/SSIM/LPIPS/深度误差零退化 |
| **M1：瓦片化流式 Mesh & OSGB（先解导出墙）** | ① `src/mesh/` 新增空间分片读取/外部流式分桶；② Phase 1 逐宏观瓦片（带 15–25 m Halo + 确定性采样 + `SOS_LEXICO` + 预裁切光滑法向 + 精确裁切 + 向内裙边）流式产出 `Data/Tile_+xxx_+yyy/`；③ Phase 2 轻量 `macro_root` 合并生成上层 `PagedLOD` 与 `Model.osgb` | **立即可用于现有 `公园 24M` 与任意大 `.ply`**；在 8 GB VRAM + 32 GB RAM 上导出 24M–100M 场景 OSGB，验证跨宏观瓦片接缝零裂缝、零色阶差、远景面数恒定 |
| **M2：Stage-1 全局粗底 + 冻结外部代理内核** | ① `SplatData` / `ProjectionUT3DGSFused` / `Rasterizer` 支持 `frozen_tail`（仅前向与深度排序透射率，零梯度/Adam/MRNF）；② 全局 `PPISP` / `Skybox` 导出与冻结加载 + 双边残差网格 Zero-DC 约束；③ 边界 Elongation Filter / Scale Cap | 单测与合成双鱼眼远景对照验证：冻结外部粗代理（0.5M）显存 < 35 MB、耗时增量 < 0.4 ms/步，完全消除跨块远景鬼影墙与曝光色阶差 |
| **M3：内容感知分块编排与 `GeosunPre` 协同** | ① LAS 驱动内容感知分区器（对齐宏观瓦片网格、支持多层 3D 切分）与基于米制 LAS 命中的 $O(1)$ 相机分配器；② 单卡顺序 / 多卡并行块调度器（原子 `.pending` 落盘、断点续训、可选 Seam-Strip 微调）；③ `GeosunPre` 可选高密局部初始化点云交付与 `scene.dat` 空间覆盖摘要 | 8 GB VRAM + 32 GB RAM 端到端跑通 `公园 24M` 分块对照（PSNR/SSIM/LPIPS 与整场 24 GB 基线持平，跨块无可见缝）及 1 km² / 万张图压力测试，验证总训练耗时严格呈 $O(S)$ 线性 |
| **M4：Out-of-Core `.rad` 流式高斯构建与浏览** | ① 激活并完善 `SplatLodTree` / `NodeMetaView`；② 基于 Tile Shards 实现 4 阶段 Out-of-Core 64K-splat 分页 `.rad` 构建器（`double3` 页原点 + 16B 压缩）；③ GUI 接入固定显存页池 + LRU 异步流式浏览 | 8 GB 显卡 GUI 流畅实时浏览 1 亿级训练成果（VRAM < 3 GB），与已有 `OsgbLodStreamer` 形成“高斯 + OSGB 网格”双大场景闭环 |

---

## 8. 信息缺口与待实测验证清单（透明标注）

以下项未在公开文献摘要中获得逐字原始数据，或需在本地 `GeosunSplat` 真机环境实测定参，列为落地前必须补齐的实验验证项：

1. **180° 双鱼眼下冻结粗代理 vs 块内边界的最小 Halo 宽度实测**：理论上 `5–15 m` 可训练 Halo 足以吸收粗代理误差，但需在真实园区/街道双鱼眼数据上做 `5 m / 10 m / 15 m` 消融，确认最佳“显存/速度 vs 边界无缝度”拐点。
2. **Stage-1 全局粗底的分辨率与步数下限**：在 10,000+ 张图下，Stage-1 降采样至 800 px 训多少步足以让全局 `PPISP` 与粗几何收敛稳定、不再在 Stage-2 引发块间亮度残差，需通过 `公园 4308 视角` 实景消融验证。
3. **双边残差网格在分块场景中的 Zero-DC 正则强度**：若 Stage-1 已冻结全局 `PPISP`（加上游 `GeosunPre` 全局源头匀光），需实测 Stage-2 是否还需开启局部双边残差网格，或直接关闭双边网格仅靠冻结 `PPISP` 即可达到最优跨块一致性。
4. **8 GB Windows 真机（WDDM）3DGUT 光栅化峰值实测**：目前 8 GB 卡预算为基于 `24 GB RTX 4090` Profiling 与逐张量字节账的严格推导；需在真实 **8 GB 显卡（如 RTX 4060 / 3070 / 4070 Mobile）+ 32 GB RAM** 机器上实测 `4M–5M` 单块在 180° 双鱼眼最重 tile 下的 `n_isects` Arena 峰值与 WDDM 共享内存退避触发线。
5. **未从文献摘要逐字核实的外部论文明细**（仅作文献注记，不影响上述洁净室自研方案设计）：
   - *BlockGaussian*、*Momentum-GS*、*Horizon-GS*、*CC-GS*、*A LoD of Gaussians*、*HiGS*、*SplatAdam* 的完整精确 arXiv ID 与原文附表逐场景 VRAM/超参（如 CityGaussianV2 的 Elongation Filter 精确阈值、BlockGaussian 精确代价函数与根目录 `LICENSE` 全文）；
   - *CLM* (`arXiv:2511.04951`) 相对于原生 GPU 的精确吞吐折损区间与 100M 实测主机 RAM、*TideGS* (`arXiv:2605.20150`) 的精确 NVMe 带宽门槛与 TSP 排序 vs 随机打乱的 PSNR 消融差值。

---

## 9. 实测验证记录（2026-12-28，`GeosunSplat v2` M0–M4 全里程碑落地）

全部 M0–M4 均已按洁净室 GPL-3.0-or-later 原生 C++23/CUDA（含上游 `GeosunPre` `GSIS0001` 初始化分片协同）落地并完成 5 层验证（测试平台：Windows 11 x64 + RTX 4090 24 GB 通过 `GSPLAT_VRAM_BUDGET_GB=8` 强制 8 GB 预算上限，基线对照目录只读保护）。

### 9.1 单元测试与契约回归

- `GeosunSplat`（`windows-release`，MSVC `/W4` 零新增警告）：**317/317 CTest 100% 通过**，涵盖：
  - M0：8-bit 零值保留码 Joint Adam、滞回、32 GB 主机缓存与锁页上限、`compute_single_gpu_max_cap`（8 GiB → `12.1M`）；
  - M1：`MeshTiledStreamingTest.*`（`TileShardStore` 互异归属、相邻宏块边界法向/顶点逐比特一致、向内裙边、两阶段 `Pyramid_L*.osgb` 与取消零残留）；
  - M2：`M2FrozenTailAndAppearanceTest.*`（`frozen_tail` 3DGUT 透射率梯度一致且尾缀零写回、冻结 `GlobalAppearanceBundle`、Zero-DC 双边投影、`SeamBandScaleGuard`）；
  - M3：`PartitioningTest.*`（`GSIS0001` 解码、场景切分精确半开互异归属与谷值吸附、$O(1)$ 相机分配与零饥饿、分层外部代理、`scene_policy` 自动路由、M3→M1 `TileShardStore::open_from_manifest` 无缝互通）；
  - M4：`RadLodTest.*`（15 km ENU `double3` 页原点 `< 3 mm` 量化 + Zstd 往返、`tiles_manifest.json` / `.ply` 外存 `.rad` + `.rad.meta` 构建、Chunk 0 冷启、`RadLodStreamer` 固定显存页池 + LRU 驱逐 + `< 64 MiB` 锁页 DMA）。
- `GeosunPre`（`tools/windows/build.ps1 -Tests`，`/W4` 零新增警告）：**2/2 CTest 100% 通过**（含 `CoreIo_InitShardsExportVerifyAndCorruptionChecks`）。

### 9.2 实景消融与端到端 8 GB 预算基准

| 里程碑 / 实验 | 实景与配置 | 关键质量指标（vs 基线） | 峰值显存 / 主机 RAM / 耗时 | 工程结论 |
|---|---|---|---|---|
| **M0 A/B** | `室内`（8-bit 非 Means Joint Adam vs 16-bit 基线） | PSNR Δ `-0.042 dB`，SSIM Δ `-0.00009`，法向 Δ `+0.005°` | 吞吐 `95.7 vs 95.5 it/s`（零速度回归） | 8-bit 零保留码联合 Adam 质量无损，8 GB 单块上限提至 `12.1M` |
| **M1 瓦片 OSGB** | `小场景`（`GSPLAT_VRAM_BUDGET_GB=8`，`20 m` 宏块） | 5 宏块 + 2 上层金字塔，`1,197,580` 面，`.pending` 残留 `0` | 峰值显存 **`5,960 MiB` (`5.82 GiB`)**，峰值 RAM **`3.49 GB`** | 8 GB 预算稳定产出完整两阶段水密 OSGB |
| **M2 消融 + 断点续训** | `小场景`（296 双鱼眼，`-r 2`，2 块，Block 0 后注入命名取消事件） | 24 GB 单块基线 `20.661 dB / 0.7805`；Zero-DC 双边 `19.017 dB`（Bias `-0.060`）；Proxy OFF `19.023 dB`；**关闭双边仅冻结 PPISP+Skybox+Proxy `20.354 dB / 0.7755`**（**+1.34 dB**，Bias `-0.027` 优于基线！） | 取消触发 `pending_residue=0`，续跑秒级跳过 Stage-1 与 Block 0（`blocks_resumed=1`） | **重要实证发现**：即使整图零均值，分块局部重训双边网格仍会在块内/块外代理间分配正负偏移导致 `-1.34 dB` 漂移；**2026-12-28 演进**：在高曝光反差实景（如 `日本` / `涵洞`）中 Stage-1 约 98% 曝光变化落在 `BilateralGrid + CameraLightGrid`，仅冻结 `PPISP` 会丢失空间曝光与 `obs_weight` 暗区保护，已统一升级为 `GlobalAppearanceBundle` v2 **全量只读冻结 Stage-1 完整 5 组件外观栈**（移除 `Stage2BilateralMode`） |
| **M3 `公园` 8 GB 纯自动分块全流程** | `公园`（4,308 双鱼眼、59.36M LAS 体素、176m×209m，**仅设 `GSPLAT_VRAM_BUDGET_GB=8`**，`scene_policy` 自动路由 `51.7M > 12.1M` → 16 块，`avg_blocks/cam=3.74`、`max=4`） | 同口径全园 539 视角（`--test-every 8`）：24 GB 单块基线（23.84M）`PSNR 17.248 dB / SSIM 0.5914 / Normal 14.31° / Bias -0.020`；**8 GB 16 块+天空盒（24.80M）`PSNR 18.060 dB (+0.81 dB) / SSIM 0.5776 / Normal 14.41° / Bias -0.016`**（纯前景 `DepthAbsRel 0.01412` 优于基线 `0.01819` 达 22%） | 峰值显存 **`5,968 MiB` (`5.83 GiB`)**，峰值 Working Set **`7.07 GB`**（Private `11.44 GB`），总耗时 `3,021.4 s`（Stage-1 `157.4 s` + Stage-2 `2,852.0 s` + 外存拼接 `4.1 s`），`.pending` 残留 `0` | 8 GB 显存下以严格 $O(S)$ 吞吐和 `5.83 GiB` 峰值显存完成 4,308 视角大园区重建，PSNR 超越 24 GB 单块基线 `+0.81 dB` |
| **M3→M1 `公园` 零胶水 OSGB 链路** | `GeosunSplat mesh --model m3-gongyuan-8gb`（直接消费 `tiles_manifest.json`，自动对齐 `50 m` 宏块 / `25 m` 叶 / `8 m` Halo，`--quality fast`） | 产出 `Model.osgb` + **24 个宏块树** + **10 个上层 `Pyramid_L*.osgb`**，`28,932,991` 纹理面、`1,837` 节点、`5,158` 纹理页，`.pending` 残留 `0` | 峰值 Working Set **`8.26 GB`**（Private `10.49 GB`），`nvidia-smi` 总显存 `8,292 MiB`（含 ~1.4 GiB 桌面常驻；随后已补齐 `adaptive_extractor` / `texture_bake` 对 `GSPLAT_VRAM_BUDGET_GB` 的免费显存夹紧），总耗时 `3,810.3 s` | 验证 24.8M 高斯零全量加载直接流式产出完整两阶段 OSGB 金字塔，主机内存始终 `< 9 GB` |

### 9.3 仍待物理真机补齐项

- **物理 8 GB VRAM + 32 GB RAM 消费级显卡真机验证**（如 RTX 4060 / 3070 / 4070 Laptop）：上述 8 GB 预算验证在 24 GB RTX 4090 上通过 `GSPLAT_VRAM_BUDGET_GB=8` 与全链路显存/内存监控完成；WDDM 共享显存换页边界及真实 32 GB 物理内存压缩行为仍需在物理 8 GB 硬件上做一次最终确认。

### 9.4 分块训练提速与提质优化实测（2026-12-28，Route A / v3）

- **回归与 OEM 交付构建**：`windows-release` CTest **`408/408`** 100% 通过（`/W4` 零新增警告）；`windows-delivery`（`gs_train.exe`，SM `80-virtual;86/89/120-real`）洁净编译通过，改动文件零警告，`--version` 静默输出正常（exit `0`）。
- **`日本-recolor-cuda-r2` A/B**（RTX 4090 24 GB，3 块，`-r 2`，`cropbox`，255 评估视角）：
  - **耗时**：总耗时 `1,212.3 s` vs 基线 `2,800 s`（**2.31× 提速**；Stage-2 `987.0 s` vs `2,607 s`，**2.64× 提速**）。
  - **3DGUT 渲染相机分配**：2,035 视角耗时 `10.3 s`；`avg_blocks/cam` `1.08` vs `2.83`；`block_cams` `[520, 971]` vs `[1910, 1941]`。
  - **质量**（`--eval-only`，255 视角）：PSNR `15.3107` vs `15.2324 dB`（`+0.078 dB`；aligned `15.4527` vs `15.3684 dB`），SSIM `0.5240` vs `0.5059`（`+0.0181`；aligned `0.5311` vs `0.5126`），对齐误差中位数 `0.289` vs `0.303 px`，core splats `26.08M` vs `17.43M`（core 效率 `88.2%`），`.pending` 残留 `0`。
  - **下游 OSGB 网格衔接**（`GeosunSplat mesh --model ab-japan-opt-v3`）：零全量显存加载直接读取 `tiles_manifest.json` → 产出 `Model.osgb`（`6` 宏块、`308` 节点、`2,104` 纹理页、`14.45M` 面，`.pending` 残留 `0`）。
- **`公园` 24 GB 原生自动分块 A/B**（4,308 双鱼眼，59.36M LAS，零环境变量覆写）：
  - 自动规划 `6` 块 vs 旧 v1 基线 `10` 块；总耗时 `2,596 s` vs `3,761 s`（**1.45× 提速**）；3DGUT 渲染相机分配 `14.8 s`；`avg_blocks/cam` `1.15` vs `3.39`（`block_cams` `[578, 1017]` vs `[1120, 2204]`）；core splats `54.36M` vs `30.17M`（core 效率 `82.8%`），`.pending` 残留 `0`。
  - **质量**（`--eval-only`，539 视角）：SSIM `0.6287` vs `0.6003`（`+0.0284`；aligned `0.6446` vs `0.6149`，在 `421/539` 视角上提升），`giant(>1m)` `18,608` vs `30,920`。注：原始 PSNR（`16.887` vs `18.254 dB`）反映了外观栈升级差异（`GlobalAppearanceBundle` v2 于 `dfc5eb336` 合入，晚于 v1 基线；`--eval-photo-align` 显示 `MEAN |EV| = 0.1356` vs `0.0768`）。
- **`公园` 8 GB 预算冒烟（`GSPLAT_VRAM_BUDGET_GB=8`）与室外树冠 Z 切分加固**：
  - 验证 8 GB 分档路由（`single_gpu_cap = 12.1M`，`target = 4.0M`，`max = 5.8M`，`16` 块，峰值显存约 `4.6 GiB`，`.pending` 残留 `0`）；
  - 实景发现并修复室外高树公园误触发 Z 切分问题：以节点样本 `p02–p98` 加权分位有效高度 `eff_span_z` 替代含空天空的 AABB 高度（并据此构建 64-bin Z 直方图），且在 `can_xy` 为真时要求切面上下两侧均存在足够相机（`max(1, n/50)`）。
