---
trigger: model_decision
description: "当修改 GeosunSplat 的数据集加载、scene.dat/scene_policy、掩码与天空盒先验、稀疏 LAS 深度/法向监督、卷帘快门、PPISP/曝光矫正或 3DGUT 几何正则栈时适用。"
---

# 上游 GeosunPre 契约与 3DGUT 几何监督约束

## 1. 参数优先级（不可破坏）
- 生效顺序严格为：**CLI 显式参数（`ScenePolicyOptions`） > `--config` JSON 覆盖（`params.overrides`） > `scene_policy`（读 `scene.dat` 与 GPU 显存自适应推导） > 内置调优默认值**。
- `scene.dat` 由 `read_scene_bundle_cached` 按文件大小与 mtime 缓存读取（兼容 v2 与 v3），含水平 ROI 裁剪框、点云统计、卷帘参数、深度范围、帧级模糊权重、逐帧残余曝光 `residual_ev`（v3，未标定帧为 `NaN`）与光度/主动光标记（`kFlagHasPhotometricInfo` / `kFlagActiveLight`）。

## 2. 上游交付格式与交付态兼容
- 直接消费 `GeosunPre` 交付目录：局部 LAS 坐标（下游不再做配准）、原生 `OPENCV_FISHEYE` 鱼眼图像（不做几何去畸变）、沿视线距离深度与卷帘快门（由内置 3DGUT 光栅化直接原生消费）。
- 交付态（`GSPLAT_DELIVERY_MODE=ON`）无明文 JSON 边车（`manifest.json` / `supervision.json` 等省略），掩码/深度/法向改由 `.gs/c0`、`.gs/c1`、`.gs/c2` 加载，参数由 `scene.dat` 承载。任何加载层改动须同时兼容普通态与交付态。

## 3. 掩码与天空盒语义
- 默认 `mask_mode = "segment_and_ignore"`、`bg_mode = "skybox"`（室外 5 段语义）：
  - `255`（`Solid Keep` 实心前景）：施加室内外统一的 C1 缺口二次铰链 Alpha 屏障与 5×5 孔洞边缘增密扩散。
  - `192`（`Transition Keep` 盒内过渡前景，如树冠/细线/玻璃窗/远谷）：满光度监督 + 统一 Skybox 合成，无强不透明度正/反惩罚。
  - `176`（`Exterior Transition` 盒外远景过渡）：置零光度/法向/增密/评测/Mesh 权重，钉死盒外 ROI，并在非细结构像素驱动裁剪框出口 `free_space`（不进入天空盒拟合与天空惩罚）。
  - `128`（天空）：施加天空不透明度惩罚；`0`：忽略。
- 封闭/半室内场景掩码严格为 `{0, 255}`（无 `128`/`176`/`192`、未置位 `kFlagHasSolidMaskBand`），`background_sh` 天空盒先验必须锁定 `closed_scene = true`，防止幻想天空盒或挖穿室内天花/洞壁。

## 4. 稀疏实测 LAS 深度与精简几何监督栈
- 优先从 `scene.dat`（无 `scene.dat` 时回退 `supervision.json`）读取监督契约：识别到 OpenCV 相机系法向（`kFlagHasNormalsCameraOpenCV` / `opencv_camera`）后将 `normal_loss_space` 从 `auto` 设为 `camera-opencv`；命中米制深度范围（`kFlagHasMetricDepthRanges` 或 `las_*` 线性编码：非零 `[1311, 65535]` 映射每帧 `[min_distance_m, max_distance_m]`，允许单帧全零）时直接构造精确米制锚点，跳过 RANSAC 拟合。
- 保持三层正交分工不互相干扰（`GrazingSurfelPrior` 与 `behind_surface` 自洽封孔已移除）：
  1. 红降稀疏深度（死区 Geman-McClure，退场保留 `0.05` 下限）、纯物理 `3×3` 全有效 LAS 均一 1× `free_space`（`8%` 后开启，与 `use_normal_loss` 解耦，无 10× 宽气增益），以及定向 `solid_surface_guard`（仅针对 `255` 实心前景发生射线穿透或严重空洞处施加近 LAS 表面单向实心保护，工作窗 `opac in [0.03, 0.85)`，不破坏 MRNF 淘汰）；
  2. 小角度锐化法向监督（`value_only_geometry_grad = true`，光栅器内部对应 `value_only_normal_grad`，`Transition 192` 降权，不反烤 `depth_normal`）与射线交厚解耦法向平整度（`NormalFlatness.cuh`：投影方差 `q_proj` 驱动纯 `SO(3)` 旋转梯度、中心射线交厚 `q_ray` 驱动尺度压平梯度，消除平坦面元面内面积收缩）；
  3. 空洞安全 `depth_distortion`（渲染 `median_depth` 剪影跳变与穿透前景豁免）+ Spherical Beta 高光波瓣（训练固定 `SH0` + `sb_lobes = 2`，导出时剥离为纯漫反射 `SH0`），配合 MRNF 均一衰减、视角频次不变的覆盖度加权 `retire`/`exchange` 及未触顶/`stop_refine` 死 splat 清理。
- 光度走单一路线：上游源头安全匀光（被动光亮侧锚定 `reference_ev`，`points3D.ply` 统一处于物理一致的 `reference_ev` 单曝光空间）+ 帧级 `blur_weight` 运动模糊降权 + 下游线性光 `PPISP`（存在 `scene.dat` v3 有效 `residual_ev` 时第 0 步直初值 `exposure_params[i] = residual_ev[i]`、`warmup = 0`，配先验锚定零均值 `e_i -= mean_valid(e_j - residual_ev_j)`、被动光轻量先验中心 Charbonnier 残差锚定 `exposure_prior_reg = 0.006`（`delta = 0.25 EV`，仅作用于有效先验帧且在主动光/无先验帧严格为 `0`，抑制弱连通子区斜率漂移同时不阻挡坏帧大偏移吸收）、ZCA `color_l2 = 0.010` 与前景 `exposure_bleach_reg = 4.0` 抗漂白下限；无有效先验的旧 v2/原始 COLMAP 帧保留 Visit-1 亮度比初值与全局零均值；被动光由 `scene.dat` `kFlagHasPhotometricInfo`/`kFlagActiveLight` 门控关闭 `CameraLightGrid`/`CameraVeilingGlare`，主动光保留相机灯/眩光场）+ 延迟启用双边残差网格（温和 `zero_prior = 0.015`、`±4.0 EV` 轻柔边界、`zero_dc_per_image` 与 `y_w = min(y_fg, 0.50)` 稳健枢轴）。

## 5. 跨仓联调核对
- 触及 `scene.dat`、掩码语义、深度/法向编码或卷帘字段时，须对照上游 `GeosunPre/docs/output.md` 与 `GeosunPre/docs/supervision.md`，并在实景数据集上做端到端冒烟或对照验证。
