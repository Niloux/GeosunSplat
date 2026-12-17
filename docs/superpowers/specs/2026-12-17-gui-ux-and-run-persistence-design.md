# GeosunSplat GUI 交互打磨、弹窗体系与训练产物自动留存设计

- **日期**: 2026-12-17
- **状态**: 待审批（已完成独立实现视角自检与边界收敛）
- **适用范围**: `GeosunSplat`（`src/base/`、`src/io/`、`src/app/`、`src/gui/`、`tests/`）

---

## 1. 背景与意图

当前 `GeosunSplat` GUI 已具备 3D 视口渲染、GT 图像对比、Studio/研发双模式和基础训练控制，但在日常 27 寸 2K 显示器上实际使用时存在四类明显短板：

1. **字号偏小且缩放范围不足**：[theme.hpp](../../../src/gui/theme.hpp) 基础正文为 `14px`、辅文为 `12px`、等宽字体为 `13px`，在 27 寸 2K（2560×1440，100% 系统缩放约 109 PPI）下中文小字阅读吃力；顶栏缩放按钮仅循环 `90% / 100% / 115%`。
2. **弹窗排版崩坏与视觉割裂**：
   - [sidebar_panel.cpp](../../../src/gui/sidebar_panel.cpp) 在研发模式外层压入 `WindowPadding=(0,0)` 与 `WindowBorderSize=0` 的作用域内调用 `BeginPopupModal("确认重置训练")`，导致样式泄漏、文字紧贴窗口边框。
   - [viewport_stage.cpp](../../../src/gui/viewport_stage.cpp) 在 `##VpToolbar` 压入 `ItemSpacing.y=0` 与小内边距的作用域内调用 `BeginPopup("##VpQuickPop")`，导致控件垂直挤压贴边；底栏相机下拉框也处于零内边距外层窗口内。
   - [theme.cpp](../../../src/gui/theme.cpp) 全局 `WindowRounding=0`、`WindowBorderSize=0`、`WindowPadding=(12,10)`，所有 ImGui Modal 均为无边框直角且内边距过紧。
   - [export_modal.cpp](../../../src/gui/export_modal.cpp) 格式卡片固定宽高下描述文案未换行导致溢出撞边；[status_bar.cpp](../../../src/gui/status_bar.cpp) 快捷键弹窗固定列宽下中文描述溢出。
   - 退出确认与替换未导出结果确认仍使用 Windows 原生白色 `MessageBoxW`，与暗房界面严重割裂。
3. **GUI 发起训练跳过保存路径，产物无自动留存**：
   - Studio 模式面板完全没有输出目录入口，点击「开始训练」直接开跑。
   - [training_session.cpp](../../../src/app/training_session.cpp) 的 `TrainingSession::startTraining()` 未读取 `output_path_`；`gui_entry.cpp` 未配置文件日志；Eval 指标只留在内存未写 `eval_summary.json`；检查点（`.gsckpt`）与成品（`.sog`/`.ply`）均未自动落盘，且 GUI 不支持从 `.gsckpt` 断点续训。
4. **日常操作摩擦**：Studio 模式下点击底部状态栏「日志」会强制切到完整研发专家模式（同时展开左右两侧大面板）；训练完成后右侧卡片缺少一键打开输出目录与快捷导出/续训入口。

---

## 2. 目标、非目标与反目标

### 目标
- **清晰舒适的 2K 排版与缩放**：保持“暗房深灰 + 矿物青”配色，整体抬高字号基准（正文 `16px`、辅文 `13.5px`、等宽 `14.5px`、标题 `22px`），提供 `85%–150%` 下拉缩放与 `Ctrl+=` / `Ctrl+-` / `Ctrl+0` 快捷键，同步校准各面板与卡片几何比例。
- **机制级防泄漏的深色弹窗体系**：所有模态框与弹出面板统一通过 `theme` 作用域辅助组件渲染，替换运行时白色 `MessageBoxW`，彻底修复现有弹窗的贴边、挤压与文字溢出。
- **可预期、防覆盖的训练启动与产物持久化**：右侧栏常驻输出目录；未显式确认目录或目录存在旧产物时弹出「开始训练配置」深色弹窗；与 headless 共享 `eval_summary.json`、检查点与导出逻辑，默认自动留存 `train.log`、`train_config.json`、`eval_summary.json`（含阶段历史与逐视角指标）、`checkpoint.gsckpt`（每 5,000 步原子覆写 + 完成/手动停止自动保存），完成时自动导出 `.sog`（有天空盒时同步导出 `*_with_background.sog`）。
- **GUI 断点续训**：支持在启动弹窗（自动识别输出目录内已有 `checkpoint.gsckpt`）或侧边栏显式选择 `.gsckpt` 继续训练。
- **更顺手的 Studio 体验**：底部日志/遥测面板独立开关，不绑定研发模式；训练完成后右侧卡片直接提供「打开输出目录」「导出模型」「继续训练」快捷操作。

### 非目标
- 不重做整体配色体系，不新增浅色主题。
- 不改变 `headless_runner` 与 `GSPLAT_DELIVERY_MODE=1`（`gs_train`）的外部 CLI 参数契约和交付输出行为。
- 不引入子进程驱动训练，保持进程内 `TrainingSession` 以维持共享显存实时渲染与 GT 对比。

### 反目标（出现即视为失败）
- 任何弹窗或模态框在 `85%`–`150%` 任意缩放档位下再次出现文字贴边、文字出框或控件重叠。
- 训练中途崩溃或手动点击「停止」后，日志或检查点因未刷新/非原子写入而损坏或丢失。
- 同一数据集多次试训时静默覆盖上一次的 `train.log` / `eval_summary.json` / `checkpoint.gsckpt`。
- 破坏 `windows-delivery`（`gs_train`）或 `windows-headless` 的编译与测试。

---

## 3. 工程约束

- **语言与平台**：Windows x64、C++23 / CUDA、Win32 + D3D11 + Dear ImGui（启用 FreeType 动态字号光栅化）+ ImPlot。
- **编译规范**：MSVC `/W4 /utf-8` 零新增警告；中文 Windows 环境使用 `chcp 65001` 与 `-DENABLE_COMPILER_CACHE=OFF`；路径转换统一走 `path_to_utf8` / `utf8_to_path` / `utf8_to_wstring`。
- **交付构建隔离**：`GSPLAT_DELIVERY_MODE=1` 构建（`gs_train`）不编译 `training_session.cpp` 且不生成 `eval_summary.json` 与 `.gsckpt`，共享模块需正确隔离非交付代码。
- **线程安全与显存边界**：GUI 渲染线程与 `TrainingSession` 的 `train_thread_` / `export_thread_` / `load_thread_` 并发运行，共享模型访问遵循现有 `model_mutex_` 与 `trainer_->model_access_mutex()` 锁序；文件日志挂接与卸载需在 `log` 模块互斥锁保护下完成。

---

## 4. 架构方案选择

### 考虑过的方案
1. **方案 A（已选定）：抽离共享运行产物层 + 统一深色模态/弹窗基础组件**
   - 抽取 `src/app/run_artifacts.{hpp,cpp}` 统一维护目录冲突检测、`eval_summary.json` 原子写入、检查点原子保存与多格式自动导出，`headless_runner` 与 `TrainingSession` 共用单一事实源；在 `base/log` 新增日志文件热挂接，在 `io/checkpoint_io` 新增毫秒级头部读取 `peek_checkpoint_info()`。
   - 在 `theme.{hpp,cpp}` 建立防样式泄漏的 `ModalScope` / `PopupScope`，拆出 `start_train_modal.{hpp,cpp}` 与 `confirm_modals.{hpp,cpp}`。
   - **取舍**：新增少量职责单一的源文件并轻度整理 `headless_runner.cpp` 的产物写入调用；换来 GUI 与 headless 产物零漂移、样式防泄漏机制化、核心后端逻辑可直接进 GoogleTest 单测。
2. **方案 B（未采用）：最小侵入式原地修补**
   - 不动 `headless_runner.cpp`，在 `training_session.cpp` 另写一份 JSON/检查点/导出逻辑，各弹窗调用点各自手动补 padding 与换行。
   - **未采用原因**：会产生两套重复且易漂移的产物序列化代码，后续新增弹窗仍可能复发样式泄漏，且 `sidebar_panel.cpp` / `gui_entry.cpp` 会继续膨胀。
3. **方案 C（排除）：GUI 拉起 headless 子进程**
   - **排除原因**：无法实现同进程 CUDA 显存实时视口渲染、即时暂停与 GT 对比。

---

## 5. 详细设计

### 5.1 排版字号、缩放体系与布局比例校准

#### 基础字号与风格常量（`src/gui/theme.hpp` / `src/gui/theme.cpp`）
- 抬高逻辑基础字号（100% 缩放、96 DPI 基准，ImGui + FreeType 随 `FontScaleMain = dpi_scale * ui_scale_multiplier` 动态重光栅化）：
  - `kFontSizeTitle`: `19.0f -> 22.0f`
  - `kFontSizeBody`: `14.0f -> 16.0f`
  - `kFontSizeMono`: `13.0f -> 14.5f`
  - `kFontSizeSmall`: `12.0f -> 13.5f`（全局最低字号 `>= 13.5px`，消除 12px 极小中文）
  - `kpiTile` 数值字号：`15.5f -> 17.5f`；`telemetry_dock` 性能卡数值字号：`16.5f -> 18.5f`。
- 微调基础控件内边距与间距，使 16px 字号下按钮、输入框、表格有充足呼吸感：
  - `FramePadding`: `(9.0f, 5.5f) -> (10.0f, 6.0f)`
  - `CellPadding`: `(6.0f, 4.0f) -> (7.0f, 5.0f)`
  - `ItemSpacing`: `(8.0f, 7.0f) -> (8.0f, 8.0f)`
  - `ScrollbarSize`: `6.5f -> 8.0f`

#### 缩放档位、顶栏下拉与快捷键（`title_bar.cpp` / `app_context.cpp` / `gui_entry.cpp` / `ui_state.{hpp,cpp}`）
- 支持 6 个标准档位：`0.85f`（85%）、`1.00f`（100%）、`1.15f`（115%）、`1.25f`（125%）、`1.40f`（140%）、`1.50f`（150%）。
- `UiState::ui_scale_multiplier` 合法范围扩展为 `[0.85f, 1.50f]`（默认 `1.00f`），`sync_dpi_scale` 总缩放上限放宽至 `3.0f`（支持高 DPI 屏幕叠加 150% 缩放）。
- 顶栏右侧原 `100%` 循环按钮改为简洁下拉按钮（显示当前百分比 + 小下拉指示，点击弹出 `PopupScope` 菜单直接勾选 6 个档位，并标注当前档位与快捷键提示）。
- 新增全局快捷键（无文本输入且无模态弹窗时生效）：
  - `Ctrl + =` / `Ctrl + KeypadAdd`：步进到下一更大缩放档位（弹 Toast 提示当前百分比）。
  - `Ctrl + -` / `Ctrl + KeypadSubtract`：步进到下一更小缩放档位。
  - `Ctrl + 0` / `Ctrl + Keypad0`：重置为 `100%`。
- 命令面板同步增加「放大界面」「缩小界面」「重置界面缩放 (100%)」条目；快捷键速查表同步补充。

#### 适配 16px 的面板与容器尺寸校准
- 默认逻辑尺寸按约 +12%~15% 校准（用户拖拽后的持久化值仍保留，仅提升下限与默认值）：
  - `top_bar_h`: `42*dpi -> max(46*dpi, ImGui::GetFrameHeight() + 14*dpi)`
  - `status_bar_h`: `26*dpi -> max(30*dpi, ImGui::GetTextLineHeight() + 12*dpi)`
  - `left_outliner_width`: 默认 `232 -> 252`（范围 `220..380`）
  - `studio_inspector_width`: 默认 `292 -> 332`（范围 `290..460`）
  - `lab_inspector_width`: 默认 `338 -> 380`（范围 `330..560`）
  - `bottom_dock_height`: 默认 `196 -> 220`（范围 `160..460`）
- 检查并消除写死像素高度导致的文字裁剪：
  - `sidebar_panel.cpp` 底部 Studio 训练状态卡高度不再死算 `192*dpi`，改为根据内容动态测量或给出带安全余量的计算（包含训练完成后新增快捷操作行）。
  - `viewport_stage.cpp` 欢迎页最近项目行高 `44*dpi -> max(48*dpi, line_h * 2 + 16*dpi)`、拖放区高度 `112*dpi -> 124*dpi`、异步加载卡片高度 `136*dpi -> max(152*dpi, ...)`。
  - `command_palette.cpp` 宽度 `520*dpi -> 580*dpi`，行高 `max(32*dpi, ImGui::GetTextLineHeight() + 12*dpi)`。

---

### 5.2 统一深色模态框与弹出面板基础层

#### 机制级防样式泄漏组件（`src/gui/theme.hpp` / `src/gui/theme.cpp`）
新增两个薄封装：
1. **`theme::beginModal(const char* popup_id, bool* p_open, float preferred_width, float dpi, ImGuiWindowFlags extra_flags = 0)`** 与 **`theme::endModal()`**：
   - 在 `BeginPopupModal` 前统一居中并限制最大尺寸：宽度 `min(preferred_width * dpi, vp->Size.x * 0.90f)`，高度约束 `max_h = vp->Size.y * 0.88f`（通过 `SetNextWindowSizeConstraints` 实现，避免超高缩放或小窗口下弹窗超出屏幕无法点底部按钮）。
   - 显式 `PushStyleVar` 覆盖全部可能被父窗口污染的样式：`WindowPadding(22*dpi, 18*dpi)`、`WindowRounding(10*dpi)`、`WindowBorderSize(1.0f)`、`ItemSpacing(10*dpi, 9*dpi)`、`FramePadding(10*dpi, 6*dpi)`、`CellPadding(8*dpi, 6*dpi)`。
   - 显式 `PushStyleColor`：`WindowBg / PopupBg = kBgElevated`、`TitleBg / TitleBgActive = kBgSurface`、`Border = kBorderStrong`。
   - 若窗口打开，在背景绘制统一 `drawFloatingShadow` 与顶部 1px 高光线；`endModal()` 成对弹出所有 StyleVar/StyleColor（无论 `beginModal` 返回 true 或 false，调用方按统一约定配对，或用 RAII `ModalScope` 确保零遗漏）。
2. **`theme::beginStyledPopup(const char* popup_id, float dpi, ImGuiWindowFlags flags = 0)`** 与 **`theme::endStyledPopup()`**：
   - 显式覆盖 `WindowPadding(12*dpi, 10*dpi)`、`ItemSpacing(8*dpi, 7*dpi)`、`PopupRounding(8*dpi)`、`PopupBorderSize(1.0f)`、`PopupBg = kBgElevated`、`Border = kBorderStrong`。
   - 彻底免疫外层容器的 `WindowPadding=(0,0)`、`ItemSpacing.y=0` 泄漏。

#### 既有弹窗逐项修复清单
- **确认重置弹窗**：从 `##RightInspector` 窗口内部迁出，改为设置 `ctx.show_reset_confirm_modal = true`，在 `gui_entry.cpp` 顶层由 `confirm_modals.cpp` 通过 `theme::beginModal` 渲染（固定合理宽度 `440*dpi`，`TextWrapped` 清晰排版）。
- **视口快捷参数弹窗（`##VpQuickPop`）**：改用 `theme::beginStyledPopup`，控件宽度扩大至 `180*dpi`，并显式恢复垂直间距，消除文字和控件挤压。
- **底栏相机选择器（`##CamSelect`）**：在 `theme::beginCombo` 弹出下拉列表前显式恢复标准 `WindowPadding` 与 `ItemSpacing`（并在 `drawCameraPickerPopup` 内对内部列表保留适当内边距），彻底解决零内边距泄漏。
- **顶栏打开/导出/缩放下拉菜单**：统一走 `theme::beginStyledPopup`。
- **导出模型弹窗（`export_modal.cpp`）**：
  - 改用 `theme::beginModal`，首选宽度 `600*dpi`。
  - 两张格式卡片（PLY / SOG）动态计算换行后描述文本高度（`CalcTextSize(desc, nullptr, false, card_inner_w)`），卡片高度取两卡最大值并留上下 `12*dpi` 内边距；绘制描述文本时使用 `dl->AddText(font, font_size, pos, col, desc, nullptr, card_inner_w)` 真正自动换行 + 裁剪矩形保护，杜绝文字冲出卡片边框。
  - 表格中“光照格式”和“天空背景”右侧说明全部改为 `ImGui::TextWrapped`，避免撑破弹窗或贴右边框。
- **快捷键速查弹窗（`status_bar.cpp`）**：
  - 改用 `theme::beginModal`，首选宽度 `620*dpi`。
  - 表格改用 `ImGuiTableFlags_SizingStretchProp`（左列快捷键固定 `180*dpi`，右列描述 `WidthStretch` 并使用 `ImGui::TextWrapped`），表行加舒适垂直内边距。
- **替换全部运行时 `MessageBoxW`（`confirm_modals.{hpp,cpp}`）**：
  - **退出确认弹窗**：`D3D11Host::on_close_check_` 回调在需要确认时（训练中 / 暂停中 / 导出中 / 存在未导出且未自动保存的结果）返回 `false` 并置位 `ctx.show_close_confirm_modal = true`。
    - 若当前正在训练或暂停：弹窗提示当前进度，若自动保存检查点已开启则明确告知「停止后将自动保存检查点并刷新日志」，提供「取消」与「停止并退出」；点击「停止并退出」后触发 `session.stopTraining()`，待训练线程收尾落盘完成（显示简短“正在保存检查点并退出...”状态）后自动设置 `ctx.confirmed_close = true` 并调用 `host.requestClose()`。
    - 若正在导出：提示「取消」与「中止并退出」。
    - 若存在未导出结果：提示是否已保存检查点（若已保存则说明位置），提供「先去导出」「直接退出」「取消」。
  - **替换未导出场景确认弹窗**：`GuiAppContext::openDataset` / `openFile` / 拖放文件在 `session.hasUnexportedResult()` 时，不再弹系统白框，而是暂存 `PendingSceneAction`（包含动作类型与路径列表）并打开深色确认弹窗；用户确认后执行挂起动作，取消则清空。
  - *注：D3D11 窗口创建之前的致命初始化错误（GPU 预检失败 / D3D11 创建失败）保留系统 `MessageBoxW`，因为此时尚无图形上下文。*

---

### 5.3 共享运行产物层、日志挂接与检查点头部预览

#### 1. `src/base/log.{hpp,cpp}` — 运行日志文件热挂接
新增两个线程安全接口：
- `Status set_log_file(const std::filesystem::path& log_file, bool truncate = true)`：在 `st.mutex` 下先 flush & close 旧文件，再创建父目录并打开新文件（GUI 每次新训练传 `truncate = true`，续训同一目录传 `truncate = false` 追加）；不修改 `min_level`、`delivery_mode` 和内存环形 `history`。
- `void close_log_file()`：flush 并关闭当前文件流（此后日志继续正常输出到内存缓冲与控制台）。
- 额外注意：当前 `log.cpp:89-95` 仅在 `!delivery || force_console || lvl >= Warn` 时写文件；GUI 模式下 `delivery_mode = false`，所有 `Info/Warn/Error/Critical` 均实时写入并 flush。

#### 2. `src/io/checkpoint_io.{hpp,cpp}` — 毫秒级检查点头部预览
新增结构体与函数：
```cpp
struct CheckpointHeaderInfo {
  uint32_t version = 0;
  int iteration = 0;
  uint64_t splat_count = 0;
  int num_sb_lobes = 0;
  float scene_scale = 1.0f;
  OrientedCropBox cropbox{};
  TrainConfig config{};
};

Result<CheckpointHeaderInfo> peek_checkpoint_info(const std::filesystem::path& path);
```
- 仅顺序读取文件头部（28B 基础头 + 61B CropBox + 4B `cfg_len` + `cfg_json`），不读高斯张量与优化器缓冲区，不调用 CUDA。
- 校验 `kCkptMagic`、版本（v1 / v2）、`cfg_len <= file_size` 且 `cfg_len <= 4 MiB`，解析 `train_config_from_json`，耗时 `< 1 ms`。
- 供启动确认弹窗检测旧检查点、或用户手动选择 `.gsckpt` 续训时实时显示 `Iter X / Y · N 高斯` 摘要。

#### 3. `src/app/run_artifacts.{hpp,cpp}` — GUI 与 Headless 共享产物管线
统一封装以下数据结构与函数（非交付专用逻辑以 `#ifndef GSPLAT_DELIVERY_MODE` 隔离）：

- **`RunPersistenceOptions`**：
  ```cpp
  struct RunPersistenceOptions {
    bool save_log_and_config = true;
    bool save_eval_summary = true;
    bool save_checkpoint = true;
    int checkpoint_every = 5000;          // 0 = 仅在完成/手动停止时保存
    bool auto_export_sog = true;
    bool auto_export_ply = false;
    bool export_background_variants = true;
  };
  ```
- **`OutputDirInspection` 与 `inspect_output_dir(const std::filesystem::path& dir)`**：
  - 扫描目标目录内是否存在以下产物：`train.log`、`train_config.json`、`eval_summary.json`、`checkpoint.gsckpt`、以及任意 `.ply`/`.sog` 文件。
  - 若存在 `checkpoint.gsckpt`，自动调用 `peek_checkpoint_info()` 填充 `std::optional<CheckpointHeaderInfo> checkpoint_info` 及可能的错误说明 `checkpoint_error`。
- **`make_timestamped_run_dir(const std::filesystem::path& base_dir)`**（工程决策：防嵌套兄弟目录）：
  - 若 `base_dir.filename()` 已符合 `run_YYYYMMDD_HHMMSS`（或其 `_NN` 后缀）命名规则，自动取 `base_dir.parent_path()` 作为基准根目录，避免多次重跑嵌套出 `run_.../run_.../`；否则直接使用 `base_dir`。
  - 生成 `<root> / "run_YYYYMMDD_HHMMSS"`；若同秒已存在，追加 `_01`、`_02`... 直至目录不存在。
- **`clean_run_artifacts_for_overwrite(...)`**（工程决策：安全定向清理）：
  - 当用户在冲突弹窗明确选择「覆盖当前目录」时，在启动前仅删除已知运行状态文件：`train.log`、`train_config.json`、`eval_summary.json`、`checkpoint.gsckpt`，以及本次目标命名的 `<stem>.sog`、`<stem>_with_background.sog`、`<stem>.ply`、`<stem>_with_background.ply`。
  - 绝不删除目录内其他无关的 `.ply`/`.sog` 或用户自建文件，且若传入的 `resume_checkpoint_path` 位于该目录内则跳过不删，防止混合旧状态又杜绝误删用户资产。
- **`read_eval_history_from_json(const std::filesystem::path& path, int max_iter_inclusive)`**（工程决策：续训 Eval 历史连续）：
  - 同目录续训启动时读取已有 `eval_summary.json` 中的 `history` 数组（保留 `iter <= start_iter` 的记录；若缺失 `history` 但顶层含单次有效 eval 且 `iterations <= start_iter` 则补入该点），用于回填 `TrainingSession::eval_history_` 并在后续刷新 `eval_summary.json` 时合并写出；若文件不存在或损坏则记警告并从空历史开始，不阻塞续训。
- **`sanitize_output_stem(std::string stem)`**：
  - 与现行 `headless_runner` / `export_modal` 一致的文件名非法字符清理逻辑（空串回退 `"splats"`）。
- **`log_eval_summary(std::string_view prefix, const EvalSummary& ev)`** 与 **`append_eval_summary_json(nlohmann::json& j, const EvalSummary& ev)`**：
  - 从 `headless_runner.cpp` 提升到 `run_artifacts`，`headless_runner` 与 `TrainingSession` 直接复用，保证指标字段与格式完全一致。
- **`write_eval_summary_json(...)`**：
  - 写入完整 `eval_summary.json`（先写 `.tmp` 再原子替换），包含全部既有 headless 顶层字段与 `per_view` 明细，并支持附带 `status`（`"in_progress"` / `"completed"`）和 `history` 数组（每次阶段 Eval 的 `{iter, mean_psnr, mean_ssim, mean_l1, mean_flip, mean_flip_p95, mean_lpips, mean_dists, mean_depth_mae_m, mean_hole_ratio_95}`）。
- **`write_resumable_checkpoint_atomic(...)`**：
  - 从 `headless_runner.cpp` 提升并复用，同步 `trainer.stream()`、导出优化器与外观状态快照，调用 `save_checkpoint`（其内部已通过 `.tmp` + `MoveFileExW` 原子落盘）。
- **`export_model_artifacts(...)`**：
  - 根据勾选的格式（`SOG` / `PLY`）与 `export_background_variants` 导出 `<stem>.<ext>`，且在 `has_background` 时同步导出 `<stem>_with_background.<ext>`，返回导出成功的文件列表。

---

### 5.4 `TrainingSession` 运行持久化、自动导出与断点续训

#### 启动接口扩展（`src/app/training_session.{hpp,cpp}`）
新增：
```cpp
struct TrainingLaunchOptions {
  std::filesystem::path output_dir;              // 本次实际写入目录（非空）
  RunPersistenceOptions persistence{};           // 自动留存开关
  std::filesystem::path resume_checkpoint_path;  // 非空则从该检查点续训
  bool append_log = false;                       // 同目录续训时追加 train.log
};

struct RunCompletionSummary {
  bool completed = false;
  SessionState end_state = SessionState::Idle;
  int final_iter = 0;
  int total_iters = 0;
  std::filesystem::path output_dir;
  std::filesystem::path checkpoint_path;
  std::filesystem::path eval_summary_path;
  std::vector<std::filesystem::path> exported_files;
  std::vector<std::string> warnings;             // 非致命落盘警告（如权限不足/磁盘满）
};
```
- `TrainingSession::startTraining(const TrainingLaunchOptions& launch, std::string& error_out)`（保留无参重载或内部统一走 `launch`）。
- 同步在 `TrainingStats` 中增加 `std::string finalizing_stage;`（例如 `"正在运行最终评估..."` / `"正在保存检查点..."` / `"正在自动导出 SOG..."`），让用户在训练收尾写盘期间清楚看到当前进度而非误以为卡死。
- 当加载数据集成功时，将 `output_name_` 默认设为 `sanitize_output_stem(path_to_utf8(data_path_.filename()))`（回退 `"splats"`），使自动导出文件天然命名为 `<场景名>.sog` 与 `<场景名>_with_background.sog`。
- **`output_path_` 生命周期与数据集切换（工程决策）**：
  - 每次实际启动训练时（包括选择了「新建时间戳子目录」），将 `session.outputPath()` 与 `last_run_output_dir_` 同步更新为本次实际落盘目录，使侧边栏「打开目录」、`ExportModal` 默认目录与下次续训自然指向最新一次运行；再触发「新建时间戳子目录」时由 `make_timestamped_run_dir()` 自动识别 `run_*` 末级并在父目录平级新建。
  - 加载**不同数据集**时（`clearLoadedScene()` / `consumeCompletedLoad()`），总是将 `output_path_` 重置为 `<新数据集>/output` 并清空 `ctx.output_dir_confirmed_for_scene` 与 `ctx.resume_ckpt_path`（命令行启动时显式传入的 `--output-path` 仅保留给首个加载的数据集，随后清除跨场景粘性），杜绝将旧场景输出目录或检查点带入新场景。

#### `train_thread_` 完整生命周期
1. **预检查与目录准备**：
   - 创建 `launch.output_dir`；若失败直接终止启动并暴露明确错误，不静默降级。
   - 若 `save_log_and_config`：调用 `log::set_log_file(output_dir / "train.log", !launch.append_log)`，通过 RAII 守卫确保线程任意路径退出时自动 `log::flush()` + `log::close_log_file()`。
   - 立即写入本次实际配置快照 `output_dir / "train_config.json"`，并在日志中输出场景策略摘要（对齐 `headless_runner`）。
2. **全新初始化 vs 检查点续训**：
   - 若 `resume_checkpoint_path` 非空：
     - 加载检查点 `load_checkpoint(resume_checkpoint_path)`，校验高斯数非空；校验 `cfg_snap.iterations > ckpt->iteration`（若不满足直接报错退出，启动弹窗也会提前拦截）。
     - 强制同步结构一致性与数据能力边界：令 `cfg_snap.sb_lobes = ckpt->model.num_sb_lobes`，沿用检查点的 `cropbox` 与 `skybox.locked_closed_black`（与 `headless_runner.cpp:426-439` 一致），并按当前数据集能力裁剪 `use_mask` / `use_depth_loss` / `use_normal_loss` / `crop_to_cropbox`；将 `ref_las_xyz = &pts_xyz_snap` 传入 `tr->init(...)`；调用 `tr->restore_from_checkpoint(*ckpt)`。
     - `start_iter = tr->start_iteration()`；初始化 `current_iter_ = start_iter`；若同目录续训且存在旧 `eval_summary.json`，通过 `read_eval_history_from_json(..., start_iter)` 回填先前的 `eval_history_` 与历史数组；日志记录续训起点、活跃高斯数以及优化器/外观状态恢复情况。
   - 若全新训练：`init_from_points(...)`，`start_iter = 0`。
3. **训练循环与实时落盘**：
   - 构建完整随机帧序列 `schedule[0..iterations)`，仅将 `schedule[start_iter..iterations)` 入队 `prefetcher`（与 `Trainer::run` 完全一致），循环 `for (int it = start_iter; it < cfg_snap.iterations; ++it)`。
   - 每跨越 10% 进度桶记录一条 `Iter X/Y (Z%) | loss=... | splats=...` 里程碑日志到 `train.log`（对齐 headless）。
   - **阶段 Eval**（每 5,000 步且 `completed_it < iterations` 且 `val_cam_snap > 0`）：
     - 运行 `evaluate()`，用共享 `log_eval_summary` 写详细日志，更新 GUI 曲线历史。
     - 若 `save_eval_summary`：原子写入/刷新 `output_dir / "eval_summary.json"`（包含本次完整 `per_view` + 迄今全部 `history`）。
   - **定时检查点**（`save_checkpoint && checkpoint_every > 0 && completed_it % checkpoint_every == 0 && completed_it < iterations`）：
     - 更新 `finalizing_stage` 提示（短暂），调用 `write_resumable_checkpoint_atomic(output_dir / "checkpoint.gsckpt", ...)`；写盘失败记警告日志并写入 `warnings`，不中断训练主循环。
4. **正常完成（达到 `iterations`）**：
   - 顺序执行（与 `headless_runner` 严格一致）：
     1. 最终评估 `evaluate()` → 记录详细日志 → 若 `save_eval_summary` 原子写入最终 `eval_summary.json`（`status = "completed"`）。
     2. 若启用 `crop_to_cropbox && cropbox.enabled`，执行 `apply_cropbox_roi()`。
     3. 若 `save_checkpoint`，原子保存最终 `output_dir / "checkpoint.gsckpt"`。
     4. 若 `auto_export_sog || auto_export_ply`，调用 `export_model_artifacts(...)` 导出 `<stem>.sog`/`.ply`（有天空盒且开启 `export_background_variants` 时同步导出 `*_with_background` 版）。
   - 若成功导出了至少一个模型文件，置 `has_unexported_result_ = false`（关闭程序时不再反复追问“尚未导出”）；否则置 `true`。
   - 写入 `RunCompletionSummary` 供主线程消费并弹出带 **「打开输出目录」** 按钮的 Toast。
5. **中途手动停止（`stop_requested_` 且 `current_iter_ > start_iter`）**：
   - 不执行自动导出 `.sog`/`.ply`。
   - 若 `save_checkpoint`：原子保存 `output_dir / "checkpoint.gsckpt"`（确保中途进度安全落地，日志明确记录路径）。
   - 保留已写入的 `train.log`、`train_config.json` 与已跑出的 `eval_summary.json`。
   - 置 `has_unexported_result_ = true`，记录 `last_saved_checkpoint_path_` 与 `RunCompletionSummary`，主线程弹出提示 Toast（如“训练已停止并保存检查点” + 「打开输出目录」按钮）。

---

### 5.5 GUI 启动训练、冲突处理、断点续训与 Studio 顺手度

#### 1. 右侧栏常驻输出目录与续训摘要（`sidebar_panel.cpp` / `params_panel.cpp`）
- **Studio 模式数据集面板**：在「输入场景」卡片下方新增紧凑的 **「输出与留存」** 区块：
  - 显示当前输出路径（中间省略 + 悬停完整路径）；右侧提供「浏览选目录」「打开目录（目录存在时可用）」「留存与续训设置（齿轮图标，直接打开配置弹窗）」三个轻量操作。
  - 若当前关联了待续训的 `.gsckpt`，显示一行清晰提示（如 `续训起点: checkpoint.gsckpt · Iter 15,000` + 一键清除按钮）。
  - 底部用一行柔和辅文摘要当前自动留存策略（如 `自动保存: 日志 · Eval · 每 5k 步检查点 · SOG`），训练中锁定修改但「打开目录」始终可点。
- **研发模式第 1 页（RunData）**：与 Studio 共享同一份 `session.outputPath()`、`ctx.run_prefs` 与 `ctx.resume_ckpt_path`，新增「打开运行与留存设置」快捷入口。

#### 2. 「开始训练配置」深色弹窗（`src/gui/start_train_modal.{hpp,cpp}`）
- **触发规则**（点击「开始训练」、按 `Space`、或通过命令面板启动时统一走 `ctx.requestStartTraining()`）：
  - **直接开跑**条件：同时满足 ① 当前数据集已显式确认过输出目录（`ctx.output_dir_confirmed_for_scene == true`）、② 目标目录经 `inspect_output_dir()` 检测无已有训练产物冲突、③ 若设置了续训检查点则步数校验通过。
  - **其余情况**（首次启动未显式确认目录、目录已有旧产物、或续训步数需要调整）：打开 `StartTrainingModal`。
  - 用户也可随时点击侧边栏齿轮按钮手动打开该弹窗修改保存偏好或选择续训检查点。
- **弹窗内容结构**（使用 `theme::beginModal`，首选宽度 `600*dpi`）：
  1. **输出目录选择区**：路径输入框 + 「浏览」按钮 + 「打开」按钮；路径变化时即时执行轻量目录探测（`inspect_output_dir`）。
  2. **目录冲突提示卡（仅当检测到旧产物时显示）**：
     - 列出已有关键文件（例如 `train.log · eval_summary.json · checkpoint.gsckpt (Iter 15,000 · 1.24M 高斯)`）。
     - 提供单选处理方式：
       - **新建时间戳子目录**（实时预览实际路径如 `.../run_20261217_201500`，默认选中项）
       - **从该目录检查点续训**（当检测到有效 `checkpoint.gsckpt` 时显示，选中后自动锁定续训该文件并复用当前目录追加日志；若 `ckpt.iteration >= cfg.iterations` 则提示并将目标步数可编辑输入框高亮出来供调大）
       - **覆盖当前目录**（带醒目警示文案：将清理该目录内旧的 `train.log`、`train_config.json`、`eval_summary.json`、`checkpoint.gsckpt` 及同名导出文件，不删除其他无关文件）
  3. **续训检查点行（可选）**：允许用户手动浏览选择任意 `.gsckpt`（支持跨目录或同目录续训），通过 `peek_checkpoint_info()` 实时展示 `Iter X / 目标 Y · N 高斯` 摘要。
     - **检查点参数还原与步数延长规则（已确认）**：
       - 一旦选中续训检查点（无论是冲突卡内选择“从该目录检查点续训”，还是手动浏览选择 `.gsckpt`），**自动将检查点内保存的 `TrainConfig`（含 `test_every` / `eval_all` 验证划分、`sb_lobes`、`use_skybox` 与全部超参，按当前数据集监督能力裁剪）还原到当前会话配置**，与 headless `--checkpoint` 对齐，防止验证集划分漂移或结构参数不一致。
       - 弹窗同时显示目标总步数输入框（当 `ckpt.iteration >= cfg.iterations` 时高亮提示并给出建议值如 `ckpt.iteration + 10000`）；**在续训弹窗里调大总步数时，仅修改 `cfg.iterations`，不联动缩放 `stop_refine` / `grow_until_iter` 等日程**（即默认执行纯精调，不重新触发 MRNF 致密化生长；如研发需要重开致密化，选完检查点后可在研发模式参数页手动调整）。
       - 若用户在选完检查点后又取消勾选/清除续训检查点，恢复选择检查点前的 GUI 参数快照（避免误选一次检查点把用户原先调好的参数冲掉）。
  4. **自动留存设置区**（修改后自动持久化到 `ui_state.json`）：
     - 开关行 1：`训练日志与参数快照 (train.log + train_config.json)`
     - 开关行 2：`验证评估报告 (eval_summary.json，实时更新)`
     - 开关行 3：`自动保存检查点 (checkpoint.gsckpt)` + 同行右侧数字框 `每 N 步`（默认 `5000`，`0` 表示仅完成/停止时保存）
     - 开关行 4：`完成后自动导出` → 两个勾选/开关 `压缩 SOG (.sog)`（默认开）、`标准 PLY (.ply)`（默认关）
     - 开关行 5（缩进子项，仅任一自动导出开启时可交互）：`场景含天空盒时同步导出 _with_background 版本`（默认开）
  5. **底部操作栏**：左侧简要提示实际写入目录，右侧「取消」+ 主色按钮「开始训练」（续训模式下显示「从 Iter X 继续训练」）。

#### 3. 训练完成/停止后的右侧快捷操作与收尾反馈
- 训练状态为 `Completed` 或 `Stopped` 且 `last_run_output_dir` 非空时，在右侧底部训练卡片内操作行下方（或紧凑扩展行）显示快捷按钮：
  - **「打开输出目录」**（直达本次运行文件夹）
  - **「导出模型」**（打开修复后的 `ExportModal`，默认路径指向本次输出目录）
  - 当存在刚保存的 `checkpoint.gsckpt` 且未达到或想延长训练步数时，提供 **「从检查点续训」** 快捷按钮（打开 `StartTrainingModal` 并预填该检查点）。
- 训练处于收尾写盘阶段（`finalizing_stage` 非空）时，状态徽章与进度条下方明确显示当前收尾步骤（如 `正在自动导出 SOG...`），避免用户误以为程序卡住。

#### 4. 底部日志/遥测面板独立开关（`gui_entry.cpp` / `status_bar.cpp` / `telemetry_dock.cpp`）
- 在 `GuiAppContext` 与 `UiState` 中新增 `bool bottom_dock_open = false;`。
- 底部面板显示条件改为：`want_bottom = !ctx.zen_mode && ctx.bottom_dock_open;`（不再要求 `ctx.lab_mode == true`！）。
- 点击底部状态栏「日志」按钮或按 `` ` `` 快捷键：
  - 若底部面板当前未打开，或当前不在日志页：打开 `bottom_dock_open = true` 并切到 `bottom_dock_tab = 2`（日志），**保持当前 Studio 模式不变**（不强行打开左侧大纲与右侧研发参数页）。
  - 若底部面板已打开且当前就是日志页：收起 `bottom_dock_open = false`。
- 切换 `ctx.lab_mode` 时：进入研发模式自动置 `bottom_dock_open = true`（若当前未开）；退出研发模式收起 `bottom_dock_open = false`。
- 底部面板标签栏最右侧增加轻量关闭图标按钮（`×`），在 Studio 模式下点一下即可收起。
- 底部日志工具栏新增一个轻量图标按钮 **「打开日志文件目录」**（仅当当前会话存在 `train.log` 所在目录时显示），方便快速外部查看完整日志。

#### 5. `UiState` 持久化字段扩展（`src/gui/ui_state.{hpp,cpp}`）
新增持久化字段（向后兼容旧 `ui_state.json`，缺失字段回退默认值）：
- `ui_scale_multiplier`: 放宽校验至 `[0.85f, 1.50f]`
- `bottom_dock_open`: `bool`（默认 `false`）
- `run_save_log_and_config`: `bool`（默认 `true`）
- `run_save_eval_summary`: `bool`（默认 `true`）
- `run_save_checkpoint`: `bool`（默认 `true`）
- `run_checkpoint_every`: `int`（默认 `5000`，范围 `[0, 500000]`）
- `run_auto_export_sog`: `bool`（默认 `true`）
- `run_auto_export_ply`: `bool`（默认 `false`）
- `run_export_background_variants`: `bool`（默认 `true`）

---

## 6. 留给实施阶段的局部自由度

以下细节不改变产品行为，由实施计划与编码阶段按实际效果决定：
- `theme::ModalScope` / `theme::PopupScope` 的具体 C++ 类名与 RAII 签名细节。
- `StartTrainingModal` 内部两列/单列表格微调间距与控件对齐像素值。
- 冲突检测在路径输入时的防抖策略（仅当文本变更或点击浏览时触发 `inspect_output_dir`，不每帧轮询文件系统）。
- `sidebar_panel.cpp` 底部训练卡片高度是采用自适应高度还是根据是否有快捷按钮行动态计算。

---

## 7. 验证与测试策略

1. **单元测试（`geosunsplat_tests`）**：
   - `base/log`：`set_log_file` / `close_log_file` 实时落盘、截断与追加模式、卸载后不再写文件且内存历史不丢失。
   - `io/checkpoint_io`：`peek_checkpoint_info` 正确读取 v2 检查点步数、高斯数、SB lobes、CropBox 与配置；对截断文件/错误 magic 返回明确错误。
   - `app/run_artifacts`：`inspect_output_dir` 准确识别各类旧产物与检查点摘要；`make_timestamped_run_dir` 防重名；`write_eval_summary_json` 原子输出与 headless 一致的 JSON 字段与 `history` 数组。
   - `ui_state` / `TrainingSession`：缩放范围 `[0.85, 1.50]` 与 `RunPersistenceOptions` 序列化回读；续训调度切片 `start_iter..iterations` 边界校验。
2. **多预设编译验证（Windows x64，`/W4` 无新增警告）**：
   - `windows-release`（GUI + headless）
   - `windows-headless`
   - `windows-delivery`（`gs_train`）
   - `build-tests` + `ctest --test-dir build-tests --output-on-failure`
3. **GUI 实机验证**：
   - 启动 `build-windows-release\GeosunSplat.exe`，分别检查 `100%`、`115%`、`125%`、`150%` 缩放下全部界面与弹窗（开始训练配置、目录冲突提示、导出模型、快捷键速查、确认重置、退出确认、视口快捷参数、相机下拉框），确认零文字贴边/溢出。
   - 使用实景测试数据集走通：首次点击开始训练弹窗选目录 → 训练中实时生成 `train.log` / `train_config.json` / 阶段 `eval_summary.json` / 定时 `checkpoint.gsckpt` → 手动停止自动保存检查点 → 再次启动自动识别冲突并选择「从检查点续训」跑满 → 自动写入最终 `eval_summary.json`、`checkpoint.gsckpt` 与 `.sog`（及 `_with_background.sog`）→ 点击「打开输出目录」验证产物完整。
