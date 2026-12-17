# GeosunSplat GUI 交互打磨、弹窗体系与训练产物自动留存 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 全面升级 `GeosunSplat` 的 2K 字体排版与缩放、建立防样式泄漏的统一深色弹窗体系（替换运行时白色 `MessageBoxW`），并打通 GUI 发起训练的路径确认、防覆盖冲突处理、与 headless 一致的自动落盘（日志/参数快照/实时 Eval/定期与停止检查点/完成自动导出 SOG）以及 GUI 断点续训和独立日志面板体验。

**Architecture:** 后端采用共享运行产物层（`base/log` 文件热挂接 + `io/checkpoint_io` 毫秒级头部预览 + `app/run_artifacts` 统一维护冲突探测、`eval_summary.json`、检查点与多格式导出），让 `headless_runner` 与 `TrainingSession` 共享单一事实源；前端在 `theme` 建立 `ModalScope` / `PopupScope` 统一收口样式与阴影，拆出 `start_train_modal` 与 `confirm_modals`，同步校准 16px 基准字号下的全部既有弹窗与布局比例。

**Tech Stack:** C++23, CUDA, Win32, D3D11, Dear ImGui (FreeType), ImPlot, nlohmann_json, GoogleTest / CTest, CMake + Ninja (Windows x64 MSVC).

**Spec:** `docs/superpowers/specs/2026-12-17-gui-ux-and-run-persistence-design.md`

## Global Constraints

- Windows x64 MSVC `/W4 /utf-8` 零新增警告；配置与编译前必须执行 `chcp 65001` 且使用 `-DENABLE_COMPILER_CACHE=OFF`（参考 `scripts/build-windows-release.cmd`）。
- 文件路径在 UTF-8 `std::string` 与 `std::filesystem::path` 之间统一使用 `path_to_utf8` / `utf8_to_path` / `utf8_to_wstring`。
- `GSPLAT_DELIVERY_MODE=1`（`windows-delivery` / `gs_train`）不编译 `training_session.cpp` 且不产出 `eval_summary.json` 与 `.gsckpt`，共享模块必须用 `#ifndef GSPLAT_DELIVERY_MODE` 正确隔离非交付代码。
- 保持“Optical Neutral Darkroom × LiDAR Mineral Cyan”既有深色配色体系，不新增浅色主题，不引入子进程训练，不破坏 headless CLI 外部参数契约。
- 任何弹窗与模态框不得继承父容器的 `WindowPadding=(0,0)` / `ItemSpacing.y=0`，在 `85%`–`150%` 缩放下均不得出现文字贴边或溢出。
- 非致命落盘异常不得静默掩盖；启动前目录创建失败或续训步数非法必须直接暴露明确错误。

## Review Focus

- **含中文路径（UTF-8 非 ASCII 路径）下的全链路文件读写**：`log::set_log_file`、`peek_checkpoint_info`、`inspect_output_dir`、`write_eval_summary_json`、`clean_run_artifacts_for_overwrite` 在中文目录名下均应正常工作（测试固定于 Task 1、Task 2）。
- **覆盖清理时的资产安全**：`clean_run_artifacts_for_overwrite` 仅删除固定运行产物和目标同名导出文件，绝不删除共享目录内其他无关 `.ply`/`.sog`，且当 `resume_checkpoint_path` 位于该目录时绝不误删它（测试固定于 Task 2）。
- **连续重跑时的时间戳目录防嵌套**：对已经是 `run_YYYYMMDD_HHMMSS` 的目录再次调用 `make_timestamped_run_dir` 必须在父目录平级生成新兄弟目录，绝不产生 `run_.../run_.../`（测试固定于 Task 2）。
- **同目录续训遇到损坏或无 `history` 字段的旧 `eval_summary.json`**：`read_eval_history_from_json` 必须安全回退（合法单点补入 / 损坏则返回空并记录警告），绝不抛出未捕获异常阻塞续训（测试固定于 Task 2）。
- **断点续训步数与结构参数约束**：`TrainingSession::startTraining` 遇到 `cfg.iterations <= ckpt.iteration` 时必须拒绝启动并返回明确中文错误，且续训始终以检查点 `num_sb_lobes` 同步配置避免 GPU 模型与 `train_config.json` 失配（测试固定于 Task 3）。

---

## File Structure Overview

- **Modify**:
  - `src/base/log.hpp`, `src/base/log.cpp` — 线程安全日志文件热挂接 `set_log_file` / `close_log_file`。
  - `src/io/checkpoint_io.hpp`, `src/io/checkpoint_io.cpp` — 轻量头部预览 `CheckpointHeaderInfo` / `peek_checkpoint_info`。
  - `src/app/CMakeLists.txt`, `src/app/headless_runner.cpp` — 接入共享 `run_artifacts` 并复用评估/检查点/导出函数。
  - `src/app/training_session.hpp`, `src/app/training_session.cpp` — `TrainingLaunchOptions`、`RunCompletionSummary`、日志/配置/实时 Eval/定时与停止检查点/完成自动导出、断点续训与场景切换路径重置。
  - `src/gui/CMakeLists.txt` — 注册 `confirm_modals.{hpp,cpp}` 与 `start_train_modal.{hpp,cpp}`。
  - `src/gui/theme.hpp`, `src/gui/theme.cpp` — 16px 排版基准、`ModalScope` / `PopupScope` 统一样式容器、`beginCombo` 样式保护。
  - `src/gui/ui_state.hpp`, `src/gui/ui_state.cpp` — `ui_scale_multiplier [0.85, 1.50]`、`bottom_dock_open` 与 `RunPersistenceOptions` 持久化。
  - `src/gui/app_context.hpp`, `src/gui/app_context.cpp` — 缩放档位步进/设定、`PendingSceneAction`、运行偏好与续训状态管理、`requestStartTraining()`。
  - `src/gui/title_bar.cpp`, `src/gui/command_palette.cpp`, `src/gui/gui_entry.cpp` — 顶栏缩放下拉菜单、`Ctrl+=/-/0` 快捷键、顶层统一渲染全部深色模态框、关闭确认拦截与独立底部栏布局。
  - `src/gui/export_modal.cpp`, `src/gui/status_bar.cpp`, `src/gui/viewport_stage.cpp`, `src/gui/telemetry_dock.cpp` — 既有弹窗全面切换至 `ModalScope`/`PopupScope` 与自适应换行、独立日志开关、16px 尺寸校准。
  - `src/gui/sidebar_panel.cpp`, `src/gui/params_panel.cpp` — Studio/Lab 输出与留存展示、续训摘要、训练完成/停止快捷操作行。
  - `tests/test_base_io.cpp`, `tests/test_app_cli.cpp` — 单元测试覆盖所有新基础/持久化/续训逻辑。
- **Create**:
  - `src/app/run_artifacts.hpp`, `src/app/run_artifacts.cpp` — 共享运行产物持久化、冲突探测与安全清理层。
  - `src/gui/confirm_modals.hpp`, `src/gui/confirm_modals.cpp` — 深色自绘确认弹窗（重置训练、替换未导出场景、退出确认含停止并保存检查点等待态）。
  - `src/gui/start_train_modal.hpp`, `src/gui/start_train_modal.cpp` — 「开始训练配置」深色弹窗（目录选择、冲突解决、检查点续训与参数还原、自动留存选项）。

---

### Task 1: Log File Hot-Attach (`base/log`) & Fast Checkpoint Header Peek (`io/checkpoint_io`)

**Files:**
- Modify: `src/base/log.hpp:28-38`, `src/base/log.cpp:100-145`
- Modify: `src/io/checkpoint_io.hpp:15-42`, `src/io/checkpoint_io.cpp:265-340`
- Test: `tests/test_base_io.cpp`

**Interfaces:**
- Consumes: `Status`, `Result<T>`, `make_error`, `path_to_utf8`, `utf8_to_path`, `save_checkpoint`
- Produces:
  - `Status geosun::splat::log::set_log_file(const std::filesystem::path& log_file, bool truncate = true)`
  - `void geosun::splat::log::close_log_file()`
  - `struct geosun::splat::CheckpointHeaderInfo { uint32_t version = 0; int iteration = 0; uint64_t splat_count = 0; int num_sb_lobes = 0; float scene_scale = 1.0f; OrientedCropBox cropbox{}; TrainConfig config{}; };`
  - `Result<CheckpointHeaderInfo> geosun::splat::peek_checkpoint_info(const std::filesystem::path& path)`

- [ ] **Step 1: Write failing tests in `tests/test_base_io.cpp`**

Add tests at the end of `tests/test_base_io.cpp` (include `"base/log.hpp"`):
1. `TEST(BaseLayerTest, LogSetAndCloseFilePreservesHistoryAndSupportsUtf8Path)`:
   - Creates temp dir with Chinese subfolder `utf8_to_path("测试日志目录")`.
   - Calls `log::init(log::Level::Info)` and writes `"before-attach"`.
   - Calls `ASSERT_TRUE(log::set_log_file(log_path, true).has_value())`, writes `"line-one"`, calls `log::close_log_file()`, writes `"after-detach"`.
   - Verifies file contains `"line-one"` and NOT `"after-detach"`; verifies `log::snapshot()` still contains `"before-attach"`, `"line-one"`, and `"after-detach"`.
   - Re-attaches with `truncate = false`, writes `"line-two"`, closes, verifies file contains both `"line-one"` and `"line-two"`.
   - Re-attaches with `truncate = true`, writes `"line-three"`, closes, verifies file contains `"line-three"` and NOT `"line-one"`.
2. `TEST(IoLayerTest, PeekCheckpointInfoReadsHeaderAndRejectsCorruptFiles)`:
   - Creates a minimal `GaussianModel` (3 points via `init_from_points`, `sb_lobes = 2`) + `SkyboxSH` + `TrainConfig` (`iterations = 12345`, `test_every = 7`) + `OrientedCropBox` (`enabled = true`, `center = {1,2,3}`).
   - Calls `save_checkpoint(dir / utf8_to_path("检查点.gsckpt"), 4500, cfg, crop, model, skybox)`.
   - Calls `auto info = peek_checkpoint_info(ckpt_path)` and asserts `info.has_value()`, `info->version == 2u`, `info->iteration == 4500`, `info->splat_count == 3u`, `info->num_sb_lobes == 2`, `info->cropbox.enabled == true`, `info->config.iterations == 12345`, `info->config.test_every == 7`.
   - Writes a bad-magic file and a truncated header file, asserts `peek_checkpoint_info(...)` returns `!has_value()`.

- [ ] **Step 2: Run tests to verify compilation/test failure**

Run (in `C:\Users\youwu\Documents\GeosunSplat` after MSVC x64 + `chcp 65001`):
```cmd
cmake --preset windows-headless -B build-tests -DGSPLAT_BUILD_TESTS=ON -DENABLE_COMPILER_CACHE=OFF
cmake --build build-tests --target geosunsplat_tests
```
Expected: FAIL with unresolved `set_log_file` / `close_log_file` / `peek_checkpoint_info`.

- [ ] **Step 3: Implement `log::set_log_file` & `log::close_log_file` in `src/base/log.{hpp,cpp}`**

- Add `Status set_log_file(const std::filesystem::path& log_file, bool truncate = true);` and `void close_log_file();` in `src/base/log.hpp` (include `"base/result.hpp"`).
- In `src/base/log.cpp`: lock `st.mutex`; flush & close any existing `st.file`; if `log_file.empty()` return `{}`; create parent dirs with `std::error_code`; open with `std::ios::binary | (truncate ? std::ios::trunc : std::ios::app)`; if `!st.file.is_open()` return `make_error("Failed to open log file: " + path_to_utf8(log_file))`. Do NOT modify `st.history`, `st.min_level`, or `st.delivery_mode`.
- `close_log_file()` locks `st.mutex`, flushes and closes `st.file` if open.

- [ ] **Step 4: Implement `peek_checkpoint_info` in `src/io/checkpoint_io.{hpp,cpp}`**

- Declare `CheckpointHeaderInfo` and `Result<CheckpointHeaderInfo> peek_checkpoint_info(const std::filesystem::path& path)` in `src/io/checkpoint_io.hpp`.
- In `src/io/checkpoint_io.cpp`: open `std::ifstream` in binary mode, query `file_size`, verify `>= 64`, read sequentially ONLY the fixed 28B header (`magic`, `version`, `iteration`, `scene_scale`, `num_sb_lobes`, `splat_count`), 61B `cropbox`, 4B `cfg_len`, check `cfg_len <= 4u * 1024u * 1024u` and `cfg_len <= remaining_bytes`, read `cfg_json` and parse via `train_config_from_json`. Zero GPU calls.

- [ ] **Step 5: Build and run targeted tests**

Run:
```cmd
cmake --build build-tests --target geosunsplat_tests
ctest --test-dir build-tests -R "LogSetAndCloseFile|PeekCheckpointInfo" --output-on-failure
```
Expected: 100% PASS, zero `/W4` warnings.

- [ ] **Step 6: Commit**

```cmd
git add src/base/log.hpp src/base/log.cpp src/io/checkpoint_io.hpp src/io/checkpoint_io.cpp tests/test_base_io.cpp
git commit -m "feat(base,io): add log file hot-attach and fast checkpoint header peek"
```

---

### Task 2: Shared Run Artifacts Layer (`app/run_artifacts`) & `headless_runner` Reuse

**Files:**
- Create: `src/app/run_artifacts.hpp`, `src/app/run_artifacts.cpp`
- Modify: `src/app/CMakeLists.txt:1-12`
- Modify: `src/app/headless_runner.cpp:80-266,650-755,915-940`
- Test: `tests/test_app_cli.cpp`

**Interfaces:**
- Consumes: `peek_checkpoint_info`, `save_checkpoint`, `EvalSummary`, `Trainer`, `write_sog`, `write_sog_with_background`, `write_splat_ply`, `write_splat_ply_with_background`, `ExportFormat`
- Produces (in `namespace geosun::splat::app`):
  - `struct RunPersistenceOptions { bool save_log_and_config = true; bool save_eval_summary = true; bool save_checkpoint = true; int checkpoint_every = 5000; bool auto_export_sog = true; bool auto_export_ply = false; bool export_background_variants = true; };`
  - `struct EvalHistoryRecord { int iter = 0; float mean_psnr = 0.0f; float mean_ssim = 0.0f; float mean_l1 = 0.0f; float mean_flip = 0.0f; float mean_flip_p95 = 0.0f; bool has_flip = false; float mean_lpips = 0.0f; float mean_dists = 0.0f; bool has_perceptual = false; float mean_depth_mae_m = 0.0f; bool has_depth = false; float mean_hole_ratio_95 = 0.0f; bool has_alpha = false; };`
  - `struct OutputDirInspection { bool dir_exists = false; bool has_log = false; bool has_config = false; bool has_eval = false; bool has_checkpoint = false; bool has_models = false; bool has_any_artifacts = false; std::filesystem::path checkpoint_path; std::optional<CheckpointHeaderInfo> checkpoint_info; std::string checkpoint_error; };`
  - `std::string sanitize_output_stem(std::string stem);`
  - `void log_eval_summary(std::string_view prefix, const EvalSummary& ev);`
  - `Result<std::vector<std::filesystem::path>> export_model_artifacts(const std::filesystem::path& output_dir, std::string_view stem, const std::vector<ExportFormat>& formats, bool export_background_variants, bool strip_sb_on_ply, const GaussianModel& model, const SkyboxSH* skybox);`
  - `#ifndef GSPLAT_DELIVERY_MODE`:
    - `OutputDirInspection inspect_output_dir(const std::filesystem::path& dir);`
    - `std::filesystem::path make_timestamped_run_dir(const std::filesystem::path& base_dir);`
    - `Status clean_run_artifacts_for_overwrite(const std::filesystem::path& dir, std::string_view stem, const std::filesystem::path& preserve_checkpoint = {});`
    - `void append_eval_summary_json(nlohmann::json& j, const EvalSummary& ev);`
    - `Status write_eval_summary_json(const std::filesystem::path& dst_path, int iteration, double train_seconds, uint64_t active_gaussians, bool has_background, float last_loss, bool eval_all, const EvalSummary& ev, std::string_view status = "completed", const std::vector<EvalHistoryRecord>* history = nullptr);`
    - `std::vector<EvalHistoryRecord> read_eval_history_from_json(const std::filesystem::path& path, int max_iter_inclusive, std::string* warning_out = nullptr);`
    - `Status write_resumable_checkpoint_atomic(const std::filesystem::path& dst_path, int iteration, const TrainConfig& cfg, const OrientedCropBox& cropbox, const Trainer& trainer);`

- [ ] **Step 1: Write failing unit tests in `tests/test_app_cli.cpp`**

Add tests covering every `run_artifacts` contract and Review Focus item:
1. `TEST(RunArtifactsTest, InspectsDirAndDetectsPeekedCheckpointWithUtf8Path)`:
   - Empty / nonexistent dir -> `has_any_artifacts == false`.
   - Populates `dir / utf8_to_path("中文场景输出")` with `train.log`, `eval_summary.json`, a valid `checkpoint.gsckpt` (iter=5000, 3 splats), and `scene.sog`; asserts all flags true and `checkpoint_info->iteration == 5000`.
2. `TEST(RunArtifactsTest, MakeTimestampedRunDirAvoidsNestingAndCollisions)`:
   - `d1 = make_timestamped_run_dir(root)` -> `d1.parent_path() == root`, filename starts with `"run_"`.
   - Creates `d1`, calls `d2 = make_timestamped_run_dir(d1)` -> asserts `d2.parent_path() == root` (NOT inside `d1`!) and `d2 != d1`.
3. `TEST(RunArtifactsTest, CleanOverwriteRemovesOnlyKnownRunFilesAndPreservesResumeAndUnrelated)`:
   - Creates `train.log`, `train_config.json`, `eval_summary.json`, `checkpoint.gsckpt`, `scene.sog`, `scene_with_background.sog`, `unrelated_export.ply`, `notes.txt`.
   - Calls `clean_run_artifacts_for_overwrite(dir, "scene", dir / "checkpoint.gsckpt")`.
   - Asserts `train.log`, `train_config.json`, `eval_summary.json`, `scene.sog`, `scene_with_background.sog` are removed; asserts `checkpoint.gsckpt` (preserved), `unrelated_export.ply`, and `notes.txt` STILL EXIST.
   - Calls again without `preserve_checkpoint` -> asserts `checkpoint.gsckpt` is removed while `unrelated_export.ply` STILL EXISTS.
4. `TEST(RunArtifactsTest, WriteAndReadEvalSummaryJsonPreservesHistoryAndHandlesCorruptInput)`:
   - Writes `eval_summary.json` with `status = "in_progress"` and 2 `EvalHistoryRecord` entries (`iter = 5000, 10000`) plus `per_view`.
   - Reads back JSON and verifies headless-compatible top-level keys (`iterations`, `mean_psnr`, `per_view`, `status`, `history`).
   - Calls `read_eval_history_from_json(path, 5000)` -> asserts size 1 (`iter == 5000`).
   - Overwrites file with `{corrupt json` -> calls `read_eval_history_from_json(path, 10000, &warn)` -> asserts empty result and `!warn.empty()` (no crash/throw).

- [ ] **Step 2: Run build to verify tests fail before implementation**

Run:
```cmd
cmake --build build-tests --target geosunsplat_tests
```
Expected: FAIL (missing `app/run_artifacts.hpp`).

- [ ] **Step 3: Implement `src/app/run_artifacts.{hpp,cpp}` and register in `src/app/CMakeLists.txt`**

- Add `run_artifacts.cpp` to `_gsplat_app_sources` in `src/app/CMakeLists.txt`.
- Implement `make_timestamped_run_dir` with regex/manual check for `run_YYYYMMDD_HHMMSS` (19 chars or `_NN` suffix) to branch from `parent_path()`.
- Implement atomic JSON write (`.tmp` + `MoveFileExW` on Win32 / `std::filesystem::rename` otherwise) for `write_eval_summary_json`.
- Wrap all non-delivery functions in `#ifndef GSPLAT_DELIVERY_MODE`.

- [ ] **Step 4: Refactor `src/app/headless_runner.cpp` to reuse `run_artifacts`**

- Remove duplicated local `sanitize_stem`, `log_eval_summary`, `append_eval_summary_json`, and `write_resumable_checkpoint_atomic` from `headless_runner.cpp`; call `app::sanitize_output_stem`, `app::log_eval_summary`, `app::append_eval_summary_json`, `app::write_resumable_checkpoint_atomic`, and `app::write_eval_summary_json` (keeping `files_json` progress reporting unchanged).

- [ ] **Step 5: Build `build-tests` AND `windows-delivery`, run tests**

Run:
```cmd
cmake --build build-tests --target geosunsplat_tests
ctest --test-dir build-tests -R "CliParserTest|RunArtifactsTest" --output-on-failure
cmake --preset windows-delivery -DENABLE_COMPILER_CACHE=OFF
cmake --build build-windows-delivery --target GeosunSplat
```
Expected: All tests PASS; `windows-delivery` builds `gs_train.exe` cleanly with zero warnings.

- [ ] **Step 6: Commit**

```cmd
git add src/app/run_artifacts.hpp src/app/run_artifacts.cpp src/app/CMakeLists.txt src/app/headless_runner.cpp tests/test_app_cli.cpp
git commit -m "feat(app): extract shared run_artifacts persistence layer for headless and GUI"
```

---

### Task 3: `TrainingSession` Auto-Persistence, Auto-Export & Checkpoint Resume

**Files:**
- Modify: `src/app/training_session.hpp:130-383`
- Modify: `src/app/training_session.cpp:112-178,448-503,556-1075,1380-1425`
- Test: `tests/test_app_cli.cpp`

**Interfaces:**
- Consumes: `log::set_log_file`, `log::close_log_file`, `load_checkpoint`, `peek_checkpoint_info`, all `run_artifacts` APIs
- Produces (on `geosun::splat::app::TrainingSession`):
  - `struct TrainingLaunchOptions { std::filesystem::path output_dir; RunPersistenceOptions persistence{}; std::filesystem::path resume_checkpoint_path; bool append_log = false; bool clean_existing_before_start = false; };`
  - `struct RunCompletionSummary { bool completed = false; SessionState end_state = SessionState::Idle; int final_iter = 0; int total_iters = 0; std::filesystem::path output_dir; std::filesystem::path checkpoint_path; std::filesystem::path eval_summary_path; std::vector<std::filesystem::path> exported_files; std::vector<std::string> warnings; };`
  - `TrainingStats::finalizing_stage` (`std::string`)
  - `bool startTraining(const TrainingLaunchOptions& launch, std::string& error_out);` (and existing `bool startTraining(std::string& error_out);` delegating with `output_path_` + defaults)
  - `RunCompletionSummary consumeRunCompletion();`
  - `const std::filesystem::path& lastRunOutputDir() const noexcept;`
  - `const std::filesystem::path& lastSavedCheckpointPath() const noexcept;`
  - `void setInitialCliOutputPath(const std::filesystem::path& p);` (sticky only for the very first dataset loaded)
  - `Status restoreConfigFromCheckpointHeader(const CheckpointHeaderInfo& info);` (applies checkpoint config clamped to current dataset supervision capabilities, refreshes camera counts)

- [ ] **Step 1: Write failing tests in `tests/test_app_cli.cpp`**

Add tests:
1. `TEST(TrainingSessionTest, RejectsResumeWhenIterationsNotGreaterThanCheckpoint)`:
   - Saves a tiny valid `.gsckpt` at `iteration = 5000`.
   - Verifies `TrainingSession::validateResumeIterations(5000, 5000)` / launch pre-check helper returns an error message explaining target iterations must exceed checkpoint iteration, while `(5000, 10000)` succeeds.
2. `TEST(TrainingSessionTest, ResetsOutputPathOnSceneChangeExceptFirstCliOverride)`:
   - Calls `session.setInitialCliOutputPath(cli_dir)` -> verifies first dataset assignment consumes `cli_dir` and clears one-shot CLI stickiness; subsequent `clearLoadedScene()` clears `outputPath()` so a second dataset cannot inherit Scene 1's directory.
3. `TEST(TrainingSessionTest, RestoreConfigFromCheckpointClampsDatasetCapabilities)`:
   - Calls `restoreConfigFromCheckpointHeader(info)` when `policySummary().has_masks == false` and `info.config.use_mask == true` -> asserts `session.config().use_mask == false` while `test_every` and `sb_lobes` match `info.config`.

- [ ] **Step 2: Run build to verify compilation fails**

Run:
```cmd
cmake --build build-tests --target geosunsplat_tests
```
Expected: FAIL on missing new `TrainingSession` symbols.

- [ ] **Step 3: Implement `TrainingSession` persistence, auto-export, and resume in `src/app/training_session.{hpp,cpp}`**

Key implementation requirements from spec Section 5.4:
- In `consumeCompletedLoad()` (dataset branch):
  - Set `output_name_ = sanitize_output_stem(path_to_utf8(data_path_.filename()))`.
  - If `pending_cli_output_path_` is non-empty, assign `output_path_ = std::exchange(pending_cli_output_path_, {})` with `output_path_explicit_ = true`; otherwise reset `output_path_ = data_path_ / "output"`, `output_path_explicit_ = false`.
  - Clear `last_run_output_dir_`, `last_saved_checkpoint_path_`, `pending_run_completion_`.
- In `startTraining(const TrainingLaunchOptions& launch, std::string& error_out)`:
  - Validate `launch.output_dir` non-empty; if `resume_checkpoint_path` non-empty, call `peek_checkpoint_info` first to synchronously reject unreadable checkpoints or `config_.iterations <= info->iteration` before launching worker.
  - Create `launch.output_dir` (`create_directories`); on failure return error immediately.
  - If `launch.clean_existing_before_start`, call `clean_run_artifacts_for_overwrite(launch.output_dir, output_name_, launch.resume_checkpoint_path)`.
  - Update `output_path_ = launch.output_dir`, `output_path_explicit_ = true`, `last_run_output_dir_ = launch.output_dir`, `last_saved_checkpoint_path_.clear()`.
  - Inside `train_thread_`:
    - RAII `LogFileGuard` calling `log::set_log_file(out_dir / "train.log", !launch.append_log)` and on scope exit `log::flush(); log::close_log_file();`.
    - When `save_log_and_config`: save `train_config.json` (after resume config reconciliation so `sb_lobes` is accurate!) and log scene policy summary.
    - Resume branch: `load_checkpoint`, verify `!model.empty()`, sync `cfg_snap.sb_lobes = ckpt->model.num_sb_lobes`, adopt `ckpt->cropbox` and `ckpt->skybox.locked_closed_black`, clamp masks/depths/normals/cropbox to scene capabilities, pass `ref_las_xyz = &pts_xyz_snap` to `tr->init(...)`, call `tr->restore_from_checkpoint(*ckpt)`, read prior eval history via `read_eval_history_from_json(out_dir / "eval_summary.json", start_iter)` when `launch.append_log` and seed `pending_eval_points_` + local `eval_records`!
    - Deterministic schedule: build `[0..iterations)`, enqueue `[start_iter..iterations)`, loop `it = start_iter .. iterations - 1`.
    - 10% bucket progress log lines (`Iter cur/total (pct%) | loss=... | splats=...`).
    - Every 5,000 iters (`completed_it < iterations && val_cam_snap > 0`): `evaluate()`, `log_eval_summary(...)`, append to `eval_records`, and if `save_eval_summary` call `write_eval_summary_json(..., "in_progress", &eval_records)`.
    - Periodic checkpoint (`save_checkpoint && checkpoint_every > 0 && completed_it % checkpoint_every == 0 && completed_it < iterations`): update `finalizing_stage` briefly, call `write_resumable_checkpoint_atomic(out_dir / "checkpoint.gsckpt", ...)`, log warning on error without aborting training.
    - Completion branch:
      1. `finalizing_stage = "正在运行最终评估..."` -> `evaluate()` -> `log_eval_summary("Final Eval", ...)` -> if `save_eval_summary` write final `eval_summary.json` (`"completed"`).
      2. `apply_cropbox_roi` if enabled.
      3. If `save_checkpoint`: `finalizing_stage = "正在保存最终检查点..."` -> save `out_dir / "checkpoint.gsckpt"`.
      4. If `auto_export_sog || auto_export_ply`: `finalizing_stage = "正在自动导出模型..."` -> `export_model_artifacts(...)` (SOG and/or PLY, honoring `export_background_variants`); if exported non-empty set `has_unexported_result_ = false`.
      5. Populate `pending_run_completion_` with all paths + warnings.
    - Manual Stop branch (`completed_it > start_iter`):
      - Do NOT auto-export `.sog`/`.ply`.
      - If `save_checkpoint`: `finalizing_stage = "正在保存检查点..."` -> save `out_dir / "checkpoint.gsckpt"`.
      - Populate `pending_run_completion_` (`end_state = SessionState::Stopped`).

- [ ] **Step 4: Build and run all unit tests**

Run:
```cmd
cmake --build build-tests --target geosunsplat_tests
ctest --test-dir build-tests --output-on-failure
```
Expected: All tests PASS.

- [ ] **Step 5: Commit**

```cmd
git add src/app/training_session.hpp src/app/training_session.cpp tests/test_app_cli.cpp
git commit -m "feat(app): add GUI run persistence, auto-export, and checkpoint resume to TrainingSession"
```

---

### Task 4: Typography Scale, 85%–150% Scaling & Unified Dark Modal/Popup Chrome (`theme`, `ui_state`, `title_bar`)

**Files:**
- Modify: `src/gui/theme.hpp`, `src/gui/theme.cpp`
- Modify: `src/gui/ui_state.hpp`, `src/gui/ui_state.cpp`
- Modify: `src/gui/app_context.hpp`, `src/gui/app_context.cpp`
- Modify: `src/gui/title_bar.cpp`, `src/gui/command_palette.cpp`, `src/gui/gui_entry.cpp`

**Interfaces:**
- Consumes: `RunPersistenceOptions` from `app/run_artifacts.hpp`
- Produces:
  - Updated font tokens: `kFontSizeTitle = 22.0f`, `kFontSizeBody = 16.0f`, `kFontSizeMono = 14.5f`, `kFontSizeSmall = 13.5f`
  - `class theme::ModalScope` (or `beginModal` / `endModal`): centered, clamped to `90% × 88%` viewport, resets `WindowPadding=(22,18)*dpi`, `WindowRounding=10*dpi`, `WindowBorderSize=1.0f`, `ItemSpacing=(10,9)*dpi`, `FramePadding=(10,6)*dpi`, `CellPadding=(8,6)*dpi`, `WindowBg/PopupBg=kBgElevated`, `TitleBg/TitleBgActive=kBgSurface`, `Border=kBorderStrong`, draws shadow + 1px top highlight.
  - `class theme::PopupScope` (or `beginStyledPopup` / `endStyledPopup`): resets `WindowPadding=(12,10)*dpi`, `ItemSpacing=(8,7)*dpi`, `PopupRounding=8*dpi`, `PopupBorderSize=1.0f`, `PopupBg=kBgElevated`, `Border=kBorderStrong`.
  - `GuiAppContext::setUiScale(float mult)`, `stepUiScale(int delta)`, `resetUiScale()` using `kUiScalePresets = {0.85f, 1.00f, 1.15f, 1.25f, 1.40f, 1.50f}`.
  - `UiState` persisted fields: `ui_scale_multiplier [0.85, 1.50]`, `bottom_dock_open`, `run_persistence` (`RunPersistenceOptions`).

- [ ] **Step 1: Update `src/gui/theme.hpp` & `src/gui/theme.cpp`**

- Raise font constants (`22 / 16 / 14.5 / 13.5`), update `kpiTile` value size to `17.5f`, refine `applyGraphiteStyle()` paddings (`FramePadding(10,6)`, `CellPadding(7,5)`, `ItemSpacing(8,8)`, `ScrollbarSize=8`), raise `applyDpiScale` clamp upper bound to `3.0f`.
- Implement `beginModal` / `endModal` (with RAII `ModalScope` convenience wrapper) and `beginStyledPopup` / `endStyledPopup` (`PopupScope`).
- In `theme::beginCombo`: before `ImGui::BeginCombo`, push standard popup `WindowPadding` / `ItemSpacing` / `PopupRounding` / `PopupBorderSize` so combos opened inside zero-padding floating bars (`##CameraJumpBar`) never inherit zero padding.

- [ ] **Step 2: Expand `src/gui/ui_state.{hpp,cpp}` and `src/gui/app_context.{hpp,cpp}`**

- Add `bottom_dock_open = false` and `app::RunPersistenceOptions run_persistence{}` to `UiState`, serialize/deserialize all 7 persistence keys + `bottom_dock_open` + widened `ui_scale_multiplier [0.85f, 1.50f]` + updated panel width defaults (`left=252`, `studio=332`, `lab=380`, `bottom=220`).
- Update `GuiAppContext` with `run_persistence`, `bottom_dock_open`, `output_dir_confirmed_for_scene`, `resume_ckpt_path`, `resume_ckpt_info`, `setUiScale` / `stepUiScale` / `resetUiScale`.

- [ ] **Step 3: Upgrade `title_bar.cpp`, `command_palette.cpp`, and `gui_entry.cpp`**

- `title_bar.cpp`: switch Open & Export dropdowns to `PopupScope`; replace scale cycle button with a clean `PopupScope` dropdown showing all 6 scale presets (`85%`..`150%`) with checkmark on active preset and shortcut hint (`Ctrl+ / Ctrl- / Ctrl+0`).
- `gui_entry.cpp`:
  - Raise `sync_dpi_scale` clamp upper bound to `3.0f`.
  - Use `session.setInitialCliOutputPath(options.output_path)` when CLI `-o` is supplied.
  - Wire `Ctrl+=` / `Ctrl+KeypadAdd` (`stepUiScale(+1)`), `Ctrl+-` / `Ctrl+KeypadSubtract` (`stepUiScale(-1)`), `Ctrl+0` / `Ctrl+Keypad0` (`resetUiScale()`).
  - Calibrate `top_bar_h`, `status_bar_h`, and panel min/max clamps to 16px typography.
- `command_palette.cpp`: widen to `580*dpi`, scale `row_h = max(32*dpi, ImGui::GetTextLineHeight() + 12*dpi)`, add zoom commands (`放大界面`, `缩小界面`, `重置界面缩放 (100%)`).

- [ ] **Step 4: Build `windows-release` and verify zero warnings**

Run:
```cmd
scripts\build-windows-release.cmd
```
Expected: Clean build, zero `/W4` warnings, smoke tests (`--version`, `--headless --help`) pass.

- [ ] **Step 5: Commit**

```cmd
git add src/gui/theme.hpp src/gui/theme.cpp src/gui/ui_state.hpp src/gui/ui_state.cpp src/gui/app_context.hpp src/gui/app_context.cpp src/gui/title_bar.cpp src/gui/command_palette.cpp src/gui/gui_entry.cpp
git commit -m "feat(gui): upgrade 2K typography scale, 85-150% zoom, and unified dark modal/popup scopes"
```

---

### Task 5: Fix All Existing Popups/Modals & Replace Runtime `MessageBoxW` (`confirm_modals`, `export_modal`, `status_bar`, `viewport_stage`)

**Files:**
- Create: `src/gui/confirm_modals.hpp`, `src/gui/confirm_modals.cpp`
- Modify: `src/gui/CMakeLists.txt`
- Modify: `src/gui/export_modal.cpp`, `src/gui/status_bar.cpp`, `src/gui/viewport_stage.cpp`, `src/gui/telemetry_dock.cpp`, `src/gui/sidebar_panel.cpp`, `src/gui/app_context.{hpp,cpp}`, `src/gui/gui_entry.cpp`

**Interfaces:**
- Consumes: `theme::ModalScope`, `theme::PopupScope`
- Produces:
  - `void geosun::splat::gui::draw_confirm_modals(GuiAppContext& ctx);`
  - `GuiAppContext::requestReplaceConfirm(PendingSceneAction action)` (replaces `MessageBoxW` in `openDataset` / `openFile` / drop handler)
  - `ctx.show_reset_confirm_modal`, `ctx.show_close_confirm_modal`, `ctx.closing_after_stop`, `ctx.confirmed_close`

- [ ] **Step 1: Create `src/gui/confirm_modals.{hpp,cpp}` and register in `src/gui/CMakeLists.txt`**

Implement 3 dark `theme::ModalScope` dialogs (preferred width `460*dpi`):
1. **Confirm Reset (`确认重置训练##ConfirmReset`)**: warns current `iter / total` progress will be reset; buttons `取消` + danger `确认重置`.
2. **Confirm Replace Unexported (`确认替换当前结果##ConfirmReplace`)**: explains current training result has not been exported (notes checkpoint path if `lastSavedCheckpointPath()` exists); buttons `取消` + `先去导出` (opens `ExportModal`, cancels replace) + danger `放弃并打开` (executes `PendingSceneAction`).
3. **Confirm Close Window (`确认退出##ConfirmClose`)**:
   - While `Training` or `Paused`: if `run_persistence.save_checkpoint` is enabled, notes「停止训练后将自动保存检查点并刷新日志」; clicking `停止并退出` calls `session.stopTraining()` and enters `ctx.closing_after_stop = true` (displays spinner「正在保存检查点并安全退出...」until worker transitions out of `Training`/`Paused`, then sets `ctx.confirmed_close = true` and calls `ctx.host.requestClose()`).
   - While `Exporting`: warns export is in progress; buttons `取消` + danger `中止并退出`.
   - When `hasUnexportedResult()`: notes whether checkpoint was already saved; buttons `取消` + `先去导出` + danger `直接退出`.

- [ ] **Step 2: Wire `confirm_modals` into `app_context.{hpp,cpp}`, `gui_entry.cpp`, and remove old `ConfirmReset` from `sidebar_panel.cpp`**

- Replace `MessageBoxW` in `app_context.cpp` (`openDataset`, `openFile`) and `gui_entry.cpp` (`setDropCallback`, `setCloseCheckCallback`) with `confirm_modals` triggers.
- Remove the nested `BeginPopupModal("确认重置训练##ConfirmReset")` inside `sidebar_panel.cpp:733-756`; instead set `ctx.show_reset_confirm_modal = true` and call `draw_confirm_modals(ctx)` at top-level in `gui_entry.cpp`.

- [ ] **Step 3: Fix `export_modal.cpp`, `status_bar.cpp` (shortcuts modal), `viewport_stage.cpp`, and `telemetry_dock.cpp`**

- `export_modal.cpp`: wrap in `theme::ModalScope("导出 3DGS 模型##ExportModal", &modal_open, 600.0f, dpi)`; compute dynamic wrapped card height (`CalcTextSize(desc, nullptr, false, card_inner_w)`) and draw wrapped description text with `dl->AddText(font, font_size, pos, col, desc, nullptr, card_inner_w)` inside clip rect; convert lighting & skybox descriptions to `ImGui::TextWrapped`; default export dir uses `session.lastRunOutputDir()` if non-empty else `session.outputPath()`.
- `status_bar.cpp` (`draw_shortcuts_modal`): wrap in `theme::ModalScope("快捷键速查##ShortcutsModal", nullptr, 620.0f, dpi)`; use `ImGuiTableFlags_SizingStretchProp` (column 0 fixed `185*dpi`, column 1 `WidthStretch` with `ImGui::TextWrapped`); add `Ctrl + / - / 0` zoom shortcuts row.
- `viewport_stage.cpp`: wrap `##VpQuickPop` in `theme::PopupScope("##VpQuickPop", dpi)` with `180*dpi` item width; calibrate welcome launcher drop zone (`124*dpi`), recent item height (`max(48*dpi, line_h * 2 + 16*dpi)`), and async loading card height (`max(156*dpi, ...)`).
- `telemetry_dock.cpp`: bump perf card headline mono size `16.5f -> 18.5f`.

- [ ] **Step 4: Build `windows-release` and verify zero warnings**

Run:
```cmd
scripts\build-windows-release.cmd
```
Expected: Clean build, zero `/W4` warnings.

- [ ] **Step 5: Commit**

```cmd
git add src/gui/CMakeLists.txt src/gui/confirm_modals.hpp src/gui/confirm_modals.cpp src/gui/export_modal.cpp src/gui/status_bar.cpp src/gui/viewport_stage.cpp src/gui/telemetry_dock.cpp src/gui/sidebar_panel.cpp src/gui/app_context.hpp src/gui/app_context.cpp src/gui/gui_entry.cpp
git commit -m "fix(gui): eliminate popup style leaks, fix modal text wrapping, and replace runtime MessageBoxW"
```

---

### Task 6: Start-Training / Conflict / Resume Modal, Sidebar Output & Independent Bottom Dock

**Files:**
- Create: `src/gui/start_train_modal.hpp`, `src/gui/start_train_modal.cpp`
- Modify: `src/gui/CMakeLists.txt`
- Modify: `src/gui/sidebar_panel.cpp`, `src/gui/params_panel.cpp`, `src/gui/status_bar.cpp`, `src/gui/telemetry_dock.cpp`, `src/gui/app_context.{hpp,cpp}`, `src/gui/gui_entry.cpp`, `src/gui/command_palette.cpp`

**Interfaces:**
- Consumes: `TrainingSession::startTraining(TrainingLaunchOptions, ...)`, `TrainingSession::consumeRunCompletion()`, `TrainingSession::restoreConfigFromCheckpointHeader()`, `inspect_output_dir`, `make_timestamped_run_dir`, `peek_checkpoint_info`, `theme::ModalScope`
- Produces:
  - `void geosun::splat::gui::open_start_train_modal(GuiAppContext& ctx, bool settings_only = false, const std::filesystem::path& prefill_resume_ckpt = {});`
  - `void geosun::splat::gui::draw_start_train_modal(GuiAppContext& ctx);`
  - `bool GuiAppContext::requestStartTraining();` (launches directly iff confirmed & no directory conflict & valid resume iters; otherwise opens `StartTrainingModal`)

- [ ] **Step 1: Create `src/gui/start_train_modal.{hpp,cpp}` and register in `src/gui/CMakeLists.txt`**

Implement `StartTrainingModal` with `theme::ModalScope(..., 610.0f, dpi)`:
- **Directory row**: editable path input + `浏览` (`pickFolder`) + `打开` (when directory exists); runs `inspect_output_dir` only on open/path-change (cached in `ctx.start_train_modal`).
- **Conflict resolution card** (when `inspection.has_any_artifacts`):
  - Summarizes found files cleanly with `TextWrapped` (including peeked checkpoint `Iter X · N 高斯` when present).
  - Radio choices:
    1. `新建时间戳子目录` (shows live preview of `make_timestamped_run_dir(dir)`).
    2. `从该目录检查点续训` (shown when `inspection.checkpoint_info.has_value()`; selecting it auto-restores checkpoint `TrainConfig` via `session.restoreConfigFromCheckpointHeader()` while stashing pre-selection `TrainConfig` snapshot so unselecting restores the user's prior GUI config!).
    3. `覆盖当前目录` (explicitly states it cleans only `train.log` / `train_config.json` / `eval_summary.json` / `checkpoint.gsckpt` / target model exports and keeps unrelated files untouched).
- **Optional manual resume checkpoint row**: `浏览 .gsckpt` + `清除` button; displays peeked `Iter X · N 高斯`; when any resume checkpoint is active, displays editable `目标总步数` (`DragInt` / `InputInt`) modifying ONLY `cfg.iterations` (no MRNF/SB schedule rescaling!) and shows inline error + quick `+10,000` helper button whenever `cfg.iterations <= ckpt.iteration`.
- **Auto-persistence options section**: binds directly to `ctx.run_persistence` (`save_log_and_config`, `save_eval_summary`, `save_checkpoint` + `checkpoint_every`, `auto_export_sog`, `auto_export_ply`, indented `export_background_variants` disabled when neither SOG nor PLY is checked).
- **Footer**: `取消` + primary `开始训练` / `从 Iter X 继续训练` (or `保存设置` when `settings_only == true`). On launch: resolves final directory (new sibling timestamped / existing), sets `output_dir_confirmed_for_scene = true`, builds `TrainingLaunchOptions` (`append_log = resuming_same_dir`, `clean_existing_before_start = overwrite_mode`), calls `ctx.launchTraining(launch_opts)`.

- [ ] **Step 2: Wire `requestStartTraining()` and `consumeRunCompletion()` into `app_context.{hpp,cpp}`, `gui_entry.cpp`, `command_palette.cpp`**

- All start entrypoints (`sidebar_panel.cpp` button, `gui_entry.cpp` `Space` key, `command_palette.cpp` start action) call `ctx.requestStartTraining()`.
- On dataset load completion (`gui_entry.cpp`), reset `ctx.output_dir_confirmed_for_scene = session.outputPathExplicit()`, clear `ctx.resume_ckpt_path` & `ctx.resume_ckpt_info`.
- Poll `const auto run_done = session.consumeRunCompletion()` every frame in `gui_entry.cpp`:
  - Show rich Toast with `action_dir = run_done.output_dir` (one-click `打开目录` button in Toast!), summarizing exported files / saved checkpoint / any persistence warnings.
- Draw `draw_start_train_modal(ctx)` at top-level in `gui_entry.cpp`.

- [ ] **Step 3: Upgrade `sidebar_panel.cpp` & `params_panel.cpp` with persistent Output/Persistence card and post-run quick actions**

- Studio dataset inspector (`sidebar_panel.cpp`):
  - Add compact **「输出与留存」** section right under 「输入场景」: elided output path with full-path tooltip, `选择` (`pickFolder` -> marks `output_dir_confirmed_for_scene = true`), `打开` (enabled whenever directory exists), and `设置` gear icon (`open_start_train_modal(ctx, true)`).
  - Show active resume checkpoint badge + clear button when `ctx.resume_ckpt_path` is set; show one-line auto-save summary (`日志 · Eval · 每 5k 步检查点 · SOG`).
  - In bottom Studio training card:
    - Display `st.finalizing_stage` cleanly when non-empty.
    - When `Completed` or `Stopped` and `!session.lastRunOutputDir().empty()`, show compact quick-action row (`打开目录`, `导出模型`, and `续训` when `lastSavedCheckpointPath()` exists) and size the bottom card dynamically so nothing clips!
- Lab RunData page (`params_panel.cpp`): picking output dir marks `output_dir_confirmed_for_scene = true`; add button to open `StartTrainingModal(..., settings_only = true)`.

- [ ] **Step 4: Decouple Bottom Telemetry/Log Dock (`gui_entry.cpp`, `status_bar.cpp`, `telemetry_dock.cpp`, `command_palette.cpp`)**

- `gui_entry.cpp`: `want_bottom = !ctx.zen_mode && ctx.bottom_dock_open;`.
- `` ` `` key & `status_bar.cpp` `日志` button: toggle `ctx.bottom_dock_open` and jump to `bottom_dock_tab = 2` WITHOUT altering `ctx.lab_mode`!
- `Ctrl+E` & top-bar `研发模式` button: entering Lab mode opens `bottom_dock_open = true`; exiting Lab mode closes `bottom_dock_open = false`.
- `telemetry_dock.cpp`: add right-aligned close `×` button (`ctx.bottom_dock_open = false`) in tab header, and add `打开日志目录` button in Logs tab toolbar when `!ctx.session.lastRunOutputDir().empty()`.
- Update unread log logic in `update_unread_logs` to check `ctx.bottom_dock_open` instead of `ctx.lab_mode`.

- [ ] **Step 5: Build `windows-release` and verify zero warnings**

Run:
```cmd
scripts\build-windows-release.cmd
```
Expected: Clean build, zero `/W4` warnings.

- [ ] **Step 6: Commit**

```cmd
git add src/gui/CMakeLists.txt src/gui/start_train_modal.hpp src/gui/start_train_modal.cpp src/gui/sidebar_panel.cpp src/gui/params_panel.cpp src/gui/status_bar.cpp src/gui/telemetry_dock.cpp src/gui/app_context.hpp src/gui/app_context.cpp src/gui/gui_entry.cpp src/gui/command_palette.cpp
git commit -m "feat(gui): add start-training conflict/resume modal, studio output controls, and independent log dock"
```

---

### Task 7: Full Multi-Preset Verification & Real GUI Smoke Test

**Files:**
- Verify all modified files across `GeosunSplat` (no unrequested edits)

- [ ] **Step 1: Build and test all 4 CMake presets**

Run (with MSVC x64 initialized and `chcp 65001`):
```cmd
scripts\build-windows-release.cmd
cmake --preset windows-headless -DENABLE_COMPILER_CACHE=OFF
cmake --build build-windows-headless --target GeosunSplat
cmake --preset windows-delivery -DENABLE_COMPILER_CACHE=OFF
cmake --build build-windows-delivery --target GeosunSplat
cmake --preset windows-headless -B build-tests -DGSPLAT_BUILD_TESTS=ON -DENABLE_COMPILER_CACHE=OFF
cmake --build build-tests --target geosunsplat_tests
ctest --test-dir build-tests --output-on-failure
```
Expected: All 4 targets build with zero errors and zero new `/W4` warnings; `ctest` 100% PASS.

- [ ] **Step 2: Smoke-test CLI binaries**

Run:
```cmd
build-windows-release\GeosunSplat.exe --version
build-windows-release\GeosunSplat.exe --headless --help
build-windows-delivery\gs_train.exe --version
```
Expected: All exit code 0 with expected version/help output.

- [ ] **Step 3: End-to-end GUI runtime sanity check**

Launch `build-windows-release\GeosunSplat.exe` briefly (or with a real local test dataset if available in workspace) to confirm clean startup, font loading, no crashes/asserts, and provide clear checklist of verified items + any manual visual inspection items on the user's 27" 2K display.
