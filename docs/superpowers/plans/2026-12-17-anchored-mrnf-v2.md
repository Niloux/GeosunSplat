# Anchored-MRNF v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `GeosunSplat 2.0`'s oversimplified/broken MRNF density control with a unified, zero-scene-patch, physics-grounded `Anchored-MRNF v2` pipeline driven by exact removal marginal sensitivity, real-time SSIM-CS + L1 + Laplacian error maps, Brush smooth covariance-aware splitting, view-count-invariant clocks, adaptive `d10` camera capsules, and continuous `Transition`-modulated needle taming.

**Architecture:** Extend `PhotometricLossRunner` to add SSIM-CS structural error into `pixel_error_map`; extend `rasterize_backward` (Approach A: inline FP32 `pix_A_after[64][3]` + `pix_T_final[64]` + 16-byte `fg`/`trans` bitmasks via `mask_band`) to emit per-frame exact removal sensitivity, foreground weight, `Transition` weight, and frame error; fuse per-frame $e^{0.2}$ folding, sensitivity accumulation, and visibility-/opacity-gated linear-$\sigma$ exploration noise into an $O(N_{\text{vis}})$ sparse post-step kernel; rewrite `MrnfController` around 9 persistent per-splat states (36 B/splat) and a demand-matched 6-phase refine pipeline (`Full` / `CleanupOnly` / `FinalCleanup` + `crop_to_roi`); and wire lifecycle hooks cleanly into `Trainer` and `scene_policy.cpp`.

**Tech Stack:** C++23, CUDA 12+, CUB, GoogleTest/CTest, CMake + Ninja Release (`MSVC x64`, `chcp 65001`, `-DENABLE_COMPILER_CACHE=OFF`).

**Spec:** [docs/superpowers/specs/2026-12-17-anchored-mrnf-v2-design.md](file:///c:/Users/youwu/Documents/GeosunSplat/docs/superpowers/specs/2026-12-17-anchored-mrnf-v2-design.md)

## Global Constraints

- **Zero scene-type branching or test-size hacks:** No `if (indoor)` / `if (outdoor)` / `if (is_park)` / `if (is_real_scene = target_cap > 64)`. All behavior emerges from universal physical/statistical laws.
- **Zero new CLI toggles:** Keep `src/model/train_config.def`, `.ply`/`.sog` export formats, and `SceneBundle v3` unchanged; preserve `GSPLAT_DELIVERY_MODE=1` build compatibility.
- **No per-step dense $O(N)$ kernels & no per-step `cudaMalloc`/`cudaFree`:** Per-step stats, noise, and frame-scratch clearing stay strictly $O(N_{\text{vis}})$ over `vis_gids`; all scratch buffers live persistently on `Trainer` / `MrnfController`.
- **VRAM budget accuracy:** Update `kBytesPerSplat = 328` in `src/io/scene_policy.cpp`.
- **Clean compilation:** Zero new compiler warnings across `build-tests`, `windows-headless`, `windows-delivery`, and `windows-release`.

## Review Focus

1. **Converged or saturated flat white wall (`v_rgb == 0 && err_p == 0`, `Solid` mask):** Must still enter `raster_backward` when `frame_marginal_sens != nullptr` and accumulate hole-exposure sensitivity instead of collapsing to `0` (pinned in Task 2).
2. **Double-peel prevention on identical stacked opaque LAS wall layers:** Back layer must score $\approx 3\times$ lower than front layer via $(0.25 + 0.75\,T_i)$ and anti-avalanche cap ($\le 2\%$) ensures single-layer peeling without punching holes (pinned in Task 2 & Task 4).
3. **Checkpoint resume immediately before a refine step:** `on_checkpoint_restore` must grant newborn grace and reset EMAs so zero converged splats are misclassified as zero-sensitivity victims on the first resumed refine (pinned in Task 5).
4. **Low-parent demand at Cap (`n_actual_parents < Q_exchange_max`) on 3M–9M budgets:** Exact 1-to-1 exchange deficit matching must retire only `max(0, n_actual_parents - free_room)` living victims so `active_count` never hemorrhages below `target_cap_` (pinned in Task 4).
5. **Unmasked (`mask_band == nullptr`) and depthless (`depth_u16 == nullptr`) datasets:** Must default to `Solid` (`is_fg = true, is_trans = false`, $R_{\max} = 6.0$) with `behind_distrust == 0` and zero NaNs/crashes (pinned in Task 2, Task 3 & Task 4).

---

### Task 1: Photometric SSIM-CS Structural Error Injection

**Files:**
- Modify: `src/engine/losses/photometric_losses.hpp:13-26`
- Modify: `src/engine/losses/photometric_losses.cu:520-655, 830-855`
- Test: `tests/test_train.cpp` (add `TEST(LossesAndPriorsTest, SsimCsInjectsStructuralErrorIntoPixelErrorMap)`)

**Interfaces:**
- Consumes: existing `PhotometricLossOutput::pixel_error_map`, `roi_weights_`, `ssim_forward_pass_kernel` `B` & `D`.
- Produces: `PhotometricLossConfig::ssim_cs_error_weight = 0.35f`; `pixel_error_map[idx]` includes `(ssim_cs_error_weight / 3.0f) * roi_weights[idx] * clamp(1.0f - B/D, 0.0f, 1.0f)` summed over 3 channels.

- [ ] **Step 1: Write failing test in `tests/test_train.cpp`**

Add `TEST(LossesAndPriorsTest, SsimCsInjectsStructuralErrorIntoPixelErrorMap)`: construct a 32x32 image pair with identical constant local mean luminance (`0.5`) where left half is flat (`pred == gt == 0.5`), right-top (`Solid`) has high-frequency checkerboard in GT vs flat `0.5` in pred (so `1 - B/D` is large), and right-bottom is marked `MaskBand::Sky` and `MaskBand::Ignore`. Run `PhotometricLossRunner::compute` once with `ssim_cs_error_weight = 0.0f` and once with `0.35f`. Assert:
- `Solid` textured pixels have strictly larger `pixel_error_map` with `0.35f` than with `0.0f` (`delta > 0.10f`);
- `Sky` and `Ignore` pixels remain `0.0f`;
- `v_corrected_rgb` and `ssim_loss` are bit-identical between `0.0f` and `0.35f` (non-invasive to loss grads).

- [ ] **Step 2: Run test to verify it fails to compile (`ssim_cs_error_weight` not yet defined)**

Run: `cmake --build build-tests --target geosunsplat_tests`
Expected: compile error referencing `ssim_cs_error_weight`.

- [ ] **Step 3: Implement SSIM-CS error map accumulation**

In `src/engine/losses/photometric_losses.hpp`:
- Add `float ssim_cs_error_weight = 0.35f;` to `PhotometricLossConfig`.

In `src/engine/losses/photometric_losses.cu`:
- Add `float ssim_cs_error_weight` and `float* __restrict__ pixel_error_map` parameters to `ssim_forward_pass_kernel`.
- After computing `B = 2.0f * sxy + c2` and `D = sx2 + sy2 + c2` inside `if (w_sum > 1e-6f)`:
  ```cpp
  if (pixel_error_map != nullptr && ssim_cs_error_weight > 0.0f) {
    const float cs_err = clampf(1.0f - B / fmaxf(D, 1e-8f), 0.0f, 1.0f);
    const float add_v = (ssim_cs_error_weight / 3.0f) * roi_weights[idx] * cs_err;
    if (add_v > 0.0f) {
      atomicAdd(&pixel_error_map[idx], add_v);
    }
  }
  ```
- Pass `cfg.ssim_cs_error_weight, out.pixel_error_map` from `PhotometricLossRunner::compute`.

- [ ] **Step 4: Build & run photometric tests**

Run: `cmake --build build-tests --target geosunsplat_tests` and `build-tests\geosunsplat_tests.exe --gtest_filter="LossesAndPriorsTest.*"`
Expected: ALL PASS.

---

### Task 2: Backward Rasterizer Exact Removal Marginal Sensitivity & `mask_band` Affinity

**Files:**
- Modify: `src/engine/raster/raster_api.hpp:76-113`
- Modify: `src/engine/raster/raster_backward.cu:58-290, 390-720`
- Test: `tests/test_raster.cpp` (add `TEST(RasterTest, ExactRemovalMarginalSensitivityAndTransitionAffinity)`)

**Interfaces:**
- Consumes: `MaskBand` enum values (`Ignore=0, Sky=1, Transition=2, Solid=3`, verified against `src/model/types.hpp` — define matching constants or include `model/types.hpp` cleanly without circularity; check `raster_api.hpp` dependencies first).
- Produces:
  - `RasterBackwardIn::mask_band` (`const uint8_t* = nullptr`, `[H*W]`, `nullptr => all Solid`);
  - `RasterBackwardIn::hole_sens_weight` (`float = 1.0f`);
  - `GaussianGradOut::frame_splat_error` (`float* = nullptr`, per-frame $\sum_p w_i E(p)$; when non-null, backward writes `frame_splat_error` instead of `splat_error_accum`);
  - `GaussianGradOut::frame_marginal_sens` (`float* = nullptr`, per-frame $\sum_{p \in \text{fg}} m_i(p)$);
  - `GaussianGradOut::frame_transition_weight` (`float* = nullptr`, per-frame $\sum_{p \in \text{Trans}} w_i$);
  - `GaussianGradOut::frame_fg_weight` (`float* = nullptr`, per-frame $\sum_{p \in \text{fg}} w_i$).

- [ ] **Step 1: Verify `MaskBand` values & write failing test in `tests/test_raster.cpp`**

Verify `MaskBand` values in `src/model/types.hpp`.
Add `TEST(RasterTest, ExactRemovalMarginalSensitivityAndTransitionAffinity)` testing all 5 scenarios in a single 64x64 pinhole frame:
1. Two identical opaque white splats stacked at `(x=-0.8, y=0, z=3.0)` and `(x=-0.8, y=0, z=3.05)` (`Solid` region): assert `sens[front] > 2.2f * sens[back]` and `sens[back]` is tiny relative to single-layer wall.
2. Single-layer black splat over black background at `(x=+0.8, y=0, z=3.0)` (`Solid` region) with **`v_rgb == 0` and `pixel_error_map == 0`** (converged/saturated wall, Review Focus #1): assert `sens[single_black] > 5.0f * sens[stacked_back]` and strictly finite `> 0`.
3. High-contrast dark splat over bright background at `(x=0, y=-0.8, z=3.0)` whose center pixels are `MaskBand::Transition` and adjacent surround pixels are `MaskBand::Sky`: assert `sens[wire] > 5.0f * sens[stacked_back]`, `frame_transition_weight[wire] > 0`, and `frame_transition_weight[wire] / frame_fg_weight[wire] > 0.90f` (undiluted by adjacent `Sky` pixels!).
4. Pure `Sky` floater splat at `(x=0, y=+0.8, z=3.0)` over `MaskBand::Sky` pixels: assert `sens[sky_floater] == 0.0f` and `frame_fg_weight[sky_floater] == 0.0f`.
5. Unmasked run (`mask_band = nullptr`, Review Focus #5): assert `frame_transition_weight == 0`, `frame_fg_weight > 0`, `sens > 0` for all visible splats without NaN.

- [ ] **Step 2: Run build to confirm test fails before implementation**

Run: `cmake --build build-tests --target geosunsplat_tests`
Expected: compile error on new `RasterBackwardIn` / `GaussianGradOut` fields.

- [ ] **Step 3: Implement Approach A exact removal marginal sensitivity in `raster_api.hpp` and `raster_backward.cu`**

In `src/engine/raster/raster_api.hpp`:
- Add `const uint8_t* mask_band = nullptr;` and `float hole_sens_weight = 1.0f;` to `RasterBackwardIn`.
- Add `float* frame_splat_error = nullptr;`, `float* frame_marginal_sens = nullptr;`, `float* frame_transition_weight = nullptr;`, `float* frame_fg_weight = nullptr;` to `GaussianGradOut`.

In `src/engine/raster/raster_backward.cu`:
- Add to `BackwardSmemBase`:
  ```cpp
  float pix_A_after[kMaxMicroPixels][3];
  float pix_T_final[kMaxMicroPixels];
  uint64_t fg_mask_bits;
  uint64_t trans_mask_bits;
  ```
- In Step A (before pixel loop), lane 0 zeros `smem.fg_mask_bits = 0ull; smem.trans_mask_bits = 0ull;` + `__syncwarp()`.
- For each pixel `pix`, read `const uint8_t band = (grad_in.mask_band != nullptr) ? grad_in.mask_band[pix] : 3u;` (matching `MaskBand::Solid = 3, Transition = 2, Sky = 1, Ignore = 0` — `static_assert` against `MaskBand` enum!).
  - `const bool is_fg = (band == 3u || band == 2u);`
  - `const bool is_trans = (band == 2u);`
  - Include `(need_sens || need_trans || need_fg_w) && is_fg` in `has_pix_sup`.
  - When `is_active`: initialize `smem.pix_T_final[dst] = T_final`, `smem.pix_A_after[dst][0..2] = T_final * bg_{r,g,b}`; set bit `dst` in `fg_mask_bits` (if `is_fg`) and `trans_mask_bits` (if `is_trans`) via warp `__ballot_sync` + single lane write (zero atomics!).
- Inside the back-to-front splat loop (lines 515–615), before updating `smem.pix_T[p]` / `smem.pix_A_after[p]`:
  - Read `const bool p_fg = ((smem.fg_mask_bits >> p) & 1ull) != 0ull;`
  - Read `const bool p_trans = ((smem.trans_mask_bits >> p) & 1ull) != 0ull;`
  - When `need_sens`:
    ```cpp
    const float inv_oma = 1.0f / one_m_alpha;
    const float a0 = smem.pix_A_after[p][0];
    const float a1 = smem.pix_A_after[p][1];
    const float a2 = smem.pix_A_after[p][2];
    if (p_fg && !suppress_ghost_meta) {
      const float dc0 = alpha * (T_i * c_r - a0 * inv_oma);
      const float dc1 = alpha * (T_i * c_g - a1 * inv_oma);
      const float dc2 = alpha * (T_i * c_b - a2 * inv_oma);
      const float dt = alpha * smem.pix_T_final[p] * inv_oma;
      const float front_w = 0.25f + 0.75f * T_i;
      g_sens += ((dc0 * dc0 + dc1 * dc1 + dc2 * dc2) * (1.0f / 3.0f) +
                 hole_sens_w * dt * dt) * front_w;
    }
    smem.pix_A_after[p][0] = a0 + w_i * c_r;
    smem.pix_A_after[p][1] = a1 + w_i * c_g;
    smem.pix_A_after[p][2] = a2 + w_i * c_b;
    ```
  - When `p_fg && !suppress_ghost_meta`: `g_fg_w += w_i;` and if `p_trans`: `g_trans += w_i;`.
- At end of splat batch (after pixel loop), `flush_atomic` `g_err` to `grad_out.frame_splat_error ? grad_out.frame_splat_error : grad_out.splat_error_accum`, and `flush_atomic` `g_sens`, `g_trans`, `g_fg_w` to `frame_marginal_sens`, `frame_transition_weight`, `frame_fg_weight` when non-null.

- [ ] **Step 4: Build & run all raster tests (including existing FD parity tests)**

Run: `cmake --build build-tests --target geosunsplat_tests` and `build-tests\geosunsplat_tests.exe --gtest_filter="RasterTest.*"`
Expected: ALL PASS (including existing `CentralFiniteDifferenceGradientParity`).

---

### Task 3: Sparse Per-Step Post-Update, Linear-$\sigma$ Exploration Noise & Unified Behind-Firewall

**Files:**
- Modify: `src/engine/losses/grazing_surfel_prior.hpp:35-79, 150-173`
- Modify: `src/engine/losses/grazing_surfel_prior.cu:520-570, 770-850, 980-1060`
- Test: `tests/test_train.cpp` (add `TEST(LossesAndPriorsTest, UnifiedBehindFirewallAndSparsePostStepDensityUpdate)`)

**Interfaces:**
- Consumes: `frame_splat_error`, `frame_marginal_sens`, `frame_transition_weight`, `frame_fg_weight`, `frame_blend_weight`, `frame_screen_share`, `splat_touched` from Task 2; `behind_ema`, `front_ema`, `obs_ema` from `MrnfController` (Task 4).
- Produces:
  - `SplatRegularizerConfig::max_screen_share_weight = 0.0f` (deduplicated from `JointAdamOptimizer`'s flat-preserving hinge);
  - `SplatRegularizerInput::behind_distrust = nullptr` (when non-null, `GrazingSurfelPrior` uses `trust_weight = 1.0f - clamp(behind_distrust[i], 0, 1)`);
  - `launch_prepare_behind_firewall(..., const float* behind_ema = nullptr, const float* front_ema = nullptr, const float* obs_ema = nullptr, ...)` implementing the monotonic dual-denominator `[0.50, 0.85]` ramp;
  - `PostStepDensityConfig` & `PostStepDensityBuffers` + `launch_post_step_density_update(const PostStepDensityConfig& cfg, const PostStepDensityBuffers& buf, cudaStream_t stream = nullptr)`.

- [ ] **Step 1: Write failing test in `tests/test_train.cpp`**

Add `TEST(LossesAndPriorsTest, UnifiedBehindFirewallAndSparsePostStepDensityUpdate)`:
1. **Unified behind firewall**: test 4 splats via `launch_prepare_behind_firewall` with cross-window `(behind_ema, front_ema, obs_ema)`:
   - Edge splat occluded once (`b=0.05, f=0.0, w=2.5`) $\implies$ `distrust == 0.0f`;
   - Front-confirmed splat (`b=1.5, f=1.0, w=2.5`) $\implies$ `distrust == 0.0f`;
   - Soft-kill ghost (`b=1.4, f=0.1, w=2.0`, `r_eff = 0.70`) $\implies$ `distrust ≈ (0.70 - 0.50) / 0.35 ≈ 0.571f` (`< 0.75f`);
   - Confirmed ghost (`b=2.0, f=0.05, w=2.2`, `r_eff = 0.909`) $\implies$ `distrust == 1.0f` (`> 0.75f`).
   - Verify `GrazingSurfelPrior::accumulate` with `behind_distrust` yields zero surfel gradient when `distrust == 1.0f`.
2. **Sparse post-step density update ($O(N_{\text{vis}})$)**:
   - Test 3 visible splats + 1 non-visible splat:
     - Splat 0 (`touched=1, op=sigmoid(-5.3)≈0.005`, `frame_err=0.16`, `frame_sens=0.4`, `frame_trans=0.3`, `frame_fg=0.5`): `splat_error_accum += pow(0.16, 0.2)`, `error_view_count += 1`, `marginal_sens_accum += 0.4`, `sens_view_count += 1`, `transition_weight_accum += 0.3`, `transition_total_weight_accum += 0.5`, `means` displaced non-zero and strictly bounded by `0.5 * s_max` along each local axis, and all `frame_*` scratch zeroed!
     - Splat 1 (`touched=1, op=0.5`, opaque LAS surface): `means` displacement `== 0.0f` (fast-path gate `(1-0.5)^150 < 1e-7`!).
     - Splat 2 (`touched=0`, invisible in frame): `means` displacement `== 0.0f` and `sens_view_count == 0`.
     - Late iter (`iter >= 0.85 * stop_refine`): `means` displacement `== 0.0f` even for `op = 0.005`.

- [ ] **Step 2: Verify compilation fails before implementation**

Run: `cmake --build build-tests --target geosunsplat_tests`
Expected: compile error on `PostStepDensityConfig` / `launch_post_step_density_update`.

- [ ] **Step 3: Implement in `grazing_surfel_prior.hpp` and `grazing_surfel_prior.cu`**

In `src/engine/losses/grazing_surfel_prior.hpp`:
- Set `float max_screen_share_weight = 0.0f;` default in `SplatRegularizerConfig`.
- Add `const float* behind_distrust = nullptr;` to `SplatRegularizerInput`.
- Extend `launch_prepare_behind_firewall` with optional trailing parameters `const float* behind_ema = nullptr, const float* front_ema = nullptr, const float* obs_ema = nullptr` (before `cudaStream_t stream = nullptr`, keeping existing call signature clean — update caller in `trainer.cpp` in Task 5 or keep overload/default cleanly).
- Define `PostStepDensityConfig` (`iter, stop_refine, seed, noise_gain = 0.25f, OrientedCropBox cropbox`) and `PostStepDensityBuffers` (`count, vis_count, vis_gids, free_mask, splat_touched, quats, log_scales, logit_opacities, means, frame_screen_share, frame_blend_weight, frame_fg_weight, frame_splat_error, frame_marginal_sens, frame_transition_weight, splat_error_accum, error_view_count_accum, marginal_sens_accum, sens_view_count_accum, transition_weight_accum, transition_total_weight_accum`) and declare `launch_post_step_density_update(...)`.

In `src/engine/losses/grazing_surfel_prior.cu`:
- In `splat_regularizers_kernel`: when `in.behind_distrust != nullptr`, compute `trust_weight = 1.0f - clampf(in.behind_distrust[i], 0.0f, 1.0f)` (fallback to existing ratio only when `in.behind_distrust == nullptr`).
- Update `prepare_behind_firewall_kernel`:
  - `b_tot = (behind_ema ? behind_ema[g] : 0.0f) + log1pf(fmaxf(bd_acc, 0.0f))`
  - `f_tot = (front_ema ? front_ema[g] : 0.0f) + log1pf(fmaxf(fc_acc, 0.0f))`
  - `w_tot = (obs_ema ? obs_ema[g] : 0.0f) + log1pf(fmaxf(w_acc, 0.0f))`
  - When `b_tot >= 0.5f && w_tot >= 0.5f && f_tot < 0.5f * b_tot`:
    `r_eff = fminf(b_tot / fmaxf(w_tot, 1e-4f), b_tot / fmaxf(b_tot + f_tot, 1e-4f))`,
    `distrust = clampf((r_eff - 0.50f) / 0.35f, 0.0f, 1.0f)`.
- Implement `post_step_density_update_kernel` over `vis_gids` (`t < vis_count`): fold `powf(fe, 0.2f)`, fold `frame_marginal_sens` / `frame_transition_weight` / `frame_fg_weight`, apply gated linear-$\sigma$ rotated exploration noise (clamped per axis to `±0.5 * s_max` and staying inside cropbox if parent started inside), and clear all 6 per-frame scratch buffers.

- [ ] **Step 4: Build & run tests**

Run: `cmake --build build-tests --target geosunsplat_tests` and `build-tests\geosunsplat_tests.exe --gtest_filter="LossesAndPriorsTest.*"`
Expected: ALL PASS.

---

### Task 4: Unified `MrnfController` Rewrite (Anchored-MRNF v2)

**Files:**
- Modify: `src/engine/density/mrnf_controller.hpp`
- Modify: `src/engine/density/mrnf_controller.cu`
- Test: `tests/test_train.cpp` (update legacy MRNF tests + add comprehensive Anchored-MRNF v2 unit suite)

**Interfaces:**
- Consumes: per-window accumulators populated by Tasks 2 & 3 (`splat_error_accum`, `error_view_count_accum`, `marginal_sens_accum`, `sens_view_count_accum`, `transition_weight_accum`, `transition_total_weight_accum`, `splat_weight_accum`, `behind_distrust_accum`, `front_confirm_accum`, `rendered_count_accum`, `max_screen_share_accum`, `blend_peak_accum`).
- Produces:
  - `enum class MrnfRefineMode { Full, CleanupOnly, FinalCleanup };`
  - `MrnfConfig` with `max_grow_per_step = 0` (`0 => auto ceil(0.05 * target_cap_)`), `min_split_opacity = 0.05f`, `oversize_split_fraction = 0.15f`, `reclaim_max_fraction = 0.025f`, `reclaim_step_cap = 0.02f`, `max_screen_share = 0.08f`, `solid_elongation_ratio = 6.0f`, `transition_elongation_ratio = 18.0f`, `opacity_decay = 0.004f`, `scale_decay = 0.002f`;
  - `MrnfRefineStats` (`pruned_dead`, `pruned_capsule`, `pruned_ghost`, `pruned_behind`, `pruned_stale`, `retired_dead_zone`, `exchanged_slots`, `split_oversize`, `split_need`, `split_created`, `clamped_needles`, `active_count`, `new_count`, `at_cap`);
  - `MrnfController::init(int max_cap, int initial_count, int num_views, const std::vector<float>& camera_centers_xyz, const float* init_means_dev = nullptr, float max_capsule_radius_m = 0.15f, cudaStream_t stream = nullptr)`;
  - `MrnfController::refine(int iter, const MrnfConfig& cfg, const OrientedCropBox& cropbox, MrnfModelBuffers& model, GpuBuffer<int>& out_reset_slots, GpuBuffer<int>& out_surfel_gather_map, cudaStream_t stream = nullptr, MrnfRefineMode mode = MrnfRefineMode::Full)`;
  - `MrnfController::crop_to_roi(const OrientedCropBox& cropbox, MrnfModelBuffers& model, GpuBuffer<int>& out_new_to_old, cudaStream_t stream = nullptr)`;
  - `MrnfController::on_checkpoint_restore(int restored_iter, int count, cudaStream_t stream = nullptr)`;
  - Read-only device getters: `behind_ema_data()`, `front_ema_data()`, `obs_ema_data()`;
  - View-scaled clock accessors: `view_scaled_half_life()` (`max(800, 1.5*V)`), `delayed_retirement_iters()` (`max(500, V)`).

- [ ] **Step 1: Update legacy MRNF tests & add new Anchored-MRNF v2 tests in `tests/test_train.cpp`**

Update existing MRNF tests to match the approved Anchored-MRNF v2 contracts (no `target_cap > 64` hack; Brush smooth covariance split `k_j` & $1-(1-o)^{1/\sqrt{2}}$; `view_scaled_half_life = max(800, 1.5*V)`; `delayed_retirement_iters = max(500, V)`), AND add dedicated tests covering:
1. `TEST(AnchoredMrnfV2Test, AtCapNoDeadlockAndExact1To1LowSensExchange)`:
   - At `target_cap = 200`, all 200 active, past warmup & grace: mix of 5 dead splats, 40 low-sensitivity redundant wall splats, 150 high-sensitivity keepers, and only 10 eligible high-error parents (`n_actual_parents < Q_exchange_max`, Review Focus #4).
   - Assert: dead splats pruned (`5`), exact 1-to-1 exchange retires only `5` lowest-sensitivity splats (not all `2%`), `split_created == 10`, `active_count == 200` (zero hemorrhage, zero deadlock!), and high-sensitivity splats are 100% untouched.
2. `TEST(AnchoredMrnfV2Test, SmoothCovSplitOversizeChannelAndCoplanarDisk)`:
   - Test 3 distinct geometries: needle `(0.40, 0.04, 0.04)`, flat surfel disk `(0.40, 0.40, 0.01)` (co-planar `z=2.0`), and oversized splat (`max_screen_share = 0.24 > 0.08`).
   - Assert: needle shrinks predominantly along X (`s_y, s_z` nearly unchanged); flat disk shrinks X & Y symmetrically while thickness `s_z` is preserved within `1%` AND both children remain strictly on `z = 2.0 ± 1e-4`; oversized splat is prioritized by Channel A and shrunk with `k_max = clamp(0.08/0.24, 0.35, 1/sqrt(2)) = 0.35`; opacity matches `1 - (1 - o)^{1/sqrt(2)}`.
3. `TEST(AnchoredMrnfV2Test, AdaptiveD10CapsulesAndSemanticElongationTaming)`:
   - Place dense wall points `0.05m` from camera segment 0 (`d10 ≈ 0.05 < 0.06 => disabled`) and open corridor around segment 1 (`d10 ≈ 1.0 => r = 0.15m`). Verify wall splats near segment 0 survive while floater `0.05m` from segment 1 is pruned!
   - Place two needles with aspect ratio `30:1` (`s_max / s_mid = 30`): splat A has `trans_frac = 0.0` (Solid), splat B has `trans_frac = 1.0` (Transition). After refine, verify splat A clamped to `<= 6.0x` and splat B clamped to `<= 18.0x` (and strictly `> 10.0x`!).
4. `TEST(AnchoredMrnfV2Test, LifecycleCleanupCropToRoiAndMortonFullStateParity)`:
   - Verify mature ghost pruning (`op < 0.04 && peak < 0.04`), stale unrendered pruning (`unrendered_streak >= max(2000, 2*V)`), `CleanupOnly` / `FinalCleanup` do NOT split, `crop_to_roi` removes out-of-box splats & compacts, and `morton_reorder` permutes all 9 persistent state buffers + accumulators without drift.

- [ ] **Step 2: Implement `mrnf_controller.hpp` and `mrnf_controller.cu`**

Cleanly rewrite `MrnfController` implementing every detail of Spec §5.5:
- 9 persistent buffers (`peak_blend_`, `sens_ema_`, `sens_views_ema_`, `behind_ema_`, `front_ema_`, `obs_ema_`, `trans_frac_ema_`, `birth_iter_`, `visit_state_`), initialized cleanly in `init` (`peak_blend_ = 0.5f`, others `0`) and reset safely in `on_checkpoint_restore`.
- GPU `d10` adaptive camera capsule radius kernel (1 block per capsule segment scanning `init_means_dev` with small thread-local top-10 min-distance reduction; falls back to `max_capsule_radius_m` when `init_means_dev == nullptr`).
- Single unified 6-phase `refine` pipeline with `Full` / `CleanupOnly` / `FinalCleanup` modes:
  - Phase 1: $V$-scaled EMA decay + fusion + `active_before_prune` + `view_err` (support fallback `error_view_count_accum == nullptr` using `rendered_count_accum` so standalone callers remain ergonomic);
  - Phase 2: Universal hard pruning (non-finite / `q_norm2 < 1e-12` / `max_scale > max_world_scale_frac * scene_scale` / `op < 1/255` / `d10` capsule / mature ghost / dual-denominator behind ghost / stale unrendered);
  - Phase 3: Compute `NEED^3`, cap-relative `max_grow`, `free_cap` (including `tail_room` up to `target_cap_`), `Q_exchange_max`, then run Channel A (15% Oversize) + Channel B (NEED³ with `cropbox_growth_inside`) Gumbel-top-k selection setting `is_parent_flag_`;
  - Phase 4: Dead-zone retirement (`peak_blend_ < 0.01`, up to 1% cap) + exact 1-to-1 matched living-victim marginal-sensitivity exchange (ranking by $\tilde{M}_i = \text{sens\_ema} / \max(\text{sens\_views\_ema}, k(V))$, excluding `is_parent_flag_`, newborn grace, and `NEED >= 4`) + `smooth_cov_split_kernel` (Brush formula + co-planar hash sign + $1-(1-o)^{1/\sqrt{2}}$ + state inheritance/reset);
  - Phase 5: Rendered-only solid-relieved opacity decay + mild log-scale decay + 1.5× longest-axis screen-share hard clip + continuous `trans_frac_ema` soft/hard `max_elongation_ratio` needle taming;
  - Phase 6: Reset all window accumulators + readback 12-int pinned stats.
- Update `morton_reorder` to permute and zero-tail ALL 9 persistent state buffers and all accumulators; implement `crop_to_roi`.

- [ ] **Step 3: Build & run all MRNF unit tests**

Run: `cmake --build build-tests --target geosunsplat_tests` and `build-tests\geosunsplat_tests.exe --gtest_filter="OptimAndMrnfTest.*:AnchoredMrnfV2Test.*:RegressionTest.Mrnf*"`
Expected: ALL PASS.

---

### Task 5: Trainer, ScenePolicy, Lifecycle Integration & Full Build Verification

**Files:**
- Modify: `src/io/scene_policy.cpp:90-100`
- Modify: `src/engine/trainer.hpp:180-200`
- Modify: `src/engine/trainer.cpp:105-205, 424-470, 750-1065, 1395-1498`
- Test: `tests/test_train.cpp` (verify `TrainerEndToEndTest.*`, `TrainerTest.CheckpointV2SaveAndResumeContinuity`, add `TEST(TrainerEndToEndTest, StopRefineFinalCleanupPostEvalCropAndCheckpointGrace)`)

**Interfaces:**
- Consumes: Task 1 `ssim_cs_error_weight`, Task 2 `RasterBackwardIn::mask_band` & `GaussianGradOut` frame buffers, Task 3 `launch_prepare_behind_firewall` & `launch_post_step_density_update`, Task 4 `MrnfController` full API.
- Produces: complete end-to-end `Trainer` loop with $O(N_{\text{vis}})$ per-step updates, structured `[MRNF iter=...]` logging, `stop_refine` / `final_iter` cleanup, post-eval `crop_to_roi`, checkpoint grace restoration, and accurate `kBytesPerSplat = 328`.

- [ ] **Step 1: Write failing integration test in `tests/test_train.cpp`**

Add `TEST(TrainerEndToEndTest, StopRefineFinalCleanupPostEvalCropAndCheckpointGrace)`:
- Run a tiny synthetic `Trainer::run` with `iterations = 12, refine_every = 4, stop_refine = 8, crop_to_cropbox = true` with an enabled `OrientedCropBox` containing half the splats and excluding an outside splat:
  - Verify training completes without error, final eval runs before crop, and AFTER `run()` finishes, all remaining active splats lie strictly inside `cropbox`!
- Test checkpoint restore continuity (Review Focus #3): restore a converged model at `start_iter = 2000` right before a refine step (`iter = 2000 + refine_every`), run 1 refine with zero accumulated `sens_ema_`, and verify zero converged splats are evicted as zero-sensitivity victims.

- [ ] **Step 2: Wire `scene_policy.cpp`, `trainer.hpp`, and `trainer.cpp`**

In `src/io/scene_policy.cpp`:
- Update `constexpr size_t kBytesPerSplat = 328;`.

In `src/engine/trainer.hpp` & `src/engine/trainer.cpp`:
- In `Trainer::init`: build per-lens sorted camera center sequences `(camera_id, image_path, uid)` (insert a `> 2m` break or pass camera lens boundaries cleanly — or group per `camera_id` sorted by `(image_path, uid)` so consecutive segments never jump across lenses!), and pass `model_.means.data()` to `mrnf_.init(...)`.
- In `Trainer::ensure_splat_buffers`: allocate & zero `frame_splat_error_`, `frame_marginal_sens_`, `frame_transition_weight_`, `frame_fg_weight_`, `error_view_count_accum_`, `marginal_sens_accum_`, `sens_view_count_accum_`, `transition_weight_accum_`, `transition_total_weight_accum_`.
- In `Trainer::step_frame`:
  - Pass `mrnf_.behind_ema_data(), mrnf_.front_ema_data(), mrnf_.obs_ema_data()` into `launch_prepare_behind_firewall`.
  - Pass `rbin.mask_band = cfg_.use_mask ? batch.mask_band : nullptr;` and `rgout.frame_splat_error`, `rgout.frame_marginal_sens`, `rgout.frame_transition_weight`, `rgout.frame_fg_weight` into `rasterize_backward`.
  - Pass `reg_in.behind_distrust = behind_distrust_.data();` into `surfel_prior_.accumulate` (and `reg_cfg.max_screen_share_weight = 0.0f`).
  - Replace `launch_clear_vis_frame_state` with `launch_post_step_density_update` (passing `iter`, `cfg_.stop_refine`, `cfg_.seed`, `cropbox_`, `saved.vis_gids`, `saved.visible_count`, `model_*`, and all frame/window accumulators).
  - Update `MrnfModelBuffers` wiring helper so `refine`, `morton_reorder`, and `crop_to_roi` all pass the complete accumulator set cleanly.
  - Handle 3 refine triggers cleanly:
    1. `iter > 0 && cfg_.refine_every > 0 && (iter % cfg_.refine_every == 0) && iter < cfg_.stop_refine`: `Full` + structured `[MRNF iter=...]` log (every 5th refine or when `pruned + reclaimed + split > 0` at `info` / `debug`);
    2. `cfg_.stop_refine > 0 && cfg_.stop_refine < cfg_.iterations && iter == cfg_.stop_refine`: `CleanupOnly` + `morton_reorder` + log;
    3. `iter + 1 == cfg_.iterations`: `FinalCleanup` + `morton_reorder` + log.
- In `Trainer::restore_from_checkpoint`: call `mrnf_.on_checkpoint_restore(start_iter_, int(model_.count()), active_stream)` and zero per-window accumulators.
- In `Trainer::run`: after `evaluate()` completes (when `!stopped && cfg_.crop_to_cropbox && cropbox_.enabled`), acquire `model_access_mutex_`, wait for readers, call `mrnf_.crop_to_roi(...)`, resize `model_`, permute `optimizer_` and `surfel_prior_`, call `record_params_ready(active_stream)`, and log pre/post-crop active counts.

- [ ] **Step 3: Full test suite + all CMake preset build checks**

Run (in MSVC x64 + `chcp 65001` shell):
1. `cmake --build build-tests --target geosunsplat_tests`
2. `ctest --test-dir build-tests --output-on-failure`
3. `cmake --build build-windows-headless --target GeosunSplat`
4. `cmake --build build-windows-delivery --target GeosunSplat`
5. `scripts\build-windows-release.cmd` (if GUI build preset configured)
Expected: 100% CTest pass, 0 new warnings across all presets.
