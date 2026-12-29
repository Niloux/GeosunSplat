/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "istrategy.hpp"
#include "kernels/densification_kernels.hpp"
#include "kernels/mrnf_kernels.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "optimizer/scheduler.hpp"
#include "strategy_utils.hpp"
#include <cassert>
#include <limits>
#include <memory>

class MRNFStrategyTest_MortonReorderKeepsFarMaskPublished_Test;
class MRNFStrategyTest_RefineOutOfVramIsUndoneToTheRowsItStartedFrom_Test;
class MRNFStrategyTest_GrowthExchangeSkipsNewbornsUntilScored_Test;
class MRNFStrategyTest_GrowthExchangeMarksSplitParentsAndChildrenNewborn_Test;
class MRNFStrategyTest_RemoveGaussiansKeepsGrowthExchangeStateAligned_Test;
class MRNFStrategyTest_GrowthExchangeRanksByCoverageWithoutViewCounts_Test;
class MRNFStrategyTest_GrowthExchangeMatchesDemandWithoutDeletingParents_Test;
class MRNFStrategyTest_GrowthExchangeCosineQuotaAtStartMiddleAndEnd_Test;
class MRNFStrategyTest_NeedGuidedGrowthAtTheCap_Test;
class MRNFStrategyTest_RefineErrorIsTheCompressedViewMean_Test;
class MRNFStrategyTest_GrowthExchangeRanksByContributionPerView_Test;
class MRNFStrategyTest_SplitAtTheCapConservesTheOpacity_Test;
class MRNFStrategyTest_LateLrAnnealDecaysOpacityAndColorAfterGrowth_Test;
class MRNFStrategyTest_EdgeGuidanceFactorPrefersHigherPrecomputedEdgeScores_Test;
class MRNFStrategyTest_GrowAndSplitResetsOptimizerStateForParents_Test;
class MRNFStrategyTest_SHDegree0KeepsShNEmptyAndFusedAdamUsableAfterGrowth_Test;
class MRNFStrategyTest_GrowAndSplitUsesIgsPlusSplitRule_Test;
class MRNFStrategyTest_GrowAndSplitWithoutMaxCapExtendsBookkeepingMasks_Test;
class MRNFStrategyTest_DeletedMaskCapacityGrowthPreservesExistingRows_Test;
class MRNFStrategyTest_GrowAndSplitReplacementSkipsZeroWeightCandidates_Test;
class MRNFStrategyTest_GrowAndSplitReusesFreeSlotsBeforeAppending_Test;
class MRNFStrategyTest_FreeSlotCountIsExactPastFloat32Precision_Test;
class MRNFStrategyTest_ChunkedChildPlacementMatchesSingleChunk_Test;
class MRNFStrategyTest_SerializeRoundTripPreservesFreeMask_Test;
class MRNFStrategyTest_SerializeRoundTripPreservesLrScheduleState_Test;
class MRNFStrategyTest_DeserializeResizesTransientBuffersToLoadedModel_Test;
class MRNFStrategyTest_SetOptimizationParamsRecomputesDecayFromCurrentState_Test;
class MRNFStrategyTest_DegenerateBoundsStayInvalidAndKeepFiniteMeanLearningRate_Test;
class MRNFStrategyTest_LineBoundsUseFiniteSceneScaleForMeanLearningRate_Test;
class CropDampingStrategyTest_MrnfRejectedRowsAreNotRefineCandidatesAtZeroScale_Test;
class CropDampingStrategyTest_RoiGrowthShareSplitsPicksAndSpillsLeftovers_Test;
class CropDampingStrategyTest_RoiGrowthSplitCountsOnlySelectableWeights_Test;
class MRNFStrategyTest_CompactSplatsCorrectAndPeakBelowThreeX_Test;
class MRNFStrategyTest_CompactSplatsFusedPathLeavesGradsEmpty_Test;
class MRNFStrategyTest_DensificationInfoShapeIsFourRows_Test;
class MRNFStrategyTest_ZeroVisibilityProducesNoGrowth_Test;
class MRNFStrategyTest_DirectAuxiliaryGrowthPreservesPrefix_Test;
class MRNFStrategyTest_PerSplatMeanStepScalesWithExtentAndClamps_Test;
class MRNFStrategyTest_EdgeWindowNormalizesViewsAndClosesBeforeRefineBackward_Test;
class MRNFStrategyTest_CheckpointRoundTripPreservesPeakEvidenceAndSkyboxAfterSolid_Test;
class MRNFStrategyTest_CheckpointSectionStaysReadableByOlderBuilds_Test;
class MRNFStrategyTest_CheckpointRoundTripPreservesDensificationCycleStatsAndRenderedOnlyDecay_Test;
class MRNFStrategyTest_CompactSplatsPreservesJointAdamMomentsForTailSurvivors_Test;
class MRNFStrategyTest_FillFreeSlotsResetsReusedJointAdamMomentsAfterDcReg_Test;
class MRNFStrategyTest_ExchangeWindowPeakSumFp32PreventsSaturationBiasAndUlpStagnation_Test;
class MRNFStrategyTest_ScaleDecayRespectsRenderedOnlyAndFreeMask_Test;
class MRNFStrategyTest_RayDepthStateFollowsItsSplats_Test;
class MRNFStrategyTest_SparseEdgeScoreAccumulationMatchesDense_Test;
class MRNFStrategyTest_SparseStepStatsFoldMatchesDenseAcrossSteps_Test;
class MRNFStrategyTest_GrowthExchangeAndEdgeNormalization_Test;
class MRNFStrategyTest_LargeViewCountScalesPeakHalfLifeAndDelaysRetirement_Test;
class MRNFStrategyTest_BuildPruneMaskOnlyPrunesInvalidAndCapsuleSplats_Test;
class MRNFStrategyTest_RetireAndDecayDoNotExemptLargeCoveredSplats_Test;
class MRNFStrategyTest_ScreenShareClipHingeAndOversizeSplitControlNearWallGiants_Test;
class MRNFStrategyTest_GrowthExchangeViewFrequencyInvarianceAndOpacityReach_Test;
class MRNFStrategyTest_GrowthExchangeCoverageWeightedPeakSparesCornerSplatsAndFoldsAllPaths_Test;
class MRNFStrategyTest_RetireKeyProtectsActiveFewViewSolidSurfaceWithoutSlowingOccludedRetirement_Test;
class MRNFStrategyTest_DeadSplatsRetireBelowCapAndAtStopRefineWithFreshExchangeWindow_Test;
class MRNFStrategyTest_CoverageWeightedRefineErrorResistsFarViewDilutionAndFloorInflation_Test;
class MRNFStrategyTest_GrowthExchangeContraharmonicAreaSparesMultiScaleCloseUpDetail_Test;
class MRNFStrategyTest_CoverageWeightedEdgeScoresResistFarViewDilutionAcrossDenseAndFusedPaths_Test;
class MRNFStrategyTest_Fp16ResidentStatsCompactionSaturationOverflowGuardAndLegacyCheckpointCompat_Test;
class MRNFStrategyTest_NoiseStride4FlushesAndScalesAmplitude_Test;
class Phase1PhotometricTest_MrnfCameraFreeSpaceEnvelope_Test;
class Phase1PhotometricTest_MrnfCameraFreeSpaceEnvelopeTightSpotDoesNotCrushWideCorridor_Test;

namespace geosun::splat::training {

    inline constexpr float kFarMaskOrbits = 2.0f;

    // Child rows of one split chunk in parent order: the reused free slots, then the appended rows.
    geosun::splat::core::Tensor split_child_rows(const geosun::splat::core::Tensor& reused_rows, size_t first_appended_row, size_t appended);

    class MRNF : public IStrategy, public ICheckpointStateAdopter {
    public:
        MRNF() = delete;
        explicit MRNF(geosun::splat::core::SplatData& splat_data);

        MRNF(const MRNF&) = delete;
        MRNF& operator=(const MRNF&) = delete;
        MRNF(MRNF&&) = delete;
        MRNF& operator=(MRNF&&) = delete;

        void initialize(const geosun::splat::core::param::OptimizationParameters& optimParams) override;
        void pre_step(int iter, RenderOutput& render_output) override;
        void post_render(int iter, RenderOutput& render_output) override;
        void post_backward(int iter, RenderOutput& render_output) override;
        bool is_refining(int iter) const override;
        void step(int iter) override;
        [[nodiscard]] geosun::splat::core::Tensor rendered_support_counts() const override { return _rendered_count; }

        void for_each_gaussian_row(const std::function<void(geosun::splat::core::Tensor&)>& visit) override;

        geosun::splat::core::SplatData& get_model() override { return *_splat_data; }
        const geosun::splat::core::SplatData& get_model() const override { return *_splat_data; }

        void remove_gaussians(const geosun::splat::core::Tensor& mask) override;

        AdamOptimizer& get_optimizer() override {
            assert(_optimizer);
            return *_optimizer;
        }
        const AdamOptimizer& get_optimizer() const override {
            assert(_optimizer);
            return *_optimizer;
        }

        void serialize(std::ostream& os) const override;
        void deserialize(std::istream& is) override;
        [[nodiscard]] bool has_trailing_state() const override { return true; }
        void serialize_trailing_state(std::ostream& os) const override;
        void deserialize_trailing_state(std::istream& is) override;
        bool has_checkpoint_runtime_state() const noexcept override { return static_cast<bool>(_optimizer); }
        bool can_adopt_checkpoint_state(const IStrategy& loaded) const noexcept override;
        void adopt_checkpoint_state(IStrategy& loaded) noexcept override;
        const char* strategy_type() const override { return "mrnf"; }

        void reserve_optimizer_capacity(size_t capacity) override;
        void set_optimization_params(const geosun::splat::core::param::OptimizationParameters& params) override;
        void restart_mean_lr() override;
        void set_training_dataset(std::shared_ptr<CameraDataset> views) override;
        std::shared_ptr<CameraDataset> get_training_dataset() const override { return _views; }
        bool prepare_edge_score_tracking(int iter) override;
        geosun::splat::core::Tensor edge_score_scratch(int iter) override;
        void on_edge_score_accumulated(int iter) override;
        [[nodiscard]] size_t strategy_aux_gpu_bytes() const noexcept override;
        geosun::splat::core::Tensor blend_peak_scratch(int iter) override;
        // The shape regularisers act on rendered splats only.
        bool regularize_rendered_only() const override { return true; }
        [[nodiscard]] const geosun::splat::core::Tensor& camera_free_space_capsules() const override {
            return _camera_free_space_capsules;
        }
        bool prepare_fused_post_backward(int iter, bool refining_this_iter, size_t n,
                                         size_t nnz, const int32_t* vis_gids,
                                         void* stream, gsplat_lfs::FusedScatterPostBwd& out) override;
        void mark_fused_post_backward_applied(int iter, void* stream) override;

        // Configures a per-step & post-refine seam-band max-axis log-scale guard so oblique
        // splats within +/-band_width_m of a partition core boundary cannot bleed across seams.
        void set_seam_scale_guard(const kernels::SeamScaleGuardConfig& cfg) noexcept {
            _seam_scale_guard = cfg;
        }
        [[nodiscard]] const kernels::SeamScaleGuardConfig& seam_scale_guard() const noexcept {
            return _seam_scale_guard;
        }

    private:
        friend class ::MRNFStrategyTest_MortonReorderKeepsFarMaskPublished_Test;
        friend class ::MRNFStrategyTest_RefineOutOfVramIsUndoneToTheRowsItStartedFrom_Test;
        friend class ::MRNFStrategyTest_EdgeWindowNormalizesViewsAndClosesBeforeRefineBackward_Test;
        friend class ::MRNFStrategyTest_EdgeGuidanceFactorPrefersHigherPrecomputedEdgeScores_Test;
        friend class ::MRNFStrategyTest_GrowAndSplitResetsOptimizerStateForParents_Test;
        friend class ::MRNFStrategyTest_SHDegree0KeepsShNEmptyAndFusedAdamUsableAfterGrowth_Test;
        friend class ::MRNFStrategyTest_GrowAndSplitUsesIgsPlusSplitRule_Test;
        friend class ::MRNFStrategyTest_GrowAndSplitWithoutMaxCapExtendsBookkeepingMasks_Test;
        friend class ::MRNFStrategyTest_DeletedMaskCapacityGrowthPreservesExistingRows_Test;
        friend class ::MRNFStrategyTest_GrowAndSplitReplacementSkipsZeroWeightCandidates_Test;
        friend class ::MRNFStrategyTest_GrowAndSplitReusesFreeSlotsBeforeAppending_Test;
        friend class ::MRNFStrategyTest_FreeSlotCountIsExactPastFloat32Precision_Test;
        friend class ::MRNFStrategyTest_ChunkedChildPlacementMatchesSingleChunk_Test;
        friend class ::MRNFStrategyTest_SerializeRoundTripPreservesFreeMask_Test;
        friend class ::MRNFStrategyTest_SerializeRoundTripPreservesLrScheduleState_Test;
        friend class ::MRNFStrategyTest_DeserializeResizesTransientBuffersToLoadedModel_Test;
        friend class ::MRNFStrategyTest_SetOptimizationParamsRecomputesDecayFromCurrentState_Test;
        friend class ::MRNFStrategyTest_DegenerateBoundsStayInvalidAndKeepFiniteMeanLearningRate_Test;
        friend class ::MRNFStrategyTest_LineBoundsUseFiniteSceneScaleForMeanLearningRate_Test;
        friend class ::CropDampingStrategyTest_MrnfRejectedRowsAreNotRefineCandidatesAtZeroScale_Test;
        friend class ::CropDampingStrategyTest_RoiGrowthShareSplitsPicksAndSpillsLeftovers_Test;
        friend class ::CropDampingStrategyTest_RoiGrowthSplitCountsOnlySelectableWeights_Test;
        friend class ::MRNFStrategyTest_CompactSplatsCorrectAndPeakBelowThreeX_Test;
        friend class ::MRNFStrategyTest_CompactSplatsFusedPathLeavesGradsEmpty_Test;
        friend class ::MRNFStrategyTest_DensificationInfoShapeIsFourRows_Test;
        friend class ::MRNFStrategyTest_ZeroVisibilityProducesNoGrowth_Test;
        friend class ::MRNFStrategyTest_DirectAuxiliaryGrowthPreservesPrefix_Test;
        friend class ::MRNFStrategyTest_PerSplatMeanStepScalesWithExtentAndClamps_Test;
        friend class ::MRNFStrategyTest_RayDepthStateFollowsItsSplats_Test;
        friend class ::MRNFStrategyTest_LateLrAnnealDecaysOpacityAndColorAfterGrowth_Test;
        friend class ::MRNFStrategyTest_GrowthExchangeSkipsNewbornsUntilScored_Test;
        friend class ::MRNFStrategyTest_GrowthExchangeMarksSplitParentsAndChildrenNewborn_Test;
        friend class ::MRNFStrategyTest_RemoveGaussiansKeepsGrowthExchangeStateAligned_Test;
        friend class ::MRNFStrategyTest_GrowthExchangeRanksByCoverageWithoutViewCounts_Test;
        friend class ::MRNFStrategyTest_GrowthExchangeMatchesDemandWithoutDeletingParents_Test;
        friend class ::MRNFStrategyTest_GrowthExchangeCosineQuotaAtStartMiddleAndEnd_Test;
        friend class ::MRNFStrategyTest_NeedGuidedGrowthAtTheCap_Test;
        friend class ::MRNFStrategyTest_RefineErrorIsTheCompressedViewMean_Test;
        friend class ::MRNFStrategyTest_GrowthExchangeRanksByContributionPerView_Test;
        friend class ::MRNFStrategyTest_SplitAtTheCapConservesTheOpacity_Test;
        friend class ::MRNFStrategyTest_SparseEdgeScoreAccumulationMatchesDense_Test;
        friend class ::MRNFStrategyTest_SparseStepStatsFoldMatchesDenseAcrossSteps_Test;
        friend class ::MRNFStrategyTest_CheckpointRoundTripPreservesPeakEvidenceAndSkyboxAfterSolid_Test;
        friend class ::MRNFStrategyTest_CheckpointSectionStaysReadableByOlderBuilds_Test;
        friend class ::MRNFStrategyTest_CheckpointRoundTripPreservesDensificationCycleStatsAndRenderedOnlyDecay_Test;
        friend class ::MRNFStrategyTest_GrowthExchangeAndEdgeNormalization_Test;
        friend class ::MRNFStrategyTest_LargeViewCountScalesPeakHalfLifeAndDelaysRetirement_Test;
        friend class ::MRNFStrategyTest_BuildPruneMaskOnlyPrunesInvalidAndCapsuleSplats_Test;
        friend class ::MRNFStrategyTest_RetireAndDecayDoNotExemptLargeCoveredSplats_Test;
        friend class ::MRNFStrategyTest_ScreenShareClipHingeAndOversizeSplitControlNearWallGiants_Test;
        friend class ::MRNFStrategyTest_GrowthExchangeViewFrequencyInvarianceAndOpacityReach_Test;
        friend class ::MRNFStrategyTest_GrowthExchangeCoverageWeightedPeakSparesCornerSplatsAndFoldsAllPaths_Test;
        friend class ::MRNFStrategyTest_RetireKeyProtectsActiveFewViewSolidSurfaceWithoutSlowingOccludedRetirement_Test;
        friend class ::MRNFStrategyTest_DeadSplatsRetireBelowCapAndAtStopRefineWithFreshExchangeWindow_Test;
        friend class ::MRNFStrategyTest_CoverageWeightedRefineErrorResistsFarViewDilutionAndFloorInflation_Test;
        friend class ::MRNFStrategyTest_GrowthExchangeContraharmonicAreaSparesMultiScaleCloseUpDetail_Test;
        friend class ::MRNFStrategyTest_CoverageWeightedEdgeScoresResistFarViewDilutionAcrossDenseAndFusedPaths_Test;
        friend class ::MRNFStrategyTest_Fp16ResidentStatsCompactionSaturationOverflowGuardAndLegacyCheckpointCompat_Test;
        friend class ::MRNFStrategyTest_NoiseStride4FlushesAndScalesAmplitude_Test;
        friend class ::Phase1PhotometricTest_MrnfCameraFreeSpaceEnvelope_Test;
        friend class ::Phase1PhotometricTest_MrnfCameraFreeSpaceEnvelopeTightSpotDoesNotCrushWideCorridor_Test;
        friend class ::MRNFStrategyTest_CompactSplatsPreservesJointAdamMomentsForTailSurvivors_Test;
        friend class ::MRNFStrategyTest_FillFreeSlotsResetsReusedJointAdamMomentsAfterDcReg_Test;
        friend class ::MRNFStrategyTest_ExchangeWindowPeakSumFp32PreventsSaturationBiasAndUlpStagnation_Test;
        friend class ::MRNFStrategyTest_ScaleDecayRespectsRenderedOnlyAndFreeMask_Test;

        void clear_rendered_support(const geosun::splat::core::Tensor& indices);
        // Frees rows the way refine() prunes them: free mask, deleted mask, zero
        // quaternion (early exit in preprocessing) and fresh optimizer state.
        void soft_delete_rows(const geosun::splat::core::Tensor& indices);

        // Growth at the cap (mrnf_growth.cpp).
        void fold_step_error(int iter);
        void average_refine_error_over_views();
        [[nodiscard]] bool growth_exchange_active(int iter) const;
        [[nodiscard]] bool at_cap(size_t active) const;
        void fold_need_into_refine_weights();
        [[nodiscard]] int exchange_warmup_windows() const;
        [[nodiscard]] size_t exchange_quota(int iter, size_t active, size_t freed) const;
        void update_exchange_importance();
        [[nodiscard]] float exchange_view_floor() const;
        [[nodiscard]] geosun::splat::core::Tensor select_exchange_victims(
            size_t count,
            const geosun::splat::core::Tensor& excluded = {});
        [[nodiscard]] static float cap_split_axis_scale(bool at_cap);
        // Marks rows filled by growth as newborn: no importance yet and not ranked until a
        // full pass over the training views has scored them.
        void record_exchange_births(const geosun::splat::core::Tensor& split_parents = {});
        void reset_exchange_window_outputs();
        void reset_exchange_state();

        // Retire quota (mrnf_retire.cpp).
        [[nodiscard]] bool peak_rows_on() const;
        // Sizes the peak rows to the model (new rows zero), or drops them without peak rows.
        void ensure_peak_rows();
        // The retire start and the peak rows: version 4 sections end with them, the trailing state holds them since.
        void write_peak_state(std::ostream& os) const;
        void read_peak_state(std::istream& is);
        // Active densification-cycle statistics preserved across checkpoint resume since trailing state v2.
        void write_cycle_stats_state(std::ostream& os) const;
        void read_cycle_stats_state(std::istream& is);
        void flush_blend_peak_scale();
        void fold_blend_peak(bool clear_step_peak = true);
        [[nodiscard]] double peak_half_life_steps() const;
        [[nodiscard]] int min_retire_iter() const;
        void retire_lowest_reach(int iter, geosun::splat::core::Tensor& prune_mask, bool dead_only = false);
        // MRNF_RETIRE_SHARE x live at iter, tapering linearly from first_iter (the first refine at the
        // cap) to 0 at stop; 0 before the cap.
        [[nodiscard]] static size_t retire_count(int iter, int first_iter, int stop, size_t live);
        // Adds the retirees to prune_mask and returns their count.
        size_t mark_retirees(int iter, geosun::splat::core::Tensor& prune_mask, bool dead_only = false);
        [[nodiscard]] geosun::splat::core::Tensor build_prune_mask();
        void prune_at_step(int iter, bool retire_dead);

        void refine(int iter);
        struct GrowthResult {
            geosun::splat::core::Tensor split_indices;
            geosun::splat::core::Tensor exchange_victim_indices;
            int replacement_count = 0;
            int growth_count = 0;
            size_t exchange_victims = 0;
        };
        // refine_candidates defaults to compute_refine_candidates().
        GrowthResult grow_and_split(
            int iter,
            int pruned_count,
            geosun::splat::core::Tensor refine_candidates = {},
            size_t exchange_quota = 0);
        // Splits the given parents and places their children (free slots first,
        // then appended rows) in chunks of at most chunk_rows children.
        // Returns {children placed in free slots, children appended}. split_at_cap selects the split at
        // the cap (cap_split_axis_scale).
        std::pair<size_t, size_t> split_parents_into_children(const geosun::splat::core::Tensor& split_indices,
                                                              size_t chunk_rows, bool split_at_cap = false);
        [[nodiscard]] bool screen_share_shrink_active(int iter) const;
        [[nodiscard]] geosun::splat::core::Tensor compute_refine_candidates() const;
        void apply_decay(int iter);
        void inject_noise(int iter, float amplitude_scale = 1.0f);
        void maybe_inject_noise(int iter, size_t n, bool refining_this_iter);
        void compact_splats(const geosun::splat::core::Tensor& keep_mask);
        void compute_bounds();
        void sync_mean_learning_rate();
        void apply_late_lr_anneal(int iter);
        void ensure_densification_info_shape();
        void enforce_max_cap();
        void refresh_decay_schedule_from_current_state();
        void reset_edge_accumulator();
        [[nodiscard]] geosun::splat::core::Tensor visibility_accumulator() const;
        void refresh_camera_hull();
        void build_camera_free_space_envelope();
        void refresh_far_field_mask(size_t n);
        void publish_mean_step_far_mask();
        void ensure_mean_step_far_mask();
        // Keeps one ray-depth row per splat (new rows unobserved) and hands it to the optimizer
        // with the current step bound; releases it when ray_depth_lr is 0.
        void sync_ray_depth();
        void ensure_ray_depth_rows(size_t n);
        [[nodiscard]] size_t densification_row_count() const;
        // Gumbel top-k picks split between the crop box ROI and the rest by the growth share.
        [[nodiscard]] geosun::splat::core::Tensor sample_with_roi_share(
            const geosun::splat::core::Tensor& weights,
            int k,
            uint64_t seed);
        [[nodiscard]] geosun::splat::core::Tensor sample_gumbel_topk(
            const geosun::splat::core::Tensor& weights,
            int k,
            uint64_t seed);
        size_t append_child_rows(
            const geosun::splat::core::Tensor& child_means,
            const geosun::splat::core::Tensor& child_rotations,
            const geosun::splat::core::Tensor& child_log_scales,
            const geosun::splat::core::Tensor& child_sh0,
            const geosun::splat::core::Tensor& child_shN,
            const geosun::splat::core::Tensor& child_raw_opacities,
            size_t append_start,
            size_t K,
            const geosun::splat::core::Tensor* child_sb = nullptr);
        size_t active_count() const;
        size_t free_count() const;
        [[nodiscard]] geosun::splat::core::Tensor get_active_indices() const;
        void mark_as_free(const geosun::splat::core::Tensor& indices);
        std::pair<geosun::splat::core::Tensor, int64_t> fill_free_slots_with_data(
            const geosun::splat::core::Tensor& positions,
            const geosun::splat::core::Tensor& rotations,
            const geosun::splat::core::Tensor& scales,
            const geosun::splat::core::Tensor& sh0,
            const geosun::splat::core::Tensor& shN,
            const geosun::splat::core::Tensor& opacities,
            int64_t count,
            const geosun::splat::core::Tensor* sb_params = nullptr);
        [[nodiscard]] size_t reserved_trainable_capacity() const;
        [[nodiscard]] mrnf_strategy::EdgeGuidance edge_guidance();

        std::unique_ptr<AdamOptimizer> _optimizer;
        std::unique_ptr<ExponentialLR> _scheduler;
        geosun::splat::core::SplatData* _splat_data = nullptr;
        std::unique_ptr<const geosun::splat::core::param::OptimizationParameters> _params;

        std::shared_ptr<CameraDataset> _views;

        geosun::splat::core::Tensor _rendered_count;
        // Window error per splat: the compressed sum over views, the view mean from the start of refine().
        geosun::splat::core::Tensor _refine_weight_max;
        geosun::splat::core::Tensor _precomputed_edge_scores;
        bool _edge_precompute_valid = false;
        geosun::splat::core::Tensor _edge_score_sum;
        geosun::splat::core::Tensor _edge_view_counts;
        geosun::splat::core::Tensor _edge_view_scores;
        int _edge_sample_count = 0;
        bool _edge_view_scores_clean = false;
        geosun::splat::core::Tensor _far_field_mask;
        geosun::splat::core::Tensor _camera_free_space_capsules; // [K, 8]: (ax, ay, az, r_sq, bx, by, bz, 0)
        // [N, ray_depth::kStateStride] ray-depth rows; transient (fresh after a resume).
        geosun::splat::core::Tensor _ray_depth_state;
        float _cam_centroid[3] = {0.0f, 0.0f, 0.0f};
        float _orbit_radius = 0.0f;
        bool _camera_hull_valid = false;
        geosun::splat::core::Tensor _free_mask;
        bool _topology_frozen = false;

        // Growth exchange state; transient (rebuilt after a resume).
        geosun::splat::core::Tensor _exchange_importance_sum;     // [N] Float16 faded summed blend weight over about one pass
        geosun::splat::core::Tensor _exchange_birth;              // [N] Float16 window in which the row was last filled
        geosun::splat::core::Tensor _exchange_view_count;         // [N] Float16 faded count of covering views
        geosun::splat::core::Tensor _exchange_window_views;       // [N] Float16 window count of covering views (sat 2048)
        geosun::splat::core::Tensor _exchange_peak_sum;           // [N] Float16 faded summed (coverage * step_peak) over about one pass
        geosun::splat::core::Tensor _exchange_window_peak_sum;    // [N] Float32 window sum of (coverage * step_peak)
        geosun::splat::core::Tensor _exchange_cov_sq_sum;         // [N] Float32 faded summed coverage^2 for contraharmonic effective area
        geosun::splat::core::Tensor _exchange_window_cov_sq;      // [N] Float32 window sum of coverage^2
        geosun::splat::core::Tensor _exchange_free_before_growth; // free slots right before growth
        int _exchange_windows = 0;                      // windows in the current importance memory

        // Peak rows of the retire quota; transient (fresh after a resume).
        geosun::splat::core::Tensor _blend_peak;                                          // [N] Float16 running peak blend weight (scaled by _blend_peak_scale)
        geosun::splat::core::Tensor _step_blend_peak;                                     // [N] Float32 largest blend weight of this step (backward)
        geosun::splat::core::Tensor _renders;                                             // [N] Float16 steps rendered since birth (sat 2048)
        double _blend_peak_scale = 1.0;                                         // deferred global decay factor applied on flush
        int _fused_post_bwd_iter = -1;
        bool _pending_fused_peak_active = false;
        double _pending_fused_peak_scale = 1.0;
        geosun::splat::core::Tensor _edge_compact_scores;  // [>=nnz] compact coverage-normalized edge scores
        geosun::splat::core::Tensor _edge_compact_weights; // [>=nnz] compact coverage weights for edge accumulation
        int _fused_edge_iter = -1;
        size_t _pending_fused_edge_nnz = 0;
        const int32_t* _pending_fused_edge_vis_gids = nullptr;
        geosun::splat::core::Tensor _step_vis_gids;                                       // [nnz] sorted unique visible splat ids of current step
        size_t _step_vis_gids_model_size = 0;
        bool _has_step_vis_gids = false;
        int _retire_first_iter = -1;                                            // first refine at the cap
        int _cap_seed_step = 0;                                                 // deterministic counter for enforce_max_cap
        size_t _last_retired = 0;                                               // retirees of the current refine

        DensifyNScratch _densify_n_scratch;
        geosun::splat::core::Tensor _refine_counts_dev;
        kernels::SeamScaleGuardConfig _seam_scale_guard{};

        mrnf_strategy::MRNFBounds _bounds = {};
        bool _bounds_valid = false;
        int _pending_noise_steps = 0;
        int _refine_windows_since_bounds = 0;
        float _median_splat_extent = 0.0f;
        bool _median_splat_extent_valid = false;

        // need (optional, [n]) multiplies the weights: need-guided refill.
        [[nodiscard]] geosun::splat::core::Tensor build_replace_parent_weights(
            size_t n,
            const geosun::splat::core::Tensor& active_mask,
            const mrnf_strategy::EdgeGuidance& edge_guidance,
            const geosun::splat::core::Tensor& need = {}) const;

        // Grow MRNF bookkeeping after parameter preflight and before any
        // parameter append. This is intentionally grow-only: refine resets
        // the buffers after the append, while this step preserves their live
        // prefix across a reservation boundary.
        void ensure_auxiliary_capacity_for_growth(size_t target_size);

        // MRNF uses independent exponential schedules for mean and scale learning rates.
        double _mean_lr_unscaled = 0.0;
        double _scale_lr_current = 0.0;
        double _mean_lr_gamma = 1.0;
        double _scale_lr_gamma = 1.0;
    };

} // namespace geosun::splat::training
