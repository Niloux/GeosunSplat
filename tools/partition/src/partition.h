#pragma once

// Scene partition, ported from spirula-studio's data/ScenePartition.{h,cpp},
// VoronoiPartition.h and core/GraphCut.h. It decides who sees what (tracks,
// projection, or camera proximity), cuts the joint camera/point visibility
// graph into parts under an image cap, gives each part the space its points
// own (a LabelField), and the ring of outside cameras it borrows.

#include "camera.h"
#include "colmap.h"
#include "graph_cut.h"
#include "label_field.h"

#include <atomic>
#include <functional>
#include <memory>

namespace part {

enum class CovisibilitySource { Auto = 0, Tracks, Projection, Proximity };
const char* covisibility_source_name(CovisibilitySource s);
bool covisibility_source_from_name(const std::string& s, CovisibilitySource& out);

enum class PartitionMethod { Graph = 0, ViewGraph, Voronoi };
const char* partition_method_name(PartitionMethod m);
bool partition_method_from_name(const std::string& s, PartitionMethod& out);

struct PartitionOptions {
    PartitionMethod method = PartitionMethod::ViewGraph;
    int parts = 0;
    // Hard ceiling on a part's core cameras: a bigger part is bisected again.
    // Ring cameras are extra, so a part's image folder may hold more than this.
    int max_images = 600;
    // Parts with fewer core cameras are absorbed by the nearest remaining
    // part instead of being trained as their own model. 0 keeps the legacy
    // heuristic (2 cameras / 2% of the dataset).
    int min_images = 0;
    float ring_fraction = 0.1f;
    int ring_min_points = 20;
    float outside_seed_fraction = 0.2f;
    // Dense seeds outside a part fade from near to far by distance to that
    // part's own region.
    float outside_near_fraction = 0.5f;
    float outside_far_fraction = 0.1f;
    int max_seeds = 1000000;
    CovisibilitySource source = CovisibilitySource::Auto;
    int max_projected_points = 200000;
    float projection_depth_slack = 0.0f;
    int proximity_neighbours = 8;
    // Dense seed cloud (points3D.ply). When set, point ownership comes from the
    // cameras that actually see each dense point instead of the nearest sparse
    // point; empty keeps the sparse-point label field.
    std::string dense_ply;
    // A dense point needs at least this many core cameras; ring cameras are
    // added to make up the difference.
    int visibility_min_coverage = 3;
    // Cap on coverage-ring cameras per part, as a fraction of its core size.
    float coverage_ring_fraction = 0.1f;
    // Sparse points own their region through their tracks; the dense cloud only
    // fills the gaps where the nearest sparse point is farther than this factor
    // times the median sparse spacing. 0 seeds the field from the dense cloud
    // everywhere instead.
    float sparse_gap_factor = 2.0f;
};

struct Covisibility {
    std::vector<int64_t> beg;       // [num_rows + 1]
    std::vector<int32_t> frame;     // frame indices per row
    std::vector<int32_t> point_row; // per point, its row (projection only)
    part::graph::WeightedGraph cameras;
    bool camera_graph_built = true;
    CovisibilitySource source = CovisibilitySource::Proximity;

    int64_t num_points() const {
        if (!point_row.empty()) return (int64_t)point_row.size();
        return beg.empty() ? 0 : (int64_t)beg.size() - 1;
    }
    int64_t begin(int64_t i) const {
        return beg[(size_t)(point_row.empty() ? i : point_row[(size_t)i])];
    }
    int64_t end(int64_t i) const {
        return beg[(size_t)(point_row.empty() ? i : point_row[(size_t)i]) + 1];
    }
    bool has_tracks() const { return !frame.empty(); }
};

using PartitionLog = std::function<void(const std::string&)>;

struct ScenePartition {
    int num_parts = 0;
    CovisibilitySource source = CovisibilitySource::Proximity;
    PartitionOptions options;
    std::vector<std::string> frame_names;      // leaf/relative names
    std::vector<int32_t> frame_label;
    std::vector<std::vector<int32_t>> ring;
    std::vector<int32_t> point_label;
    std::vector<std::vector<int64_t>> part_points;
    std::shared_ptr<LabelField> field;
    std::vector<float> frame_centers;
    std::vector<int32_t> core_pieces;
    double cut_fraction = 0.0;
    std::vector<float> view_share;

    // Per dense seed (points3D.ply order) the part whose cameras see it most;
    // -1 for points no core camera sees. Empty when the visibility pass did not
    // run, in which case prepare falls back to the label field.
    std::vector<int32_t> dense_label;
    // Coverage report: counts over dense points, for the log and partition.json.
    int64_t dense_points = 0;
    int64_t uncovered_points = 0;
    int64_t coverage_data_limited = 0;   // owned points with < min_coverage views in the dataset
    std::vector<int64_t> coverage_under_before;
    std::vector<int64_t> coverage_under_after;
    std::vector<int64_t> coverage_ring_added;
    std::vector<double> coverage_mean;
    std::vector<int64_t> coverage_points;   // dense points each part owns

    // Seed mix of the label field: sparse points that own their region through
    // their tracks, plus dense points that fill the sparse gaps.
    int64_t sparse_seeds = 0;
    int64_t sparse_track_votes = 0;
    int64_t gap_seeds = 0;
    // Gap seeds whose owner has fewer than min_coverage cameras, and how many of
    // them agree with the nearest sparse point's track label.
    int64_t gap_weak = 0;
    int64_t gap_agree = 0;
    int64_t gap_compared = 0;
    // Median distance from a dense point to the nearest sparse point; the gap
    // threshold is sparse_gap_factor times this.
    double sparse_spacing = 0.0;

    bool empty() const { return num_parts == 0; }
    std::vector<int32_t> frames_of(int part) const;
    int64_t core_count(int part) const;
};

Covisibility build_covisibility(const Dataset& ds, const PartitionOptions& opt,
                                const PartitionLog& log = {},
                                const std::atomic<bool>* cancel = nullptr);

bool tracks_usable(const Dataset& ds);

ScenePartition partition_scene(const Dataset& ds, const Covisibility& cov,
                               const PartitionOptions& opt,
                               const PartitionLog& log = {},
                               const std::atomic<bool>* cancel = nullptr);

// partition.json beside <stem>.bin, the same format spirula writes.
void write_partition(const ScenePartition& p, const std::string& json_path,
                     const std::string& dataset);
ScenePartition read_partition(const std::string& json_path, std::string* dataset = nullptr);

}  // namespace part
