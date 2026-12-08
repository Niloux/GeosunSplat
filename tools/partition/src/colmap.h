#pragma once

// COLMAP input and output for the partition tool. Reading follows
// spirula-studio's data/parsers/ColmapParser.cpp as `spirula partition split`
// uses it: every image record, frames sorted by their image path, camera-to-
// world in the OpenGL/nerfstudio convention, points in file order, and tracks
// sampled by the raw image ids. Writing emits records LichtFeld-Studio's
// COLMAP loader reads (binaries only, no 2D observations).

#include "camera.h"
#include "common.h"

namespace part {

struct Point {
    int64_t id = 0;
    double xyz[3];
    uint8_t rgb[3];
    double error = 0;
};

// The dataset spirula's ScenePartition consumes, plus what a per-part export
// has to keep: the original camera records and names.
struct Dataset {
    int64_t num_cameras = 0;

    std::vector<int32_t> camera_models;      // spirula CameraModelType (0 pinhole)
    std::vector<int32_t> camera_tiers;       // spirula CameraDistortionType
    std::vector<std::string> image_names;    // relative paths as in images.bin
    std::vector<std::string> image_paths;    // absolute paths on disk
    std::vector<std::string> mask_paths;     // "" when none

    std::vector<int32_t> widths, heights;
    // Camera-to-world [N,3,4] flat, OpenGL convention (columns x, y, z).
    std::vector<float> c2w;
    std::vector<float> intrins;             // [N,4] fx,fy,cx,cy
    std::vector<float> dist_coeffs;         // [N,8]

    // Seed cloud, file order.
    std::vector<double> xyz;
    std::vector<uint8_t> rgb;

    // Tracks by the model's raw image ids (all image records, not just kept).
    std::vector<int64_t> track_beg;
    std::vector<int32_t> track_image_id;
    std::vector<int32_t> track_point2d;

    int64_t num_points() const { return (int64_t)xyz.size() / 3; }

    // The model's image id of frame i, needed to write tracks back out.
    std::vector<int32_t> image_ids;
};

struct CameraRecord {
    int32_t id = 0;
    int model = 0;
    int width = 0, height = 0;
    std::vector<double> params;
};

struct ImageRecord {
    int32_t id = 0;
    double qvec[4] = {1, 0, 0, 0};
    double tvec[3] = {0, 0, 0};
    int32_t camera_id = 0;
    std::string name;
};

// Parses a COLMAP dataset directory. `recon_dir` empty auto-detects
// {sparse/0, colmap/sparse/0, sparse, colmap, .}. Text models are rejected.
Dataset read_colmap(const std::string& dataset_dir, const std::string& recon_dir = "",
                    const std::string& image_dir_name = "images",
                    const std::string& mask_dir_name = "masks", bool resolve_masks = true);

// Camera record lookup by image's camera id, appended to the raw tables.
struct RawColmap {
    std::vector<CameraRecord> cameras;
    std::vector<ImageRecord> images;
    std::vector<Point> points;
    std::vector<int64_t> track_beg;
    std::vector<std::pair<int32_t, int32_t>> track;   // image id, point2D index
};
RawColmap read_colmap_raw(const std::string& dataset_dir, const std::string& recon_dir = "");

// Writes cameras.bin / images.bin / points3D.bin for the kept frames and
// points. Image 2D observations are omitted (LichtFeld reads seed points from
// points3D.bin); tracks keep only entries whose image is kept.
void write_colmap_part(const RawColmap& raw, const Dataset& ds, const std::string& out_dir,
                       const std::vector<uint8_t>& frame_keep,
                       const std::vector<uint8_t>& point_keep);

// Image file (or any file) linked into the part dataset.
void link_or_copy(const std::string& from, const std::string& to);

}  // namespace part
