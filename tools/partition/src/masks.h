#pragma once

// Per-frame region masks, ported from spirula's write_region_masks:
// quarter-resolution cells take the nearest projected point's inside/outside
// state, holes take a neighbour's, a square margin is dilated, and an existing
// user mask is ANDed. Output is written at the image's full resolution because
// LichtFeld-Studio validates mask dimensions against the image file.

#include "colmap.h"

namespace part {

struct MaskOptions {
    bool flip_existing = false;
    double* masked_share = nullptr;
};

// `inside[i]` says whether point i (of `xyz`) is in the part. `frames` are the
// dataset frame indices to write; `out_path` fills the PNG path for each.
void write_region_masks(
    const Dataset& ds, const double* xyz, int64_t n_pts, const uint8_t* inside,
    const std::vector<int32_t>& frames,
    const std::function<std::string(int64_t)>& out_path, const MaskOptions& opt = {});

// Image dimensions, or 0 if the file cannot be read.
void image_size(const std::string& path, int& width, int& height);

}  // namespace part
