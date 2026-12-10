#pragma once

// Materialises one COLMAP dataset per partition part: the part's core and ring
// frames with their images, the sparse points it seeds from (point table and
// points3D.bin), and the dataset's own sidecars (masks, depth, normals) so the
// normal LichtFeld loader sees exactly what the full dataset had. Camera records
// are copied verbatim, so models and distortion are untouched.
// Training stays a black box: centralize_dataset must be off, so all parts
// share one world frame and merge without a per-part transform.

#include "partition.h"

namespace part {

struct PrepareOptions {
    std::string out_dir;                 // default: <partition dir>/parts
    std::string image_dir = "images";
    std::string mask_dir = "masks";
    // Opt-in spirula-style region masks: bake "inside this part" into the part's
    // masks/. Off by default so each part trains with the dataset's own masks
    // and the user's mask mode unchanged.
    bool write_masks = false;
    bool copy_images = false;            // hard-link by default
    bool mirror_sidecars = true;         // mirror the dataset's masks/depth/normals
    int max_cap = 0;                     // copied into each part's trainer.json
};

// Returns the directory holding the part datasets.
std::string prepare_parts(const std::string& json_path, const std::string& dataset_override,
                          const PrepareOptions& opt, const PartitionLog& log = {});

}  // namespace part
