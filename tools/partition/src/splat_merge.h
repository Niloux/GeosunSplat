#pragma once

// Gaussian-splat PLY merge, following spirula's checkpoint/SplatMerge.cpp:
// a splat of part k survives when the partition field labels its centre, with
// its short axis oriented toward the nearest camera of the part, as part k.
// Inputs must be in the dataset frame (train each part with centralize off),
// so no per-part scene transform is applied.

#include "partition.h"

namespace part {

struct PlyLayout {
    struct Property {
        std::string name;
        int type = 0;   // 0 char, 1 uchar, 2 short, 3 ushort, 4 int, 5 uint, 6 float, 7 double
        size_t offset = 0;
        size_t size = 0;
    };
    std::vector<Property> properties;
    size_t stride = 0;
    int64_t count = 0;
    size_t header_bytes = 0;
    size_t offset_of(const std::string& name) const;   // SIZE_MAX when absent
};

PlyLayout read_ply_header(const std::string& path);
void splat_normal(const float quat[4], const float log_scale[3], const double toward[3],
                  double out[3]);

struct MergeStats {
    struct Part {
        int64_t read = 0;
        int64_t kept = 0;
    };
    std::vector<Part> parts;
    int64_t total = 0;
};

// Merges `paths[k]` (empty to skip a part) into `out_path`. Returns stats.
// When `part_out_paths` is given, each part's kept splats are also written to
// its own PLY, so the parts are disjoint and can be viewed individually.
MergeStats merge_partition_splats(const ScenePartition& p, const std::vector<std::string>& paths,
                                  const std::string& out_path,
                                  const std::function<void(const std::string&)>& log = {},
                                  const std::vector<std::string>& part_out_paths = {},
                                  const std::string& scratch_body = {});

}  // namespace part
