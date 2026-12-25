#include "prepare.h"

#include "json.h"
#include "masks.h"
#include "splat_merge.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace part {

namespace {

// The part's own seed points, as a bitmask over the dataset's point table.
std::vector<uint8_t> part_point_mask(const ScenePartition& p, int64_t n_pts, int part) {
    std::vector<uint8_t> keep((size_t)n_pts, 0);
    for (int64_t i : p.part_points[(size_t)part])
        if (i >= 0 && i < n_pts) keep[(size_t)i] = 1;
    return keep;
}

// GeosunSplat keeps several dataset-level sidecars beside the COLMAP model.
// A part must see the same prior data as the full run, otherwise its training
// diverges from an unpartitioned run even though the images are identical.
void mirror_root_sidecars(const fs::path& src_root, const fs::path& dst_root, bool copy) {
    static const char* kSidecars[] = {
        "scene.dat",           // dataset metadata: cropbox, supervision/mask flags
        "supervision.json",    // LAS / depth prior
        "rolling_shutter.json",// rolling shutter camera table
        "manifest.json",       // photometric blur weights
    };
    std::error_code ec;
    for (const char* name : kSidecars) {
        const fs::path src = src_root / name;
        if (!fs::is_regular_file(src, ec)) continue;
        const fs::path dst = dst_root / name;
        if (copy) {
            fs::create_directories(dst.parent_path(), ec);
            fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
        } else {
            link_or_copy(u8s(src), u8s(dst));
        }
    }
}

// 边车一律硬链接：掩码烘焙时先删链接再写，不会截断数据集的原文件，
// 分块再多也不额外占盘。
void mirror_sidecar_folders(const fs::path& src_root, const fs::path& dst_root,
                            const std::string& mask_dir, bool copy) {
    std::vector<std::string> folders = {
        "masks", "mask", "segmentation", "dynamic_masks",
        "depth", "depths", "normal", "normals", ".gs"};
    if (!mask_dir.empty() && std::find(folders.begin(), folders.end(), mask_dir) == folders.end())
        folders.push_back(mask_dir);

    std::error_code ec;
    for (const auto& folder : folders) {
        const fs::path src = src_root / folder;
        if (!fs::is_directory(src, ec)) continue;
        fs::recursive_directory_iterator it(src, ec), end;
        for (; it != end; it.increment(ec)) {
            if (ec) { ec.clear(); break; }
            if (!it->is_regular_file(ec)) continue;
            const fs::path rel = fs::relative(it->path(), src, ec);
            if (ec) { ec.clear(); continue; }
            const fs::path dst = dst_root / folder / rel;
            if (copy) {
                fs::create_directories(dst.parent_path(), ec);
                fs::copy_file(it->path(), dst, fs::copy_options::overwrite_existing, ec);
            } else {
                link_or_copy(u8s(it->path()), u8s(dst));
            }
        }
    }
}

// Fallback when the packed clouds cannot be sampled: every part gets the full
// dense cloud, hard-linked, so training still runs like an unpartitioned run.
void link_dense_ply(const fs::path& dataset_dir, const fs::path& parts_root,
                    const std::vector<int32_t>& alive_parts, bool copy) {
    fs::path source = dataset_dir / "sparse" / "0" / "points3D.ply";
    std::error_code ec;
    if (!fs::is_regular_file(source, ec)) {
        source = dataset_dir / "points3D.ply";
        if (!fs::is_regular_file(source, ec)) return;
    }
    for (int32_t k : alive_parts) {
        char name[32];
        std::snprintf(name, sizeof name, "part_%03d", (int)k);
        const fs::path dir = parts_root / name / "sparse" / "0";
        const fs::path dst = dir / "points3D.ply";
        fs::create_directories(dir, ec);
        if (copy) {
            fs::copy_file(source, dst, fs::copy_options::overwrite_existing, ec);
        } else {
            link_or_copy(u8s(source), u8s(dst));
        }
    }
}

// Coarse voxel field holding the distance from every cell to the part's own
// sparse points, so dense seeds outside the part fade with distance.
struct DistanceGrid {
    int dim[3]{1, 1, 1};
    double origin[3]{0.0, 0.0, 0.0};
    double cell = 1.0;
    std::vector<float> d;

    float world_distance(const double q[3]) const {
        int idx[3];
        for (int a = 0; a < 3; a++) {
            idx[a] = (int)std::floor((q[a] - origin[a]) / cell);
            idx[a] = std::clamp(idx[a], 0, dim[a] - 1);
        }
        return d[((size_t)idx[2] * dim[1] + idx[1]) * dim[0] + idx[0]] * (float)cell;
    }
};

DistanceGrid build_distance_grid(const Dataset& ds, const ScenePartition& p, int part,
                                 const double lo[3], const double hi[3], double cell) {
    DistanceGrid g;
    g.cell = cell;
    for (int a = 0; a < 3; a++) {
        g.origin[a] = lo[a];
        g.dim[a] = std::max(1, (int)std::ceil((hi[a] - lo[a]) / cell) + 1);
    }
    const size_t nx = (size_t)g.dim[0], ny = (size_t)g.dim[1], nz = (size_t)g.dim[2];
    g.d.assign(nx * ny * nz, 1e9f);
    const auto mark = [&](const double* q) {
        int idx[3];
        for (int a = 0; a < 3; a++) {
            idx[a] = (int)std::floor((q[a] - g.origin[a]) / g.cell);
            idx[a] = std::clamp(idx[a], 0, g.dim[a] - 1);
        }
        g.d[((size_t)idx[2] * ny + idx[1]) * nx + idx[0]] = 0.0f;
    };
    const int64_t n_pts = ds.num_points();
    const auto& own = p.part_points[(size_t)part];
    if (!own.empty()) {
        for (int64_t idx : own)
            if (idx >= 0 && idx < n_pts) mark(&ds.xyz[(size_t)idx * 3]);
    } else {
        for (int64_t i = 0; i < n_pts; i++)
            if ((size_t)i < p.point_label.size() && p.point_label[(size_t)i] == part)
                mark(&ds.xyz[(size_t)i * 3]);
    }

    struct Off { int dx, dy, dz; float w; };
    std::vector<Off> offs;
    for (int dz = -1; dz <= 1; dz++)
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++)
                if (dx || dy || dz)
                    offs.push_back({dx, dy, dz,
                                    std::sqrt((float)(dx * dx + dy * dy + dz * dz))});
    const auto sweep = [&](bool forward) {
        for (int zi = 0; zi < g.dim[2]; zi++) {
            const int z = forward ? zi : g.dim[2] - 1 - zi;
            for (int yi = 0; yi < g.dim[1]; yi++) {
                const int y = forward ? yi : g.dim[1] - 1 - yi;
                for (int xi = 0; xi < g.dim[0]; xi++) {
                    const int x = forward ? xi : g.dim[0] - 1 - xi;
                    const size_t base = ((size_t)z * ny + y) * nx + x;
                    float best = g.d[base];
                    for (const Off& o : offs) {
                        const int nx2 = x + o.dx, ny2 = y + o.dy, nz2 = z + o.dz;
                        if (nx2 < 0 || ny2 < 0 || nz2 < 0 || nx2 >= g.dim[0] ||
                            ny2 >= g.dim[1] || nz2 >= g.dim[2])
                            continue;
                        const float cand =
                            g.d[((size_t)nz2 * ny + ny2) * nx + nx2] + o.w;
                        best = std::min(best, cand);
                    }
                    g.d[base] = best;
                }
            }
        }
    };
    sweep(true);
    sweep(false);
    return g;
}

// A part still spans the full scene, but its dense seed cloud is biased
// towards its own region: points owned by the part are all kept, the rest fade
// from outside_near_fraction near the region to outside_far_fraction far away.
// Returns false when the source cannot be parsed, so the caller can fall back
// to the shared full cloud.
bool sample_dense_ply(const fs::path& source, const fs::path& parts_root,
                      const std::vector<int32_t>& alive_parts, const ScenePartition& p,
                      const Dataset& ds, const PartitionLog& log) {
    if (!p.field || alive_parts.empty()) return false;

    PlyLayout layout;
    try {
        layout = read_ply_header(u8s(source));
    } catch (const std::exception& e) {
        if (log) log(std::string("prepare: cannot sample dense seed cloud (") + e.what() + ")");
        return false;
    }
    const auto find_prop = [&](const char* name) -> const PlyLayout::Property* {
        for (const auto& prop : layout.properties)
            if (prop.name == name) return &prop;
        return nullptr;
    };
    const PlyLayout::Property* px = find_prop("x");
    const PlyLayout::Property* py = find_prop("y");
    const PlyLayout::Property* pz = find_prop("z");
    if (!px || !py || !pz || layout.count <= 0 || layout.stride == 0) return false;

    const auto scalar = [](const uint8_t* row, const PlyLayout::Property& prop) -> double {
        switch (prop.type) {
            case 0: { int8_t v; std::memcpy(&v, row + prop.offset, 1); return (double)v; }
            case 1: return (double)row[prop.offset];
            case 2: { int16_t v; std::memcpy(&v, row + prop.offset, 2); return (double)v; }
            case 3: { uint16_t v; std::memcpy(&v, row + prop.offset, 2); return (double)v; }
            case 4: { int32_t v; std::memcpy(&v, row + prop.offset, 4); return (double)v; }
            case 5: { uint32_t v; std::memcpy(&v, row + prop.offset, 4); return (double)v; }
            case 6: { float v; std::memcpy(&v, row + prop.offset, 4); return (double)v; }
            case 7: { double v; std::memcpy(&v, row + prop.offset, 8); return v; }
            default: return 0.0;
        }
    };

    std::ifstream in(source, std::ios::binary);
    if (!in) return false;
    std::string header(layout.header_bytes, '\0');
    in.read(header.data(), (std::streamsize)header.size());
    if (!in) return false;

    const int64_t n = layout.count;
    std::vector<int32_t> labels((size_t)n, 0);
    std::vector<uint8_t> row((size_t)layout.stride);

    std::vector<int> slot_of((size_t)p.num_parts, -1);
    for (size_t s = 0; s < alive_parts.size(); s++) {
        const int k = alive_parts[s];
        if (k >= 0 && k < p.num_parts) slot_of[(size_t)k] = (int)s;
    }

    double lo[3] = {1e300, 1e300, 1e300};
    double hi[3] = {-1e300, -1e300, -1e300};
    for (int64_t i = 0; i < ds.num_points(); i++)
        for (int a = 0; a < 3; a++) {
            const double v = ds.xyz[(size_t)i * 3 + a];
            lo[a] = std::min(lo[a], v);
            hi[a] = std::max(hi[a], v);
        }
    if (hi[0] < lo[0])
        for (int a = 0; a < 3; a++) {
            lo[a] = 0.0;
            hi[a] = 1.0;
        }
    double ext[3], max_ext = 0.0, diag2 = 0.0;
    for (int a = 0; a < 3; a++) {
        ext[a] = hi[a] - lo[a];
        max_ext = std::max(max_ext, ext[a]);
        diag2 += ext[a] * ext[a];
    }
    const double cell = max_ext > 1e-9 ? max_ext / 96.0 : 1.0;
    const double far_distance = std::max(std::sqrt(diag2) * 0.5, cell);
    std::vector<DistanceGrid> grids;
    grids.reserve(alive_parts.size());
    for (size_t s = 0; s < alive_parts.size(); s++)
        grids.push_back(build_distance_grid(ds, p, alive_parts[s], lo, hi, cell));

    const float near_f = std::clamp(p.options.outside_near_fraction, 0.0f, 1.0f);
    const float far_f = std::clamp(p.options.outside_far_fraction, 0.0f, 1.0f);
    const auto outside_kept = [&](const int64_t i, const size_t slot, const double q[3]) {
        const float d = grids[slot].world_distance(q);
        const float t = (float)std::clamp((double)d / far_distance, 0.0, 1.0);
        const float f = near_f + (far_f - near_f) * t;
        const uint32_t keep = (uint32_t)std::llround(std::clamp(f, 0.0f, 1.0f) * 65536.0f);
        const uint32_t h =
            (uint32_t)i * 2654435761u ^ (((uint32_t)slot + 1u) * 2246822519u);
        return (h >> 16) < keep;
    };

    std::vector<int64_t> counts(alive_parts.size(), 0);
    in.clear();
    in.seekg((std::streamoff)layout.header_bytes, std::ios::beg);
    if (!in) return false;
    for (int64_t i = 0; i < n; i++) {
        in.read(reinterpret_cast<char*>(row.data()), (std::streamsize)row.size());
        if (!in) return false;
        const double q[3] = {scalar(row.data(), *px), scalar(row.data(), *py),
                             scalar(row.data(), *pz)};
        // The visibility pass labels the dense cloud by the cameras that see
        // each point; without it the sparse-point field decides.
        const int label = p.dense_label.size() == (size_t)n
                              ? (int)p.dense_label[(size_t)i]
                              : p.field->label(q);
        labels[(size_t)i] = label;
        const int owner = (label >= 0 && label < p.num_parts) ? slot_of[(size_t)label] : -1;
        for (size_t s = 0; s < alive_parts.size(); s++)
            if ((int)s == owner || outside_kept(i, s, q)) counts[s]++;
    }

    const size_t vertex_pos = header.find("element vertex");
    const size_t vertex_end = vertex_pos == std::string::npos ? std::string::npos
                                                              : header.find('\n', vertex_pos);
    if (vertex_end == std::string::npos) return false;
    const std::string head_prefix = header.substr(0, vertex_pos);
    const std::string head_suffix = header.substr(vertex_end);
    const bool crlf = vertex_end > vertex_pos && header[vertex_end - 1] == '\r';
    const std::string eol = crlf ? "\r\n" : "\n";

    std::error_code ec;
    std::vector<std::ofstream> outs(alive_parts.size());
    std::vector<fs::path> dests(alive_parts.size());
    std::vector<fs::path> temps(alive_parts.size());
    for (size_t s = 0; s < alive_parts.size(); s++) {
        char name[32];
        std::snprintf(name, sizeof name, "part_%03d", (int)alive_parts[s]);
        const fs::path dir = parts_root / name / "sparse" / "0";
        fs::create_directories(dir, ec);
        // Never open the destination directly: a previous run hard-linked the
        // dataset's points3D.ply here, and truncating it would destroy the
        // original file. Write a temp file and replace the name afterwards.
        dests[s] = dir / "points3D.ply";
        temps[s] = dir / "points3D.ply.sampling.tmp";
        fs::remove(temps[s], ec);
        outs[s].open(temps[s], std::ios::binary | std::ios::trunc);
        if (!outs[s]) return false;
        outs[s] << head_prefix << "element vertex " << counts[s] << eol << head_suffix.substr(1);
    }

    in.clear();
    in.seekg((std::streamoff)layout.header_bytes, std::ios::beg);
    if (!in) return false;
    for (int64_t i = 0; i < n; i++) {
        in.read(reinterpret_cast<char*>(row.data()), (std::streamsize)row.size());
        if (!in) return false;
        const double q[3] = {scalar(row.data(), *px), scalar(row.data(), *py),
                             scalar(row.data(), *pz)};
        const int label = labels[(size_t)i];
        const int owner = (label >= 0 && label < p.num_parts) ? slot_of[(size_t)label] : -1;
        for (size_t s = 0; s < alive_parts.size(); s++)
            if ((int)s == owner || outside_kept(i, s, q))
                outs[s].write(reinterpret_cast<const char*>(row.data()),
                              (std::streamsize)row.size());
    }
    for (size_t s = 0; s < outs.size(); s++) {
        if (!outs[s]) return false;
        outs[s].close();
        if (!outs[s]) return false;
        // Removing the old name only drops that hard link; the dataset file
        // keeps its own link and is left untouched. Rename is same-volume
        // because the temp file lives next to the destination.
        fs::remove(dests[s], ec);
        ec.clear();
        fs::rename(temps[s], dests[s], ec);
        if (ec) return false;
    }
    return true;
}

std::string mask_path_for(const std::string& masks_root, const std::string& image_name) {    std::string rel = image_name;
    for (char& c : rel)
        if (c == '\\') c = '/';
    const size_t slash = rel.find_last_of('/');
    std::string stem = rel.substr(slash == std::string::npos ? 0 : slash + 1);
    const size_t dot = stem.find_last_of('.');
    if (dot != std::string::npos && dot > 0) stem = stem.substr(0, dot);
    fs::path out = u8p(masks_root);
    if (slash != std::string::npos) out /= u8p(rel.substr(0, slash));
    return u8s(out / u8p(stem + ".png"));
}

}  // namespace

std::string prepare_parts(const std::string& json_path, const std::string& dataset_override,
                          const PrepareOptions& opt, const PartitionLog& log) {
    std::string dataset_dir;
    ScenePartition p = read_partition(json_path, &dataset_dir);
    if (!dataset_override.empty()) dataset_dir = dataset_override;
    if (dataset_dir.empty())
        throw std::runtime_error("prepare: the partition does not name its dataset; pass --dataset");

    if (p.frame_names.empty() || p.num_parts <= 0)
        throw std::runtime_error("prepare: the partition is empty");

    Dataset ds = read_colmap(dataset_dir, "", opt.image_dir, opt.mask_dir, true);
    RawColmap raw = read_colmap_raw(dataset_dir);

    // Match the partition's frames to this parse by their recorded tails.
    std::vector<int32_t> frame_idx((size_t)p.frame_names.size(), -1);
    {
        std::vector<std::string> paths(ds.image_names.size());
        for (size_t i = 0; i < paths.size(); i++) {
            paths[i] = ds.image_names[i];
            for (char& c : paths[i])
                if (c == '\\') c = '/';
        }
        for (size_t f = 0; f < p.frame_names.size(); f++) {
            std::string want = p.frame_names[f];
            for (char& c : want)
                if (c == '\\') c = '/';
            for (size_t i = 0; i < paths.size(); i++) {
                const std::string& path = paths[i];
                if (path.size() < want.size()) continue;
                if (path.compare(path.size() - want.size(), want.size(), want) != 0) continue;
                if (path.size() != want.size() && path[path.size() - want.size() - 1] != '/') continue;
                if (frame_idx[f] < 0) frame_idx[f] = (int32_t)i;
            }
            if (frame_idx[f] < 0 && log)
                log("prepare: frame not found in the dataset: " + want);
        }
    }

    const std::string parts_root =
        opt.out_dir.empty() ? u8s(u8p(json_path).parent_path() / "parts") : opt.out_dir;
    std::error_code ec;
    fs::create_directories(u8p(parts_root), ec);

    const int64_t n_pts = ds.num_points();
    if ((int64_t)p.point_label.size() != n_pts)
        throw std::runtime_error("prepare: the dataset parse differs from the partition (" +
                                 std::to_string(n_pts) + " vs " +
                                 std::to_string(p.point_label.size()) + " points)");
    Json manifest;
    manifest.type = Json::Type::Object;
    {
        auto num = [](double d) { Json v; v.type = Json::Type::Number; v.number = d; return v; };
        Json arr;
        arr.type = Json::Type::Array;
        manifest.obj.emplace_back("dataset", [&] {
            Json v;
            v.type = Json::Type::String;
            v.str = dataset_dir;
            return v;
        }());
        manifest.obj.emplace_back("partition", [&] {
            Json v;
            v.type = Json::Type::String;
            v.str = json_path;
            return v;
        }());
        for (int k = 0; k < p.num_parts; k++) {
            char name[32];
            std::snprintf(name, sizeof name, "part_%03d", k);
            Json part;
            part.type = Json::Type::Object;
            part.obj.emplace_back("part", num(k));
            part.obj.emplace_back("dataset", [&] {
                Json v;
                v.type = Json::Type::String;
                v.str = u8s(u8p(parts_root) / name);
                return v;
            }());
            part.obj.emplace_back("config", [&] {
                Json v;
                v.type = Json::Type::String;
                v.str = u8s(u8p(parts_root) / name / "trainer.json");
                return v;
            }());
            arr.arr.push_back(std::move(part));
        }
        manifest.obj.emplace_back("parts", std::move(arr));
    }
    write_file(u8s(u8p(parts_root) / "parts.json"), json_write(manifest));

    // A thin runner: one training run per part, all in the shared world frame.
    {
        std::string script;
        script += "param([Parameter(Mandatory=$true)][string]$Exe)\n";
        script += "$root = Split-Path -Parent $MyInvocation.MyCommand.Path\n";
        script += "Get-ChildItem $root -Directory -Filter 'part_*' | ForEach-Object {\n";
        script += "  $out = Join-Path $root ($_.Name + '_out')\n";
        script += "  & $Exe -d $_.FullName -o $out --config (Join-Path $_.FullName 'trainer.json')\n";
        script += "}\n";
        write_file(u8s(u8p(parts_root) / "run_parts.ps1"), script);
    }

    std::vector<int32_t> alive_parts;
    for (int k = 0; k < p.num_parts; k++) {
        std::vector<int32_t> frames;
        for (int32_t f : p.frames_of(k)) {
            const int32_t i = frame_idx[(size_t)f];
            if (i >= 0) frames.push_back(i);
        }
        std::sort(frames.begin(), frames.end());
        frames.erase(std::unique(frames.begin(), frames.end()), frames.end());
        if (frames.empty()) {
            if (log) log("prepare: part " + std::to_string(k) + " has no frames in the dataset; skipped");
            continue;
        }
        alive_parts.push_back(k);

        char name[32];
        std::snprintf(name, sizeof name, "part_%03d", k);
        const fs::path root = u8p(parts_root) / name;
        const fs::path sparse = root / "sparse" / "0";
        fs::create_directories(sparse, ec);
        if (ec) throw std::runtime_error("cannot create " + u8s(sparse));

        // COLMAP tables: frames (core + ring), points the part seeds from.
        std::vector<uint8_t> frame_keep((size_t)ds.num_cameras, 0);
        for (int32_t i : frames) frame_keep[(size_t)i] = 1;
        const std::vector<uint8_t> point_keep = part_point_mask(p, n_pts, k);
        write_colmap_part(raw, ds, u8s(sparse), frame_keep, point_keep);

        // Images, hard-linked under the part's images/ mirror.
        for (int32_t i : frames) {
            const std::string& src = ds.image_paths[(size_t)i];
            if (src.empty() || !fs::is_regular_file(u8p(src), ec)) continue;
            const fs::path dst = root / "images" / u8p(ds.image_names[(size_t)i]);
            if (opt.copy_images) {
                fs::create_directories(dst.parent_path(), ec);
                fs::copy_file(u8p(src), dst, fs::copy_options::overwrite_existing, ec);
            } else {
                link_or_copy(src, u8s(dst));
            }
        }

        // The dataset's masks/depth/normals, unchanged, so the part trains with
        // the same sidecars and mask mode as a normal run.
        if (opt.mirror_sidecars) {
            mirror_sidecar_folders(u8p(dataset_dir), root, opt.mask_dir, opt.copy_images);
            mirror_root_sidecars(u8p(dataset_dir), root, opt.copy_images);
        }

        if (opt.write_masks) {
            // Opt-in spirula-style region masks. The region is the part's own
            // points; points it only borrows stay outside, so the seam is left
            // to the neighbouring part. These are ANDed with the user's masks.
            std::vector<uint8_t> region((size_t)n_pts, 0);
            for (int64_t i = 0; i < n_pts; i++)
                region[(size_t)i] = p.point_label[(size_t)i] == k ? 1 : 0;
            // 区域掩码替换数据集自带的掩码：交付数据集里掩码在 .gs/c0，
            // 写在别处训练器根本读不到。
            const fs::path masks_dir =
                fs::is_directory(root / ".gs" / "c0", ec) ? root / ".gs" / "c0" : root / "masks";
            const std::string masks_root = u8s(masks_dir);
            write_region_masks(
                ds, ds.xyz.data(), n_pts, region.data(), frames,
                [&](int64_t f) {
                    const std::string path = mask_path_for(masks_root, ds.image_names[(size_t)f]);
                    // 掩码是硬链接进来的：先删这条链接再写，否则截断的是数据集
                    // 自己那份原文件。
                    std::error_code rm_ec;
                    fs::remove(u8p(path), rm_ec);
                    return path;
                });
        }

        // A --config fragment LichtFeld reads: optimization settings plus a
        // dataset overlay. Training all parts with centralize off is what keeps
        // them in one world frame for the merge.
        {
            Json cfg;
            cfg.type = Json::Type::Object;
            auto str = [](const std::string& s) { Json v; v.type = Json::Type::String; v.str = s; return v; };
            auto num = [](double d) { Json v; v.type = Json::Type::Number; v.number = d; return v; };

            Json jopt;
            jopt.type = Json::Type::Object;
            // Only baked region masks need a mask mode forced; otherwise the
            // user's own mask mode from the training config is kept.
            if (opt.write_masks) jopt.obj.emplace_back("mask_mode", str("segment_and_ignore"));
            if (opt.max_cap > 0) jopt.obj.emplace_back("max_cap", num(opt.max_cap));
            cfg.obj.emplace_back("optimization", std::move(jopt));

            Json data;
            data.type = Json::Type::Object;
            data.obj.emplace_back("data_path", str(u8s(root)));
            data.obj.emplace_back("images", str("images"));
            data.obj.emplace_back("centralize_dataset", str("off"));
            cfg.obj.emplace_back("dataset", std::move(data));

            cfg.obj.emplace_back("partition", [&] {
                Json v;
                v.type = Json::Type::Object;
                v.obj.emplace_back("part", num(k));
                v.obj.emplace_back("core_frames", num((double)p.core_count(k)));
                v.obj.emplace_back("ring_frames", num((double)p.ring[(size_t)k].size()));
                v.obj.emplace_back("points", num((double)p.part_points[(size_t)k].size()));
                return v;
            }());
            write_file(u8s(root / "trainer.json"), json_write(cfg));
        }
        if (log) {
            int64_t kept_points = 0;
            for (uint8_t v : point_keep) kept_points += v ? 1 : 0;
            char buf[192];
            std::snprintf(buf, sizeof buf, "prepare: part %d -> %s (%lld frames, %lld points)", k,
                          u8s(root).c_str(), (long long)frames.size(), (long long)kept_points);
            log(buf);
            log("  config: " + u8s(root / "trainer.json"));
        }
    }

    // Every part still seeds across the full scene, but its own region keeps
    // all dense points while the rest fades with distance from that region.
    {
        std::error_code ec;
        fs::path source = u8p(dataset_dir) / "sparse" / "0" / "points3D.ply";
        if (!fs::is_regular_file(source, ec)) {
            source = u8p(dataset_dir) / "points3D.ply";
        }
        const float near_f = std::clamp(p.options.outside_near_fraction, 0.0f, 1.0f);
        const float far_f = std::clamp(p.options.outside_far_fraction, 0.0f, 1.0f);
        bool sampled = false;
        if (alive_parts.size() > 1 && std::max(near_f, far_f) < 0.999f &&
            fs::is_regular_file(source, ec)) {
            sampled = sample_dense_ply(source, u8p(parts_root), alive_parts, p, ds, log);
        }
        if (!sampled) {
            link_dense_ply(u8p(dataset_dir), u8p(parts_root), alive_parts, opt.copy_images);
        } else if (log) {
            char buf[160];
            std::snprintf(buf, sizeof buf,
                          "prepare: dense seeds keep 100%% of each region and fade outside "
                          "from %.0f%% to %.0f%% by distance",
                          100.0f * near_f, 100.0f * far_f);
            log(buf);
        }
    }
    return parts_root;
}

}  // namespace part
