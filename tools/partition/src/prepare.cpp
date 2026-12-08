#include "prepare.h"

#include "json.h"
#include "masks.h"

#include <cstdio>
#include <fstream>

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

// LichtFeld looks up masks, depth and normal sidecars under the dataset root,
// relative to each image's name. A part dataset mirrors those folders so the
// normal loader and the user's mask mode behave exactly as on the full dataset.
void mirror_sidecar_folders(const fs::path& src_root, const fs::path& dst_root,
                            const std::string& mask_dir, bool copy, bool copy_masks) {
    std::vector<std::string> folders = {
        "masks", "mask", "segmentation", "dynamic_masks",
        "depth", "depths", "normal", "normals"};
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
            const bool mask_folder =
                folder == "masks" || folder == "mask" || folder == "segmentation" ||
                folder == "dynamic_masks" || (!mask_dir.empty() && folder == mask_dir);
            // Region masks are rewritten in place. A hard-linked mask would
            // truncate the dataset's original file, so those get real copies.
            if (copy || (copy_masks && mask_folder)) {
                fs::create_directories(dst.parent_path(), ec);
                fs::copy_file(it->path(), dst, fs::copy_options::overwrite_existing, ec);
            } else {
                link_or_copy(u8s(it->path()), u8s(dst));
            }
        }
    }
}

// The dataset may ship a dense points3D.ply (e.g. laser-derived) that LichtFeld
// prefers over the COLMAP sparse cloud at load time. Each part gets the full
// cloud, hard-linked, so every part initializes with the exact same seed density
// as a normal run. The merge clips to each part's true extent afterwards, so
// duplicated seeds in the overlap never reach the output.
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

std::string mask_path_for(const std::string& masks_root, const std::string& image_name) {
    std::string rel = image_name;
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
            mirror_sidecar_folders(u8p(dataset_dir), root, opt.mask_dir, opt.copy_images, opt.write_masks);
            mirror_root_sidecars(u8p(dataset_dir), root, opt.copy_images);
        }

        if (opt.write_masks) {
            // Opt-in spirula-style region masks. The region is the part's own
            // points; points it only borrows stay outside, so the seam is left
            // to the neighbouring part. These are ANDed with the user's masks.
            std::vector<uint8_t> region((size_t)n_pts, 0);
            for (int64_t i = 0; i < n_pts; i++)
                region[(size_t)i] = p.point_label[(size_t)i] == k ? 1 : 0;
            const std::string masks_root = u8s(root / "masks");
            write_region_masks(
                ds, ds.xyz.data(), n_pts, region.data(), frames,
                [&](int64_t f) { return mask_path_for(masks_root, ds.image_names[(size_t)f]); });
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

    // Every part seeds from the full dense cloud, like an unpartitioned run.
    link_dense_ply(u8p(dataset_dir), u8p(parts_root), alive_parts, opt.copy_images);
    return parts_root;
}

}  // namespace part
