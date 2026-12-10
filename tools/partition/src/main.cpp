// partition: split a COLMAP scene into trainable parts (spirula-equivalent),
// materialise per-part datasets, and merge the trained splats back.

#include "colmap.h"
#include "partition.h"
#include "prepare.h"
#include "splat_merge.h"

#include <cstdio>
#include <map>
#include <set>
#include <sstream>

using namespace part;

namespace {

void usage() {
    std::fprintf(stderr,
        "usage:\n"
        "  partition split <dataset> [-o partition.json] [--recon-dir DIR]\n"
        "      [--method viewgraph|graph|voronoi] [--parts N] [--max-images N]\n"
        "      [--source auto|tracks|projection|proximity]\n"
        "      [--ring-fraction F] [--ring-min-points N] [--outside-seed-fraction F]\n"
        "      [--max-seeds N] [--max-projected-points N] [--depth-slack F]\n"
        "      [--proximity-neighbours N]\n"
        "  partition parts <partition.json> [--dataset DIR] [--out DIR]\n"
        "      [--image-dir NAME] [--copy] [--masks] [--max-cap N]\n"
        "  partition merge <partition.json> -o merged.ply [--ply k=FILE]...\n"
        "  partition info <partition.json>\n");
}

struct Options {
    std::map<std::string, std::vector<std::string>> values;
    std::vector<std::string> positional;

    bool has(const std::string& key) const { return values.count(key) != 0; }
    std::string get(const std::string& key, const std::string& fallback = {}) const {
        auto it = values.find(key);
        return it == values.end() || it->second.empty() ? fallback : it->second.back();
    }
    const std::vector<std::string>* all(const std::string& key) const {
        auto it = values.find(key);
        return it == values.end() ? nullptr : &it->second;
    }
    void set_float(const std::string& key, float& v) const {
        if (has(key)) v = std::stof(get(key));
    }
    void set_int(const std::string& key, int& v) const {
        if (has(key)) v = std::stoi(get(key));
    }
};

Options parse_options(int argc, char** argv, int first) {
    Options out;
    static const std::set<std::string> kFlags = {"copy", "masks", "help"};
    for (int i = first; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "-o") {
            if (i + 1 >= argc) throw std::runtime_error("missing value for -o");
            out.values["o"].push_back(argv[++i]);
            continue;
        }
        if (arg.rfind("--", 0) == 0) {
            const std::string key = arg.substr(2);
            if (kFlags.count(key)) {
                out.values[key].push_back("");
                continue;
            }
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
            out.values[key].push_back(argv[++i]);
        } else {
            out.positional.push_back(arg);
        }
    }
    // Alias the spellings spirula's CLI uses.
    if (out.has("ring") && !out.has("ring-fraction")) out.values["ring-fraction"] = out.values["ring"];
    if (out.has("projection-depth-slack") && !out.has("depth-slack"))
        out.values["depth-slack"] = out.values["projection-depth-slack"];
    if (out.has("output") && !out.has("o")) out.values["o"] = out.values["output"];
    return out;
}

std::string default_output(const std::string& dataset) {
    return (fs::path(dataset) / "partition.json").string();
}

int cmd_split(int argc, char** argv) {
    auto o = parse_options(argc, argv, 2);
    if (o.positional.empty()) { usage(); return 2; }
    const std::string dataset = o.positional[0];
    PartitionOptions opt;
    if (o.has("method") && !partition_method_from_name(o.get("method"), opt.method))
        throw std::runtime_error("unknown method " + o.get("method"));
    if (o.has("source") && !covisibility_source_from_name(o.get("source"), opt.source))
        throw std::runtime_error("unknown source " + o.get("source"));
    o.set_int("parts", opt.parts);
    o.set_int("max-images", opt.max_images);
    o.set_float("ring-fraction", opt.ring_fraction);
    o.set_int("ring-min-points", opt.ring_min_points);
    o.set_float("outside-seed-fraction", opt.outside_seed_fraction);
    o.set_int("max-seeds", opt.max_seeds);
    o.set_int("max-projected-points", opt.max_projected_points);
    o.set_float("depth-slack", opt.projection_depth_slack);
    o.set_int("proximity-neighbours", opt.proximity_neighbours);

    const std::string recon = o.get("recon-dir");
    const std::string output = o.has("o") ? o.get("o") : default_output(dataset);
    const PartitionLog log = [](const std::string& s) { std::printf("%s\n", s.c_str()); };

    Dataset ds = read_colmap(dataset, recon, "images", "masks", true);
    std::printf("dataset: %lld cameras, %lld points, %s\n", (long long)ds.num_cameras,
                (long long)ds.num_points(),
                tracks_usable(ds) && !ds.track_image_id.empty() ? "with tracks" : "no usable tracks");
    Covisibility cov = build_covisibility(ds, opt, log);
    std::printf("covisibility: %s\n", covisibility_source_name(cov.source));
    ScenePartition p = partition_scene(ds, cov, opt, log);
    write_partition(p, output, dataset);
    std::printf("wrote %s\n", output.c_str());
    return 0;
}

int cmd_parts(int argc, char** argv) {
    auto o = parse_options(argc, argv, 2);
    if (o.positional.empty()) { usage(); return 2; }
    PrepareOptions prep;
    prep.out_dir = o.get("out");
    prep.image_dir = o.get("image-dir", prep.image_dir);
    if (o.has("max-cap")) prep.max_cap = std::stoi(o.get("max-cap"));
    // Region masks are opt-in; the default keeps the dataset's own mask files.
    prep.write_masks = o.has("masks");
    prep.copy_images = o.has("copy");
    const PartitionLog log = [](const std::string& s) { std::printf("%s\n", s.c_str()); };
    const std::string root = prepare_parts(o.positional[0], o.get("dataset"), prep, log);
    std::printf("parts written under %s\n", root.c_str());
    return 0;
}

int cmd_merge(int argc, char** argv) {
    auto o = parse_options(argc, argv, 2);
    if (o.positional.empty() || !o.has("o")) { usage(); return 2; }
    std::string dataset;
    ScenePartition p = read_partition(o.positional[0], &dataset);
    std::vector<std::string> paths((size_t)p.num_parts);
    if (const auto* entries = o.all("ply")) {
        for (const std::string& e : *entries) {
            const size_t eq = e.find('=');
            if (eq == std::string::npos) throw std::runtime_error("--ply wants k=FILE");
            const int k = std::stoi(e.substr(0, eq));
            if (k < 0 || k >= p.num_parts) throw std::runtime_error("part index out of range");
            paths[(size_t)k] = e.substr(eq + 1);
        }
    }
    const PartitionLog log = [](const std::string& s) { std::printf("%s\n", s.c_str()); };
    MergeStats stats = merge_partition_splats(p, paths, o.get("o"), log);
    std::printf("merge: %lld splats kept -> %s\n", (long long)stats.total, o.get("o").c_str());
    return 0;
}

int cmd_info(int argc, char** argv) {
    auto o = parse_options(argc, argv, 2);
    if (o.positional.empty()) { usage(); return 2; }
    std::string dataset;
    ScenePartition p = read_partition(o.positional[0], &dataset);
    std::printf("dataset: %s\nsource: %s\nmethod: %s\nparts: %d\nframes: %lld\npoints: %lld\ncut: %.1f%%\n",
                dataset.c_str(), covisibility_source_name(p.source),
                partition_method_name(p.options.method), p.num_parts,
                (long long)p.frame_names.size(), (long long)p.point_label.size(),
                100.0 * p.cut_fraction);
    for (int k = 0; k < p.num_parts; k++)
        std::printf("  part %d: core %lld, ring %lld, points %lld\n", k, (long long)p.core_count(k),
                    (long long)p.ring[(size_t)k].size(),
                    (long long)p.part_points[(size_t)k].size());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 2; }
    try {
        const std::string cmd = argv[1];
        if (cmd == "split") return cmd_split(argc, argv);
        if (cmd == "parts") return cmd_parts(argc, argv);
        if (cmd == "merge") return cmd_merge(argc, argv);
        if (cmd == "info") return cmd_info(argc, argv);
        usage();
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "partition: %s\n", e.what());
        return 1;
    }
}
