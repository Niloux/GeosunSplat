#include "colmap.h"

#include <cstdio>
#include <map>
#include <set>
#include <unordered_set>

namespace part {

namespace {

std::string find_model_dir(const std::string& dataset_dir, const std::string& recon_dir) {
    const fs::path root = u8p(dataset_dir);
    if (!recon_dir.empty()) {
        const fs::path p = root / u8p(recon_dir);
        if (fs::exists(p / "cameras.bin") || fs::exists(p / "cameras.txt")) return u8s(p);
        return {};
    }
    static const char* kCandidates[] = {"sparse/0", "colmap/sparse/0", "sparse", "colmap", "."};
    for (const char* c : kCandidates) {
        const fs::path p = root / c;
        if (fs::exists(p / "cameras.bin") || fs::exists(p / "cameras.txt")) return u8s(p);
    }
    return {};
}

double qvec_len2(const double q[4]) {
    return q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
}

// COLMAP world-to-camera rotation, row-major.
void qvec_to_rot(const double q[4], double R[9]) {
    double w = q[0], x = q[1], y = q[2], z = q[3];
    const double len = std::sqrt(qvec_len2(q));
    if (len > 1e-12) { w /= len; x /= len; y /= len; z /= len; }
    R[0] = 1 - 2 * (y * y + z * z);
    R[1] = 2 * (x * y - z * w);
    R[2] = 2 * (x * z + y * w);
    R[3] = 2 * (x * y + z * w);
    R[4] = 1 - 2 * (x * x + z * z);
    R[5] = 2 * (y * z - x * w);
    R[6] = 2 * (x * z - y * w);
    R[7] = 2 * (y * z + x * w);
    R[8] = 1 - 2 * (x * x + y * y);
}

// spirula's colmap_to_c2w: OpenGL columns are (x, -y, -z) of the CV axes.
void colmap_to_c2w(const ImageRecord& im, double out12[12]) {
    double R[9];
    qvec_to_rot(im.qvec, R);
    static const double flip[3] = {1.0, -1.0, -1.0};
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) out12[r * 4 + c] = R[c * 3 + r] * flip[c];
        double t = 0.0;
        for (int c = 0; c < 3; c++) t -= R[c * 3 + r] * im.tvec[c];
        out12[r * 4 + 3] = t;
    }
}

std::string slash(std::string s) {
    for (char& c : s)
        if (c == '\\') c = '/';
    return s;
}

// Auxiliary file lookup: masks/<tail>.png, or the image's own name in masks/.
std::string find_mask(const std::string& dataset_dir, const std::string& mask_dir_name,
                      const std::string& name) {
    const fs::path root = u8p(dataset_dir) / u8p(mask_dir_name);
    std::error_code ec;
    if (!fs::is_directory(root, ec)) return {};
    const fs::path rel = u8p(slash(name));
    const std::string stem = u8s(rel.stem());
    const fs::path parent = rel.parent_path();
    const fs::path candidates[] = {
        root / rel,
        root / parent / (stem + ".png"),
        root / parent / (stem + ".jpg"),
        root / parent / (stem + ".jpeg"),
        root / parent / (stem + ".mask.png"),
        root / (stem + ".png"),
    };
    for (const fs::path& c : candidates) {
        if (fs::is_regular_file(c, ec)) return u8s(c);
    }
    return {};
}

}  // namespace

RawColmap read_colmap_raw(const std::string& dataset_dir, const std::string& recon_dir) {
    const std::string model = find_model_dir(dataset_dir, recon_dir);
    if (model.empty()) throw std::runtime_error("no COLMAP model (cameras.bin) under " + dataset_dir);
    RawColmap out;

    // ---- cameras.bin ----
    {
        const std::string bytes = read_file(u8s(u8p(model) / "cameras.bin"));
        Reader r(bytes.data(), bytes.size());
        uint64_t n = 0;
        if (!r.get(n)) throw std::runtime_error("cameras.bin: truncated header");
        out.cameras.reserve((size_t)n);
        for (uint64_t i = 0; i < n; i++) {
            CameraRecord c;
            int32_t model_id = 0;
            uint64_t w = 0, h = 0;
            if (!r.get(c.id) || !r.get(model_id) || !r.get(w) || !r.get(h))
                throw std::runtime_error("cameras.bin: truncated record");
            const int nparams = colmap_model_num_params(model_id);
            if (nparams < 0)
                throw std::runtime_error("cameras.bin: unsupported model id " + std::to_string(model_id));
            c.model = model_id;
            c.width = (int)w;
            c.height = (int)h;
            c.params.resize((size_t)nparams);
            for (int k = 0; k < nparams; k++)
                if (!r.get(c.params[(size_t)k]))
                    throw std::runtime_error("cameras.bin: truncated params");
            out.cameras.push_back(std::move(c));
        }
    }

    // ---- images.bin ----
    {
        const std::string bytes = read_file(u8s(u8p(model) / "images.bin"));
        Reader r(bytes.data(), bytes.size());
        uint64_t n = 0;
        if (!r.get(n)) throw std::runtime_error("images.bin: truncated header");
        out.images.reserve((size_t)n);
        for (uint64_t i = 0; i < n; i++) {
            ImageRecord im;
            if (!r.get(im.id)) throw std::runtime_error("images.bin: truncated record");
            for (int k = 0; k < 4; k++)
                if (!r.get(im.qvec[k])) throw std::runtime_error("images.bin: truncated qvec");
            for (int k = 0; k < 3; k++)
                if (!r.get(im.tvec[k])) throw std::runtime_error("images.bin: truncated tvec");
            if (!r.get(im.camera_id) || !r.str(im.name))
                throw std::runtime_error("images.bin: truncated name");
            uint64_t pts = 0;
            if (!r.get(pts) || !r.skip((size_t)pts * 24))
                throw std::runtime_error("images.bin: truncated points2D");
            if (!(qvec_len2(im.qvec) > 1e-12))
                throw std::runtime_error("images.bin: image " + std::to_string(im.id) +
                                         " has a zero quaternion");
            out.images.push_back(std::move(im));
        }
    }

    // ---- points3D.bin (absent is allowed: proximity covisibility) ----
    {
        const std::string path = u8s(u8p(model) / "points3D.bin");
        std::error_code ec;
        if (!fs::exists(path, ec)) return out;
        const std::string bytes = read_file(path);
        Reader r(bytes.data(), bytes.size());
        uint64_t n = 0;
        if (!r.get(n)) throw std::runtime_error("points3D.bin: truncated header");
        out.points.reserve((size_t)n);
        out.track_beg.push_back(0);
        for (uint64_t i = 0; i < n; i++) {
            int64_t id = 0;
            Point p{};
            uint64_t track = 0;
            if (!r.get(id)) throw std::runtime_error("points3D.bin: truncated id");
            for (int k = 0; k < 3; k++)
                if (!r.get(p.xyz[k])) throw std::runtime_error("points3D.bin: truncated xyz");
            for (int k = 0; k < 3; k++)
                if (!r.get(p.rgb[k])) throw std::runtime_error("points3D.bin: truncated rgb");
            if (!r.get(p.error)) throw std::runtime_error("points3D.bin: truncated error");
            if (!r.get(track)) throw std::runtime_error("points3D.bin: truncated track length");
            p.id = id;
            out.points.push_back(p);
            for (uint64_t t = 0; t < track; t++) {
                int32_t image_id = 0, point2d = 0;
                if (!r.get(image_id) || !r.get(point2d))
                    throw std::runtime_error("points3D.bin: truncated track");
                out.track.emplace_back(image_id, point2d);
            }
            out.track_beg.push_back((int64_t)out.track.size());
        }
    }
    return out;
}

Dataset read_colmap(const std::string& dataset_dir, const std::string& recon_dir,
                    const std::string& image_dir_name, const std::string& mask_dir_name,
                    bool resolve_masks) {
    RawColmap raw = read_colmap_raw(dataset_dir, recon_dir);
    Dataset ds;

    std::map<int32_t, const CameraRecord*> cameras;
    for (const auto& c : raw.cameras) cameras[c.id] = &c;

    // Frames sorted by image path, as spirula's parser does.
    std::vector<const ImageRecord*> frames;
    frames.reserve(raw.images.size());
    for (const auto& im : raw.images) frames.push_back(&im);
    std::sort(frames.begin(), frames.end(), [](const ImageRecord* a, const ImageRecord* b) {
        return slash(a->name) < slash(b->name);
    });

    const int64_t n = (int64_t)frames.size();
    ds.num_cameras = n;
    ds.camera_models.resize((size_t)n);
    ds.camera_tiers.resize((size_t)n);
    ds.image_names.resize((size_t)n);
    ds.image_paths.resize((size_t)n);
    ds.mask_paths.assign((size_t)n, "");
    ds.widths.resize((size_t)n);
    ds.heights.resize((size_t)n);
    ds.c2w.resize((size_t)n * 12);
    ds.intrins.resize((size_t)n * 4);
    ds.dist_coeffs.resize((size_t)n * 8, 0.0f);
    ds.image_ids.resize((size_t)n);
    std::set<int> approximated_models;

    for (int64_t i = 0; i < n; i++) {
        const ImageRecord& im = *frames[(size_t)i];
        auto it = cameras.find(im.camera_id);
        if (it == cameras.end())
            throw std::runtime_error("image " + im.name + " references missing camera " +
                                     std::to_string(im.camera_id));
        const CameraRecord& cam = *it->second;

        ds.image_ids[(size_t)i] = im.id;
        ds.image_names[(size_t)i] = im.name;
        ds.widths[(size_t)i] = cam.width;
        ds.heights[(size_t)i] = cam.height;

        const fs::path image = u8p(dataset_dir) / u8p(image_dir_name) / u8p(im.name);
        std::error_code ec;
        if (fs::exists(image, ec)) ds.image_paths[(size_t)i] = u8s(image);
        else ds.image_paths[(size_t)i] = u8s(u8p(dataset_dir) / u8p(im.name));
        if (resolve_masks) ds.mask_paths[(size_t)i] = find_mask(dataset_dir, mask_dir_name, im.name);

        double c2w[12];
        colmap_to_c2w(im, c2w);
        for (int k = 0; k < 12; k++) ds.c2w[(size_t)i * 12 + k] = (float)c2w[k];

        Camera cam_baked;
        bool approximated = false;
        bake_colmap_camera(cam.model, cam.params.data(), (int)cam.params.size(), cam_baked,
                           &approximated);
        if (approximated) approximated_models.insert(cam.model);
        ds.camera_models[(size_t)i] = cam_baked.model;
        ds.camera_tiers[(size_t)i] = cam_baked.tier;
        ds.intrins[(size_t)i * 4 + 0] = (float)cam_baked.fx;
        ds.intrins[(size_t)i * 4 + 1] = (float)cam_baked.fy;
        ds.intrins[(size_t)i * 4 + 2] = (float)cam_baked.cx;
        ds.intrins[(size_t)i * 4 + 3] = (float)cam_baked.cy;
        for (int k = 0; k < 8; k++) ds.dist_coeffs[(size_t)i * 8 + k] = cam_baked.dist[k];
    }
    if (!approximated_models.empty()) {
        std::fprintf(stderr,
                     "warning: camera models %s have no exact tier; using a pinhole "
                     "approximation for masks and projection\n",
                     [&] {
                         static std::string s;
                         for (int m : approximated_models)
                             s += (s.empty() ? "" : ",") + std::to_string(m);
                         return s.c_str();
                     }());
    }

    // Points, in file order.
    const int64_t np = (int64_t)raw.points.size();
    ds.xyz.resize((size_t)np * 3);
    ds.rgb.resize((size_t)np * 3);
    for (int64_t i = 0; i < np; i++) {
        for (int k = 0; k < 3; k++) ds.xyz[(size_t)i * 3 + k] = raw.points[(size_t)i].xyz[k];
        for (int k = 0; k < 3; k++) ds.rgb[(size_t)i * 3 + k] = raw.points[(size_t)i].rgb[k];
    }
    ds.track_beg = raw.track_beg;
    ds.track_image_id.reserve(raw.track.size());
    ds.track_point2d.reserve(raw.track.size());
    for (const auto& t : raw.track) {
        ds.track_image_id.push_back(t.first);
        ds.track_point2d.push_back(t.second);
    }
    return ds;
}

void link_or_copy(const std::string& from, const std::string& to) {
    std::error_code ec;
    fs::create_directories(u8p(to).parent_path(), ec);
    fs::remove(u8p(to), ec);
    fs::create_hard_link(u8p(from), u8p(to), ec);
    if (!ec) return;
    fs::copy_file(u8p(from), u8p(to), fs::copy_options::overwrite_existing, ec);
    if (ec) throw std::runtime_error("cannot link or copy " + from + " -> " + to);
}

void write_colmap_part(const RawColmap& raw, const Dataset& ds, const std::string& out_dir,
                       const std::vector<uint8_t>& frame_keep,
                       const std::vector<uint8_t>& point_keep) {
    std::error_code ec;
    fs::create_directories(u8p(out_dir), ec);

    std::map<int32_t, const ImageRecord*> images;
    for (const auto& im : raw.images) images[im.id] = &im;
    std::map<int32_t, const CameraRecord*> cameras;
    for (const auto& c : raw.cameras) cameras[c.id] = &c;

    std::vector<const CameraRecord*> kept_cameras;
    std::vector<const ImageRecord*> kept_images;
    std::unordered_set<int32_t> kept_camera_ids;
    std::unordered_set<int32_t> kept_image_ids;
    for (int64_t i = 0; i < ds.num_cameras; i++) {
        if (!frame_keep[(size_t)i]) continue;
        const int32_t id = ds.image_ids[(size_t)i];
        auto it = images.find(id);
        if (it == images.end()) continue;
        kept_images.push_back(it->second);
        kept_image_ids.insert(id);
        if (kept_camera_ids.insert(it->second->camera_id).second)
            kept_cameras.push_back(cameras.at(it->second->camera_id));
    }

    // cameras.bin
    {
        std::string bin;
        put(bin, (uint64_t)kept_cameras.size());
        for (const CameraRecord* c : kept_cameras) {
            put(bin, c->id);
            put(bin, (int32_t)c->model);
            put(bin, (uint64_t)c->width);
            put(bin, (uint64_t)c->height);
            for (double p : c->params) put(bin, p);
        }
        write_file(u8s(u8p(out_dir) / "cameras.bin"), bin);
    }

    // images.bin
    {
        std::string bin;
        put(bin, (uint64_t)kept_images.size());
        for (const ImageRecord* im : kept_images) {
            put(bin, im->id);
            for (double q : im->qvec) put(bin, q);
            for (double t : im->tvec) put(bin, t);
            put(bin, im->camera_id);
            bin.append(im->name);
            bin.push_back('\0');
            // 2D observations of kept frames only, with dropped points at -1.
            // The raw image's observations are not retained by RawColmap, so
            // the part model carries no 2D features.
            put(bin, (uint64_t)0);
        }
        write_file(u8s(u8p(out_dir) / "images.bin"), bin);
    }

    // points3D.bin, tracks filtered to the kept images.
    {
        std::string bin;
        size_t count = 0;
        for (size_t i = 0; i < raw.points.size(); i++) count += point_keep[i] ? 1 : 0;
        put(bin, (uint64_t)count);
        for (size_t i = 0; i < raw.points.size(); i++) {
            if (!point_keep[i]) continue;
            const Point& p = raw.points[i];
            put(bin, p.id);
            for (int k = 0; k < 3; k++) put(bin, p.xyz[k]);
            for (int k = 0; k < 3; k++) put(bin, p.rgb[k]);
            put(bin, p.error);
            uint64_t track = 0;
            for (int64_t t = raw.track_beg[i]; t < raw.track_beg[i + 1]; t++)
                track += kept_image_ids.count(raw.track[(size_t)t].first) ? 1 : 0;
            put(bin, track);
            for (int64_t t = raw.track_beg[i]; t < raw.track_beg[i + 1]; t++)
                if (kept_image_ids.count(raw.track[(size_t)t].first)) {
                    put(bin, raw.track[(size_t)t].first);
                    put(bin, raw.track[(size_t)t].second);
                }
        }
        write_file(u8s(u8p(out_dir) / "points3D.bin"), bin);
    }
}

}  // namespace part
