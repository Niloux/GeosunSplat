#include "masks.h"

#include "camera.h"
#include "kdtree.h"

#include "../third_party/stb/stb_image.h"
#include "../third_party/stb/stb_image_write.h"

#include <atomic>
#include <cstdio>

namespace part {

namespace {

// stb opens files through fopen(path), which only understands the ANSI code
// page on Windows. Datasets can live under UTF-8 paths, so the mask IO goes
// through explicitly opened FILE handles instead.
FILE* open_utf8_file(const std::string& path, const char* mode) {
#ifdef _WIN32
    std::wstring wide_mode;
    for (const char* p = mode; *p; ++p) wide_mode.push_back(static_cast<wchar_t>(*p));
    return _wfopen(u8p(path).c_str(), wide_mode.c_str());
#else
    return std::fopen(path.c_str(), mode);
#endif
}

void write_png_stream(void* context, void* data, int size) {
    std::fwrite(data, 1, static_cast<size_t>(size), static_cast<FILE*>(context));
}

}  // namespace

void image_size(const std::string& path, int& width, int& height) {
    width = height = 0;
    int comp = 0;
    if (path.empty()) return;
    FILE* file = open_utf8_file(path, "rb");
    if (!file) return;
    const int ok = stbi_info_from_file(file, &width, &height, &comp);
    std::fclose(file);
    if (ok) return;
    width = height = 0;
}

namespace {

CamView frame_view_of(const Dataset& ds, int64_t i) {
    CamView f;
    const float* M = &ds.c2w[(size_t)i * 12];
    for (int k = 0; k < 3; k++) {
        f.R[0 + k] = M[k * 4 + 0];
        f.R[3 + k] = -M[k * 4 + 1];
        f.R[6 + k] = -M[k * 4 + 2];
        f.t[k] = M[k * 4 + 3];
    }
    f.cam.model = ds.camera_models[(size_t)i];
    f.cam.tier = ds.camera_tiers[(size_t)i];
    f.cam.width = ds.widths[(size_t)i];
    f.cam.height = ds.heights[(size_t)i];
    f.cam.fx = ds.intrins[(size_t)i * 4 + 0];
    f.cam.fy = ds.intrins[(size_t)i * 4 + 1];
    f.cam.cx = ds.intrins[(size_t)i * 4 + 2];
    f.cam.cy = ds.intrins[(size_t)i * 4 + 3];
    for (int k = 0; k < 8; k++) f.cam.dist[k] = ds.dist_coeffs[(size_t)i * 8 + k];
    f.finish();
    return f;
}

}  // namespace

void write_region_masks(const Dataset& ds, const double* xyz, int64_t n_pts, const uint8_t* inside,
                        const std::vector<int32_t>& frames,
                        const std::function<std::string(int64_t)>& out_path,
                        const MaskOptions& opt) {
    constexpr int kScale = 4;
    const int64_t n_cam = (int64_t)frames.size();
    std::atomic<long long> masked{0}, total{0};

    // Typical spacing between neighbouring points, so a point hides what is
    // behind its footprint.
    double spacing = 0;
    {
        std::vector<float> sample;
        const int64_t step = std::max<int64_t>(1, n_pts / 20000);
        for (int64_t p = 0; p < n_pts; p += step)
            for (int r = 0; r < 3; r++) sample.push_back((float)xyz[(size_t)p * 3 + r]);
        const int64_t m = (int64_t)sample.size() / 3;
        if (m > 8) {
            const KdTree3 tree(sample.data(), m);
            std::vector<float> nn;
            for (int64_t j = 0; j < m; j++) {
                float d2[2];
                if (tree.query(&sample[(size_t)j * 3], (int32_t)j, 1, d2) == 1)
                    nn.push_back(std::sqrt(d2[0]));
            }
            std::nth_element(nn.begin(), nn.begin() + nn.size() / 2, nn.end());
            spacing = nn[nn.size() / 2] / std::cbrt((double)step);
        }
    }

    parallel_for(n_cam, [&](int64_t slot) {
        const int64_t i = frames[(size_t)slot];
        const CamView f = frame_view_of(ds, i);
        const int gw = std::max(1, (f.cam.width + kScale - 1) / kScale);
        const int gh = std::max(1, (f.cam.height + kScale - 1) / kScale);
        std::vector<float> depth((size_t)gw * gh, 3.0e38f);
        std::vector<int8_t> cell((size_t)gw * gh, -1);
        for (int64_t p = 0; p < n_pts; p++) {
            const double* q = &xyz[(size_t)p * 3];
            const double d[3] = {q[0] - f.t[0], q[1] - f.t[1], q[2] - f.t[2]};
            double ray[3];
            for (int r = 0; r < 3; r++)
                ray[r] = f.R[r * 3] * d[0] + f.R[r * 3 + 1] * d[1] + f.R[r * 3 + 2] * d[2];
            const double len = std::sqrt(ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]);
            if (!(len > 1e-12) || (f.cos_max > -1.5 && ray[2] / len < f.cos_max)) continue;
            double px[2];
            if (!ray_in_frame(f.cam, ray, px)) continue;
            const int cx = (int)(px[0] / kScale), cy = (int)(px[1] / kScale);
            const int rad = (int)std::clamp(2.0 * spacing * f.cam.fx / (len * kScale), 1.0, 16.0);
            const int x0 = std::max(0, cx - rad), x1 = std::min(gw - 1, cx + rad);
            const int y0 = std::max(0, cy - rad), y1 = std::min(gh - 1, cy + rad);
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x) {
                    const size_t c = (size_t)y * gw + x;
                    if ((float)len < depth[c]) {
                        depth[c] = (float)len;
                        cell[c] = inside[p] ? 1 : 0;
                    }
                }
        }
        for (int pass = 0; pass < 6; pass++) {
            std::vector<int8_t> next = cell;
            for (int y = 0; y < gh; y++)
                for (int x = 0; x < gw; x++) {
                    if (cell[(size_t)y * gw + x] >= 0) continue;
                    for (int k = 0; k < 4; k++) {
                        const int xx = x + (k == 0) - (k == 1), yy = y + (k == 2) - (k == 3);
                        if (xx >= 0 && yy >= 0 && xx < gw && yy < gh && cell[(size_t)yy * gw + xx] >= 0) {
                            next[(size_t)y * gw + x] = cell[(size_t)yy * gw + xx];
                            break;
                        }
                    }
                }
            cell.swap(next);
        }
        const int margin = std::max(2, gw / 40);
        std::vector<uint8_t> rows((size_t)gw * gh, 0), keep((size_t)gw * gh, 0);
        for (int y = 0; y < gh; y++) {
            const int8_t* c = &cell[(size_t)y * gw];
            int run = 0;
            for (int x = -margin; x < gw; x++) {
                if (x + margin < gw) run += c[x + margin] != 0;
                if (x - margin - 1 >= 0) run -= c[x - margin - 1] != 0;
                if (x >= 0) rows[(size_t)y * gw + x] = run > 0;
            }
        }
        std::vector<int> col_run((size_t)gw, 0);
        for (int y = -margin; y < gh; y++) {
            if (y + margin < gh)
                for (int x = 0; x < gw; x++) col_run[(size_t)x] += rows[(size_t)(y + margin) * gw + x];
            if (y - margin - 1 >= 0)
                for (int x = 0; x < gw; x++) col_run[(size_t)x] -= rows[(size_t)(y - margin - 1) * gw + x];
            if (y >= 0)
                for (int x = 0; x < gw; x++) keep[(size_t)y * gw + x] = col_run[(size_t)x] > 0 ? 255 : 0;
        }
        // The dataset's own mask, sampled lazily at output resolution. Inside
        // the part's region its 3-band value is kept as given (LichtFeld's
        // SegmentAndIgnore reads 0-127 ignore, 128-250 segment, 251-255 keep);
        // outside the region the pixel is ignored (0).
        int user_w = 0, user_h = 0, user_channels = 0;
        stbi_uc* user_mask = nullptr;
        if (i < (int64_t)ds.mask_paths.size() && !ds.mask_paths[(size_t)i].empty()) {
            FILE* mask_file = open_utf8_file(ds.mask_paths[(size_t)i], "rb");
            if (mask_file) {
                user_mask = stbi_load_from_file(mask_file, &user_w, &user_h, &user_channels, 1);
                std::fclose(mask_file);
            }
        }
        for (uint8_t k : keep) masked.fetch_add(k == 0 ? 1 : 0);
        total.fetch_add((long long)keep.size());

        // Write at the image's resolution (LichtFeld validates mask dimensions
        // against the image file).
        int out_w = ds.widths[(size_t)i], out_h = ds.heights[(size_t)i];
        if (i < (int64_t)ds.image_paths.size()) {
            int w = 0, h = 0;
            image_size(ds.image_paths[(size_t)i], w, h);
            if (w > 0 && h > 0) { out_w = w; out_h = h; }
        }
        if (out_w <= 0 || out_h <= 0) {
            if (user_mask) stbi_image_free(user_mask);
            return;
        }
        std::vector<uint8_t> full((size_t)out_w * out_h);
        for (int y = 0; y < out_h; y++) {
            const int sy = std::min(gh - 1, y * gh / out_h);
            const uint8_t* row = &keep[(size_t)sy * gw];
            uint8_t* dst = &full[(size_t)y * out_w];
            for (int x = 0; x < out_w; x++) {
                if (!row[std::min(gw - 1, x * gw / out_w)]) {
                    dst[x] = 0;
                    continue;
                }
                uint8_t value = 255;
                if (user_mask) {
                    const int sx = std::min(user_w - 1, x * user_w / out_w);
                    const int uy = std::min(user_h - 1, y * user_h / out_h);
                    value = user_mask[(size_t)uy * user_w + sx];
                }
                dst[x] = opt.flip_existing ? (uint8_t)(255 - value) : value;
            }
        }
        if (user_mask) stbi_image_free(user_mask);
        const std::string path = out_path(i);
        std::error_code ec;
        fs::create_directories(u8p(path).parent_path(), ec);
        FILE* out_file = open_utf8_file(path, "wb");
        if (!out_file) throw std::runtime_error("cannot write mask " + path);
        const int written = stbi_write_png_to_func(write_png_stream, out_file, out_w, out_h, 1,
                                                   full.data(), out_w);
        std::fclose(out_file);
        if (!written) throw std::runtime_error("cannot write mask " + path);
    });
    if (opt.masked_share)
        *opt.masked_share = total.load() > 0 ? (double)masked.load() / (double)total.load() : 0.0;
}

}  // namespace part
