// ScenePartition.cpp -- a faithful port of spirula-studio's
// src/data/ScenePartition.cpp (partition, rings, ownership, files) and
// src/data/VoronoiPartition.h. Comments name the spirula behaviour each block
// mirrors so the two can be diffed.

#include "partition.h"

#include "kdtree.h"
#include "json.h"
#include "splat_merge.h"

#include <array>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>

namespace part {

namespace {

bool cancelled(const std::atomic<bool>* cancel) {
    return cancel && cancel->load(std::memory_order_relaxed);
}

void stop_if(const std::atomic<bool>* cancel) {
    if (cancelled(cancel)) throw std::runtime_error("partition: cancelled");
}

std::string slashed(const std::string& p) {
    std::string s = p;
    for (char& c : s)
        if (c == '\\') c = '/';
    return s;
}

std::string leaf_of(const std::string& path) {
    const size_t at = path.find_last_of('/');
    return at == std::string::npos ? path : path.substr(at + 1);
}

bool ends_with_name(const std::string& path, const std::string& name) {
    if (path.size() < name.size()) return false;
    if (path.compare(path.size() - name.size(), name.size(), name) != 0) return false;
    return path.size() == name.size() || path[path.size() - name.size() - 1] == '/';
}

std::vector<std::string> split_path(const std::string& p) {
    std::vector<std::string> out;
    size_t at = 0;
    while (at <= p.size()) {
        const size_t next = p.find('/', at);
        const std::string piece = p.substr(at, next == std::string::npos ? std::string::npos : next - at);
        if (!piece.empty()) out.push_back(piece);
        if (next == std::string::npos) break;
        at = next + 1;
    }
    return out;
}

// The shortest tail of each path that names it alone among all of them.
std::vector<std::string> unique_tails(const std::vector<std::string>& paths) {
    std::unordered_map<std::string, std::vector<int32_t>> by_leaf;
    std::vector<std::string> slashed_paths(paths.size());
    for (size_t i = 0; i < paths.size(); i++) {
        slashed_paths[i] = slashed(paths[i]);
        by_leaf[leaf_of(slashed_paths[i])].push_back((int32_t)i);
    }
    std::vector<std::string> out(paths.size());
    for (const auto& kv : by_leaf) {
        for (int32_t i : kv.second) {
            const std::vector<std::string> parts = split_path(slashed_paths[(size_t)i]);
            std::string tail;
            for (size_t k = parts.size(); k-- > 0;) {
                tail = tail.empty() ? parts[k] : parts[k] + "/" + tail;
                int hits = 0;
                for (int32_t j : kv.second) hits += ends_with_name(slashed_paths[(size_t)j], tail);
                if (hits == 1) break;
            }
            out[(size_t)i] = tail;
        }
    }
    return out;
}

// Camera-to-world of frame i as CV world-to-camera: ray = R_cv (p - t).
CamView frame_view(const Dataset& ds, int64_t i) {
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

template <class Visit>
void visit_camera_tracks(const std::vector<int64_t>& beg, const std::vector<int32_t>& frame,
                         const std::atomic<bool>* cancel, Visit&& visit) {
    constexpr int64_t kMaxTrack = 48;
    std::array<uint32_t, kMaxTrack> sampled;
    for (size_t i = 0; i + 1 < beg.size(); i++) {
        if (i % 65536 == 0) stop_if(cancel);
        const int64_t lo = beg[i], hi = beg[i + 1];
        const int64_t m = hi - lo;
        if (m < 2) continue;
        const int64_t step = m > kMaxTrack ? (m + kMaxTrack - 1) / kMaxTrack : 1;
        size_t n = 0;
        for (int64_t a = lo; a < hi; a += step) sampled[n++] = (uint32_t)frame[(size_t)a];
        if (!visit(sampled.data(), n)) return;
    }
}

part::graph::WeightedGraph camera_graph_of(const std::vector<int64_t>& beg,
                                              const std::vector<int32_t>& frame, size_t n_frames,
                                              const std::atomic<bool>* cancel = nullptr) {
    part::graph::EdgeAccumulator acc;
    acc.reserve(std::min<size_t>(frame.size(), 1u << 20));
    visit_camera_tracks(beg, frame, cancel, [&](const uint32_t* sampled, size_t n) {
        for (size_t a = 0; a < n; a++)
            for (size_t b = a + 1; b < n; b++) acc.add(sampled[a], sampled[b], 1.0);
        return true;
    });
    return acc.build(n_frames);
}

bool set_camera_graph(Covisibility& cov, size_t n_frames, PartitionMethod method,
                      const std::atomic<bool>* cancel) {
    cov.camera_graph_built = method != PartitionMethod::Voronoi;
    if (cov.camera_graph_built) {
        cov.cameras = camera_graph_of(cov.beg, cov.frame, n_frames, cancel);
        return !cov.cameras.adj.empty();
    }
    cov.cameras = {};
    cov.cameras.offs.assign(n_frames + 1, 0);
    bool edge = false;
    visit_camera_tracks(cov.beg, cov.frame, cancel, [&](const uint32_t* sampled, size_t n) {
        uint32_t first = UINT32_MAX;
        for (size_t i = 0; i < n; i++) {
            if (sampled[i] >= n_frames) continue;
            if (first == UINT32_MAX) first = sampled[i];
            else if (sampled[i] != first) { edge = true; return false; }
        }
        return true;
    });
    return edge;
}

int32_t find_root(std::vector<int32_t>& up, int32_t i) {
    while (up[(size_t)i] != i) {
        up[(size_t)i] = up[(size_t)up[(size_t)i]];
        i = up[(size_t)i];
    }
    return i;
}

void camera_track_statistics(const Covisibility& cov, ScenePartition& p,
                             const std::atomic<bool>* cancel) {
    std::vector<int32_t> up((size_t)p.frame_label.size());
    std::iota(up.begin(), up.end(), 0);
    std::vector<int32_t> first((size_t)p.num_parts), hits((size_t)p.num_parts);
    uint64_t total = 0, cut = 0;
    visit_camera_tracks(cov.beg, cov.frame, cancel, [&](const uint32_t* sampled, size_t n) {
        std::fill(first.begin(), first.end(), -1);
        std::fill(hits.begin(), hits.end(), 0);
        std::array<uint32_t, 48> valid;
        size_t count = 0;
        for (size_t i = 0; i < n; i++) {
            const uint32_t camera = sampled[i];
            if (camera >= p.frame_label.size()) continue;
            valid[count++] = camera;
            const int32_t part = p.frame_label[camera];
            hits[(size_t)part]++;
            if (first[(size_t)part] < 0) first[(size_t)part] = (int32_t)camera;
            else {
                const int32_t a = find_root(up, first[(size_t)part]), b = find_root(up, (int32_t)camera);
                if (a != b) up[(size_t)std::max(a, b)] = std::min(a, b);
            }
        }
        const uint64_t pairs = count * (count ? count - 1 : 0) / 2;
        total += pairs;
        cut += pairs;
        for (int32_t h : hits) cut -= uint64_t(h) * (h ? h - 1 : 0) / 2;
        std::sort(valid.begin(), valid.begin() + (std::ptrdiff_t)count);
        for (size_t i = 0; i < count;) {
            size_t end = i + 1;
            while (end < count && valid[end] == valid[i]) end++;
            total -= (end - i) * (end - i - 1) / 2;
            i = end;
        }
        return true;
    });
    p.core_pieces.assign((size_t)p.num_parts, 0);
    for (size_t i = 0; i < up.size(); i++)
        if (find_root(up, (int32_t)i) == (int32_t)i) p.core_pieces[(size_t)p.frame_label[i]]++;
    p.cut_fraction = total ? double(cut) / double(total) : 0.0;
}

// Owner per point of `pick`: nearest camera's part, diffused over a
// covisibility-weighted kNN graph, islands dissolved. `fixed` (optional) pins
// the points that have strong track evidence: they seed the diffusion and are
// never moved, so the prior only smooths where the evidence is thin.
std::vector<int32_t> own_points(const Dataset& ds, const Covisibility& cov,
                                const std::vector<int32_t>& frame_label,
                                const std::vector<float>& centers, int parts,
                                const std::vector<int64_t>& pick, bool tracked,
                                const std::vector<int32_t>* fixed,
                                const std::atomic<bool>* cancel) {
    const int64_t n = (int64_t)pick.size();
    const int K = std::max(1, parts);
    std::vector<int32_t> out((size_t)n, 0);
    if (n == 0 || K == 1) return out;
    std::vector<float> xyz((size_t)n * 3);
    for (int64_t j = 0; j < n; j++)
        for (int r = 0; r < 3; r++) xyz[(size_t)j * 3 + r] = (float)ds.xyz[(size_t)pick[(size_t)j] * 3 + r];

    const auto pinned = [&](int64_t j) {
        return fixed && j < (int64_t)fixed->size() && (*fixed)[(size_t)j] >= 0;
    };
    std::vector<float> s((size_t)n * K, 0.0f), t((size_t)n * K, 0.0f);
    {
        const KdTree3 cams(centers.data(), (int64_t)centers.size() / 3);
        parallel_for(n, [&](int64_t j) {
            if (pinned(j)) {
                s[(size_t)j * K + (*fixed)[(size_t)j]] = 1.0f;
                return;
            }
            float d2;
            int32_t c = -1;
            if (cams.query(&xyz[(size_t)j * 3], -1, 1, &d2, &c) == 1)
                s[(size_t)j * K + frame_label[(size_t)c]] = 1.0f;
        });
    }
    std::vector<int32_t> frame_storage;
    std::vector<int64_t> beg((size_t)n, 0), end((size_t)n, 0);
    const bool shared_rows = !cov.point_row.empty();
    if (tracked)
        for (int64_t j = 0; j < n; j++) {
            const int64_t i = pick[(size_t)j];
            if (shared_rows) {
                beg[(size_t)j] = cov.begin(i);
                end[(size_t)j] = cov.end(i);
            } else {
                beg[(size_t)j] = (int64_t)frame_storage.size();
                frame_storage.insert(frame_storage.end(), cov.frame.begin() + cov.begin(i),
                                     cov.frame.begin() + cov.end(i));
                end[(size_t)j] = (int64_t)frame_storage.size();
                std::sort(frame_storage.begin() + beg[(size_t)j], frame_storage.end());
            }
        }
    const auto& frames = shared_rows ? cov.frame : frame_storage;
    const part::graph::WeightedGraph& g = cov.cameras;
    std::vector<uint32_t> cam_adj = g.adj;
    for (size_t c = 0; c < g.n(); c++)
        std::sort(cam_adj.begin() + g.offs[c], cam_adj.begin() + g.offs[c + 1]);

    constexpr int kNb = 12;
    std::vector<int32_t> nb((size_t)n * kNb, -1);
    std::vector<float> w((size_t)n * kNb, 0.0f);
    {
        const KdTree3 tree(xyz.data(), n);
        parallel_for(n, [&](int64_t j) {
            if (cancelled(cancel)) return;
            float d2[kNb];
            int32_t idx[kNb];
            const int got = tree.query(&xyz[(size_t)j * 3], (int32_t)j, kNb, d2, idx);
            for (int e = 0; e < got; e++) {
                const int32_t o = idx[e];
                float a = 1.0f;
                if (tracked) {
                    const int32_t* oi = &frames[(size_t)beg[(size_t)j]];
                    const int32_t* oi_end = &frames[0] + end[(size_t)j];
                    int64_t hits = 0;
                    for (int64_t y = beg[(size_t)o]; y < end[(size_t)o]; y++) {
                        const uint32_t b = (uint32_t)frames[(size_t)y];
                        bool linked = std::binary_search(oi, oi_end, (int32_t)b);
                        for (const int32_t* x = oi; x < oi_end && !linked; x++)
                            linked = std::binary_search(cam_adj.begin() + g.offs[(size_t)*x],
                                                        cam_adj.begin() + g.offs[(size_t)*x + 1], b);
                        hits += linked;
                    }
                    const int64_t m = end[(size_t)o] - beg[(size_t)o];
                    a = m > 0 ? (float)hits / (float)m : 0.0f;
                }
                nb[(size_t)j * kNb + e] = o;
                w[(size_t)j * kNb + e] = a;
            }
        });
    }

    for (int it = 0; it < 40; it++) {
        stop_if(cancel);
        parallel_for(n, [&](int64_t j) {
            float* dst = &t[(size_t)j * K];
            const float* self = &s[(size_t)j * K];
            if (pinned(j)) {
                for (int k = 0; k < K; k++) dst[k] = self[k];
                return;
            }
            float total = 1.0f;
            for (int k = 0; k < K; k++) dst[k] = self[k];
            for (int e = 0; e < kNb; e++) {
                const int32_t o = nb[(size_t)j * kNb + e];
                const float a = w[(size_t)j * kNb + e];
                if (o < 0 || a <= 0) continue;
                const float* src = &s[(size_t)o * K];
                for (int k = 0; k < K; k++) dst[k] += a * src[k];
                total += a;
            }
            for (int k = 0; k < K; k++) dst[k] /= total;
        });
        s.swap(t);
    }
    for (int64_t j = 0; j < n; j++)
        out[(size_t)j] = (int32_t)(std::max_element(&s[(size_t)j * K], &s[(size_t)j * K] + K) -
                                   &s[(size_t)j * K]);

    // Islands: a piece smaller than a quarter of its part's largest joins the
    // larger piece it borders most, until nothing moves.
    for (int pass = 0; pass < 8; pass++) {
        stop_if(cancel);
        std::vector<int32_t> up((size_t)n);
        std::iota(up.begin(), up.end(), 0);
        for (int64_t j = 0; j < n; j++)
            for (int e = 0; e < kNb; e++) {
                const int32_t o = nb[(size_t)j * kNb + e];
                if (o < 0 || w[(size_t)j * kNb + e] <= 0 || out[(size_t)o] != out[(size_t)j]) continue;
                const int a = find_root(up, (int32_t)j), b = find_root(up, o);
                if (a != b) up[(size_t)std::max(a, b)] = std::min(a, b);
            }
        for (int64_t j = 0; j < n; j++) up[(size_t)j] = find_root(up, (int32_t)j);
        std::vector<int64_t> size((size_t)n, 0), largest((size_t)K, 0);
        for (int64_t j = 0; j < n; j++) size[(size_t)up[(size_t)j]]++;
        for (int64_t j = 0; j < n; j++)
            if (up[(size_t)j] == j)
                largest[(size_t)out[(size_t)j]] = std::max(largest[(size_t)out[(size_t)j]], size[(size_t)j]);
        std::vector<std::vector<float>> border;
        std::unordered_map<int32_t, size_t> slot;
        for (int64_t j = 0; j < n; j++) {
            const int32_t r = up[(size_t)j];
            if (4 * size[(size_t)r] >= largest[(size_t)out[(size_t)j]]) continue;
            for (int e = 0; e < kNb; e++) {
                const int32_t o = nb[(size_t)j * kNb + e];
                if (o < 0 || w[(size_t)j * kNb + e] <= 0 || out[(size_t)o] == out[(size_t)j] ||
                    size[(size_t)up[(size_t)o]] <= size[(size_t)r])
                    continue;
                auto [at, fresh] = slot.emplace(r, border.size());
                if (fresh) border.emplace_back((size_t)K, 0.0f);
                border[at->second][(size_t)out[(size_t)o]] += w[(size_t)j * kNb + e];
            }
        }
        if (slot.empty()) break;
        std::unordered_map<int32_t, int32_t> to;
        for (const auto& [r, at] : slot)
            to[r] = (int32_t)(std::max_element(border[at].begin(), border[at].end()) - border[at].begin());
        for (int64_t j = 0; j < n; j++) {
            if (pinned(j)) continue;
            auto it = to.find(up[(size_t)j]);
            if (it != to.end()) out[(size_t)j] = it->second;
        }
    }
    if (fixed)
        for (int64_t j = 0; j < n; j++)
            if (pinned(j)) out[(size_t)j] = (*fixed)[(size_t)j];
    return out;
}

// The camera-point visibility graph over `pick`, cameras as rows.
struct Visibility {
    std::vector<int64_t> pbeg, cbeg;
    std::vector<int32_t> pcam, cpt;
    std::vector<float> pw, cw;
    std::vector<int32_t> nb;
    std::vector<float> nw;
    static constexpr int kNb = 12;
};

Visibility visibility_of(const Dataset& ds, const Covisibility& cov,
                         const std::vector<int64_t>& pick, const std::vector<float>& centers,
                         int64_t n_cam, const std::atomic<bool>* cancel) {
    Visibility v;
    const int64_t n = (int64_t)pick.size();
    v.pbeg.assign((size_t)n + 1, 0);
    for (int64_t j = 0; j < n; j++) {
        const int64_t i = pick[(size_t)j];
        v.pcam.insert(v.pcam.end(), cov.frame.begin() + cov.begin(i),
                      cov.frame.begin() + cov.end(i));
        v.pbeg[(size_t)j + 1] = (int64_t)v.pcam.size();
        std::sort(v.pcam.begin() + v.pbeg[(size_t)j], v.pcam.end());
    }
    v.cbeg.assign((size_t)n_cam + 1, 0);
    for (int32_t c : v.pcam) v.cbeg[(size_t)c + 1]++;
    for (int64_t c = 0; c < n_cam; c++) v.cbeg[(size_t)c + 1] += v.cbeg[(size_t)c];
    v.cpt.resize(v.pcam.size());
    v.cw.resize(v.pcam.size());
    v.pw.resize(v.pcam.size());
    {
        std::vector<int64_t> fill(v.cbeg.begin(), v.cbeg.end() - 1);
        for (int64_t j = 0; j < n; j++)
            for (int64_t k = v.pbeg[(size_t)j]; k < v.pbeg[(size_t)j + 1]; k++) {
                const int64_t slot = fill[(size_t)v.pcam[(size_t)k]]++;
                v.cpt[(size_t)slot] = (int32_t)j;
                const double* q = &ds.xyz[(size_t)pick[(size_t)j] * 3];
                const float* c = &centers[(size_t)v.pcam[(size_t)k] * 3];
                double d2 = 0;
                for (int r = 0; r < 3; r++) d2 += (q[r] - c[r]) * (q[r] - c[r]);
                v.cw[(size_t)slot] = (float)(1.0 / std::max(d2, 1e-12));
            }
    }
    // A camera's nearest observations are clamped to its 5th percentile.
    parallel_for(n_cam, [&](int64_t c) {
        float* w = &v.cw[(size_t)v.cbeg[(size_t)c]];
        const int64_t m = v.cbeg[(size_t)c + 1] - v.cbeg[(size_t)c];
        if (m == 0) return;
        std::vector<float> sorted(w, w + m);
        std::nth_element(sorted.begin(), sorted.begin() + (m * 95) / 100, sorted.end());
        const float cap = sorted[(size_t)((m * 95) / 100)];
        double total = 0;
        for (int64_t k = 0; k < m; k++) total += (w[k] = std::min(w[k], cap));
        for (int64_t k = 0; k < m; k++) w[k] = (float)(w[k] / total);
    });
    {
        std::vector<int64_t> fill(v.cbeg.begin(), v.cbeg.end() - 1);
        for (int64_t j = 0; j < n; j++)
            for (int64_t k = v.pbeg[(size_t)j]; k < v.pbeg[(size_t)j + 1]; k++)
                v.pw[(size_t)k] = v.cw[(size_t)fill[(size_t)v.pcam[(size_t)k]]++];
    }
    const part::graph::WeightedGraph& g = cov.cameras;
    std::vector<uint32_t> cam_adj = g.adj;
    for (size_t c = 0; c < g.n(); c++)
        std::sort(cam_adj.begin() + g.offs[c], cam_adj.begin() + g.offs[c + 1]);
    std::vector<float> xyz((size_t)n * 3);
    for (int64_t j = 0; j < n; j++)
        for (int r = 0; r < 3; r++) xyz[(size_t)j * 3 + r] = (float)ds.xyz[(size_t)pick[(size_t)j] * 3 + r];
    constexpr int kNb = Visibility::kNb;
    v.nb.assign((size_t)n * kNb, -1);
    v.nw.assign((size_t)n * kNb, 0.0f);
    stop_if(cancel);
    const KdTree3 tree(xyz.data(), n);
    parallel_for(n, [&](int64_t j) {
        if (cancelled(cancel)) return;
        float d2[kNb];
        int32_t idx[kNb];
        const int got = tree.query(&xyz[(size_t)j * 3], (int32_t)j, kNb, d2, idx);
        const int32_t* oi = v.pcam.data() + v.pbeg[(size_t)j];
        const int32_t* oi_end = v.pcam.data() + v.pbeg[(size_t)j + 1];
        for (int e = 0; e < got; e++) {
            const int32_t o = idx[e];
            int64_t hits = 0;
            for (int64_t y = v.pbeg[(size_t)o]; y < v.pbeg[(size_t)o + 1]; y++) {
                const uint32_t b = (uint32_t)v.pcam[(size_t)y];
                bool linked = std::binary_search(oi, oi_end, (int32_t)b);
                for (const int32_t* x = oi; x < oi_end && !linked; x++)
                    linked = std::binary_search(cam_adj.begin() + g.offs[(size_t)*x],
                                                cam_adj.begin() + g.offs[(size_t)*x + 1], b);
                hits += linked;
            }
            const int64_t m = v.pbeg[(size_t)o + 1] - v.pbeg[(size_t)o];
            v.nb[(size_t)j * kNb + e] = o;
            v.nw[(size_t)j * kNb + e] = m > 0 ? (float)hits / (float)m : 0.0f;
        }
    });
    stop_if(cancel);
    return v;
}

constexpr int kPatch = 24;

std::vector<int32_t> patch_points(const Visibility& v, int32_t& n_patch) {
    constexpr int kNb = Visibility::kNb;
    const int64_t n = (int64_t)v.pbeg.size() - 1;
    std::vector<int32_t> patch((size_t)n, -1);
    std::vector<int32_t> queue;
    n_patch = 0;
    for (int64_t seed = 0; seed < n; seed++) {
        if (patch[(size_t)seed] >= 0) continue;
        queue.assign(1, (int32_t)seed);
        patch[(size_t)seed] = n_patch;
        int size = 1;
        for (size_t q = 0; q < queue.size() && size < kPatch; q++) {
            const int32_t j = queue[q];
            for (int e = 0; e < kNb && size < kPatch; e++) {
                const int32_t o = v.nb[(size_t)j * kNb + e];
                if (o < 0 || patch[(size_t)o] >= 0 || v.nw[(size_t)j * kNb + e] < 0.5f) continue;
                patch[(size_t)o] = n_patch;
                queue.push_back(o);
                size++;
            }
        }
        n_patch++;
    }
    return patch;
}

part::graph::WeightedGraph joint_graph(const Visibility& v, const std::vector<int32_t>& patch,
                                          int32_t n_patch, int64_t n_cam, double lambda) {
    constexpr int kNb = Visibility::kNb;
    const int64_t n = (int64_t)v.pbeg.size() - 1;
    part::graph::EdgeAccumulator acc;
    acc.reserve((size_t)v.pcam.size() + (size_t)n * 4);
    for (int64_t j = 0; j < n; j++) {
        const uint32_t pn = (uint32_t)(n_cam + patch[(size_t)j]);
        for (int64_t k = v.pbeg[(size_t)j]; k < v.pbeg[(size_t)j + 1]; k++)
            acc.add((uint32_t)v.pcam[(size_t)k], pn, v.pw[(size_t)k]);
        for (int e = 0; e < kNb; e++) {
            const int32_t o = v.nb[(size_t)j * kNb + e];
            if (o < 0 || patch[(size_t)o] == patch[(size_t)j] || v.nw[(size_t)j * kNb + e] <= 0) continue;
            acc.add(pn, (uint32_t)(n_cam + patch[(size_t)o]), lambda * v.nw[(size_t)j * kNb + e]);
        }
    }
    return acc.build((size_t)(n_cam + n_patch));
}

void view_shares(const Visibility& v, const std::vector<int32_t>& own, int K,
                 std::vector<double>& share, std::vector<int64_t>& hits) {
    const int64_t n_cam = (int64_t)v.cbeg.size() - 1;
    share.assign((size_t)n_cam * K, 0.0);
    hits.assign((size_t)n_cam * K, 0);
    parallel_for(n_cam, [&](int64_t c) {
        for (int64_t k = v.cbeg[(size_t)c]; k < v.cbeg[(size_t)c + 1]; k++) {
            const int32_t l = own[(size_t)v.cpt[(size_t)k]];
            if (l < 0) continue;
            share[(size_t)c * K + l] += v.cw[(size_t)k];
            hits[(size_t)c * K + l]++;
        }
    });
}

int absorb_tiny_parts(std::vector<int32_t>& home, std::vector<int32_t>& own,
                      const std::vector<float>& centers, int64_t min_size);

int renumber_parts(std::vector<int32_t>& home, std::vector<int32_t>& own) {
    int K = 0;
    for (int32_t h : home) K = std::max(K, h + 1);
    for (int32_t l : own) K = std::max(K, l + 1);
    std::vector<int64_t> count((size_t)std::max(K, 1), 0);
    for (int32_t h : home)
        if (h >= 0) count[(size_t)h]++;
    std::vector<int> order((size_t)K);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return count[(size_t)a] > count[(size_t)b]; });
    std::vector<int32_t> remap((size_t)std::max(K, 1), -1);
    int next = 0;
    for (int k : order)
        if (count[(size_t)k] > 0) remap[(size_t)k] = next++;
    for (int32_t& h : home) h = h >= 0 ? remap[(size_t)h] : -1;
    for (int32_t& l : own) l = l >= 0 ? remap[(size_t)l] : -1;
    return next;
}

void fill_unseen(std::vector<int32_t>& home, const std::vector<float>& centers) {
    const int64_t n_cam = (int64_t)home.size();
    std::vector<float> seen_xyz;
    std::vector<int32_t> seen_idx;
    for (int64_t c = 0; c < n_cam; c++)
        if (home[(size_t)c] >= 0) {
            seen_xyz.insert(seen_xyz.end(), &centers[(size_t)c * 3], &centers[(size_t)c * 3] + 3);
            seen_idx.push_back((int32_t)c);
        }
    if (seen_idx.empty()) {
        std::fill(home.begin(), home.end(), 0);
        return;
    }
    const KdTree3 tree(seen_xyz.data(), (int64_t)seen_idx.size());
    for (int64_t c = 0; c < n_cam; c++) {
        if (home[(size_t)c] >= 0) continue;
        float d2;
        int32_t at = -1;
        if (tree.query(&centers[(size_t)c * 3], -1, 1, &d2, &at) == 1)
            home[(size_t)c] = home[(size_t)seen_idx[(size_t)at]];
    }
}

int absorb_tiny_parts(std::vector<int32_t>& home, std::vector<int32_t>& own,
                      const std::vector<float>& centers, int64_t min_size) {
    int K = 0;
    for (int32_t h : home) K = std::max(K, h + 1);
    std::vector<int64_t> size((size_t)std::max(K, 1), 0);
    for (int32_t h : home)
        if (h >= 0) size[(size_t)h]++;
    for (int32_t& h : home)
        if (h >= 0 && size[(size_t)h] < min_size) h = -1;
    for (int32_t& l : own)
        if (l >= 0 && (l >= K || size[(size_t)l] < min_size)) l = -1;
    fill_unseen(home, centers);
    return renumber_parts(home, own);
}

// Hard cap on a part's core: a part owning more than `cap` cameras is
// bisected along its widest spatial axis until every half fits. The cut near
// the middle keeps `min_size` cameras on each side when the part is big
// enough; below that the cap wins. Ring cameras are extra by definition and
// never count towards the cap. `own` (ownership of the joint graph's patch
// nodes) follows the split by nearest camera; it is null when point ownership
// is recomputed from the final labels instead.
int cap_part_cores(std::vector<int32_t>& home, std::vector<int32_t>* own,
                   const std::vector<float>& centers, const Dataset& ds,
                   const std::vector<int64_t>& pick, int64_t cap, int64_t min_size) {
    if (cap <= 0) return 0;
    int K = 0;
    for (int32_t h : home) K = std::max(K, h + 1);
    std::vector<std::vector<int32_t>> groups((size_t)K);
    for (size_t i = 0; i < home.size(); i++)
        if (home[(size_t)i] >= 0) groups[(size_t)home[(size_t)i]].push_back((int32_t)i);

    for (size_t g = 0; g < groups.size(); g++) {
        if ((int64_t)groups[(size_t)g].size() <= cap) continue;
        std::vector<int32_t> cam = groups[(size_t)g];
        // Widest axis of the part's cameras: cutting there keeps the halves
        // contiguous instead of slicing across the capture path.
        float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
        for (int32_t c : cam)
            for (int r = 0; r < 3; r++) {
                lo[r] = std::min(lo[r], centers[(size_t)c * 3 + r]);
                hi[r] = std::max(hi[r], centers[(size_t)c * 3 + r]);
            }
        int axis = 0;
        for (int r = 1; r < 3; r++)
            if (hi[r] - lo[r] > hi[axis] - lo[axis]) axis = r;
        std::stable_sort(cam.begin(), cam.end(), [&](int32_t a, int32_t b) {
            const float x = centers[(size_t)a * 3 + axis], y = centers[(size_t)b * 3 + axis];
            return x != y ? x < y : a < b;
        });
        const int64_t n = (int64_t)cam.size();
        const int64_t at = n >= 2 * min_size ? min_size + (n - 2 * min_size) / 2 : n / 2;
        std::vector<int32_t> other(cam.begin() + (std::ptrdiff_t)at, cam.end());
        cam.resize((size_t)at);
        groups[(size_t)g] = cam;
        const int32_t fresh = (int32_t)groups.size();
        for (int32_t c : other) home[(size_t)c] = fresh;

        if (own) {
            std::vector<float> pa((size_t)cam.size() * 3), pb((size_t)other.size() * 3);
            for (size_t i = 0; i < cam.size(); i++)
                for (int r = 0; r < 3; r++) pa[i * 3 + (size_t)r] = centers[(size_t)cam[i] * 3 + (size_t)r];
            for (size_t i = 0; i < other.size(); i++)
                for (int r = 0; r < 3; r++) pb[i * 3 + (size_t)r] = centers[(size_t)other[i] * 3 + (size_t)r];
            const KdTree3 tree_a(pa.data(), (int64_t)cam.size());
            const KdTree3 tree_b(pb.data(), (int64_t)other.size());
            for (size_t j = 0; j < own->size(); j++) {
                if ((*own)[j] != (int32_t)g) continue;
                const int64_t i = pick[j];
                const float q[3] = {(float)ds.xyz[(size_t)i * 3 + 0], (float)ds.xyz[(size_t)i * 3 + 1],
                                    (float)ds.xyz[(size_t)i * 3 + 2]};
                float da = 0, db = 0;
                int32_t ia = -1, ib = -1;
                tree_a.query(q, -1, 1, &da, &ia);
                tree_b.query(q, -1, 1, &db, &ib);
                if (ib >= 0 && (ia < 0 || db < da)) (*own)[j] = fresh;
            }
        }
        groups.push_back(std::move(other));
    }
    std::vector<int32_t> unused;
    return renumber_parts(home, own ? *own : unused);
}

// ===========================================================================
// Visibility ownership: the dense cloud decides who owns a region, so an area
// the sparse reconstruction missed still lands with the cameras that see it.

struct DenseCloud {
    std::vector<float> xyz;
    int64_t size() const { return (int64_t)xyz.size() / 3; }
};

bool load_dense_cloud(const std::string& path, DenseCloud& out, std::string* why) {
    try {
        const PlyLayout layout = read_ply_header(path);
        if (layout.count <= 0 || layout.stride == 0) {
            if (why) *why = "empty ply";
            return false;
        }
        const auto find = [&](const char* name) -> const PlyLayout::Property* {
            for (const auto& prop : layout.properties)
                if (prop.name == name) return &prop;
            return nullptr;
        };
        const PlyLayout::Property* px = find("x");
        const PlyLayout::Property* py = find("y");
        const PlyLayout::Property* pz = find("z");
        if (!px || !py || !pz) {
            if (why) *why = "ply has no x/y/z";
            return false;
        }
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
        std::ifstream in(u8p(path), std::ios::binary);
        if (!in) {
            if (why) *why = "cannot open";
            return false;
        }
        std::vector<uint8_t> row(layout.stride);
        out.xyz.resize((size_t)layout.count * 3);
        in.seekg((std::streamoff)layout.header_bytes, std::ios::beg);
        for (int64_t i = 0; i < layout.count; i++) {
            in.read(reinterpret_cast<char*>(row.data()), (std::streamsize)row.size());
            if (!in) {
                out.xyz.resize((size_t)i * 3);
                break;
            }
            out.xyz[(size_t)i * 3 + 0] = (float)scalar(row.data(), *px);
            out.xyz[(size_t)i * 3 + 1] = (float)scalar(row.data(), *py);
            out.xyz[(size_t)i * 3 + 2] = (float)scalar(row.data(), *pz);
        }
        if (out.size() == 0) {
            if (why) *why = "no points";
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        if (why) *why = e.what();
        return false;
    }
}

struct CoveragePass {
    std::vector<int32_t> owner;
    std::vector<uint16_t> cov;   // [n * parts]
    std::vector<std::vector<int32_t>> ring;
    std::vector<int64_t> owned;
    std::vector<int64_t> under_before;
    std::vector<int64_t> under_after;
    std::vector<int64_t> ring_added;
    std::vector<double> mean;
    // Core-camera coverage of owned points: 1, 2, 3-4, 5-8, 9-16, 17+.
    std::vector<std::array<int64_t, 6>> hist;
    // Per owned point: its owner's camera count is below min_coverage, so its
    // label is weak evidence when it becomes a seed.
    std::vector<uint8_t> weak;
    int64_t uncovered = 0;
    // Owned points the whole dataset sees fewer than min_coverage times: no
    // partition could give them more views, so they are not an ownership fault.
    int64_t data_limited = 0;
};

// Dense points no camera sees still sit inside an area some part owns. Give
// them that part so prepare seeds them in one region and the merge keeps them
// exactly once, instead of fading them out of every part.
void adopt_uncovered(const DenseCloud& cloud, std::vector<int32_t>& owner) {
    std::vector<int32_t> owned_idx;
    std::vector<float> owned_xyz;
    owned_idx.reserve(owner.size());
    for (size_t i = 0; i < owner.size(); i++) {
        if (owner[i] < 0) continue;
        owned_idx.push_back((int32_t)i);
        owned_xyz.insert(owned_xyz.end(), cloud.xyz.begin() + (std::ptrdiff_t)i * 3,
                         cloud.xyz.begin() + (std::ptrdiff_t)i * 3 + 3);
    }
    if (owned_idx.empty()) return;
    const KdTree3 tree(owned_xyz.data(), (int64_t)owned_idx.size());
    parallel_for((int64_t)owner.size(), [&](int64_t i) {
        if (owner[(size_t)i] >= 0) return;
        float d2 = 0;
        int32_t hit = -1;
        if (tree.query(&cloud.xyz[(size_t)i * 3], -1, 1, &d2, &hit) != 1 || hit < 0) return;
        owner[(size_t)i] = owner[(size_t)owned_idx[(size_t)hit]];
    });
}

// Project every dense point into every camera, keep the ones the depth buffer
// does not hide, and let the cameras that see a point vote for its part.
// linked[c * parts + k] = camera c covisits at least one core camera of part k.
// Ring cameras must satisfy this: a camera that only grazes a far part from a
// distance becomes an isolated camera inside that part's block, and its views
// train the wrong region.
std::vector<uint8_t> camera_part_links(const Covisibility& cov,
                                       const std::vector<int32_t>& frame_label, int parts,
                                       int64_t n_cam) {
    const auto& g = cov.cameras;
    if (parts <= 0 || g.n() != (size_t)n_cam || g.adj.empty()) return {};
    std::vector<uint8_t> linked((size_t)(n_cam * parts), 0);
    for (uint32_t c = 0; c < g.n(); c++)
        for (uint32_t a = g.offs[c]; a < g.offs[c + 1]; a++) {
            const int32_t k = frame_label[(size_t)g.adj[a]];
            if (k >= 0 && k < parts) linked[(size_t)(c * (uint32_t)parts + (uint32_t)k)] = 1;
        }
    return linked;
}

CoveragePass compute_visibility_coverage(const Dataset& ds,
                                         const std::vector<int32_t>& frame_label, int parts,
                                         const DenseCloud& cloud, int min_coverage,
                                         float ring_fraction, const std::vector<uint8_t>* linked,
                                         const PartitionLog& log,
                                         const std::atomic<bool>* cancel) {
    const int64_t n = cloud.size();
    const int64_t n_cam = ds.num_cameras;
    const int K = std::max(1, parts);
    CoveragePass out;
    out.owner.assign((size_t)n, -1);
    out.cov.assign((size_t)(n * K), 0);
    out.weak.assign((size_t)n, 0);
    out.ring.assign((size_t)K, {});
    out.under_before.assign((size_t)K, 0);
    out.under_after.assign((size_t)K, 0);
    out.ring_added.assign((size_t)K, 0);
    out.mean.assign((size_t)K, 0.0);

    std::vector<CamView> views((size_t)n_cam);
    for (int64_t c = 0; c < n_cam; c++) views[(size_t)c] = frame_view(ds, c);

    // Depth buffers keep the front surface per camera, so points behind a wall
    // are not credited to the cameras on the far side of it.
    constexpr int kBufW = 160;
    std::vector<int64_t> bw((size_t)n_cam), bh((size_t)n_cam);
    std::vector<std::vector<float>> zbuf((size_t)n_cam);
    for (int64_t c = 0; c < n_cam; c++) {
        const Camera& cam = views[(size_t)c].cam;
        bw[(size_t)c] = kBufW;
        bh[(size_t)c] = cam.width > 0
                            ? std::max<int64_t>(16, (int64_t)std::llround(
                                                       (double)kBufW * cam.height / cam.width))
                            : kBufW;
    }
    const auto project = [&](int64_t c, const float* q, int64_t& px, int64_t& py,
                             double& depth) -> bool {
        const CamView& v = views[(size_t)c];
        const double p[3] = {q[0], q[1], q[2]};
        double ray[3];
        world_to_camera_ray(v, p, ray);
        if (!(ray[2] > 1e-6)) return false;
        const double len = std::sqrt(ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]);
        if (v.cos_max > -1.5 && ray[2] / len < v.cos_max) return false;
        double pixel[2];
        if (!ray_in_frame(v.cam, ray, pixel)) return false;
        const double sx = (double)bw[(size_t)c] / std::max(1, v.cam.width);
        const double sy = (double)bh[(size_t)c] / std::max(1, v.cam.height);
        px = (int64_t)std::llround(pixel[0] * sx);
        py = (int64_t)std::llround(pixel[1] * sy);
        if (px < 0 || py < 0 || px >= bw[(size_t)c] || py >= bh[(size_t)c]) return false;
        depth = ray[2];
        return true;
    };
    parallel_for(n_cam, [&](int64_t c) {
        auto& buf = zbuf[(size_t)c];
        buf.assign((size_t)(bw[(size_t)c] * bh[(size_t)c]), 3.0e38f);
        for (int64_t i = 0; i < n; i++) {
            int64_t px = 0, py = 0;
            double z = 0;
            if (!project(c, &cloud.xyz[(size_t)i * 3], px, py, z)) continue;
            float& slot = buf[(size_t)(py * bw[(size_t)c] + px)];
            if ((float)z < slot) slot = (float)z;
        }
    });
    stop_if(cancel);

    const auto buffer_min = [&](int64_t c, int64_t px, int64_t py) -> float {
        const int64_t w = bw[(size_t)c], h = bh[(size_t)c];
        const float* buf = zbuf[(size_t)c].data();
        float best = 3.0e38f;
        for (int64_t dy = -1; dy <= 1; dy++) {
            const int64_t y = py + dy;
            if (y < 0 || y >= h) continue;
            for (int64_t dx = -1; dx <= 1; dx++) {
                const int64_t x = px + dx;
                if (x < 0 || x >= w) continue;
                best = std::min(best, buf[(size_t)(y * w + x)]);
            }
        }
        return best;
    };

    // Pass 1: core-camera coverage per part.
    const int64_t kChunk = 8192;
    parallel_for((n + kChunk - 1) / kChunk, [&](int64_t chunk) {
        if (cancelled(cancel)) return;
        const int64_t lo = chunk * kChunk;
        const int64_t hi = std::min(n, lo + kChunk);
        for (int64_t i = lo; i < hi; i++) {
            uint16_t* row = &out.cov[(size_t)(i * K)];
            for (int64_t c = 0; c < n_cam; c++) {
                int64_t px = 0, py = 0;
                double z = 0;
                if (!project(c, &cloud.xyz[(size_t)i * 3], px, py, z)) continue;
                const float front = buffer_min(c, px, py);
                const float tol = 0.12f + 0.03f * (float)z;
                if ((float)z > front + tol) continue;
                const int32_t k = frame_label[(size_t)c];
                if (k < 0 || k >= K) continue;
                if (row[k] < 60000) row[k]++;
            }
        }
    });
    stop_if(cancel);
    int64_t uncovered = 0;
    int64_t data_limited = 0;
    std::vector<double> sum((size_t)K, 0.0);
    std::vector<int64_t> owned((size_t)K, 0);
    std::vector<std::array<int64_t, 6>> hist((size_t)K);
    for (auto& row : hist) row.fill(0);
    for (int64_t i = 0; i < n; i++) {
        const uint16_t* row = &out.cov[(size_t)(i * K)];
        int best = 0;
        int total = 0;
        int32_t pick = 0;
        for (int k = 0; k < K; k++) {
            total += row[k];
            if (row[k] > best) { best = row[k]; pick = k; }
        }
        if (best == 0) {
            uncovered++;
            continue;
        }
        if (total < min_coverage) data_limited++;
        out.owner[(size_t)i] = pick;
        owned[(size_t)pick]++;
        sum[(size_t)pick] += best;
        if (best < min_coverage) {
            out.under_before[(size_t)pick]++;
            out.weak[(size_t)i] = 1;
        }
        const int bucket = best == 1 ? 0 : best == 2 ? 1 : best <= 4 ? 2 : best <= 8 ? 3 : best <= 16 ? 4 : 5;
        hist[(size_t)pick][(size_t)bucket]++;
    }
    out.uncovered = uncovered;
    out.data_limited = data_limited;
    out.owned = owned;
    out.hist = hist;
    for (int k = 0; k < K; k++)
        if (owned[(size_t)k] > 0) out.mean[(size_t)k] = sum[(size_t)k] / (double)owned[(size_t)k];

    // Pass 2: greedy cover. A point only needs a ring camera when a couple more
    // cameras would reach the minimum; points no ring can rescue (fewer than
    // min_coverage cameras see them anywhere) are left out, and a camera is
    // only added while it still finishes off points, so the ring stays small.
    std::vector<int32_t> candidates;
    candidates.reserve((size_t)n / 8 + 1);
    for (int64_t i = 0; i < n; i++) {
        const int32_t k = out.owner[(size_t)i];
        if (k >= 0 && out.cov[(size_t)(i * K + k)] < min_coverage) candidates.push_back((int32_t)i);
    }
    if (!candidates.empty()) {
        // needs[i] = cameras still missing, 0 once covered or impossible.
        std::vector<uint8_t> needs((size_t)n, 0);
        for (int32_t idx : candidates) {
            const int32_t k = out.owner[(size_t)idx];
            int total = 0;
            for (int q = 0; q < K; q++) total += out.cov[(size_t)(idx * K + q)];
            if (total < min_coverage) continue;
            needs[(size_t)idx] = (uint8_t)(min_coverage - out.cov[(size_t)(idx * K + k)]);
        }
        std::vector<std::vector<int32_t>> hits((size_t)n_cam);
        const int64_t kChunk2 = 256;
        parallel_for((n_cam + kChunk2 - 1) / kChunk2, [&](int64_t chunk) {
            if (cancelled(cancel)) return;
            const int64_t lo = chunk * kChunk2;
            const int64_t hi = std::min(n_cam, lo + kChunk2);
            for (int64_t c = lo; c < hi; c++) {
                auto& mine = hits[(size_t)c];
                for (int32_t idx : candidates) {
                    if (needs[(size_t)idx] == 0) continue;
                    int64_t px = 0, py = 0;
                    double z = 0;
                    if (!project(c, &cloud.xyz[(size_t)idx * 3], px, py, z)) continue;
                    const float front = buffer_min(c, px, py);
                    const float tol = 0.12f + 0.03f * (float)z;
                    if ((float)z > front + tol) continue;
                    mine.push_back(idx);
                }
            }
        });
        stop_if(cancel);

        std::vector<std::vector<int32_t>> pool((size_t)K);
        {
            std::vector<uint8_t> seen((size_t)(n_cam * K), 0);
            for (int64_t c = 0; c < n_cam; c++) {
                const int32_t own = frame_label[(size_t)c];
                if (own >= 0 && own < K) seen[(size_t)(c * K + own)] = 1;
            }
            for (int64_t c = 0; c < n_cam; c++) {
                for (int32_t idx : hits[(size_t)c]) {
                    const int32_t k = out.owner[(size_t)idx];
                    if (k < 0 || k >= K || seen[(size_t)(c * K + k)]) continue;
                    if (linked && !(*linked)[(size_t)(c * K + k)]) continue;
                    seen[(size_t)(c * K + k)] = 1;
                    pool[(size_t)k].push_back((int32_t)c);
                }
            }
        }

        std::vector<std::vector<int32_t>> ring((size_t)K);
        for (int k = 0; k < K; k++) {
            const int64_t core = std::count(frame_label.begin(), frame_label.end(), (int32_t)k);
            const int64_t cap = std::max<int64_t>(0, (int64_t)std::llround(
                                                         (double)ring_fraction * (double)core));
            std::vector<uint8_t> taken((size_t)n_cam, 0);
            while ((int64_t)ring[(size_t)k].size() < cap) {
                int64_t best_score = 0;
                int32_t best_cam = -1;
                for (int32_t c : pool[(size_t)k]) {
                    if (taken[(size_t)c]) continue;
                    int64_t score = 0;
                    for (int32_t idx : hits[(size_t)c]) {
                        if (out.owner[(size_t)idx] != k) continue;
                        const uint8_t nd = needs[(size_t)idx];
                        if (nd == 1) score += 3;
                        else if (nd > 1) score += 1;
                    }
                    if (score > best_score) {
                        best_score = score;
                        best_cam = c;
                    }
                }
                if (best_cam < 0 || best_score < 3) break;
                taken[(size_t)best_cam] = 1;
                ring[(size_t)k].push_back(best_cam);
                for (int32_t idx : hits[(size_t)best_cam]) {
                    if (out.owner[(size_t)idx] != k) continue;
                    if (needs[(size_t)idx] > 0) needs[(size_t)idx]--;
                }
            }
            out.ring_added[(size_t)k] = (int64_t)ring[(size_t)k].size();
        }
        out.ring = std::move(ring);
    }

    // Pass 3: how many candidates the coverage ring rescues.
    for (int32_t idx : candidates) {
        const int32_t k = out.owner[(size_t)idx];
        if (k < 0) continue;
        int count = out.cov[(size_t)(idx * K + k)];
        for (int32_t c : out.ring[(size_t)k]) {
            int64_t px = 0, py = 0;
            double z = 0;
            if (!project(c, &cloud.xyz[(size_t)idx * 3], px, py, z)) continue;
            const float front = buffer_min(c, px, py);
            const float tol = 0.12f + 0.03f * (float)z;
            if ((float)z > front + tol) continue;
            count++;
            if (count >= min_coverage) break;
        }
        if (count < min_coverage) out.under_after[(size_t)k]++;
    }
    if (log) {
        char buf[288];
        std::snprintf(buf, sizeof buf,
                      "visibility: %lld dense points, %lld owned (%lld uncovered, adopted by the nearest "
                      "covered region), min coverage %d, "
                      "%lld owned points see < %d cameras in the whole dataset (data limited)",
                      (long long)n, (long long)(n - uncovered), (long long)uncovered,
                      min_coverage, (long long)data_limited, min_coverage);
        log(buf);
        for (int k = 0; k < K; k++) {
            const int64_t owned_k = out.owned[(size_t)k];
            const auto& h = out.hist[(size_t)k];
            std::snprintf(buf, sizeof buf,
                          "visibility part %d: owned %lld, mean %.1f cameras, < %d: %lld (%.1f%%), "
                          "ring +%lld -> < %d: %lld (%.1f%%), cov 1/2/3-4/5-8/9-16/17+: "
                          "%lld/%lld/%lld/%lld/%lld/%lld",
                          k, (long long)owned_k, out.mean[(size_t)k], min_coverage,
                          (long long)out.under_before[(size_t)k],
                          owned_k ? 100.0 * (double)out.under_before[(size_t)k] / (double)owned_k
                                  : 0.0,
                          (long long)out.ring_added[(size_t)k], min_coverage,
                          (long long)out.under_after[(size_t)k],
                          owned_k ? 100.0 * (double)out.under_after[(size_t)k] / (double)owned_k
                                  : 0.0,
                          (long long)h[0], (long long)h[1], (long long)h[2], (long long)h[3],
                          (long long)h[4], (long long)h[5]);
            log(buf);
        }
    }

    // Unseen points are still part of the scene: adopt them into the nearest
    // covered region so they reach prepare and the merge with one owner.
    adopt_uncovered(cloud, out.owner);
    return out;
}

// Part whose cameras hold most of a sparse point's track: the reconstruction
// itself says which cameras see the point, no projection guesswork. Points with
// no usable track fall back to the nearest camera's part.
std::vector<int32_t> sparse_track_labels(const Dataset& ds, const Covisibility& cov,
                                         const std::vector<int32_t>& frame_label,
                                         const std::vector<float>& centers, int parts,
                                         const std::atomic<bool>* cancel, int64_t* voted,
                                         std::vector<uint8_t>* votes = nullptr,
                                         std::vector<uint8_t>* totals = nullptr,
                                         std::vector<uint8_t>* seconds = nullptr) {
    const int64_t n = (int64_t)ds.xyz.size() / 3;
    const int K = std::max(1, parts);
    std::vector<int32_t> out((size_t)n, -1);
    if (voted) *voted = 0;
    if (votes) votes->assign((size_t)n, 0);
    if (totals) totals->assign((size_t)n, 0);
    if (seconds) seconds->assign((size_t)n, 0);
    const bool tracked = cov.has_tracks() && cov.num_points() == n;
    int64_t hits = 0;
    if (tracked) {
        std::vector<int32_t> count((size_t)K, 0);
        for (int64_t i = 0; i < n; i++) {
            if (i % 65536 == 0) stop_if(cancel);
            std::fill(count.begin(), count.end(), 0);
            int best = 0;
            int second = 0;
            int32_t pick = -1;
            int32_t seen = 0;
            for (int64_t k = cov.begin(i); k < cov.end(i); k++) {
                const int64_t f = cov.frame[(size_t)k];
                if (f < 0 || f >= (int64_t)frame_label.size()) continue;
                const int32_t part = frame_label[(size_t)f];
                if (part < 0 || part >= K) continue;
                seen++;
                const int now = ++count[(size_t)part];
                if (now > best) {
                    best = now;
                    pick = part;
                }
            }
            if (pick >= 0) {
                // Second-highest vote of a different part: a point whose tracks
                // all fall in one part has no cross-part evidence at all.
                for (int k = 0; k < K; k++)
                    if (k != pick && count[(size_t)k] > second) second = count[(size_t)k];
            }
            if (pick >= 0) {
                out[(size_t)i] = pick;
                if (votes) (*votes)[(size_t)i] = (uint8_t)std::min(best, 255);
                if (totals) (*totals)[(size_t)i] = (uint8_t)std::min<int32_t>(seen, 255);
                if (seconds) (*seconds)[(size_t)i] = (uint8_t)std::min(second, 255);
                hits++;
            }
        }
    }
    if (hits < n && !centers.empty()) {
        const KdTree3 cams(centers.data(), (int64_t)centers.size() / 3);
        for (int64_t i = 0; i < n; i++) {
            if (out[(size_t)i] >= 0) continue;
            const float q[3] = {(float)ds.xyz[(size_t)i * 3], (float)ds.xyz[(size_t)i * 3 + 1],
                                (float)ds.xyz[(size_t)i * 3 + 2]};
            float d2 = 0;
            int32_t hit = -1;
            if (cams.query(q, -1, 1, &d2, &hit) == 1 && hit >= 0)
                out[(size_t)i] = frame_label[(size_t)hit];
        }
    }
    if (voted) *voted = hits;
    return out;
}

// Median distance from a dense point to its nearest sparse point: how far the
// reconstruction's points sit from the LiDAR surface. Using this as the scale
// keeps the gap test honest even when the sparse points are dense but drifted,
// which would make a fixed "sparse spacing" threshold select everything.
double dense_sparse_distance_median(const Dataset& ds, const DenseCloud& cloud,
                                    const std::vector<int32_t>& owner,
                                    const std::atomic<bool>* cancel) {
    const int64_t n_pts = (int64_t)ds.xyz.size() / 3;
    const int64_t n_dense = cloud.size();
    if (n_pts < 2 || n_dense == 0) return 0.0;
    std::vector<float> pts((size_t)n_pts * 3);
    for (int64_t i = 0; i < n_pts * 3; i++) pts[(size_t)i] = (float)ds.xyz[(size_t)i];
    const KdTree3 tree(pts.data(), n_pts);
    const int64_t sample = std::min<int64_t>(n_dense, 20000);
    const int64_t step = std::max<int64_t>(1, n_dense / sample);
    std::vector<float> dist;
    dist.reserve((size_t)sample);
    for (int64_t i = 0; i < n_dense; i += step) {
        stop_if(cancel);
        if (owner[(size_t)i] < 0) continue;
        float d2 = 0;
        int32_t hit = -1;
        if (tree.query(&cloud.xyz[(size_t)i * 3], -1, 1, &d2, &hit) == 1)
            dist.push_back(std::sqrt(d2));
    }
    if (dist.empty()) return 0.0;
    const size_t mid = dist.size() / 2;
    std::nth_element(dist.begin(), dist.begin() + (std::ptrdiff_t)mid, dist.end());
    return (double)dist[mid];
}

// Label field shared by prepare and the merge: the sparse points own their
// region through their tracks and keep their observation directions, while
// dense points the reconstruction missed fill the gaps in between.
struct GapStats {
    int64_t seeds = 0;
    int64_t weak = 0;      // gap seeds whose visible-camera count is below the minimum
    int64_t compared = 0;  // gap seeds with a usable nearest sparse label
    int64_t agree = 0;     // ...and that label matches the dense visibility vote
};

std::shared_ptr<LabelField> build_mixed_field(const Dataset& ds,
                                              const std::vector<int32_t>& sparse_lab,
                                              const std::vector<float>& sparse_dirs,
                                              const DenseCloud& cloud,
                                              const std::vector<int32_t>& owner, double gap,
                                              int max_seeds, const std::vector<uint8_t>* weak,
                                              GapStats* stats,
                                              const std::atomic<bool>* cancel) {
    const int64_t n_pts = (int64_t)sparse_lab.size();
    std::vector<float> xyz;
    std::vector<int32_t> lab;
    std::vector<float> dirs;
    xyz.reserve((size_t)n_pts * 3);
    lab.reserve((size_t)n_pts);
    dirs.reserve((size_t)n_pts * 3);
    for (int64_t i = 0; i < n_pts; i++) {
        if (sparse_lab[(size_t)i] < 0) continue;
        for (int k = 0; k < 3; k++) xyz.push_back((float)ds.xyz[(size_t)i * 3 + k]);
        lab.push_back(sparse_lab[(size_t)i]);
        for (int k = 0; k < 3; k++) dirs.push_back(sparse_dirs[(size_t)i * 3 + k]);
    }
    int64_t filled = 0;
    std::vector<int32_t> chosen;
    std::vector<int32_t> near_sparse;   // nearest sparse point of each gap seed
    const int64_t n_dense = cloud.size();
    const bool use_gap = gap > 0.0 && n_pts > 0;
    if (use_gap) {
        std::vector<float> sparse_xyz((size_t)n_pts * 3);
        for (int64_t i = 0; i < n_pts * 3; i++) sparse_xyz[(size_t)i] = (float)ds.xyz[(size_t)i];
        const KdTree3 tree(sparse_xyz.data(), n_pts);
        std::vector<uint8_t> take((size_t)n_dense, 0);
        near_sparse.assign((size_t)n_dense, -1);
        parallel_for(n_dense, [&](int64_t i) {
            if (owner[(size_t)i] < 0) return;
            float d2 = 0;
            int32_t hit = -1;
            if (tree.query(&cloud.xyz[(size_t)i * 3], -1, 1, &d2, &hit) != 1) return;
            if ((double)std::sqrt(d2) > gap) {
                take[(size_t)i] = 1;
                near_sparse[(size_t)i] = hit;
            }
        });
        chosen.reserve((size_t)n_dense / 16 + 1);
        for (int64_t i = 0; i < n_dense; i++)
            if (take[(size_t)i]) chosen.push_back((int32_t)i);
    } else {
        chosen.reserve((size_t)n_dense);
        for (int64_t i = 0; i < n_dense; i++)
            if (owner[(size_t)i] >= 0) chosen.push_back((int32_t)i);
    }
    if (stats) {
        for (int32_t i : chosen) {
            if (weak && !weak->empty() && (*weak)[(size_t)i]) stats->weak++;
            if (i >= 0 && (size_t)i < near_sparse.size() && near_sparse[(size_t)i] >= 0) {
                const int32_t lab = sparse_lab[(size_t)near_sparse[(size_t)i]];
                if (lab >= 0) {
                    stats->compared++;
                    if (lab == owner[(size_t)i]) stats->agree++;
                }
            }
        }
    }
    stop_if(cancel);
    const int64_t cap = std::max(1, max_seeds);
    const int64_t stride = std::max<int64_t>(1, ((int64_t)chosen.size() + cap - 1) / cap);
    for (size_t k = 0; k < chosen.size(); k += (size_t)stride) {
        const int32_t i = chosen[k];
        for (int c = 0; c < 3; c++) xyz.push_back(cloud.xyz[(size_t)i * 3 + c]);
        lab.push_back(owner[(size_t)i]);
        dirs.insert(dirs.end(), {0.0f, 0.0f, 0.0f});
        filled++;
    }
    if (stats) stats->seeds = filled;
    if (lab.empty()) return nullptr;
    auto built = LabelField::build(xyz.data(), lab.data(), dirs.data(), (int64_t)lab.size(), 8, false);
    return std::make_shared<LabelField>(std::move(built));
}

void account_for_disconnected_parts(const part::graph::WeightedGraph& g,
                                    part::graph::LabelCutOptions& options) {
    if (!options.parts) return;
    std::vector<uint32_t> all((size_t)g.n());
    std::iota(all.begin(), all.end(), 0u);
    const auto components = part::graph::connected_components(g, all);
    size_t tiny = 0;
    for (const auto& component : components) {
        double cameras = 0;
        for (uint32_t node : component) cameras += options.cost ? options.cost[node] : 1.0;
        tiny += cameras < options.min_final;
    }
    if (components.size() - tiny > options.parts)
        throw std::runtime_error("partition: requested parts fewer than disconnected groups; "
                                 "use voronoi or increase parts");
    options.parts += tiny;
}

// ===========================================================================
// VoronoiPartition.h
// ===========================================================================

std::vector<float> voronoi_fit_positions(const std::vector<float>& cameras, int minimum,
                                         const std::atomic<bool>* cancel) {
    if (cancel && cancel->load()) throw std::runtime_error("partition: cancelled");
    for (float value : cameras)
        if (!std::isfinite(value)) throw std::runtime_error("partition: non-finite camera position");
    const size_t n = cameras.size() / 3;
    if (n < 32) return cameras;
    const KdTree3 tree(cameras.data(), (int64_t)n);
    std::vector<float> distance(n), positive;
    for (size_t i = 0; i < n; i++) {
        if (i % 1024 == 0 && cancel && cancel->load()) throw std::runtime_error("partition: cancelled");
        float d[8];
        int32_t ids[8];
        const int found = tree.query(cameras.data() + i * 3, (int32_t)i, 8, d, ids);
        distance[i] = found ? *std::max_element(d, d + found) : 0;
        if (distance[i] > 0) positive.push_back(distance[i]);
    }
    if (positive.empty()) return cameras;
    const size_t middle = positive.size() / 2;
    std::nth_element(positive.begin(), positive.begin() + (std::ptrdiff_t)middle, positive.end());
    const double threshold = 16.0 * 16.0 * positive[middle];
    std::vector<size_t> isolated;
    for (size_t i = 0; i < n; i++) if (distance[i] > threshold) isolated.push_back(i);
    if (isolated.empty()) return cameras;
    std::sort(isolated.begin(), isolated.end(), [&](size_t a, size_t b) {
        return distance[a] != distance[b] ? distance[a] > distance[b] : a < b;
    });
    isolated.resize(std::min(isolated.size(), n / 50));
    if (n - isolated.size() < (size_t)minimum) return cameras;
    std::vector<bool> omit(n, false);
    for (size_t i : isolated) omit[i] = true;
    std::vector<float> fit;
    fit.reserve((n - isolated.size()) * 3);
    for (size_t i = 0; i < n; i++)
        if (!omit[i]) fit.insert(fit.end(), cameras.begin() + (std::ptrdiff_t)i * 3,
                                 cameras.begin() + (std::ptrdiff_t)i * 3 + 3);
    std::set<std::array<float, 3>> distinct;
    for (size_t i = 0; i < fit.size() && distinct.size() < (size_t)minimum; i += 3)
        distinct.insert({fit[i], fit[i + 1], fit[i + 2]});
    if (distinct.size() < (size_t)minimum) return cameras;
    return fit;
}

std::vector<float> voronoi_centers(const std::vector<float>& cameras, int parts,
                                   const std::atomic<bool>* cancel) {
    const size_t n = cameras.size() / 3;
    if (n == 0 || cameras.size() % 3 || parts < 1 || parts > 254 || (size_t)parts > n)
        throw std::runtime_error("partition: invalid Voronoi camera count or part count");
    for (float value : cameras)
        if (!std::isfinite(value)) throw std::runtime_error("partition: non-finite camera position");
    std::vector<float> centers(cameras.begin(), cameras.begin() + 3);
    std::vector<double> distance(n, std::numeric_limits<double>::infinity());
    auto squared = [&](size_t i, const float* c) {
        double d = 0;
        for (int r = 0; r < 3; r++) {
            const double v = (double)cameras[i * 3 + r] - c[r];
            d += v * v;
        }
        return d;
    };
    for (int k = 1; k < parts; k++) {
        if (cancel && cancel->load()) throw std::runtime_error("partition: cancelled");
        const float* last = centers.data() + (std::ptrdiff_t)(k - 1) * 3;
        for (size_t i = 0; i < n; i++) distance[i] = std::min(distance[i], squared(i, last));
        const size_t farthest = (size_t)(std::max_element(distance.begin(), distance.end()) - distance.begin());
        if (!(distance[farthest] > 0))
            throw std::runtime_error("partition: fewer distinct camera positions than Voronoi parts");
        centers.insert(centers.end(), cameras.begin() + (std::ptrdiff_t)farthest * 3,
                       cameras.begin() + (std::ptrdiff_t)farthest * 3 + 3);
    }
    std::vector<int> labels(n, -1);
    for (int iteration = 0; iteration < 100; iteration++) {
        if (cancel && cancel->load()) throw std::runtime_error("partition: cancelled");
        std::vector<double> sums((size_t)parts * 3, 0);
        std::vector<int64_t> counts((size_t)parts, 0);
        bool changed = false;
        for (size_t i = 0; i < n; i++) {
            int best = 0;
            double d = squared(i, centers.data());
            for (int k = 1; k < parts; k++) {
                const double candidate = squared(i, centers.data() + (std::ptrdiff_t)k * 3);
                if (candidate < d) { d = candidate; best = k; }
            }
            changed |= labels[i] != best;
            labels[i] = best;
            counts[(size_t)best]++;
            for (int r = 0; r < 3; r++) sums[(size_t)best * 3 + r] += cameras[i * 3 + r];
        }
        if (!changed) break;
        for (int k = 0; k < parts; k++) {
            if (!counts[(size_t)k])
                throw std::runtime_error("partition: empty Voronoi cell; request fewer parts");
            for (int r = 0; r < 3; r++)
                centers[(size_t)k * 3 + r] = (float)(sums[(size_t)k * 3 + r] / counts[(size_t)k]);
        }
    }
    return centers;
}

void partition_voronoi(ScenePartition& p, const std::atomic<bool>* cancel) {
    const int64_t n = (int64_t)p.frame_centers.size() / 3;
    const auto& opt = p.options;
    int parts = opt.parts > 0 ? opt.parts
                              : (int)((n + std::max(1, opt.max_images) - 1) / std::max(1, opt.max_images));
    for (;;) {
        if (parts > 254 || parts > n) throw std::runtime_error("partition: too many Voronoi parts");
        const auto fit = voronoi_fit_positions(p.frame_centers, parts, cancel);
        const auto centers = voronoi_centers(fit, parts, cancel);
        std::vector<int32_t> labels((size_t)parts);
        std::iota(labels.begin(), labels.end(), 0);
        auto field = LabelField::build(centers.data(), labels.data(), nullptr, parts, 8, true);
        p.frame_label.resize((size_t)n);
        field.labels_of(p.frame_centers.data(), n, p.frame_label.data());
        std::vector<int64_t> counts((size_t)parts, 0);
        for (int32_t label : p.frame_label) {
            if (label < 0 || label >= parts) throw std::runtime_error("partition: invalid Voronoi owner");
            counts[(size_t)label]++;
        }
        if (*std::min_element(counts.begin(), counts.end()) == 0)
            throw std::runtime_error("partition: empty Voronoi cell; request fewer parts");
        if (opt.parts <= 0 && *std::max_element(counts.begin(), counts.end()) > opt.max_images) {
            parts++;
            continue;
        }
        std::vector<int32_t> order = labels;
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return counts[(size_t)a] > counts[(size_t)b]; });
        for (int k = 0; k < parts; k++) labels[(size_t)order[(size_t)k]] = k;
        p.field = std::make_shared<LabelField>(
            LabelField::build(centers.data(), labels.data(), nullptr, parts, 8, true));
        p.field->labels_of(p.frame_centers.data(), n, p.frame_label.data());
        p.num_parts = parts;
        return;
    }
}

// ===========================================================================
// Covisibility
// ===========================================================================

std::unordered_map<int32_t, int32_t> frame_of_image_id(const Dataset& ds) {
    std::unordered_map<int32_t, int32_t> out;
    out.reserve((size_t)ds.num_cameras * 2);
    for (int64_t i = 0; i < ds.num_cameras; i++) out[ds.image_ids[(size_t)i]] = (int32_t)i;
    return out;
}

bool covisibility_from_tracks(const Dataset& ds, Covisibility& out,
                              const PartitionOptions& opt,
                              const std::atomic<bool>* cancel) {
    if (ds.track_beg.empty() || (int64_t)ds.track_beg.size() - 1 != ds.num_points()) return false;
    const auto index = frame_of_image_id(ds);
    out.beg.assign(1, 0);
    out.frame.clear();
    out.frame.reserve(ds.track_image_id.size());
    for (size_t i = 0; i + 1 < ds.track_beg.size(); i++) {
        if (i % 65536 == 0) stop_if(cancel);
        for (int64_t k = ds.track_beg[i]; k < ds.track_beg[i + 1]; k++) {
            auto it = index.find(ds.track_image_id[(size_t)k]);
            if (it != index.end()) out.frame.push_back(it->second);
        }
        out.beg.push_back((int64_t)out.frame.size());
    }
    if (out.frame.empty()) return false;
    set_camera_graph(out, (size_t)ds.num_cameras, opt.method, cancel);
    out.source = CovisibilitySource::Tracks;
    return true;
}

bool covisibility_from_projection(const Dataset& ds, const PartitionOptions& opt,
                                  Covisibility& out, const std::atomic<bool>* cancel) {
    const int64_t n_pts = ds.num_points();
    const int64_t n_cam = ds.num_cameras;
    if (n_pts == 0 || n_cam == 0) return false;
    const int64_t stride = std::max<int64_t>(
        1, (n_pts + std::max(1, opt.max_projected_points) - 1) / std::max(1, opt.max_projected_points));
    std::vector<int64_t> sample;
    sample.reserve((size_t)((n_pts + stride - 1) / stride));
    for (int64_t i = 0; i < n_pts; i += stride) sample.push_back(i);
    std::vector<CamView> views((size_t)n_cam);
    for (int64_t i = 0; i < n_cam; i++) views[(size_t)i] = frame_view(ds, i);

    std::vector<std::vector<int32_t>> seen((size_t)n_cam);
    parallel_for(n_cam, [&](int64_t c) {
        if (cancelled(cancel)) return;
        std::vector<int32_t>& s = seen[(size_t)c];
        const auto& view = views[(size_t)c];
        if (opt.projection_depth_slack <= 0) {
            for (size_t k = 0; k < sample.size(); k++)
                if (frame_sees(view, &ds.xyz[(size_t)sample[k] * 3])) s.push_back((int32_t)k);
            return;
        }
        const int side = std::max({1, view.cam.width, view.cam.height});
        const int width = std::max(1, 64 * view.cam.width / side);
        const int height = std::max(1, 64 * view.cam.height / side);
        std::vector<float> nearest((size_t)width * height, std::numeric_limits<float>::infinity());
        auto second = nearest;
        struct Observed { int32_t point, cell; float depth; };
        std::vector<Observed> projected;
        for (size_t k = 0; k < sample.size(); k++) {
            double pixel[2], depth;
            if (!frame_sees(view, &ds.xyz[(size_t)sample[k] * 3], pixel, &depth)) continue;
            const int x = std::clamp((int)(pixel[0] * width / std::max(1, view.cam.width)), 0, width - 1);
            const int y = std::clamp((int)(pixel[1] * height / std::max(1, view.cam.height)), 0, height - 1);
            const size_t cell = (size_t)y * width + x;
            const float d = (float)depth;
            projected.push_back({(int32_t)k, (int32_t)cell, d});
            if (d < nearest[cell]) { second[cell] = nearest[cell]; nearest[cell] = d; }
            else if (d < second[cell]) second[cell] = d;
        }
        for (const auto& point : projected)
            if (point.depth <= second[(size_t)point.cell] * (1.0f + opt.projection_depth_slack))
                s.push_back(point.point);
    });
    stop_if(cancel);
    std::vector<int64_t> count(sample.size() + 1, 0);
    for (int64_t c = 0; c < n_cam; c++)
        for (int32_t k : seen[(size_t)c]) count[(size_t)k + 1]++;
    for (size_t i = 1; i < count.size(); i++) count[i] += count[i - 1];
    std::vector<int32_t> frame((size_t)count.back());
    {
        std::vector<int64_t> fill(count.begin(), count.end() - 1);
        for (int64_t c = 0; c < n_cam; c++)
            for (int32_t k : seen[(size_t)c]) frame[(size_t)fill[(size_t)k]++] = (int32_t)c;
    }
    seen.clear();
    seen.shrink_to_fit();
    out.point_row.resize((size_t)n_pts);
    for (int64_t i = 0; i < n_pts; i++) out.point_row[(size_t)i] = (int32_t)(i / stride);
    out.beg = std::move(count);
    out.frame = std::move(frame);
    out.source = CovisibilitySource::Projection;
    return set_camera_graph(out, (size_t)n_cam, opt.method, cancel);
}

void covisibility_from_proximity(const Dataset& ds, const PartitionOptions& opt,
                                 Covisibility& out, const std::atomic<bool>* cancel) {
    const int64_t n = ds.num_cameras;
    const int k = std::max(1, opt.proximity_neighbours);
    std::vector<double> c((size_t)n * 3), dir((size_t)n * 3);
    for (int64_t i = 0; i < n; i++) {
        const float* M = &ds.c2w[(size_t)i * 12];
        for (int r = 0; r < 3; r++) {
            c[(size_t)i * 3 + r] = M[r * 4 + 3];
            dir[(size_t)i * 3 + r] = -M[r * 4 + 2];
        }
    }
    std::vector<std::vector<std::pair<double, int32_t>>> nearest((size_t)n);
    parallel_for(n, [&](int64_t i) {
        if (cancelled(cancel)) return;
        std::vector<std::pair<double, int32_t>>& best = nearest[(size_t)i];
        for (int64_t j = 0; j < n; j++) {
            if (j == i) continue;
            double d2 = 0;
            for (int r = 0; r < 3; r++) {
                const double d = c[(size_t)i * 3 + r] - c[(size_t)j * 3 + r];
                d2 += d * d;
            }
            if ((int)best.size() < k) {
                best.emplace_back(d2, (int32_t)j);
                std::push_heap(best.begin(), best.end());
            } else if (d2 < best.front().first) {
                std::pop_heap(best.begin(), best.end());
                best.back() = {d2, (int32_t)j};
                std::push_heap(best.begin(), best.end());
            }
        }
    });
    stop_if(cancel);
    part::graph::EdgeAccumulator acc;
    for (int64_t i = 0; i < n; i++)
        for (const auto& [d2, j] : nearest[(size_t)i]) {
            double cosang = 0;
            for (int r = 0; r < 3; r++) cosang += dir[(size_t)i * 3 + r] * dir[(size_t)j * 3 + r];
            acc.add((uint32_t)i, (uint32_t)j, 1.0 + std::max(0.0, cosang));
        }
    out.cameras = acc.build((size_t)n);
    out.camera_graph_built = true;
    out.beg.assign((size_t)ds.num_points() + 1, 0);
    out.frame.clear();
    out.point_row.clear();
    out.source = CovisibilitySource::Proximity;
}

}  // namespace

const char* covisibility_source_name(CovisibilitySource s) {
    switch (s) {
        case CovisibilitySource::Auto: return "auto";
        case CovisibilitySource::Tracks: return "tracks";
        case CovisibilitySource::Projection: return "projection";
        case CovisibilitySource::Proximity: return "proximity";
    }
    return "auto";
}

const char* partition_method_name(PartitionMethod m) {
    switch (m) {
        case PartitionMethod::Graph: return "graph";
        case PartitionMethod::ViewGraph: return "viewgraph";
        case PartitionMethod::Voronoi: return "voronoi";
    }
    return "viewgraph";
}

bool partition_method_from_name(const std::string& s, PartitionMethod& out) {
    for (PartitionMethod m : {PartitionMethod::Graph, PartitionMethod::ViewGraph, PartitionMethod::Voronoi})
        if (s == partition_method_name(m)) { out = m; return true; }
    return false;
}

bool covisibility_source_from_name(const std::string& s, CovisibilitySource& out) {
    for (CovisibilitySource c : {CovisibilitySource::Auto, CovisibilitySource::Tracks,
                                 CovisibilitySource::Projection, CovisibilitySource::Proximity})
        if (s == covisibility_source_name(c)) { out = c; return true; }
    return false;
}

bool tracks_usable(const Dataset& ds) {
    return !ds.track_beg.empty() && (int64_t)ds.track_beg.size() - 1 == ds.num_points();
}

Covisibility build_covisibility(const Dataset& ds, const PartitionOptions& opt,
                                const PartitionLog& log, const std::atomic<bool>* cancel) {
    Covisibility out;
    if (!std::isfinite(opt.projection_depth_slack) || opt.projection_depth_slack < 0)
        throw std::runtime_error("partition: projection depth slack must be finite and nonnegative");
    if (ds.num_cameras == 0) return out;
    const CovisibilitySource want = opt.source;
    if ((want == CovisibilitySource::Auto || want == CovisibilitySource::Tracks) &&
        covisibility_from_tracks(ds, out, opt, cancel))
        return out;
    if (want == CovisibilitySource::Tracks && log) log("no usable tracks; falling back to projection");
    stop_if(cancel);
    if (want != CovisibilitySource::Proximity && covisibility_from_projection(ds, opt, out, cancel))
        return out;
    if (want == CovisibilitySource::Projection && log)
        log("no seed points to project; falling back to camera proximity");
    stop_if(cancel);
    covisibility_from_proximity(ds, opt, out, cancel);
    return out;
}

std::vector<int32_t> ScenePartition::frames_of(int part) const {
    std::vector<int32_t> out;
    if (part < 0 || part >= num_parts) return out;
    for (size_t i = 0; i < frame_label.size(); i++)
        if (frame_label[i] == part) out.push_back((int32_t)i);
    out.insert(out.end(), ring[(size_t)part].begin(), ring[(size_t)part].end());
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

int64_t ScenePartition::core_count(int part) const {
    int64_t n = 0;
    for (int32_t l : frame_label) n += l == part;
    return n;
}

ScenePartition partition_scene(const Dataset& ds, const Covisibility& cov,
                               const PartitionOptions& opt, const PartitionLog& log,
                               const std::atomic<bool>* cancel) {
    const int64_t n_cam = ds.num_cameras;
    if (n_cam == 0) throw std::runtime_error("partition: the dataset has no cameras");
    if (!cov.camera_graph_built && opt.method != PartitionMethod::Voronoi)
        throw std::runtime_error("partition: this method requires a camera graph");
    ScenePartition p;
    p.options = opt;
    p.source = cov.source;
    p.frame_names = unique_tails(ds.image_names);

    const int64_t n_pts = ds.num_points();
    const bool tracked = cov.has_tracks() && cov.num_points() == n_pts;
    p.frame_centers.resize((size_t)n_cam * 3);
    for (int64_t i = 0; i < n_cam; i++)
        for (int r = 0; r < 3; r++)
            p.frame_centers[(size_t)i * 3 + r] = ds.c2w[(size_t)i * 12 + r * 4 + 3];
    std::vector<int64_t> pick;
    {
        const int64_t stride = std::max<int64_t>(
            1, (n_pts + std::max(1, opt.max_seeds) - 1) / std::max(1, opt.max_seeds));
        for (int64_t i = 0; i < n_pts; i += stride)
            if (!tracked || cov.begin(i) < cov.end(i)) pick.push_back(i);
    }
    std::vector<int32_t> own;
    const bool graph_cut = opt.method == PartitionMethod::Graph && tracked && n_pts > 0;

    if (opt.method == PartitionMethod::Voronoi) {
        partition_voronoi(p, cancel);
    } else if (graph_cut) {
        const Visibility vis = visibility_of(ds, cov, pick, p.frame_centers, n_cam, cancel);
        stop_if(cancel);
        const int64_t min_final = std::max<int64_t>(
            {2, n_cam / 50, static_cast<int64_t>(std::max(0, opt.min_images))});
        int32_t n_patch = 0;
        const std::vector<int32_t> patch = patch_points(vis, n_patch);
        constexpr double kSmooth = 2.0;
        double vote_mass = 0, nb_mass = 0;
        for (float w : vis.pw) vote_mass += w;
        for (float a : vis.nw) nb_mass += a;
        const double lambda = nb_mass > 0 ? kSmooth * vote_mass / nb_mass : 0.0;
        const part::graph::WeightedGraph joint = joint_graph(vis, patch, n_patch, n_cam, lambda);
        std::vector<double> cost((size_t)joint.n(), 1e-9);
        std::fill(cost.begin(), cost.begin() + (std::ptrdiff_t)n_cam, 1.0);

        double leaf = (double)opt.max_images;
        std::vector<double> share;
        std::vector<int64_t> hits;
        for (int attempt = 0; attempt < 6; attempt++) {
            part::graph::LabelCutOptions co;
            co.parts = opt.parts > 0 ? (size_t)opt.parts : 0;
            co.leaf_max = leaf;
            co.min_part = 2;
            co.cost = cost.data();
            co.min_final = (size_t)min_final;
            co.cancel = cancel;
            account_for_disconnected_parts(joint, co);
            const std::vector<int32_t> label = part::graph::cut_labels(joint, co);
            stop_if(cancel);
            p.frame_label.assign(label.begin(), label.begin() + (std::ptrdiff_t)n_cam);
            own.resize(pick.size());
            for (size_t j = 0; j < pick.size(); j++) own[j] = label[(size_t)(n_cam + patch[j])];
            int K = 0;
            for (int32_t l : label) K = std::max(K, l + 1);
            view_shares(vis, own, K, share, hits);
            for (int64_t c = 0; c < n_cam; c++) {
                if (vis.cbeg[(size_t)c + 1] == vis.cbeg[(size_t)c]) { p.frame_label[(size_t)c] = -1; continue; }
                const double* row = &share[(size_t)c * K];
                p.frame_label[(size_t)c] = (int32_t)(std::max_element(row, row + K) - row);
            }
            std::vector<int64_t> load((size_t)K, 0);
            for (int64_t c = 0; c < n_cam; c++) {
                if (p.frame_label[(size_t)c] < 0) continue;
                for (int32_t l = 0; l < K; l++)
                    if (l == p.frame_label[(size_t)c] ||
                        (hits[(size_t)c * K + l] >= opt.ring_min_points &&
                         share[(size_t)c * K + l] >= opt.ring_fraction))
                        load[(size_t)l]++;
            }
            const int64_t heaviest = *std::max_element(load.begin(), load.end());
            double cut = 0, total = 0;
            for (uint32_t i = 0; i < joint.n(); i++)
                for (uint32_t k = joint.offs[i]; k < joint.offs[i + 1]; k++) {
                    total += joint.w[k];
                    cut += joint.w[k] * (label[i] != label[joint.adj[k]]);
                }
            if (log) {
                char buf[192];
                std::snprintf(buf, sizeof buf,
                              "visibility cut: %d parts, cores to %.0f, cut %.2f%% of the graph, "
                              "heaviest part needs %lld cameras",
                              K, leaf, 100.0 * cut / std::max(total, 1e-300), (long long)heaviest);
                log(buf);
            }
            if (opt.parts > 0 || heaviest <= opt.max_images || leaf < 0.25 * opt.max_images) break;
            leaf *= (double)opt.max_images / (double)heaviest;
        }
        fill_unseen(p.frame_label, p.frame_centers);
        absorb_tiny_parts(p.frame_label, own, p.frame_centers, min_final);
        p.num_parts = renumber_parts(p.frame_label, own);
    } else {
        part::graph::LabelCutOptions co;
        co.parts = opt.parts > 0 ? (size_t)opt.parts : 0;
        co.leaf_max = (double)std::max(1, opt.max_images);
        co.min_part = 2;
        co.min_final = static_cast<size_t>(std::max<int64_t>(
            {2, n_cam / 50, static_cast<int64_t>(std::max(0, opt.min_images))}));
        co.cancel = cancel;
        account_for_disconnected_parts(cov.cameras, co);
        p.frame_label = part::graph::cut_labels(cov.cameras, co);
        stop_if(cancel);

        int n_parts = 0;
        for (int32_t l : p.frame_label) n_parts = std::max(n_parts, l + 1);
        std::vector<int64_t> size((size_t)n_parts, 0);
        for (int32_t l : p.frame_label) size[(size_t)l]++;
        std::vector<char> tiny((size_t)n_parts, 0);
        int n_real = 0;
        for (int k = 0; k < n_parts; k++) {
            tiny[(size_t)k] = size[(size_t)k] < (int64_t)co.min_final;
            n_real += !tiny[(size_t)k];
        }
        if (n_real > 0 && n_real < n_parts) {
            for (int64_t i = 0; i < n_cam; i++) {
                if (!tiny[(size_t)p.frame_label[(size_t)i]]) continue;
                const float* a = &ds.c2w[(size_t)i * 12];
                double best = 1e300;
                int32_t pick_part = -1;
                for (int64_t j = 0; j < n_cam; j++) {
                    if (tiny[(size_t)p.frame_label[(size_t)j]]) continue;
                    const float* b = &ds.c2w[(size_t)j * 12];
                    double d2 = 0;
                    for (int r = 0; r < 3; r++) {
                        const double d = (double)a[r * 4 + 3] - b[r * 4 + 3];
                        d2 += d * d;
                    }
                    if (d2 < best) { best = d2; pick_part = p.frame_label[(size_t)j]; }
                }
                if (pick_part >= 0) p.frame_label[(size_t)i] = pick_part;
            }
        }
        if (n_real == 0) {
            // The whole dataset is below the minimum part size: keep one part.
            std::fill(p.frame_label.begin(), p.frame_label.end(), 0);
        }
        std::vector<int64_t> count((size_t)n_parts, 0);
        for (int32_t l : p.frame_label) count[(size_t)l]++;
        std::vector<int> order((size_t)n_parts);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return count[(size_t)a] > count[(size_t)b]; });
        std::vector<int32_t> remap((size_t)n_parts, -1);
        int next = 0;
        for (int k : order)
            if (count[(size_t)k] > 0) remap[(size_t)k] = next++;
        for (int32_t& l : p.frame_label) l = remap[(size_t)l];
        p.num_parts = next;
    }
    // max_images is a hard ceiling on a part's core cameras, whatever the cut
    // above produced; rings still come on top of it.
    if (opt.method != PartitionMethod::Voronoi && opt.max_images > 0) {
        const int before = p.num_parts;
        p.num_parts = cap_part_cores(p.frame_label, graph_cut ? &own : nullptr, p.frame_centers,
                                     ds, pick, (int64_t)opt.max_images,
                                     std::max<int64_t>(2, (int64_t)opt.min_images));
        if (log && p.num_parts != before) {
            char buf[160];
            std::snprintf(buf, sizeof buf, "core cap %d cameras: %d parts became %d",
                          opt.max_images, before, p.num_parts);
            log(buf);
        }
    }
    if (p.num_parts > 254) throw std::runtime_error("partition: more than 254 parts");
    stop_if(cancel);

    if (!cov.camera_graph_built) {
        camera_track_statistics(cov, p, cancel);
    } else {
        p.core_pieces.assign((size_t)p.num_parts, 0);
        for (int k = 0; k < p.num_parts; k++) {
            std::vector<uint32_t> nodes;
            for (int64_t i = 0; i < n_cam; i++)
                if (p.frame_label[(size_t)i] == k) nodes.push_back((uint32_t)i);
            p.core_pieces[(size_t)k] = (int32_t)part::graph::connected_components(cov.cameras, nodes).size();
        }
        double total = 0, cut = 0;
        const part::graph::WeightedGraph& g = cov.cameras;
        for (uint32_t i = 0; i < g.n(); i++)
            for (uint32_t k = g.offs[i]; k < g.offs[i + 1]; k++) {
                total += g.w[k];
                if (p.frame_label[i] != p.frame_label[g.adj[k]]) cut += g.w[k];
            }
        p.cut_fraction = total > 0 ? cut / total : 0.0;
    }

    // ---- ownership from actual camera visibility (route 1) ----
    // The sparse reconstruction can miss whole areas the LiDAR covered; the
    // dense seed cloud then decides who sees what, not the nearest sparse point.
    p.point_label.assign((size_t)n_pts, -1);
    std::vector<std::vector<int32_t>> coverage_ring;
    bool visibility_used = false;
    if (opt.method != PartitionMethod::Voronoi && opt.visibility_min_coverage > 0 &&
        !opt.dense_ply.empty()) {
        DenseCloud cloud;
        std::string why;
        if (!load_dense_cloud(opt.dense_ply, cloud, &why)) {
            if (log) log("visibility: cannot read dense seeds (" + why + "), using sparse field");
        } else {
            const std::vector<uint8_t> links =
                camera_part_links(cov, p.frame_label, p.num_parts, ds.num_cameras);
            CoveragePass coverage = compute_visibility_coverage(
                ds, p.frame_label, p.num_parts, cloud, opt.visibility_min_coverage,
                opt.coverage_ring_fraction, links.empty() ? nullptr : &links, log, cancel);
            // Sparse points own their region through their own tracks; the
            // dense cloud only fills what the reconstruction missed.
            int64_t voted = 0;
            std::vector<uint8_t> votes, totals, seconds;
            std::vector<int32_t> sparse_lab = sparse_track_labels(
                ds, cov, p.frame_label, p.frame_centers, p.num_parts, cancel, &voted, &votes,
                &totals, &seconds);
            // How strong the track evidence actually is, and how many points each
            // lock rule would pin, so the threshold comes from data.
            std::array<int64_t, 6> ratio_hist{};
            int64_t lock_a = 0, lock_b = 0, lock_c = 0;
            for (int64_t i = 0; i < n_pts && votes.size() == (size_t)n_pts; i++) {
                const int tot = totals[(size_t)i];
                const int v = votes[(size_t)i];
                if (tot <= 0) continue;
                const double r = (double)v / (double)tot;
                ratio_hist[(size_t)(r < 0.5 ? 0 : r < 0.6 ? 1 : r < 0.7 ? 2 : r < 0.8 ? 3
                                                                             : r < 0.9 ? 4
                                                                                       : 5)]++;
                if (v >= 2 && v * 5 >= tot * 3) lock_a++;
                if (v >= 3 && v * 10 >= (int)seconds[(size_t)i] * 25) lock_b++;
                if (seconds[(size_t)i] == 0) lock_c++;
            }
            // Strong track evidence pins the label; the covisibility prior
            // (nearest camera -> 12-NN diffusion -> island cleanup) only smooths
            // the points whose evidence is thin. Both stay: tracks are the
            // evidence, the prior restores spatial continuity where it is weak.
            int64_t pinned_n = 0, moved_n = 0, moved_cross = 0;
            if (n_pts > 0 && votes.size() == (size_t)n_pts && !p.frame_centers.empty()) {
                std::vector<int32_t> pinned_lab((size_t)n_pts, -1);
                for (int64_t i = 0; i < n_pts; i++) {
                    const int v = votes[(size_t)i];
                    const int tot = totals[(size_t)i];
                    if (v >= 2 && (tot <= 0 || v * 5 >= tot * 3)) {
                        pinned_lab[(size_t)i] = sparse_lab[(size_t)i];
                        pinned_n++;
                    }
                }
                if (pinned_n > 0) {
                    std::vector<int64_t> all((size_t)n_pts);
                    for (int64_t i = 0; i < n_pts; i++) all[(size_t)i] = i;
                    std::vector<int32_t> refined =
                        own_points(ds, cov, p.frame_label, p.frame_centers, p.num_parts, all,
                                   tracked, &pinned_lab, cancel);
                    for (int64_t i = 0; i < n_pts; i++) {
                        if (refined[(size_t)i] == sparse_lab[(size_t)i]) continue;
                        moved_n++;
                        if (seconds[(size_t)i] > 0) moved_cross++;
                    }
                    sparse_lab.swap(refined);
                }
            }
            std::vector<float> sparse_dirs((size_t)n_pts * 3, 0.0f);
            if (cov.has_tracks() && cov.num_points() == n_pts) {
                for (int64_t i = 0; i < n_pts; i++) {
                    for (int64_t k = cov.begin(i); k < cov.end(i); k++) {
                        const float* c = &p.frame_centers[(size_t)cov.frame[(size_t)k] * 3];
                        float v[3] = {(float)(c[0] - ds.xyz[(size_t)i * 3]),
                                      (float)(c[1] - ds.xyz[(size_t)i * 3 + 1]),
                                      (float)(c[2] - ds.xyz[(size_t)i * 3 + 2])};
                        const float len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                        if (len > 1e-9f)
                            for (int r = 0; r < 3; r++) sparse_dirs[(size_t)i * 3 + r] += v[r] / len;
                    }
                }
            }
            const double spacing = opt.sparse_gap_factor > 0.0f
                                       ? dense_sparse_distance_median(ds, cloud, coverage.owner,
                                                                      cancel)
                                       : 0.0;
            const double gap = opt.sparse_gap_factor > 0.0f
                                   ? (double)opt.sparse_gap_factor * spacing
                                   : 0.0;
            GapStats gap_stats;
            auto field = build_mixed_field(ds, sparse_lab, sparse_dirs, cloud, coverage.owner, gap,
                                           opt.max_seeds, &coverage.weak, &gap_stats, cancel);
            if (!field) {
                if (log)
                    log("visibility: no seed point is visible from any camera, using sparse field");
            } else {
                // Agreement between the two seed sources where they meet: if
                // tracks and dense visibility disagree, merge will hand the
                // boundary splats to a part whose cameras did not train them.
                int64_t agree = 0, compared = 0;
                if (!cloud.xyz.empty()) {
                    const KdTree3 dense_tree(cloud.xyz.data(), cloud.size());
                    for (int64_t i = 0; i < n_pts; i++) {
                        const int32_t lab = sparse_lab[(size_t)i];
                        if (lab < 0) continue;
                        const float q[3] = {(float)ds.xyz[(size_t)i * 3],
                                            (float)ds.xyz[(size_t)i * 3 + 1],
                                            (float)ds.xyz[(size_t)i * 3 + 2]};
                        float d2 = 0;
                        int32_t hit = -1;
                        if (dense_tree.query(q, -1, 1, &d2, &hit) != 1 || hit < 0) continue;
                        const int32_t own_label = coverage.owner[(size_t)hit];
                        if (own_label < 0) continue;
                        compared++;
                        if (own_label == lab) agree++;
                    }
                }
                p.field = field;
                p.point_label = sparse_lab;
                p.dense_label = std::move(coverage.owner);
                p.dense_points = cloud.size();
                p.uncovered_points = coverage.uncovered;
                p.coverage_data_limited = coverage.data_limited;
                p.coverage_under_before = coverage.under_before;
                p.coverage_under_after = coverage.under_after;
                p.coverage_ring_added = coverage.ring_added;
                p.coverage_mean = coverage.mean;
                p.coverage_points = coverage.owned;
                p.sparse_seeds = (int64_t)std::count_if(
                    sparse_lab.begin(), sparse_lab.end(), [](int32_t v) { return v >= 0; });
                p.sparse_track_votes = voted;
                p.gap_seeds = gap_stats.seeds;
                p.gap_weak = gap_stats.weak;
                p.gap_agree = gap_stats.agree;
                p.gap_compared = gap_stats.compared;
                p.sparse_spacing = spacing;
                coverage_ring = std::move(coverage.ring);
                // Track-less points still need an owner: ask the field.
                parallel_for(n_pts, [&](int64_t i) {
                    if (p.point_label[(size_t)i] < 0)
                        p.point_label[(size_t)i] = p.field->label(&ds.xyz[(size_t)i * 3]);
                });
                visibility_used = true;
                if (log) {
                    char buf[256];
                    std::snprintf(buf, sizeof buf,
                                  "visibility seeds: %lld sparse points (%lld by tracks), %lld "
                                  "dense gap points (dense-to-sparse median %.3f, gap > %.3f)",
                                  (long long)p.sparse_seeds, (long long)voted,
                                  (long long)gap_stats.seeds, spacing, gap);
                    log(buf);
                    std::snprintf(buf, sizeof buf,
                                  "visibility votes: ratio <50/50-60/60-70/70-80/80-90/90-100%%: "
                                  "%lld/%lld/%lld/%lld/%lld/%lld",
                                  (long long)ratio_hist[0], (long long)ratio_hist[1],
                                  (long long)ratio_hist[2], (long long)ratio_hist[3],
                                  (long long)ratio_hist[4], (long long)ratio_hist[5]);
                    log(buf);
                    const double inv = n_pts > 0 ? 100.0 / (double)n_pts : 0.0;
                    std::snprintf(buf, sizeof buf,
                                  "visibility lock: 2 votes + 60%%: %lld (%.1f%%), 3 votes + 2.5x: "
                                  "%lld (%.1f%%), no cross-part vote: %lld (%.1f%%)",
                                  (long long)lock_a, (double)lock_a * inv, (long long)lock_b,
                                  (double)lock_b * inv, (long long)lock_c, (double)lock_c * inv);
                    log(buf);
                    std::snprintf(buf, sizeof buf,
                                  "visibility prior: %lld pinned by strong tracks, %lld relabelled "
                                  "(%lld cross-part, %.1f%%)",
                                  (long long)pinned_n, (long long)moved_n, (long long)moved_cross,
                                  moved_n ? 100.0 * (double)moved_cross / (double)moved_n : 0.0);
                    log(buf);
                    std::snprintf(buf, sizeof buf,
                                  "visibility gap quality: %lld weak (%.1f%%), nearest sparse label "
                                  "agrees on %lld of %lld (%.1f%%)",
                                  (long long)gap_stats.weak,
                                  gap_stats.seeds
                                      ? 100.0 * (double)gap_stats.weak / (double)gap_stats.seeds
                                      : 0.0,
                                  (long long)gap_stats.agree, (long long)gap_stats.compared,
                                  gap_stats.compared
                                      ? 100.0 * (double)gap_stats.agree / (double)gap_stats.compared
                                      : 0.0);
                    log(buf);
                    std::snprintf(buf, sizeof buf,
                                  "visibility seeds: tracks and dense visibility agree on %lld of "
                                  "%lld sparse points (%.1f%%)",
                                  (long long)agree, (long long)compared,
                                  compared ? 100.0 * (double)agree / (double)compared : 0.0);
                    log(buf);
                }
            }
        }
    }

    // ---- point ownership, and the field that carries it into space ----
    // The visibility pass already labelled the sparse points from the dense
    // field; the legacy paths below would overwrite that.
    if (!visibility_used) {
        if (opt.method == PartitionMethod::Voronoi) {
            parallel_for(n_pts, [&](int64_t i) {
                p.point_label[(size_t)i] = p.field->label(&ds.xyz[(size_t)i * 3]);
            });
        } else {
            if (!graph_cut)
                own = own_points(ds, cov, p.frame_label, p.frame_centers, p.num_parts, pick,
                                 tracked, nullptr, cancel);
            std::vector<float> xyz, dirs;
            std::vector<int32_t> lab;
            for (size_t j = 0; j < pick.size(); j++) {
                if (own[j] < 0) continue;
                const int64_t i = pick[j];
                const double* q = &ds.xyz[(size_t)i * 3];
                float d[3] = {0, 0, 0};
                if (tracked) {
                    for (int64_t k = cov.begin(i); k < cov.end(i); k++) {
                        const float* c = &p.frame_centers[(size_t)cov.frame[(size_t)k] * 3];
                        float v[3] = {(float)(c[0] - q[0]), (float)(c[1] - q[1]),
                                      (float)(c[2] - q[2])};
                        const float len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                        if (len > 1e-9f)
                            for (int r = 0; r < 3; r++) d[r] += v[r] / len;
                    }
                }
                for (int r = 0; r < 3; r++) xyz.push_back((float)q[r]);
                dirs.insert(dirs.end(), d, d + 3);
                lab.push_back(own[j]);
                p.point_label[(size_t)i] = own[j];
            }
            if (lab.empty())
                for (int64_t i = 0; i < n_cam; i++) {
                    for (int r = 0; r < 3; r++) xyz.push_back(p.frame_centers[(size_t)i * 3 + r]);
                    dirs.insert(dirs.end(), {0.f, 0.f, 0.f});
                    lab.push_back(p.frame_label[(size_t)i]);
                }
            p.field = std::make_shared<LabelField>(
                LabelField::build(xyz.data(), lab.data(), dirs.data(), (int64_t)lab.size()));
            parallel_for(n_pts, [&](int64_t i) {
                if (p.point_label[(size_t)i] < 0)
                    p.point_label[(size_t)i] = p.field->label(&ds.xyz[(size_t)i * 3]);
            });
        }
    }
    stop_if(cancel);

    for (int64_t i = 0; i < n_pts; i++)
        if (p.point_label[(size_t)i] < 0 || p.point_label[(size_t)i] >= p.num_parts)
            throw std::runtime_error("partition: cannot assign sparse point " + std::to_string(i));

    // ---- rings: outside cameras that see enough of a part ----
    p.ring.assign((size_t)p.num_parts, {});
    if (cov.has_tracks() && cov.num_points() == n_pts) {
        std::vector<std::vector<int64_t>> seen_per_part(
            (size_t)n_cam, std::vector<int64_t>((size_t)p.num_parts, 0));
        std::vector<int64_t> seen_total((size_t)n_cam, 0);
        for (int64_t i = 0; i < n_pts; i++) {
            const int32_t owner = p.point_label[(size_t)i];
            for (int64_t k = cov.begin(i); k < cov.end(i); k++) {
                const int32_t f = cov.frame[(size_t)k];
                seen_per_part[(size_t)f][(size_t)owner]++;
                seen_total[(size_t)f]++;
            }
        }
        const std::vector<uint8_t> links =
            camera_part_links(cov, p.frame_label, p.num_parts, n_cam);
        for (int64_t c = 0; c < n_cam; c++) {
            if (seen_total[(size_t)c] == 0) continue;
            for (int k = 0; k < p.num_parts; k++) {
                if (k == p.frame_label[(size_t)c]) continue;
                if (!links.empty() && !links[(size_t)(c * p.num_parts + k)]) continue;
                const int64_t n = seen_per_part[(size_t)c][(size_t)k];
                if (n >= opt.ring_min_points &&
                    (double)n >= opt.ring_fraction * (double)seen_total[(size_t)c])
                    p.ring[(size_t)k].push_back((int32_t)c);
            }
        }
    } else {
        const part::graph::WeightedGraph& g = cov.cameras;
        for (uint32_t c = 0; c < g.n(); c++) {
            std::vector<double> into((size_t)p.num_parts, 0.0);
            double total = 0;
            for (uint32_t k = g.offs[c]; k < g.offs[c + 1]; k++) {
                into[(size_t)p.frame_label[g.adj[k]]] += g.w[k];
                total += g.w[k];
            }
            for (int k = 0; k < p.num_parts; k++)
                if (k != p.frame_label[c] && total > 0 && into[(size_t)k] >= opt.ring_fraction * total)
                    p.ring[(size_t)k].push_back((int32_t)c);
        }
    }

    // Cameras the visibility pass borrowed so every owned dense point keeps a
    // minimum number of views; they count like any other ring camera.
    if (visibility_used) {
        for (int k = 0; k < p.num_parts && k < (int)coverage_ring.size(); k++) {
            for (int32_t c : coverage_ring[(size_t)k]) {
                if (p.frame_label[(size_t)c] == k) continue;
                if (std::find(p.ring[(size_t)k].begin(), p.ring[(size_t)k].end(), c) !=
                    p.ring[(size_t)k].end())
                    continue;
                p.ring[(size_t)k].push_back(c);
            }
        }
    }

    // ---- what each part seeds from ----
    p.part_points.assign((size_t)p.num_parts, {});
    {
        std::vector<std::vector<uint8_t>> in_part((size_t)p.num_parts,
                                                  std::vector<uint8_t>((size_t)n_cam, 0));
        for (int k = 0; k < p.num_parts; k++)
            for (int32_t f : p.frames_of(k)) in_part[(size_t)k][(size_t)f] = 1;
        for (int k = 0; k < p.num_parts; k++) {
            stop_if(cancel);
            std::vector<uint8_t> take((size_t)n_pts, 0);
            const uint32_t keep =
                (uint32_t)(std::clamp(opt.outside_seed_fraction, 0.0f, 1.0f) * 65536.0f);
            for (int64_t i = 0; i < n_pts; i++) {
                if (p.point_label[(size_t)i] == k) { take[(size_t)i] = 1; continue; }
                if (!tracked || ((uint32_t)((uint64_t)i * 2654435761u) >> 16) >= keep) continue;
                for (int64_t t = cov.begin(i); t < cov.end(i); t++)
                    if (in_part[(size_t)k][(size_t)cov.frame[(size_t)t]]) { take[(size_t)i] = 1; break; }
            }
            for (int64_t i = 0; i < n_pts; i++)
                if (take[(size_t)i]) p.part_points[(size_t)k].push_back(i);
        }
    }

    // ---- how much of what a part's cameras see is the part's own ----
    p.view_share.assign((size_t)p.num_parts, 0.0f);
    if (tracked) {
        std::vector<int64_t> seen((size_t)n_cam, 0), mine((size_t)n_cam * p.num_parts, 0);
        for (int64_t i = 0; i < n_pts; i++)
            for (int64_t k = cov.begin(i); k < cov.end(i); k++) {
                seen[(size_t)cov.frame[(size_t)k]]++;
                mine[(size_t)cov.frame[(size_t)k] * p.num_parts + p.point_label[(size_t)i]]++;
            }
        for (int k = 0; k < p.num_parts; k++) {
            const std::vector<int32_t> f = p.frames_of(k);
            double sum = 0;
            for (int32_t c : f)
                if (seen[(size_t)c] > 0)
                    sum += (double)mine[(size_t)c * p.num_parts + k] / (double)seen[(size_t)c];
            p.view_share[(size_t)k] = f.empty() ? 0.0f : (float)(sum / (double)f.size());
        }
    }

    if (log) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "partition: %d parts from %lld cameras (%s), cut %.1f%%",
                      p.num_parts, (long long)n_cam, covisibility_source_name(p.source),
                      100.0 * p.cut_fraction);
        log(buf);
        for (int k = 0; k < p.num_parts; k++) {
            std::snprintf(buf, sizeof buf,
                          "  part %d: core %lld, ring %lld, points %lld, own share of view %.0f%%%s",
                          k, (long long)p.core_count(k), (long long)p.ring[(size_t)k].size(),
                          (long long)p.part_points[(size_t)k].size(), 100.0 * p.view_share[(size_t)k],
                          p.core_pieces[(size_t)k] > 1 ? " (not one piece)" : "");
            log(buf);
        }
    }
    return p;
}

// ===========================================================================
// Files (format identical to spirula's write_partition/read_partition)
// ===========================================================================

namespace {
constexpr char kBinMagic[4] = {'S', 'S', 'P', 'T'};

Json make_options_json(const PartitionOptions& o) {
    Json j;
    j.type = Json::Type::Object;
    auto add = [&](const std::string& k, Json v) { j.obj.emplace_back(k, std::move(v)); };
    auto num = [](double d) { Json v; v.type = Json::Type::Number; v.number = d; return v; };
    auto str = [](const std::string& s) { Json v; v.type = Json::Type::String; v.str = s; return v; };
    add("method", str(partition_method_name(o.method)));
    add("parts", num(o.parts));
    add("max_images", num(o.max_images));
    add("min_images", num(o.min_images));
    add("ring_fraction", num(o.ring_fraction));
    add("ring_min_points", num(o.ring_min_points));
    add("outside_seed_fraction", num(o.outside_seed_fraction));
    add("outside_near_fraction", num(o.outside_near_fraction));
    add("outside_far_fraction", num(o.outside_far_fraction));
    add("max_seeds", num(o.max_seeds));
    add("source", str(covisibility_source_name(o.source)));
    add("max_projected_points", num(o.max_projected_points));
    add("projection_depth_slack", num(o.projection_depth_slack));
    add("proximity_neighbours", num(o.proximity_neighbours));
    add("visibility_min_coverage", num(o.visibility_min_coverage));
    add("coverage_ring_fraction", num(o.coverage_ring_fraction));
    add("sparse_gap_factor", num(o.sparse_gap_factor));
    return j;
}
}  // namespace

void write_partition(const ScenePartition& p, const std::string& json_path,
                     const std::string& dataset) {
    const fs::path jp = u8p(json_path);
    const std::string bin_name = u8s(jp.stem()) + ".bin";
    std::error_code ec;
    if (!jp.parent_path().empty()) fs::create_directories(jp.parent_path(), ec);

    std::string bin;
    bin.append(kBinMagic, 4);
    put(bin, (uint32_t)2);
    if (p.field) p.field->write(bin);
    else LabelField().write(bin);
    put(bin, (uint64_t)p.frame_centers.size() / 3);
    bin.append(reinterpret_cast<const char*>(p.frame_centers.data()),
               p.frame_centers.size() * sizeof(float));
    put(bin, (uint64_t)p.point_label.size());
    for (int32_t l : p.point_label) put(bin, (uint8_t)(l < 0 ? LabelField::kNone : l));
    put(bin, (uint32_t)p.num_parts);
    for (int k = 0; k < p.num_parts; k++) {
        put(bin, (uint64_t)p.part_points[(size_t)k].size());
        for (int64_t i : p.part_points[(size_t)k]) put(bin, (uint32_t)i);
    }
    write_file(u8s(jp.parent_path() / bin_name), bin);

    Json root;
    root.type = Json::Type::Object;
    auto add = [&](const std::string& k, Json v) { root.obj.emplace_back(k, std::move(v)); };
    auto str = [](const std::string& s) { Json v; v.type = Json::Type::String; v.str = s; return v; };
    auto num = [](double d) { Json v; v.type = Json::Type::Number; v.number = d; return v; };
    add("format", str("spirula-scene-partition"));
    add("version", num(1));
    add("dataset", str(dataset));
    add("source", str(covisibility_source_name(p.source)));
    add("options", make_options_json(p.options));
    add("num_parts", num(p.num_parts));
    add("num_frames", num((double)p.frame_names.size()));
    add("num_points", num((double)p.point_label.size()));
    add("cut_fraction", num(p.cut_fraction));
    add("binary", str(bin_name));

    Json names;
    names.type = Json::Type::Array;
    for (const std::string& s : p.frame_names) names.arr.push_back(str(s));
    add("frame_names", std::move(names));

    Json parts_labels;
    parts_labels.type = Json::Type::Array;
    for (int32_t l : p.frame_label) parts_labels.arr.push_back(num(l));
    add("frame_parts", std::move(parts_labels));

    Json parts;
    parts.type = Json::Type::Array;
    for (int k = 0; k < p.num_parts; k++) {
        Json part;
        part.type = Json::Type::Object;
        part.obj.emplace_back("core", num((double)p.core_count(k)));
        part.obj.emplace_back("points", num((double)p.part_points[(size_t)k].size()));
        Json ring;
        ring.type = Json::Type::Array;
        for (int32_t f : p.ring[(size_t)k]) ring.arr.push_back(num(f));
        part.obj.emplace_back("ring", std::move(ring));
        parts.arr.push_back(std::move(part));
    }
    add("parts", std::move(parts));

    if (p.dense_points > 0) {
        add("dense_points", num((double)p.dense_points));
        add("dense_uncovered", num((double)p.uncovered_points));
        add("coverage_data_limited", num((double)p.coverage_data_limited));
        add("sparse_seeds", num((double)p.sparse_seeds));
        add("sparse_track_votes", num((double)p.sparse_track_votes));
        add("gap_seeds", num((double)p.gap_seeds));
        add("gap_weak", num((double)p.gap_weak));
        add("gap_agree", num((double)p.gap_agree));
        add("gap_compared", num((double)p.gap_compared));
        add("gap_scale", num(p.sparse_spacing));
        Json coverage;
        coverage.type = Json::Type::Array;
        for (size_t k = 0; k < p.coverage_mean.size(); k++) {
            Json part;
            part.type = Json::Type::Object;
            part.obj.emplace_back("mean_cameras", num(p.coverage_mean[k]));
            part.obj.emplace_back(
                "points", num((double)(k < p.coverage_points.size() ? p.coverage_points[k] : 0)));
            part.obj.emplace_back(
                "under_before",
                num((double)(k < p.coverage_under_before.size() ? p.coverage_under_before[k] : 0)));
            part.obj.emplace_back(
                "under_after",
                num((double)(k < p.coverage_under_after.size() ? p.coverage_under_after[k] : 0)));
            part.obj.emplace_back(
                "ring_added",
                num((double)(k < p.coverage_ring_added.size() ? p.coverage_ring_added[k] : 0)));
            coverage.arr.push_back(std::move(part));
        }
        add("coverage", std::move(coverage));
    }
    write_file(json_path, json_write(root));
}

ScenePartition read_partition(const std::string& json_path, std::string* dataset) {
    const Json root = json_parse(read_file(json_path));
    if (!root.is_object() || !root.find("format") ||
        root.find("format")->as_string() != "spirula-scene-partition")
        throw std::runtime_error(json_path + " is not a partition file");
    ScenePartition p;
    if (dataset) *dataset = root.get_string("dataset", "");
    if (const Json* s = root.find("source")) covisibility_source_from_name(s->as_string(), p.source);
    if (const Json* o = root.find("options"); o && o->is_object()) {
        p.options.parts = o->get_int("parts", 0);
        p.options.max_images = o->get_int("max_images", p.options.max_images);
        p.options.min_images = o->get_int("min_images", p.options.min_images);
        p.options.ring_fraction = (float)o->get_double("ring_fraction", p.options.ring_fraction);
        p.options.outside_seed_fraction =
            (float)o->get_double("outside_seed_fraction", p.options.outside_seed_fraction);
        p.options.outside_near_fraction =
            (float)o->get_double("outside_near_fraction", p.options.outside_near_fraction);
        p.options.outside_far_fraction =
            (float)o->get_double("outside_far_fraction", p.options.outside_far_fraction);
        if (const Json* m = o->find("method"))
            partition_method_from_name(m->as_string(), p.options.method);
        p.options.ring_min_points = o->get_int("ring_min_points", p.options.ring_min_points);
        p.options.max_seeds = o->get_int("max_seeds", p.options.max_seeds);
        if (const Json* s = o->find("source")) covisibility_source_from_name(s->as_string(), p.options.source);
        p.options.max_projected_points = o->get_int("max_projected_points", p.options.max_projected_points);
        p.options.projection_depth_slack =
            (float)o->get_double("projection_depth_slack", p.options.projection_depth_slack);
        p.options.proximity_neighbours = o->get_int("proximity_neighbours", p.options.proximity_neighbours);
        p.options.visibility_min_coverage =
            o->get_int("visibility_min_coverage", p.options.visibility_min_coverage);
        p.options.coverage_ring_fraction = (float)o->get_double(
            "coverage_ring_fraction", p.options.coverage_ring_fraction);
        p.options.sparse_gap_factor =
            (float)o->get_double("sparse_gap_factor", p.options.sparse_gap_factor);
    }
    p.num_parts = root.get_int("num_parts", 0);
    p.cut_fraction = root.get_double("cut_fraction", 0.0);
    if (const Json* a = root.find("frame_names"); a && a->is_array())
        for (const Json& v : a->arr) p.frame_names.push_back(v.as_string());
    if (const Json* a = root.find("frame_parts"); a && a->is_array())
        for (const Json& v : a->arr) p.frame_label.push_back((int32_t)v.as_int(-1));
    if (p.frame_label.size() != p.frame_names.size())
        throw std::runtime_error(json_path + ": frame_names and frame_parts differ in length");
    p.ring.assign((size_t)p.num_parts, {});
    if (const Json* a = root.find("parts"); a && a->is_array()) {
        if ((int)a->arr.size() != p.num_parts)
            throw std::runtime_error(json_path + ": parts[] does not match num_parts");
        for (size_t k = 0; k < a->arr.size(); k++)
            if (const Json* r = a->arr[k].find("ring"); r && r->is_array())
                for (const Json& v : r->arr) p.ring[k].push_back((int32_t)v.as_int(-1));
    }

    const std::string bin_name = root.find("binary") ? root.find("binary")->as_string()
                                                     : u8s(u8p(json_path).stem()) + ".bin";
    const std::string bin = read_file(u8s(u8p(json_path).parent_path() / u8p(bin_name)));
    if (bin.size() < 8 || std::memcmp(bin.data(), kBinMagic, 4) != 0)
        throw std::runtime_error(bin_name + " is not a partition table");
    Reader r(bin.data() + 4, bin.size() - 4);
    uint32_t version = 0;
    if (!r.get(version) || version != 2)
        throw std::runtime_error(bin_name + ": unsupported version; compute the partition again");
    size_t used = 0;
    p.field = std::make_shared<LabelField>();
    // The field follows the magic (4) and version (4).
    if (!LabelField::read(bin.data() + 8, bin.size() - 8, used, *p.field))
        throw std::runtime_error(bin_name + ": bad label field");
    r = Reader(bin.data() + 8 + used, bin.size() - 8 - used);
    uint64_t n_centers = 0;
    if (!r.get(n_centers) || r.left() < n_centers * 12)
        throw std::runtime_error(bin_name + ": truncated camera centres");
    p.frame_centers.resize((size_t)n_centers * 3);
    std::memcpy(p.frame_centers.data(), bin.data() + 8 + used + r.at(), (size_t)n_centers * 12);
    r.skip((size_t)n_centers * 12);
    uint64_t n_pts = 0;
    if (!r.get(n_pts) || r.left() < n_pts)
        throw std::runtime_error(bin_name + ": truncated point labels");
    p.point_label.resize((size_t)n_pts);
    for (uint64_t i = 0; i < n_pts; i++) {
        const uint8_t l = (uint8_t)bin[8 + used + r.at() + i];
        p.point_label[(size_t)i] = l == LabelField::kNone ? -1 : l;
    }
    r.skip((size_t)n_pts);
    uint32_t n_parts = 0;
    if (!r.get(n_parts) || (int)n_parts != p.num_parts)
        throw std::runtime_error(bin_name + ": part count differs from the json");
    p.part_points.assign((size_t)n_parts, {});
    for (uint32_t k = 0; k < n_parts; k++) {
        uint64_t n = 0;
        if (!r.get(n) || r.left() < n * 4)
            throw std::runtime_error(bin_name + ": truncated part points");
        p.part_points[k].resize((size_t)n);
        for (uint64_t i = 0; i < n; i++) {
            uint32_t v;
            std::memcpy(&v, bin.data() + 8 + used + r.at() + i * 4, 4);
            p.part_points[k][(size_t)i] = v;
        }
        r.skip((size_t)n * 4);
    }
    return p;
}

}  // namespace part
