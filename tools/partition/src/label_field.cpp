#include "label_field.h"

namespace part {

namespace {

uint32_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float float_of(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float aabb_d2(const float p[3], const float* lo, const float* hi) {
    float d2 = 0;
    for (int k = 0; k < 3; k++) {
        const float d = std::max(std::max(lo[k] - p[k], p[k] - hi[k]), 0.0f);
        d2 += d * d;
    }
    return d2;
}

}  // namespace

uint32_t LabelField::oct_encode(const float dir[3]) {
    const float l1 = std::fabs(dir[0]) + std::fabs(dir[1]) + std::fabs(dir[2]);
    if (!(l1 > 1e-12f)) return kOmni;
    float u = dir[0] / l1, v = dir[1] / l1;
    if (dir[2] < 0) {
        const float ou = u, ov = v;
        u = (1.0f - std::fabs(ov)) * (ou >= 0 ? 1.0f : -1.0f);
        v = (1.0f - std::fabs(ou)) * (ov >= 0 ? 1.0f : -1.0f);
    }
    const uint32_t a = (uint32_t)std::lround((u * 0.5f + 0.5f) * 4095.0f);
    const uint32_t b = (uint32_t)std::lround((v * 0.5f + 0.5f) * 4095.0f);
    const uint32_t bits = (std::min(a, 4095u)) | (std::min(b, 4095u) << 12);
    return bits == kOmni ? bits - 1 : bits;
}

void LabelField::oct_decode(uint32_t bits, float out[3]) {
    const float u = (float)(bits & 0xFFFu) / 4095.0f * 2.0f - 1.0f;
    const float v = (float)((bits >> 12) & 0xFFFu) / 4095.0f * 2.0f - 1.0f;
    float n[3] = {u, v, 1.0f - std::fabs(u) - std::fabs(v)};
    const float t = std::max(-n[2], 0.0f);
    n[0] += n[0] >= 0.0f ? -t : t;
    n[1] += n[1] >= 0.0f ? -t : t;
    const float len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    for (int k = 0; k < 3; k++) out[k] = n[k] / (len > 0 ? len : 1.0f);
}

uint32_t LabelField::pack(int label, const float dir[3]) {
    const uint32_t dir_bits = dir ? oct_encode(dir) : kOmni;
    return ((uint32_t)std::clamp(label, 0, 255)) | (dir_bits << 8);
}

LabelField LabelField::build(const float* xyz, const int32_t* labels, const float* dirs,
                             int64_t n, int leaf_size, bool euclidean) {
    LabelField f;
    f.euclidean = euclidean;
    std::vector<int64_t> keep;
    for (int64_t i = 0; i < n; i++)
        if (labels[i] >= 0 && labels[i] < kNone && std::isfinite(xyz[i * 3]) &&
            std::isfinite(xyz[i * 3 + 1]) && std::isfinite(xyz[i * 3 + 2]))
            keep.push_back(i);
    if (keep.empty()) return f;
    leaf_size = std::max(1, leaf_size);

    struct Todo { size_t node, lo, hi; };
    std::vector<int64_t> order = keep;
    std::vector<float> nodes;
    auto box_of = [&](size_t lo, size_t hi, float out[6]) {
        out[0] = out[1] = out[2] = 3e38f;
        out[3] = out[4] = out[5] = -3e38f;
        for (size_t i = lo; i < hi; i++)
            for (int k = 0; k < 3; k++) {
                const float v = xyz[order[i] * 3 + k];
                out[k] = std::min(out[k], v);
                out[3 + k] = std::max(out[3 + k], v);
            }
    };
    nodes.resize(8, 0.0f);
    std::vector<Todo> todo = {{0, 0, order.size()}};
    while (!todo.empty()) {
        const Todo t = todo.back();
        todo.pop_back();
        float box[6];
        box_of(t.lo, t.hi, box);
        float* nd = &nodes[t.node * 8];
        for (int k = 0; k < 3; k++) { nd[k] = box[k]; nd[4 + k] = box[3 + k]; }
        if (t.hi - t.lo <= (size_t)leaf_size) {
            nd[3] = float_of((uint32_t)t.lo);
            nd[7] = float_of((uint32_t)(t.hi - t.lo));
            continue;
        }
        int axis = 0;
        for (int k = 1; k < 3; k++)
            if (box[3 + k] - box[k] > box[3 + axis] - box[axis]) axis = k;
        const size_t mid = (t.lo + t.hi) / 2;
        std::nth_element(order.begin() + (std::ptrdiff_t)t.lo, order.begin() + (std::ptrdiff_t)mid,
                         order.begin() + (std::ptrdiff_t)t.hi,
                         [&](int64_t a, int64_t b) { return xyz[a * 3 + axis] < xyz[b * 3 + axis]; });
        const size_t left = nodes.size() / 8;
        nodes.resize(nodes.size() + 16, 0.0f);
        nd = &nodes[t.node * 8];
        nd[3] = float_of((uint32_t)left);
        nd[7] = float_of(0u);
        todo.push_back({left + 1, mid, t.hi});
        todo.push_back({left, t.lo, mid});
    }
    f.nodes.swap(nodes);
    f.seeds.resize(order.size() * 4);
    for (size_t i = 0; i < order.size(); i++) {
        const int64_t src = order[i];
        for (int k = 0; k < 3; k++) f.seeds[i * 4 + k] = xyz[src * 3 + k];
        const float* d = dirs ? &dirs[src * 3] : nullptr;
        const bool omni = !d || (d[0] == 0 && d[1] == 0 && d[2] == 0) || !std::isfinite(d[0]);
        f.seeds[i * 4 + 3] = float_of(pack(labels[src], omni ? nullptr : d));
    }
    return f;
}

int64_t LabelField::query(const double pd[3], const double* nd, bool index) const {
    if (nodes.empty()) return index ? -1 : kNone;
    const bool metric_euclidean = euclidean || index;
    const float p[3] = {(float)pd[0], (float)pd[1], (float)pd[2]};
    float nq[3] = {0, 0, 0};
    const bool has_n = nd != nullptr && !metric_euclidean;
    if (has_n)
        for (int k = 0; k < 3; k++) nq[k] = (float)nd[k];
    uint32_t stack[48];
    uint32_t sp = 0;
    stack[sp++] = 0;
    float best = 3.0e38f;
    int64_t label = index ? -1 : kNone;
    while (sp > 0) {
        const uint32_t node = stack[--sp];
        const float* n0 = &nodes[node * 8];
        if (aabb_d2(p, n0, n0 + 4) >= best) continue;
        const uint32_t first = bits_of(n0[3]);
        const uint32_t count = bits_of(n0[7]);
        if (count > 0) {
            for (uint32_t i = first; i < first + count; i++) {
                const float* s = &seeds[(size_t)i * 4];
                const float d[3] = {p[0] - s[0], p[1] - s[1], p[2] - s[2]};
                float e2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                const uint32_t packed = bits_of(s[3]);
                const uint32_t dir_bits = packed >> 8;
                float dir[3];
                if (dir_bits != kOmni && !metric_euclidean) {
                    oct_decode(dir_bits, dir);
                    const float behind = std::max(0.0f, -(d[0] * dir[0] + d[1] * dir[1] + d[2] * dir[2]));
                    e2 += (kBehindWeight * behind) * (kBehindWeight * behind);
                } else {
                    const float inv = 1.0f / std::sqrt(std::max(e2, 1e-30f));
                    for (int k = 0; k < 3; k++) dir[k] = -d[k] * inv;
                }
                if (has_n) {
                    const float a = nq[0] * dir[0] + nq[1] * dir[1] + nq[2] * dir[2];
                    if (a < kOrientCutoff) continue;
                    e2 *= 1.0f + kOrientPenalty * std::max(0.0f, -a);
                }
                if (e2 < best) {
                    best = e2;
                    label = index ? (int64_t)i : (int64_t)(packed & 0xFFu);
                }
            }
        } else {
            const float dl = aabb_d2(p, &nodes[first * 8], &nodes[first * 8 + 4]);
            const float dr = aabb_d2(p, &nodes[(first + 1) * 8], &nodes[(first + 1) * 8 + 4]);
            const uint32_t near_ = dl <= dr ? first : first + 1;
            const uint32_t far_ = dl <= dr ? first + 1 : first;
            if (sp + 2 <= 48) {
                stack[sp++] = far_;
                stack[sp++] = near_;
            }
        }
    }
    return label;
}

int LabelField::label(const double p[3], const double* n) const {
    return (int)query(p, n, false);
}

int64_t LabelField::nearest_seed(const double p[3]) const {
    return query(p, nullptr, true);
}

void LabelField::labels_of(const float* xyz, int64_t n, int32_t* out) const {
    parallel_for(n, [&](int64_t i) {
        const double p[3] = {xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2]};
        out[i] = (int32_t)label(p);
    });
}

void LabelField::write(std::string& out) const {
    out.append("SSLF", 4);
    put(out, (uint32_t)(euclidean ? 2 : 1));
    put(out, (uint64_t)num_seeds());
    put(out, (uint64_t)num_nodes());
    out.append(reinterpret_cast<const char*>(seeds.data()), seeds.size() * sizeof(float));
    out.append(reinterpret_cast<const char*>(nodes.data()), nodes.size() * sizeof(float));
}

bool LabelField::read(const char* data, size_t size, size_t& consumed, LabelField& out) {
    if (size < 4 || std::memcmp(data, "SSLF", 4) != 0) return false;
    Reader r(data + 4, size - 4);
    uint32_t version = 0;
    uint64_t ns = 0, nn = 0;
    if (!r.get(version) || (version != 1 && version != 2)) return false;
    out.euclidean = version == 2;
    if (!r.get(ns) || !r.get(nn)) return false;
    if (ns > r.left() / (4 * sizeof(float))) return false;
    const size_t seed_bytes = (size_t)ns * 4 * sizeof(float);
    if (nn > (r.left() - seed_bytes) / (8 * sizeof(float))) return false;
    out.seeds.resize((size_t)ns * 4);
    out.nodes.resize((size_t)nn * 8);
    if (!out.seeds.empty()) {
        std::memcpy(out.seeds.data(), data + 4 + r.at(), out.seeds.size() * sizeof(float));
        r.skip(out.seeds.size() * sizeof(float));
    }
    if (!out.nodes.empty()) {
        std::memcpy(out.nodes.data(), data + 4 + r.at(), out.nodes.size() * sizeof(float));
        r.skip(out.nodes.size() * sizeof(float));
    }
    consumed = 4 + r.at();
    return true;
}

}  // namespace part
