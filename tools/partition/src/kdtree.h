#pragma once

// Exact k-nearest neighbours over 3D points, copied in behaviour from
// spirula-studio's data/Knn.h (implicit median-split kd-tree, self excluded by
// index). Only the query interface this tool needs is kept.

#include <algorithm>
#include <cstdint>
#include <vector>

namespace part {

class KdTree3 {
public:
    KdTree3(const float* pts, int64_t n) : _pts(pts), _n(n) {
        _idx.resize((size_t)n);
        for (int64_t i = 0; i < n; i++) _idx[(size_t)i] = (int32_t)i;
        _axis.assign((size_t)n, 0);
        build(0, n);
    }

    // Squared distances to the (up to) k nearest neighbours of q, excluding
    // index `self` (-1 to disable), ascending into d2_out, indices into idx_out.
    int query(const float q[3], int32_t self, int k, float* d2_out,
              int32_t* idx_out = nullptr) const {
        KBest best{d2_out, idx_out, k, 0};
        search(0, _n, q, self, best);
        return best.count;
    }

private:
    const float* _pts;
    int64_t _n;
    std::vector<int32_t> _idx;
    std::vector<uint8_t> _axis;

    const float* pt(int64_t node) const { return _pts + (int64_t)_idx[(size_t)node] * 3; }

    void build(int64_t lo, int64_t hi) {
        if (hi - lo <= 1) return;
        float bmin[3] = {1e30f, 1e30f, 1e30f};
        float bmax[3] = {-1e30f, -1e30f, -1e30f};
        for (int64_t i = lo; i < hi; i++) {
            const float* p = pt(i);
            for (int d = 0; d < 3; d++) {
                bmin[d] = std::min(bmin[d], p[d]);
                bmax[d] = std::max(bmax[d], p[d]);
            }
        }
        int ax = 0;
        for (int d = 1; d < 3; d++)
            if (bmax[d] - bmin[d] > bmax[ax] - bmin[ax]) ax = d;
        const int64_t mid = lo + (hi - lo) / 2;
        std::nth_element(_idx.begin() + (std::ptrdiff_t)lo, _idx.begin() + (std::ptrdiff_t)mid,
                         _idx.begin() + (std::ptrdiff_t)hi,
                         [this, ax](int32_t a, int32_t b) {
                             return _pts[(int64_t)a * 3 + ax] < _pts[(int64_t)b * 3 + ax];
                         });
        _axis[(size_t)mid] = (uint8_t)ax;
        build(lo, mid);
        build(mid + 1, hi);
    }

    struct KBest {
        float* d2;
        int32_t* idx;
        int k, count;
        float worst() const { return count < k ? 1e30f : d2[k - 1]; }
        void push(float v, int32_t id) {
            int i = count < k ? count++ : k - 1;
            while (i > 0 && v < d2[i - 1]) {
                d2[i] = d2[i - 1];
                if (idx) idx[i] = idx[i - 1];
                i--;
            }
            d2[i] = v;
            if (idx) idx[i] = id;
        }
    };

    void search(int64_t lo, int64_t hi, const float q[3], int32_t self, KBest& best) const {
        if (hi <= lo) return;
        const int64_t mid = lo + (hi - lo) / 2;
        const float* p = pt(mid);
        if (_idx[(size_t)mid] != self) {
            const float dx = q[0] - p[0], dy = q[1] - p[1], dz = q[2] - p[2];
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best.worst()) best.push(d2, _idx[(size_t)mid]);
        }
        if (hi - lo == 1) return;
        const int ax = _axis[(size_t)mid];
        const float delta = q[ax] - p[ax];
        const int64_t nlo[2] = {lo, mid + 1}, nhi[2] = {mid, hi};
        const int side = delta < 0.f ? 0 : 1;
        search(nlo[side], nhi[side], q, self, best);
        if (delta * delta < best.worst()) search(nlo[1 - side], nhi[1 - side], q, self, best);
    }
};

}  // namespace part
