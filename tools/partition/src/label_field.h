#pragma once

// A partition of space by labelled seed points, a faithful port of
// spirula-studio's data/LabelField.{h,cpp}: nearest seed either Euclidean or
// aware of the direction a seed was seen from. The binary layout ("SSLF") is
// kept identical so a partition produced by spirula can be merged here.

#include "common.h"

#include <memory>

namespace part {

struct LabelField {
    static constexpr int kNone = 255;
    static constexpr uint32_t kOmni = 0xFFFFFFu;
    static constexpr float kBehindWeight = 8.0f;
    static constexpr float kOrientPenalty = 20.0f;
    static constexpr float kOrientCutoff = -0.5f;

    bool euclidean = false;
    // Seeds [n,4]: xyz, label | oct-encoded direction << 8 (stored as float bits).
    std::vector<float> seeds;
    // Nodes [m,8]: (lo, first) (hi, count); count 0 = inner node.
    std::vector<float> nodes;

    bool empty() const { return nodes.empty(); }
    int64_t num_seeds() const { return (int64_t)seeds.size() / 4; }
    int64_t num_nodes() const { return (int64_t)nodes.size() / 8; }

    static LabelField build(const float* xyz, const int32_t* labels, const float* dirs,
                            int64_t n, int leaf_size = 8, bool euclidean = false);

    int label(const double p[3], const double* n = nullptr) const;
    int64_t nearest_seed(const double p[3]) const;
    void labels_of(const float* xyz, int64_t n, int32_t* out) const;

    static uint32_t pack(int label, const float dir[3]);
    static uint32_t oct_encode(const float dir[3]);
    static void oct_decode(uint32_t bits, float out[3]);

    void write(std::string& out) const;
    static bool read(const char* data, size_t size, size_t& consumed, LabelField& out);

private:
    int64_t query(const double p[3], const double* n, bool index) const;
};

}  // namespace part
