#include "hypercube.hpp"
#include <random>
#include <cmath>
#include <algorithm>
#include <utility>

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

Hypercube::Hypercube(int dim, int k_bits, float w, int M, int probes, unsigned int seed)
    : dim_(dim), k_(k_bits), w_(w), M_(M), probes_(probes) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> unif(0.0f, w_);
    std::uniform_int_distribution<uint64_t> sdist;

    v_.resize(k_, std::vector<float>(dim_));
    t_.resize(k_);
    f_seeds_.resize(k_);

    for (int i = 0; i < k_; ++i) {
        for (int d = 0; d < dim_; ++d) {
            v_[i][d] = norm(rng);
        }
        t_[i] = unif(rng);
        f_seeds_[i] = sdist(rng);
    }
}

uint64_t Hypercube::computeVertex(const std::vector<float>& vec) const {
    uint64_t vertex = 0;
    for (int i = 0; i < k_; ++i) {
        double dot = 0.0;
        const auto& vi = v_[i];
        for (int d = 0; d < dim_; ++d) {
            dot += static_cast<double>(vec[d]) * static_cast<double>(vi[d]);
        }
        int64_t h = static_cast<int64_t>(std::floor((dot + static_cast<double>(t_[i])) / static_cast<double>(w_)));
        uint64_t bit = splitmix64(static_cast<uint64_t>(h) ^ f_seeds_[i]) & 1ULL;
        vertex |= (bit << i);
    }
    return vertex;
}

// Παραγωγή έως probes_ κορυφών κατά αυστηρά αύξουσα απόσταση Hamming (0, 1, 2, ...)
void Hypercube::generateProbes(uint64_t base_vertex, std::vector<uint64_t>& out_vertices) const {
    out_vertices.clear();
    if (probes_ <= 0) return;
    out_vertices.reserve(static_cast<size_t>(probes_));
    out_vertices.push_back(base_vertex); // Hamming distance 0

    for (int h = 1; h <= k_ && static_cast<int>(out_vertices.size()) < probes_; ++h) {
        std::vector<int> comb(h);
        for (int i = 0; i < h; ++i) comb[i] = i;

        while (static_cast<int>(out_vertices.size()) < probes_) {
            uint64_t mask = 0;
            for (int bit_pos : comb) mask |= (1ULL << bit_pos);
            out_vertices.push_back(base_vertex ^ mask);

            // Επόμενος συνδυασμός h bits από k_
            int pos = h - 1;
            while (pos >= 0 && comb[pos] == k_ - h + pos) --pos;
            if (pos < 0) break;
            comb[pos]++;
            for (int j = pos + 1; j < h; ++j) comb[j] = comb[j - 1] + 1;
        }
    }
}

void Hypercube::build(const std::vector<DatabaseImage>& database) {
    buckets_.clear();
    for (size_t idx = 0; idx < database.size(); ++idx) {
        uint64_t vtx = computeVertex(database[idx].feature_vector);
        buckets_[vtx].push_back(idx);
    }
}

std::vector<std::string> Hypercube::search(
    const std::vector<float>& query,
    const std::vector<DatabaseImage>& database,
    int top_k
) const {
    if (top_k <= 0 || database.empty() || M_ <= 0 || probes_ <= 0) return {};

    uint64_t base_vtx = computeVertex(query);
    std::vector<uint64_t> probe_list;
    generateProbes(base_vtx, probe_list);

    std::vector<std::pair<float, std::string>> scored;
    scored.reserve(static_cast<size_t>(M_));
    int checked = 0;

    for (uint64_t vtx : probe_list) {
        if (checked >= M_) break;
        auto it = buckets_.find(vtx);
        if (it == buckets_.end()) continue;

        for (size_t idx : it->second) {
            scored.emplace_back(l2DistanceSq(query, database[idx].feature_vector), database[idx].id);
            checked++;
            if (checked >= M_) break;
        }
    }

    auto cmp = [](const std::pair<float, std::string>& a, const std::pair<float, std::string>& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    };

    size_t k = std::min<size_t>(static_cast<size_t>(top_k), scored.size());
    if (k < scored.size()) {
        std::partial_sort(scored.begin(), scored.begin() + k, scored.end(), cmp);
    } else {
        std::sort(scored.begin(), scored.end(), cmp);
    }

    std::vector<std::string> res;
    res.reserve(k);
    for (size_t i = 0; i < k; ++i) {
        res.push_back(scored[i].second);
    }
    return res;
}