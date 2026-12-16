#include "lsh.hpp"
#include <random>
#include <cmath>
#include <algorithm>
#include <utility>

LSH::LSH(int dim, int L, int k, float w, unsigned int seed)
    : dim_(dim), L_(L), k_(k), w_(w) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> unif(0.0f, w_);
    std::uniform_int_distribution<uint64_t> rdist(1ULL, (1ULL << 31) - 1);

    v_.resize(L_, std::vector<std::vector<float>>(k_, std::vector<float>(dim_)));
    t_.resize(L_, std::vector<float>(k_));
    r_.resize(L_, std::vector<uint64_t>(k_));
    tables_.resize(L_);

    for (int l = 0; l < L_; ++l) {
        for (int j = 0; j < k_; ++j) {
            for (int d = 0; d < dim_; ++d) {
                v_[l][j][d] = norm(rng);
            }
            t_[l][j] = unif(rng);
            r_[l][j] = rdist(rng);
        }
    }
}

uint64_t LSH::computeHash(const std::vector<float>& vec, int table_idx) const {
    uint64_t key = 1469598103934665603ULL;
    for (int j = 0; j < k_; ++j) {
        double dot = 0.0;
        const auto& vj = v_[table_idx][j];
        for (int d = 0; d < dim_; ++d) {
            dot += static_cast<double>(vec[d]) * static_cast<double>(vj[d]);
        }
        int64_t h = static_cast<int64_t>(std::floor((dot + static_cast<double>(t_[table_idx][j])) / static_cast<double>(w_)));
        uint64_t u = static_cast<uint64_t>(h) * r_[table_idx][j];
        key ^= u + 0x9e3779b97f4a7c15ULL + (key << 6) + (key >> 2);
    }
    return key;
}

void LSH::build(const std::vector<DatabaseImage>& database) {
    for (auto& tbl : tables_) tbl.clear();
    for (size_t idx = 0; idx < database.size(); ++idx) {
        for (int l = 0; l < L_; ++l) {
            uint64_t key = computeHash(database[idx].feature_vector, l);
            tables_[l][key].push_back(idx);
        }
    }
}

std::vector<std::string> LSH::search(
    const std::vector<float>& query,
    const std::vector<DatabaseImage>& database,
    int top_k
) const {
    if (top_k <= 0 || database.empty()) return {};

    std::vector<uint8_t> visited(database.size(), 0);
    std::vector<std::pair<float, std::string>> scored;

    for (int l = 0; l < L_; ++l) {
        uint64_t key = computeHash(query, l);
        auto it = tables_[l].find(key);
        if (it == tables_[l].end()) continue;
        for (size_t idx : it->second) {
            if (!visited[idx]) {
                visited[idx] = 1;
                scored.emplace_back(l2DistanceSq(query, database[idx].feature_vector), database[idx].id);
            }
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