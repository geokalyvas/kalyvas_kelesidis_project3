#include "ivfflat.hpp"
#include <random>
#include <limits>
#include <algorithm>
#include <utility>
#include <stdexcept>

IVFFlat::IVFFlat(int kclusters, int nprobe, unsigned int seed)
    : kclusters_(kclusters), nprobe_(nprobe), seed_(seed) {}

int IVFFlat::findNearestCentroid(const std::vector<float>& vec) const {
    float best_d = std::numeric_limits<float>::max();
    int best_c = 0;
    for (int c = 0; c < static_cast<int>(centroids_.size()); ++c) {
        float d = l2DistanceSq(vec, centroids_[c]);
        if (d < best_d) {
            best_d = d;
            best_c = c;
        }
    }
    return best_c;
}

void IVFFlat::train(const std::vector<std::vector<float>>& train_vectors, int max_iters) {
    if (train_vectors.empty()) {
        throw std::runtime_error("IVFFlat::train: κενό training set.");
    }
    if (kclusters_ <= 0 || static_cast<size_t>(kclusters_) > train_vectors.size()) {
        throw std::runtime_error("IVFFlat::train: το kclusters υπερβαίνει το πλήθος των training εικόνων.");
    }

    dim_ = train_vectors[0].size();
    const size_t N = train_vectors.size();
    std::mt19937 rng(seed_);

    // Αρχικοποίηση με τυχαία διακριτά training διανύσματα
    std::vector<size_t> perm(N);
    for (size_t i = 0; i < N; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);

    centroids_.resize(kclusters_);
    for (int c = 0; c < kclusters_; ++c) {
        centroids_[c] = train_vectors[perm[c]];
    }

    std::vector<int> assign(N, -1);
    for (int iter = 0; iter < max_iters; ++iter) {
        size_t changes = 0;
        for (size_t i = 0; i < N; ++i) {
            int c = findNearestCentroid(train_vectors[i]);
            if (assign[i] != c) {
                assign[i] = c;
                changes++;
            }
        }
        if (changes == 0 && iter > 0) break;

        std::vector<std::vector<double>> sums(kclusters_, std::vector<double>(dim_, 0.0));
        std::vector<size_t> counts(kclusters_, 0);
        for (size_t i = 0; i < N; ++i) {
            int c = assign[i];
            counts[c]++;
            for (size_t d = 0; d < dim_; ++d) {
                sums[c][d] += static_cast<double>(train_vectors[i][d]);
            }
        }

        std::uniform_int_distribution<size_t> rdist(0, N - 1);
        for (int c = 0; c < kclusters_; ++c) {
            if (counts[c] > 0) {
                double inv = 1.0 / static_cast<double>(counts[c]);
                for (size_t d = 0; d < dim_; ++d) {
                    centroids_[c][d] = static_cast<float>(sums[c][d] * inv);
                }
            } else {
                centroids_[c] = train_vectors[rdist(rng)];
            }
        }
    }
}

void IVFFlat::buildIndex(const std::vector<DatabaseImage>& database) {
    inv_lists_.assign(centroids_.size(), {});
    for (const auto& img : database) {
        int c = findNearestCentroid(img.feature_vector);
        inv_lists_[c].push_back(img);
    }
}

std::vector<std::string> IVFFlat::search(const std::vector<float>& query, int top_k) const {
    if (top_k <= 0 || centroids_.empty()) return {};

    std::vector<std::pair<float, int>> c_dists;
    c_dists.reserve(centroids_.size());
    for (int c = 0; c < static_cast<int>(centroids_.size()); ++c) {
        c_dists.emplace_back(l2DistanceSq(query, centroids_[c]), c);
    }

    int np = std::min(nprobe_, static_cast<int>(centroids_.size()));
    std::partial_sort(c_dists.begin(), c_dists.begin() + np, c_dists.end());

    std::vector<std::pair<float, std::string>> scored;
    for (int i = 0; i < np; ++i) {
        const auto& list = inv_lists_[c_dists[i].second];
        for (const auto& img : list) {
            scored.emplace_back(l2DistanceSq(query, img.feature_vector), img.id);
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