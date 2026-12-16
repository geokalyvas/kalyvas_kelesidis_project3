#include "ivfpq.hpp"
#include <random>
#include <limits>
#include <algorithm>
#include <utility>
#include <stdexcept>

IVFPQ::IVFPQ(int kclusters, int nprobe, int m_sub, int nbits, unsigned int seed)
    : kclusters_(kclusters), nprobe_(nprobe), m_sub_(m_sub), nbits_(nbits), seed_(seed) {}

int IVFPQ::findNearestCoarse(const std::vector<float>& vec) const {
    float best_d = std::numeric_limits<float>::max();
    int best_c = 0;
    for (int c = 0; c < static_cast<int>(coarse_centroids_.size()); ++c) {
        float d = l2DistanceSq(vec, coarse_centroids_[c]);
        if (d < best_d) {
            best_d = d;
            best_c = c;
        }
    }
    return best_c;
}

uint16_t IVFPQ::findNearestSub(int sub_idx, const float* sub_vec) const {
    const auto& cb = pq_codebooks_[sub_idx];
    float best_d = std::numeric_limits<float>::max();
    uint16_t best_k = 0;
    for (int k = 0; k < static_cast<int>(cb.size()); ++k) {
        float d = 0.0f;
        const auto& cent = cb[k];
        for (size_t j = 0; j < sub_dim_; ++j) {
            float diff = sub_vec[j] - cent[j];
            d += diff * diff;
        }
        if (d < best_d) {
            best_d = d;
            best_k = static_cast<uint16_t>(k);
        }
    }
    return best_k;
}

static void runKMeansSubspace(
    const std::vector<std::vector<float>>& data,
    int K,
    unsigned int seed,
    int max_iters,
    std::vector<std::vector<float>>& centroids
) {
    const size_t N = data.size();
    const size_t D = data[0].size();
    const int K_eff = std::min(K, static_cast<int>(N));

    std::mt19937 rng(seed);
    std::vector<size_t> perm(N);
    for (size_t i = 0; i < N; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);

    centroids.resize(K_eff);
    for (int k = 0; k < K_eff; ++k) centroids[k] = data[perm[k]];

    std::vector<int> assign(N, -1);
    for (int iter = 0; iter < max_iters; ++iter) {
        size_t changes = 0;
        for (size_t i = 0; i < N; ++i) {
            float best_d = std::numeric_limits<float>::max();
            int best_k = 0;
            for (int k = 0; k < K_eff; ++k) {
                float d = l2DistanceSq(data[i], centroids[k]);
                if (d < best_d) {
                    best_d = d;
                    best_k = k;
                }
            }
            if (assign[i] != best_k) {
                assign[i] = best_k;
                changes++;
            }
        }
        if (changes == 0 && iter > 0) break;

        std::vector<std::vector<double>> sums(K_eff, std::vector<double>(D, 0.0));
        std::vector<size_t> counts(K_eff, 0);
        for (size_t i = 0; i < N; ++i) {
            int k = assign[i];
            counts[k]++;
            for (size_t d = 0; d < D; ++d) sums[k][d] += static_cast<double>(data[i][d]);
        }

        std::uniform_int_distribution<size_t> rdist(0, N - 1);
        for (int k = 0; k < K_eff; ++k) {
            if (counts[k] > 0) {
                double inv = 1.0 / static_cast<double>(counts[k]);
                for (size_t d = 0; d < D; ++d) centroids[k][d] = static_cast<float>(sums[k][d] * inv);
            } else {
                centroids[k] = data[rdist(rng)];
            }
        }
    }
}

void IVFPQ::train(const std::vector<std::vector<float>>& train_vectors, int max_iters) {
    if (train_vectors.empty()) {
        throw std::runtime_error("IVFPQ::train: κενό training set.");
    }
    dim_ = train_vectors[0].size();
    if (m_sub_ <= 0 || dim_ % static_cast<size_t>(m_sub_) != 0) {
        throw std::runtime_error("IVFPQ::train: το -m πρέπει να διαιρεί τη διάσταση του διανύσματος.");
    }
    if (nbits_ <= 0 || nbits_ > 16) {
        throw std::runtime_error("IVFPQ::train: μη έγκυρο -nbits (1..16).");
    }
    if (kclusters_ <= 0 || static_cast<size_t>(kclusters_) > train_vectors.size()) {
        throw std::runtime_error("IVFPQ::train: το kclusters υπερβαίνει το πλήθος των training εικόνων.");
    }

    sub_dim_ = dim_ / static_cast<size_t>(m_sub_);
    int requested_ks = 1 << nbits_;
    ks_ = std::min(requested_ks, static_cast<int>(train_vectors.size()));

    // 1. Εκπαίδευση coarse centroids μόνο στα training διανύσματα
    runKMeansSubspace(train_vectors, kclusters_, seed_, max_iters, coarse_centroids_);

    // 2. Υπολογισμός residuals στα training διανύσματα
    const size_t N = train_vectors.size();
    std::vector<std::vector<float>> residuals(N, std::vector<float>(dim_));
    for (size_t i = 0; i < N; ++i) {
        int c = findNearestCoarse(train_vectors[i]);
        for (size_t d = 0; d < dim_; ++d) {
            residuals[i][d] = train_vectors[i][d] - coarse_centroids_[c][d];
        }
    }

    // 3. Εκπαίδευση m_sub codebooks στα υποδιανύσματα των residuals
    pq_codebooks_.resize(m_sub_);
    for (int s = 0; s < m_sub_; ++s) {
        std::vector<std::vector<float>> sub_data(N, std::vector<float>(sub_dim_));
        size_t off = static_cast<size_t>(s) * sub_dim_;
        for (size_t i = 0; i < N; ++i) {
            std::copy(residuals[i].begin() + off, residuals[i].begin() + off + sub_dim_, sub_data[i].begin());
        }
        runKMeansSubspace(sub_data, ks_, seed_ + 1009u * static_cast<unsigned int>(s + 1), max_iters, pq_codebooks_[s]);
    }
}

void IVFPQ::buildIndex(const std::vector<DatabaseImage>& database) {
    inv_lists_.assign(coarse_centroids_.size(), {});
    std::vector<float> res(dim_);

    for (const auto& img : database) {
        int c = findNearestCoarse(img.feature_vector);
        for (size_t d = 0; d < dim_; ++d) {
            res[d] = img.feature_vector[d] - coarse_centroids_[c][d];
        }

        PQItem item;
        item.id = img.id;
        item.codes.resize(m_sub_);
        for (int s = 0; s < m_sub_; ++s) {
            item.codes[s] = findNearestSub(s, res.data() + static_cast<size_t>(s) * sub_dim_);
        }
        inv_lists_[c].push_back(std::move(item));
    }
}

std::vector<std::string> IVFPQ::search(const std::vector<float>& query, int top_k) const {
    if (top_k <= 0 || coarse_centroids_.empty()) return {};

    std::vector<std::pair<float, int>> c_dists;
    c_dists.reserve(coarse_centroids_.size());
    for (int c = 0; c < static_cast<int>(coarse_centroids_.size()); ++c) {
        c_dists.emplace_back(l2DistanceSq(query, coarse_centroids_[c]), c);
    }

    int np = std::min(nprobe_, static_cast<int>(coarse_centroids_.size()));
    std::partial_sort(c_dists.begin(), c_dists.begin() + np, c_dists.end());

    std::vector<std::pair<float, std::string>> scored;
    std::vector<float> q_res(dim_);
    std::vector<std::vector<float>> lut(m_sub_);

    for (int i = 0; i < np; ++i) {
        int c = c_dists[i].second;
        const auto& list = inv_lists_[c];
        if (list.empty()) continue;

        for (size_t d = 0; d < dim_; ++d) {
            q_res[d] = query[d] - coarse_centroids_[c][d];
        }

        // Πίνακας αποστάσεων ADC για το συγκεκριμένο cluster
        for (int s = 0; s < m_sub_; ++s) {
            const auto& cb = pq_codebooks_[s];
            lut[s].resize(cb.size());
            const float* q_sub = q_res.data() + static_cast<size_t>(s) * sub_dim_;
            for (size_t k = 0; k < cb.size(); ++k) {
                float d = 0.0f;
                for (size_t j = 0; j < sub_dim_; ++j) {
                    float diff = q_sub[j] - cb[k][j];
                    d += diff * diff;
                }
                lut[s][k] = d;
            }
        }

        for (const auto& item : list) {
            float approx_dist = 0.0f;
            for (int s = 0; s < m_sub_; ++s) {
                approx_dist += lut[s][item.codes[s]];
            }
            scored.emplace_back(approx_dist, item.id);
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