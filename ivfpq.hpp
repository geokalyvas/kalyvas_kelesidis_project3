#ifndef IVFPQ_HPP
#define IVFPQ_HPP

#include <vector>
#include <string>
#include <cstdint>
#include "search_methods.hpp"

struct PQItem {
    std::string id;
    std::vector<uint16_t> codes; // m_sub κωδικοί
};

class IVFPQ {
private:
    int kclusters_;
    int nprobe_;
    int m_sub_;
    int nbits_;
    unsigned int seed_;
    size_t dim_ = 0;
    size_t sub_dim_ = 0;
    int ks_ = 0; // 2^nbits (ή <= train_size)

    std::vector<std::vector<float>> coarse_centroids_;               // [kclusters][dim]
    std::vector<std::vector<std::vector<float>>> pq_codebooks_;      // [m_sub][ks][sub_dim]
    std::vector<std::vector<PQItem>> inv_lists_;                     // [kclusters]

    int findNearestCoarse(const std::vector<float>& vec) const;
    uint16_t findNearestSub(int sub_idx, const float* sub_vec) const;

public:
    IVFPQ(int kclusters, int nprobe, int m_sub, int nbits, unsigned int seed);

    // Εκπαίδευση coarse clusters + PQ codebooks ΜΟΝΟ σε train_vectors
    void train(const std::vector<std::vector<float>>& train_vectors, int max_iters = 50);

    // Κωδικοποίηση & εισαγωγή βάσης στο ευρετήριο
    void buildIndex(const std::vector<DatabaseImage>& database);

    std::vector<std::string> search(const std::vector<float>& query, int top_k) const;
};

#endif // IVFPQ_HPP