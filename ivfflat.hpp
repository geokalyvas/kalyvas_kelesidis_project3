#ifndef IVFFLAT_HPP
#define IVFFLAT_HPP

#include <vector>
#include <string>
#include "search_methods.hpp"

class IVFFlat {
private:
    int kclusters_;
    int nprobe_;
    unsigned int seed_;
    size_t dim_ = 0;
    std::vector<std::vector<float>> centroids_;
    std::vector<std::vector<DatabaseImage>> inv_lists_;

    int findNearestCentroid(const std::vector<float>& vec) const;

public:
    IVFFlat(int kclusters, int nprobe, unsigned int seed);

    // Εκπαίδευση κέντρων ΜΟΝΟ σε train_vectors
    void train(const std::vector<std::vector<float>>& train_vectors, int max_iters = 50);

    // Εισαγωγή βάσης στα εκπαιδευμένα clusters
    void buildIndex(const std::vector<DatabaseImage>& database);

    std::vector<std::string> search(const std::vector<float>& query, int top_k) const;
};

#endif // IVFFLAT_HPP