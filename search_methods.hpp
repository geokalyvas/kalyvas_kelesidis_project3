#ifndef SEARCH_METHODS_HPP
#define SEARCH_METHODS_HPP

#include <string>
#include <vector>
#include <cstddef>

struct DatabaseImage {
    std::string id;
    std::vector<float> feature_vector;
};

inline float l2DistanceSq(const std::vector<float>& a, const std::vector<float>& b) {
    float sum = 0.0f;
    const size_t n = a.size();
    for (size_t i = 0; i < n; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

// Εξαντλητική ευκλείδεια αναζήτηση με σταθερό κανόνα ισοβαθμιών (dist asc, id asc)
std::vector<std::string> exactSearch(
    const std::vector<float>& query,
    const std::vector<DatabaseImage>& database,
    int top_k
);

#endif // SEARCH_METHODS_HPP