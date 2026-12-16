#include "search_methods.hpp"
#include <algorithm>
#include <utility>

std::vector<std::string> exactSearch(
    const std::vector<float>& query,
    const std::vector<DatabaseImage>& database,
    int top_k
) {
    if (top_k <= 0 || database.empty()) return {};

    std::vector<std::pair<float, std::string>> scored;
    scored.reserve(database.size());
    for (const auto& img : database) {
        scored.emplace_back(l2DistanceSq(query, img.feature_vector), img.id);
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