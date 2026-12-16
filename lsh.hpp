#ifndef LSH_HPP
#define LSH_HPP

#include <vector>
#include <string>
#include <unordered_map>
#include <cstdint>
#include "search_methods.hpp"

class LSH {
private:
    int dim_;
    int L_;
    int k_;
    float w_;
    std::vector<std::vector<std::vector<float>>> v_; // [L][k][dim]
    std::vector<std::vector<float>> t_;              // [L][k]
    std::vector<std::vector<uint64_t>> r_;           // [L][k]
    std::vector<std::unordered_map<uint64_t, std::vector<size_t>>> tables_;

    uint64_t computeHash(const std::vector<float>& vec, int table_idx) const;

public:
    LSH(int dim, int L, int k, float w, unsigned int seed);
    void build(const std::vector<DatabaseImage>& database);
    std::vector<std::string> search(
        const std::vector<float>& query,
        const std::vector<DatabaseImage>& database,
        int top_k
    ) const;
};

#endif // LSH_HPP