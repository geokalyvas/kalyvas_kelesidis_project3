#ifndef HYPERCUBE_HPP
#define HYPERCUBE_HPP

#include <vector>
#include <string>
#include <unordered_map>
#include <cstdint>
#include "search_methods.hpp"

class Hypercube {
private:
    int dim_;
    int k_;
    float w_;
    int M_;
    int probes_;
    std::vector<std::vector<float>> v_;
    std::vector<float> t_;
    std::vector<uint64_t> f_seeds_;
    std::unordered_map<uint64_t, std::vector<size_t>> buckets_;

    uint64_t computeVertex(const std::vector<float>& vec) const;
    void generateProbes(uint64_t base_vertex, std::vector<uint64_t>& out_vertices) const;

public:
    Hypercube(int dim, int k_bits, float w, int M, int probes, unsigned int seed);
    void build(const std::vector<DatabaseImage>& database);
    std::vector<std::string> search(
        const std::vector<float>& query,
        const std::vector<DatabaseImage>& database,
        int top_k
    ) const;
};

#endif // HYPERCUBE_HPP