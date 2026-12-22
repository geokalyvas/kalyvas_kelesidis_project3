#ifndef EVALUATION_HPP
#define EVALUATION_HPP

#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <utility>

struct SplitSets {
    std::vector<std::string> train;
    std::vector<std::string> validation;
    std::vector<std::string> test;
};

struct CacheImageRecord {
    std::string id;
    std::string path; // απόλυτη ή σχετική προς cache
    int width = 0;
    int height = 0;
    uint64_t start = 0;
    int m = 0;
    size_t row_index = 0; // γραμμή στο images.tsv / bovw.f32 / dino.f32
};

struct PairRecord {
    std::string query_id;
    std::string target_id;
    int rank = 0;
};

struct MatcherPairData {
    std::string query_id;
    std::string target_id;
    double ms = 0.0;
    std::vector<std::pair<int, int>> indices;
};

struct RetrievalResultRow {
    std::string query_id;
    std::string target_id;
    int rank_before = 0;
    int rank_after = 0;
    int matches = 0;
    int valid_H = 0;
    int inliers = 0;
    double median_px = -1.0; // <0 => NA
};

struct QueryEvalRow {
    std::string query_id;
    std::string matcher;
    int candidates = 0;
    double recall_C = 0.0;
    double ann_overlap_C = 0.0;
    double r5_before = 0.0;
    double r10_before = 0.0;
    double ap10_before = 0.0;
    double r5_after = 0.0;
    double r10_after = 0.0;
    double ap10_after = 0.0;
    double search_ms = 0.0;
    double match_ms = 0.0;
    double verify_ms = 0.0;
    double total_ms = 0.0;
};

struct FixedResultRow {
    std::string query_id;
    std::string target_id;
    int matches = 0;
    int gt_matches = 0;
    bool has_gt_frac = false;
    double gt_match_fraction = 0.0;
    int inliers = 0;
    bool has_est_frac = false;
    double est_match_fraction = 0.0;
    int valid_H = 0;
    bool has_corner = false;
    double corner_px = 0.0;
    int success = 0;
    double match_ms = 0.0;
    double ransac_ms = 0.0;
};

// Ανάγνωση split.txt (υποστηρίζει τόσο "train seq" όσο και "seq train")
SplitSets loadSplitSets(const std::string& split_path);

// Φόρτωση images.tsv και lookup table
void loadImagesTSV(
    const std::string& cache_dir,
    std::vector<CacheImageRecord>& records,
    std::unordered_map<std::string, size_t>& id_to_idx
);

// Φόρτωση binary little-endian float32 αρχείου
std::vector<float> loadFloat32File(const std::string& filepath);

// Εγγραφή binary little-endian float32 αρχείου
void writeFloat32File(const std::string& filepath, const std::vector<float>& data);

// Εγγραφή pairs.tsv
void writePairsTSV(const std::string& filepath, const std::vector<PairRecord>& pairs);

// Εγγραφή classic.tsv
void writeMatcherTSV(const std::string& filepath, const std::vector<MatcherPairData>& data);

// Ανάγνωση & αυστηρός έλεγχος classic.tsv / lg.tsv έναντι pairs.tsv και ορίων σημείων
std::vector<MatcherPairData> loadAndValidateMatcherTSV(
    const std::string& filepath,
    const std::vector<PairRecord>& expected_pairs,
    const std::vector<CacheImageRecord>& images,
    const std::unordered_map<std::string, size_t>& id_to_idx
);

// Υπολογισμός Recall@5, Recall@10, AP@10, Recall@C για μία λίστα target IDs
void computeQueryRetrievalMetrics(
    const std::string& query_id,
    const std::vector<std::string>& ranked_targets,
    double& r5,
    double& r10,
    double& ap10,
    double& recall_C
);

// Εγγραφή results-classic.tsv / results-lg.tsv (retrieval)
void writeRetrievalResultsTSV(
    const std::string& filepath,
    const std::vector<RetrievalResultRow>& rows
);

// Εγγραφή queries.tsv
void writeQueriesTSV(
    const std::string& filepath,
    const std::vector<QueryEvalRow>& rows
);

// Εγγραφή results-classic.tsv / results-lg.tsv (fixed)
void writeFixedResultsTSV(
    const std::string& filepath,
    const std::vector<FixedResultRow>& rows
);

// Εγγραφή summary-fixed.tsv (και εκτύπωση σύνοψης Illumination/Viewpoint)
void writeSummaryFixedTSV(
    const std::string& filepath,
    const std::string& split_name,
    const std::vector<FixedResultRow>& classic_rows,
    const std::vector<FixedResultRow>& lg_rows
);

#endif // EVALUATION_HPP