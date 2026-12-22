#include "evaluation.hpp"
#include <fstream>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <filesystem>
#include <iostream>
#include <unordered_set>

namespace fs = std::filesystem;

static std::string getSeqPrefix(const std::string& image_id) {
    size_t pos = image_id.find('/');
    if (pos == std::string::npos) return "";
    return image_id.substr(0, pos);
}

static bool isRelevantTarget(const std::string& query_id, const std::string& target_id) {
    std::string q_seq = getSeqPrefix(query_id);
    if (q_seq.empty()) return false;
    std::string t_seq = getSeqPrefix(target_id);
    return (q_seq == t_seq) && (target_id != query_id);
}

SplitSets loadSplitSets(const std::string& split_path) {
    std::ifstream in(split_path);
    if (!in.is_open()) {
        throw std::runtime_error("Αδυναμία ανοίγματος split file: " + split_path);
    }

    SplitSets res;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        std::istringstream iss(line);
        std::string a, b;
        if (!(iss >> a >> b)) continue;

        if (a == "train" || a == "validation" || a == "test") {
            if (a == "train") res.train.push_back(b);
            else if (a == "validation") res.validation.push_back(b);
            else res.test.push_back(b);
        } else if (b == "train" || b == "validation" || b == "test") {
            if (b == "train") res.train.push_back(a);
            else if (b == "validation") res.validation.push_back(a);
            else res.test.push_back(a);
        }
    }
    return res;
}

void loadImagesTSV(
    const std::string& cache_dir,
    std::vector<CacheImageRecord>& records,
    std::unordered_map<std::string, size_t>& id_to_idx
) {
    records.clear();
    id_to_idx.clear();

    fs::path tsv_path = fs::path(cache_dir) / "images.tsv";
    std::ifstream in(tsv_path);
    if (!in.is_open()) {
        throw std::runtime_error("Αδυναμία ανοίγματος: " + tsv_path.string());
    }

    std::string line;
    size_t line_no = 0;
    while (std::getline(in, line)) {
        line_no++;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        std::vector<std::string> parts;
        std::stringstream ss(line);
        std::string tok;
        while (std::getline(ss, tok, '\t')) parts.push_back(tok);
        if (parts.size() != 6) {
            throw std::runtime_error("Μη έγκυρη γραμμή " + std::to_string(line_no) + " στο images.tsv");
        }

        CacheImageRecord rec;
        rec.id = parts[0];
        fs::path p(parts[1]);
        rec.path = p.is_absolute() ? p.string() : (fs::path(cache_dir) / p).string();
        rec.width = std::stoi(parts[2]);
        rec.height = std::stoi(parts[3]);
        rec.start = std::stoull(parts[4]);
        rec.m = std::stoi(parts[5]);
        rec.row_index = records.size();

        id_to_idx[rec.id] = rec.row_index;
        records.push_back(std::move(rec));
    }
}

std::vector<float> loadFloat32File(const std::string& filepath) {
    std::ifstream in(filepath, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        throw std::runtime_error("Αδυναμία ανοίγματος binary αρχείου: " + filepath);
    }
    std::streamsize bytes = in.tellg();
    if (bytes < 0 || (bytes % static_cast<std::streamsize>(sizeof(float))) != 0) {
        throw std::runtime_error("Μη έγκυρο μέγεθος float32 αρχείου: " + filepath);
    }
    in.seekg(0, std::ios::beg);
    std::vector<float> buf(static_cast<size_t>(bytes) / sizeof(float));
    if (bytes > 0 && !in.read(reinterpret_cast<char*>(buf.data()), bytes)) {
        throw std::runtime_error("Σφάλμα ανάγνωσης binary αρχείου: " + filepath);
    }
    return buf;
}

void writeFloat32File(const std::string& filepath, const std::vector<float>& data) {
    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Αδυναμία εγγραφής binary αρχείου: " + filepath);
    }
    if (!data.empty()) {
        out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
        if (!out) {
            throw std::runtime_error("Σφάλμα εγγραφής binary αρχείου: " + filepath);
        }
    }
}

void writePairsTSV(const std::string& filepath, const std::vector<PairRecord>& pairs) {
    std::ofstream out(filepath);
    if (!out.is_open()) {
        throw std::runtime_error("Αδυναμία εγγραφής: " + filepath);
    }
    for (const auto& p : pairs) {
        out << p.query_id << '\t' << p.target_id << '\t' << p.rank << '\n';
    }
}

void writeMatcherTSV(const std::string& filepath, const std::vector<MatcherPairData>& data) {
    std::ofstream out(filepath);
    if (!out.is_open()) {
        throw std::runtime_error("Αδυναμία εγγραφής: " + filepath);
    }
    out << std::fixed << std::setprecision(6);
    for (const auto& item : data) {
        out << item.query_id << '\t' << item.target_id << '\t'
            << item.indices.size() << '\t' << item.ms;
        for (const auto& pr : item.indices) {
            out << '\t' << pr.first << '\t' << pr.second;
        }
        out << '\n';
    }
}

std::vector<MatcherPairData> loadAndValidateMatcherTSV(
    const std::string& filepath,
    const std::vector<PairRecord>& expected_pairs,
    const std::vector<CacheImageRecord>& images,
    const std::unordered_map<std::string, size_t>& id_to_idx
) {
    std::ifstream in(filepath);
    if (!in.is_open()) {
        throw std::runtime_error("Αδυναμία ανάγνωσης matcher TSV: " + filepath);
    }

    std::unordered_map<std::string, size_t> expected_pos;
    expected_pos.reserve(expected_pairs.size() * 2 + 1);
    for (size_t idx = 0; idx < expected_pairs.size(); ++idx) {
        std::string key = expected_pairs[idx].query_id + "\t" + expected_pairs[idx].target_id;
        expected_pos[key] = idx;
    }

    std::vector<MatcherPairData> out(expected_pairs.size());
    std::vector<uint8_t> seen(expected_pairs.size(), 0);
    size_t seen_count = 0;

    std::string line;
    size_t line_no = 0;
    while (std::getline(in, line)) {
        line_no++;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        std::vector<std::string> parts;
        std::stringstream ss(line);
        std::string tok;
        while (std::getline(ss, tok, '\t')) parts.push_back(tok);

        if (parts.size() < 4) {
            throw std::runtime_error("Ελλιπής εγγραφή στη γραμμή " + std::to_string(line_no) + " του " + filepath);
        }

        const std::string& qid = parts[0];
        const std::string& tid = parts[1];
        auto qit = id_to_idx.find(qid);
        auto tit = id_to_idx.find(tid);
        if (qit == id_to_idx.end() || tit == id_to_idx.end()) {
            throw std::runtime_error("Άγνωστο ID στη γραμμή " + std::to_string(line_no) + " του " + filepath);
        }

        std::string key = qid + "\t" + tid;
        auto pit = expected_pos.find(key);
        if (pit == expected_pos.end()) {
            throw std::runtime_error("Μη αναμενόμενο ζεύγος (" + qid + ", " + tid + ") στο " + filepath);
        }
        size_t pos = pit->second;
        if (seen[pos]) {
            throw std::runtime_error("Διπλότυπη εγγραφή για ζεύγος (" + qid + ", " + tid + ") στο " + filepath);
        }

        int K = std::stoi(parts[2]);
        double ms = std::stod(parts[3]);
        if (K < 0 || parts.size() != static_cast<size_t>(4 + 2 * K)) {
            throw std::runtime_error("Ασυμφωνία πλήθους δεικτών 2K στη γραμμή " + std::to_string(line_no) + " του " + filepath);
        }

        int m_q = images[qit->second].m;
        int m_t = images[tit->second].m;

        MatcherPairData mpd;
        mpd.query_id = qid;
        mpd.target_id = tid;
        mpd.ms = ms;
        mpd.indices.reserve(static_cast<size_t>(K));

        for (int k = 0; k < K; ++k) {
            int qi = std::stoi(parts[4 + 2 * k]);
            int ti = std::stoi(parts[4 + 2 * k + 1]);
            if (qi < 0 || qi >= m_q || ti < 0 || ti >= m_t) {
                throw std::runtime_error(
                    "Δείκτης σημείου εκτός ορίων στη γραμμή " + std::to_string(line_no) + " του " + filepath
                );
            }
            mpd.indices.emplace_back(qi, ti);
        }

        out[pos] = std::move(mpd);
        seen[pos] = 1;
        seen_count++;
    }

    if (seen_count != expected_pairs.size()) {
        throw std::runtime_error(
            "Ελλιπές αρχείο " + filepath + ": βρέθηκαν " + std::to_string(seen_count) +
            " από " + std::to_string(expected_pairs.size()) + " ζεύγη."
        );
    }

    return out;
}

void computeQueryRetrievalMetrics(
    const std::string& query_id,
    const std::vector<std::string>& ranked_targets,
    double& r5,
    double& r10,
    double& ap10,
    double& recall_C
) {
    int rel_5 = 0, rel_10 = 0, rel_C = 0;
    double ap_sum = 0.0;

    for (size_t i = 0; i < ranked_targets.size(); ++i) {
        if (isRelevantTarget(query_id, ranked_targets[i])) {
            rel_C++;
            if (i < 5) rel_5++;
            if (i < 10) {
                rel_10++;
                ap_sum += static_cast<double>(rel_10) / static_cast<double>(i + 1);
            }
        }
    }

    r5 = static_cast<double>(rel_5) / 5.0;
    r10 = static_cast<double>(rel_10) / 5.0;
    ap10 = ap_sum / 5.0;
    recall_C = static_cast<double>(rel_C) / 5.0;
}

void writeRetrievalResultsTSV(
    const std::string& filepath,
    const std::vector<RetrievalResultRow>& rows
) {
    std::ofstream out(filepath);
    if (!out.is_open()) {
        throw std::runtime_error("Αδυναμία εγγραφής: " + filepath);
    }
    out << std::fixed << std::setprecision(6);
    for (const auto& r : rows) {
        out << r.query_id << '\t'
            << r.target_id << '\t'
            << r.rank_before << '\t'
            << r.rank_after << '\t'
            << r.matches << '\t'
            << r.valid_H << '\t'
            << r.inliers << '\t';
        if (r.valid_H == 1 && r.median_px >= 0.0) {
            out << r.median_px;
        } else {
            out << "NA";
        }
        out << '\n';
    }
}

void writeQueriesTSV(
    const std::string& filepath,
    const std::vector<QueryEvalRow>& rows
) {
    std::ofstream out(filepath);
    if (!out.is_open()) {
        throw std::runtime_error("Αδυναμία εγγραφής: " + filepath);
    }
    out << std::fixed << std::setprecision(6);
    for (const auto& q : rows) {
        out << q.query_id << '\t'
            << q.matcher << '\t'
            << q.candidates << '\t'
            << q.recall_C << '\t'
            << q.ann_overlap_C << '\t'
            << q.r5_before << '\t'
            << q.r10_before << '\t'
            << q.ap10_before << '\t'
            << q.r5_after << '\t'
            << q.r10_after << '\t'
            << q.ap10_after << '\t'
            << q.search_ms << '\t'
            << q.match_ms << '\t'
            << q.verify_ms << '\t'
            << q.total_ms << '\n';
    }
}

void writeFixedResultsTSV(
    const std::string& filepath,
    const std::vector<FixedResultRow>& rows
) {
    std::ofstream out(filepath);
    if (!out.is_open()) {
        throw std::runtime_error("Αδυναμία εγγραφής: " + filepath);
    }
    out << std::fixed << std::setprecision(6);
    for (const auto& r : rows) {
        out << r.query_id << '\t'
            << r.target_id << '\t'
            << r.matches << '\t'
            << r.gt_matches << '\t';
        if (r.has_gt_frac) out << r.gt_match_fraction; else out << "NA";
        out << '\t' << r.inliers << '\t';
        if (r.has_est_frac) out << r.est_match_fraction; else out << "NA";
        out << '\t' << r.valid_H << '\t';
        if (r.has_corner) out << r.corner_px; else out << "NA";
        out << '\t' << r.success
            << '\t' << r.match_ms
            << '\t' << r.ransac_ms << '\n';
    }
}

struct FixedStats {
    double gt_sum = 0.0;  int gt_cnt = 0;
    double est_sum = 0.0; int est_cnt = 0;
    double err_sum = 0.0; int err_cnt = 0;
    int succ_cnt = 0;
    int total = 0;
    double match_ms_sum = 0.0;
    double ransac_ms_sum = 0.0;
};

static FixedStats aggregateFixed(const std::vector<FixedResultRow>& rows, char prefix_filter) {
    FixedStats s;
    for (const auto& r : rows) {
        if (prefix_filter != 0 && (r.query_id.empty() || r.query_id[0] != prefix_filter)) continue;
        s.total++;
        if (r.has_gt_frac) { s.gt_sum += r.gt_match_fraction; s.gt_cnt++; }
        if (r.has_est_frac) { s.est_sum += r.est_match_fraction; s.est_cnt++; }
        if (r.has_corner) { s.err_sum += r.corner_px; s.err_cnt++; }
        if (r.success == 1) s.succ_cnt++;
        s.match_ms_sum += r.match_ms;
        s.ransac_ms_sum += r.ransac_ms;
    }
    return s;
}

static void writeFixedSummaryLine(std::ostream& out, const std::string& split_name, const std::string& matcher, const FixedStats& s) {
    out << std::fixed << std::setprecision(6);
    out << split_name << '\t' << matcher << '\t';
    if (s.gt_cnt > 0) out << (s.gt_sum / s.gt_cnt); else out << "NA";
    out << '\t';
    if (s.est_cnt > 0) out << (s.est_sum / s.est_cnt); else out << "NA";
    out << '\t';
    if (s.err_cnt > 0) out << (s.err_sum / s.err_cnt); else out << "NA";
    out << '\t' << (s.total > 0 ? (static_cast<double>(s.succ_cnt) / static_cast<double>(s.total)) : 0.0) << '\n';
}

void writeSummaryFixedTSV(
    const std::string& filepath,
    const std::string& split_name,
    const std::vector<FixedResultRow>& classic_rows,
    const std::vector<FixedResultRow>& lg_rows
) {
    std::ofstream out(filepath);
    if (!out.is_open()) {
        throw std::runtime_error("Αδυναμία εγγραφής: " + filepath);
    }

    FixedStats sc = aggregateFixed(classic_rows, 0);
    FixedStats sl = aggregateFixed(lg_rows, 0);
    writeFixedSummaryLine(out, split_name, "classic", sc);
    writeFixedSummaryLine(out, split_name, "lightglue", sl);

    auto printBreakdown = [&](const std::string& label, const std::vector<FixedResultRow>& rows) {
        FixedStats all = aggregateFixed(rows, 0);
        FixedStats ill = aggregateFixed(rows, 'i');
        FixedStats vie = aggregateFixed(rows, 'v');
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "[" << label << "] ALL(" << all.total << "): "
                  << "gt_frac=" << (all.gt_cnt ? all.gt_sum / all.gt_cnt : -1.0)
                  << " est_frac=" << (all.est_cnt ? all.est_sum / all.est_cnt : -1.0)
                  << " corner_px=" << (all.err_cnt ? all.err_sum / all.err_cnt : -1.0)
                  << " succ=" << (all.total ? static_cast<double>(all.succ_cnt) / all.total : 0.0)
                  << " avg_match_ms=" << (all.total ? all.match_ms_sum / all.total : 0.0)
                  << " avg_ransac_ms=" << (all.total ? all.ransac_ms_sum / all.total : 0.0) << "\n";
        std::cout << "  Illum(" << ill.total << "): succ="
                  << (ill.total ? static_cast<double>(ill.succ_cnt) / ill.total : 0.0)
                  << " corner_px=" << (ill.err_cnt ? ill.err_sum / ill.err_cnt : -1.0)
                  << " | View(" << vie.total << "): succ="
                  << (vie.total ? static_cast<double>(vie.succ_cnt) / vie.total : 0.0)
                  << " corner_px=" << (vie.err_cnt ? vie.err_sum / vie.err_cnt : -1.0) << "\n";
    };

    std::cout << "\n--- Σύνοψη Fixed (" << split_name << ") ---\n";
    printBreakdown("classic", classic_rows);
    printBreakdown("lightglue", lg_rows);
}