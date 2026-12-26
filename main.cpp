#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <cstdlib>
#include <cctype>
#include <memory>
#include <random>
#include <stdexcept>
#include <sys/wait.h>

#include <opencv2/core/utility.hpp>

#include "image_processing.hpp"
#include "geometry.hpp"
#include "evaluation.hpp"
#include "search_methods.hpp"
#include "lsh.hpp"
#include "hypercube.hpp"
#include "ivfflat.hpp"
#include "ivfpq.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::high_resolution_clock;

static double elapsedMs(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static std::string shellQuote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

static void runCommandChecked(const std::string& cmd) {
    int rc = std::system(cmd.c_str());
    if (rc == -1 || !WIFEXITED(rc) || WEXITSTATUS(rc) != 0) {
        throw std::runtime_error("Αποτυχία εκτέλεσης εντολής Python: " + cmd);
    }
}

static bool extractLeadingIntAfterPrefix(const std::string& name, int& out_num) {
    size_t i = 0;
    while (i < name.size() && !std::isdigit(static_cast<unsigned char>(name[i]))) i++;
    if (i == name.size()) return false;
    size_t j = i;
    while (j < name.size() && std::isdigit(static_cast<unsigned char>(name[j]))) j++;
    try {
        out_num = std::stoi(name.substr(i, j - i));
        return true;
    } catch (...) {
        return false;
    }
}

static std::vector<fs::path> collectMirflickrFiles(const std::string& mir_dir) {
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(mir_dir)) {
        if (!entry.is_regular_file()) continue;
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".ppm") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
        std::string na = a.filename().string();
        std::string nb = b.filename().string();
        int ia = 0, ib = 0;
        bool ha = extractLeadingIntAfterPrefix(na, ia);
        bool hb = extractLeadingIntAfterPrefix(nb, ib);
        if (ha && hb && ia != ib) return ia < ib;
        return na < nb;
    });
    return files;
}

// ============================================================================
// SUBCOMMAND 1: verify prepare
// ============================================================================
static int runPrepare(int argc, char* argv[]) {
    std::string hp_dir, mir_dir, split_path, cache_dir;
    int S = 500;
    int V = 256;
    unsigned int seed = 1;
    std::string device = "auto";
    int batch_size = 32;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        auto needVal = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Λείπει τιμή για την παράμετρο " + flag);
            return argv[++i];
        };
        if (arg == "-hp") hp_dir = needVal(arg);
        else if (arg == "-mir") mir_dir = needVal(arg);
        else if (arg == "-split") split_path = needVal(arg);
        else if (arg == "-cache") cache_dir = needVal(arg);
        else if (arg == "-S") S = std::stoi(needVal(arg));
        else if (arg == "-vocab") V = std::stoi(needVal(arg));
        else if (arg == "-seed") seed = static_cast<unsigned int>(std::stoul(needVal(arg)));
        else if (arg == "-device") device = needVal(arg);
        else if (arg == "-batch-size") batch_size = std::stoi(needVal(arg));
        else throw std::runtime_error("Άγνωστη παράμετρος στο prepare: " + arg);
    }

    if (hp_dir.empty() || mir_dir.empty() || split_path.empty() || cache_dir.empty()) {
        throw std::runtime_error("Στο verify prepare απαιτούνται υποχρεωτικά: -hp, -mir, -split, -cache.");
    }
    if (S <= 0 || V <= 0 || batch_size <= 0) {
        throw std::runtime_error("Οι παράμετροι -S, -vocab, -batch-size πρέπει να είναι > 0.");
    }
    if (device != "auto" && device != "cpu" && device != "cuda") {
        throw std::runtime_error("Μη έγκυρο -device (επιτρέπονται: auto, cpu, cuda).");
    }

    auto t_wall0 = Clock::now();
    fs::create_directories(cache_dir);

    SplitSets split = loadSplitSets(split_path);
    std::cout << "=== verify prepare ===\n"
              << "Split: train=" << split.train.size()
              << " val=" << split.validation.size()
              << " test=" << split.test.size()
              << " | S=" << S << " V=" << V << " seed=" << seed
              << " device=" << device << " batch=" << batch_size << "\n";

    struct PendingImage {
        std::string id;
        std::string abs_path;
        bool is_train = false;
        bool is_distractor = false;
    };

    std::vector<PendingImage> pending;
    auto addSplitSeqs = [&](const std::vector<std::string>& seqs, bool is_train) {
        for (const auto& seq : seqs) {
            for (int j = 1; j <= 6; ++j) {
                fs::path p = fs::absolute(fs::path(hp_dir) / seq / (std::to_string(j) + ".ppm"));
                pending.push_back({seq + "/" + std::to_string(j), p.string(), is_train, false});
            }
        }
    };

    addSplitSeqs(split.train, true);
    addSplitSeqs(split.validation, false);
    addSplitSeqs(split.test, false);

    std::vector<fs::path> mir_files = collectMirflickrFiles(mir_dir);
    for (const auto& mp : mir_files) {
        pending.push_back({mp.filename().string(), fs::absolute(mp).string(), false, true});
    }
    std::vector<fs::path>().swap(mir_files);

    std::cout << "Συνολικές υποψήφιες εικόνες για εξαγωγή RootSIFT: " << pending.size() << "\n";

    // 1. Παράλληλη εξαγωγή RootSIFT
    auto t_sift0 = Clock::now();
    std::vector<ExtractedImageLocal> extracted(pending.size());
    std::vector<uint8_t> read_ok(pending.size(), 0);

    #pragma omp parallel for schedule(dynamic, 8)
    for (size_t i = 0; i < pending.size(); ++i) {
        read_ok[i] = extractRootSIFT(pending[i].abs_path, S, extracted[i]) ? 1 : 0;
    }
    auto t_sift1 = Clock::now();

    // 2. Φιλτράρισμα distractors με 0 σημεία SIFT & συγκέντρωση σε ενιαίο local.f32 buffer
    std::vector<CacheImageRecord> kept_images;
    std::vector<uint8_t> kept_is_train;
    kept_images.reserve(pending.size());
    kept_is_train.reserve(pending.size());

    size_t dropped_distractors = 0;
    size_t hp_kept = 0;
    size_t total_points = 0;
    for (size_t i = 0; i < pending.size(); ++i) {
        if (!read_ok[i]) {
            if (pending[i].is_distractor) {
                dropped_distractors++;
                continue;
            }
            throw std::runtime_error("Αδυναμία ανάγνωσης εικόνας HPatches: " + pending[i].abs_path);
        }
        if (pending[i].is_distractor && extracted[i].points.empty()) {
            dropped_distractors++;
            continue;
        }
        if (!pending[i].is_distractor) {
            hp_kept++;
        }
        total_points += extracted[i].points.size();
    }

    std::vector<float> local_buf;
    local_buf.reserve(total_points * LOCAL_ROW_FLOATS);

    uint64_t cur_start = 0;
    for (size_t i = 0; i < pending.size(); ++i) {
        if (!read_ok[i]) {
            std::vector<LocalFeatureRow>().swap(extracted[i].points);
            continue;
        }
        if (pending[i].is_distractor && extracted[i].points.empty()) {
            std::vector<LocalFeatureRow>().swap(extracted[i].points);
            continue;
        }

        CacheImageRecord rec;
        rec.id = pending[i].id;
        rec.path = pending[i].abs_path;
        rec.width = extracted[i].width;
        rec.height = extracted[i].height;
        rec.start = cur_start;
        rec.m = static_cast<int>(extracted[i].points.size());
        rec.row_index = kept_images.size();

        for (const auto& pt : extracted[i].points) {
            local_buf.push_back(pt.x);
            local_buf.push_back(pt.y);
            local_buf.push_back(pt.scale);
            local_buf.push_back(pt.angle_rad);
            for (int d = 0; d < SIFT_DIM; ++d) {
                local_buf.push_back(pt.desc[d]);
            }
        }

        cur_start += static_cast<uint64_t>(rec.m);
        kept_images.push_back(std::move(rec));
        kept_is_train.push_back(pending[i].is_train ? 1 : 0);

        std::vector<LocalFeatureRow>().swap(extracted[i].points);
    }

    // Άμεση απελευθέρωση πινάκων εξαγωγής
    std::vector<ExtractedImageLocal>().swap(extracted);
    std::vector<uint8_t>().swap(read_ok);
    std::vector<PendingImage>().swap(pending);

    size_t eligible_distractors = (kept_images.size() >= hp_kept) ? (kept_images.size() - hp_kept) : 0;
    std::cout << "Εικόνες HPatches που κρατήθηκαν: " << hp_kept << "\n";
    std::cout << "Επιλέξιμοι distractors MIRFlickr: " << eligible_distractors
              << " (εξαιρέθηκαν " << dropped_distractors << " χωρίς σημεία SIFT)\n";
    std::cout << "Συνολικά αποθηκευμένα σημεία RootSIFT: " << cur_start << "\n";

    // 3. Εκπαίδευση λεξιλογίου BoVW ΜΟΝΟ στους RootSIFT του training
    auto t_train0 = Clock::now();
    std::vector<const float*> train_descs;
    for (size_t i = 0; i < kept_images.size(); ++i) {
        if (!kept_is_train[i]) continue;
        const auto& rec = kept_images[i];
        for (int p = 0; p < rec.m; ++p) {
            const float* ptr = local_buf.data() + (rec.start + static_cast<uint64_t>(p)) * LOCAL_ROW_FLOATS + 4;
            train_descs.push_back(ptr);
        }
    }
    std::cout << "Εκπαίδευση λεξιλογίου BoVW (V=" << V << ") σε " << train_descs.size() << " training RootSIFT σημεία...\n";
    std::vector<float> vocab = trainBoVWVocabulary(train_descs, V, seed);
    std::vector<const float*>().swap(train_descs);
    std::vector<uint8_t>().swap(kept_is_train);
    auto t_train1 = Clock::now();

    // 4. Κωδικοποίηση όλων των εικόνων σε L2-κανονικοποιημένα ιστογράμματα BoVW
    auto t_enc0 = Clock::now();
    std::vector<float> bovw_buf(kept_images.size() * static_cast<size_t>(V), 0.0f);

    #pragma omp parallel for schedule(dynamic, 16)
    for (size_t i = 0; i < kept_images.size(); ++i) {
        const auto& rec = kept_images[i];
        if (rec.m == 0) continue;
        const float* rows_ptr = local_buf.data() + rec.start * LOCAL_ROW_FLOATS;
        std::vector<float> hist = encodeBoVWL2(rows_ptr, rec.m, vocab, V);
        std::copy(hist.begin(), hist.end(), bovw_buf.begin() + i * static_cast<size_t>(V));
    }
    auto t_enc1 = Clock::now();

    // 5. Εγγραφή C++ cache αρχείων (images.tsv, local.f32, vocab.f32, bovw.f32)
    auto t_io0 = Clock::now();
    {
        std::ofstream tsv((fs::path(cache_dir) / "images.tsv").string());
        if (!tsv.is_open()) throw std::runtime_error("Αδυναμία εγγραφής images.tsv");
        for (const auto& rec : kept_images) {
            tsv << rec.id << '\t' << rec.path << '\t'
                << rec.width << '\t' << rec.height << '\t'
                << rec.start << '\t' << rec.m << '\n';
        }
    }
    writeFloat32File((fs::path(cache_dir) / "local.f32").string(), local_buf);
    std::vector<float>().swap(local_buf);

    writeFloat32File((fs::path(cache_dir) / "vocab.f32").string(), vocab);
    std::vector<float>().swap(vocab);

    writeFloat32File((fs::path(cache_dir) / "bovw.f32").string(), bovw_buf);
    std::vector<float>().swap(bovw_buf);
    auto t_io1 = Clock::now();

    // 6. Εκκίνηση Python για DINO v1
    auto t_dino0 = Clock::now();
    std::ostringstream py_cmd;
    py_cmd << "python3 neural.py dino"
           << " --cache " << shellQuote(cache_dir)
           << " --device " << shellQuote(device)
           << " --batch-size " << batch_size;
    std::cout << "Εκτέλεση: " << py_cmd.str() << "\n" << std::flush;
    runCommandChecked(py_cmd.str());
    auto t_dino1 = Clock::now();

    // Επαλήθευση dino.f32
    fs::path dino_path = fs::path(cache_dir) / "dino.f32";
    uint64_t expected_dino_bytes = static_cast<uint64_t>(kept_images.size()) * 384ULL * 4ULL;
    if (!fs::exists(dino_path) || fs::file_size(dino_path) != expected_dino_bytes) {
        throw std::runtime_error("Το dino.f32 δεν δημιουργήθηκε σωστά ή έχει λάθος μέγεθος.");
    }

    auto t_wall1 = Clock::now();

    std::cout << std::fixed << std::setprecision(2)
              << "\n=== Ολοκλήρωση verify prepare ===\n"
              << "RootSIFT extraction : " << elapsedMs(t_sift0, t_sift1) / 1000.0 << " s\n"
              << "BoVW vocab training : " << elapsedMs(t_train0, t_train1) / 1000.0 << " s\n"
              << "BoVW encoding       : " << elapsedMs(t_enc0, t_enc1) / 1000.0 << " s\n"
              << "Cache C++ I/O       : " << elapsedMs(t_io0, t_io1) / 1000.0 << " s\n"
              << "DINO v1 (Python)    : " << elapsedMs(t_dino0, t_dino1) / 1000.0 << " s\n"
              << "Total wall time     : " << elapsedMs(t_wall0, t_wall1) / 1000.0 << " s\n";

    return 0;
}

// ============================================================================
// Βοηθητική: Μετατροπή δεικτών (i, j) σε Match με συντεταγμένες από local.f32
// ============================================================================
static std::vector<Match> buildMatchesFromIndices(
    const std::vector<std::pair<int, int>>& indices,
    const CacheImageRecord& q_rec,
    const CacheImageRecord& t_rec,
    const std::vector<float>& local_buf
) {
    std::vector<Match> out;
    out.reserve(indices.size());
    for (const auto& pr : indices) {
        const float* qp = local_buf.data() + (q_rec.start + static_cast<uint64_t>(pr.first)) * LOCAL_ROW_FLOATS;
        const float* tp = local_buf.data() + (t_rec.start + static_cast<uint64_t>(pr.second)) * LOCAL_ROW_FLOATS;
        out.push_back({{static_cast<double>(qp[0]), static_cast<double>(qp[1])},
                       {static_cast<double>(tp[0]), static_cast<double>(tp[1])}});
    }
    return out;
}

// ============================================================================
// SUBCOMMAND 2: verify run
// ============================================================================
static int runExperiment(int argc, char* argv[]) {
    std::string cache_dir, split_path, set_name, out_dir;
    std::string mode = "retrieval";
    double rho = 0.8;
    double tau = 3.0;
    int T_max = 2000;
    double p_prob = 0.99;
    int adaptive = 1;
    unsigned int seed = 1;
    std::string device = "auto";

    // Retrieval params
    std::string repr;
    int D_req = -1;
    int C = 50;
    std::string method;
    int method_count = 0;

    int lsh_k = -1, lsh_L = -1;
    float lsh_w = -1.0f;
    bool has_k = false, has_L = false, has_w = false, has_probes = false, has_M = false;
    bool has_kclusters = false, has_nprobe = false, has_m = false, has_nbits = false;
    int hyp_probes = -1, hyp_M = -1;
    int ivf_kclusters = -1, ivf_nprobe = -1, ivf_m = -1, ivf_nbits = -1;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        auto needVal = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Λείπει τιμή για την παράμετρο " + flag);
            return argv[++i];
        };

        if (arg == "-cache") cache_dir = needVal(arg);
        else if (arg == "-split") split_path = needVal(arg);
        else if (arg == "-set") set_name = needVal(arg);
        else if (arg == "-out") out_dir = needVal(arg);
        else if (arg == "-mode") mode = needVal(arg);
        else if (arg == "-rho") rho = std::stod(needVal(arg));
        else if (arg == "-tau") tau = std::stod(needVal(arg));
        else if (arg == "-T") T_max = std::stoi(needVal(arg));
        else if (arg == "-p") p_prob = std::stod(needVal(arg));
        else if (arg == "-adaptive") adaptive = std::stoi(needVal(arg));
        else if (arg == "-seed") seed = static_cast<unsigned int>(std::stoul(needVal(arg)));
        else if (arg == "-device") device = needVal(arg);
        else if (arg == "-repr") repr = needVal(arg);
        else if (arg == "-D") D_req = std::stoi(needVal(arg));
        else if (arg == "-C") C = std::stoi(needVal(arg));
        else if (arg == "-exact") { method = "exact"; method_count++; }
        else if (arg == "-lsh") { method = "lsh"; method_count++; }
        else if (arg == "-hypercube") { method = "hypercube"; method_count++; }
        else if (arg == "-ivfflat") { method = "ivfflat"; method_count++; }
        else if (arg == "-ivfpq") { method = "ivfpq"; method_count++; }
        else if (arg == "-k") { lsh_k = std::stoi(needVal(arg)); has_k = true; }
        else if (arg == "-L") { lsh_L = std::stoi(needVal(arg)); has_L = true; }
        else if (arg == "-w") { lsh_w = std::stof(needVal(arg)); has_w = true; }
        else if (arg == "-probes") { hyp_probes = std::stoi(needVal(arg)); has_probes = true; }
        else if (arg == "-M") { hyp_M = std::stoi(needVal(arg)); has_M = true; }
        else if (arg == "-kclusters") { ivf_kclusters = std::stoi(needVal(arg)); has_kclusters = true; }
        else if (arg == "-nprobe") { ivf_nprobe = std::stoi(needVal(arg)); has_nprobe = true; }
        else if (arg == "-m") { ivf_m = std::stoi(needVal(arg)); has_m = true; }
        else if (arg == "-nbits") { ivf_nbits = std::stoi(needVal(arg)); has_nbits = true; }
        else throw std::runtime_error("Άγνωστη παράμετρος στο verify run: " + arg);
    }

    if (cache_dir.empty() || split_path.empty() || set_name.empty() || out_dir.empty()) {
        throw std::runtime_error("Στο verify run απαιτούνται: -cache, -split, -set, -out.");
    }
    if (set_name != "validation" && set_name != "test") {
        throw std::runtime_error("Το -set πρέπει να είναι validation ή test.");
    }
    if (mode != "retrieval" && mode != "fixed") {
        throw std::runtime_error("Το -mode πρέπει να είναι retrieval ή fixed.");
    }
    if (!(rho > 0.0 && rho < 1.0)) throw std::runtime_error("Απαιτείται 0 < rho < 1.");
    if (!(tau > 0.0)) throw std::runtime_error("Απαιτείται tau > 0.");
    if (T_max <= 0) throw std::runtime_error("Απαιτείται T > 0.");
    if (!(p_prob > 0.0 && p_prob < 1.0)) throw std::runtime_error("Απαιτείται 0 < p < 1.");
    if (adaptive != 0 && adaptive != 1) throw std::runtime_error("Απαιτείται adaptive 0 ή 1.");
    if (device != "auto" && device != "cpu" && device != "cuda") {
        throw std::runtime_error("Μη έγκυρο -device (auto, cpu, cuda).");
    }

    auto t_wall0 = Clock::now();
    fs::create_directories(out_dir);

    auto t_io0 = Clock::now();
    SplitSets split = loadSplitSets(split_path);
    const std::vector<std::string>& eval_seqs = (set_name == "validation") ? split.validation : split.test;

    std::vector<CacheImageRecord> images;
    std::unordered_map<std::string, size_t> id_to_idx;
    loadImagesTSV(cache_dir, images, id_to_idx);
    std::vector<float> local_buf = loadFloat32File((fs::path(cache_dir) / "local.f32").string());
    auto t_io1 = Clock::now();

    // ========================================================================
    // MODE: FIXED (115 προκαθορισμένα ζεύγη)
    // ========================================================================
    if (mode == "fixed") {
        std::vector<PairRecord> pairs;
        pairs.reserve(eval_seqs.size() * 5);
        for (const auto& seq : eval_seqs) {
            std::string qid = seq + "/1";
            for (int j = 2; j <= 6; ++j) {
                pairs.push_back({qid, seq + "/" + std::to_string(j), j - 1});
            }
        }

        std::string pairs_path = (fs::path(out_dir) / "pairs.tsv").string();
        std::string classic_path = (fs::path(out_dir) / "classic.tsv").string();
        std::string lg_path = (fs::path(out_dir) / "lg.tsv").string();
        writePairsTSV(pairs_path, pairs);

        std::vector<MatcherPairData> classic_data;
        classic_data.reserve(pairs.size());
        for (const auto& pr : pairs) {
            const auto& qrec = images.at(id_to_idx.at(pr.query_id));
            const auto& trec = images.at(id_to_idx.at(pr.target_id));

            auto tm0 = Clock::now();
            auto idx_matches = matchLocalLoweIndices(
                qrec.m > 0 ? local_buf.data() + qrec.start * LOCAL_ROW_FLOATS : nullptr, qrec.m,
                trec.m > 0 ? local_buf.data() + trec.start * LOCAL_ROW_FLOATS : nullptr, trec.m,
                rho
            );
            auto tm1 = Clock::now();

            MatcherPairData mpd;
            mpd.query_id = pr.query_id;
            mpd.target_id = pr.target_id;
            mpd.ms = elapsedMs(tm0, tm1);
            mpd.indices = std::move(idx_matches);
            classic_data.push_back(std::move(mpd));
        }
        writeMatcherTSV(classic_path, classic_data);

        std::ostringstream py_cmd;
        py_cmd << "python3 neural.py lightglue"
               << " --cache " << shellQuote(cache_dir)
               << " --device " << shellQuote(device)
               << " --pairs " << shellQuote(pairs_path)
               << " --out " << shellQuote(lg_path);
        runCommandChecked(py_cmd.str());

        auto classic_parsed = loadAndValidateMatcherTSV(classic_path, pairs, images, id_to_idx);
        std::vector<MatcherPairData>().swap(classic_data);
        auto lg_parsed = loadAndValidateMatcherTSV(lg_path, pairs, images, id_to_idx);

        auto evaluateFixedMatcher = [&](const std::vector<MatcherPairData>& mdata) {
            std::vector<FixedResultRow> rows;
            rows.reserve(mdata.size());

            for (size_t idx = 0; idx < mdata.size(); ++idx) {
                const auto& md = mdata[idx];
                const auto& qrec = images.at(id_to_idx.at(md.query_id));
                const auto& trec = images.at(id_to_idx.at(md.target_id));

                size_t slash = md.target_id.find('/');
                std::string j_str = (slash != std::string::npos) ? md.target_id.substr(slash + 1) : "2";
                fs::path h_path = fs::path(trec.path).parent_path() / ("H_1_" + j_str);
                Eigen::Matrix3d H_gt;
                if (!loadGroundTruthHomography(h_path.string(), H_gt)) {
                    throw std::runtime_error("Αδυναμία ανάγνωσης ground-truth ομογραφίας: " + h_path.string());
                }

                std::vector<Match> matches = buildMatchesFromIndices(md.indices, qrec, trec, local_buf);
                int M = static_cast<int>(matches.size());

                FixedResultRow row;
                row.query_id = md.query_id;
                row.target_id = md.target_id;
                row.matches = M;
                row.match_ms = md.ms;

                if (M > 0) {
                    row.gt_matches = countInliersUnderHomography(H_gt, matches, tau);
                    row.has_gt_frac = true;
                    row.gt_match_fraction = static_cast<double>(row.gt_matches) / static_cast<double>(M);
                }

                if (M >= 4) {
                    std::mt19937 rng(seed + static_cast<unsigned int>(idx));
                    auto tr0 = Clock::now();
                    VerificationResult vr = runRansacHomography(matches, tau, T_max, p_prob, adaptive == 1, rng);
                    auto tr1 = Clock::now();
                    row.ransac_ms = elapsedMs(tr0, tr1);

                    if (vr.valid) {
                        row.valid_H = 1;
                        row.inliers = vr.num_inliers;
                        row.has_est_frac = true;
                        row.est_match_fraction = static_cast<double>(vr.num_inliers) / static_cast<double>(M);

                        double cerr = 0.0;
                        if (computeCornerError(vr.H, H_gt, qrec.width, qrec.height, cerr)) {
                            row.has_corner = true;
                            row.corner_px = cerr;
                            row.success = (cerr < 5.0) ? 1 : 0;
                        }
                    }
                } else {
                    row.ransac_ms = 0.0;
                }

                rows.push_back(row);
            }
            return rows;
        };

        auto classic_rows = evaluateFixedMatcher(classic_parsed);
        std::vector<MatcherPairData>().swap(classic_parsed);
        auto lg_rows = evaluateFixedMatcher(lg_parsed);
        std::vector<MatcherPairData>().swap(lg_parsed);

        writeFixedResultsTSV((fs::path(out_dir) / "results-classic.tsv").string(), classic_rows);
        writeFixedResultsTSV((fs::path(out_dir) / "results-lg.tsv").string(), lg_rows);
        writeSummaryFixedTSV((fs::path(out_dir) / "summary-fixed.tsv").string(), set_name, classic_rows, lg_rows);

        auto t_wall1 = Clock::now();
        std::cout << std::fixed << std::setprecision(2)
                  << "Cache I/O: " << elapsedMs(t_io0, t_io1) / 1000.0 << " s | "
                  << "Total wall time: " << elapsedMs(t_wall0, t_wall1) / 1000.0 << " s\n";
        return 0;
    }

    // ========================================================================
    // MODE: RETRIEVAL
    // ========================================================================
    if (repr != "bovw" && repr != "dino") {
        throw std::runtime_error("Στο -mode retrieval απαιτείται -repr bovw ή -repr dino.");
    }
    if (D_req < 0) throw std::runtime_error("Στο -mode retrieval απαιτείται -D >= 0.");
    if (C < 10) throw std::runtime_error("Απαιτείται -C >= 10.");
    if (method_count != 1) {
        throw std::runtime_error("Δώστε ακριβώς μία μέθοδο: -exact, -lsh, -hypercube, -ivfflat ή -ivfpq.");
    }

    if (method == "lsh" && (!has_k || !has_L || !has_w || lsh_k <= 0 || lsh_L <= 0 || lsh_w <= 0.0f)) {
        throw std::runtime_error("Για -lsh απαιτούνται ρητά: -k, -L, -w (> 0).");
    }
    if (method == "hypercube" && (!has_k || !has_w || !has_probes || !has_M || lsh_k <= 0 || lsh_w <= 0.0f || hyp_probes <= 0 || hyp_M <= 0)) {
        throw std::runtime_error("Για -hypercube απαιτούνται ρητά: -k, -w, -probes, -M (> 0).");
    }
    if (method == "ivfflat") {
        if (!has_kclusters || !has_nprobe || ivf_kclusters <= 0 || ivf_nprobe < 1 || ivf_nprobe > ivf_kclusters) {
            throw std::runtime_error("Για -ivfflat απαιτούνται ρητά -kclusters, -nprobe με 1 <= nprobe <= kclusters.");
        }
    }
    if (method == "ivfpq") {
        if (!has_kclusters || !has_nprobe || !has_m || !has_nbits ||
            ivf_kclusters <= 0 || ivf_nprobe < 1 || ivf_nprobe > ivf_kclusters || ivf_m <= 0 || ivf_nbits <= 0) {
            throw std::runtime_error("Για -ivfpq απαιτούνται ρητά -kclusters, -nprobe, -m, -nbits.");
        }
    }

    auto t_repr0 = Clock::now();
    std::string repr_file = (repr == "bovw") ? "bovw.f32" : "dino.f32";
    std::vector<float> repr_buf = loadFloat32File((fs::path(cache_dir) / repr_file).string());
    if (images.empty() || (repr_buf.size() % images.size()) != 0) {
        throw std::runtime_error("Ασυμφωνία μεγέθους μεταξύ images.tsv και " + repr_file);
    }
    size_t dim = repr_buf.size() / images.size();
    if (repr == "dino" && dim != 384) {
        throw std::runtime_error("Αναμενόταν διάσταση 384 στο dino.f32, βρέθηκε " + std::to_string(dim));
    }
    if (method == "ivfpq" && (dim % static_cast<size_t>(ivf_m) != 0)) {
        throw std::runtime_error("Στο -ivfpq το -m=" + std::to_string(ivf_m) + " δεν διαιρεί τη διάσταση " + std::to_string(dim));
    }
    auto t_repr1 = Clock::now();

    auto getReprVec = [&](size_t row_idx) -> std::vector<float> {
        const float* p = repr_buf.data() + row_idx * dim;
        return std::vector<float>(p, p + dim);
    };

    std::vector<std::vector<float>> train_vectors;
    train_vectors.reserve(split.train.size() * 6);
    for (const auto& seq : split.train) {
        for (int j = 1; j <= 6; ++j) {
            size_t ridx = id_to_idx.at(seq + "/" + std::to_string(j));
            train_vectors.push_back(getReprVec(ridx));
        }
    }

    std::vector<std::string> query_ids;
    std::vector<std::vector<float>> query_vecs;
    std::vector<DatabaseImage> database;
    query_ids.reserve(eval_seqs.size());
    query_vecs.reserve(eval_seqs.size());

    for (const auto& seq : eval_seqs) {
        std::string qid = seq + "/1";
        query_ids.push_back(qid);
        query_vecs.push_back(getReprVec(id_to_idx.at(qid)));
        for (int j = 2; j <= 6; ++j) {
            std::string tid = seq + "/" + std::to_string(j);
            database.push_back({tid, getReprVec(id_to_idx.at(tid))});
        }
    }

    int added_distractors = 0;
    for (const auto& rec : images) {
        if (added_distractors >= D_req) break;
        if (rec.id.find('/') == std::string::npos) {
            database.push_back({rec.id, getReprVec(rec.row_index)});
            added_distractors++;
        }
    }

    // Απελευθέρωση repr_buf μόλις συγκροτηθούν τα διανύσματα
    std::vector<float>().swap(repr_buf);

    std::cout << "=== verify run (retrieval) ===\n"
              << "Set=" << set_name << " | Repr=" << repr << " (dim=" << dim << ") | Method=" << method
              << " | D_req=" << D_req << " (actual_distractors=" << added_distractors
              << ", DB=" << database.size() << ") | C=" << C << "\n";

    double index_train_ms = 0.0;
    double index_build_ms = 0.0;

    std::unique_ptr<LSH> lsh_idx;
    std::unique_ptr<Hypercube> hyp_idx;
    std::unique_ptr<IVFFlat> ivff_idx;
    std::unique_ptr<IVFPQ> ivfpq_idx;

    if (method == "lsh") {
        auto tb0 = Clock::now();
        lsh_idx = std::make_unique<LSH>(static_cast<int>(dim), lsh_L, lsh_k, lsh_w, seed);
        lsh_idx->build(database);
        auto tb1 = Clock::now();
        index_build_ms = elapsedMs(tb0, tb1);
    } else if (method == "hypercube") {
        auto tb0 = Clock::now();
        hyp_idx = std::make_unique<Hypercube>(static_cast<int>(dim), lsh_k, lsh_w, hyp_M, hyp_probes, seed);
        hyp_idx->build(database);
        auto tb1 = Clock::now();
        index_build_ms = elapsedMs(tb0, tb1);
    } else if (method == "ivfflat") {
        ivff_idx = std::make_unique<IVFFlat>(ivf_kclusters, ivf_nprobe, seed);
        auto tt0 = Clock::now();
        ivff_idx->train(train_vectors);
        auto tt1 = Clock::now();
        index_train_ms = elapsedMs(tt0, tt1);

        auto tb0 = Clock::now();
        ivff_idx->buildIndex(database);
        auto tb1 = Clock::now();
        index_build_ms = elapsedMs(tb0, tb1);
    } else if (method == "ivfpq") {
        ivfpq_idx = std::make_unique<IVFPQ>(ivf_kclusters, ivf_nprobe, ivf_m, ivf_nbits, seed);
        auto tt0 = Clock::now();
        ivfpq_idx->train(train_vectors);
        auto tt1 = Clock::now();
        index_train_ms = elapsedMs(tt0, tt1);

        auto tb0 = Clock::now();
        ivfpq_idx->buildIndex(database);
        auto tb1 = Clock::now();
        index_build_ms = elapsedMs(tb0, tb1);
    }

    std::vector<std::vector<float>>().swap(train_vectors);

    bool compute_ann_overlap = true;
    if (const char* env_ov = std::getenv("COMPUTE_ANN_OVERLAP")) {
        if (std::string(env_ov) == "0") compute_ann_overlap = false;
    }

    std::vector<std::vector<std::string>> q_cands(query_ids.size());
    std::vector<double> q_search_ms(query_ids.size(), 0.0);
    std::vector<double> q_ann_overlap(query_ids.size(), 1.0);
    std::vector<PairRecord> all_pairs;
    std::vector<std::pair<size_t, size_t>> q_pair_ranges(query_ids.size());

    for (size_t qi = 0; qi < query_ids.size(); ++qi) {
        auto ts0 = Clock::now();
        std::vector<std::string> cands;
        if (method == "exact") cands = exactSearch(query_vecs[qi], database, C);
        else if (method == "lsh") cands = lsh_idx->search(query_vecs[qi], database, C);
        else if (method == "hypercube") cands = hyp_idx->search(query_vecs[qi], database, C);
        else if (method == "ivfflat") cands = ivff_idx->search(query_vecs[qi], C);
        else if (method == "ivfpq") cands = ivfpq_idx->search(query_vecs[qi], C);
        auto ts1 = Clock::now();

        q_search_ms[qi] = elapsedMs(ts0, ts1);
        q_cands[qi] = std::move(cands);

        if (method == "exact" || !compute_ann_overlap) {
            q_ann_overlap[qi] = (method == "exact") ? 1.0 : -1.0;
        } else {
            auto exact_list = exactSearch(query_vecs[qi], database, C);
            if (exact_list.empty()) {
                q_ann_overlap[qi] = 1.0;
            } else {
                std::unordered_set<std::string> exact_set(exact_list.begin(), exact_list.end());
                size_t inter = 0;
                for (const auto& cid : q_cands[qi]) {
                    if (exact_set.count(cid)) inter++;
                }
                q_ann_overlap[qi] = static_cast<double>(inter) / static_cast<double>(exact_list.size());
            }
        }

        size_t start_p = all_pairs.size();
        for (size_t r = 0; r < q_cands[qi].size(); ++r) {
            all_pairs.push_back({query_ids[qi], q_cands[qi][r], static_cast<int>(r + 1)});
        }
        q_pair_ranges[qi] = {start_p, all_pairs.size()};
    }

    // Απελευθέρωση query_vecs & database μόλις ολοκληρωθεί η αναζήτηση
    std::vector<std::vector<float>>().swap(query_vecs);
    std::vector<DatabaseImage>().swap(database);
    lsh_idx.reset();
    hyp_idx.reset();
    ivff_idx.reset();
    ivfpq_idx.reset();

    std::string pairs_path = (fs::path(out_dir) / "pairs.tsv").string();
    std::string classic_path = (fs::path(out_dir) / "classic.tsv").string();
    std::string lg_path = (fs::path(out_dir) / "lg.tsv").string();
    writePairsTSV(pairs_path, all_pairs);

    std::vector<MatcherPairData> classic_data;
    classic_data.reserve(all_pairs.size());
    for (const auto& pr : all_pairs) {
        const auto& qrec = images.at(id_to_idx.at(pr.query_id));
        const auto& trec = images.at(id_to_idx.at(pr.target_id));

        auto tm0 = Clock::now();
        auto idx_matches = matchLocalLoweIndices(
            qrec.m > 0 ? local_buf.data() + qrec.start * LOCAL_ROW_FLOATS : nullptr, qrec.m,
            trec.m > 0 ? local_buf.data() + trec.start * LOCAL_ROW_FLOATS : nullptr, trec.m,
            rho
        );
        auto tm1 = Clock::now();

        MatcherPairData mpd;
        mpd.query_id = pr.query_id;
        mpd.target_id = pr.target_id;
        mpd.ms = elapsedMs(tm0, tm1);
        mpd.indices = std::move(idx_matches);
        classic_data.push_back(std::move(mpd));
    }
    writeMatcherTSV(classic_path, classic_data);
    std::vector<MatcherPairData>().swap(classic_data);

    std::ostringstream py_cmd;
    py_cmd << "python3 neural.py lightglue"
           << " --cache " << shellQuote(cache_dir)
           << " --device " << shellQuote(device)
           << " --pairs " << shellQuote(pairs_path)
           << " --out " << shellQuote(lg_path);
    runCommandChecked(py_cmd.str());

    auto classic_parsed = loadAndValidateMatcherTSV(classic_path, all_pairs, images, id_to_idx);
    auto lg_parsed = loadAndValidateMatcherTSV(lg_path, all_pairs, images, id_to_idx);

    std::vector<RetrievalResultRow> classic_res_rows, lg_res_rows;
    std::vector<QueryEvalRow> query_eval_rows;
    query_eval_rows.reserve(query_ids.size() * 2);

    auto runVerificationForMatcher = [&](
        const std::string& matcher_name,
        const std::vector<MatcherPairData>& mdata,
        std::vector<RetrievalResultRow>& out_res_rows
    ) {
        out_res_rows.reserve(all_pairs.size());

        for (size_t qi = 0; qi < query_ids.size(); ++qi) {
            const std::string& qid = query_ids[qi];
            size_t p_begin = q_pair_ranges[qi].first;
            size_t p_end = q_pair_ranges[qi].second;
            size_t num_c = p_end - p_begin;

            double r5_b = 0.0, r10_b = 0.0, ap10_b = 0.0, rec_C = 0.0;
            computeQueryRetrievalMetrics(qid, q_cands[qi], r5_b, r10_b, ap10_b, rec_C);

            double match_ms_sum = 0.0;
            std::vector<RetrievalResultRow> q_rows;
            q_rows.reserve(num_c);

            auto tv0 = Clock::now();
            for (size_t pidx = p_begin; pidx < p_end; ++pidx) {
                const auto& md = mdata[pidx];
                match_ms_sum += md.ms;

                const auto& qrec = images.at(id_to_idx.at(md.query_id));
                const auto& trec = images.at(id_to_idx.at(md.target_id));
                std::vector<Match> matches = buildMatchesFromIndices(md.indices, qrec, trec, local_buf);

                RetrievalResultRow rr;
                rr.query_id = md.query_id;
                rr.target_id = md.target_id;
                rr.rank_before = all_pairs[pidx].rank;
                rr.matches = static_cast<int>(matches.size());

                if (matches.size() >= 4) {
                    std::mt19937 rng(seed + static_cast<unsigned int>(pidx));
                    VerificationResult vr = runRansacHomography(matches, tau, T_max, p_prob, adaptive == 1, rng);
                    if (vr.valid) {
                        rr.valid_H = 1;
                        rr.inliers = vr.num_inliers;
                        rr.median_px = vr.median_error;
                    }
                }
                q_rows.push_back(rr);
            }

            std::sort(q_rows.begin(), q_rows.end(), [](const RetrievalResultRow& a, const RetrievalResultRow& b) {
                if (a.valid_H != b.valid_H) return a.valid_H > b.valid_H;
                if (a.valid_H == 1) {
                    if (a.inliers != b.inliers) return a.inliers > b.inliers;
                    if (a.median_px != b.median_px) return a.median_px < b.median_px;
                }
                return a.rank_before < b.rank_before;
            });
            auto tv1 = Clock::now();
            double verify_ms = elapsedMs(tv0, tv1);

            std::vector<std::string> after_ids;
            after_ids.reserve(num_c);
            for (size_t k = 0; k < q_rows.size(); ++k) {
                q_rows[k].rank_after = static_cast<int>(k + 1);
                after_ids.push_back(q_rows[k].target_id);
                out_res_rows.push_back(q_rows[k]);
            }

            double r5_a = 0.0, r10_a = 0.0, ap10_a = 0.0, rec_C_unused = 0.0;
            computeQueryRetrievalMetrics(qid, after_ids, r5_a, r10_a, ap10_a, rec_C_unused);

            QueryEvalRow qrow;
            qrow.query_id = qid;
            qrow.matcher = matcher_name;
            qrow.candidates = static_cast<int>(num_c);
            qrow.recall_C = rec_C;
            qrow.ann_overlap_C = q_ann_overlap[qi];
            qrow.r5_before = r5_b;
            qrow.r10_before = r10_b;
            qrow.ap10_before = ap10_b;
            qrow.r5_after = r5_a;
            qrow.r10_after = r10_a;
            qrow.ap10_after = ap10_a;
            qrow.search_ms = q_search_ms[qi];
            qrow.match_ms = match_ms_sum;
            qrow.verify_ms = verify_ms;
            qrow.total_ms = q_search_ms[qi] + match_ms_sum + verify_ms;
            query_eval_rows.push_back(qrow);
        }
    };

    runVerificationForMatcher("classic", classic_parsed, classic_res_rows);
    std::vector<MatcherPairData>().swap(classic_parsed);

    runVerificationForMatcher("lightglue", lg_parsed, lg_res_rows);
    std::vector<MatcherPairData>().swap(lg_parsed);

    writeRetrievalResultsTSV((fs::path(out_dir) / "results-classic.tsv").string(), classic_res_rows);
    writeRetrievalResultsTSV((fs::path(out_dir) / "results-lg.tsv").string(), lg_res_rows);
    writeQueriesTSV((fs::path(out_dir) / "queries.tsv").string(), query_eval_rows);

    auto printSummary = [&](const std::string& mname) {
        double r5b = 0, r10b = 0, apb = 0, r5a = 0, r10a = 0, apa = 0, recC = 0, ov = 0;
        double sms = 0, mms = 0, vms = 0, tms = 0;
        int cnt = 0, ov_cnt = 0, fewer = 0;
        for (const auto& q : query_eval_rows) {
            if (q.matcher != mname) continue;
            cnt++;
            if (q.candidates < C) fewer++;
            r5b += q.r5_before; r10b += q.r10_before; apb += q.ap10_before;
            r5a += q.r5_after;  r10a += q.r10_after;  apa += q.ap10_after;
            recC += q.recall_C;
            if (q.ann_overlap_C >= 0.0) { ov += q.ann_overlap_C; ov_cnt++; }
            sms += q.search_ms; mms += q.match_ms; vms += q.verify_ms; tms += q.total_ms;
        }
        if (cnt == 0) return;
        std::cout << std::fixed << std::setprecision(4)
                  << "[" << mname << "] "
                  << "Before(R5/R10/mAP)=" << r5b/cnt << "/" << r10b/cnt << "/" << apb/cnt
                  << " | After(R5/R10/mAP)=" << r5a/cnt << "/" << r10a/cnt << "/" << apa/cnt
                  << " | Rec@C=" << recC/cnt
                  << " | Ov@C=" << (ov_cnt > 0 ? ov/ov_cnt : -1.0)
                  << " | <C=" << fewer
                  << " | ms(s/m/v/tot)=" << sms/cnt << "/" << mms/cnt << "/" << vms/cnt << "/" << tms/cnt << "\n";
    };

    auto t_wall1 = Clock::now();
    std::cout << "\n--- Σύνοψη Retrieval (" << set_name << ", " << repr << ", " << method << ", D=" << D_req << ", C=" << C << ") ---\n";
    printSummary("classic");
    printSummary("lightglue");
    std::cout << std::fixed << std::setprecision(2)
              << "Costs: IO=" << (elapsedMs(t_io0, t_io1) + elapsedMs(t_repr0, t_repr1)) << " ms"
              << " | IndexTrain=" << index_train_ms << " ms"
              << " | IndexBuild=" << index_build_ms << " ms"
              << " | Wall=" << elapsedMs(t_wall0, t_wall1) / 1000.0 << " s\n";

    return 0;
}

int main(int argc, char* argv[]) {
    int cv_threads = 4;
    if (const char* env_t = std::getenv("OPENCV_THREADS")) {
        try {
            int v = std::stoi(env_t);
            if (v > 0) cv_threads = v;
        } catch (...) {}
    }
    cv::setNumThreads(cv_threads);

    try {
        if (argc < 2) {
            std::cerr << "Χρήση:\n"
                      << "  ./verify prepare -hp <dir> -mir <dir> -split <file> -cache <dir> [-S 500] [-vocab 256] [-seed 1] [-device auto] [-batch-size 32]\n"
                      << "  ./verify run -cache <dir> -split <file> -set <validation|test> -out <dir> [-mode retrieval|fixed] ...\n";
            return 1;
        }
        std::string subcmd = argv[1];
        if (subcmd == "prepare") return runPrepare(argc, argv);
        if (subcmd == "run") return runExperiment(argc, argv);

        std::cerr << "Άγνωστη υποεντολή: " << subcmd << " (χρησιμοποιήστε prepare ή run)\n";
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "Σφάλμα: " << ex.what() << "\n";
        return 1;
    }
}