#include "image_processing.hpp"
#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>
#include <cmath>
#include <algorithm>
#include <random>
#include <limits>
#include <stdexcept>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

bool extractRootSIFT(
    const std::string& image_path,
    int max_points,
    ExtractedImageLocal& out
) {
    out.width = 0;
    out.height = 0;
    out.points.clear();

    cv::Mat img = cv::imread(image_path, cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
        return false;
    }
    out.width = img.cols;
    out.height = img.rows;

    // Αφήνουμε την OpenCV να υπολογίσει όλα τα σημεία ,
    // και έπειτα κάνουμε εμείς αυστηρό φιλτράρισμα/αποκοπή στα max_points με βάση το response.
    int req = (max_points > 0) ? max_points : 0;
    cv::Ptr<cv::SIFT> sift = cv::SIFT::create(req);

    std::vector<cv::KeyPoint> kps;
    cv::Mat descs;
    sift->detectAndCompute(img, cv::noArray(), kps, descs);

    if (kps.empty() || descs.empty() || descs.cols != SIFT_DIM) {
        return true; // Έγκυρη ανάγνωση εικόνας, 0 σημεία
    }

    if (descs.type() != CV_32F) {
        descs.convertTo(descs, CV_32F);
    }

    struct RawItem {
        float response;
        LocalFeatureRow row;
    };

    std::vector<RawItem> valid;
    valid.reserve(kps.size());

    const double deg2rad = M_PI / 180.0;
    for (int i = 0; i < descs.rows; ++i) {
        const float* d = descs.ptr<float>(i);
        double l1 = 0.0;
        for (int c = 0; c < SIFT_DIM; ++c) {
            if (d[c] > 0.0f) l1 += static_cast<double>(d[c]);
        }
        // Απόρριψη μηδενικής γραμμής μαζί με το αντίστοιχο σημείο
        if (l1 <= 1e-12 || !std::isfinite(l1)) {
            continue;
        }

        RawItem item;
        item.response = kps[i].response;
        item.row.x = kps[i].pt.x;
        item.row.y = kps[i].pt.y;
        item.row.scale = kps[i].size;
        double ang = (kps[i].angle >= 0.0f) ? (static_cast<double>(kps[i].angle) * deg2rad) : 0.0;
        item.row.angle_rad = static_cast<float>(ang);

        double l2_sq = 0.0;
        for (int c = 0; c < SIFT_DIM; ++c) {
            double v = (d[c] > 0.0f) ? std::sqrt(static_cast<double>(d[c]) / l1) : 0.0;
            item.row.desc[c] = static_cast<float>(v);
            l2_sq += v * v;
        }
        if (l2_sq <= 1e-12 || !std::isfinite(l2_sq)) {
            continue;
        }
        float inv_l2 = static_cast<float>(1.0 / std::sqrt(l2_sq));
        for (int c = 0; c < SIFT_DIM; ++c) {
            item.row.desc[c] *= inv_l2;
        }

        valid.push_back(item);
    }

    // Ντετερμινιστική ταξινόμηση κατά φθίνον response και αποκοπή στα max_points
    std::sort(valid.begin(), valid.end(), [](const RawItem& a, const RawItem& b) {
        if (a.response != b.response) return a.response > b.response;
        if (a.row.x != b.row.x) return a.row.x < b.row.x;
        if (a.row.y != b.row.y) return a.row.y < b.row.y;
        if (a.row.scale != b.row.scale) return a.row.scale < b.row.scale;
        return a.row.angle_rad < b.row.angle_rad;
    });

    if (max_points > 0 && static_cast<int>(valid.size()) > max_points) {
        valid.resize(static_cast<size_t>(max_points));
    }

    out.points.reserve(valid.size());
    for (const auto& it : valid) {
        out.points.push_back(it.row);
    }
    return true;
}

static inline float distSq128(const float* a, const float* b) {
    float s = 0.0f;
    for (int d = 0; d < SIFT_DIM; ++d) {
        float diff = a[d] - b[d];
        s += diff * diff;
    }
    return s;
}

std::vector<float> trainBoVWVocabulary(
    const std::vector<const float*>& train_descs,
    int V,
    unsigned int seed,
    int max_iters
) {
    const size_t N = train_descs.size();
    if (V <= 0 || N < static_cast<size_t>(V)) {
        throw std::runtime_error("trainBoVWVocabulary: ανεπαρκή training RootSIFT σημεία για V=" + std::to_string(V));
    }

    std::mt19937 rng(seed);
    std::vector<size_t> perm(N);
    for (size_t i = 0; i < N; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<float> centroids(static_cast<size_t>(V) * SIFT_DIM, 0.0f);
    for (int k = 0; k < V; ++k) {
        std::copy(train_descs[perm[k]], train_descs[perm[k]] + SIFT_DIM, &centroids[static_cast<size_t>(k) * SIFT_DIM]);
    }

    std::vector<int> assign(N, -1);
    std::vector<double> sums(static_cast<size_t>(V) * SIFT_DIM, 0.0);
    std::vector<size_t> counts(static_cast<size_t>(V), 0);

    for (int iter = 0; iter < max_iters; ++iter) {
        size_t changes = 0;

        #pragma omp parallel for reduction(+:changes) schedule(static)
        for (size_t i = 0; i < N; ++i) {
            const float* pt = train_descs[i];
            float best_d = std::numeric_limits<float>::max();
            int best_k = 0;
            for (int k = 0; k < V; ++k) {
                float d = distSq128(pt, &centroids[static_cast<size_t>(k) * SIFT_DIM]);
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

        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);

        for (size_t i = 0; i < N; ++i) {
            int k = assign[i];
            counts[k]++;
            double* dst = &sums[static_cast<size_t>(k) * SIFT_DIM];
            const float* pt = train_descs[i];
            for (int d = 0; d < SIFT_DIM; ++d) {
                dst[d] += static_cast<double>(pt[d]);
            }
        }

        std::uniform_int_distribution<size_t> rdist(0, N - 1);
        for (int k = 0; k < V; ++k) {
            float* cptr = &centroids[static_cast<size_t>(k) * SIFT_DIM];
            if (counts[k] > 0) {
                double inv = 1.0 / static_cast<double>(counts[k]);
                const double* sptr = &sums[static_cast<size_t>(k) * SIFT_DIM];
                for (int d = 0; d < SIFT_DIM; ++d) {
                    cptr[d] = static_cast<float>(sptr[d] * inv);
                }
            } else {
                const float* rp = train_descs[rdist(rng)];
                std::copy(rp, rp + SIFT_DIM, cptr);
            }
        }
    }

    return centroids;
}

std::vector<float> encodeBoVWL2(
    const float* local_rows,
    int num_points,
    const std::vector<float>& vocab,
    int V
) {
    std::vector<float> hist(static_cast<size_t>(V), 0.0f);
    if (num_points <= 0 || V <= 0) return hist;

    for (int i = 0; i < num_points; ++i) {
        const float* desc = local_rows + static_cast<size_t>(i) * LOCAL_ROW_FLOATS + 4;
        float best_d = std::numeric_limits<float>::max();
        int best_k = 0;
        for (int k = 0; k < V; ++k) {
            float d = distSq128(desc, &vocab[static_cast<size_t>(k) * SIFT_DIM]);
            if (d < best_d) {
                best_d = d;
                best_k = k;
            }
        }
        hist[best_k] += 1.0f;
    }

    // L2-κανονικοποίηση σε κάθε μη μηδενικό ιστόγραμμα
    double l2_sq = 0.0;
    for (int k = 0; k < V; ++k) {
        l2_sq += static_cast<double>(hist[k]) * static_cast<double>(hist[k]);
    }
    if (l2_sq > 0.0) {
        float inv = static_cast<float>(1.0 / std::sqrt(l2_sq));
        for (int k = 0; k < V; ++k) {
            hist[k] *= inv;
        }
    }
    return hist;
}