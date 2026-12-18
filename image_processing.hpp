#ifndef IMAGE_PROCESSING_HPP
#define IMAGE_PROCESSING_HPP

#include <string>
#include <vector>
#include <cstdint>

constexpr int SIFT_DIM = 128;
constexpr int LOCAL_ROW_FLOATS = 132; // x, y, scale, angle_rad + 128 RootSIFT

struct LocalFeatureRow {
    float x;
    float y;
    float scale;
    float angle_rad;
    float desc[SIFT_DIM];
};

struct ExtractedImageLocal {
    int width = 0;
    int height = 0;
    std::vector<LocalFeatureRow> points; // έως S έγκυρα RootSIFT σημεία
};

// Εξαγωγή έως max_points SIFT σημείων, απόρριψη μηδενικών, μετατροπή σε RootSIFT
bool extractRootSIFT(
    const std::string& image_path,
    int max_points,
    ExtractedImageLocal& out
);

// Εκπαίδευση οπτικού λεξιλογίου K-means (V κέντρα x 128) μόνο σε training RootSIFT
std::vector<float> trainBoVWVocabulary(
    const std::vector<const float*>& train_descs,
    int V,
    unsigned int seed,
    int max_iters = 50
);

// Κωδικοποίηση εικόνας σε L2-κανονικοποιημένο ιστόγραμμα BoVW μεγέθους V
std::vector<float> encodeBoVWL2(
    const float* local_rows,
    int num_points,
    const std::vector<float>& vocab,
    int V
);

#endif // IMAGE_PROCESSING_HPP