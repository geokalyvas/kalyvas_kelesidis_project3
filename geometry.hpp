#ifndef GEOMETRY_HPP
#define GEOMETRY_HPP

#define EIGEN_DONT_PARALLELIZE
#include <Eigen/Dense>
#include <vector>
#include <string>
#include <random>
#include <utility>

struct Point2D {
    double x = 0.0;
    double y = 0.0;
};

struct Match {
    Point2D p_q;
    Point2D p_c;
};

struct VerificationResult {
    bool valid = false;
    int num_matches = 0;
    int num_inliers = 0;
    double median_error = -1.0; // -1.0 => NA
    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
};

// Αντιστοίχιση RootSIFT από local.f32 (stride=132 floats) με κριτήριο Lowe -> επιστρέφει δείκτες (i, j)
std::vector<std::pair<int, int>> matchLocalLoweIndices(
    const float* q_local_rows,
    int nq,
    const float* c_local_rows,
    int nc,
    double rho
);

// Έλεγχος εκφυλισμένης τετράδας (διπλότυπα, συνευθειακές τριάδες, προσανατολισμός)
bool isDegenerate4(const Point2D q[4], const Point2D c[4]);

// Έλεγχος περατότητας και αριθμητικής αντιστρεψιμότητας πίνακα H
bool isValidHomography(const Eigen::Matrix3d& H);

// Κανονικοποιημένος αλγόριθμος DLT με SVD (ακρίβεια double)
bool computeNormalizedDLT(
    const std::vector<Point2D>& src,
    const std::vector<Point2D>& dst,
    Eigen::Matrix3d& H_out
);

// RANSAC 4 σημείων με προαιρετικό adaptive stopping + refit στα inliers + επανέλεγχο όλων των M
VerificationResult runRansacHomography(
    const std::vector<Match>& matches,
    double tau,
    int T_max,
    double p,
    bool adaptive,
    std::mt19937& rng
);

// Μέτρηση αντιστοιχίσεων με σφάλμα επαναπροβολής < tau υπό δοσμένη ομογραφία H (π.χ. H_GT)
int countInliersUnderHomography(
    const Eigen::Matrix3d& H,
    const std::vector<Match>& matches,
    double tau
);

// Φόρτωση ground-truth ομογραφίας H_1_j από HPatches
bool loadGroundTruthHomography(const std::string& filepath, Eigen::Matrix3d& H_gt);

// Μέση απόσταση προβολής των 4 γωνιών της I1 υπό H_est και H_gt
bool computeCornerError(
    const Eigen::Matrix3d& H_est,
    const Eigen::Matrix3d& H_gt,
    int img_width,
    int img_height,
    double& out_error
);

#endif // GEOMETRY_HPP