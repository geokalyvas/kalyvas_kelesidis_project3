# Κ23γ — 3η Προγραμματιστική Εργασία: Αναζήτηση Εικόνων με DINO v1 και LightGlue

Υλοποίηση συστήματος ανάκτησης εικόνων και γεωμετρικής επαλήθευσης σε **C++17** (`verify`) και **Python** (`neural.py`) για τη συγκριτική αξιολόγηση τεσσάρων συνδυασμών:
- **Σύστημα A:** BoVW (RootSIFT, $\ell_2$) + Κλασικός matcher (Lowe ratio test)
- **Σύστημα B:** BoVW (RootSIFT, $\ell_2$) + LightGlue (`features="sift"`)
- **Σύστημα C:** DINO v1 (`dino_vits16`, $\ell_2$ CLS) + Κλασικός matcher
- **Σύστημα D:** DINO v1 (`dino_vits16`, $\ell_2$ CLS) + LightGlue (`features="sift"`)

Η εκτίμηση ομογραφίας υλοποιείται εξ ολοκλήρου ιδιόχειρα σε C++ (κανονικοποιημένος αλγόριθμος DLT με SVD σε ακρίβεια `double` και RANSAC 4 σημείων με adaptive stopping και επανεκτίμηση στα τελικά inliers).

---

## 1. Περιβάλλον Εκτέλεσης & Υλικό

Όλα τα πειράματα (προετοιμασία, validation, test και μετρήσεις νέου ερωτήματος) εκτελέστηκαν στο ίδιο μηχάνημα (WSL2 / Ubuntu 24.04):
- **CPU:** 12th Gen Intel Core i5-1235U (6 πυρήνες / 12 νήματα)
- **GPU:** Δεν χρησιμοποιήθηκε (`-device cpu`, εκτέλεση σε CPU)
- **Μνήμη RAM:** 15 GiB
- **Μεταγλωττιστής & Βιβλιοθήκες C++:** `g++ 13.3.0` (`-std=c++17 -O3 -march=native -fopenmp`), `OpenCV 4.6.0`, `Eigen 3.4.0`
- **Python & Deep Learning:** `Python 3.12.3`, `PyTorch 2.15.0+cpu`, `Torchvision 0.29.2+cpu`, `Pillow`, `NumPy`

---

## 2. Προέλευση & Εκδόσεις Προεκπαιδευμένων Βαρών

Χρησιμοποιούνται αποκλειστικά τα επίσημα προεκπαιδευμένα μοντέλα χωρίς επανεκπαίδευση:
- **DINO v1 (Meta AI Research):** `torch.hub.load("facebookresearch/dino:main", "dino_vits16")`
  - Αρχείο βαρών: `dino_deitsmall16_pretrain.pth` (`https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth`)
  - Προεπεξεργασία: RGB, απευθείας αλλαγή μεγέθους σε `256x256` με δικυβική παρεμβολή (`InterpolationMode.BICUBIC`) χωρίς περικοπή, κανονικοποίηση ImageNet (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`), $\ell_2$-κανονικοποιημένο διάνυσμα CLS 384 διαστάσεων.
- **LightGlue (ETH Zurich CVG):** `git+https://github.com/cvg/LightGlue.git`, `LightGlue(features="sift")`
  - Αρχείο βαρών: `sift_lightglue_v0-1_arxiv.pth` (`https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/sift_lightglue.pth`)
  - Κατώφλι φιλτραρίσματος (προεπιλογή): `filter_threshold = 0.1`
  - Είσοδος: τα ίδια σημεία (`keypoints`, `scales = cv::KeyPoint::size`, `oris = deg2rad(angle)`, `image_size = (W, H)`) και οι ίδιοι 128-διάστατοι περιγραφείς RootSIFT από το `cache/local.f32`.

---

## 3. Εγκατάσταση & Μεταγλώττιση

### Απαιτούμενα πακέτα συστήματος (Ubuntu / WSL)
```bash
sudo apt update
sudo apt install -y build-essential pkg-config libopencv-dev libeigen3-dev python3-venv python3-pip
```

### Περιβάλλον Python (`.venv`)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install pillow numpy matplotlib
pip install git+[https://github.com/cvg/LightGlue.git](https://github.com/cvg/LightGlue.git)
```
*(Για συστήματα με NVIDIA CUDA, αντικαταστήστε το URL της PyTorch με `https://download.pytorch.org/whl/cu121`.)*

### Μεταγλώττιση C++
```bash
make clean && make
```
Παράγεται το εκτελέσιμο `./verify` με 0 warnings / 0 errors.

---

## 4. Παράμετροι & Ρυθμίσεις Πειραμάτων

- **Δεδομένα & Distractors:** HPatches (70 train, 23 validation, 23 test ακολουθίες) και MIRFlickr-25K. Για `D = 25000`, ο πραγματικός αριθμός επιλέξιμων distractors είναι **24.985** (εξαιρέθηκαν 15 εικόνες χωρίς σημεία SIFT). Χρησιμοποιούνται τα ίδια IDs σε ίδια σειρά για όλα τα συστήματα.
- **Εξαγωγή χαρακτηριστικών (`verify prepare`):** `-S 500` (μέγιστο 500 RootSIFT σημεία ανά εικόνα), `-vocab 256` (εκπαίδευση K-means μόνο στα 206.122 training RootSIFT σημεία), `-batch-size 32`, `-seed 1`.
- **Matching & Γεωμετρική επαλήθευση:** Classic matcher `-rho 0.8`, LightGlue `filter_threshold = 0.1`, RANSAC `-tau 3` px, `-T 2000`, `-p 0.99`, `-adaptive 1`, `-seed 1`.
- **Ευρετήρια (επιλογή στο validation, εκπαίδευση codebooks μόνο στις 420 training εικόνες):**
  - **Exact:** `-exact` (εξαντλητική ευκλείδεια αναζήτηση, ισοβαθμίες με `(distance, image_id)`)
  - **LSH:** `-lsh -k 4 -L 8 -w 2.5`
  - **Hypercube:** `-hypercube -k 8 -w 2.5 -probes 30 -M 2000` (επίσκεψη κατά αύξουσα απόσταση Hamming)
  - **IVFFlat:** `-ivfflat -kclusters 32 -nprobe 8`
  - **IVFPQ:** `-ivfpq -kclusters 32 -nprobe 8 -m 32 -nbits 6`

### Τρόπος Χρονομέτρησης
- **C++ (`search_ms`, classic `match_ms`, `verify_ms`, κόστη I/O & κατασκευής):** `std::chrono::high_resolution_clock`. Ο υπολογισμός `ann_overlap_C` γίνεται εκτός χρονομέτρησης της αναζήτησης.
- **Python (`lg.tsv` per-pair `match_ms`, DINO extraction):** `time.perf_counter()` μετά από 3 δοκιμαστικές κλήσεις (warmup). Όταν εκτελείται σε CUDA, καλείται `torch.cuda.synchronize()` πριν και μετά τη χρονομέτρηση.
- **Κόστος νέου ερωτήματος (μέσος όρος στα 23 test queries, single-thread):** Ανάγνωση + RootSIFT = `171.64 ms`, BoVW encoding = `4.84 ms` (σύνολο A/B = `176.48 ms`), Ανάγνωση + Resize + DINO v1 = `96.64 ms` (σύνολο C/D = `268.28 ms`).

---

## 5. Αναπαραγωγή Πειραμάτων

Ενεργοποιήστε πρώτα το Python περιβάλλον (`source .venv/bin/activate`) και βεβαιωθείτε ότι οι φάκελοι `hpatches/` και `mirflickr/` (ή symlinks προς αυτούς) βρίσκονται στον ριζικό κατάλογο.

### 1. Προετοιμασία χαρακτηριστικών (μία φορά)
```bash
./verify prepare -hp hpatches -mir mirflickr -split split.txt \
  -cache cache -S 500 -vocab 256 -seed 1 -device auto -batch-size 32
```

### 2. Σύγκριση matchers σε προκαθορισμένα ζεύγη (`fixed`)
```bash
./verify run -cache cache -split split.txt -set validation -mode fixed \
  -rho 0.8 -tau 3 -T 2000 -p 0.99 -adaptive 1 -seed 1 -device auto -out runs/val/fixed-val

./verify run -cache cache -split split.txt -set test -mode fixed \
  -rho 0.8 -tau 3 -T 2000 -p 0.99 -adaptive 1 -seed 1 -device auto -out runs/test/fixed-test
```

### 3. Ενδεικτικές εντολές ανάκτησης (`retrieval`)
```bash
# DINO + IVFFlat (D=10000, C=50)
./verify run -cache cache -split split.txt -set test -mode retrieval \
  -repr dino -D 10000 -ivfflat -kclusters 32 -nprobe 8 -C 50 \
  -rho 0.8 -tau 3 -T 2000 -p 0.99 -adaptive 1 -seed 1 -device auto -out runs/test/dino_ivfflat_D10000_C50

# BoVW + IVFPQ (D=25000, C=50)
./verify run -cache cache -split split.txt -set test -mode retrieval \
  -repr bovw -D 25000 -ivfpq -kclusters 32 -nprobe 8 -m 32 -nbits 6 -C 50 \
  -rho 0.8 -tau 3 -T 2000 -p 0.99 -adaptive 1 -seed 1 -device auto -out runs/test/bovw_ivfpq_D25000_C50
```

### 4. Πλήρης αυτοματοποιημένη αναπαραγωγή όλων των πειραμάτων & συγκεντρωτικών TSV
```bash
./test_all.sh           # Γρήγορος έλεγχος όλων των modules & επικύρωση TSV (50 distractors)
./run_validation.sh     # Προετοιμασία (αν λείπει), fixed-val, tuning ευρετηρίων & C in {20,50,100}
./run_test.sh           # fixed-test, όλα τα D in {1000,5000,10000,25000}, C in {20,50,100} & TSV
```

---

## 6. Δομή Αποθετηρίου & Αριθμητικά Αποτελέσματα

- `main.cpp`, `image_processing.{hpp,cpp}`, `geometry.{hpp,cpp}`, `evaluation.{hpp,cpp}`: πυρήνας C++ (`verify`)
- `search_methods.{hpp,cpp}`, `lsh.{hpp,cpp}`, `hypercube.{hpp,cpp}`, `ivfflat.{hpp,cpp}`, `ivfpq.{hpp,cpp}`: ευρετήρια αναζήτησης
- `neural.py`: εξαγωγή DINO v1 και αντιστοίχιση LightGlue
- `Makefile`, `split.txt`, `test_all.sh`, `run_validation.sh`, `run_test.sh`, `summarize_results.py`
- `results_summary/`: συγκεντρωτικά αριθμητικά αποτελέσματα (`summary_validation.tsv`, `summary_test_all.tsv`, `summary_test_illum.tsv`, `summary_test_view.tsv`, `summary-fixed-val.tsv`, `summary-fixed-test.tsv`) και απεικονίσεις (`fig_success.png`, `fig_failure.png`).