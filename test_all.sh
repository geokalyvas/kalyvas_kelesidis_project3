#!/bin/bash
set -euo pipefail

THREADS="${THREADS:-4}"
export OMP_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export TORCH_NUM_THREADS="$THREADS"

echo "============================================================"
echo "  ΠΛΗΡΗΣ ΑΥΤΟΜΑΤΟΠΟΙΗΜΕΝΟΣ ΕΛΕΓΧΟΣ 3ης ΕΡΓΑΣΙΑΣ (SMOKE TEST)"
echo "============================================================"

# 0. Έλεγχος ενεργού Python περιβάλλοντος
python3 -c "import torch, torchvision, PIL, numpy; from lightglue import LightGlue; print('[OK] Python deps | PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"

# 1. Καθαρή μεταγλώττιση
echo ""
echo ">>> [1/6] Μεταγλώττιση (make clean && make)..."
make clean && make

# 2. Προετοιμασία μικρού dataset (HPatches + 50 distractors) για γρήγορο έλεγχο
echo ""
echo ">>> [2/6] Προετοιμασία 50 distractors για smoke test..."
rm -rf mir_smoke cache_smoke runs_smoke
mkdir -p mir_smoke
count=0
for f in mirflickr/*; do
    [ -f "$f" ] || continue
    ln -sf "$(pwd)/$f" "mir_smoke/$(basename "$f")"
    count=$((count + 1))
    if [ "$count" -ge 50 ]; then
        break
    fi
done
echo "Δημιουργήθηκαν $count symlinks στο mir_smoke."

# 3. Έλεγχος verify prepare
echo ""
echo ">>> [3/6] Εκτέλεση verify prepare..."
./verify prepare -hp hpatches -mir mir_smoke -split split.txt \
    -cache cache_smoke -S 500 -vocab 256 -seed 1 -device auto -batch-size 32

# 4. Έλεγχος verify run -mode fixed
echo ""
echo ">>> [4/6] Εκτέλεση verify run -mode fixed (validation)..."
./verify run -cache cache_smoke -split split.txt -set validation -mode fixed \
    -rho 0.8 -tau 3 -T 2000 -p 0.99 -adaptive 1 -seed 1 -device auto -out runs_smoke/fixed-val

# 5. Έλεγχος verify run -mode retrieval (όλα τα 5 ευρετήρια + BoVW & DINO)
echo ""
echo ">>> [5/6] Εκτέλεση verify run -mode retrieval (BoVW & DINO, 5 ευρετήρια)..."
COMMON_ARGS=(
    -cache cache_smoke -split split.txt -set validation -mode retrieval
    -D 50 -C 20 -rho 0.8 -tau 3 -T 2000 -p 0.99 -adaptive 1 -seed 1 -device auto
)

./verify run "${COMMON_ARGS[@]}" -repr bovw -exact -out runs_smoke/bovw-exact
./verify run "${COMMON_ARGS[@]}" -repr dino -exact -out runs_smoke/dino-exact
./verify run "${COMMON_ARGS[@]}" -repr bovw -lsh -k 4 -L 5 -w 1.0 -out runs_smoke/bovw-lsh
./verify run "${COMMON_ARGS[@]}" -repr dino -hypercube -k 6 -w 1.0 -probes 10 -M 100 -out runs_smoke/dino-hyp
./verify run "${COMMON_ARGS[@]}" -repr bovw -ivfflat -kclusters 16 -nprobe 5 -out runs_smoke/bovw-ivfflat
./verify run "${COMMON_ARGS[@]}" -repr dino -ivfpq -kclusters 16 -nprobe 5 -m 16 -nbits 6 -out runs_smoke/dino-ivfpq

# 6. Αρνητικά tests (έλεγχος ότι απορρίπτονται λάθος flags)
echo ""
echo ">>> [6/6] Έλεγχος αρνητικών περιπτώσεων & επικύρωση όλων των TSV..."

expect_fail() {
    local desc="$1"
    shift
    if "$@" >/dev/null 2>&1; then
        echo "[FAIL] Έπρεπε να αποτύχει: $desc"
        exit 1
    else
        echo "[OK] Απορρίφθηκε σωστά: $desc"
    fi
}

expect_fail "ivfflat με nprobe > kclusters" \
    ./verify run "${COMMON_ARGS[@]}" -repr dino -ivfflat -kclusters 8 -nprobe 10 -out runs_smoke/bad1
expect_fail "ivfpq με m που δεν διαιρεί το 384" \
    ./verify run "${COMMON_ARGS[@]}" -repr dino -ivfpq -kclusters 8 -nprobe 2 -m 7 -nbits 4 -out runs_smoke/bad2
expect_fail "lsh χωρίς -w" \
    ./verify run "${COMMON_ARGS[@]}" -repr bovw -lsh -k 4 -L 5 -out runs_smoke/bad3
expect_fail "C < 10" \
    ./verify run -cache cache_smoke -split split.txt -set validation -mode retrieval -repr dino -D 50 -exact -C 5 -out runs_smoke/bad4

# Python validator για ΟΛΑ τα αρχεία της cache & των runs_smoke
python3 - << 'PYEOF'
import os

def check_exists(p):
    assert os.path.isfile(p), f"Λείπει αρχείο: {p}"

# 1. Έλεγχος cache_smoke
for fn in ["images.tsv", "local.f32", "vocab.f32", "bovw.f32", "dino.f32"]:
    check_exists(os.path.join("cache_smoke", fn))

with open("cache_smoke/images.tsv", encoding="utf-8") as f:
    img_lines = [l.rstrip("\n").split("\t") for l in f if l.strip()]
n_img = len(img_lines)
assert n_img > 700, f"Πολύ λίγες εικόνες στο images.tsv: {n_img}"
total_pts = 0
for cols in img_lines:
    assert len(cols) == 6, f"Λάθος στήλες images.tsv: {cols}"
    w, h, start, m = int(cols[2]), int(cols[3]), int(cols[4]), int(cols[5])
    assert w > 0 and h > 0 and start == total_pts and 0 <= m <= 500
    total_pts += m

assert os.path.getsize("cache_smoke/local.f32") == total_pts * 132 * 4, "Λάθος μέγεθος local.f32"
assert os.path.getsize("cache_smoke/vocab.f32") == 256 * 128 * 4, "Λάθος μέγεθος vocab.f32"
assert os.path.getsize("cache_smoke/bovw.f32")  == n_img * 256 * 4, "Λάθος μέγεθος bovw.f32"
assert os.path.getsize("cache_smoke/dino.f32")  == n_img * 384 * 4, "Λάθος μέγεθος dino.f32"
print(f"[OK] cache_smoke: {n_img} εικόνες, {total_pts} σημεία RootSIFT, όλα τα .f32 ακριβή.")

# 2. Έλεγχος fixed-val
fdir = "runs_smoke/fixed-val"
for fn in ["pairs.tsv", "classic.tsv", "lg.tsv", "results-classic.tsv", "results-lg.tsv", "summary-fixed.tsv"]:
    check_exists(os.path.join(fdir, fn))

with open(f"{fdir}/pairs.tsv") as f:
    pl = [l.rstrip("\n").split("\t") for l in f if l.strip()]
assert len(pl) == 115 and all(len(x) == 3 for x in pl), "Λάθος pairs.tsv στο fixed"

for resf in ["results-classic.tsv", "results-lg.tsv"]:
    with open(f"{fdir}/{resf}") as f:
        rl = [l.rstrip("\n").split("\t") for l in f if l.strip()]
    assert len(rl) == 115 and all(len(x) == 12 for x in rl), f"Λάθος στήλες στο fixed {resf}"

with open(f"{fdir}/summary-fixed.tsv") as f:
    sl = [l.rstrip("\n").split("\t") for l in f if l.strip()]
assert len(sl) == 2 and all(len(x) == 6 for x in sl), "Λάθος summary-fixed.tsv"
print("[OK] fixed-val: 115 ζεύγη, όλες οι στήλες (3, 12, 6) σωστές.")

# 3. Έλεγχος όλων των retrieval runs
for rname in ["bovw-exact", "dino-exact", "bovw-lsh", "dino-hyp", "bovw-ivfflat", "dino-ivfpq"]:
    rdir = f"runs_smoke/{rname}"
    for fn in ["pairs.tsv", "classic.tsv", "lg.tsv", "results-classic.tsv", "results-lg.tsv", "queries.tsv"]:
        check_exists(os.path.join(rdir, fn))

    with open(f"{rdir}/pairs.tsv") as f:
        n_pairs = sum(1 for l in f if l.strip())

    for mf in ["classic.tsv", "lg.tsv"]:
        with open(f"{rdir}/{mf}") as f:
            lines = [l.rstrip("\n").split("\t") for l in f if l.strip()]
        assert len(lines) == n_pairs, f"{rname}/{mf}: mismatch γραμμών"
        for cols in lines:
            K = int(cols[2])
            assert len(cols) == 4 + 2 * K, f"{rname}/{mf}: λάθος 2K"

    for rf in ["results-classic.tsv", "results-lg.tsv"]:
        with open(f"{rdir}/{rf}") as f:
            lines = [l.rstrip("\n").split("\t") for l in f if l.strip()]
        assert len(lines) == n_pairs and all(len(c) == 8 for c in lines), f"{rname}/{rf}: λάθος στήλες"

    with open(f"{rdir}/queries.tsv") as f:
        ql = [l.rstrip("\n").split("\t") for l in f if l.strip()]
    assert len(ql) == 46 and all(len(c) == 15 for c in ql), f"{rname}/queries.tsv: αναμένονται 46 γραμμές x 15 στήλες"

print("[OK] Όλα τα 6 retrieval runs (BoVW/DINO x 5 ευρετήρια) πέρασαν 100% τους ελέγχους TSV!")
PYEOF

echo ""
echo "============================================================"
echo "  ΟΛΑ ΤΑ TESTS ΠΕΡΑΣΑΝ ΕΠΙΤΥΧΩΣ!"
echo "============================================================"
echo "Σύνοψη fixed-val:"
cat runs_smoke/fixed-val/summary-fixed.tsv