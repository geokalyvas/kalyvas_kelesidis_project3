#!/bin/bash
set -euo pipefail

# Περιορισμός threads & μνήμης για ασφαλή εκτέλεση σε WSL2
THREADS="${THREADS:-4}"
DINO_WORKERS="${DINO_WORKERS:-0}"
BATCH_SIZE="${BATCH_SIZE:-16}"

# 1 = 30 runs (5 μέθοδοι x 2 repr x 3 τιμές C στο D=10000) σύμφωνα με τη διευκρίνιση
# 0 = μόνο 6 runs (exact x 2 repr x 3 τιμές C)
RUN_C_SWEEP_ALL="${RUN_C_SWEEP_ALL:-1}"

export OMP_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export TORCH_NUM_THREADS="$THREADS"
export DINO_WORKERS="$DINO_WORKERS"

# Δυναμική επιλογή συσκευής: προεπιλογή "auto" (CUDA αν υπάρχει, αλλιώς CPU)
if [ "$#" -gt 0 ]; then
    DEVICE="$1"
    shift
else
    DEVICE="${DEVICE:-auto}"
fi

case "$DEVICE" in
    auto|cpu|cuda) ;;
    *)
        echo "Σφάλμα: Μη έγκυρη συσκευή '$DEVICE' (επιτρέπονται: auto, cpu, cuda)." >&2
        exit 1
        ;;
esac

mkdir -p cache runs/val results_summary
MANIFEST="results_summary/manifest_val.tsv"
: > "$MANIFEST"

cache_is_complete() {
    local d="cache"
    for fn in images.tsv local.f32 vocab.f32 bovw.f32 dino.f32; do
        if [ ! -s "${d}/${fn}" ]; then
            return 1
        fi
    done
    return 0
}

echo "=== Χρήση συσκευής: DEVICE=${DEVICE} | THREADS=${THREADS} | DINO_WORKERS=${DINO_WORKERS} | BATCH_SIZE=${BATCH_SIZE} | RUN_C_SWEEP_ALL=${RUN_C_SWEEP_ALL} ==="

# 1. Προετοιμασία cache
if ! cache_is_complete; then
    echo "=== [PREPARE] Καθαρισμός ατελούς cache και εξαγωγή RootSIFT, BoVW, DINO v1 ==="
    rm -rf cache/*
    ./verify prepare -hp hpatches -mir mirflickr -split split.txt \
        -cache cache -S 500 -vocab 256 -seed 1 -device "$DEVICE" -batch-size "$BATCH_SIZE" \
        | tee results_summary/prepare_log.txt
else
    echo "=== [PREPARE] Η cache είναι πλήρης — παραλείπεται ==="
fi

# 2. Σύγκριση matchers (fixed - 115 validation ζεύγη)
if [ ! -f runs/val/fixed-val/summary-fixed.tsv ]; then
    echo "=== [FIXED] Validation (115 ζεύγη, device=${DEVICE}) ==="
    ./verify run -cache cache -split split.txt -set validation -mode fixed \
        -rho 0.8 -tau 3 -T 2000 -p 0.99 -adaptive 1 -seed 1 -device "$DEVICE" \
        -out runs/val/fixed-val | tee results_summary/fixed_val_log.txt
else
    echo "=== [FIXED] Υπάρχει ήδη runs/val/fixed-val — παραλείπεται ==="
fi

# Βοηθητική συνάρτηση με auto-resume
run_val() {
    local repr="$1" D="$2" method="$3" C="$4" tag="$5"
    shift 5
    local method_args=("$@")
    local outdir="runs/val/${repr}_${method}_D${D}_C${C}_${tag}"

    if [ -f "${outdir}/queries.tsv" ]; then
        echo "[SKIP] Υπάρχει ήδη: ${outdir}"
    else
        echo ">>> Validation: repr=${repr} method=${method} D=${D} C=${C} (${tag}) [device=${DEVICE}]"
        ./verify run -cache cache -split split.txt -set validation -mode retrieval \
            -repr "$repr" -D "$D" -C "$C" "${method_args[@]}" \
            -rho 0.8 -tau 3 -T 2000 -p 0.99 -adaptive 1 -seed 1 -device "$DEVICE" \
            -out "$outdir"
    fi

    printf "validation\t%s\t%s\t%s\t%s\t%s\t%s\n" \
        "$D" "$method" "$repr" "$C" "$tag" "$outdir" >> "$MANIFEST"
}

# 3. Διερεύνηση C in {20, 50, 100} (D=10000, BoVW & DINO)
if [ "$RUN_C_SWEEP_ALL" -eq 1 ]; then
    # 30 runs: 5 μέθοδοι x 2 αναπαραστάσεις x 3 τιμές C
    for REPR in bovw dino; do
        for C in 20 50 100; do
            run_val "$REPR" 10000 exact     "$C" "exact"              -exact
            run_val "$REPR" 10000 lsh       "$C" "k4_L8_w2.5"         -lsh -k 4 -L 8 -w 2.5
            run_val "$REPR" 10000 hypercube "$C" "k8_w2.5_p30_M2000"  -hypercube -k 8 -w 2.5 -probes 30 -M 2000
            run_val "$REPR" 10000 ivfflat   "$C" "kc32_np8"           -ivfflat -kclusters 32 -nprobe 8
            run_val "$REPR" 10000 ivfpq     "$C" "kc32_np8_m32_b6"    -ivfpq -kclusters 32 -nprobe 8 -m 32 -nbits 6
        done
    done
else
    # 6 runs: μόνο exact
    for REPR in bovw dino; do
        for C in 20 50 100; do
            run_val "$REPR" 10000 exact "$C" "exact" -exact
        done
    done
fi

# 4. Στοχευμένη επιλογή παραμέτρων ευρετηρίων στο validation (D=10000, C=50)
for REPR in bovw dino; do
    # LSH (w=1.5 vs w=2.5)
    run_val "$REPR" 10000 lsh 50 "k4_L8_w1.5" -lsh -k 4 -L 8 -w 1.5
    run_val "$REPR" 10000 lsh 50 "k4_L8_w2.5" -lsh -k 4 -L 8 -w 2.5

    # Hypercube (w=1.5 vs w=2.5, probes=30, M=2000)
    run_val "$REPR" 10000 hypercube 50 "k8_w1.5_p30_M2000" -hypercube -k 8 -w 1.5 -probes 30 -M 2000
    run_val "$REPR" 10000 hypercube 50 "k8_w2.5_p30_M2000" -hypercube -k 8 -w 2.5 -probes 30 -M 2000

    # IVFFlat (kc=16 np=4 vs kc=32 np=8)
    run_val "$REPR" 10000 ivfflat 50 "kc16_np4" -ivfflat -kclusters 16 -nprobe 4
    run_val "$REPR" 10000 ivfflat 50 "kc32_np8" -ivfflat -kclusters 32 -nprobe 8

    # IVFPQ (m=16 vs m=32)
    run_val "$REPR" 10000 ivfpq 50 "kc32_np8_m16_b6" -ivfpq -kclusters 32 -nprobe 8 -m 16 -nbits 6
    run_val "$REPR" 10000 ivfpq 50 "kc32_np8_m32_b6" -ivfpq -kclusters 32 -nprobe 8 -m 32 -nbits 6
done

python3 summarize_results.py --manifest "$MANIFEST" --out results_summary/summary_validation.tsv
echo ""
echo "=== ΟΛΟΚΛΗΡΩΘΗΚΕ ΤΟ VALIDATION! ==="
cat results_summary/summary_validation.tsv