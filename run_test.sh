#!/bin/bash
set -euo pipefail

if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
fi

DEVICE="${DEVICE:-auto}"
RUN_EXTRA_C_TEST="${RUN_EXTRA_C_TEST:-0}"
D_LIST=()

for arg in "$@"; do
    case "$arg" in
        auto|cpu|cuda)
            DEVICE="$arg"
            ;;
        *)
            D_LIST+=("$arg")
            ;;
    esac
done

case "$DEVICE" in
    auto|cpu|cuda) ;;
    *)
        echo "Σφάλμα: Μη έγκυρη συσκευή '$DEVICE' (επιτρέπονται: auto, cpu, cuda)." >&2
        exit 1
        ;;
esac

if [ "${#D_LIST[@]}" -eq 0 ]; then
    D_LIST=(1000 5000 10000 25000)
fi

mkdir -p runs/test results_summary results_summary/test_logs
MANIFEST="results_summary/manifest_test.tsv"
: > "$MANIFEST"

echo "=== Χρήση συσκευής: DEVICE=${DEVICE} | D=${D_LIST[*]} | RUN_EXTRA_C_TEST=${RUN_EXTRA_C_TEST} ==="

# Ρυθμίσεις που κλειδώθηκαν μετά το validation (ξεχωριστά ανά repr αν χρειαστεί)
get_method_args() {
    local repr="$1" method="$2"
    case "${repr}:${method}" in
        bovw:exact|dino:exact)
            METHOD_TAG="exact"
            METHOD_ARGS=(-exact)
            ;;
        bovw:lsh)
            METHOD_TAG="k4_L8_w2.5"
            METHOD_ARGS=(-lsh -k 4 -L 8 -w 2.5)
            ;;
        dino:lsh)
            METHOD_TAG="k4_L8_w2.5"
            METHOD_ARGS=(-lsh -k 4 -L 8 -w 2.5)
            ;;
        bovw:hypercube)
            METHOD_TAG="k8_w2.5_p30_M2000"
            METHOD_ARGS=(-hypercube -k 8 -w 2.5 -probes 30 -M 2000)
            ;;
        dino:hypercube)
            METHOD_TAG="k8_w2.5_p30_M2000"
            METHOD_ARGS=(-hypercube -k 8 -w 2.5 -probes 30 -M 2000)
            ;;
        bovw:ivfflat)
            METHOD_TAG="kc32_np8"
            METHOD_ARGS=(-ivfflat -kclusters 32 -nprobe 8)
            ;;
        dino:ivfflat)
            METHOD_TAG="kc32_np8"
            METHOD_ARGS=(-ivfflat -kclusters 32 -nprobe 8)
            ;;
        bovw:ivfpq)
            METHOD_TAG="kc32_np8_m32_b6"
            METHOD_ARGS=(-ivfpq -kclusters 32 -nprobe 8 -m 32 -nbits 6)
            ;;
        dino:ivfpq)
            METHOD_TAG="kc32_np8_m32_b6"
            METHOD_ARGS=(-ivfpq -kclusters 32 -nprobe 8 -m 32 -nbits 6)
            ;;
        *)
            echo "Σφάλμα: Άγνωστος συνδυασμός ${repr}:${method}" >&2
            exit 1
            ;;
    esac
}

# 1. Fixed Test (115 ζεύγη, τρέχει μόνο 1 φορά)
if [ ! -f runs/test/fixed-test/summary-fixed.tsv ]; then
    echo "=== [FIXED] Test Set (115 ζεύγη, device=${DEVICE}) ==="
    ./verify run -cache cache -split split.txt -set test -mode fixed \
        -rho 0.8 -tau 3 -T 2000 -p 0.99 -adaptive 1 -seed 1 -device "$DEVICE" \
        -out runs/test/fixed-test | tee results_summary/fixed_test_log.txt
else
    echo "[SKIP] Υπάρχει ήδη runs/test/fixed-test"
fi

run_test() {
    local repr="$1" D="$2" method="$3" C="$4" tag="$5"
    shift 5
    local method_args=("$@")
    local run_id="${repr}_${method}_D${D}_C${C}"
    local outdir="runs/test/${run_id}"
    local logfile="results_summary/test_logs/${run_id}.log"

    if [ -f "${outdir}/queries.tsv" ]; then
        echo "[SKIP] Υπάρχει ήδη: ${outdir}"
    else
        echo ">>> Test: repr=${repr} method=${method} D=${D} C=${C} (${tag}) [device=${DEVICE}]"
        ./verify run -cache cache -split split.txt -set test -mode retrieval \
            -repr "$repr" -D "$D" -C "$C" "${method_args[@]}" \
            -rho 0.8 -tau 3 -T 2000 -p 0.99 -adaptive 1 -seed 1 -device "$DEVICE" \
            -out "$outdir" | tee "$logfile"
    fi
}

# 2. Βασικά 40 πειράματα (5 μέθοδοι x 2 repr x 4 D, C=50)
for D in "${D_LIST[@]}"; do
    for REPR in bovw dino; do
        for METHOD in exact lsh hypercube ivfflat ivfpq; do
            get_method_args "$REPR" "$METHOD"
            run_test "$REPR" "$D" "$METHOD" 50 "$METHOD_TAG" "${METHOD_ARGS[@]}"
        done
    done
done

# 3. Προαιρετική διερεύνηση C in {20, 100} στο D=10000 (exact)
if [ "$RUN_EXTRA_C_TEST" -eq 1 ]; then
    for D in "${D_LIST[@]}"; do
        if [ "$D" -eq 10000 ]; then
            for REPR in bovw dino; do
                run_test "$REPR" 10000 exact 20  "exact" -exact
                run_test "$REPR" 10000 exact 100 "exact" -exact
            done
        fi
    done
fi

# 4. Ανακατασκευή manifest με ενιαία διάταξη στηλών: set \t D \t method \t repr \t C \t tag \t outdir
for D in 1000 5000 10000 25000; do
    for REPR in bovw dino; do
        for METHOD in exact lsh hypercube ivfflat ivfpq; do
            get_method_args "$REPR" "$METHOD"
            OD="runs/test/${REPR}_${METHOD}_D${D}_C50"
            if [ -f "${OD}/queries.tsv" ]; then
                printf "test\t%s\t%s\t%s\t50\t%s\t%s\n" \
                    "$D" "$METHOD" "$REPR" "$METHOD_TAG" "$OD" >> "$MANIFEST"
            fi
        done
    done
done

for REPR in bovw dino; do
    for C in 20 100; do
        OD="runs/test/${REPR}_exact_D10000_C${C}"
        if [ -f "${OD}/queries.tsv" ]; then
            printf "test\t10000\texact\t%s\t%s\texact\t%s\n" \
                "$REPR" "$C" "$OD" >> "$MANIFEST"
        fi
    done
done

python3 summarize_results.py --manifest "$MANIFEST" --out results_summary/summary_test_all.tsv
python3 summarize_results.py --manifest "$MANIFEST" --out results_summary/summary_test_illum.tsv --prefix "i_"
python3 summarize_results.py --manifest "$MANIFEST" --out results_summary/summary_test_view.tsv --prefix "v_"
echo "=== ΟΛΟΚΛΗΡΩΘΗΚΕ! Δες: results_summary/summary_test_all.tsv ==="