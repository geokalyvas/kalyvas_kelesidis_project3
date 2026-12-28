#!/usr/bin/env python3
import argparse
import os
import sys


def parse_optional_float(val: str):
    s = val.strip()
    if not s or s.upper() == "NA":
        return None
    f = float(s)
    if f < 0.0:
        return None
    return f


def summarize_queries(queries_path: str, C_target: int, prefix_filter: str = ""):
    by_matcher = {"classic": [], "lightglue": []}
    with open(queries_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.rstrip("\r\n")
            if not line:
                continue
            cols = line.split("\t")
            if len(cols) != 15:
                raise ValueError(f"Λάθος στήλες στο {queries_path}:{line_num}: {len(cols)}")
            qid, matcher = cols[0], cols[1]
            if prefix_filter and not qid.startswith(prefix_filter):
                continue
            if matcher not in by_matcher:
                by_matcher[matcher] = []
            by_matcher[matcher].append({
                "candidates": int(cols[2]),
                "recall_C": float(cols[3]),
                "ann_overlap_C": parse_optional_float(cols[4]),
                "r5_b": float(cols[5]),
                "r10_b": float(cols[6]),
                "ap10_b": float(cols[7]),
                "r5_a": float(cols[8]),
                "r10_a": float(cols[9]),
                "ap10_a": float(cols[10]),
                "search_ms": float(cols[11]),
                "match_ms": float(cols[12]),
                "verify_ms": float(cols[13]),
                "total_ms": float(cols[14]),
            })

    out = {}
    for m, rows in by_matcher.items():
        n = len(rows)
        if n == 0:
            continue
        ov_vals = [r["ann_overlap_C"] for r in rows if r["ann_overlap_C"] is not None]
        out[m] = {
            "r5_b": sum(r["r5_b"] for r in rows) / n,
            "r10_b": sum(r["r10_b"] for r in rows) / n,
            "map_b": sum(r["ap10_b"] for r in rows) / n,
            "r5_a": sum(r["r5_a"] for r in rows) / n,
            "r10_a": sum(r["r10_a"] for r in rows) / n,
            "map_a": sum(r["ap10_a"] for r in rows) / n,
            "rec_C": sum(r["recall_C"] for r in rows) / n,
            "ov_C": (sum(ov_vals) / len(ov_vals)) if ov_vals else None,
            "lt_C": sum(1 for r in rows if r["candidates"] < C_target),
            "search_ms": sum(r["search_ms"] for r in rows) / n,
            "match_ms": sum(r["match_ms"] for r in rows) / n,
            "verify_ms": sum(r["verify_ms"] for r in rows) / n,
            "total_ms": sum(r["total_ms"] for r in rows) / n,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="", help="'' για όλα, 'i_' για illumination, 'v_' για viewpoint")
    args = ap.parse_args()

    header = [
        "split", "D", "method", "repr", "C", "params", "matcher",
        "R5_before", "R10_before", "mAP10_before",
        "R5_after", "R10_after", "mAP10_after",
        "Recall_C", "ANN_Overlap_C", "Queries_lt_C",
        "search_ms", "match_ms", "verify_ms", "total_ms"
    ]

    rows_out = []
    with open(args.manifest, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 7:
                raise ValueError(f"Λάθος στήλες στο manifest γραμμή {line_num}: {len(parts)}")
            split, d_s, method, repr_name, c_s, params, run_dir = parts
            qpath = os.path.join(run_dir, "queries.tsv")
            if not os.path.isfile(qpath):
                print(f"[WARN] Παραλείπεται (δεν βρέθηκε): {qpath}", file=sys.stderr)
                continue
            agg = summarize_queries(qpath, int(c_s), args.prefix)
            for m in ["classic", "lightglue"]:
                if m not in agg:
                    continue
                s = agg[m]
                ov_str = "NA" if s["ov_C"] is None else f"{s['ov_C']:.4f}"
                rows_out.append([
                    split, d_s, method, repr_name, c_s, params, m,
                    f"{s['r5_b']:.4f}", f"{s['r10_b']:.4f}", f"{s['map_b']:.4f}",
                    f"{s['r5_a']:.4f}", f"{s['r10_a']:.4f}", f"{s['map_a']:.4f}",
                    f"{s['rec_C']:.4f}", ov_str, str(s["lt_C"]),
                    f"{s['search_ms']:.3f}", f"{s['match_ms']:.3f}",
                    f"{s['verify_ms']:.3f}", f"{s['total_ms']:.3f}",
                ])

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fout:
        fout.write("\t".join(header) + "\n")
        for r in rows_out:
            fout.write("\t".join(r) + "\n")

    print(f"[OK] Γράφτηκαν {len(rows_out)} γραμμές στο {args.out}")


if __name__ == "__main__":
    main()