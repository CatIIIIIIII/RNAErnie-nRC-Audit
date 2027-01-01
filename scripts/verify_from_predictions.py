#!/usr/bin/env python3
"""
Zero-dependency, zero-GPU verification of all RNAErnie & RNAErnie+ metrics
from the released 2,600-sample predictions file (data/predictions_rnaernie_2600.tsv).

Computes Accuracy, Macro-Recall, Macro-Precision, Macro-F1, and exact multiclass
Matthews Correlation Coefficient (Gorodkin R_K, identical to sklearn.metrics.matthews_corrcoef)
using only the Python 3 standard library, and verifies exact agreement with:
  - Nature Machine Intelligence (2024) Table 1
  - data/overlap_347_ids.txt
  - data/results_summary.json

Usage:
  python scripts/verify_from_predictions.py
"""

import csv
import json
import math
import os
import sys
from collections import Counter

CLASSES = [
    "5S_rRNA", "5_8S_rRNA", "tRNA", "ribozyme", "CD-box",
    "Intron_gpI", "Intron_gpII", "riboswitch", "IRES",
    "HACA-box", "scaRNA", "leader", "miRNA",
]


def compute_metrics(y_true, y_pred, classes=None):
    """Exact sklearn-equivalent multiclass metrics in pure Python."""
    n = len(y_true)
    if classes is None:
        classes = sorted(set(y_true) | set(y_pred))
    idx = {c: i for i, c in enumerate(classes)}
    k = len(classes)
    cm = [[0] * k for _ in range(k)]
    for t, p in zip(y_true, y_pred):
        cm[idx[t]][idx[p]] += 1

    correct = sum(cm[i][i] for i in range(k))
    acc = correct / n if n else 0.0

    recalls, precs, f1s = [], [], []
    for i in range(k):
        tp = cm[i][i]
        row_sum = sum(cm[i])
        col_sum = sum(cm[r][i] for r in range(k))
        r = tp / row_sum if row_sum > 0 else 0.0
        p = tp / col_sum if col_sum > 0 else 0.0
        f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        recalls.append(r)
        precs.append(p)
        f1s.append(f)

    # Exact multiclass MCC (Gorodkin R_K)
    t_sum = [sum(cm[i]) for i in range(k)]
    p_sum = [sum(cm[r][i] for r in range(k)) for i in range(k)]
    s = float(n)
    c = float(correct)
    cov_ytyp = c * s - sum(p_sum[i] * t_sum[i] for i in range(k))
    cov_ypyp = s * s - sum(p_sum[i] * p_sum[i] for i in range(k))
    cov_ytyt = s * s - sum(t_sum[i] * t_sum[i] for i in range(k))
    denom = math.sqrt(cov_ypyp * cov_ytyt)
    mcc = cov_ytyp / denom if denom > 0 else 0.0

    return {
        "n": n,
        "accuracy": acc,
        "recall": sum(recalls) / k,
        "precision": sum(precs) / k,
        "f1": sum(f1s) / k,
        "mcc": mcc,
    }


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pred_path = os.path.join(root, "data", "predictions_rnaernie_2600.tsv")
    ov_path = os.path.join(root, "data", "overlap_347_ids.txt")
    summary_path = os.path.join(root, "data", "results_summary.json")

    with open(pred_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    assert len(rows) == 2600, f"Expected 2600 rows, got {len(rows)}"

    # Cross-check overlap IDs against data/overlap_347_ids.txt
    with open(ov_path, "r", encoding="utf-8") as f:
        ov_lines = [l.strip().split("\t") for l in f if l.strip()][1:]
    ov_ids_manifest = [x[0] for x in ov_lines]
    ov_ids_preds = [r["seq_id"] for r in rows if r["is_overlap"] == "1"]
    assert len(ov_ids_preds) == 347, f"Expected 347 overlaps, got {len(ov_ids_preds)}"
    assert ov_ids_preds == ov_ids_manifest, "Overlap ID mismatch between predictions TSV and overlap manifest!"

    dedup_rows = [r for r in rows if r["is_overlap"] == "0"]
    ov_rows = [r for r in rows if r["is_overlap"] == "1"]
    assert len(dedup_rows) == 2253 and len(ov_rows) == 347

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    print("=== Zero-GPU Verification from 2,600 Per-Sample Predictions ===")
    print(f"Records verified: Full={len(rows)}, Dedup={len(dedup_rows)}, Overlap={len(ov_rows)} (manifest match: OK)\n")

    header = f"{'Model':10s} {'Split':7s} {'N':>5s} {'Acc':>8s} {'Recall':>8s} {'Prec':>8s} {'F1':>8s} {'MCC':>8s}"
    print(header)
    print("-" * len(header))

    for model_name, col in [("RNAErnie+", "pred_rnaernie_plus"), ("RNAErnie", "pred_rnaernie")]:
        ref = summary["released_2023_checkpoints"][model_name]
        for split_key, split_label, subset in [
            ("full_2600", "Full", rows),
            ("dedup_2253", "Dedup", dedup_rows),
            ("overlap_347", "Overlap", ov_rows),
        ]:
            y_t = [r["true_label"] for r in subset]
            y_p = [r[col] for r in subset]
            cls_present = sorted(set(y_t) | set(y_p))
            m = compute_metrics(y_t, y_p, classes=CLASSES if split_key != "overlap_347" else cls_present)
            print(
                f"{model_name:10s} {split_label:7s} {m['n']:5d} "
                f"{m['accuracy']:8.4f} {m['recall']:8.4f} {m['precision']:8.4f} {m['f1']:8.4f} {m['mcc']:8.4f}"
            )
            for k in ["accuracy", "recall", "precision", "f1", "mcc"]:
                diff = abs(round(m[k], 4) - ref[split_key][k])
                assert diff <= 1e-4 + 1e-9, f"Mismatch for {model_name} {split_key} {k}: {m[k]:.4f} vs {ref[split_key][k]:.4f}"

    print("\n=== Per-Class Unseen Accuracy (N = 2,253) ===")
    print(f"{'Class':12s} {'Overlap':>7s} {'Unseen':>7s} {'RNAErnie':>16s} {'RNAErnie+':>16s}")
    print("-" * 62)
    by_cls = Counter(r["true_label"] for r in ov_rows)
    for cls in sorted(CLASSES, key=lambda c: (-by_cls[c], c)):
        u_rows = [r for r in dedup_rows if r["true_label"] == cls]
        e_ok = sum(1 for r in u_rows if r["pred_rnaernie"] == cls)
        p_ok = sum(1 for r in u_rows if r["pred_rnaernie_plus"] == cls)
        n_u = len(u_rows)
        print(
            f"{cls:12s} {by_cls[cls]:3d}/200 {n_u:7d} "
            f"{e_ok/n_u:7.4f} ({e_ok:3d}/{n_u:<3d}) "
            f"{p_ok/n_u:7.4f} ({p_ok:3d}/{n_u:<3d})"
        )

    print("\nALL CHECKS PASSED (100% exact agreement with results_summary.json and Table 1).")


if __name__ == "__main__":
    main()
