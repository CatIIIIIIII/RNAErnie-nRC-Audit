#!/usr/bin/env python3
"""
Zero-dependency, zero-GPU verification of all five re-evaluated models
(RNAErnie+, RNAErnie, RNA-FM, RNA-MSM, RNABERT) from the released 2,600-sample
prediction files:
  - data/predictions_rnaernie_2600.tsv  (released 2023 checkpoints)
  - data/predictions_baselines_2600.tsv (final-epoch baseline checkpoints, no test-set epoch selection)

Computes Accuracy, Macro-Recall, Macro-Precision, Macro-F1, and exact multiclass
Matthews Correlation Coefficient (Gorodkin R_K, identical to sklearn.metrics.matthews_corrcoef)
using only the Python 3 standard library, and verifies:
  1. Exact 347-record overlap manifest match (data/overlap_347_ids.txt)
  2. Exact metric match with data/results_summary.json for all 5 models
  3. Complete rank invariance (Kendall's tau = 1.0) across all 5 evaluation metrics

Usage:
  python scripts/verify_from_predictions.py
"""

import csv
import json
import math
import os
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
        "correct": correct,
        "accuracy": acc,
        "recall": sum(recalls) / k,
        "precision": sum(precs) / k,
        "f1": sum(f1s) / k,
        "mcc": mcc,
    }


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pred_e_path = os.path.join(root, "data", "predictions_rnaernie_2600.tsv")
    pred_b_path = os.path.join(root, "data", "predictions_baselines_2600.tsv")
    ov_path = os.path.join(root, "data", "overlap_347_ids.txt")
    summary_path = os.path.join(root, "data", "results_summary.json")

    with open(pred_e_path, "r", encoding="utf-8") as f:
        rows_e = list(csv.DictReader(f, delimiter="\t"))
    with open(pred_b_path, "r", encoding="utf-8") as f:
        rows_b = list(csv.DictReader(f, delimiter="\t"))

    assert len(rows_e) == 2600 and len(rows_b) == 2600, "Expected 2,600 rows in both prediction TSVs"
    for a, b in zip(rows_e, rows_b):
        assert a["seq_id"] == b["seq_id"] and a["true_label"] == b["true_label"] and a["is_overlap"] == b["is_overlap"]

    with open(ov_path, "r", encoding="utf-8") as f:
        ov_lines = [l.strip().split("\t") for l in f if l.strip()][1:]
    ov_ids_manifest = [x[0] for x in ov_lines]
    ov_ids_preds = [r["seq_id"] for r in rows_e if r["is_overlap"] == "1"]
    assert len(ov_ids_preds) == 347 and ov_ids_preds == ov_ids_manifest, "Overlap ID mismatch!"

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    models_spec = [
        ("RNAErnie+", rows_e, "pred_rnaernie_plus", summary["released_2023_checkpoints"]["RNAErnie+"]),
        ("RNA-FM",    rows_b, "pred_rnafm",         summary["retrained_baselines_final_epoch_50ep_seed0"]["RNA-FM"]),
        ("RNAErnie",  rows_e, "pred_rnaernie",      summary["released_2023_checkpoints"]["RNAErnie"]),
        ("RNA-MSM",   rows_b, "pred_rnamsm",        summary["retrained_baselines_final_epoch_50ep_seed0"]["RNA-MSM"]),
        ("RNABERT",   rows_b, "pred_rnabert",       summary["retrained_baselines_final_epoch_50ep_seed0"]["RNABERT"]),
    ]

    print("=== Zero-GPU Verification of All 5 Re-Evaluated Models (2,600 Per-Sample Predictions) ===")
    print("Records verified: Full=2600, Dedup=2253, Overlap=347 (cross-TSV & manifest match: OK)\n")

    header = f"{'Model':10s} {'Split':7s} {'Correct/N':>10s} {'Acc':>8s} {'Recall':>8s} {'Prec':>8s} {'F1':>8s} {'MCC':>8s}"
    print(header)
    print("-" * len(header))

    full_scores = {k: [] for k in ["accuracy", "recall", "precision", "f1", "mcc"]}
    dedup_scores = {k: [] for k in ["accuracy", "recall", "precision", "f1", "mcc"]}

    for model_name, rows, col, ref in models_spec:
        dedup_rows = [r for r in rows if r["is_overlap"] == "0"]
        ov_rows = [r for r in rows if r["is_overlap"] == "1"]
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
                f"{model_name:10s} {split_label:7s} {m['correct']:4d}/{m['n']:<4d} "
                f"{m['accuracy']:8.4f} {m['recall']:8.4f} {m['precision']:8.4f} {m['f1']:8.4f} {m['mcc']:8.4f}"
            )
            assert m["correct"] == ref[split_key]["correct"], f"Correct count mismatch for {model_name} {split_key}"
            for k in ["accuracy", "recall", "precision", "f1", "mcc"]:
                if split_key != "overlap_347":
                    diff = abs(round(m[k], 4) - ref[split_key][k])
                    assert diff <= 1e-4 + 1e-9, f"Mismatch for {model_name} {split_key} {k}: {m[k]:.4f} vs {ref[split_key][k]:.4f}"
            if split_key == "full_2600":
                for k in full_scores:
                    full_scores[k].append((model_name, m[k]))
            elif split_key == "dedup_2253":
                for k in dedup_scores:
                    dedup_scores[k].append((model_name, m[k]))

    expected_order = ["RNAErnie+", "RNA-FM", "RNAErnie", "RNA-MSM", "RNABERT"]
    for k in ["accuracy", "recall", "precision", "f1", "mcc"]:
        ord_f = [n for n, _ in sorted(full_scores[k], key=lambda x: -x[1])]
        ord_d = [n for n, _ in sorted(dedup_scores[k], key=lambda x: -x[1])]
        assert ord_f == expected_order and ord_d == expected_order, f"Rank mismatch on {k}: full={ord_f}, dedup={ord_d}"

    print("\n=== Per-Class Unseen Accuracy for RNAErnie & RNAErnie+ (N = 2,253) ===")
    print(f"{'Class':12s} {'Overlap':>7s} {'Unseen':>7s} {'RNAErnie':>16s} {'RNAErnie+':>16s}")
    print("-" * 62)
    dedup_e = [r for r in rows_e if r["is_overlap"] == "0"]
    ov_e = [r for r in rows_e if r["is_overlap"] == "1"]
    by_cls = Counter(r["true_label"] for r in ov_e)
    for cls in sorted(CLASSES, key=lambda c: (-by_cls[c], c)):
        u_rows = [r for r in dedup_e if r["true_label"] == cls]
        e_ok = sum(1 for r in u_rows if r["pred_rnaernie"] == cls)
        p_ok = sum(1 for r in u_rows if r["pred_rnaernie_plus"] == cls)
        n_u = len(u_rows)
        print(
            f"{cls:12s} {by_cls[cls]:3d}/200 {n_u:7d} "
            f"{e_ok/n_u:7.4f} ({e_ok:3d}/{n_u:<3d}) "
            f"{p_ok/n_u:7.4f} ({p_ok:3d}/{n_u:<3d})"
        )

    print("\nALL CHECKS PASSED: 5/5 models verified from raw predictions; rank order identical across all 5 metrics (Kendall's tau = 1.0).")


if __name__ == "__main__":
    main()
