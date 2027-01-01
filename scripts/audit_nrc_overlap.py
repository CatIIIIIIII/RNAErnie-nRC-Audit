#!/usr/bin/env python3
"""
Standalone audit script for the nRC (6,320 / 2,600) benchmark dataset.

Verifies:
  1. SHA-256 checksums of train.fa and test.fa against the upstream 2017 nRC release
     (IcarPA-TBlab/nRC/data/ECCB2017).
  2. Exact sequence, identifier, and (sequence, label) overlap between train and test.
  3. Per-class overlap distribution across all 13 ncRNA classes.
  4. Exports a clean deduplicated test set (N = 2,253) and the exact list of 347 overlapping IDs.

Usage:
  python scripts/audit_nrc_overlap.py \
      --train path/to/train.fa \
      --test path/to/test.fa \
      --out-dedup data/nRC_test_dedup_2253.fa \
      --out-overlap data/overlap_347_ids.txt \
      --out-json data/overlap_audit.json
"""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict

UPSTREAM_SHA256 = {
    "train_raw": "ee6b760f4a31e79fa78a25528d0bae10b672ecdd640efaa3816a27a4e1b4f019",
    "train_lf": "d48ff1151f09045c2c835ed43295ef3dc6f4254134c480c5b7a69ef05a5aa998",
    "test_raw": "4af288aa17dc5cbe05aecd49bce23462610831f495cc5adf1006c1bfd577b8f2",
    "test_lf": "bdf321f226a4ada0a8033679ced6410987f4aea271cc5bafc347b3a2f392b631",
}


def sha256_file(path):
    raw = open(path, "rb").read()
    lf = raw.replace(b"\r\n", b"\n")
    return {
        "bytes": len(raw),
        "sha256_raw": hashlib.sha256(raw).hexdigest(),
        "sha256_lf": hashlib.sha256(lf).hexdigest(),
    }


def parse_fasta(path):
    records = []
    header, seq_lines = None, []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith(">"):
                if header is not None:
                    parts = header.split()
                    seq = "".join(seq_lines)
                    records.append({
                        "header": header,
                        "id": parts[0],
                        "label": parts[1] if len(parts) > 1 else "",
                        "rfam": parts[0].split("_")[0] if parts[0].startswith("RF") else "",
                        "seq": seq,
                        "seq_norm": seq.upper().replace("U", "T"),
                        "raw_seq_lines": list(seq_lines),
                    })
                header = stripped[1:]
                seq_lines = []
            else:
                seq_lines.append(stripped)
        if header is not None:
            parts = header.split()
            seq = "".join(seq_lines)
            records.append({
                "header": header,
                "id": parts[0],
                "label": parts[1] if len(parts) > 1 else "",
                "rfam": parts[0].split("_")[0] if parts[0].startswith("RF") else "",
                "seq": seq,
                "seq_norm": seq.upper().replace("U", "T"),
                "raw_seq_lines": list(seq_lines),
            })
    return records


def main():
    parser = argparse.ArgumentParser(description="Audit train/test overlap in the nRC benchmark.")
    parser.add_argument("--train", required=True, help="Path to nRC train FASTA (6,320 records)")
    parser.add_argument("--test", required=True, help="Path to nRC test FASTA (2,600 records)")
    parser.add_argument("--out-dedup", default=None, help="Output path for deduplicated test FASTA")
    parser.add_argument("--out-overlap", default=None, help="Output path for overlapping IDs TSV")
    parser.add_argument("--out-json", default=None, help="Output path for JSON audit summary")
    args = parser.parse_args()

    train_hash = sha256_file(args.train)
    test_hash = sha256_file(args.test)
    train_recs = parse_fasta(args.train)
    test_recs = parse_fasta(args.test)

    train_seq_map = defaultdict(list)
    train_id_map = {}
    for r in train_recs:
        train_seq_map[r["seq_norm"]].append(r)
        train_id_map[r["id"]] = r

    overlaps = []
    dedup = []
    label_same = 0
    label_diff = 0
    id_and_seq_match = 0

    for r in test_recs:
        if r["seq_norm"] in train_seq_map:
            tr_match = train_seq_map[r["seq_norm"]][0]
            same_lbl = (r["label"] == tr_match["label"])
            same_id = (r["id"] == tr_match["id"])
            if same_lbl:
                label_same += 1
            else:
                label_diff += 1
            if same_id:
                id_and_seq_match += 1
            overlaps.append({
                "test_id": r["id"],
                "train_id": tr_match["id"],
                "label": r["label"],
                "train_label": tr_match["label"],
                "length": len(r["seq"]),
                "same_id": same_id,
                "same_label": same_lbl,
            })
        else:
            dedup.append(r)

    classes = sorted(set(r["label"] for r in test_recs))
    per_class = []
    for c in classes:
        n_tr = sum(1 for r in train_recs if r["label"] == c)
        n_te = sum(1 for r in test_recs if r["label"] == c)
        n_ov = sum(1 for x in overlaps if x["label"] == c)
        per_class.append({
            "class": c,
            "train_count": n_tr,
            "test_count": n_te,
            "overlap_count": n_ov,
            "dedup_test_count": n_te - n_ov,
            "overlap_pct": round(100.0 * n_ov / n_te, 2),
        })
    per_class.sort(key=lambda x: (-x["overlap_count"], x["class"]))

    train_rfams = set(r["rfam"] for r in train_recs if r["rfam"])
    test_rfams = set(r["rfam"] for r in test_recs if r["rfam"])
    rfam_test_overlap = sum(1 for r in test_recs if r["rfam"] in train_rfams)

    summary = {
        "provenance": {
            "train": train_hash,
            "test": test_hash,
            "matches_upstream_2017_train_raw": train_hash["sha256_raw"] == UPSTREAM_SHA256["train_raw"],
            "matches_upstream_2017_train_lf": train_hash["sha256_lf"] == UPSTREAM_SHA256["train_lf"],
            "matches_upstream_2017_test_raw": test_hash["sha256_raw"] == UPSTREAM_SHA256["test_raw"],
            "matches_upstream_2017_test_lf": test_hash["sha256_lf"] == UPSTREAM_SHA256["test_lf"],
        },
        "counts": {
            "train_total": len(train_recs),
            "train_unique_seq": len(train_seq_map),
            "test_total": len(test_recs),
            "test_unique_seq": len(set(r["seq_norm"] for r in test_recs)),
            "exact_overlap": len(overlaps),
            "exact_overlap_pct": round(100.0 * len(overlaps) / len(test_recs), 2),
            "exact_id_and_seq_match": id_and_seq_match,
            "exact_label_same": label_same,
            "exact_label_diff": label_diff,
            "dedup_test_total": len(dedup),
            "train_rfam_families": len(train_rfams),
            "test_rfam_families": len(test_rfams),
            "shared_rfam_families": len(train_rfams & test_rfams),
            "test_in_train_rfam_family": rfam_test_overlap,
            "test_in_train_rfam_family_pct": round(100.0 * rfam_test_overlap / len(test_recs), 2),
        },
        "per_class": per_class,
    }

    print(f"Train: {len(train_recs)} (unique seqs: {len(train_seq_map)}) | SHA256(LF): {train_hash['sha256_lf']}")
    print(f"Test : {len(test_recs)} (unique seqs: {summary['counts']['test_unique_seq']}) | SHA256(LF): {test_hash['sha256_lf']}")
    print(f"Matches upstream 2017 nRC (LF): train={summary['provenance']['matches_upstream_2017_train_lf']}, test={summary['provenance']['matches_upstream_2017_test_lf']}")
    print(f"Exact overlap: {len(overlaps)} / {len(test_recs)} ({summary['counts']['exact_overlap_pct']:.2f}%) | same_id={id_and_seq_match}, same_label={label_same}, diff_label={label_diff}")
    print(f"Deduplicated test set: {len(dedup)} records")
    print(f"Rfam family overlap: {rfam_test_overlap} / {len(test_recs)} ({summary['counts']['test_in_train_rfam_family_pct']:.2f}%)")

    if args.out_dedup:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_dedup)), exist_ok=True)
        with open(args.out_dedup, "w", encoding="utf-8", newline="\n") as f:
            for r in dedup:
                f.write(f">{r['header']}\n")
                for ln in r["raw_seq_lines"]:
                    f.write(f"{ln}\n")
        print(f"Wrote deduplicated test FASTA ({len(dedup)} records) -> {args.out_dedup}")

    if args.out_overlap:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_overlap)), exist_ok=True)
        with open(args.out_overlap, "w", encoding="utf-8", newline="\n") as f:
            f.write("seq_id\tclass\tlength\tsame_id\tsame_label\n")
            for x in overlaps:
                f.write(f"{x['test_id']}\t{x['label']}\t{x['length']}\t{x['same_id']}\t{x['same_label']}\n")
        print(f"Wrote overlap manifest ({len(overlaps)} records) -> {args.out_overlap}")

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, indent=2)
        print(f"Wrote JSON audit summary -> {args.out_json}")


if __name__ == "__main__":
    main()
