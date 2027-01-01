#!/usr/bin/env python3
"""
Reproducible evaluation of the released 2023 RNAErnie & RNAErnie+ checkpoints
on the full nRC test set (N = 2,600), the deduplicated non-overlapping test set
(N = 2,253), and the overlapping subset (N = 347).

This script runs directly against the official PaddlePaddle repository
(https://github.com/CatIIIIIIII/RNAErnie, Zenodo DOI: 10.5281/zenodo.10847621)
using the unmodified 2023 checkpoints:
  - RNAErnie  : output_ft/seq_cls/nRC/BERT,ERNIE,MOTIF,PROMPT/model_state.pdparams
  - RNAErnie+ : output_ft/seq_cls/nRC/BERT,ERNIE,MOTIF,PROMPT,2/model_state.pdparams
  - Pretrained: output/BERT,ERNIE,MOTIF,PROMPT/model_state.pdparams (for STACK Stage-1 indicator)

All metrics use the exact scikit-learn macro definitions from RNAErnie/base_classes.py
with shuffle=False and drop_last=False so no test records are dropped.

Usage:
  python scripts/eval_rnaernie_dedup.py \
      --rnaernie-repo /path/to/RNAErnie \
      --device gpu \
      --out data/rnaernie_eval_results.json \
      --out-preds-tsv data/predictions_rnaernie_2600.tsv
"""

import argparse
import copy
import json
import os
import sys
import time
from functools import partial

import numpy as np
from Bio import SeqIO
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

LABEL2ID = {
    "5S_rRNA": 0,
    "5_8S_rRNA": 1,
    "tRNA": 2,
    "ribozyme": 3,
    "CD-box": 4,
    "Intron_gpI": 5,
    "Intron_gpII": 6,
    "riboswitch": 7,
    "IRES": 8,
    "HACA-box": 9,
    "scaRNA": 10,
    "leader": 11,
    "miRNA": 12,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def load_fasta(path):
    recs = []
    for x in SeqIO.parse(path, "fasta"):
        parts = x.description.split(" ")
        recs.append({
            "id": parts[0],
            "label_str": parts[1],
            "label_id": LABEL2ID[parts[1]],
            "seq": str(x.seq),
            "seq_norm": str(x.seq).upper().replace("U", "T"),
        })
    return recs


def compute_metrics(y_true, y_pred):
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }


def per_class_breakdown(y_true, y_pred, ov_mask):
    dedup_mask = ~ov_mask
    out = {}
    for cid in range(13):
        cname = ID2LABEL[cid]
        c_all = (y_true == cid)
        c_ded = c_all & dedup_mask
        c_ov = c_all & ov_mask
        out[cname] = {
            "n_all": int(np.sum(c_all)),
            "n_dedup": int(np.sum(c_ded)),
            "n_overlap": int(np.sum(c_ov)),
            "correct_all": int(np.sum(y_pred[c_all] == y_true[c_all])),
            "correct_dedup": int(np.sum(y_pred[c_ded] == y_true[c_ded])),
            "correct_overlap": int(np.sum(y_pred[c_ov] == y_true[c_ov])),
            "acc_all": float(np.mean(y_pred[c_all] == y_true[c_all])),
            "acc_dedup": float(np.mean(y_pred[c_ded] == y_true[c_ded])),
            "acc_overlap": float(np.mean(y_pred[c_ov] == y_true[c_ov])) if np.sum(c_ov) > 0 else None,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description="Evaluate released RNAErnie & RNAErnie+ on full and deduplicated nRC.")
    parser.add_argument("--rnaernie-repo", required=True, help="Path to cloned CatIIIIIIII/RNAErnie repo with downloaded data & weights")
    parser.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--out", default="data/rnaernie_eval_results.json")
    parser.add_argument("--out-preds-tsv", default="data/predictions_rnaernie_2600.tsv", help="Output path for 2,600 per-sample predictions TSV")
    args = parser.parse_args()

    out_json = os.path.abspath(args.out)
    out_tsv = os.path.abspath(args.out_preds_tsv) if args.out_preds_tsv else None
    repo = os.path.abspath(args.rnaernie_repo)
    sys.path.insert(0, repo)
    os.chdir(repo)

    import paddle
    import paddle.nn.functional as F
    from paddle.io import BatchSampler, DataLoader
    from paddlenlp.datasets import MapDataset
    from paddlenlp.transformers import ErnieForSequenceClassification

    from base_classes import IndicatorClassifier, MajorityVoter
    from sequence_classification import SeqClsCollator, convert_instance_to_cls
    from tokenizer_nuc import NUCTokenizer

    paddle.set_device(args.device)

    train_recs = load_fasta(os.path.join(repo, "data/ft/seq_cls/nRC/train.fa"))
    test_recs = load_fasta(os.path.join(repo, "data/ft/seq_cls/nRC/test.fa"))
    train_seq_set = set(r["seq_norm"] for r in train_recs)
    ov_mask = np.array([r["seq_norm"] in train_seq_set for r in test_recs])
    dedup_mask = ~ov_mask
    gt = np.array([r["label_id"] for r in test_recs])

    tokenizer = NUCTokenizer(k_mer=1, vocab_file=os.path.join(repo, "data/vocab/vocab_1MER.txt"))
    raw_items = [{"seq": r["seq"], "label": r["label_str"]} for r in test_recs]
    trans_func = partial(convert_instance_to_cls, tokenizer=tokenizer, label2id=LABEL2ID)
    dataset = MapDataset(raw_items)
    dataset.map(trans_func)

    collator = SeqClsCollator(max_seq_len=512, tokenizer=tokenizer)
    sampler = BatchSampler(dataset=dataset, shuffle=False, batch_size=args.batch_size, drop_last=False)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collator, num_workers=0)

    pretrained_dir = os.path.join(repo, "output/BERT,ERNIE,MOTIF,PROMPT")
    ind_id = tokenizer.vocab.token_to_idx[tokenizer.ind_token]
    sep_id = tokenizer.vocab.token_to_idx[tokenizer.sep_token]

    def run_eval(name, ckpt_rel, two_stage):
        t0 = time.time()
        model = ErnieForSequenceClassification.from_pretrained(pretrained_dir, num_classes=13)
        model.set_state_dict(paddle.load(os.path.join(repo, ckpt_rel)))
        model.eval()

        indicator = IndicatorClassifier(model_name_or_path=pretrained_dir) if two_stage else None
        if indicator is not None:
            # Compatibility fix for paddlenlp>=2.6 where cls.predictions.decoder_weight was renamed
            # to cls.predictions.decoder.weight, leaving the MLM decoder randomly initialized unless tied.
            pre_sd = paddle.load(os.path.join(pretrained_dir, "model_state.pdparams"))
            if "cls.predictions.decoder_weight" in pre_sd and hasattr(indicator.ernie.cls.predictions, "decoder"):
                indicator.ernie.cls.predictions.decoder.weight.set_value(pre_sd["cls.predictions.decoder_weight"])
            elif hasattr(indicator.ernie.cls.predictions, "decoder"):
                indicator.ernie.cls.predictions.decoder.weight.set_value(
                    indicator.ernie.ernie.embeddings.word_embeddings.weight
                )
            indicator.eval()
        ensemble = MajorityVoter() if two_stage else None

        preds_list = []
        for batch in loader:
            input_ids = batch["input_ids"]
            seq_lens = batch["seq_lens"]
            if two_stage:
                B, L = input_ids.shape
                is_cross = (seq_lens <= L - 2)
                ind_pos = paddle.where(is_cross, x=seq_lens - 1, y=paddle.full_like(seq_lens, L - 3))
                lbl_pos = ind_pos + 1
                sep_pos = ind_pos + 2
                x_np = input_ids.numpy().copy()
                for b in range(B):
                    x_np[b, int(ind_pos[b])] = ind_id
                    x_np[b, int(sep_pos[b])] = sep_id
                x_mod = paddle.to_tensor(x_np)
                mpos = paddle.to_tensor([int(lbl_pos[b]) + b * L for b in range(B)], dtype="int64")
                with paddle.no_grad():
                    ind_logits = indicator(input_ids=x_mod, masked_positions=mpos)
                ind_logits_np = ind_logits.numpy()
                ind_logits_np[:, :7] = -1e9
                ind_logits_np[:, 35:] = -1e9
                ind_probs = F.softmax(paddle.to_tensor(ind_logits_np), axis=-1)
                topk_probs, topk_ids = paddle.topk(ind_probs, k=args.top_k, axis=-1, largest=True)
                topk_probs = topk_probs / paddle.sum(topk_probs, axis=1, keepdim=True)
                topk_np = topk_ids.numpy()
                out_np = np.zeros((B, args.top_k, L), dtype=x_np.dtype)
                for b in range(B):
                    for k in range(args.top_k):
                        row = x_np[b].copy()
                        row[int(lbl_pos[b])] = topk_np[b, k]
                        out_np[b, k] = row
                with paddle.no_grad():
                    logits_str = model(paddle.to_tensor(out_np).reshape((-1, L)))
                logits = ensemble(k_logits=logits_str.reshape((B, args.top_k, -1)), topk_probs=topk_probs)
            else:
                with paddle.no_grad():
                    logits = model(input_ids)
            preds_list.append(np.argmax(logits.numpy(), axis=-1))

        preds = np.concatenate(preds_list, axis=0)
        res = {
            "metrics_full": compute_metrics(gt, preds),
            "metrics_dedup": compute_metrics(gt[dedup_mask], preds[dedup_mask]),
            "metrics_overlap": compute_metrics(gt[ov_mask], preds[ov_mask]),
            "per_class": per_class_breakdown(gt, preds, ov_mask),
            "preds": [int(x) for x in preds.tolist()],
            "elapsed_sec": round(time.time() - t0, 2),
        }
        mf, md = res["metrics_full"], res["metrics_dedup"]
        print(f"[{name}] Full (2600): Acc={mf['accuracy']:.4f} F1={mf['f1']:.4f} MCC={mf['mcc']:.4f}")
        print(f"[{name}] Dedup(2253): Acc={md['accuracy']:.4f} F1={md['f1']:.4f} MCC={md['mcc']:.4f} (Delta Acc={md['accuracy']-mf['accuracy']:+.4f})")
        return res

    results = {
        "RNAErnie": run_eval("RNAErnie", "output_ft/seq_cls/nRC/BERT,ERNIE,MOTIF,PROMPT/model_state.pdparams", False),
        "RNAErnie+": run_eval("RNAErnie+", "output_ft/seq_cls/nRC/BERT,ERNIE,MOTIF,PROMPT,2/model_state.pdparams", True),
    }

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results -> {out_json}")

    if out_tsv:
        os.makedirs(os.path.dirname(out_tsv), exist_ok=True)
        p_e = results["RNAErnie"]["preds"]
        p_p = results["RNAErnie+"]["preds"]
        with open(out_tsv, "w", encoding="utf-8", newline="\n") as f:
            f.write("index\tseq_id\ttrue_label\tis_overlap\tpred_rnaernie\tpred_rnaernie_plus\tcorrect_rnaernie\tcorrect_rnaernie_plus\n")
            for i, (r, pe, pp) in enumerate(zip(test_recs, p_e, p_p)):
                tl = r["label_str"]
                ov = 1 if ov_mask[i] else 0
                pe_s = ID2LABEL[pe]
                pp_s = ID2LABEL[pp]
                ce = 1 if pe_s == tl else 0
                cp = 1 if pp_s == tl else 0
                f.write(f"{i}\t{r['id']}\t{tl}\t{ov}\t{pe_s}\t{pp_s}\t{ce}\t{cp}\n")
        print(f"Saved 2,600 per-sample predictions -> {out_tsv}")


if __name__ == "__main__":
    main()
