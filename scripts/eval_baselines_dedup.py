#!/usr/bin/env python3
"""
Reproducible fine-tuning and evaluation of pretrained RNA language model baselines
(RNABERT, RNA-MSM, RNA-FM) from CatIIIIIIII/RNAErnie_baselines
(Zenodo DOI: 10.5281/zenodo.10851577) on nRC Full (N = 2,600) vs Dedup (N = 2,253).

Uses the exact hyperparameters and DataLoader behavior from RNAErnie_baselines:
  AdamW, lr = 1e-4, batch_size = 50, num_train_epochs = 50, seed = 0,
  initial one-time dataset shuffle (RandomState(0)) with DataLoader(shuffle=False).

Usage:
  python scripts/eval_baselines_dedup.py \
      --baselines-repo /path/to/RNAErnie_baselines \
      --models RNABERT RNAMSM RNAFM \
      --out data/baselines_eval_results.json
"""

import argparse
import json
import os
import random
import sys
import time
import types

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

# Compatibility shims for Python 3.11+ / PyTorch 2.6+
_orig_torch_load = torch.load
def _compat_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _compat_torch_load

class _AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for k, v in list(self.items()):
            if isinstance(v, dict):
                self[k] = _AttrDict(v)
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)
    def __setattr__(self, k, v):
        self[k] = v

if "attrdict" not in sys.modules:
    _m = types.ModuleType("attrdict")
    _m.AttrDict = _AttrDict
    sys.modules["attrdict"] = _m

LABEL2ID = {
    "5S_rRNA": 0, "5_8S_rRNA": 1, "tRNA": 2, "ribozyme": 3, "CD-box": 4,
    "Intron_gpI": 5, "Intron_gpII": 6, "riboswitch": 7, "IRES": 8,
    "HACA-box": 9, "scaRNA": 10, "leader": 11, "miRNA": 12,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
MAX_SEQ_LEN = {"RNABERT": 440, "RNAMSM": 512, "RNAFM": 512}


class SimpleRNATokenizer:
    def __init__(self, vocab_file):
        self.vocab = {}
        with open(vocab_file, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                self.vocab[line.rstrip("\n")] = idx
        self.unk_id = self.vocab.get("[UNK]", None)

    def __call__(self, text):
        return {"input_ids": [self.vocab.get(t, self.unk_id) for t in text.strip().split()]}


def load_fasta_ordered(path):
    recs, h, s = [], None, []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if h is not None:
                    parts = h.split(" ")
                    seq = "".join(s)
                    recs.append({"id": parts[0], "label": parts[1], "seq": seq, "seq_norm": seq.upper().replace("U", "T")})
                h, s = line[1:], []
            else:
                s.append(line)
        if h is not None:
            parts = h.split(" ")
            seq = "".join(s)
            recs.append({"id": parts[0], "label": parts[1], "seq": seq, "seq_norm": seq.upper().replace("U", "T")})
    return recs


class ListDataset(Dataset):
    def __init__(self, items):
        self.items = items
    def __len__(self):
        return len(self.items)
    def __getitem__(self, idx):
        return self.items[idx]


def compute_metrics(y_true, y_pred):
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines-repo", required=True)
    parser.add_argument("--models", nargs="+", default=["RNABERT", "RNAMSM", "RNAFM"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/baselines_eval_results.json")
    args = parser.parse_args()

    base = os.path.abspath(args.baselines_repo)
    sys.path.insert(0, base)
    os.chdir(base)

    from RNABERT.rnabert import BertModel
    from RNAMSM.model import MSATransformer
    import RNAFM.fm as fm
    from losses import SeqClsLoss
    from seq_cls import RNABertForSeqCls, RNAFmForSeqCls, RNAMsmForSeqCls
    from utils import get_config, seq2kmer

    train_recs = load_fasta_ordered(os.path.join(base, "data/seq_cls/nRC/train.fa"))
    test_recs = load_fasta_ordered(os.path.join(base, "data/seq_cls/nRC/test.fa"))
    train_seq_set = set(r["seq_norm"] for r in train_recs)
    ov_mask = np.array([r["seq_norm"] in train_seq_set for r in test_recs])
    dedup_mask = ~ov_mask
    gt = np.array([LABEL2ID[r["label"]] for r in test_recs])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_results = {}

    for mname in args.models:
        set_seed(args.seed)
        t0 = time.time()
        tokenizer = SimpleRNATokenizer(os.path.join(base, f"vocabs/{mname}.txt"))
        max_len = MAX_SEQ_LEN[mname]

        if mname == "RNABERT":
            cfg = get_config(os.path.join(base, "configs/RNABERT.json"))
            model = RNABertForSeqCls(BertModel(cfg))
            model._load_pretrained_bert(os.path.join(base, "checkpoints/RNABERT.pth"))
        elif mname == "RNAMSM":
            cfg = get_config(os.path.join(base, "configs/RNAMSM.json"))
            model = RNAMsmForSeqCls(MSATransformer(**cfg))
            model._load_pretrained_bert(os.path.join(base, "checkpoints/RNAMSM.pth"))
        elif mname == "RNAFM":
            loc = os.path.join(base, "checkpoints/RNA-FM_pretrained.pth")
            backbone, _ = fm.pretrained.rna_fm_t12(model_location=loc if os.path.exists(loc) else None)
            model = RNAFmForSeqCls(backbone)
        model.to(device)

        def collate(batch, max_seq_len=max_len, tok=tokenizer):
            ids_list, lbl_list = [], []
            for item in batch:
                seq = item["seq"].upper().replace("T", "U")
                ids = tok("[CLS] " + seq2kmer(seq))["input_ids"]
                ids = [0 if x is None else x for x in ids][:max_seq_len]
                ids = ids + [0] * (max_seq_len - len(ids))
                ids_list.append(ids)
                lbl_list.append(LABEL2ID[item["label"]])
            return {
                "input_ids": torch.tensor(ids_list, dtype=torch.long),
                "labels": torch.tensor(lbl_list, dtype=torch.long),
            }

        # Exact original RNAErnie_baselines/datasets.py + base_classes.py behavior:
        # shuffle once with RandomState(seed) at dataset init, DataLoader(shuffle=False)
        tr_shuffled = list(train_recs)
        np.random.RandomState(args.seed).shuffle(tr_shuffled)
        train_loader = DataLoader(ListDataset(tr_shuffled), batch_size=args.batch_size, shuffle=False, drop_last=False, collate_fn=collate)
        eval_loader = DataLoader(ListDataset(test_recs), batch_size=args.batch_size, shuffle=False, drop_last=False, collate_fn=collate)

        loss_fn = SeqClsLoss().to(device)
        optimizer = AdamW(params=model.parameters(), lr=args.lr)

        best_full = {"f1": -1.0}
        for ep in range(args.epochs):
            model.train()
            for batch in train_loader:
                logits = model(batch["input_ids"].to(device))
                loss = loss_fn(logits, batch["labels"].to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            model.eval()
            preds_list = []
            with torch.no_grad():
                for batch in eval_loader:
                    preds_list.append(torch.argmax(model(batch["input_ids"].to(device)), dim=-1).cpu().numpy())
            preds = np.concatenate(preds_list, axis=0)
            mf = compute_metrics(gt, preds)
            if mf["f1"] > best_full["f1"]:
                best_full = {
                    "epoch": ep,
                    "f1": mf["f1"],
                    "metrics_full": mf,
                    "metrics_dedup": compute_metrics(gt[dedup_mask], preds[dedup_mask]),
                    "metrics_overlap": compute_metrics(gt[ov_mask], preds[ov_mask]),
                }

        all_results[mname] = {"best_by_full": best_full, "elapsed_sec": round(time.time() - t0, 1)}
        mf, md = best_full["metrics_full"], best_full["metrics_dedup"]
        print(f"[{mname}] Full: Acc={mf['accuracy']:.4f} F1={mf['f1']:.4f} | Dedup: Acc={md['accuracy']:.4f} F1={md['f1']:.4f} (Delta Acc={md['accuracy']-mf['accuracy']:+.4f})")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)


if __name__ == "__main__":
    main()
