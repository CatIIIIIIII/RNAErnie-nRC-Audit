#!/usr/bin/env python3
"""
Exact reproducible fine-tuning and evaluation script for the open-source pretrained
RNA language model baselines (RNABERT, RNA-MSM, RNA-FM) from CatIIIIIIII/RNAErnie_baselines
(Zenodo DOI: 10.5281/zenodo.10851577) on nRC Full (N = 2,600) vs Dedup (N = 2,253).

Matches the original CatIIIIIIII/RNAErnie_baselines pipeline and generates the exact
JSON schema stored in data/baselines_eval_results.json:
  - n_params
  - protocol
  - best_by_full  (epoch, f1, metrics_full, metrics_dedup, metrics_overlap, per_class)
  - best_by_dedup (epoch, f1, metrics_full, metrics_dedup, metrics_overlap, per_class)
  - history       (all 50 epochs: epoch, loss, full_acc, full_f1, dedup_acc, dedup_f1, ov_acc)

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

# Compatibility shims for Python 3.11+ / PyTorch 2.6+ environments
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

if "tape" not in sys.modules:
    _tape = types.ModuleType("tape")
    _tape_tok = types.ModuleType("tape.tokenizers")
    _tape_tok.TAPETokenizer = object
    _tape.tokenizers = _tape_tok
    sys.modules["tape"] = _tape
    sys.modules["tape.tokenizers"] = _tape_tok

try:
    import pytorch_lightning  # noqa: F401
except ImportError:
    _pl = types.ModuleType("pytorch_lightning")
    _pl.LightningModule = nn.Module
    sys.modules["pytorch_lightning"] = _pl

LABEL2ID = {
    "5S_rRNA": 0, "5_8S_rRNA": 1, "tRNA": 2, "ribozyme": 3, "CD-box": 4,
    "Intron_gpI": 5, "Intron_gpII": 6, "riboswitch": 7, "IRES": 8,
    "HACA-box": 9, "scaRNA": 10, "leader": 11, "miRNA": 12,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
MAX_SEQ_LEN = {"RNABERT": 440, "RNAMSM": 512, "RNAFM": 512}
DISPLAY_NAME = {"RNAFM": "RNA-FM", "RNAMSM": "RNA-MSM", "RNABERT": "RNABERT"}


class ExactRNATokenizer:
    """Verified identical to transformers==4.41.0 RNATokenizer across all 3 baseline vocabs."""

    def __init__(self, vocab_file):
        self.vocab = {}
        with open(vocab_file, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                self.vocab[line.rstrip("\n")] = idx
        self.unk_id = self.vocab.get("[UNK]", None)

    def __call__(self, text):
        return {"input_ids": [self.vocab.get(t, self.unk_id) for t in text.strip().split()]}


class PreCollatedDataset(Dataset):
    """Bit-for-bit identical pre-collated items preserving exact SeqClsDataset order."""

    def __init__(self, ds, collator):
        self.xs, self.ys = [], []
        for i in range(len(ds)):
            out = collator([ds[i]])
            self.xs.append(out["input_ids"][0])
            self.ys.append(out["labels"][0])

    def __len__(self):
        return len(self.xs)

    def __getitem__(self, idx):
        return self.xs[idx], self.ys[idx]


def compute_metrics(y_true, y_pred):
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }


def per_class_breakdown(y_true, y_pred, dedup_mask, ov_mask):
    pc = {}
    for cid in range(13):
        cname = ID2LABEL[cid]
        c_all = (y_true == cid)
        c_ded = c_all & dedup_mask
        c_ov = c_all & ov_mask
        pc[cname] = {
            "n_all": int(np.sum(c_all)),
            "n_dedup": int(np.sum(c_ded)),
            "n_overlap": int(np.sum(c_ov)),
            "correct_all": int(np.sum(y_pred[c_all] == y_true[c_all])),
            "correct_dedup": int(np.sum(y_pred[c_ded] == y_true[c_ded])),
            "correct_overlap": int(np.sum(y_pred[c_ov] == y_true[c_ov])),
            "acc_all": float(np.mean(y_pred[c_all] == y_true[c_all])) if np.sum(c_all) > 0 else None,
            "acc_dedup": float(np.mean(y_pred[c_ded] == y_true[c_ded])) if np.sum(c_ded) > 0 else None,
            "acc_overlap": float(np.mean(y_pred[c_ov] == y_true[c_ov])) if np.sum(c_ov) > 0 else None,
        }
    return pc


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Re-train and evaluate RNAErnie_baselines on Full vs Dedup nRC.")
    parser.add_argument("--baselines-repo", required=True, help="Path to cloned CatIIIIIIII/RNAErnie_baselines")
    parser.add_argument("--models", nargs="+", default=["RNAFM", "RNAMSM", "RNABERT"], choices=["RNABERT", "RNAMSM", "RNAFM"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/baselines_eval_results.json")
    args = parser.parse_args()

    out_path = os.path.abspath(args.out)
    base = os.path.abspath(args.baselines_repo)
    sys.path.insert(0, base)
    os.chdir(base)

    from RNABERT.rnabert import BertModel
    from RNAMSM.model import MSATransformer
    import RNAFM.fm as fm
    from collators import SeqClsCollator
    from datasets import SeqClsDataset
    from losses import SeqClsLoss
    from seq_cls import RNABertForSeqCls, RNAFmForSeqCls, RNAMsmForSeqCls
    from utils import get_config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_results = {}

    for mname in args.models:
        set_seed(args.seed)
        t0 = time.time()
        max_len = MAX_SEQ_LEN[mname]
        tokenizer = ExactRNATokenizer(os.path.join(base, f"vocabs/{mname}.txt"))

        # Exact original SeqClsDataset (single RandomState(seed) shuffle at init)
        ds_tr = SeqClsDataset(fasta_dir=os.path.join(base, "data/seq_cls"), prefix="nRC", tokenizer=tokenizer, seed=args.seed, train=True)
        ds_te = SeqClsDataset(fasta_dir=os.path.join(base, "data/seq_cls"), prefix="nRC", tokenizer=tokenizer, seed=args.seed, train=False)

        tr_seq_set = set(s.upper().replace("U", "T") for s, _ in ds_tr.data)
        ov_mask = np.array([s.upper().replace("U", "T") in tr_seq_set for s, _ in ds_te.data])
        dedup_mask = ~ov_mask
        gt = np.array([LABEL2ID[lbl] for _, lbl in ds_te.data])

        collator = SeqClsCollator(max_seq_len=max_len, tokenizer=tokenizer, label2id=LABEL2ID, replace_T=True, replace_U=False)
        pc_tr = PreCollatedDataset(ds_tr, collator)
        pc_te = PreCollatedDataset(ds_te, collator)

        # Exact original base_classes.py DataLoader: shuffle=False, drop_last=False
        train_loader = DataLoader(pc_tr, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0)
        eval_loader = DataLoader(pc_te, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0)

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
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        loss_fn = SeqClsLoss().to(device)
        optimizer = AdamW(params=model.parameters(), lr=args.lr)

        best_full = {"f1": -1.0}
        best_dedup = {"f1": -1.0}
        history = []

        for ep in range(args.epochs):
            model.train()
            tot_loss = 0.0
            for x, y in train_loader:
                logits = model(x.to(device))
                loss = loss_fn(logits, y.to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                tot_loss += loss.item()

            model.eval()
            preds_list = []
            with torch.no_grad():
                for x, _ in eval_loader:
                    preds_list.append(torch.argmax(model(x.to(device)), dim=-1).cpu().numpy())
            preds = np.concatenate(preds_list, axis=0)

            mf = compute_metrics(gt, preds)
            md = compute_metrics(gt[dedup_mask], preds[dedup_mask])
            mo = compute_metrics(gt[ov_mask], preds[ov_mask])
            history.append({
                "epoch": ep,
                "loss": tot_loss / len(train_loader),
                "full_acc": mf["accuracy"],
                "full_f1": mf["f1"],
                "dedup_acc": md["accuracy"],
                "dedup_f1": md["f1"],
                "ov_acc": mo["accuracy"],
            })

            if mf["f1"] > best_full["f1"]:
                best_full = {
                    "epoch": ep,
                    "f1": mf["f1"],
                    "metrics_full": mf,
                    "metrics_dedup": md,
                    "metrics_overlap": mo,
                    "per_class": per_class_breakdown(gt, preds, dedup_mask, ov_mask),
                }
            if md["f1"] > best_dedup["f1"]:
                best_dedup = {
                    "epoch": ep,
                    "f1": md["f1"],
                    "metrics_full": mf,
                    "metrics_dedup": md,
                    "metrics_overlap": mo,
                    "per_class": per_class_breakdown(gt, preds, dedup_mask, ov_mask),
                }

        disp = DISPLAY_NAME[mname]
        all_results[disp] = {
            "n_params": n_params,
            "protocol": f"Original CatIIIIIIII/RNAErnie_baselines pipeline (bs={args.batch_size}, lr={args.lr:g}, epochs={args.epochs}, seed={args.seed})",
            "best_by_full": best_full,
            "best_by_dedup": best_dedup,
            "history": history,
        }
        mf, md = best_full["metrics_full"], best_full["metrics_dedup"]
        print(
            f"[{disp}] ep={best_full['epoch']} ({time.time()-t0:.1f}s) | "
            f"Full Acc={mf['accuracy']:.4f} F1={mf['f1']:.4f} MCC={mf['mcc']:.4f} | "
            f"Dedup Acc={md['accuracy']:.4f} F1={md['f1']:.4f} MCC={md['mcc']:.4f} "
            f"(Delta Acc={md['accuracy']-mf['accuracy']:+.4f})"
        )

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(all_results, f, indent=2)

    print(f"Saved complete baseline results -> {out_path}")


if __name__ == "__main__":
    main()
