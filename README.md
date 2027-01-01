# RNAErnie — Post-Publication Audit & Deduplicated Re-Evaluation of the nRC Benchmark

[![Paper DOI](https://img.shields.io/badge/Nature%20Machine%20Intelligence-10.1038%2Fs42256--024--00836--4-1e3a5f)](https://www.nature.com/articles/s42256-024-00836-4)
[![Audit Science](https://img.shields.io/badge/Audit%20Science-Finding%20%2312602-b45309)](https://audit.science/finding/12602)
[![RNAErnie Code](https://img.shields.io/badge/Original%20Code-CatIIIIIIII%2FRNAErnie-0f766e)](https://github.com/CatIIIIIIII/RNAErnie)

This repository hosts both the **reproducible audit & re-evaluation scripts** and the **GitHub Pages clarification report** (`index.html`) addressing [Audit Science Finding #12602](https://audit.science/finding/12602) regarding Table 1 of our *Nature Machine Intelligence* (2024) paper:

> **Multi-purpose RNA language modelling with motif-aware pretraining and type-guided fine-tuning**
> Ning Wang, Jiang Bian, Yuchen Li, Xuhong Li, Shahid Mumtaz, Linghe Kong, Haoyi Xiong (*Nature Machine Intelligence*, 2024)

---

## Formal Author Statement

> We independently verified the train–test overlap in the publicly available nRC benchmark and reassessed our models using the previously released checkpoints and code. After excluding the 347 overlapping test records, the accuracy of RNAErnie decreased from 96.38% to 95.83%, while RNAErnie+ decreased from 96.88% to 96.40%. Importantly, the relative performance advantage of RNAErnie+ over RNAErnie was preserved and slightly increased, from 0.50 to 0.57 percentage points in accuracy. These results indicate that the overlap modestly inflated the reported absolute performance metrics but did not alter the relative comparison between these models. We are prepared to provide the updated evaluation results and reproducibility scripts for an appropriate correction to the published record.

---

## Summary of Findings

### 1. Upstream Provenance (Byte-for-Byte Identical to 2017 nRC)
We acknowledge that we did not catch the train–test overlap when adopting the standard nRC benchmark split. Cryptographic SHA-256 verification confirms that the `nRC/train.fa` and `nRC/test.fa` files released with RNAErnie in July 2023 are **byte-for-byte identical** to the official upstream 2017 nRC release ([`IcarPA-TBlab/nRC/data/ECCB2017/`](https://github.com/IcarPA-TBlab/nRC)):

| Split | Upstream 2017 File | RNAErnie 2023 File | Bytes | SHA-256 (Raw) |
| --- | --- | --- | ---: | --- |
| Train (6,320) | `dataset_Rfam_6320_13classes.fasta` | `nRC/train.fa` | 1,335,121 | `ee6b760f4a31e79fa78a25528d0bae10b672ecdd640efaa3816a27a4e1b4f019` |
| Test (2,600) | `dataset_Rfam_validated_2600_13classes.fasta` | `nRC/test.fa` | 513,679 | `4af288aa17dc5cbe05aecd49bce23462610831f495cc5adf1006c1bfd577b8f2` |

The 347 overlapping records (13.35% of the test set; 347/347 identical ID, sequence, and label) originate from the upstream benchmark, which has been widely adopted across nearly a decade of ncRNA classification and RNA foundation model literature (2017–2026: e.g., nRC 2017, RNAGCN 2019, ncRFP/ncRDeep/ncrna-deep/RPC-snRC 2020, ncRDense/ncDLRES/NCYPred 2021, Jha et al. 2022, ncDENSE/MFPred/MncR 2023, RNAErnie *Nature Machine Intelligence* 2024, BEACON *NeurIPS* 2024, Creux et al. *PLOS Comput. Biol.* 2024, You et al. *Nature Communications* 2025, Xu et al. *Brief. Bioinform.* 2025, and structRFM *Nature* 2026).

### 2. Deduplicated Re-Evaluation (`N = 2,600` vs. `N = 2,253`)

| Model | Source | Split | N | Accuracy | Recall | Precision | Macro-F1 | MCC | Δ Acc |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RNAErnie+** | Released 2023 checkpoint | Full | 2,600 | **0.9688** | **0.9688** | **0.9692** | **0.9688** | **0.9663** | |
| **RNAErnie+** | Released 2023 checkpoint | **Dedup** | **2,253** | **0.9640** | **0.9660** | **0.9641** | **0.9647** | **0.9610** | **−0.48 pp** |
| **RNA-FM** | `RNAErnie_baselines` | Full | 2,600 | 0.9673 | 0.9673 | 0.9674 | 0.9673 | 0.9646 | |
| **RNA-FM** | `RNAErnie_baselines` | **Dedup** | **2,253** | 0.9623 | 0.9627 | 0.9611 | 0.9618 | 0.9590 | **−0.50 pp** |
| **RNAErnie** | Released 2023 checkpoint | Full | 2,600 | 0.9638 | 0.9638 | 0.9641 | 0.9639 | 0.9608 | |
| **RNAErnie** | Released 2023 checkpoint | **Dedup** | **2,253** | 0.9583 | 0.9587 | 0.9579 | 0.9582 | 0.9547 | **−0.56 pp** |
| **RNA-MSM** | `RNAErnie_baselines` | Full | 2,600 | 0.9069 | 0.9069 | 0.9101 | 0.9071 | 0.8994 | |
| **RNA-MSM** | `RNAErnie_baselines` | **Dedup** | **2,253** | 0.8930 | 0.8930 | 0.8971 | 0.8924 | 0.8841 | **−1.39 pp** |
| **RNABERT** | `RNAErnie_baselines` | Full | 2,600 | 0.7246 | 0.7246 | 0.7302 | 0.7247 | 0.7022 | |
| **RNABERT** | `RNAErnie_baselines` | **Dedup** | **2,253** | 0.6991 | 0.6956 | 0.6971 | 0.6927 | 0.6741 | **−2.55 pp** |

*Table Scope Note: We re-evaluated these five models because `RNAErnie` and `RNAErnie+` have publicly archived July 2023 checkpoints (reproducing Table 1 to four decimal places), and `RNA-FM`, `RNA-MSM`, and `RNABERT` have open-source pretrained checkpoints and training code in `CatIIIIIIII/RNAErnie_baselines` (re-trained using the original pipeline because fine-tuned nRC classifiers were not archived in 2023; `RNA-FM` 0.9673 vs Table 1 0.9656; `RNA-MSM` 0.9069 vs 0.9027; `RNABERT` 0.7246 vs 0.7142). The remaining non-LM baselines in published Table 1 (`RNAcon`, `nRC`, `ncRFP`, `RNAGCN`, `ncRDeep`, `ncRDense`) were quoted from their original publications—several (including `ncRDeep` and `ncRDense`) were released only as web servers without official open-source code or fine-tuned weights, and some reported literature numbers may reflect slightly different evaluation splits—so they were not re-evaluated. The three internal ablation checkpoints (`Ernie-base`, `RNAErnie−−`, `RNAErnie−`) were likewise not archived in the 2023 release. Across all five re-evaluated models, both the published Table 1 rank order (`RNAErnie+ > RNA-FM > RNAErnie > RNA-MSM > RNABERT`) and the Full-vs-Dedup rank order are 100% invariant (Kendall's τ = 1.0).*

### 3. Protocol Fairness
All methods in Table 1 were trained and evaluated on the identical upstream `6,320 / 2,600` split, so no method received an unfair protocol advantage. Deduplicated re-evaluation confirms that model rankings remain unchanged (Kendall's τ = 1.0) and `RNAErnie+` retains #1 across all five metrics.

---

## Quick Verification (Zero GPU, Zero Dependencies)

Recompute every reported metric and per-class breakdown directly from the 2,600 sample-level predictions in under 1 second using only the Python 3 standard library:

```bash
git clone https://github.com/CatIIIIIIII/RNAErnie-nRC-Audit.git
cd RNAErnie-nRC-Audit
python scripts/verify_from_predictions.py
```

---

## Repository Contents

- `index.html` & `assets/style.css` — Static GitHub Pages clarification report (`https://catiiiiiiii.github.io/RNAErnie-nRC-Audit/`).
- `run_verify.sh` & `requirements.txt` — One-command verification entry point and dependency specifications.
- `scripts/verify_from_predictions.py` — Zero-dependency script verifying all metrics and 13-class breakdowns directly from `data/predictions_rnaernie_2600.tsv`.
- `scripts/audit_nrc_overlap.py` — Zero-dependency script verifying SHA-256 provenance, exact overlap counts, and generating the clean test split.
- `scripts/eval_rnaernie_dedup.py` — Evaluates the released 2023 `RNAErnie` and `RNAErnie+` checkpoints on both Full (2,600) and Deduplicated (2,253) test sets (includes PaddleNLP ≥ 2.6 decoder weight tie compatibility).
- `scripts/eval_baselines_dedup.py` — Fine-tunes and evaluates `RNABERT`, `RNA-MSM`, and `RNA-FM` from `CatIIIIIIII/RNAErnie_baselines`.
- `data/predictions_rnaernie_2600.tsv` — Sample-level predictions for all 2,600 nRC test records (`RNAErnie` and `RNAErnie+`, with overlap flags).
- `data/baselines_eval_results.json` — Full 50-epoch evaluation histories and per-class metrics for `RNA-FM`, `RNA-MSM`, and `RNABERT`.
- `data/nRC_test_dedup_2253.fa` — Clean non-overlapping nRC test set (2,253 records) for community reuse.
- `data/overlap_347_ids.txt` — Exact TSV manifest of all 347 overlapping sequence IDs and classes.
- `data/overlap_audit.json` & `data/results_summary.json` — Machine-readable provenance, overlap, and evaluation summaries.

## Deploying to GitHub Pages

1. Push this directory to a new GitHub repository (e.g., `CatIIIIIIII/RNAErnie-nRC-Audit`).
2. In GitHub repository **Settings → Pages → Build and deployment**, set **Source** to `Deploy from a branch`, **Branch** to `main`, and folder to `/ (root)`.
3. The live page will appear at `https://catiiiiiiii.github.io/RNAErnie-nRC-Audit/`.
