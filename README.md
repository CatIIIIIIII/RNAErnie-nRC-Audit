# RNAErnie — Post-Publication Audit & Deduplicated Re-Evaluation of the nRC Benchmark

[![Paper DOI](https://img.shields.io/badge/Nature%20Machine%20Intelligence-10.1038%2Fs42256--024--00836--4-1e3a5f)](https://www.nature.com/articles/s42256-024-00836-4)
[![Audit Science](https://img.shields.io/badge/Audit%20Science-Finding%20%2312602-b45309)](https://audit.science/finding/12602)
[![RNAErnie Code](https://img.shields.io/badge/Original%20Code-CatIIIIIIII%2FRNAErnie-0f766e)](https://github.com/CatIIIIIIII/RNAErnie)

This repository hosts both the **reproducible audit & re-evaluation scripts** and the **GitHub Pages clarification report** (`index.html`) addressing [Audit Science Finding #12602](https://audit.science/finding/12602) regarding Table 1 of our *Nature Machine Intelligence* (2024) paper:

> **Multi-purpose RNA language modelling with motif-aware pretraining and type-guided fine-tuning**
> Ning Wang, Jiang Bian, Yuchen Li, Xuhong Li, Shahid Mumtaz, Linghe Kong, Haoyi Xiong (*Nature Machine Intelligence*, 2024)

---

## Formal Author Statement

> We independently verified the train–test overlap in the publicly available nRC benchmark and reassessed our models using the previously released checkpoints and code. After excluding the 347 overlapping test records, the accuracy of RNAErnie decreased from 96.38% to 95.83%, while RNAErnie+ decreased from 96.88% to 96.40%. Importantly, the observed relative performance ordering between RNAErnie+ and RNAErnie was preserved (0.50 percentage points on the full test split and 0.58 percentage points after deduplication). These results indicate that the overlap modestly inflated the reported absolute performance metrics but did not alter the relative comparison between these models. We are prepared to provide the updated evaluation results and reproducibility scripts for an appropriate correction to the published record.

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
| **RNA-FM** | `RNAErnie_baselines` | Full | 2,600 | 0.9654 | 0.9654 | 0.9655 | 0.9654 | 0.9625 | |
| **RNA-FM** | `RNAErnie_baselines` | **Dedup** | **2,253** | 0.9601 | 0.9597 | 0.9586 | 0.9590 | 0.9566 | **−0.53 pp** |
| **RNAErnie** | Released 2023 checkpoint | Full | 2,600 | 0.9638 | 0.9638 | 0.9641 | 0.9639 | 0.9608 | |
| **RNAErnie** | Released 2023 checkpoint | **Dedup** | **2,253** | 0.9583 | 0.9587 | 0.9579 | 0.9582 | 0.9547 | **−0.56 pp** |
| **RNA-MSM** | `RNAErnie_baselines` | Full | 2,600 | 0.8962 | 0.8962 | 0.9017 | 0.8967 | 0.8879 | |
| **RNA-MSM** | `RNAErnie_baselines` | **Dedup** | **2,253** | 0.8815 | 0.8837 | 0.8866 | 0.8811 | 0.8719 | **−1.47 pp** |
| **RNABERT** | `RNAErnie_baselines` | Full | 2,600 | 0.7081 | 0.7081 | 0.7258 | 0.7131 | 0.6845 | |
| **RNABERT** | `RNAErnie_baselines` | **Dedup** | **2,253** | 0.6733 | 0.6668 | 0.6846 | 0.6711 | 0.6462 | **−3.48 pp** |

*Table Scope & Protocol Note: This retrospective audit uses two distinct protocols: (1) `RNAErnie` and `RNAErnie+` were evaluated directly from their publicly archived July 2023 fine-tuned checkpoints (reproducing the published accuracies to four decimal places); (2) `RNA-FM`, `RNA-MSM`, and `RNABERT`—whose fine-tuned nRC classifiers were not archived in 2023—were re-trained for 50 epochs from open-source pretrained checkpoints using `CatIIIIIIII/RNAErnie_baselines` and evaluated at the final epoch without test-set epoch selection (`RNA-FM` 0.9654 vs Table 1 0.9656; `RNA-MSM` 0.8962 vs 0.9027; `RNABERT` 0.7081 vs 0.7142). The remaining literature baselines were originally reported using results cited from prior publications. We did not have access to the corresponding fine-tuned checkpoints or sample-level predictions and therefore did not include them in this retrospective re-evaluation. The three internal ablation checkpoints (`Ernie-base`, `RNAErnie−−`, `RNAErnie−`) were likewise not archived in the 2023 release.*

### 3. Shared Benchmark Split and Ranking Stability
All five models included in our re-evaluation (`RNAErnie+` and `RNAErnie` from their released 2023 checkpoints; `RNA-FM`, `RNA-MSM`, and `RNABERT` re-trained and evaluated at the final epoch) used the same upstream nRC training and test split. After removing the 347 overlapping test records, the observed relative performance ordering of these five models was preserved across all five evaluation metrics (Kendall's τ = 1.0), with `RNAErnie+` retaining #1.

---

## Quick Verification (Zero GPU, Zero Dependencies)

Reviewers and editors can independently recompute all reported metrics for all five re-evaluated models (`RNAErnie+`, `RNA-FM`, `RNAErnie`, `RNA-MSM`, `RNABERT`) and the 13-class breakdowns from the released 2,600 sample-level predictions (`data/predictions_rnaernie_2600.tsv` and `data/predictions_baselines_2600.tsv`) using only the Python 3 standard library:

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
- `data/predictions_baselines_2600.tsv` — Sample-level predictions for all 2,600 nRC test records (`RNA-FM`, `RNA-MSM`, and `RNABERT` at the final epoch, with overlap flags).
- `data/baselines_eval_results.json` — Complete final-epoch metrics, per-class breakdowns, and 50-epoch training loss curves for `RNA-FM`, `RNA-MSM`, and `RNABERT`.
- `data/nRC_test_dedup_2253.fa` — Clean non-overlapping nRC test set (2,253 records) for community reuse.
- `data/overlap_347_ids.txt` — Exact TSV manifest of all 347 overlapping sequence IDs and classes.
- `data/overlap_audit.json` & `data/results_summary.json` — Machine-readable provenance, overlap, and evaluation summaries.

## Deploying to GitHub Pages

1. Push this directory to a new GitHub repository (e.g., `CatIIIIIIII/RNAErnie-nRC-Audit`).
2. In GitHub repository **Settings → Pages → Build and deployment**, set **Source** to `Deploy from a branch`, **Branch** to `main`, and folder to `/ (root)`.
3. The live page will appear at `https://catiiiiiiii.github.io/RNAErnie-nRC-Audit/`.
