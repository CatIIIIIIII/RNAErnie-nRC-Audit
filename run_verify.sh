#!/usr/bin/env bash
set -euo pipefail

echo "[1/2] Verifying all RNAErnie & RNAErnie+ metrics from 2,600 per-sample predictions (no GPU needed)..."
python3 scripts/verify_from_predictions.py

if [[ -n "${NRC_TRAIN:-}" && -n "${NRC_TEST:-}" ]]; then
  echo ""
  echo "[2/2] Re-verifying SHA-256 provenance and overlap split from raw FASTA..."
  python3 scripts/audit_nrc_overlap.py --train "$NRC_TRAIN" --test "$NRC_TEST"
else
  echo ""
  echo "[2/2] Tip: pass NRC_TRAIN=/path/to/train.fa NRC_TEST=/path/to/test.fa to also verify raw FASTA SHA-256 hashes."
fi
