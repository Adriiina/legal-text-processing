#!/usr/bin/env bash
set -euo pipefail

EMB_DIR="data/processed/embeddings"
OUT_DIR="models/kmeans"

# Compare inertia and silhouette scores for several values of K.
python -m src.ltm.clustering \
  --emb-dir "$EMB_DIR" \
  --out-dir "$OUT_DIR" \
  --k 50 75 100 \
  --init k-means++ \
  --max-iter 300 \
  --n-init 10 \
  --random-state 42

