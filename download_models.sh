#!/usr/bin/env bash
# Download three quantizations of one small instruct model for the benchmark.
# Requires: pip install -U "huggingface_hub[cli]"
# If a filename has changed, check the "Files" tab on the model page and update it below.
set -euo pipefail

REPO="${REPO:-Qwen/Qwen2.5-1.5B-Instruct-GGUF}"
DEST="${DEST:-models}"
FILES=(
  "qwen2.5-1.5b-instruct-q4_k_m.gguf"
  "qwen2.5-1.5b-instruct-q5_k_m.gguf"
  "qwen2.5-1.5b-instruct-q8_0.gguf"
)

mkdir -p "$DEST"
for f in "${FILES[@]}"; do
  echo "Downloading $f ..."
  huggingface-cli download "$REPO" "$f" --local-dir "$DEST"
done
ls -lh "$DEST"
