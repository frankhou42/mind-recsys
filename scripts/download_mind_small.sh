#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
data_dir="$project_dir/data"
mkdir -p "$data_dir"

echo "Microsoft's original MIND blob currently rejects public access with HTTP 409."
echo "Downloading the RecZoo MIND-small mirror from Hugging Face instead."
curl -fL --retry 3 \
  "https://huggingface.co/datasets/reczoo/MIND_small_x1/resolve/main/MIND_small_x1.zip?download=true" \
  -o "$data_dir/MIND_small_x1.zip"
echo "MIND-small mirror saved under $data_dir and will be streamed without extraction"
