#!/usr/bin/env bash
set -euo pipefail

SRC_DIR="${1:-datasets/eval/MVBench/video}"
DST_DIR="${2:-datasets/eval/MVBench_unpacked/video}"

if [ ! -d "$SRC_DIR" ]; then
  echo "Source directory not found: $SRC_DIR" >&2
  exit 1
fi

mkdir -p "$DST_DIR"

shopt -s nullglob
zips=("$SRC_DIR"/*.zip)
if [ ${#zips[@]} -eq 0 ]; then
  echo "No .zip files found in $SRC_DIR" >&2
  exit 1
fi

for z in "${zips[@]}"; do
  echo "Unpacking $z -> $DST_DIR"
  unzip -q -n "$z" -d "$DST_DIR"
done

echo "Done. Videos are under $DST_DIR"
