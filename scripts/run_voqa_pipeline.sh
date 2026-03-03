#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_voqa_pipeline.sh videomme unpack [src_dir] [dst_dir]
  bash scripts/run_voqa_pipeline.sh videomme generate [extra args...]
  bash scripts/run_voqa_pipeline.sh mvbench unpack [src_dir] [dst_dir]
  bash scripts/run_voqa_pipeline.sh mvbench generate [extra args...]
  bash scripts/run_voqa_pipeline.sh mlvu generate [extra args...]

Examples:
  bash scripts/run_voqa_pipeline.sh videomme unpack
  bash scripts/run_voqa_pipeline.sh videomme generate --question-file datasets/eval/Video-MME/videomme/test-00000-of-00001.parquet \
    --video-dir datasets/eval/Video-MME_unpacked/data --output-root outputs --tag voqa_v1 --limit 20

  bash scripts/run_voqa_pipeline.sh mvbench unpack
  bash scripts/run_voqa_pipeline.sh mvbench generate --video-root datasets/eval/MVBench_unpacked/video --output-root outputs --tag voqa_v1 --limit 20
EOF
}

if [ $# -lt 2 ]; then
  usage
  exit 1
fi

DATASET="$1"
ACTION="$2"
shift 2

case "$DATASET" in
  videomme)
    if [ "$ACTION" = "unpack" ]; then
      bash scripts/unpack_videomme.sh "$@"
    elif [ "$ACTION" = "generate" ]; then
      python scripts/generate_videomme_voqa.py "$@"
    else
      usage
      exit 1
    fi
    ;;
  mvbench)
    if [ "$ACTION" = "unpack" ]; then
      bash scripts/unpack_mvbench.sh "$@"
    elif [ "$ACTION" = "generate" ]; then
      python scripts/generate_mvbench_voqa.py "$@"
    else
      usage
      exit 1
    fi
    ;;
  mlvu)
    if [ "$ACTION" = "generate" ]; then
      python scripts/generate_mlvu_voqa.py "$@"
    else
      usage
      exit 1
    fi
    ;;
  *)
    usage
    exit 1
    ;;
 esac
