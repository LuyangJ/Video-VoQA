import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
TINYLLAVA_ROOT = os.path.join(REPO_ROOT, "TinyLLaVA-Video-main")
if TINYLLAVA_ROOT not in sys.path:
    sys.path.append(TINYLLAVA_ROOT)

from adapters import get_adapter
from eval_core import eval_with_adapter


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--conv-mode", type=str, default="llama")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--num_frame", type=int, default=16)
    parser.add_argument("--max_frame", type=int, default=16)
    parser.add_argument("--answer-prompter", action="store_true")
    parser.add_argument("--image_aspect_ratio", type=str, default="pad")
    parser.add_argument("--adapter", type=str, default="tinyllava", choices=["tinyllava", "llamafactory"])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified eval runner for TinyLLaVA-Video benchmarks")
    sub = parser.add_subparsers(dest="benchmark", required=True)

    videomme = sub.add_parser("videomme", help="Video-MME evaluation")
    _add_common_args(videomme)
    videomme.add_argument("--question-file", type=str, required=True)
    videomme.add_argument("--image-folder", type=str, required=True)
    videomme.add_argument("--answers-file", type=str, required=True)
    videomme.add_argument("--duration", type=str, default="short")

    mvbench = sub.add_parser("mvbench", help="MVBench evaluation")
    _add_common_args(mvbench)
    mvbench.add_argument("--question-file", type=str, required=True)
    mvbench.add_argument("--image-folder", type=str, required=True)
    mvbench.add_argument("--answers-file", type=str, required=True)

    mlvu = sub.add_parser("mlvu", help="MLVU evaluation")
    _add_common_args(mlvu)
    mlvu.add_argument("--question-file", type=str, required=True)
    mlvu.add_argument("--video-folder", type=str, required=True)
    mlvu.add_argument("--answers-file", type=str, required=True)

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    adapter_cls = get_adapter(args.adapter)
    adapter = adapter_cls(args)
    eval_with_adapter(adapter, args)


if __name__ == "__main__":
    main()
