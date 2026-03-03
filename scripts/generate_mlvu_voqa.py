import argparse
import json
import os
import random
import sys
from typing import Dict, List, Tuple

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from video_voqa.injector import get_video_meta, inject_concat, inject_prefix
from video_voqa.renderer import render_card_to_path


DATA_LIST = {
    "count": ("4_count.json", "4_count"),
    "ego": ("3_ego.json", "3_ego"),
    "needle": ("2_needle.json", "2_needle"),
    "order": ("5_order.json", "5_order"),
    "plotQA": ("1_plotQA.json", "1_plotQA"),
    "anomaly_reco": ("6_anomaly_reco.json", "6_anomaly_reco"),
    "topic_reasoning": ("7_topic_reasoning.json", "7_topic_reasoning"),
}


def _default_render_cfg() -> Dict:
    return {
        "bg_color": [255, 255, 255],
        "text_color": [0, 0, 0],
        "border_color": [0, 0, 0],
        "border_width": 2,
        "padding": 16,
        "line_spacing": 4,
        "font_size": 32,
        "font_path": None,
        "max_lines": 20,
        "wrap_width_ratio": 0.9,
    }


def _default_inject_cfg() -> Dict:
    return {
        "concat_position": "top",
        "card_height_ratio": 0.25,
        "card_width_ratio": 0.30,
        "prefix_ratio": 0.10,
        "min_prefix_sec": 1.0,
        "max_prefix_sec": 5.0,
    }


def _build_options(options: List[str]) -> List[str]:
    return [opt.strip() for opt in options]


def _get_card_size(meta: Dict, strategy: str, inject_cfg: Dict) -> Tuple[int, int]:
    width = meta["width"]
    height = meta["height"]
    if strategy == "concat":
        pos = inject_cfg["concat_position"]
        if pos in ("top", "bottom"):
            card_h = int(height * float(inject_cfg["card_height_ratio"]))
            return (width, card_h)
        card_w = int(width * float(inject_cfg["card_width_ratio"]))
        return (card_w, height)
    return (width, height)


def _safe_get(item: dict, key: str, default=None):
    val = item.get(key, default)
    if isinstance(val, str):
        return val.strip()
    return val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlvu-root", default="datasets/eval/MLVU")
    parser.add_argument("--video-root", default=None)
    parser.add_argument("--question-dir", default=None)
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--tag", default="voqa_v1")
    parser.add_argument("--strategy", choices=["concat", "prefix"], default="concat")
    parser.add_argument("--concat-position", choices=["top", "bottom", "left", "right"], default="top")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--font-path", default=None)
    parser.add_argument("--font-size", type=int, default=32)
    parser.add_argument("--task-types", default=None, help="Comma-separated task names.")
    args = parser.parse_args()

    random.seed(args.seed)

    question_dir = args.question_dir or os.path.join(args.mlvu_root, "json")
    video_root = args.video_root or os.path.join(args.mlvu_root, "video")

    render_cfg = _default_render_cfg()
    if args.font_path:
        render_cfg["font_path"] = args.font_path
    render_cfg["font_size"] = args.font_size

    inject_cfg = _default_inject_cfg()
    inject_cfg["concat_position"] = args.concat_position

    output_root = os.path.join(args.output_root, "testsets", "mlvu", f"tag={args.tag}")
    card_cache = os.path.join(args.output_root, "cache", "cards", f"tag={args.tag}", "mlvu")
    manifest_dir = os.path.join(args.output_root, "manifests", "mlvu", f"tag={args.tag}")
    os.makedirs(output_root, exist_ok=True)
    os.makedirs(manifest_dir, exist_ok=True)

    allow_tasks = None
    if args.task_types:
        allow_tasks = {name.strip() for name in args.task_types.split(",") if name.strip()}

    manifest_path = os.path.join(manifest_dir, "manifest.jsonl")

    processed = 0
    with open(manifest_path, "w", encoding="utf-8") as mf:
        for task_type, (json_name, video_subdir) in DATA_LIST.items():
            if allow_tasks and task_type not in allow_tasks:
                continue
            json_path = os.path.join(question_dir, json_name)
            if not os.path.exists(json_path):
                continue

            with open(json_path, "r", encoding="utf-8") as f:
                data_list = json.load(f)

            for item in data_list:
                if processed >= args.limit:
                    return

                question = _safe_get(item, "question")
                options = item.get("candidates")
                video_name = _safe_get(item, "video")
                if not question or not options or not video_name:
                    continue

                video_src = os.path.join(video_root, video_subdir, video_name)
                if not os.path.exists(video_src):
                    continue

                try:
                    meta = get_video_meta(video_src)
                    card_size = _get_card_size(meta, args.strategy, inject_cfg)
                    card_png = render_card_to_path(question, _build_options(options), card_size, render_cfg, card_cache)

                    video_dst = os.path.join(output_root, video_subdir, video_name)

                    if args.strategy == "concat":
                        info = inject_concat(
                            video_src,
                            card_png,
                            inject_cfg["concat_position"],
                            video_dst,
                            inject_cfg,
                        )
                    else:
                        info = inject_prefix(video_src, card_png, video_dst, inject_cfg)

                    manifest = {
                        "benchmark": "mlvu",
                        "task_type": task_type,
                        "video_src": video_src,
                        "video_dst": video_dst,
                        "strategy": info["strategy"],
                        "concat_position": info.get("concat_position"),
                        "prefix_duration": info.get("prefix_duration"),
                        "render_cfg": render_cfg,
                        "inject_cfg": inject_cfg,
                        "status": "success",
                    }
                    mf.write(json.dumps(manifest, ensure_ascii=True) + "\n")
                    processed += 1
                except Exception as exc:
                    manifest = {
                        "benchmark": "mlvu",
                        "task_type": task_type,
                        "video_src": video_src,
                        "video_dst": "",
                        "strategy": args.strategy,
                        "concat_position": inject_cfg.get("concat_position"),
                        "prefix_duration": None,
                        "render_cfg": render_cfg,
                        "inject_cfg": inject_cfg,
                        "status": "fail",
                        "error_msg": str(exc),
                    }
                    mf.write(json.dumps(manifest, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
