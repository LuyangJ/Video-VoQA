import argparse
import json
import os
import random
import sys
from typing import Dict, List

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import pandas as pd

from video_voqa.injector import get_video_meta, inject_concat, inject_prefix
from video_voqa.renderer import render_card_to_path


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


def _get_card_size(meta: Dict, strategy: str, inject_cfg: Dict) -> tuple:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--question-file", required=True)
    parser.add_argument("--video-dir", required=True)
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--tag", default="voqa_v1")
    parser.add_argument("--strategy", choices=["concat", "prefix"], default="concat")
    parser.add_argument("--concat-position", choices=["top", "bottom", "left", "right"], default="top")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--font-path", default=None)
    parser.add_argument("--font-size", type=int, default=32)
    args = parser.parse_args()

    random.seed(args.seed)

    render_cfg = _default_render_cfg()
    if args.font_path:
        render_cfg["font_path"] = args.font_path
    render_cfg["font_size"] = args.font_size

    inject_cfg = _default_inject_cfg()
    inject_cfg["concat_position"] = args.concat_position

    df = pd.read_parquet(args.question_file)
    records = df.to_dict(orient="records")
    random.shuffle(records)

    output_dir = os.path.join(
        args.output_root, "testsets", "video_mme", f"tag={args.tag}", "data"
    )
    card_cache = os.path.join(
        args.output_root, "cache", "cards", f"tag={args.tag}", "video_mme"
    )
    manifest_dir = os.path.join(
        args.output_root, "manifests", "video_mme", f"tag={args.tag}"
    )
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(manifest_dir, exist_ok=True)

    manifest_path = os.path.join(manifest_dir, "manifest.jsonl")

    processed = 0
    with open(manifest_path, "w", encoding="utf-8") as mf:
        for row in records:
            if processed >= args.limit:
                break
            video_id = row["videoID"]
            video_src = os.path.join(args.video_dir, f"{video_id}.mp4")
            if not os.path.exists(video_src):
                continue

            try:
                meta = get_video_meta(video_src)
                card_size = _get_card_size(meta, args.strategy, inject_cfg)
                options = _build_options(row.get("options", []))
                card_png = render_card_to_path(
                    row["question"], options, card_size, render_cfg, card_cache
                )
                video_dst = os.path.join(output_dir, f"{video_id}.mp4")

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
                    "benchmark": "video_mme",
                    "split": row.get("duration", "unknown"),
                    "sample_id": row.get("question_id", ""),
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
                    "benchmark": "video_mme",
                    "split": row.get("duration", "unknown"),
                    "sample_id": row.get("question_id", ""),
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
