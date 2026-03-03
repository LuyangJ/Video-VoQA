import argparse
import json
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from video_voqa.injector import get_video_meta, inject_concat, inject_prefix
from video_voqa.renderer import render_card_to_path


DATA_LIST = {
    "Fine-grained Pose": ("fine_grained_pose.json", "/nturgbd/", "video_avi", False),
    "Episodic Reasoning": ("episodic_reasoning.json", "/tvqa/frames_fps3_hq/", "frame", True),
    "Action Sequence": ("action_sequence.json", "/star/Charades_v1_480/", "video", True),
    "Action Prediction": ("action_prediction.json", "/star/Charades_v1_480/", "video", True),
    "Action Antonym": ("action_antonym.json", "/ssv2_video/", "video_webm", False),
    "Fine-grained Action": ("fine_grained_action.json", "/Moments_in_Time_Raw/videos/", "video", False),
    "Unexpected Action": ("unexpected_action.json", "/FunQA_test/test/", "video", False),
    "Object Existence": ("object_existence.json", "/clevrer/video_validation/", "video", False),
    "Object Interaction": ("object_interaction.json", "/star/Charades_v1_480/", "video", True),
    "Object Shuffle": ("object_shuffle.json", "/perception/videos/", "video", False),
    "Moving Direction": ("moving_direction.json", "/clevrer/video_validation/", "video", False),
    "Action Localization": ("action_localization.json", "/sta/sta_video/", "video", True),
    "Scene Transition": ("scene_transition.json", "/scene_qa/video/", "video", False),
    "Action Count": ("action_count.json", "/perception/videos/", "video", False),
    "Moving Count": ("moving_count.json", "/clevrer/video_validation/", "video", False),
    "Moving Attribute": ("moving_attribute.json", "/clevrer/video_validation/", "video", False),
    "State Change": ("state_change.json", "/perception/videos/", "video", False),
    "Character Order": ("character_order.json", "/perception/videos/", "video", False),
    "Egocentric Navigation": ("egocentric_navigation.json", "/vlnqa/", "video", False),
    "Counterfactual Inference": ("counterfactual_inference.json", "/clevrer/video_validation/", "video", False),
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


def _join_prefix(root: str, prefix: str, name: str) -> str:
    return os.path.join(root, prefix.lstrip("/"), name)


def _list_frames(frame_dir: str) -> List[str]:
    if not os.path.isdir(frame_dir):
        return []
    frames = [f for f in os.listdir(frame_dir) if f.lower().endswith(".jpg")]
    frames.sort()
    return [os.path.join(frame_dir, f) for f in frames]


def _infer_frame_pattern(frame_path: str) -> Tuple[int, str]:
    name = os.path.basename(frame_path)
    stem, _ext = os.path.splitext(name)
    width = len(stem)
    return width, _ext


def _save_frame(img: Image.Image, out_dir: str, index: int, width: int, ext: str) -> None:
    name = f"{index:0{width}d}{ext}"
    out_path = os.path.join(out_dir, name)
    img.save(out_path)


def _concat_frame(frame_img: Image.Image, card_img: Image.Image, position: str) -> Image.Image:
    if position == "top":
        out = Image.new("RGB", (frame_img.width, frame_img.height + card_img.height))
        out.paste(card_img, (0, 0))
        out.paste(frame_img, (0, card_img.height))
        return out
    if position == "bottom":
        out = Image.new("RGB", (frame_img.width, frame_img.height + card_img.height))
        out.paste(frame_img, (0, 0))
        out.paste(card_img, (0, frame_img.height))
        return out
    if position == "left":
        out = Image.new("RGB", (frame_img.width + card_img.width, frame_img.height))
        out.paste(card_img, (0, 0))
        out.paste(frame_img, (card_img.width, 0))
        return out
    if position == "right":
        out = Image.new("RGB", (frame_img.width + card_img.width, frame_img.height))
        out.paste(frame_img, (0, 0))
        out.paste(card_img, (frame_img.width, 0))
        return out
    raise ValueError(f"Unknown concat position: {position}")


def _frame_meta(frame_path: str) -> Dict[str, int]:
    img = Image.open(frame_path).convert("RGB")
    return {"width": img.width, "height": img.height}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mvbench-root", default="datasets/eval/MVBench")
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
    parser.add_argument("--allow-frame", action="store_true")
    parser.add_argument("--frame-fps", type=float, default=3.0)
    args = parser.parse_args()

    random.seed(args.seed)

    question_dir = args.question_dir or os.path.join(args.mvbench_root, "json")
    video_root = args.video_root or os.path.join(args.mvbench_root, "video")

    render_cfg = _default_render_cfg()
    if args.font_path:
        render_cfg["font_path"] = args.font_path
    render_cfg["font_size"] = args.font_size

    inject_cfg = _default_inject_cfg()
    inject_cfg["concat_position"] = args.concat_position

    output_root = os.path.join(args.output_root, "testsets", "mvbench", f"tag={args.tag}")
    card_cache = os.path.join(args.output_root, "cache", "cards", f"tag={args.tag}", "mvbench")
    manifest_dir = os.path.join(args.output_root, "manifests", "mvbench", f"tag={args.tag}")
    os.makedirs(output_root, exist_ok=True)
    os.makedirs(manifest_dir, exist_ok=True)

    allow_tasks = None
    if args.task_types:
        allow_tasks = {name.strip() for name in args.task_types.split(",") if name.strip()}

    manifest_path = os.path.join(manifest_dir, "manifest.jsonl")

    processed = 0
    with open(manifest_path, "w", encoding="utf-8") as mf:
        for task_type, (json_name, prefix, data_type, _bound) in DATA_LIST.items():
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

                question = item.get("question")
                options = item.get("candidates")
                video_name = item.get("video")
                if not question or not options or not video_name:
                    continue

                try:
                    if data_type == "frame":
                        if not args.allow_frame:
                            manifest = {
                                "benchmark": "mvbench",
                                "task_type": task_type,
                                "data_type": data_type,
                                "video_src": "",
                                "video_dst": "",
                                "status": "fail",
                                "error_msg": "frame data type requires --allow-frame",
                            }
                            mf.write(json.dumps(manifest, ensure_ascii=True) + "\n")
                            continue

                        frame_dir = _join_prefix(video_root, prefix, video_name)
                        frames = _list_frames(frame_dir)
                        if not frames:
                            continue

                        frame_meta = _frame_meta(frames[0])
                        card_size = _get_card_size(frame_meta, args.strategy, inject_cfg)
                        card_png = render_card_to_path(question, _build_options(options), card_size, render_cfg, card_cache)
                        card_img = Image.open(card_png).convert("RGB")

                        dst_dir = os.path.join(output_root, prefix.lstrip("/"), video_name)
                        os.makedirs(dst_dir, exist_ok=True)

                        width, ext = _infer_frame_pattern(frames[0])
                        prefix_sec = None
                        if args.strategy == "concat":
                            for frame_path in frames:
                                frame_img = Image.open(frame_path).convert("RGB")
                                merged = _concat_frame(frame_img, card_img, inject_cfg["concat_position"])
                                out_path = os.path.join(dst_dir, os.path.basename(frame_path))
                                merged.save(out_path)
                        else:
                            total_frames = len(frames)
                            duration = total_frames / args.frame_fps if args.frame_fps > 0 else 0.0
                            prefix_sec = max(
                                inject_cfg["min_prefix_sec"],
                                min(inject_cfg["max_prefix_sec"], inject_cfg["prefix_ratio"] * duration),
                            )
                            prefix_frames = max(1, int(round(prefix_sec * args.frame_fps)))

                            idx = 1
                            for _ in range(prefix_frames):
                                _save_frame(card_img, dst_dir, idx, width, ext)
                                idx += 1
                            for frame_path in frames:
                                frame_img = Image.open(frame_path).convert("RGB")
                                _save_frame(frame_img, dst_dir, idx, width, ext)
                                idx += 1

                        manifest = {
                            "benchmark": "mvbench",
                            "task_type": task_type,
                            "data_type": data_type,
                            "video_src": frame_dir,
                            "video_dst": dst_dir,
                            "strategy": args.strategy,
                            "concat_position": inject_cfg["concat_position"] if args.strategy == "concat" else None,
                            "prefix_duration": prefix_sec if args.strategy == "prefix" else None,
                            "render_cfg": render_cfg,
                            "inject_cfg": inject_cfg,
                            "status": "success",
                        }
                        mf.write(json.dumps(manifest, ensure_ascii=True) + "\n")
                        processed += 1
                        continue

                    video_src = _join_prefix(video_root, prefix, video_name)
                    if not os.path.exists(video_src):
                        continue

                    meta = get_video_meta(video_src)
                    card_size = _get_card_size(meta, args.strategy, inject_cfg)
                    card_png = render_card_to_path(question, _build_options(options), card_size, render_cfg, card_cache)

                    video_dst = _join_prefix(output_root, prefix, video_name)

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
                        "benchmark": "mvbench",
                        "task_type": task_type,
                        "data_type": data_type,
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
                        "benchmark": "mvbench",
                        "task_type": task_type,
                        "data_type": data_type,
                        "video_src": video_name,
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
