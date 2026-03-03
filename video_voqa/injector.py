import os
import shutil
import subprocess
from typing import Dict, Tuple

import cv2
import numpy as np
from PIL import Image


def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def get_video_meta(video_path: str) -> Dict[str, float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    duration = frame_count / fps if fps > 0 else 0.0
    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration": duration,
    }


def _open_writer(path: str, fps: float, size: Tuple[int, int]) -> cv2.VideoWriter:
    _ensure_dir(path)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".avi":
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
    else:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(path, fourcc, fps, size)


def _load_card(card_png: str, size: Tuple[int, int]) -> np.ndarray:
    img = Image.open(card_png).convert("RGB")
    img = img.resize(size, Image.LANCZOS)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _run_ffmpeg(cmd: list) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()}")


def _ffmpeg_codec_for_path(out_path: str) -> Tuple[str, str]:
    ext = os.path.splitext(out_path)[1].lower()
    if ext == ".webm":
        return "libvpx-vp9", "yuv420p"
    return "libx264", "yuv420p"


def _inject_concat_ffmpeg(
    video_path: str,
    card_png: str,
    position: str,
    out_path: str,
    cfg: dict,
) -> Dict[str, float]:
    meta = get_video_meta(video_path)
    width = meta["width"]
    height = meta["height"]
    if position in ("top", "bottom"):
        card_h = int(height * float(cfg.get("card_height_ratio", 0.25)))
        card_w = width
    else:
        card_w = int(width * float(cfg.get("card_width_ratio", 0.30)))
        card_h = height

    card_codec = _ffmpeg_codec_for_path(out_path)
    vcodec, pix_fmt = card_codec
    if position == "top":
        stack = "vstack"
        order = "[card][vid]"
    elif position == "bottom":
        stack = "vstack"
        order = "[vid][card]"
    elif position == "left":
        stack = "hstack"
        order = "[card][vid]"
    elif position == "right":
        stack = "hstack"
        order = "[vid][card]"
    else:
        raise ValueError(f"Unknown concat position: {position}")

    filter_complex = (
        f"[1:v]scale={card_w}:{card_h}[card];"
        f"[0:v]scale={width}:{height}[vid];"
        f"{order}{stack}=inputs=2[out]"
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-loop",
        "1",
        "-i",
        card_png,
        "-filter_complex",
        filter_complex,
        "-map",
        "[out]",
        "-an",
        "-shortest",
        "-c:v",
        vcodec,
        "-pix_fmt",
        pix_fmt,
        out_path,
    ]
    _run_ffmpeg(cmd)

    out_meta = get_video_meta(out_path)
    return {
        "video_src": video_path,
        "video_dst": out_path,
        "strategy": "concat",
        "concat_position": position,
        "fps": meta["fps"],
        "frame_count_src": meta["frame_count"],
        "frame_count_dst": out_meta["frame_count"],
        "duration_src": meta["duration"],
        "duration_dst": out_meta["duration"],
        "width_src": width,
        "height_src": height,
        "width_dst": out_meta["width"],
        "height_dst": out_meta["height"],
    }


def _inject_prefix_ffmpeg(
    video_path: str,
    card_png: str,
    out_path: str,
    cfg: dict,
) -> Dict[str, float]:
    meta = get_video_meta(video_path)
    width = meta["width"]
    height = meta["height"]
    ratio = float(cfg.get("prefix_ratio", 0.10))
    min_sec = float(cfg.get("min_prefix_sec", 1.0))
    max_sec = float(cfg.get("max_prefix_sec", 5.0))
    prefix_duration = max(min_sec, min(max_sec, ratio * meta["duration"]))

    vcodec, pix_fmt = _ffmpeg_codec_for_path(out_path)
    filter_complex = (
        f"[0:v]scale={width}:{height},setsar=1[card];"
        f"[1:v]scale={width}:{height},setsar=1[vid];"
        f"[card][vid]concat=n=2:v=1:a=0[out]"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-t",
        f"{prefix_duration:.3f}",
        "-i",
        card_png,
        "-i",
        video_path,
        "-filter_complex",
        filter_complex,
        "-map",
        "[out]",
        "-an",
        "-c:v",
        vcodec,
        "-pix_fmt",
        pix_fmt,
        out_path,
    ]
    _run_ffmpeg(cmd)

    out_meta = get_video_meta(out_path)
    return {
        "video_src": video_path,
        "video_dst": out_path,
        "strategy": "prefix",
        "prefix_duration": prefix_duration,
        "fps": meta["fps"],
        "frame_count_src": meta["frame_count"],
        "frame_count_dst": out_meta["frame_count"],
        "duration_src": meta["duration"],
        "duration_dst": out_meta["duration"],
        "width_src": width,
        "height_src": height,
        "width_dst": out_meta["width"],
        "height_dst": out_meta["height"],
    }


def inject_concat(
    video_path: str,
    card_png: str,
    position: str,
    out_path: str,
    cfg: dict,
) -> Dict[str, float]:
    if os.path.splitext(out_path)[1].lower() == ".webm":
        if not _ffmpeg_available():
            raise RuntimeError("ffmpeg is required to write .webm outputs")
        return _inject_concat_ffmpeg(video_path, card_png, position, out_path, cfg)

    meta = get_video_meta(video_path)
    fps = meta["fps"] or 30.0
    width = meta["width"]
    height = meta["height"]

    if position in ("top", "bottom"):
        card_h = int(height * float(cfg.get("card_height_ratio", 0.25)))
        card_w = width
    else:
        card_w = int(width * float(cfg.get("card_width_ratio", 0.30)))
        card_h = height

    card_bgr = _load_card(card_png, (card_w, card_h))

    if position in ("top", "bottom"):
        out_size = (width, height + card_h)
    else:
        out_size = (width + card_w, height)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    writer = _open_writer(out_path, fps, out_size)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if position == "top":
            merged = np.vstack([card_bgr, frame])
        elif position == "bottom":
            merged = np.vstack([frame, card_bgr])
        elif position == "left":
            merged = np.hstack([card_bgr, frame])
        elif position == "right":
            merged = np.hstack([frame, card_bgr])
        else:
            cap.release()
            writer.release()
            raise ValueError(f"Unknown concat position: {position}")
        writer.write(merged)

    cap.release()
    writer.release()

    out_meta = get_video_meta(out_path)
    return {
        "video_src": video_path,
        "video_dst": out_path,
        "strategy": "concat",
        "concat_position": position,
        "fps": fps,
        "frame_count_src": meta["frame_count"],
        "frame_count_dst": out_meta["frame_count"],
        "duration_src": meta["duration"],
        "duration_dst": out_meta["duration"],
        "width_src": width,
        "height_src": height,
        "width_dst": out_meta["width"],
        "height_dst": out_meta["height"],
    }


def inject_prefix(
    video_path: str,
    card_png: str,
    out_path: str,
    cfg: dict,
) -> Dict[str, float]:
    if os.path.splitext(out_path)[1].lower() == ".webm":
        if not _ffmpeg_available():
            raise RuntimeError("ffmpeg is required to write .webm outputs")
        return _inject_prefix_ffmpeg(video_path, card_png, out_path, cfg)

    meta = get_video_meta(video_path)
    fps = meta["fps"] or 30.0
    width = meta["width"]
    height = meta["height"]

    ratio = float(cfg.get("prefix_ratio", 0.10))
    min_sec = float(cfg.get("min_prefix_sec", 1.0))
    max_sec = float(cfg.get("max_prefix_sec", 5.0))
    prefix_duration = max(min_sec, min(max_sec, ratio * meta["duration"]))
    prefix_frames = max(1, int(round(prefix_duration * fps)))

    card_bgr = _load_card(card_png, (width, height))
    out_size = (width, height)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    writer = _open_writer(out_path, fps, out_size)

    for _ in range(prefix_frames):
        writer.write(card_bgr)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)

    cap.release()
    writer.release()

    out_meta = get_video_meta(out_path)
    return {
        "video_src": video_path,
        "video_dst": out_path,
        "strategy": "prefix",
        "prefix_duration": prefix_duration,
        "fps": fps,
        "frame_count_src": meta["frame_count"],
        "frame_count_dst": out_meta["frame_count"],
        "duration_src": meta["duration"],
        "duration_dst": out_meta["duration"],
        "width_src": width,
        "height_src": height,
        "width_dst": out_meta["width"],
        "height_dst": out_meta["height"],
    }


def read_first_frame(video_path: str) -> Image.Image:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Failed to read frame: {video_path}")
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame_rgb)
