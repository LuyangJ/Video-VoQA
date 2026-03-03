import hashlib
import json
import os
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont


def _load_font(font_path: Optional[str], font_size: int) -> ImageFont.FreeTypeFont:
    if font_path:
        try:
            return ImageFont.truetype(font_path, font_size)
        except OSError:
            pass
    return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> List[str]:
    if not text:
        return [""]
    words = text.split()
    lines = []
    current = words[0]
    for word in words[1:]:
        test = f"{current} {word}"
        if draw.textbbox((0, 0), test, font=font)[2] <= max_width:
            current = test
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _format_prompt(question_text: str, options: Optional[List[str]]) -> List[str]:
    lines = [f"Q: {question_text.strip()}"]
    if options:
        for idx, opt in enumerate(options):
            label = chr(ord("A") + idx)
            lines.append(f"({label}) {opt}")
    return lines


def render_card(
    question_text: str,
    options: Optional[List[str]],
    card_size: Tuple[int, int],
    render_cfg: dict,
) -> Image.Image:
    width, height = card_size
    bg_color = tuple(render_cfg.get("bg_color", [255, 255, 255]))
    text_color = tuple(render_cfg.get("text_color", [0, 0, 0]))
    border_color = tuple(render_cfg.get("border_color", [0, 0, 0]))
    border_width = int(render_cfg.get("border_width", 2))
    padding = int(render_cfg.get("padding", 16))
    line_spacing = int(render_cfg.get("line_spacing", 4))
    font_size = int(render_cfg.get("font_size", 24))
    font_path = render_cfg.get("font_path")
    max_lines = int(render_cfg.get("max_lines", 20))
    wrap_width_ratio = float(render_cfg.get("wrap_width_ratio", 0.9))

    img = Image.new("RGB", (width, height), color=bg_color)
    draw = ImageDraw.Draw(img)

    if border_width > 0:
        draw.rectangle(
            [0, 0, width - 1, height - 1],
            outline=border_color,
            width=border_width,
        )

    font = _load_font(font_path, font_size)
    max_text_width = int((width - 2 * padding) * wrap_width_ratio)

    raw_lines = _format_prompt(question_text, options)
    wrapped = []
    for line in raw_lines:
        wrapped.extend(_wrap_text(draw, line, font, max_text_width))
    wrapped = wrapped[:max_lines]

    y = padding
    for line in wrapped:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_height = bbox[3] - bbox[1]
        if y + line_height > height - padding:
            break
        draw.text((padding, y), line, fill=text_color, font=font)
        y += line_height + line_spacing

    return img


def render_card_to_path(
    question_text: str,
    options: Optional[List[str]],
    card_size: Tuple[int, int],
    render_cfg: dict,
    cache_dir: str,
) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    payload = {
        "question_text": question_text,
        "options": options,
        "card_size": card_size,
        "render_cfg": render_cfg,
    }
    key = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    out_path = os.path.join(cache_dir, f"card_{key}.png")
    if not os.path.exists(out_path):
        img = render_card(question_text, options, card_size, render_cfg)
        img.save(out_path)
    return out_path
