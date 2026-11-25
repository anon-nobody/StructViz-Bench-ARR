"""Shared constants and helpers for experiment R4 (computational equivalence by intervention).

Design: research/breakthrough/2026-11-17-format-is-not-a-variable.md section 10.1.
Channels: ``text`` (serialized data + annotation as prompt text, no image), ``textimg`` (the
identical text rendered as a PNG), ``native`` (the v2 natural rendering with the annotation block
appended as a text panel). Levels: ``P0`` raw data only, ``P1`` + task intermediate, ``C`` +
length-matched irrelevant quantity, ``P1alt`` + alternative intermediate (subset only).

Everything this experiment writes that may contain data values (items, images, raw responses)
lives under results/r4/ (local only; ETT values must not leave it).
"""

from __future__ import annotations

import hashlib
import json
import textwrap
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "results" / "r4"
IMG_DIR = OUT_DIR / "images"
ITEMS_PATH = OUT_DIR / "items.jsonl"
CONDITIONS_PATH = OUT_DIR / "conditions.jsonl"

CHANNELS = ("text", "textimg", "native")
LEVELS = ("P0", "P1", "C", "P1alt")
NATIVE_VIZ = {"tabular": "table_image", "timeseries": "line_plot", "graph": "node_link"}

# Text panel geometry: fixed monospace font and size for every item and channel.
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_PX = 16
LINE_PX = 20
MARGIN_X = 24
MARGIN_Y = 14
WRAP_CHARS = 100  # 100 chars x 9.64 px = 964 px; 24 + 964 < 1024
IMG_WIDTH = 1024
MAX_HEIGHT = 2048
PANEL_RULE_PX = 2  # separator rule between the native image and the annotation panel


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL, skipping blank lines."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def wrap_text(text: str, width: int = WRAP_CHARS) -> str:
    """Hard-wrap every logical line to ``width`` chars (continuation lines indented 2 spaces).

    Breaks prefer spaces; the result is the exact string used in BOTH the text channel and the
    rendered PNG, so the two channels carry identical characters.
    """
    out: list[str] = []
    for line in text.split("\n"):
        if len(line) <= width:
            out.append(line)
            continue
        parts = textwrap.wrap(line, width=width, subsequent_indent="  ",
                              break_long_words=True, break_on_hyphens=False,
                              drop_whitespace=True)
        out.extend(parts)
    return "\n".join(out)


def text_height(text: str) -> int:
    """Pixel height of ``text`` rendered as a panel (one LINE_PX row per line)."""
    return 2 * MARGIN_Y + LINE_PX * (text.count("\n") + 1)


def render_text_png(text: str, path: Path) -> tuple[int, int]:
    """Render ``text`` (already wrapped) black-on-white, width IMG_WIDTH. Returns (w, h)."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(FONT_PATH, FONT_PX)
    lines = text.split("\n")
    h = text_height(text)
    img = Image.new("RGB", (IMG_WIDTH, h), "white")
    draw = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        draw.text((MARGIN_X, MARGIN_Y + i * LINE_PX), ln, fill="black", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return img.width, img.height


def render_native_with_panel(native_path: Path, panel_text: str, path: Path) -> tuple[int, int]:
    """Native v2 image with the annotation text panel appended underneath (same font)."""
    from PIL import Image, ImageDraw, ImageFont

    base = Image.open(native_path).convert("RGB")
    if base.width != IMG_WIDTH:
        raise ValueError(f"native image width {base.width} != {IMG_WIDTH}: {native_path}")
    font = ImageFont.truetype(FONT_PATH, FONT_PX)
    ph = text_height(panel_text)
    img = Image.new("RGB", (IMG_WIDTH, base.height + PANEL_RULE_PX + ph), "white")
    img.paste(base, (0, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, base.height, IMG_WIDTH, base.height + PANEL_RULE_PX - 1], fill="black")
    y0 = base.height + PANEL_RULE_PX
    for i, ln in enumerate(panel_text.split("\n")):
        draw.text((MARGIN_X, y0 + MARGIN_Y + i * LINE_PX), ln, fill="black", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return img.width, img.height


def native_panel_height(native_h: int, panel_text: str) -> int:
    """Height of render_native_with_panel's output."""
    return native_h + PANEL_RULE_PX + text_height(panel_text)


def cond_key(qid: str, channel: str, level: str) -> str:
    """Unique condition id."""
    return f"{qid}|{channel}|{level}"


def safe_name(qid: str) -> str:
    """File-name stem for a question id."""
    return qid.replace("::", "__").replace("=", "-")


def text_message(data_text: str, question: str) -> str:
    """User turn of the text channel: the (wrapped) data+annotation text, blank line, question.

    Same layout as eval_local_suite.raw_text_message.
    """
    return f"{data_text}\n\nQuestion: {question}"


def qhash(s: str) -> str:
    """Stable order/shard key."""
    return hashlib.md5(s.encode()).hexdigest()
