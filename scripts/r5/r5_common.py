"""Shared constants and helpers for experiment R5 (limits of R4).

Part A (panel-reading confound), for every R4 item:
  ``textimg+ptext`` / ``native+ptext`` at P1 and C: the channel's P0 image (data only, no panel)
  with the R4 annotation block given as prompt text (annotation + "\\n\\nQuestion: " + question),
  image system prompt;
  ``probe_text`` / ``probe_textimg`` / ``probe_native`` at P1: read one entry of the
  "Precomputed" block back (text channel prompt / textimg P1 image / native P1 image).
Part B (model coverage): every R4 condition (results/r4/conditions.jsonl), prompted exactly as
scripts/r4/r4_run.py does.

Everything that may contain data values (conditions, raw responses) lives under results/r5/
(local only; ETT values must not leave it). R4 files are read only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "r4"))
import r4_common as rc  # noqa: E402

OUT_DIR = PROJECT_ROOT / "results" / "r5"
RAW_DIR = OUT_DIR / "raw"
COND_A_PATH = OUT_DIR / "conditions_a.jsonl"
BUILD_LOG = OUT_DIR / "build_log.json"

PTEXT_CHANNELS = ("textimg+ptext", "native+ptext")
PTEXT_LEVELS = ("P1", "C")
PROBE_CHANNELS = ("probe_text", "probe_textimg", "probe_native")
A_CHANNELS = PTEXT_CHANNELS + PROBE_CHANNELS
PROBE_QUESTION = ("In the lines that start with 'Precomputed', what value is given for {key}? "
                  "Answer with the value only.")
PROBE_TASK = "probe"  # parse_answer task hint: generic branch (no numeric / yes-no coercion)

read_jsonl = rc.read_jsonl
cond_key = rc.cond_key


def ptext_message(annotation: str, question: str) -> str:
    """User turn of the +ptext channels: the R4 annotation block, blank line, question."""
    return f"{annotation}\n\nQuestion: {question}"


def annotation_pairs(annotation: str, header: str) -> list[tuple[str, str]]:
    """``(key, value)`` pairs of the annotation's data lines, in order.

    The data part is everything after the (possibly wrapped) header; wrap_text continuation
    lines (newline + 2 spaces) are re-joined, every logical line is split on "; " and each
    piece on its first ": ".
    """
    if not annotation.startswith(header + "\n"):
        raise ValueError("annotation does not start with its header")
    data = annotation[len(header) + 1:].replace("\n  ", " ")
    pairs: list[tuple[str, str]] = []
    for line in data.split("\n"):
        for piece in line.split("; "):
            if ": " in piece:
                k, v = piece.split(": ", 1)
                pairs.append((k.strip(), v.strip()))
            else:
                pairs.append(("", piece.strip()))
    return pairs


def probe_target(annotation: str, header: str) -> tuple[str, str] | tuple[None, str]:
    """First data-line entry ``(key, value)``; ``(None, reason)`` if it is not usable."""
    pairs = annotation_pairs(annotation, header)
    if not pairs:
        return None, "no data pairs"
    k, v = pairs[0]
    if not k or not v:
        return None, "first data entry is not 'key: value'"
    n = sum(1 for kk, _ in pairs if kk == k)
    if n != 1:
        return None, f"key {k!r} occurs {n} times"
    return k, v


_STRIP = " \t\"'`*.,;:!?"


def probe_score(raw: str | None, pred: str | None, expected: str) -> float:
    """1.0 if the response states ``expected``: the parsed prediction, the whole raw response
    or its first non-empty line equals it after stripping edge quotes/punctuation and case
    folding, or both parse as the same float."""
    cands = [str(pred or "")]
    if raw:
        cands.append(raw)
        first = next((ln for ln in raw.splitlines() if ln.strip()), "")
        cands.append(first)
    e = expected.strip()
    e_s = e.strip(_STRIP).lower() or e.lower()
    for c in cands:
        c = c.strip()
        if c == e:
            return 1.0
        cs = c.strip(_STRIP).lower() or c.lower()
        if cs == e_s:
            return 1.0
        try:
            if float(cs) == float(e_s):
                return 1.0
        except ValueError:
            pass
    return 0.0


def b_jobs(items: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Part B jobs: the R4 conditions, prompted as scripts/r4/r4_run.py does."""
    jobs = []
    for c in rc.read_jsonl(rc.CONDITIONS_PATH):
        it = items[c["question_id"]]
        lv, ch = c["level"], c["channel"]
        if ch == "text":
            user, sp = rc.text_message(it["levels"][lv]["text"], it["question"]), "txt"
        else:
            user, sp = it["question"], "img"
        jobs.append({"key": c["key"], "question_id": c["question_id"], "channel": ch,
                     "level": lv, "user_text": user, "image_path": c["image_path"],
                     "system": sp, "task": it["task"], "expected": str(it["answer"])})
    return jobs


def a_jobs() -> list[dict[str, Any]]:
    """Part A jobs (built by r5_build.py)."""
    return rc.read_jsonl(COND_A_PATH)
