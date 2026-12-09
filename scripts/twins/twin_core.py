"""Shared helpers for the twin-certificate search (scripts/twins).

Data objects are kept in their raw JSON form (exactly as stored in
benchmark/realworld_test.jsonl) so that edits are plain list/dict operations:
    tabular    {"rows": [dict, ...], "columns": [str, ...]}
    timeseries [float, ...]
    graph      networkx node-link dict ({"nodes": [...], "edges": [...], ...})
Rendering goes through the benchmark's own RenderPipeline renderer objects with the exact
arguments RenderPipeline.render_all uses (title "", data_meta None, style "default"); the
renderer is otherwise treated as a black box.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from typing import Any

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE  # repository root: the nearest parent directory that holds the benchmark file
while not os.path.exists(os.path.join(ROOT, "benchmark", "realworld_test.jsonl")):
    if os.path.dirname(ROOT) == ROOT:
        raise SystemExit("benchmark/realworld_test.jsonl not found above " + HERE)
    ROOT = os.path.dirname(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
ANALYSIS = os.path.join(ROOT, "scripts", "analysis")
if ANALYSIS not in sys.path:
    sys.path.insert(0, ANALYSIS)
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from src.rendering.render_pipeline import RenderPipeline  # noqa: E402
from src.utils.io_utils import _deserialize_data_payload  # noqa: E402

BENCH = os.path.join(ROOT, "benchmark", "realworld_test.jsonl")
MODS = ["tabular", "timeseries", "graph"]
SUITES = ["v1", "v2"]
FORMATS_V1 = {
    "tabular": ["table_image", "text_only", "heatmap", "bar_chart", "scatter_plot"],
    "timeseries": ["line_plot", "heatmap", "gaf", "recurrence_plot", "text_only"],
    "graph": ["node_link", "circular_layout", "adjacency_matrix", "text_only"],
}
DOWN = 448  # longer side after LANCZOS downscaling


def formats(modality: str, suite: str) -> list[str]:
    f = list(FORMATS_V1[modality])
    if modality == "graph" and suite == "v2":
        f.append("text_only_deg")
    return f


def load_bench_rows() -> list[dict[str, Any]]:
    with open(BENCH, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def raw_object(row: dict[str, Any]) -> Any:
    if row["modality"] == "tabular":
        return {"rows": row["data"], "columns": list(row["data_columns"])}
    return row["data"]


def objects(bench: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in bench:
        if r["data_id"] not in out:
            out[r["data_id"]] = {"modality": r["modality"], "data": raw_object(r)}
    return out


def to_payload(modality: str, raw: Any) -> Any:
    """Raw object -> the renderer input (DataFrame / list[float] / nx.Graph)."""
    if modality == "tabular":
        return _deserialize_data_payload({"data_format": "dataframe_records",
                                          "data": raw["rows"], "data_columns": raw["columns"]})
    if modality == "timeseries":
        return _deserialize_data_payload({"data_format": "timeseries_list", "data": raw})
    return _deserialize_data_payload({"data_format": "networkx_node_link", "data": raw})


_PIPES: dict[str, RenderPipeline] = {}


def _pipe(suite: str) -> RenderPipeline:
    if suite not in _PIPES:
        _PIPES[suite] = RenderPipeline(suite=suite)
    return _PIPES[suite]


def render_one(modality: str, raw: Any, suite: str, fmt: str) -> Image.Image:
    """One format of RenderPipeline.render_all({'modality', 'data'}) (same arguments)."""
    p = _pipe(suite)
    fam = {"tabular": p.tabular, "timeseries": p.timeseries, "graph": p.graph}[modality]
    fn = getattr(fam, fmt)
    payload = to_payload(modality, copy.deepcopy(raw))
    img = fn(payload, p.width, p.height, title="", data_meta=None, style=p.style)
    return img.convert("RGB")


def render_all(modality: str, raw: Any, suite: str) -> dict[str, Image.Image]:
    """RenderPipeline.render_all exactly as scripts/render_suite.py calls it."""
    payload = to_payload(modality, copy.deepcopy(raw))
    return {k: v.convert("RGB") for k, v in
            _pipe(suite).render_all({"modality": modality, "data": payload}).items()}


def digest(img: Image.Image) -> str:
    a = np.asarray(img.convert("RGB"))
    return hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def downscale(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    s = DOWN / max(h, w)
    size = (max(1, round(w * s)), max(1, round(h * s)))
    return np.asarray(Image.fromarray(a).resize(size, Image.LANCZOS))


def pixel_diff(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    """(# pixels with any channel different, max abs channel difference). A canvas-size change
    counts every pixel of the larger canvas as different, with max diff 255."""
    if a.shape != b.shape:
        return int(max(a.shape[0] * a.shape[1], b.shape[0] * b.shape[1])), 255
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return int((d.max(axis=2) > 0).sum()), int(d.max())


def released_png(bench: list[dict[str, Any]], data_id: str, fmt: str) -> Image.Image | None:
    for r in bench:
        if r["data_id"] == data_id:
            p = os.path.join(ROOT, "benchmark", "render_v2", r["modality"],
                             f"{r['question_id']}_{fmt}.png")
            if os.path.exists(p):
                return Image.open(p).convert("RGB")
            return None
    return None
