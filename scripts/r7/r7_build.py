"""R7: ChartQA line charts (human questions) re-rendered with the time-series formats.

Mirrors scripts/review/build_chartqa.py (its table parser, visual-reference filter, original-
chart resize and question ids are imported/reused unchanged), but keeps every ChartQA test_human
question on a *line* chart whose table parses cleanly (no sampling: 216 questions) and renders
each table as a (possibly multi-series) time series:

  * orientation: OWID/OECD tables are wide (one row per entity, years as column headers) and are
    transposed; Pew/Statista tables are long (time in the first column, one column per series).
    Rule: transpose iff >= 50% of the column headers and < 50% of the row labels look like time.
  * order: labels are kept verbatim (footnote marks, "FY 2019", "Dec '18", ...). Statista tables
    list the newest period first; for Statista only, if the first and last labels parse to dates
    and the first is later, the time axis is reversed so it runs chronologically, as in the
    original chart (Pew tables are already chronological but carry Excel-mangled labels such as
    "9-Apr", which must not trigger a reversal).

Formats (renderer style of the expressive (v2) suite: style_config theme, 1024 px wide, 150 dpi,
PRIMARY_PALETTE, YlGnBu / coolwarm colour maps, v2 text fonts; extended to several series and to
the real time labels because the suite renderers are univariate with integer time steps):
  line_plot        all series overlaid, markers, legend with the full series names below the axes,
                   every time label as an x tick (no value annotations, as in the suite).
  heatmap          one row per series (full names as row ticks), every time label as an x tick,
                   one shared colour bar (no cell annotations, as in the suite's TS heatmap).
  text_only        complete listing: one line per time step with every series value (a key
                   "S1 = <name>" is printed above the table when the full names do not fit).
  gaf              lossy: one GASF panel per series (series name as panel title), shared colour bar.
  recurrence_plot  lossy: one binary recurrence panel per series (threshold = 20th percentile of
                   the pairwise distances, as in the suite).
  original_chart   the ChartQA PNG (long side <= 1024 px).

    ./.venv/bin/python scripts/r7/r7_build.py

Writes results/r7/r7_items.jsonl (benchmark rows for eval_local_suite.py), results/r7/manifest.jsonl
(+ manifest_dry.jsonl: the first 20 questions in the evaluator's hash order), images under
results/r7/images/, and results/r7/build_counts.json.
"""

from __future__ import annotations

# pyright: reportMissingImports=false

import collections
import hashlib
import io
import json
import re
import sys
import textwrap
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/review"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import build_chartqa as bc  # noqa: E402
from render_suite import renderer_constants  # noqa: E402
from src.rendering import v2_renderers as v2  # noqa: E402
from src.rendering.style_config import (  # noqa: E402
    ANNOTATION_FONT_SIZE,
    DEFAULT_DPI,
    LABEL_FONT_SIZE,
    PRIMARY_PALETTE,
    TITLE_FONT_SIZE,
    apply_global_style,
    apply_theme,
    figure_size,
)
from src.rendering.timeseries_renderers import TimeSeriesRenderers  # noqa: E402

SRC = bc.SRC
OUT_DIR = ROOT / "results/r7"
IMG_DIR = OUT_DIR / "images"
SUITE = "r7_chartqa_ts"
MAIN_VIZ = ["line_plot", "heatmap", "text_only"]
LOSSY_VIZ = ["gaf", "recurrence_plot"]
ORIGINAL_VIZ = bc.ORIGINAL_VIZ
ALL_VIZ = [*MAIN_VIZ, *LOSSY_VIZ, ORIGINAL_VIZ]
WIDTH = v2.V2_WIDTH
HEIGHT = v2.V2_MIN_HEIGHT
MAX_HEIGHT = v2.V2_MAX_CHART_HEIGHT
DRY_N = 20

_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_TIME = re.compile(r"(1[89]\d\d|20\d\d|'\d\d|\bQ[1-4]\b|\b(" + "|".join(_MONTHS) + r"))", re.I)
_EXTRA_COLOURS = ["#264653", "#e9c46a", "#8ab17d", "#b5838d", "#9c6644", "#4d908e"]
_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p"]


def looks_time(label: str) -> bool:
    return bool(_TIME.search(str(label)))


def time_key(label: str) -> tuple[int, int] | None:
    """(year, month) parsed from a label; year 0 when only a month is present."""
    s = str(label).lower()
    year = None
    m4 = re.search(r"(1[89]\d\d|20\d\d)", s)
    if m4:
        year = int(m4.group(1))
    else:
        m2 = re.search(r"'(\d\d)", s)
        if m2:
            yy = int(m2.group(1))
            year = 2000 + yy if yy < 50 else 1900 + yy
    month = next((i + 1 for i, mo in enumerate(_MONTHS) if re.search(rf"\b{mo}", s)), 0)
    if year is None and month == 0:
        return None
    return (year or 0, month)


def to_series(df: Any, source: str) -> dict[str, Any]:
    """Table -> {time_label, time, series: [(name, values)], transposed, reversed}."""
    first = str(df.columns[0])
    rows = [str(v) for v in df.iloc[:, 0]]
    cols = [str(c) for c in df.columns[1:]]
    row_t = sum(map(looks_time, rows)) / len(rows)
    col_t = sum(map(looks_time, cols)) / len(cols)
    transposed = col_t >= 0.5 and row_t < 0.5
    if transposed:
        time = cols
        series = [(rows[i], [float(x) for x in df.iloc[i, 1:]]) for i in range(len(rows))]
        time_label = "Year" if all(re.fullmatch(r"\d{4}", t) for t in time) else "Time"
    else:
        time = rows
        series = [(c, [float(x) for x in df[c]]) for c in df.columns[1:]]
        series = [(str(n), v) for n, v in series]
        time_label = first
    k0, k1 = time_key(time[0]), time_key(time[-1])
    rev = bool(source == "statista" and len(time) > 1
               and k0 is not None and k1 is not None and k0 > k1)
    if rev:
        time = time[::-1]
        series = [(n, v[::-1]) for n, v in series]
    return {"time_label": time_label, "time": time, "series": series,
            "transposed": transposed, "reversed": rev}


def _colour(i: int) -> str:
    pal = [*PRIMARY_PALETTE, *_EXTRA_COLOURS]
    return pal[i % len(pal)]


def _wrap(name: str, width: int) -> str:
    return "\n".join(textwrap.wrap(name, width)) or name


def _to_image(fig: Any) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _xticks(ax: Any, time: list[str], max_ticks: int | None = None) -> None:
    n = len(time)
    pos = list(range(n))
    if max_ticks is not None and n > max_ticks:
        pos = sorted(set(np.linspace(0, n - 1, num=max_ticks, dtype=int).tolist()))
    ax.set_xticks(pos)
    rot = 45 if n > 8 or max(len(t) for t in time) > 6 else 0
    ax.set_xticklabels([time[p] for p in pos], rotation=rot, ha="right" if rot else "center")


def render_line_plot(ts: dict[str, Any]) -> Image.Image:
    apply_global_style(None)
    series, time = ts["series"], ts["time"]
    k = len(series)
    maxlen = max(len(n) for n, _ in series)
    ncol = 1 if maxlen > 45 else (2 if maxlen > 22 else 3)
    ncol = min(ncol, k)
    leg_rows = -(-k // ncol)
    height = int(min(MAX_HEIGHT, HEIGHT + max(0, leg_rows - 2) * 26))
    fig, ax = plt.subplots(figsize=figure_size(WIDTH, height), dpi=DEFAULT_DPI)
    apply_theme(ax)
    x = np.arange(len(time))
    for i, (name, vals) in enumerate(series):
        ax.plot(x, vals, color=_colour(i), linewidth=2.2, marker=_MARKERS[i % len(_MARKERS)],
                markersize=4.5, markeredgecolor="white", alpha=0.95, label=name)
    _xticks(ax, time)
    ax.set_xlabel(ts["time_label"])
    ax.set_ylabel(_wrap(series[0][0], 40) if k == 1 else "Value")
    ax.set_title("Time Series Line Plot (all series)", fontsize=TITLE_FONT_SIZE)
    ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.8)
    leg_frac = (leg_rows * 0.034 + 0.03) * 768 / height
    fig.legend(loc="lower center", ncol=ncol, fontsize=ANNOTATION_FONT_SIZE, frameon=True,
               bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, leg_frac, 1, 1))
    return _to_image(fig)


def render_heatmap(ts: dict[str, Any]) -> Image.Image:
    apply_global_style(None)
    series, time = ts["series"], ts["time"]
    mat = np.array([v for _, v in series], dtype=float)
    fig, ax = plt.subplots(figsize=figure_size(WIDTH, HEIGHT), dpi=DEFAULT_DPI)
    theme = apply_theme(ax)
    im = ax.imshow(mat, aspect="auto", cmap=theme.sequential_cmap, interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.ax.set_ylabel("Value", fontsize=LABEL_FONT_SIZE)
    _xticks(ax, time)
    ax.set_yticks(range(len(series)))
    ax.set_yticklabels([_wrap(n, 26) for n, _ in series],
                       fontsize=8 if len(series) <= 8 else 7)
    ax.grid(False)
    ax.set_xlabel(ts["time_label"])
    ax.set_ylabel("Series")
    ax.set_title("Time Series Intensity Heatmap (one row per series)", fontsize=TITLE_FONT_SIZE)
    fig.tight_layout()
    return _to_image(fig)


def _grid(k: int) -> tuple[int, int]:
    if k <= 3:
        return 1, k
    if k == 4:
        return 2, 2
    if k <= 6:
        return 2, 3
    if k <= 9:
        return 3, 3
    return 3, 4


def _recurrence(arr: np.ndarray) -> np.ndarray:
    dist = np.abs(arr[:, None] - arr[None, :])
    return (dist <= float(np.percentile(dist, 20))).astype(float)


def render_matrix_panels(ts: dict[str, Any], kind: str) -> Image.Image:
    apply_global_style(None)
    series, time = ts["series"], ts["time"]
    k = len(series)
    nr, nc = _grid(k)
    height = HEIGHT if nr == 1 else MAX_HEIGHT
    fig, axes = plt.subplots(nr, nc, figsize=figure_size(WIDTH, height), dpi=DEFAULT_DPI,
                             squeeze=False)
    tsr = TimeSeriesRenderers(suite="v2")
    max_ticks = 8 if nc == 1 else (6 if nc <= 2 else 4)
    im = None
    for i in range(nr * nc):
        ax = axes[i // nc][i % nc]
        if i >= k:
            ax.axis("off")
            continue
        theme = apply_theme(ax)
        name, vals = series[i]
        arr = np.asarray(vals, dtype=float)
        if kind == "gaf":
            mat = tsr._compute_gaf(arr)  # noqa: SLF001 - the suite's GASF
            im = ax.imshow(mat, cmap=theme.diverging_cmap, origin="lower",
                           interpolation="nearest", vmin=-1, vmax=1)
        else:
            mat = _recurrence(arr)
            im = ax.imshow(mat, cmap=theme.sequential_cmap, origin="lower",
                           interpolation="nearest", vmin=0, vmax=1)
        ax.grid(False)
        _xticks(ax, time, max_ticks)
        pos = ax.get_xticks()
        ax.set_yticks(pos)
        ax.set_yticklabels([time[int(p)] for p in pos], fontsize=7)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_title(_wrap(name, 30 if nc <= 2 else 22), fontsize=8)
        if i // nc == nr - 1 or i + nc >= k:
            ax.set_xlabel(f"{ts['time_label']} i", fontsize=8)
        if i % nc == 0:
            ax.set_ylabel(f"{ts['time_label']} j", fontsize=8)
    title = ("Gramian Angular Summation Field (one panel per series)" if kind == "gaf"
             else "Binary Recurrence Plot (one panel per series)")
    fig.suptitle(title, fontsize=TITLE_FONT_SIZE - 2)
    fig.tight_layout(rect=(0, 0, 0.84 if kind == "rp" else 0.9, 1))
    cax = fig.add_axes((0.855 if kind == "rp" else 0.915, 0.15, 0.018, 0.7))
    cbar = fig.colorbar(im, cax=cax)
    if kind == "gaf":
        cbar.ax.set_ylabel("GAF Intensity", fontsize=LABEL_FONT_SIZE - 2)
    else:
        cbar.set_ticks([0, 1])
        cbar.set_ticklabels(["Non-\nrecurrent", "Recurrent"])
    return _to_image(fig)


def render_text(ts: dict[str, Any]) -> tuple[Image.Image, bool]:
    """Complete listing; returns (image, used_series_key)."""
    series, time = ts["series"], ts["time"]
    tl = ts["time_label"]
    vals = [[v2.fmt_value(x) for x in v] for _, v in series]

    def table(names: list[str]) -> list[str]:
        w0 = max(len(tl), *(len(t) for t in time))
        ws = [max(len(n), *(len(x) for x in col)) for n, col in zip(names, vals)]
        head = " | ".join([tl.ljust(w0), *(n.rjust(w) for n, w in zip(names, ws))])
        sep = "-+-".join(["-" * w0, *("-" * w for w in ws)])
        body = [" | ".join([t.ljust(w0), *(vals[j][i].rjust(w) for j, w in enumerate(ws))])
                for i, t in enumerate(time)]
        return [head, sep, *body]

    avail = WIDTH - 2 * 24
    lines = table([n for n, _ in series])
    keyed = max(len(s) for s in lines) * v2._mono(10).getlength("M") > avail  # noqa: SLF001
    key: list[str] = []
    if keyed:
        key = ["Series key:"] + [f"  S{j + 1} = {n}" for j, (n, _) in enumerate(series)] + [""]
        lines = table([f"S{j + 1}" for j in range(len(series))])
    head, body = lines[:2], lines[2:]
    # font/columns: largest font (11 -> 8) and fewest columns (<= 4) that fit in 1024 px height
    for size in range(v2.V2_TS_TEXT_FONT_SIZE, v2.V2_TEXT_MIN_FONT_SIZE - 1, -1):
        cw = v2._mono(size).getlength("M")  # noqa: SLF001
        lh = v2._line_height(size)  # noqa: SLF001
        if max(len(s) for s in key + lines) * cw > avail:
            continue
        col_w = max(len(s) for s in lines) * cw + 3 * cw
        possible = max(1, min(v2.V2_TS_TEXT_MAX_COLUMNS, int((avail + 3 * cw) // col_w)))
        ok = None
        for ncols in range(1, possible + 1):
            rows = -(-len(body) // ncols)
            h = 70 + (len(key) + len(head) + rows) * lh + 20
            if h <= v2.V2_TS_TEXT_MAX_HEIGHT:
                ok = (ncols, rows, h)
                break
        if ok:
            break
    else:
        size, lh = v2.V2_TEXT_MIN_FONT_SIZE, v2._line_height(v2.V2_TEXT_MIN_FONT_SIZE)  # noqa: SLF001
        cw = v2._mono(size).getlength("M")  # noqa: SLF001
        rows = len(body)
        ok = (1, rows, 70 + (len(key) + len(head) + rows) * lh + 20)
    ncols, rows, h = ok
    height = max(v2.V2_MIN_HEIGHT, h)
    image = Image.new("RGB", (WIDTH, height), color=v2._TEXT_BG)  # noqa: SLF001
    draw = ImageDraw.Draw(image)
    v2._title_bar(draw, WIDTH, "Time Series Text View (all points, all series)")  # noqa: SLF001
    font = v2._mono(size)  # noqa: SLF001
    y = 70
    for line in key:
        draw.text((24, y), line, fill=v2._TEXT_FG, font=font)  # noqa: SLF001
        y += lh
    slot = (WIDTH - 48) / ncols
    for c in range(ncols):
        x = 24 + int(round(c * slot))
        chunk = head + body[c * rows:(c + 1) * rows]
        if len(chunk) == len(head):
            continue
        if c > 0:
            draw.line((x - 8, y, x - 8, y + len(chunk) * lh), fill=(203, 213, 225), width=1)
        for i, line in enumerate(chunk):
            draw.text((x, y + i * lh), line, fill=v2._TEXT_FG, font=font)  # noqa: SLF001
    return image, keyed


def qhash(qid: str) -> str:
    """eval_local_suite.py processes questions in md5(question_id) order."""
    return hashlib.md5(qid.encode()).hexdigest()


def answer_in_table(answer: str, ts: dict[str, Any]) -> bool:
    """Diagnostic only: gold answer is (within 5%) one of the table values or labels."""
    a = bc.to_float(answer)
    if a is None:
        labels = {s.lower() for s in ts["time"]} | {n.lower() for n, _ in ts["series"]}
        return answer.strip().lower() in labels
    vals = [x for _, v in ts["series"] for x in v]
    return any((abs(x - a) <= 0.05 * abs(a)) if a else x == 0 for x in vals)


def main() -> None:  # noqa: PLR0915
    human = json.loads((SRC / "test_human.json").read_text())
    per_chart_k: collections.Counter[str] = collections.Counter()
    items: list[dict[str, Any]] = []
    n_line = 0
    reasons: collections.Counter[str] = collections.Counter()
    tables: dict[str, Any] = {}
    for h in human:
        img = h["imgname"]
        stem = img.rsplit(".", 1)[0]
        k = per_chart_k[img]
        per_chart_k[img] += 1
        ann = json.loads((SRC / "annotations" / f"{stem}.json").read_text())
        if str(ann.get("type")) != "line":
            continue
        n_line += 1
        if stem not in tables:
            tables[stem] = bc.parse_table(SRC / "tables" / f"{stem}.csv")
        df, why = tables[stem]
        reasons[why] += 1
        if df is None:
            continue
        title = (ann.get("general_figure_info", {}).get("title", {}) or {}).get("text")
        items.append({"question_id": f"chartqa_{stem}_{k}", "question": str(h["query"]),
                      "answer": str(h["label"]), "stem": stem, "img": img, "df": df,
                      "title": title})
    ts_cache = {it["stem"]: to_series(it["df"], bc.source_of(it["img"])) for it in items}

    constants = {**renderer_constants("v2"), "r7_width": WIDTH, "r7_height": HEIGHT,
                 "r7_max_height": MAX_HEIGHT, "r7_dpi": DEFAULT_DPI}
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    bench: list[dict[str, Any]] = []
    rendered: dict[str, dict[str, tuple[bytes, int, int]]] = {}
    keyed_charts: list[str] = []
    for it in items:
        stem, ts = it["stem"], ts_cache[it["stem"]]
        did = f"chartqa_{stem}"
        if stem not in rendered:
            imgs: dict[str, Image.Image] = {
                "line_plot": render_line_plot(ts), "heatmap": render_heatmap(ts),
                "gaf": render_matrix_panels(ts, "gaf"),
                "recurrence_plot": render_matrix_panels(ts, "rp")}
            imgs["text_only"], keyed = render_text(ts)
            if keyed:
                keyed_charts.append(stem)
            src_img = Image.open(SRC / "png" / it["img"]).convert("RGB")
            w0, h0 = src_img.size
            scale = min(1.0, bc.ORIG_MAX_SIDE / max(w0, h0))
            if scale < 1.0:
                src_img = src_img.resize((round(w0 * scale), round(h0 * scale)),
                                         Image.Resampling.LANCZOS)
            imgs[ORIGINAL_VIZ] = src_img
            rendered[stem] = {v: (bc.png_bytes(im), im.width, im.height) for v, im in imgs.items()}
            rendered[stem]["_orig"] = (b"", w0, h0)
        vis = bool(bc._VISUAL_REF.search(it["question"]))  # noqa: SLF001
        base = {"question_id": it["question_id"], "question": it["question"],
                "answer": it["answer"], "modality": "timeseries", "task": "chartqa_line",
                "chart_type": "line", "chartqa_source": bc.source_of(it["img"]),
                "data_id": did, "suite": SUITE}
        for viz in ALL_VIZ:
            data, w, h = rendered[stem][viz]
            path = IMG_DIR / f"{it['question_id']}_{viz}.png"
            path.write_bytes(data)
            row = {**base, "viz_type": viz, "image_path": str(path.relative_to(ROOT)),
                   "width": w, "height": h, "sha256": hashlib.sha256(data).hexdigest(),
                   "lossy": viz in LOSSY_VIZ}
            if viz == ORIGINAL_VIZ:
                _, w0, h0 = rendered[stem]["_orig"]
                row |= {"original_width": w0, "original_height": h0,
                        "original_file": f"data/external/chartqa/test/png/{it['img']}"}
            else:
                row |= {"renderer_suite": "r7_v2style", "renderer_constants": constants}
            manifest.append(row)
        bench.append({
            "question_id": it["question_id"], "question": it["question"],
            "answer": it["answer"], "modality": "timeseries", "data_id": did,
            "task": "chartqa_line", "difficulty": "chartqa_human", "viz_methods": ALL_VIZ,
            "metadata": {
                "chart_type": "line", "chartqa_source": bc.source_of(it["img"]),
                "imgname": it["img"], "split": "test_human", "visual_reference": vis,
                "original_title": it["title"], "n_series": len(ts["series"]),
                "n_timesteps": len(ts["time"]), "transposed": ts["transposed"],
                "time_reversed": ts["reversed"], "text_series_key": stem in keyed_charts,
                "answer_in_table": answer_in_table(it["answer"], ts),
            },
            "source": f"chartqa_{bc.source_of(it['img'])}",
            "data_format": "timeseries_multi",
            "data": {"time_label": ts["time_label"], "time": ts["time"],
                     "series": [{"name": n, "values": v} for n, v in ts["series"]]},
        })
    qorder = sorted({r["question_id"] for r in bench}, key=qhash)
    dry = set(qorder[:DRY_N])
    bc.write_jsonl_atomic(OUT_DIR / "r7_items.jsonl", bench)
    bc.write_jsonl_atomic(OUT_DIR / "manifest.jsonl", manifest)
    bc.write_jsonl_atomic(OUT_DIR / "manifest_dry.jsonl",
                          [r for r in manifest if r["question_id"] in dry])
    meta = [b["metadata"] for b in bench]
    counts = {
        "test_human_line_questions": n_line,
        "line_question_table_parse": dict(reasons.most_common()),
        "questions": len(bench), "charts": len(rendered),
        "visual_reference_questions": sum(m["visual_reference"] for m in meta),
        "no_visual_reference_questions": sum(not m["visual_reference"] for m in meta),
        "by_source": dict(collections.Counter(m["chartqa_source"] for m in meta)),
        "charts_transposed": sum(t["transposed"] for t in ts_cache.values()),
        "charts_time_reversed": sum(t["reversed"] for t in ts_cache.values()),
        "charts_text_series_key": len(keyed_charts),
        "n_series_per_chart": dict(sorted(collections.Counter(
            len(t["series"]) for t in ts_cache.values()).items())),
        "n_timesteps_per_chart": dict(sorted(collections.Counter(
            len(t["time"]) for t in ts_cache.values()).items())),
        "answer_in_table_questions": sum(m["answer_in_table"] for m in meta),
        "manifest_rows": len(manifest),
        "manifest_rows_by_viz": dict(collections.Counter(r["viz_type"] for r in manifest)),
        "dry_questions": sorted(dry),
    }
    (OUT_DIR / "build_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps({k: v for k, v in counts.items() if k != "dry_questions"}, indent=2))


if __name__ == "__main__":
    main()
