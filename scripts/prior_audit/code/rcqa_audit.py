"""Structural audit of RobustCQA (protocol section b, RobustCQA step 2). No model outputs are read.

For every published (question, perturbation) pair whose question is mapped to <= 2 cells, re-render
the perturbation with the extracted renderer (rcqa_renderers.py, see gen_rcqa_renderers.py), measure geometry (reading-axis tick spacing, pixel shift of
the needed mark at the tolerance boundary), printed values, label overlaps, series distinguishability
(legend-handle colours measured on the released PNG), and the twin certificate (re-render with the
needed cell moved so the answer leaves the 5% tolerance; pixel diff vs the unperturbed re-render).

    python -I scripts/prior_audit/code/rcqa_audit.py [--workers 24] [--limit N]
Writes work/rcqa_pair_features.jsonl and labels/rcqa_labels.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import textwrap
import traceback
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "code"))

from rcqa_common import load_table, released, render  # noqa: E402

TOL = 0.05
TWIN = 0.0501
LONG_SIDE = 448
NO_RENDER = {"7cii2", "7cii3"}  # need the labellines package (not installed)
PRINTED = {"7dv", "7dii", "7dvi"}
HORIZONTAL = {"11ai1", "11ai2"}
STACKED = {"4bii", "11ai1", "4fi"}
CUE_ONLY = {"4a1": "marker", "4ci": "marker", "4diii": "marker", "4eiii": "marker",
            "4cii": "size", "3ai": "hatch", "3aii": "hatch", "4a3": "linestyle"}
PIVOT = {"5a", "5b", "5c"}
FUNCS = {
    "cell": lambda a, b: a, "a+b": lambda a, b: a + b, "a-b": lambda a, b: a - b,
    "|a-b|": lambda a, b: abs(a - b), "a/b": lambda a, b: a / b, "mean": lambda a, b: (a + b) / 2,
}


# ----------------------------------------------------------------------------- colour
def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(float) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], -1)


def ciede2000(rgb1, rgb2) -> float:
    L1, a1, b1 = _srgb_to_lab(np.array(rgb1))
    L2, a2, b2 = _srgb_to_lab(np.array(rgb2))
    C1, C2 = math.hypot(a1, b1), math.hypot(a2, b2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - math.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360
    h2p = math.degrees(math.atan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    if C1p * C2p == 0:
        dh = 0
    elif dh > 180:
        dh -= 360
    elif dh < -180:
        dh += 360
    dHp = 2 * math.sqrt(C1p * C2p) * math.sin(math.radians(dh / 2))
    Lbp, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    if C1p * C2p == 0:
        hbp = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hbp = (h1p + h2p) / 2
    else:
        hbp = (h1p + h2p + 360) / 2 if h1p + h2p < 360 else (h1p + h2p - 360) / 2
    T = (1 - 0.17 * math.cos(math.radians(hbp - 30)) + 0.24 * math.cos(math.radians(2 * hbp))
         + 0.32 * math.cos(math.radians(3 * hbp + 6)) - 0.20 * math.cos(math.radians(4 * hbp - 63)))
    dtheta = 30 * math.exp(-(((hbp - 275) / 25) ** 2))
    Rc = 2 * math.sqrt(Cbp ** 7 / (Cbp ** 7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lbp - 50) ** 2 / math.sqrt(20 + (Lbp - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * T
    Rt = -math.sin(math.radians(2 * dtheta)) * Rc
    return math.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2
                     + Rt * (dCp / Sc) * (dHp / Sh))


def handle_colour(img: np.ndarray, bb) -> tuple[int, int, int] | None:
    H = img.shape[0]
    x0, x1 = int(math.floor(bb.x0)), int(math.ceil(bb.x1))
    y0, y1 = int(math.floor(H - bb.y1)), int(math.ceil(H - bb.y0))
    crop = img[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)].reshape(-1, 3)
    if len(crop) == 0:
        return None
    border = np.concatenate([img[max(y0, 0), x0:x1], img[min(y1, H - 1), x0:x1]])
    cols, cnt = np.unique(border, axis=0, return_counts=True)
    bg = cols[cnt.argmax()]
    ink = crop[np.abs(crop.astype(int) - bg.astype(int)).sum(1) > 30]
    if len(ink) < 3:
        return None
    # grid lines and stem baselines are grey/black: prefer chromatic ink, else dark grey ink
    ii = ink.astype(int)
    chroma = ii.max(1) - ii.min(1)
    if (chroma > 12).sum() >= 3:
        ink = ink[chroma > 12]
    elif (ii.mean(1) < 200).sum() >= 3:
        ink = ink[ii.mean(1) < 200]
    cols, cnt = np.unique(ink, axis=0, return_counts=True)
    return tuple(int(v) for v in cols[cnt.argmax()])


# ----------------------------------------------------------------------------- geometry
def data_axes(fig):
    axs = [a for a in fig.axes if a.get_visible()]
    return max(axs, key=lambda a: len(a.lines) + len(a.patches) + len(a.collections))


def labelled_ticks(ax, axis: str) -> list[float]:
    ax_obj = ax.yaxis if axis == "y" else ax.xaxis
    lo, hi = sorted(ax.get_ylim() if axis == "y" else ax.get_xlim())
    locs = []
    for minor in (False, True):
        ticks = ax_obj.get_minor_ticks() if minor else ax_obj.get_major_ticks()
        tlocs = ax_obj.get_minorticklocs() if minor else ax_obj.get_majorticklocs()
        for t, loc in zip(ticks, tlocs):
            lab = t.label1 if t.label1.get_visible() else t.label2
            if (t.label1.get_visible() or t.label2.get_visible()) and lab.get_text().strip() \
                    and lo - 1e-9 <= loc <= hi + 1e-9:
                locs.append(float(loc))
    return sorted(set(locs))


def shift_px(ax, axis: str, v: float, dv: float) -> float:
    if axis == "y":
        tr = ax.get_yaxis_transform()
        p0, p1 = tr.transform((0, v)), tr.transform((0, v + dv))
        return abs(p1[1] - p0[1])
    tr = ax.get_xaxis_transform()
    p0, p1 = tr.transform((v, 0)), tr.transform((v + dv, 0))
    return abs(p1[0] - p0[0])


def bbox_overlap(a, b) -> float:
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return max(w, 0) * max(h, 0)


def downscale(img: np.ndarray) -> np.ndarray:
    from PIL import Image

    h, w = img.shape[:2]
    s = LONG_SIDE / max(h, w)
    return np.asarray(Image.fromarray(img).resize((round(w * s), round(h * s)), Image.BOX))


# ----------------------------------------------------------------------------- per pair
def perturbation_deltas(qm: dict, table) -> list[tuple[int, int, float]]:
    """(row, col, delta) moves of one needed cell that push the answer out by 5.01% each way."""
    g = qm["gold"]
    out = []
    funcs = qm.get("func", "cell").split("/")
    for (i, j) in qm["needed"]:
        a = float(table.iloc[i, j])
        if qm["kind"] == "single":
            d = TWIN * abs(a) if a != 0 else TWIN * abs(g)
            out += [(i, j, d), (i, j, -d)]
            continue
        slope = 1.0
        if funcs == ["a/b"]:
            others = [float(table.iloc[r, c]) for r, c in qm["needed"] if (r, c) != (i, j)]
            slope = 1 / abs(others[0]) if others and others[0] else 1.0
        elif funcs == ["mean"]:
            slope = 0.5
        d = TWIN * abs(g) / slope
        out += [(i, j, d), (i, j, -d)]
    return out


def audit_pair(args):
    pair, qm = args
    pid, split, img = pair["pert"], pair["split"], pair["imgname"]
    rec = {"pair_id": pair["pair_id"], "qid": pair["qid"], "pert": pid, "family": pair["family"],
           "kind": qm["kind"]}
    if qm["kind"] not in ("single", "two_cell"):
        rec["label"] = "C" if qm["kind"] == "zero" else "U"
        rec["why"] = qm["kind"]
        return rec
    if pid in NO_RENDER:
        rec.update(label="U", why="renderer needs labellines")
        return rec
    try:
        table, title, ylab = load_table(split, img)
        fig, base = render(pid, table, title, ylab)
        if fig is None:
            rec.update(label="U", why="script skips this table")
            return rec
        rel = released(split, pid, img)
        rec["fidelity_diff_frac"] = (float((np.abs(base.astype(int) - rel.astype(int)).max(-1) > 0)
                                           .mean()) if base.shape == rel.shape else None)
        ax = data_axes(fig)
        renderer = fig.canvas.get_renderer()
        axis = "x" if pid in HORIZONTAL else "y"
        scale = ax.get_yscale() if axis == "y" else ax.get_xscale()
        ticks = labelled_ticks(ax, axis)
        needed = [tuple(c) for c in qm["needed"]]
        vals = [float(table.iloc[i, j]) for i, j in needed]
        rec.update(axis=axis, scale=scale, n_labelled_ticks=len(ticks), stacked=pid in STACKED,
                   needed_vals=vals)
        # A1: log scale cannot encode <= 0
        rec["A1"] = scale == "log" and any(v <= 0 for v in vals)
        # precision r and geometric shift at the tolerance boundary, per needed cell
        deltas = perturbation_deltas(qm, table)
        rs, shifts = [], []
        for (i, j, d) in deltas[::2]:
            v = float(table.iloc[i, j])
            if scale == "log":
                if v <= 0:
                    rs.append(0.0)
                    shifts.append(0.0)
                    continue
                lt = [math.log10(t) for t in ticks if t > 0]
                sp = min(np.diff(lt)) if len(lt) >= 2 else math.inf
                dv = math.log10(v + d) - math.log10(v) if v + d > 0 else math.inf
                lo_d = math.log10(v) - math.log10(v - d) if v - d > 0 else math.inf
                rs.append(min(dv, lo_d) / sp)
            else:
                sp = min(np.diff(ticks)) if len(ticks) >= 2 else math.inf
                rs.append(d / sp)
            shifts.append(shift_px(ax, axis, v, d) if not (scale == "log" and v <= 0) else 0.0)
        rec["r_min"] = float(min(rs))
        rec["shift_native_min"] = float(min(shifts))
        rec["shift_448_min"] = float(min(shifts)) * LONG_SIDE / max(base.shape[:2])
        # printed values
        ncol = table.shape[1] - 1
        texts = list(ax.texts)
        rec["printed"] = False
        if pid in PRINTED and len(texts) >= table.shape[0] * ncol:
            ok, overl = True, False
            boxes = [t.get_window_extent(renderer) for t in texts]
            for (i, j), v in zip(needed, vals):
                k = i * ncol + (j - 1)
                s = texts[k].get_text()
                try:
                    pv = float(s)
                except ValueError:
                    ok = False
                    continue
                if abs(pv - v) > TOL * abs(v):
                    ok = False
                bk = boxes[k]
                if any(bbox_overlap(bk, b) > 0 for m, b in enumerate(boxes) if m != k):
                    overl = True
                if bk.x1 < 0 or bk.x0 > base.shape[1] or bk.y1 < 0 or bk.y0 > base.shape[0]:
                    ok = False
            rec["printed"] = ok
            rec["printed_overlap"] = overl
        # category label (tick label) presence / overlap
        cat_axis = ax.xaxis if axis == "y" else ax.yaxis
        tls = [t for t in (cat_axis.get_ticklabels()) if t.get_visible() and t.get_text()]
        tboxes = [t.get_window_extent(renderer) for t in tls]
        tick_overlap, label_found, label_outside = False, True, False
        for (i, j) in needed:
            if pid in PIVOT:
                key = str(table.columns[j])
            else:
                key = table.iloc[i, 0]
            want = textwrap.fill(key, 8) if isinstance(key, str) else None
            idx = None
            for m, t in enumerate(tls):
                if want is not None and t.get_text() == want:
                    idx = m
                    break
                if want is None:
                    try:
                        if abs(float(t.get_text().replace("−", "-")) - float(key)) < 1e-9:
                            idx = m
                            break
                    except ValueError:
                        pass
            if idx is None:
                label_found = False
                continue
            b = tboxes[idx]
            if b.x1 < 0 or b.x0 > base.shape[1] or b.y1 < 0 or b.y0 > base.shape[0]:
                label_outside = True
            if any(bbox_overlap(b, o) > 0 for m, o in enumerate(tboxes) if m != idx):
                tick_overlap = True
        rec.update(tick_overlap=tick_overlap, label_found=label_found, label_outside=label_outside)
        # series distinguishability (legend handles; colours measured on the released PNG)
        leg = ax.get_legend()
        series_idx = sorted({(i if pid in PIVOT else j - 1) for i, j in needed})
        n_series = table.shape[0] if pid in PIVOT else ncol
        rec["n_series"] = n_series
        rec["dE_min"], rec["dup_style"], rec["cue_only"] = None, False, CUE_ONLY.get(pid)
        if n_series > 1 and leg is not None:
            lt = leg.get_texts()
            if len(lt) == n_series:
                from matplotlib.transforms import Bbox
                fs = lt[0].get_fontsize() * fig.dpi / 72
                hb = []
                for t in lt:  # handle sits left of its text: handlelength 2 + pad 0.8 (em)
                    tb = t.get_window_extent(renderer)
                    hb.append(Bbox([[tb.x0 - 2.8 * fs, tb.y0], [tb.x0 - 0.8 * fs, tb.y1]]))
                cols = [handle_colour(rel, b) for b in hb]
                des = []
                for s in series_idx:
                    for m in range(n_series):
                        if m != s and cols[s] is not None and cols[m] is not None:
                            des.append(ciede2000(cols[s], cols[m]))
                rec["dE_min"] = float(min(des)) if des else None
                if pid == "4a3":  # random.choices: two series can get the same linestyle
                    H = rel.shape[0]

                    def crop(b):
                        return rel[int(H - b.y1) - 1:int(H - b.y0) + 1,
                                   int(b.x0) - 1:int(b.x1) + 1].astype(int)
                    for s in series_idx:
                        for m in range(n_series):
                            if m != s:
                                c1, c2 = crop(hb[s]), crop(hb[m])
                                if c1.shape == c2.shape and np.abs(c1 - c2).max() <= 10:
                                    rec["dup_style"] = True
        # twin certificate
        tw = []
        tf = table.copy()
        for j in sorted({j for _, j in needed}):
            tf[tf.columns[j]] = tf[tf.columns[j]].astype(float)
        _, base_f = render(pid, tf, title, ylab)
        rec["float_cast_changes_render"] = bool(base_f.shape != base.shape
                                                or (base_f != base).any())
        for (i, j, d) in deltas:
            t2 = tf.copy()
            t2.iloc[i, j] = float(t2.iloc[i, j]) + d
            _, img2 = render(pid, t2, title, ylab)
            if img2 is None or img2.shape != base_f.shape:
                tw.append({"cell": [i, j], "d": d, "shape_change": True, "n_diff": -1,
                           "max_diff": 255, "n_diff_448": -1, "max_diff_448": 255})
                continue
            dif = np.abs(img2.astype(int) - base_f.astype(int)).max(-1)
            a4, b4 = downscale(base_f), downscale(img2)
            d4 = np.abs(a4.astype(int) - b4.astype(int)).max(-1)
            tw.append({"cell": [i, j], "d": d, "n_diff": int((dif > 0).sum()),
                       "max_diff": int(dif.max()), "n_diff_448": int((d4 > 0).sum()),
                       "max_diff_448": int(d4.max())})
        rec["twin"] = tw
        cells = {}
        for t in tw:
            cells.setdefault(tuple(t["cell"]), []).append(t["n_diff"] == 0)
        rec["A2"] = bool(cells) and all(all(v) for v in cells.values())
        rec["A3"] = rec["dup_style"]
        rec["A4"] = label_outside
        # classification
        d3 = (n_series > 1 and (rec["cue_only"] in ("marker", "size", "hatch")
                                or (rec["dE_min"] is not None and rec["dE_min"] < 10
                                    and rec["cue_only"] is None)))
        no_ticks = len(ticks) < 2
        flags = {
            "D1": (not rec["printed"]) and rec["r_min"] < 0.25,
            "D2": (not rec["printed"]) and rec["shift_448_min"] < 1.0,
            "D3": d3,
            "D4": tick_overlap or (no_ticks and not rec["printed"])
                  or (rec["printed"] and rec.get("printed_overlap", False)),
        }
        rec["D_flags"] = [k for k, v in flags.items() if v]
        if rec["A1"] or rec["A2"] or rec["A3"] or rec["A4"]:
            rec["label"] = "A"
        elif rec["D_flags"]:
            rec["label"] = "D"
        elif rec["printed"]:
            rec["label"] = "V"
        else:
            rec["label"] = "R"
        return rec
    except Exception as e:  # noqa: BLE001
        rec.update(label="U", why="error: " + repr(e)[:200], tb=traceback.format_exc()[-800:])
        return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "work", "rcqa_pair_features.jsonl"))
    args = ap.parse_args()
    pairs = [json.loads(l) for l in open(os.path.join(HERE, "work", "rcqa_all_pairs.jsonl"))]
    qmap = {m["qid"]: m for m in map(json.loads, open(os.path.join(HERE, "work", "rcqa_qmap.jsonl")))}
    jobs = [(p, qmap[p["qid"]]) for p in pairs]
    if args.limit:
        jobs = jobs[:: max(1, len(jobs) // args.limit)][: args.limit]
    with Pool(args.workers) as pool, open(args.out, "w") as fh:
        for n, rec in enumerate(pool.imap_unordered(audit_pair, jobs, chunksize=4)):
            fh.write(json.dumps(rec) + "\n")
            if n % 500 == 0:
                print(n, flush=True)
    print("done", len(jobs))


if __name__ == "__main__":
    main()
