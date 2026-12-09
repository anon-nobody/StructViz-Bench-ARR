#!/usr/bin/env python3
"""Precomputation experiment: pooled interaction, control contrasts and multiplicity (36 cells).

    ./.venv/bin/python scripts/analysis/r4_pooled.py

Per model x modality x image channel cell, on questions answered at P0, P1 and C in the text
channel and in that image channel (acc = normalised exact match, r4_analysis.canon_raw):
  interaction   (P1 - P0)_image - (P1 - P0)_text          the paper's quantity
  control       (C  - P0)_image - (C  - P0)_text          does adding an irrelevant panel hurt
                                                          the image channel more than text?
  triple        (P1 - C )_image - (P1 - C )_text          interaction net of the control
  null          (r0 - w0 - 1)(A_P1 - A_P0)                fixed-reader null (null_model.py)
Pooled estimates: the unweighted mean over the 36 cells, with an object-cluster bootstrap in
which data_ids are resampled once per modality and the same resample is used for all six models
(they answer the same questions), B=5000, random.Random(0). The same is reported for the 18
model x modality units after averaging the two image channels, which share the text arm.
Multiplicity: per-cell two-sided bootstrap p-values, Holm-adjusted over the 36 cells.
Inputs: R4/R5 Part B raw files via r5_analysis.b_paths (local only). Writes
scripts/analysis/r4_pooled.json (aggregates only).
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import r4_analysis as r4a  # noqa: E402
import r5_analysis as r5a  # noqa: E402

B = 5000
MODS = ("tabular", "timeseries", "graph")
CHS = ("textimg", "native")
LVS = ("P0", "P1", "C")
KEYS = ("interaction", "control", "triple", "null", "obs_minus_null")
OUT = os.path.join(HERE, "r4_pooled.json")


def cell_stats(Q, S, ch):
    n = len(Q)
    if n == 0:
        return None
    a = {(c, lv): sum(S[(q, c, lv)] for q in Q) / n for c in ("text", ch) for lv in LVS}
    t = [q for q in Q if S[(q, "text", "P0")] == 1]
    f = [q for q in Q if S[(q, "text", "P0")] == 0]
    r0 = sum(S[(q, ch, "P0")] for q in t) / max(1, len(t))
    w0 = sum(S[(q, ch, "P0")] for q in f) / max(1, len(f))
    inter = (a[(ch, "P1")] - a[(ch, "P0")]) - (a[("text", "P1")] - a[("text", "P0")])
    ctrl = (a[(ch, "C")] - a[(ch, "P0")]) - (a[("text", "C")] - a[("text", "P0")])
    null = (r0 - w0 - 1) * (a[("text", "P1")] - a[("text", "P0")])
    return {"interaction": 100 * inter, "control": 100 * ctrl, "triple": 100 * (inter - ctrl),
            "null": 100 * null, "obs_minus_null": 100 * (inter - null)}


def pct(v, lo=0.025, hi=0.975):
    v = sorted(v)
    return [v[int(lo * len(v))], v[int(hi * len(v)) - 1]]


def boot_p(d):
    n = len(d)
    return min(1.0, 2 * min((sum(x <= 0 for x in d) + 1) / (n + 1),
                            (sum(x >= 0 for x in d) + 1) / (n + 1)))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def main():
    items = r4a.read_jsonl(os.path.join(ROOT, "results", "r4", "items.jsonl"))
    meta = {it["question_id"]: it for it in items}
    rng = random.Random(0)
    S = {}
    for mk in r5a.MODELS:
        rows, _ = r5a.load_rows(r5a.b_paths(mk))
        S[mk] = r5a.scores(rows, r4a.canon_raw)
    qs, by, objs = {}, {}, {}
    for md in MODS:
        for mk in S:
            for ch in CHS:
                qs[(mk, md, ch)] = [q for q in meta if meta[q]["modality"] == md and all(
                    (q, c, lv) in S[mk] for c in ("text", ch) for lv in LVS)]
        d = defaultdict(list)
        for q in meta:
            if meta[q]["modality"] == md:
                d[meta[q]["data_id"]].append(q)
        by[md], objs[md] = d, sorted(d)

    cells = sorted(qs)
    point = {c: cell_stats(qs[c], S[c[0]], c[2]) for c in cells}
    keep = {c: set(qs[c]) for c in cells}
    boots = {c: {k: [] for k in KEYS} for c in cells}
    pooled36 = {k: [] for k in KEYS}
    pooled18 = {k: [] for k in KEYS}
    for _ in range(B):
        draw = {md: [objs[md][rng.randrange(len(objs[md]))] for _ in objs[md]] for md in MODS}
        cur = {}
        for c in cells:
            Q = [q for o in draw[c[1]] for q in by[c[1]][o] if q in keep[c]]
            cur[c] = cell_stats(Q, S[c[0]], c[2]) or point[c]
            for k in KEYS:
                boots[c][k].append(cur[c][k])
        for k in KEYS:
            pooled36[k].append(sum(cur[c][k] for c in cells) / len(cells))
            units = defaultdict(list)
            for c in cells:
                units[c[:2]].append(cur[c][k])
            pooled18[k].append(sum(sum(v) / len(v) for v in units.values()) / len(units))

    out = {"config": {"B_boot": B, "seed": 0, "cluster": "data_id (shared across models)",
                      "scoring": "r4_analysis.canon_raw"}, "cells": {}}
    ps = {k: [boot_p(boots[c][k]) for c in cells] for k in ("interaction", "control", "triple")}
    adj = {k: holm(v) for k, v in ps.items()}
    for i, c in enumerate(cells):
        rec = {"model": r5a.MODELS[c[0]], "n_questions": len(qs[c])}
        for k in KEYS:
            rec[k] = point[c][k]
            rec[k + "_ci"] = pct(boots[c][k])
        for k in ("interaction", "control", "triple"):
            rec[k + "_p"] = ps[k][i]
            rec[k + "_p_holm"] = adj[k][i]
        out["cells"]["|".join(c)] = rec
    cl = list(out["cells"].values())

    def units_mean(k):
        u = defaultdict(list)
        for c in cells:
            u[c[:2]].append(point[c][k])
        return sum(sum(v) / len(v) for v in u.values()) / len(u)

    out["pooled"] = {
        k: {"mean36": sum(point[c][k] for c in cells) / len(cells), "ci36": pct(pooled36[k]),
            "mean18": units_mean(k), "ci18": pct(pooled18[k])} for k in KEYS}
    out["summary"] = {
        "n_cells": len(cl),
        "interaction_neg": sum(c["interaction"] < 0 for c in cl),
        "interaction_sig_neg_unadjusted": sum(c["interaction_ci"][1] < 0 for c in cl),
        "interaction_sig_neg_holm": sum(c["interaction"] < 0 and c["interaction_p_holm"] < 0.05
                                        for c in cl),
        "control_neg": sum(c["control"] < 0 for c in cl),
        "control_sig_unadjusted": sum(c["control_ci"][0] > 0 or c["control_ci"][1] < 0
                                      for c in cl),
        "control_sig_holm": sum(c["control_p_holm"] < 0.05 for c in cl),
        "control_min": min(c["control"] for c in cl), "control_max": max(c["control"] for c in cl),
        "triple_neg": sum(c["triple"] < 0 for c in cl),
        "triple_sig_neg_unadjusted": sum(c["triple_ci"][1] < 0 for c in cl),
        "triple_sig_neg_holm": sum(c["triple"] < 0 and c["triple_p_holm"] < 0.05 for c in cl),
        "triple_sig_pos_holm": sum(c["triple"] > 0 and c["triple_p_holm"] < 0.05 for c in cl)}
    json.dump(out, open(OUT, "w"), indent=1)
    for k, c in out["cells"].items():
        print(f"{k:32s} n={c['n_questions']:3d} int {c['interaction']:+6.1f} "
              f"[{c['interaction_ci'][0]:+5.1f},{c['interaction_ci'][1]:+5.1f}] "
              f"pH {c['interaction_p_holm']:.3f} | ctrl {c['control']:+6.1f} "
              f"[{c['control_ci'][0]:+5.1f},{c['control_ci'][1]:+5.1f}] | triple "
              f"{c['triple']:+6.1f} [{c['triple_ci'][0]:+5.1f},{c['triple_ci'][1]:+5.1f}] "
              f"pH {c['triple_p_holm']:.3f}")
    for k, v in out["pooled"].items():
        print(f"pooled {k:15s} 36 cells {v['mean36']:+6.2f} [{v['ci36'][0]:+6.2f},"
              f"{v['ci36'][1]:+6.2f}]   18 units {v['mean18']:+6.2f} [{v['ci18'][0]:+6.2f},"
              f"{v['ci18'][1]:+6.2f}]")
    print(out["summary"])


if __name__ == "__main__":
    main()
