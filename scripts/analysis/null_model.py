#!/usr/bin/env python3
"""Precomputation interaction against a constant-reading null model (R4/R5, six models, 36 cells).

    ./.venv/bin/python scripts/analysis/null_model.py

Per model x modality x image channel cell, over the questions answered in all four
(channel, level) cells (as scale_robustness.py), with A_L the text accuracy at level L,
r_L = P(image correct | text correct) and w_L = P(image correct | text wrong):
  observed interaction  D_obs  = (I_P1 - I_P0) - (A_P1 - A_P0)
  null interaction      D_null = (r0 - w0 - 1) * (A_P1 - A_P0)
D_null is what a model whose image channel keeps r and w fixed across levels would show: any
imperfect reader (r - w < 1) has a negative interaction in points without any cost specific to
the intermediate. D_obs - D_null = (r1 - r0) * A_P1 + (w1 - w0) * (1 - A_P1).
Scoring as r4_analysis (canonical_em + raw fallback). CIs: object-cluster bootstrap
(data_ids resampled within the modality; B=5000, random.Random(0)).
Inputs: the R4/R5 Part B raw files via r5_analysis.b_paths (local only). Writes
scripts/analysis/null_model.json (aggregates only).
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
OUT = os.path.join(HERE, "null_model.json")


def stat(Q, S, ch):
    n = len(Q)
    A = {lv: sum(S[(q, "text", lv)] for q in Q) / n for lv in ("P0", "P1")}
    img = {lv: sum(S[(q, ch, lv)] for q in Q) / n for lv in ("P0", "P1")}

    def rw(lv):
        t = [q for q in Q if S[(q, "text", lv)] == 1]
        f = [q for q in Q if S[(q, "text", lv)] == 0]
        return (sum(S[(q, ch, lv)] for q in t) / max(1, len(t)),
                sum(S[(q, ch, lv)] for q in f) / max(1, len(f)))
    (r0, w0), (r1, w1) = rw("P0"), rw("P1")
    obs = (img["P1"] - img["P0"]) - (A["P1"] - A["P0"])
    null = (r0 - w0 - 1) * (A["P1"] - A["P0"])
    return 100 * obs, 100 * null, 100 * (obs - null), r0, r1, w0, w1, A["P0"], A["P1"]


def main():
    items = r4a.read_jsonl(os.path.join(ROOT, "results", "r4", "items.jsonl"))
    meta = {it["question_id"]: it for it in items}
    rng = random.Random(0)
    out = {"config": {"B_boot": B, "seed": 0, "cluster": "data_id",
                      "scoring": "r4_analysis.canon_raw"}, "cells": {}}
    for mk, name in r5a.MODELS.items():
        rows, _ = r5a.load_rows(r5a.b_paths(mk))
        S = r5a.scores(rows, r4a.canon_raw)
        for md in MODS:
            qs = sorted(q for q in meta if meta[q]["modality"] == md and all(
                (q, c, lv) in S for c in ("text",) + CHS for lv in ("P0", "P1")))
            by = defaultdict(list)
            for q in qs:
                by[meta[q]["data_id"]].append(q)
            objs = sorted(by)
            draws = [[objs[rng.randrange(len(objs))] for _ in objs] for _ in range(B)]
            for ch in CHS:
                e = stat(qs, S, ch)
                d = sorted(stat([q for o in dr for q in by[o]], S, ch)[2] for dr in draws)
                out["cells"][f"{mk}|{md}|{ch}"] = {
                    "model": name, "n_questions": len(qs), "n_obj": len(objs),
                    "obs": e[0], "null": e[1], "diff": e[2],
                    "diff_ci": [d[int(0.025 * B)], d[int(0.975 * B) - 1]],
                    "r0": e[3], "r1": e[4], "w0": e[5], "w1": e[6], "A0": e[7], "A1": e[8]}
    cl = list(out["cells"].values())
    out["summary"] = {
        "n_cells": len(cl),
        "obs_mean": sum(c["obs"] for c in cl) / len(cl),
        "null_mean": sum(c["null"] for c in cl) / len(cl),
        "null_neg": sum(c["null"] < 0 for c in cl),
        "diff_pos": sum(c["diff"] > 0 for c in cl),
        "diff_sig_pos": sum(c["diff_ci"][0] > 0 for c in cl),
        "diff_sig_neg": sum(c["diff_ci"][1] < 0 for c in cl),
        "w0_min": min(c["w0"] for c in cl), "w0_max": max(c["w0"] for c in cl),
        "sig_neg_cells": sorted(k for k, c in out["cells"].items() if c["diff_ci"][1] < 0)}
    json.dump(out, open(OUT, "w"), indent=1)
    for k, c in out["cells"].items():
        print(f"{k:32s} obs {c['obs']:+6.1f} null {c['null']:+6.1f} diff {c['diff']:+6.1f} "
              f"[{c['diff_ci'][0]:+5.1f},{c['diff_ci'][1]:+5.1f}]")
    print(out["summary"])


if __name__ == "__main__":
    main()
