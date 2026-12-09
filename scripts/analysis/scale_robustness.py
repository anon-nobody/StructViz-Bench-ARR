#!/usr/bin/env python3
"""Measurement-scale robustness of the R4/R5 precomputation interaction (six models, 36 cells).

    ./.venv/bin/python scripts/analysis/scale_robustness.py

For each model x modality x image channel cell, the interaction
(P1 - P0)_image - (P1 - P0)_text is computed on three scales over the questions answered in all
four (channel, level) cells:
  pp     - accuracy in percentage points (equals the paper's INTERACTION up to the question set);
  logit  - difference of log-odds differences, accuracies smoothed as (p*n + 0.5) / (n + 1);
  retention - among questions the text channel answers correctly at a level, the share the image
          channel also answers; reported as retention(P1) - retention(P0).
Scoring as r4_analysis (canonical_em + raw fallback, main scorer). CIs: object-cluster bootstrap
(data_ids resampled with replacement within the modality; B=5000, random.Random(0)).
Inputs: the R4/R5 Part B raw files via r5_analysis.b_paths (local only). Writes
scripts/analysis/scale_robustness.json (aggregates only).
"""
from __future__ import annotations

import json
import math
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
OUT = os.path.join(HERE, "scale_robustness.json")


def lg(p, n):
    p = (p * n + 0.5) / (n + 1)
    return math.log(p / (1 - p))


def stat(Q, S, ch):
    n = len(Q)
    a = {(c, lv): sum(S[(q, c, lv)] for q in Q) / n for c in ("text", ch) for lv in ("P0", "P1")}
    pp = 100 * ((a[(ch, "P1")] - a[(ch, "P0")]) - (a[("text", "P1")] - a[("text", "P0")]))
    li = (lg(a[(ch, "P1")], n) - lg(a[(ch, "P0")], n)) - \
        (lg(a[("text", "P1")], n) - lg(a[("text", "P0")], n))

    def ret(lv):
        t = [q for q in Q if S[(q, "text", lv)] == 1]
        return sum(S[(q, ch, lv)] for q in t) / max(1, len(t))
    return pp, li, ret("P0"), ret("P1"), ret("P1") - ret("P0")


def main():
    items = r4a.read_jsonl(os.path.join(ROOT, "results", "r4", "items.jsonl"))
    meta = {it["question_id"]: it for it in items}
    rng = random.Random(0)
    out = {"config": {"B_boot": B, "seed": 0, "cluster": "data_id", "smoothing": "(p*n+0.5)/(n+1)",
                      "scoring": "r4_analysis.canon_raw"}, "cells": {}}
    for mk, name in r5a.MODELS.items():
        rows, _ = r5a.load_rows(r5a.b_paths(mk))
        S = r5a.scores(rows, r4a.canon_raw)
        for md in MODS:
            qs = sorted(q for q in meta if meta[q]["modality"] == md and all(
                (q, c, lv) in S for c in ("text", "textimg", "native") for lv in ("P0", "P1")))
            by = defaultdict(list)
            for q in qs:
                by[meta[q]["data_id"]].append(q)
            objs = sorted(by)
            draws = [[objs[rng.randrange(len(objs))] for _ in objs] for _ in range(B)]
            for ch in CHS:
                est = stat(qs, S, ch)
                bs = [stat([q for o in d for q in by[o]], S, ch) for d in draws]

                def ci(i, bs=bs):
                    v = sorted(b[i] for b in bs)
                    return [v[int(0.025 * B)], v[int(0.975 * B) - 1]]
                out["cells"][f"{mk}|{md}|{ch}"] = {
                    "model": name, "n_questions": len(qs), "n_obj": len(objs),
                    "pp": est[0], "pp_ci": ci(0), "logit": est[1], "logit_ci": ci(1),
                    "ret_P0": est[2], "ret_P1": est[3], "dret": est[4], "dret_ci": ci(4)}
    cl = list(out["cells"].values())
    out["summary"] = {
        "n_cells": len(cl),
        "pp_neg": sum(r["pp"] < 0 for r in cl), "pp_sig_neg": sum(r["pp_ci"][1] < 0 for r in cl),
        "logit_neg": sum(r["logit"] < 0 for r in cl),
        "logit_sig_neg": sum(r["logit_ci"][1] < 0 for r in cl),
        "logit_sig_pos": sum(r["logit_ci"][0] > 0 for r in cl),
        "dret_neg": sum(r["dret"] < 0 for r in cl),
        "dret_sig_neg": sum(r["dret_ci"][1] < 0 for r in cl),
        "dret_pos": sum(r["dret"] > 0 for r in cl),
        "dret_sig_pos": sum(r["dret_ci"][0] > 0 for r in cl)}
    json.dump(out, open(OUT, "w"), indent=1)
    for k, r in out["cells"].items():
        print(f"{k:32s} pp {r['pp']:+6.1f} logit {r['logit']:+.2f} "
              f"[{r['logit_ci'][0]:+.2f},{r['logit_ci'][1]:+.2f}] dret {r['dret']:+.2f} "
              f"[{r['dret_ci'][0]:+.2f},{r['dret_ci'][1]:+.2f}]")
    print(out["summary"])




def table_rows():
    """Per-model rows for acl2027/tables/tab_scale_robust.tex (from scale_robustness.json)."""
    d = json.load(open(OUT))
    import r5_analysis as r5
    out = []
    for mk, name in r5.MODELS.items():
        cl = [v for k, v in d["cells"].items() if k.startswith(mk + "|")]
        if not cl:
            continue
        ml = sum(r["logit"] for r in cl) / len(cl)
        md = sum(r["dret"] for r in cl) / len(cl)
        f = (lambda x: f"{x:.2f}".replace("-", "$-$"))
        out.append(f"{name} & {f(ml)} & {sum(r['logit_ci'][1] < 0 for r in cl)} & "
                   f"{sum(r['logit_ci'][0] > 0 for r in cl)} & {f(md)} & "
                   f"{sum(r['dret_ci'][0] > 0 for r in cl)} & {sum(r['dret_ci'][1] < 0 for r in cl)} \\\\")
    return out


def write_table():
    tab = os.path.join(ROOT, "acl2027", "tables")
    if not os.path.isdir(tab):  # paper sources are not released
        return
    with open(os.path.join(tab, "tab_scale_robust.tex"), "w") as fh:
        fh.write("% Generated by scripts/analysis/scale_robustness.py; do not edit by hand.\n"
                 "\\begin{tabular}{lcccccc}\n\\toprule\n"
                 " & \\multicolumn{3}{c}{Log-odds interaction} & \\multicolumn{3}{c}{Retention change} \\\\\n"
                 "Model & Mean & $<0^{*}$ & $>0^{*}$ & Mean & $>0^{*}$ & $<0^{*}$ \\\\\n"
                 "\\midrule\n" + "\n".join(table_rows()) + "\n\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    if "--table-only" not in sys.argv:
        main()
    write_table()
