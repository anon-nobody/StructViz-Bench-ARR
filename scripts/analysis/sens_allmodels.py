#!/usr/bin/env python3
"""Tabular residual gap under both scorers for all ten expressive-suite models (post hoc).

Strict labels; normalised and strict exact match; with and without the scatter plot; naive gap
with object-cluster CI, cross-fitted gap with bootstrap CI, range permutation p. The seven
subset models use their own 185-question set. Aggregates only; writes sens_allmodels.json."""
import json
import os

import sens_common as c

meta, q2d, nc, strict, loose = c.base()
EM = {"norm": c.load_em("norm"), "strict": c.load_em("strict")}
out = {"models": {}}
for m in c.MODELS:
    rec = {"subset": c.SPEC[m]["subset"]}
    for sc in ("norm", "strict"):
        qs = c.qset(EM[sc][m], meta, nc, strict)
        for scat in (True, False):
            fm = c.TAB if scat else [f for f in c.TAB if f != "scatter_plot"]
            s = c.summary(EM[sc][m], qs, fm, q2d)
            s["perm_p"] = c.omnibus(EM[sc][m], qs, fm, q2d)
            rec[f"{sc}|{'all5' if scat else 'no_scatter'}"] = s
            print(f"{m:26s} n={s['n_q']} {sc:6s} scatter={scat!s:5s} "
                  f"{c.fmt(s['naive'], s['naive_ci'])} cf {c.fmt(s['crossfit'], s['crossfit_ci'])} "
                  f"p={s['perm_p']:.4f} {s['best']}/{s['worst']}", flush=True)
    out["models"][m] = rec
exp = {"Qwen2.5-VL-7B": (6.9, 9.0), "Qwen2.5-VL-32B": (6.1, 21.3), "Qwen3-VL-8B": (24.7, 27.2),
       "InternVL3.5-8B": (15.7, 29.2), "Gemma-4-E4B": (10.3, 16.2), "Qwen2.5-VL-3B": (11.9, 24.3),
       "Qwen2.5-VL-72B (AWQ)": (10.8, 31.9)}
gate = {}
for m, (n, s) in exp.items():
    got = (round(out["models"][m]["norm|all5"]["naive"], 1),
           round(out["models"][m]["strict|all5"]["naive"], 1))
    gate[m] = {"printed": [n, s], "got": list(got), "ok": got == (n, s)}
out["gate"] = gate
print(json.dumps(gate, indent=1))
json.dump(out, open(os.path.join(c.HERE, "sens_allmodels.json"), "w"), indent=1)
