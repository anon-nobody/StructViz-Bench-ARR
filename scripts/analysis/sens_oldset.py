#!/usr/bin/env python3
"""Residual tabular gap on the question set of the earlier scatter-plot rule (post hoc).

The strict labels of the main analysis mark 635 tabular questions answerable in every format.
Before the scatter-plot rule was corrected (after model outputs had been seen) the set had 186
questions. This script restores the earlier tabular rule (sens_oldrule_tabular.py), checks that
it gives 186 questions for the models run on all pairs, and recomputes the gap there under both
scorers, with and without the scatter plot. Aggregates only; writes sens_oldset.json."""
import json
import os
from collections import Counter

import sens_common as c
import sens_oldrule_tabular as old

meta, q2d, nc, strict, loose = c.base()
ns = dict(vars(c.v2a))
exec(old.OLD_SOURCE, ns)  # noqa: S102
cur = c.v2a.classify_v2_tabular
c.v2a.classify_v2_tabular = ns["classify_v2_tabular"]
try:
    strict_old = c.rc.v2_cats(meta, strict=True)
finally:
    c.v2a.classify_v2_tabular = cur
assert c.rc.v2_cats(meta, strict=True) == strict
EM = {"norm": c.load_em("norm"), "strict": c.load_em("strict")}
out = {"models": {}}
for m in c.MODELS:
    rec = {"subset": c.SPEC[m]["subset"]}
    qs_old = c.qset(EM["norm"][m], meta, nc, strict_old)
    qs_new = c.qset(EM["norm"][m], meta, nc, strict)
    rec.update(n_old=len(qs_old), n_new=len(qs_new), old_subset_of_new=set(qs_old) <= set(qs_new),
               tasks_old=dict(Counter(meta[q]["task"] for q in qs_old)))
    for sc in ("norm", "strict"):
        for scat in (True, False):
            fm = c.TAB if scat else [f for f in c.TAB if f != "scatter_plot"]
            s = c.summary(EM[sc][m], qs_old, fm, q2d)
            s["perm_p"] = c.omnibus(EM[sc][m], qs_old, fm, q2d)
            rec[f"{sc}|{'all5' if scat else 'no_scatter'}"] = s
            print(f"{m:26s} n={len(qs_old)} {sc:6s} scatter={scat!s:5s} "
                  f"{c.fmt(s['naive'], s['naive_ci'])} cf {c.fmt(s['crossfit'], s['crossfit_ci'])} "
                  f"p={s['perm_p']:.4f} {s['best']}/{s['worst']}", flush=True)
    out["models"][m] = rec
out["gate"] = {m: out["models"][m]["n_old"] for m in c.FULL}
out["gate"]["ok"] = all(out["models"][m]["n_old"] == 186 for m in c.FULL)
print(out["gate"])
json.dump(out, open(os.path.join(c.HERE, "sens_oldset.json"), "w"), indent=1)
