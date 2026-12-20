#!/usr/bin/env python3
"""Qwen3-VL-8B minus each Qwen2.5-VL tabular gap, shared resamples.
naive: residual_heterogeneity.py method (per-model best/worst fixed on the full sample,
default_rng(0), B=5000 shared object resamples). cross-fitted: difference of cross-fitted
estimates, CI from paired draws of the cross-fitted bootstrap (same seed -> same splits)."""
import json
import os

import numpy as np

import sens_common as c

B = 5000
meta, q2d, nc, strict, loose = c.base()
EM = {"norm": c.load_em("norm"), "strict": c.load_em("strict"), "tol5": c.load_em("tol5")}
out = {}
for lab, cats in (("strict", strict), ("non-strict", loose)):
    for sc in ("norm", "strict", "tol5"):
        qsets = [c.qset(EM[sc][m], meta, nc, cats) for m in c.FULL]
        assert all(q == qsets[0] for q in qsets)
        qs = qsets[0]
        for scat in (True, False):
            fm = c.TAB if scat else [f for f in c.TAB if f != "scatter_plot"]
            mats = {m: c.st.obj_matrix(EM[sc][m], qs, fm, q2d) for m in c.FULL}
            N = mats[c.FULL[0]][1]
            idx = np.random.default_rng(0).integers(0, len(N), size=(B, len(N)))
            nb = N[idx].sum(1)
            gaps, boot, cf, cfd = {}, {}, {}, {}
            for m in c.FULL:
                S = mats[m][0]
                tot = S.sum(0)
                b, w = int(np.argmax(tot)), int(np.argmin(tot))
                sb = S[idx].sum(1)
                boot[m] = 100 * (sb[:, b] - sb[:, w]) / nb
                gaps[m] = 100 * (tot[b] - tot[w]) / N.sum()
                cf[m] = c.summary(EM[sc][m], qs, fm, q2d)["crossfit"]
                cfd[m] = c.crossfit_draws(EM[sc][m], qs, fm, q2d)
            rec = {"n_q": len(qs), "n_obj": len(N), "gaps": gaps, "crossfit": cf, "diff": {}}
            for o in c.FULL[:2]:
                d = boot["Qwen3-VL-8B"] - boot[o]
                dc = cfd["Qwen3-VL-8B"] - cfd[o]
                rec["diff"][o] = {
                    "naive": gaps["Qwen3-VL-8B"] - gaps[o],
                    "naive_ci": [float(x) for x in np.percentile(d, [2.5, 97.5])],
                    "crossfit": cf["Qwen3-VL-8B"] - cf[o],
                    "crossfit_ci": [float(x) for x in np.percentile(dc, [2.5, 97.5])]}
            key = f"{lab}|{sc}|{'all formats' if scat else 'no scatter'}"
            out[key] = rec
            print(key, f"n={len(qs)}", " ; ".join(
                f"vs {o[-3:]}: naive {c.fmt(v['naive'], v['naive_ci'])} cf "
                f"{c.fmt(v['crossfit'], v['crossfit_ci'])}" for o, v in rec["diff"].items()),
                flush=True)
g = out["strict|norm|all formats"]["diff"]
out["_gate"] = {"published": "17.8 [11.5,24.2]; 18.6 [12.0,25.1]",
                "got": "; ".join(c.fmt(g[o]["naive"], g[o]["naive_ci"]) for o in c.FULL[:2])}
print(out["_gate"])
json.dump(out, open(os.path.join(c.HERE, "sens_between.json"), "w"), indent=1)
