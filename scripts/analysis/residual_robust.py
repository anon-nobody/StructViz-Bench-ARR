#!/usr/bin/env python3
"""Robustness of the expressive-suite residual gaps: leave-one-format-out, omnibus test, templates.

    ./.venv/bin/python scripts/analysis/residual_robust.py

For every expressive-suite model, on the questions answerable in every format under the strict
audit and outside near-constant cells (the sets of Table "tab:v2"):
  all        best minus worst over all formats: naive estimate with object-cluster CI, and the
             cross-fitted estimate (review_acl_r3_stats.selection_corrected: mean over
             split halves, CI from the cross-fitted bootstrap, as in Table "tab:r3selection").
  no_scatter tabular, same questions, scatter_plot removed (the one tabular format that does not
             print values); naive and cross-fitted.
  no_adj     graph, same questions, adjacency_matrix removed; naive and cross-fitted.
  omnibus    a test that needs no choice of best and worst: statistic = range of the per-format
             means; null = within every object, one random permutation of the format labels
             applied to all of that object's questions (formats exchangeable within object);
             B_PERM permutations, p = (hits + 1) / (B_PERM + 1), numpy default_rng(0).
  templates  graph, without the two near-constant graph templates that the cell-level
             near-constant rule does not remove (components-increase counterfactual, 18/20 "no";
             largest-component fraction, 34/36 "1.0"); naive and cross-fitted.
Writes scripts/analysis/residual_robust.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import review_acl_r3_stats as st  # noqa: E402
import review_common as rc  # noqa: E402

B_PERM = 10000
NC_GRAPH_TEMPLATES = ("would the number of connected components increase?",
                      "What fraction of nodes belong to the largest connected component?")
OUT = os.path.join(HERE, "residual_robust.json")


def summary(EM, qs, fmts, q2d):
    if not qs:
        return None
    s = st.selection_corrected(EM, qs, fmts, q2d)
    return {"n_q": s["n_q"], "n_obj": s["n_obj"], "best": s["naive"]["best"],
            "worst": s["naive"]["worst"], "naive": s["naive"]["est"],
            "naive_ci": [s["naive"]["lo"], s["naive"]["hi"]],
            "crossfit": s["split_half"]["crossfit"]["mean"],
            "crossfit_ci": [s["crossfit_boot"]["lo"], s["crossfit_boot"]["hi"]],
            "per_format": s["naive"]["per_format"]}


def omnibus(EM, qs, fmts, q2d, rng):
    S, N = st.obj_matrix(EM, qs, fmts, q2d)
    n = N.sum()
    obs = 100 * (S.sum(0).max() - S.sum(0).min()) / n
    m, F = S.shape
    hits = 0
    for _ in range(B_PERM):
        perm = rng.permuted(np.tile(np.arange(F), (m, 1)), axis=1)
        tot = np.take_along_axis(S, perm, axis=1).sum(0)
        if 100 * (tot.max() - tot.min()) / n >= obs - 1e-12:
            hits += 1
    return {"range": obs, "p": (hits + 1) / (B_PERM + 1), "B": B_PERM}


def main():
    meta = rc.load_bench()
    if any(r.get("ett_redacted") for r in meta.values()):
        sys.exit("ETT-derived items are redacted in this copy of the benchmark; rebuild them "
                 "first with scripts/data/rebuild_ett.py (see README, 'ETT-derived items').")
    q2d = {q: b["data_id"] for q, b in meta.items()}
    nc = rc.near_constant()
    cat2s = rc.v2_cats(meta, strict=True)
    EM2 = st.load_v2_all()
    rng = np.random.default_rng(0)
    res = {"config": {"B_perm": B_PERM, "B_boot": st.B_BOOT, "cluster": "data_id"}, "models": {}}
    for spec in st.V2_MODELS:
        m = spec["name"]
        em = EM2[m]
        samp = st.v2_samples(em, meta, nc, cat2s)
        rec = {"subset": spec["subset"]}
        for md, drop_fmt, key in (("tabular", "scatter_plot", "no_scatter"),
                                  ("graph", "adjacency_matrix", "no_adj")):
            fm = rc.FORMATS[md]
            qs = [q for q in samp[md]["answerable"] if all(f in em[q] for f in fm)]
            r = {"all": summary(em, qs, fm, q2d),
                 key: summary(em, qs, [f for f in fm if f != drop_fmt], q2d),
                 "omnibus": omnibus(em, qs, fm, q2d, rng),
                 "omnibus_" + key: omnibus(em, qs, [f for f in fm if f != drop_fmt], q2d, rng)}
            if md == "graph":
                keep = [q for q in qs if not any(t in meta[q]["question"]
                                                 for t in NC_GRAPH_TEMPLATES)]
                r["no_nc_templates"] = summary(em, keep, fm, q2d)
            rec[md] = r
        res["models"][m] = rec
    json.dump(res, open(OUT, "w"), indent=1)

    def f(s):
        return (f"{s['naive']:5.1f} [{s['naive_ci'][0]:5.1f},{s['naive_ci'][1]:5.1f}] "
                f"cf {s['crossfit']:5.1f} [{s['crossfit_ci'][0]:5.1f},{s['crossfit_ci'][1]:5.1f}] "
                f"{s['best'][:6]}/{s['worst'][:6]}")
    for m, rec in res["models"].items():
        t, g = rec["tabular"], rec["graph"]
        print(f"{m}")
        print(f"  tab all        n={t['all']['n_q']:3d} {f(t['all'])}  omnibus p={t['omnibus']['p']:.4f}")
        print(f"  tab no scatter       {f(t['no_scatter'])}  omnibus p={t['omnibus_no_scatter']['p']:.4f}")
        print(f"  graph all      n={g['all']['n_q']:3d} {f(g['all'])}  omnibus p={g['omnibus']['p']:.4f}")
        print(f"  graph no adj         {f(g['no_adj'])}  omnibus p={g['omnibus_no_adj']['p']:.4f}")
        print(f"  graph no nc-t  n={g['no_nc_templates']['n_q']:3d} {f(g['no_nc_templates'])}")


if __name__ == "__main__":
    main()
