#!/usr/bin/env python3
"""tabular gap on the non-strict question sets under a 5% relative tolerance for numeric
answers (scatter_lookup_tolerance.tol5 applied to every row: exact under the normalised
scorer, or prediction and key both numeric with |p-k| <= 0.05|k|). All ten models; the seven
subset models have their own (smaller) question set. Normalised-EM values alongside."""
import json
import os

import sens_common as c

meta, q2d, nc, strict, loose = c.base()
EMn, EMt = c.load_em("norm"), c.load_em("tol5")
out = {}
for m in c.MODELS:
    rec = {"subset": c.SPEC[m]["subset"]}
    for lab, cats in (("non-strict", loose), ("strict", strict)):
        qs = c.qset(EMn[m], meta, nc, cats)
        assert qs == c.qset(EMt[m], meta, nc, cats)
        num = sum(c.rc.to_float(c.rc.norm(meta[q]["answer"])) is not None for q in qs)
        r = {"n_numeric_keys": num, "norm": c.summary(EMn[m], qs, c.TAB, q2d),
             "tol5": c.summary(EMt[m], qs, c.TAB, q2d),
             "tol5_perm_p": c.omnibus(EMt[m], qs, c.TAB, q2d)}
        ns = [f for f in c.TAB if f != "scatter_plot"]
        r["tol5_no_scatter"] = c.summary(EMt[m], qs, ns, q2d)
        rec[lab] = r
        t = r["tol5"]
        print(f"{m:26s} {lab:10s} n={t['n_q']:3d} norm {c.fmt(r['norm']['naive'], r['norm']['naive_ci'])}"
              f" | tol5 {c.fmt(t['naive'], t['naive_ci'])} cf {c.fmt(t['crossfit'], t['crossfit_ci'])}"
              f" {t['best']}/{t['worst']} p={r['tol5_perm_p']:.4f} | "
              + " ".join(f"{k[:4]}={v:.1f}" for k, v in t["per_format"].items()), flush=True)
    out[m] = rec
# gate: non-strict normalised gaps must span the published 21.7-45.6
g = [round(out[m]["non-strict"]["norm"]["naive"], 1) for m in c.MODELS]
out["_gate"] = {"nonstrict_norm_range": [min(g), max(g)], "published": [21.7, 45.6],
                "ok": [min(g), max(g)] == [21.7, 45.6]}
print(out["_gate"])
json.dump(out, open(os.path.join(c.HERE, "sens_tolerance.json"), "w"), indent=1)
