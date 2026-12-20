#!/usr/bin/env python3
"""sensitivity grid of the tabular residual gap, three all-pairs models.
label set (strict 635 / non-strict 803) x scorer (normalised / strict EM) x scatter in/out;
naive gap [CI], cross-fitted gap [CI], range-permutation p. Includes the sanity gate."""
import json
import os

import sens_common as c

meta, q2d, nc, strict, loose = c.base()
EM = {"norm": c.load_em("norm"), "strict": c.load_em("strict")}
rows, gate = [], {}
for lab, cats in (("strict", strict), ("non-strict", loose)):
    for sc in ("norm", "strict"):
        for m in c.FULL:
            em = EM[sc][m]
            qs = c.qset(em, meta, nc, cats)
            for scat in (True, False):
                fm = c.TAB if scat else [f for f in c.TAB if f != "scatter_plot"]
                s = c.summary(em, qs, fm, q2d)
                s.update(model=m, labels=lab, scorer=sc, scatter=scat,
                         perm_p=c.omnibus(em, qs, fm, q2d))
                rows.append(s)
                print(lab, sc, m, scat, s["n_q"], c.fmt(s["naive"], s["naive_ci"]),
                      c.fmt(s["crossfit"], s["crossfit_ci"]), f"p={s['perm_p']:.4f}",
                      s["best"], s["worst"], flush=True)


def get(m, lab, sc, scat):
    return next(r for r in rows if (r["model"], r["labels"], r["scorer"], r["scatter"])
                == (m, lab, sc, scat))


exp = {("Qwen3-VL-8B", "naive"): 24.7, ("Qwen2.5-VL-7B", "naive"): 6.9,
       ("Qwen2.5-VL-32B", "naive"): 6.1, ("Qwen2.5-VL-7B", "crossfit"): 5.0,
       ("Qwen2.5-VL-32B", "crossfit"): 2.9}
for (m, k), v in exp.items():
    got = round(get(m, "strict", "norm", True)[k], 1)
    gate[f"{m} {k}"] = {"published": v, "got": got, "ok": got == v}
got = get("Qwen2.5-VL-32B", "strict", "strict", True)
gate["32B strict-EM"] = {"published": "21.3 [17.1,25.6]",
                         "got": c.fmt(got["naive"], got["naive_ci"]),
                         "ok": round(got["naive"], 1) == 21.3}
for m, p in (("Qwen2.5-VL-7B", 0.005), ("Qwen2.5-VL-32B", 0.14)):
    g = get(m, "strict", "norm", True)["perm_p"]
    gate[f"{m} perm p"] = {"published": p, "got": round(g, 4), "ok": abs(g - p) < 0.01}
for m, v in (("Qwen2.5-VL-7B", 21.7),):
    pass
print(json.dumps(gate, indent=1))
json.dump({"gate": gate, "rows": rows}, open(os.path.join(c.HERE, "sens_grid.json"), "w"), indent=1)
