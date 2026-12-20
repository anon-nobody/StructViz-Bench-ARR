#!/usr/bin/env python3
"""(a) Expressive pairs that hold a twin certificate but are answerable under the current
strict labels (72 in tab_twin_agreement_current): how many fall in the residual question sets,
and the residual gaps with the affected questions removed. (b) Default-suite gap decomposition
(Table tab:r3decomp) per modality, every column with its object-cluster CI, read from the
stored output of review_acl_r3_stats.py (s2_decomposition). Aggregates only."""
import json
import os
from collections import Counter

import sens_common as c

meta, q2d, nc, strict, loose = c.base()
pairs = [json.loads(x) for x in open(os.path.join(c.ROOT, "scripts/twins/out/pairs.jsonl")) if x.strip()]
cert = [p for p in pairs if p["suite"] == "v2" and p["certified_absent"]
        and strict[p["question_id"]].get(p["format"], p["audit_strict"]) in ("V", "D")]
out = {"a": {"n_certified_answerable_strict": len(cert),
             "by_modality_format": dict(Counter(f"{p['modality']}|{p['format']}" for p in cert)),
             "by_task": dict(Counter(f"{p['modality']}|{p['task']}" for p in cert)),
             "sub_precision_only": sum(bool(p.get("certified_subprec_only")) for p in cert)},
       }
bad_q = {p["question_id"] for p in cert}
EM = c.load_em("norm")
res = {}
for m in c.MODELS:
    rec = {}
    for md in ("tabular", "graph"):
        fm = c.rc.FORMATS[md]
        qs = c.qset(EM[m], meta, nc, strict, md)
        keep = [q for q in qs if q not in bad_q]
        hit_pairs = sum(1 for p in cert if p["question_id"] in set(qs))
        a, b = c.summary(EM[m], qs, fm, q2d), c.summary(EM[m], keep, fm, q2d)
        rec[md] = {"n_q": len(qs), "n_removed_q": len(qs) - len(keep),
                   "certified_pairs_in_set": hit_pairs, "all": a, "removed": b}
        print(f"{m:26s} {md:7s} n={len(qs)} removed={len(qs)-len(keep)} (pairs {hit_pairs}) "
              f"{c.fmt(a['naive'], a['naive_ci'])} cf {c.fmt(a['crossfit'], a['crossfit_ci'])} -> "
              f"{c.fmt(b['naive'], b['naive_ci'])} cf {c.fmt(b['crossfit'], b['crossfit_ci'])}",
              flush=True)
    res[m] = rec
out["a"]["models"] = res

s2 = json.load(open(os.path.join(c.SA, "review_acl_r3_stats.json")))["s2_decomposition"]
dec = {}
for m, rec in s2["models"].items():
    dec[m] = {}
    for md in c.rc.MODS + ["pooled"]:
        r = rec[md]
        sh = r if md == "pooled" else r["shares"]
        dec[m][md] = {"gap": None if md == "pooled" else r["gap"],
                      "best": None if md == "pooled" else r["best"],
                      "worst": None if md == "pooled" else r["worst"],
                      "shares": {g: {"est": sh[g]["est"], "ci": [sh[g]["lo"], sh[g]["hi"]],
                                     "n_obj": sh[g]["n_obj"], "n_q": sh[g].get("n_q")}
                                 for g in c.st.GROUPS}}
out["b"] = dec
print(out["a"]["n_certified_answerable_strict"], out["a"]["by_modality_format"], out["a"]["by_task"])
json.dump(out, open(os.path.join(c.HERE, "sens_certified.json"), "w"), indent=1)
