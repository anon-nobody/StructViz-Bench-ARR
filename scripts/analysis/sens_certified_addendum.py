#!/usr/bin/env python3
"""Why the 34 tabular certified pairs are outside the 635 set, whether they are
in the non-strict 803 set, and the three-format series gap without the certified questions."""
import json
import os
from collections import Counter

import sens_common as c

meta, q2d, nc, strict, loose = c.base()
pairs = [json.loads(x) for x in open(os.path.join(c.ROOT, "scripts/twins/out/pairs.jsonl")) if x.strip()]
cert = [p for p in pairs if p["suite"] == "v2" and p["certified_absent"]
        and strict[p["question_id"]].get(p["format"], p["audit_strict"]) in ("V", "D")]
EM = c.load_em("norm")
out = {}
why = Counter()
tq = {p["question_id"] for p in cert if p["modality"] == "tabular"}
for q in tq:
    t = (meta[q]["modality"], meta[q]["task"])
    if t in nc:
        why["near-constant cell"] += 1
    elif any(strict[q][f] not in "VD" for f in c.TAB):
        why["some format not answerable (strict): " + ",".join(
            f for f in c.TAB if strict[q][f] not in "VD")] += 1
    else:
        why["in set?"] += 1
out["tabular_certified_questions"] = len(tq)
out["why_outside_635"] = dict(why)
m0 = c.FULL[0]
s803 = set(c.qset(EM[m0], meta, nc, loose))
out["tabular_certified_questions_in_803"] = len(tq & s803)
out["tabular_certified_pairs_in_803"] = sum(p["question_id"] in s803 for p in cert if p["modality"] == "tabular")
res = {}
for m in c.FULL:
    qs = c.qset(EM[m], meta, nc, loose)
    keep = [q for q in qs if q not in tq]
    a, b = c.summary(EM[m], qs, c.TAB, q2d), c.summary(EM[m], keep, c.TAB, q2d)
    res[m] = {"nonstrict_all": a, "nonstrict_removed": b, "n_removed": len(qs) - len(keep)}
    print(m, "803:", c.fmt(a["naive"], a["naive_ci"]), "->", len(keep), c.fmt(b["naive"], b["naive_ci"]),
          "cf", c.fmt(b["crossfit"], b["crossfit_ci"]))
    f3 = ["line_plot", "heatmap", "text_only"]
    smp = c.st.v2_samples(EM[m], meta, nc, strict)
    qs3 = c.v2a.complete(EM[m], smp["timeseries"]["all_exclNC"], f3)
    sq = {p["question_id"] for p in cert if p["modality"] == "timeseries"}
    keep3 = [q for q in qs3 if q not in sq]
    a3, b3 = c.summary(EM[m], qs3, f3, q2d), c.summary(EM[m], keep3, f3, q2d)
    res[m]["series3"] = {"n": len(qs3), "n_removed": len(qs3) - len(keep3),
                         "all": a3, "removed": b3}
    print("   series3:", len(qs3), c.fmt(a3["naive"], a3["naive_ci"]), "->", len(keep3),
          c.fmt(b3["naive"], b3["naive_ci"]), b3["best"], b3["worst"])
out["models"] = res
print({k: v for k, v in out.items() if k != "models"})
json.dump(out, open(os.path.join(c.HERE, "sens_certified_addendum.json"), "w"), indent=1)
