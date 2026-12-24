#!/usr/bin/env python3
"""Task composition of the residual question sets and per-task format accuracy (post hoc).

For the 635 tabular and 508 graph questions (strict labels, models run on all pairs) and the
185/508 sets of the subset models: questions and objects per task, share of value-extraction
questions (all of which ask about row 0), and per-format accuracy per task under the normalised
scorer for the three models run on all pairs. Aggregates only; writes sens_composition.json."""
import json
import os
from collections import Counter, defaultdict

import sens_common as c

meta, q2d, nc, strict, loose = c.base()
EM = c.load_em("norm")
out = {}
for md in ("tabular", "graph"):
    fm = c.rc.FORMATS[md]
    sets = {"all_pairs": c.qset(EM[c.FULL[0]], meta, nc, strict, md)}
    for m in c.FULL[1:]:
        assert c.qset(EM[m], meta, nc, strict, md) == sets["all_pairs"]
    sub = [m for m in c.MODELS if c.SPEC[m]["subset"]]
    sets["subset"] = c.qset(EM[sub[0]], meta, nc, strict, md)
    rec = {}
    for lab, qs in sets.items():
        by = defaultdict(list)
        for q in qs:
            by[meta[q]["task"]].append(q)
        rec[lab] = {"n_q": len(qs), "n_obj": len({q2d[q] for q in qs}),
                    "tasks": {t: {"n_q": len(v), "n_obj": len({q2d[q] for q in v}),
                                  "share": 100 * len(v) / len(qs)} for t, v in sorted(by.items())}}
        if md == "tabular":
            ve = by.get("value_extraction", [])
            rec[lab]["value_extraction_share"] = 100 * len(ve) / len(qs)
            rec[lab]["value_extraction_row0"] = sum("in row 0" in meta[q]["question"] for q in ve)
            rec[lab]["answer_numeric_share"] = 100 * sum(
                c.rc.to_float(c.rc.norm(meta[q]["answer"])) is not None for q in qs) / len(qs)
        if lab == "all_pairs":
            pt = {}
            for m in c.FULL:
                pt[m] = {}
                for t, v in sorted(by.items()):
                    acc = {f: 100 * sum(EM[m][q][f] for q in v) / len(v) for f in fm}
                    pt[m][t] = {"n_q": len(v), "per_format": acc,
                                "range": max(acc.values()) - min(acc.values()),
                                "best": max(acc, key=acc.get), "worst": min(acc, key=acc.get)}
                    print(f"{md:7s} {m:16s} {t:20s} n={len(v):3d} "
                          + " ".join(f"{f[:5]}={a:5.1f}" for f, a in acc.items())
                          + f" range={pt[m][t]['range']:.1f}", flush=True)
            rec["per_task_accuracy"] = pt
        print(md, lab, len(qs), {t: x["n_q"] for t, x in rec[lab]["tasks"].items()})
    out[md] = rec
json.dump(out, open(os.path.join(c.HERE, "sens_composition.json"), "w"), indent=1)
