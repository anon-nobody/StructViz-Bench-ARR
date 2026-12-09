#!/usr/bin/env python3
"""Follow-up checks on the stored certificates, from out/pairs.jsonl.

1. Agreement between the hand audit's binary label (A vs V/D; C reported separately) and the
   twin certificate, per suite x modality, non-strict and strict labels.
2. Every V/D pair that is certified under BOTH labelings, classified by a direct check (not by
   edit family):
     clip   v1 tabular text_only and the queried column's header ends right of the 1024-px
            canvas (DejaVuSansMono 12 pt, x0 = 24 px; v1 renderer facts)
     lines  v1 graph text_only, witness edits an edge only listed beyond the last fully visible
            line (41 lines; answerability.G_TEXT_VISIBLE_EDGES was 43 before the correction)
     isol   v1 graph text_only, witness adds an isolated node (edge lists never show it)
     limit  an appended row/point at a silent truncation limit certifies it
     prec   otherwise: a value change below the displayed precision, or an exact tie
   clip / lines / isol are renderer facts; limit / prec depend on the twin definition.
3. Search budget per pair (edits tried, invariant edits), so the lower bound is interpretable.

    python scripts/twins/report_extras.py
Writes out/report_extras.json and prints markdown.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin_core as tc  # noqa: E402

from PIL import ImageFont  # noqa: E402

OUT = os.path.join(HERE, "out")
APPEND = {"row_dup_first", "row_dup_last", "row_append_mean", "append_repeat",
          "append_extrapolate"}
CW = ImageFont.truetype("DejaVuSansMono.ttf", 12).getlength("x")


def value_col(q):
    cols = re.findall(r"'([^']*)'", q)
    return cols[1] if "deviates" in q or re.search(r"Which '.*' has the", q) else cols[0]


def classify(r, b):
    fams = set(r["families_certifying"]) or {f.rsplit("x", 1)[0] for f in
                                              r["witness"]["family"].split("+")}
    if r["modality"] == "graph":
        return "isol" if "node_add_isolated" in fams else "lines"
    if r["modality"] == "tabular" and r["suite"] == "v1" and r["format"] == "text_only":
        df = tc.to_payload("tabular", tc.raw_object(b)).head(14)
        head = df.map(lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)) \
            .to_string(index=False).splitlines()[0]
        col = value_col(b["question"])
        if col in head and 24 + (head.find(col) + len(col)) * CW > 1024:
            return "clip"
    if fams & (APPEND | {"node_add_isolated"}):
        return "limit"
    return "prec"


def main():
    pairs = [json.loads(line) for line in open(os.path.join(OUT, "pairs.jsonl"))]
    bench = {r["question_id"]: r for r in tc.load_bench_rows()}
    res = {"definition": __doc__}
    # 1. agreement
    agr = {}
    for lab in ("audit", "audit_strict"):
        t = defaultdict(Counter)
        for p in pairs:
            binary = {"A": "A", "V": "VD", "D": "VD", "C": "C"}[p[lab]]
            for k in ((p["suite"], p["modality"]), (p["suite"], "ALL")):
                t[k][(binary, p["certified_absent"])] += 1
        agr[lab] = {"|".join(k): {f"{a}|{'cert' if c else 'uncert'}": n
                                  for (a, c), n in sorted(v.items())} for k, v in sorted(t.items())}
    res["agreement"] = agr
    # 2. mechanisms
    mech = Counter()
    lists = defaultdict(list)
    for p in pairs:
        if p["certified_absent"] and p["audit"] in "VD" and p["audit_strict"] in "VD":
            m = classify(p, bench[p["question_id"]])
            mech[(p["suite"], p["modality"], p["format"], m)] += 1
            if m in ("clip", "lines", "isol"):
                lists[m].append({"question_id": p["question_id"], "suite": p["suite"],
                                 "format": p["format"], "audit": p["audit"],
                                 "question": bench[p["question_id"]]["question"],
                                 "key": p["key"], "witness": p["witness"]["desc"],
                                 "twin_answer": p["witness"]["new_answer"]})
    res["VD_mechanisms_direct"] = {"|".join(k): v for k, v in sorted(mech.items())}
    res["renderer_fact_counterexamples"] = dict(lists)
    # 3. budget
    bud = defaultdict(lambda: {"tried": [], "inv": [], "ach": []})
    for p in pairs:
        b_ = bud[(p["suite"], p["modality"])]
        b_["tried"].append(p["n_edits_tried"])
        b_["inv"].append(p["n_invariant_edits"])
        b_["ach"].append(p["n_answer_changing_edits"])
    res["budget"] = {"|".join(k): {f: {"median": statistics.median(v[f]), "min": min(v[f]),
                                       "max": max(v[f])} for f in v} for k, v in sorted(bud.items())}
    with open(os.path.join(OUT, "report_extras.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    tot = Counter()
    for k, v in mech.items():
        tot[k[3]] += v
    print("mechanism totals", dict(tot))
    for k, v in sorted(mech.items()):
        print(k, v)
    for m, lst in lists.items():
        print(m, len(lst), Counter(x["question"][:40] for x in lst).most_common(4))
    for k, v in res["agreement"]["audit"].items():
        print(k, v)
    for k, v in res["budget"].items():
        print(k, v)


if __name__ == "__main__":
    main()
