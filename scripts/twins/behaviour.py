#!/usr/bin/env python3
"""Behavioural bite of the twin certificate (added AFTER the certificates were fixed;
certificates were computed without any model output).

Joins existing per-item predictions (read-only) to certificate status:
  default suite (v1)   review_common.MODELS7 files, scored with canonical_rescore.canon_v1
  expressive suite (v2) v2_multimodel.MODELS v2 files (dedupe = last non-error row), scored
                        with canonical_rescore.canon_raw (= scoring.row_score)
Groups per (suite, modality): certified A, uncertified A, V/D (uncertified), V/D certified.
Baseline: review_common.cv_prior_per_question (2-fold-over-objects majority answer per
(modality, task), 20 seeds) for the same pairs. Pooled over models (every (model, pair) row
counts once) and per model. A within-cell contrast compares certified vs uncertified A inside
(suite, format, template) cells that contain both, so format/template mix cannot drive it.
Cluster bootstrap over data_id (B=2000, random.Random(0)) for pooled differences.

    python scripts/twins/behaviour.py
Writes out/behaviour.json.
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin_core as tc  # noqa: E402,F401

import canonical_rescore as cr  # noqa: E402
import review_common as rc  # noqa: E402
import scoring as sc  # noqa: E402
import v2_analysis as v2a  # noqa: E402
import v2_multimodel as mm  # noqa: E402

OUT = os.path.join(HERE, "out")
B = 2000


def group(p):
    if p["audit"] == "A":
        return "A_cert" if p["certified_absent"] else "A_uncert"
    if p["audit"] in ("V", "D"):
        return "VD_cert" if p["certified_absent"] else "VD_uncert"
    return "C"


def load_scores():
    """{(suite, model): {(qid, fmt): 0/1}}"""
    S = {}
    for name in rc.MODELS7:
        rows = rc.load_v1(name)
        S[("v1", name)] = {k: float(cr.canon_v1(r)) for k, r in rows.items()}
    for spec in mm.MODELS:
        rows = v2a.read_jsonl(os.path.join(tc.ROOT, spec["v2"]))
        good, _ = v2a.dedupe(rows)
        S[("v2", spec["name"])] = {k: float(sc.row_score(r, "raw_response"))
                                   for k, r in good.items()}
    return S


def boot_diff(a_rows, b_rows):
    """a_rows/b_rows: [(data_id, value)]; mean(a)-mean(b), percentile CI over data_id."""
    ga, gb = defaultdict(list), defaultdict(list)
    for d, v in a_rows:
        ga[d].append(v)
    for d, v in b_rows:
        gb[d].append(v)
    objs = sorted(set(ga) | set(gb))
    rng = random.Random(0)

    def est(sample):
        sa = [v for o in sample for v in ga.get(o, [])]
        sb = [v for o in sample for v in gb.get(o, [])]
        if not sa or not sb:
            return None
        return 100 * (sum(sa) / len(sa) - sum(sb) / len(sb))

    e = est(objs)
    bs = sorted(x for x in (est([objs[rng.randrange(len(objs))] for _ in objs])
                            for _ in range(B)) if x is not None)
    if e is None or not bs:
        return None
    return {"est": e, "lo": bs[int(0.025 * len(bs))], "hi": bs[int(0.975 * len(bs)) - 1],
            "n_obj": len(objs)}


def main():
    pairs = [json.loads(line) for line in open(os.path.join(OUT, "pairs.jsonl"))]
    meta = rc.load_bench()
    prior = rc.cv_prior_per_question(meta)
    S = load_scores()
    res = {"definition": __doc__, "models": {}, "pooled": {}, "within_cell": {}}
    for (suite, model), sc_ in S.items():
        res["models"].setdefault(suite, []).append(model)
    # pooled + per model
    acc = defaultdict(lambda: {"acc": [], "prior": [], "rows_acc": [], "rows_prior": []})
    for p in pairs:
        g = group(p)
        for (suite, model), scores in S.items():
            if suite != p["suite"]:
                continue
            v = scores.get((p["question_id"], p["format"]))
            if v is None:
                continue
            for key in ((suite, p["modality"], g, "ALL"), (suite, p["modality"], g, model),
                        (suite, "ALL", g, "ALL")):
                a = acc[key]
                a["acc"].append(v)
                a["prior"].append(prior[p["question_id"]])
                a["rows_acc"].append((p["data_id"], v))
                a["rows_prior"].append((p["data_id"], prior[p["question_id"]]))
    for k, a in sorted(acc.items()):
        n = len(a["acc"])
        res["pooled"]["|".join(k)] = {"n_rows": n, "acc": 100 * sum(a["acc"]) / n,
                                      "prior": 100 * sum(a["prior"]) / n}
    # differences (pooled over models): acc - prior per group, and A_cert vs A_uncert
    res["diffs"] = {}
    for suite in ("v1", "v2"):
        for mod in ("tabular", "timeseries", "graph", "ALL"):
            for g in ("A_cert", "A_uncert", "VD_uncert", "VD_cert"):
                a = acc.get((suite, mod, g, "ALL"))
                if not a:
                    continue
                res["diffs"][f"{suite}|{mod}|{g}|acc_minus_prior"] = boot_diff(
                    a["rows_acc"], a["rows_prior"])
            ca, ua = acc.get((suite, mod, "A_cert", "ALL")), acc.get((suite, mod, "A_uncert", "ALL"))
            if ca and ua:
                res["diffs"][f"{suite}|{mod}|A_cert_minus_A_uncert|acc"] = boot_diff(
                    ca["rows_acc"], ua["rows_acc"])
                res["diffs"][f"{suite}|{mod}|A_cert_minus_A_uncert|prior"] = boot_diff(
                    ca["rows_prior"], ua["rows_prior"])
    # within-cell contrast (suite, format, template): pooled over models
    cell = defaultdict(lambda: {"A_cert": [], "A_uncert": []})
    for p in pairs:
        g = group(p)
        if g not in ("A_cert", "A_uncert"):
            continue
        for (suite, model), scores in S.items():
            if suite != p["suite"]:
                continue
            v = scores.get((p["question_id"], p["format"]))
            if v is not None:
                cell[(p["suite"], p["modality"], p["format"], p["template"])][g].append(
                    (v, prior[p["question_id"]]))
    wc = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0])
    for (suite, mod, f, t), d in cell.items():
        if not d["A_cert"] or not d["A_uncert"]:
            continue
        w = min(len(d["A_cert"]), len(d["A_uncert"]))
        ca = sum(x for x, _ in d["A_cert"]) / len(d["A_cert"])
        ua = sum(x for x, _ in d["A_uncert"]) / len(d["A_uncert"])
        cp = sum(y for _, y in d["A_cert"]) / len(d["A_cert"])
        up = sum(y for _, y in d["A_uncert"]) / len(d["A_uncert"])
        for key in ((suite, mod), (suite, "ALL")):
            z = wc[key]
            z[0] += w * ca
            z[1] += w * ua
            z[2] += w * cp
            z[3] += w * up
            z[4] += w
    res["within_cell"] = {"|".join(k): {"weight": z[4], "acc_A_cert": 100 * z[0] / z[4],
                                        "acc_A_uncert": 100 * z[1] / z[4],
                                        "prior_A_cert": 100 * z[2] / z[4],
                                        "prior_A_uncert": 100 * z[3] / z[4]}
                          for k, z in sorted(wc.items()) if z[4]}
    with open(os.path.join(OUT, "behaviour.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    for k, v in res["pooled"].items():
        if k.endswith("|ALL"):
            print(k, v)
    for k, v in res["diffs"].items():
        if v:
            print(k, {kk: round(vv, 1) for kk, vv in v.items()})
    for k, v in res["within_cell"].items():
        print("within", k, {kk: round(vv, 1) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
