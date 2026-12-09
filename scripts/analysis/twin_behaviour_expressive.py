#!/usr/bin/env python3
"""Accuracy minus prior by twin-certificate group on the expressive suite, pooled over the ten
expressive-suite models of the main results table.

    python scripts/analysis/twin_behaviour_expressive.py

Same join as scripts/twins/behaviour.py (per-pair certificate from
scripts/twins/out/pairs.jsonl, labels before the 2026-12-09 rule corrections; score =
scoring.row_score on the last non-error row; prior = review_common.cv_prior_per_question; pooled
over (model, pair) rows; object-cluster bootstrap over data_id, B=2000, random.Random(0)), but
with the model list of Table v2: v2_multimodel.MODELS without the one-tile InternVL2.5-8B run,
i.e. including the four models added on 2026-12-09. Models run on the 1,096-question subset
contribute only their subset pairs.

First reproduces the stored seven-entry result (out/behaviour.json) as a check, then writes
scripts/analysis/twin_behaviour_expressive.json (aggregates only).
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import review_common as rc  # noqa: E402
import scoring as sc  # noqa: E402
import v2_analysis as v2a  # noqa: E402
import v2_multimodel as mm  # noqa: E402

SRC = os.path.join(ROOT, "scripts", "twins", "out")
OUT = os.path.join(HERE, "twin_behaviour_expressive.json")
B = 2000
GROUPS = ("VD_cert", "VD_uncert", "A_cert", "A_uncert")
ONE_TILE = "InternVL2.5-8B (1 tile)"


def group(p):
    if p["audit"] == "A":
        return "A_cert" if p["certified_absent"] else "A_uncert"
    if p["audit"] in ("V", "D"):
        return "VD_cert" if p["certified_absent"] else "VD_uncert"
    return "C"


def boot_diff(a_rows, b_rows):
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
    return {"est": e, "lo": bs[int(0.025 * len(bs))], "hi": bs[int(0.975 * len(bs)) - 1],
            "n_obj": len(objs)}


def pooled(pairs, prior, scores):
    rows = {g: {"acc": [], "prior": []} for g in GROUPS}
    for p in pairs:
        g = group(p)
        if g == "C":
            continue
        for s in scores.values():
            v = s.get((p["question_id"], p["format"]))
            if v is not None:
                rows[g]["acc"].append((p["data_id"], v))
                rows[g]["prior"].append((p["data_id"], prior[p["question_id"]]))
    out = {}
    for g, r in rows.items():
        d = boot_diff(r["acc"], r["prior"])
        n = len(r["acc"])
        out[g] = {**d, "n_rows": n, "acc": 100 * sum(v for _, v in r["acc"]) / n,
                  "prior": 100 * sum(v for _, v in r["prior"]) / n}
    return out


def require_ett():
    """Stop with a clear message on a release tree whose ETT-derived items are still redacted."""
    with open(os.path.join(ROOT, "benchmark", "realworld_test.jsonl"), encoding="utf-8") as fh:
        if '"ett_redacted": true' in fh.read():
            raise SystemExit("ETT items are redacted; run scripts/data/rebuild_ett.py --restore . "
                             "first (e.g. python scripts/data/rebuild_ett.py --download --restore .)")


def main():
    require_ett()
    pairs = [p for p in (json.loads(ln) for ln in open(os.path.join(SRC, "pairs.jsonl")))
             if p["suite"] == "v2"]
    meta = rc.load_bench()
    prior = rc.cv_prior_per_question(meta)
    S = {}
    for spec in mm.MODELS:
        good, st = v2a.dedupe(v2a.read_jsonl(os.path.join(ROOT, spec["v2"])))
        S[spec["name"]] = {k: float(sc.row_score(r, "raw_response")) for k, r in good.items()}
    old = json.load(open(os.path.join(SRC, "behaviour.json")))
    seven = pooled(pairs, prior, {m: S[m] for m in old["models"]["v2"]})
    for g in GROUPS:  # the stored result must be reproduced before the model list is changed
        ref = old["diffs"][f"v2|ALL|{g}|acc_minus_prior"]
        assert all(abs(seven[g][k] - ref[k]) < 1e-9 for k in ("est", "lo", "hi")), (g, seven[g])
    ten_models = [s["name"] for s in mm.MODELS if s["name"] != ONE_TILE]
    assert len(ten_models) == 10
    ten = pooled(pairs, prior, {m: S[m] for m in ten_models})
    res = {"labels": "audit labels before the 2026-12-09 rule corrections (non-strict)",
           "B": B, "models": ten_models, "groups": ten,
           "previous_seven_entries": {"models": old["models"]["v2"], "groups": seven}}
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    for g in GROUPS:
        a, b = seven[g], ten[g]
        print(f"{g:10s} seven entries {a['est']:+.1f} [{a['lo']:.1f},{a['hi']:.1f}] n={a['n_rows']}"
              f"   ten models {b['est']:+.1f} [{b['lo']:.1f},{b['hi']:.1f}] n={b['n_rows']}")


if __name__ == "__main__":
    main()
