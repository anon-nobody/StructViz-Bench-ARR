#!/usr/bin/env python3
"""Solver validation: per-template reproduction rate of the solvers on the ORIGINAL data.

A question is reproduced when canonical_em(solver answer, None, stored key) == 1. Templates
below 99% (or metadata-driven) are excluded from the certificate search.

    python scripts/twins/validate_solvers.py
Writes out/solver_validation.json.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import solvers as sv  # noqa: E402
import twin_core as tc  # noqa: E402
import scoring as sc  # noqa: E402

THRESH = 0.99


def main() -> None:
    bench = tc.load_bench_rows()
    by_obj = defaultdict(list)
    for r in bench:
        by_obj[r["data_id"]].append(r)
    objs = tc.objects(bench)
    stats = defaultdict(lambda: {"n": 0, "ok": 0, "none": 0, "fails": []})
    per_q = {}
    for d, rows in by_obj.items():
        o = objs[d]
        ans = sv.answers_for_object(rows, o["modality"], o["data"])
        for r in rows:
            k = sv.template_key(r)
            s = stats[k]
            s["n"] += 1
            a = ans[r["question_id"]]
            ok = a is not None and sc.canonical_em(str(a), None, r["answer"]) == 1
            per_q[r["question_id"]] = ok
            if a is None:
                s["none"] += 1
            if ok:
                s["ok"] += 1
            elif len(s["fails"]) < 5:
                s["fails"].append({"qid": r["question_id"], "q": r["question"],
                                   "key": r["answer"], "solver": a})
    out = {"threshold": THRESH, "templates": {}, "excluded": {}, "per_question_ok": per_q}
    for k in sorted(stats):
        s = stats[k]
        rate = s["ok"] / s["n"]
        mod, task, _ = k.split("|", 2)
        reason = None
        if (mod, task) in sv.METADATA_TASKS:
            reason = "metadata-driven: " + sv.METADATA_TASKS[(mod, task)]
        elif rate < THRESH:
            reason = f"reproduction {100 * rate:.1f}% < 99%"
        out["templates"][k] = {"n": s["n"], "reproduced": s["ok"], "rate": rate,
                               "solver_none": s["none"], "included": reason is None,
                               "example_failures": s["fails"]}
        if reason:
            out["excluded"][k] = reason
        print(f"{'OK ' if reason is None else 'EXC'} {100 * rate:6.1f}% n={s['n']:4d}  {k[:110]}"
              + (f"   <- {reason}" if reason else ""))
        for f in s["fails"][:2] if reason or s["ok"] < s["n"] else []:
            print("        fail:", f)
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    with open(os.path.join(HERE, "out", "solver_validation.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    inc = [k for k, v in out["templates"].items() if v["included"]]
    nq = sum(out["templates"][k]["n"] for k in inc)
    print(f"included templates {len(inc)}/{len(out['templates'])}, questions {nq}/{len(bench)}")


if __name__ == "__main__":
    main()
