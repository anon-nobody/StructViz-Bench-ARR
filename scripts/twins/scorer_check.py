#!/usr/bin/env python3
"""Scorer check: is "answer-changing" decided by the benchmark scorer or by raw inequality?

The certificate search (run_twins.py / solvers.changed) already uses the scorer:
    changed(new, key) = canonical_em(new, None, key) == 0 and canonical_em(key, None, new) == 0
(scripts/analysis/scoring.py; canonical_rescore.canon_raw is sc.row_score, the same function).
This script recomputes the twin's answer for every IMAGE-INVARIANT edit and recounts the
certified pairs under three criteria:
    raw       str(new).strip() != str(key).strip()
    scorer    the definition above (headline)
    tolerant  scorer AND not review_common.numeric_near(new, key, rel=0.05) for numeric keys
              (a lenient 5% / rounding-equivalent tolerance; NOT the benchmark's rule, which
              has no numeric tolerance) -- a sensitivity check for one-unit / rounding twins.
Composition witnesses (scorer-certified) are re-checked under each criterion.

    python scripts/twins/scorer_check.py --procs 32
Writes out/scorer_check.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin_core as tc  # noqa: E402,F401

import global_edits as gl  # noqa: E402
import review_common as rc  # noqa: E402
import run_twins as rt  # noqa: E402
import scoring as sc  # noqa: E402
import solvers as sv  # noqa: E402

OUT = rt.OUT
GOUT = os.path.join(OUT, "global")


def crit(new, key):
    if new is None:
        return (False, False, False)
    n, k = str(new).strip(), str(key).strip()
    raw = n != k
    scorer = sv.changed(new, key)
    tol = scorer and not (sc.is_numeric_key(k) and rc.numeric_near(n, k))
    return (raw, scorer, tol)


def obj_job(d):
    o = rt._G["objs"][d]
    m = o["modality"]
    E = {e["eid"]: e for e in rt.jload(os.path.join(OUT, "edits", rt.safe(d) + ".json"))}
    ge = os.path.join(GOUT, "edits", rt.safe(d) + ".json")
    if os.path.exists(ge):
        E.update({e["eid"]: e for e in rt.jload(ge)})
    rows = [r for r in rt._G["bench_by_obj"][d] if rt._G["qinfo"][r["question_id"]]["solver_included"]]
    jobs = {}
    for s in tc.SUITES:
        for f in tc.formats(m, s):
            rp = rt.render_path(d, s, f, rt._G["alias"])
            rec = {r[0]: r for r in rt.jload(rp)["records"]}
            gp = os.path.join(GOUT, "renders", rt.jload(rp)["suite"], f, rt.safe(d) + ".json")
            if os.path.exists(gp):
                rec.update({r[0]: r for r in rt.jload(gp)["records"]})
            jobs[(s, f)] = {e for e, r in rec.items() if r[1] == 1
                            and E[e]["family"] != "subprec"}
    need = set().union(*jobs.values()) if jobs else set()
    flags = {}  # eid -> {qid: (raw, scorer, tol)}
    for e in need:
        new = sv.answers_for_object(rows, m, gl.apply_global(m, o["data"], E[e]["op"]))
        flags[e] = {r["question_id"]: crit(new[r["question_id"]], r["answer"]) for r in rows}
    out = []
    for (s, f), inv in jobs.items():
        cp = os.path.join(OUT, "compose2", s, f, rt.safe(d) + ".json")
        C = rt.jload(cp) if os.path.exists(cp) else {"per_q": {}}
        for r in rows:
            q = r["question_id"]
            c = [any(flags[e][q][i] for e in inv) for i in range(3)]
            w = C["per_q"].get(q, {}).get("witness")
            if w and not c[1]:
                raw2 = o["data"]
                for e in w["eids"]:
                    raw2 = gl.apply_global(m, raw2, E[e]["op"])
                new = sv.answers_for_object([r], m, raw2)[q]
                cc = crit(new, r["answer"])
                c = [a or b for a, b in zip(c, cc)]
            out.append([q, s, f] + [int(x) for x in c])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()
    rt._init_globals()
    ids = sorted(rt._G["objs"])
    res = []
    with Pool(a.procs, initializer=rt._init_globals) as pool:
        for part in pool.imap_unordered(obj_job, ids):
            res.extend(part)
    pairs = {(r["question_id"], r["format"], r["suite"]): r
             for r in map(json.loads, open(os.path.join(OUT, "pairs.jsonl")))}
    agg = defaultdict(lambda: [0, 0, 0, 0])
    mismatch = 0
    flips = Counter()
    for q, s, f, raw, scr, tol in res:
        p = pairs[(q, f, s)]
        mismatch += scr != int(p["certified_absent"])
        k = "|".join((s, p["modality"], p["audit"]))
        agg[k][0] += 1
        agg[k][1] += raw
        agg[k][2] += scr
        agg[k][3] += tol
        if scr and not tol:
            flips[(s, p["modality"], p["audit"], p["task"])] += 1
    out = {"definition": __doc__, "n_pairs": len(res),
           "scorer_vs_pairs_jsonl_mismatches": mismatch,
           "by_suite_modality_class": {k: {"n": v[0], "raw": v[1], "scorer": v[2],
                                           "tolerant": v[3]} for k, v in sorted(agg.items())},
           "scorer_certified_lost_under_tolerance": {"|".join(k): v for k, v in
                                                     sorted(flips.items())}}
    rt.jdump(os.path.join(OUT, "scorer_check.json"), out)
    print("pairs", len(res), "mismatch vs pairs.jsonl", mismatch)
    for k, v in out["by_suite_modality_class"].items():
        print(k, v)


if __name__ == "__main__":
    main()
