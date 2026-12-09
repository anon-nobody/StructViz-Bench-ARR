#!/usr/bin/env python3
"""Supplementary GLOBAL edit families (added after the first look at the sample: single-cell /
single-point edits cannot reach the invariances of normalising renderers such as GAF, the
recurrence plot or auto-scaled colour maps, which are global).

  tabular     per numeric column c: col_shift (+1 ulp, +range(c)), col_scale (x1.05, x0.5, x2),
              col_neg (x-1); all rounded to the column's stored precision, ints stay ints
  timeseries  ser_shift (+1 ulp, +1, +range), ser_scale (x1.001, x1.05, x2), ser_affine
              (x2 + range), ser_neg (x-1), ser_reverse (time reversal)
Edit ids start at 100000 so they never collide with the single edits of edits.py.
Outputs mirror run_twins.py under out/global/{edits,answers,renders}.

    python scripts/twins/global_edits.py --procs 32
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin_core as tc  # noqa: E402

import numpy as np  # noqa: E402

import edits as ed  # noqa: E402
import run_twins as rt  # noqa: E402
import solvers as sv  # noqa: E402

GOUT = os.path.join(rt.OUT, "global")
BASE = 100000


def _round(x: float, dec: int, as_int: bool) -> Any:
    return int(round(x)) if as_int else round(float(x), dec)


def global_edits(mod: str, raw: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def add(fam, desc, op):
        out.append({"eid": BASE + len(out), "family": fam, "desc": desc, "op": op})

    if mod == "tabular":
        rows, cols = raw["rows"], raw["columns"]
        for c in cols:
            vals = [r.get(c) for r in rows]
            if not vals or not all(ed.is_num(v) for v in vals):
                continue
            as_int = all(isinstance(v, int) for v in vals)
            dec = max(ed.decimals(v) for v in vals)
            ulp = 1 if as_int else 10.0 ** (-dec)
            rng_ = max(vals) - min(vals) or ulp
            for fam, f in (("col_shift", lambda v: v + ulp), ("col_shift", lambda v: v + rng_),
                           ("col_scale", lambda v: v * 1.05), ("col_scale", lambda v: v * 0.5),
                           ("col_scale", lambda v: v * 2), ("col_neg", lambda v: -v)):
                new = [_round(f(v), dec, as_int) for v in vals]
                if new != vals:
                    add(fam, f"column {c!r}: {fam} ({vals[0]!r}->{new[0]!r}, ...)",
                        ["setcol", c, new])
    elif mod == "timeseries":
        vals = [float(v) for v in raw]
        dec = max(ed.decimals(v) for v in vals)
        ulp = 10.0 ** (-dec)
        rng_ = max(vals) - min(vals) or ulp
        for fam, f in (("ser_shift", lambda v: v + ulp), ("ser_shift", lambda v: v + 1.0),
                       ("ser_shift", lambda v: v + rng_), ("ser_scale", lambda v: v * 1.001),
                       ("ser_scale", lambda v: v * 1.05), ("ser_scale", lambda v: v * 2),
                       ("ser_affine", lambda v: 2 * v + rng_), ("ser_neg", lambda v: -v)):
            new = [round(f(v), dec) for v in vals]
            add(fam, f"series: {fam} ({vals[0]!r}->{new[0]!r}, ...)", ["setall", new])
        add("ser_reverse", "series: time reversal", ["setall", vals[::-1]])
    return out


def apply_global(mod: str, raw: Any, op: list[Any]) -> Any:
    if op[0] == "setcol":
        rows = [dict(r) for r in raw["rows"]]
        for r, v in zip(rows, op[2]):
            r[op[1]] = v
        return {"rows": rows, "columns": list(raw["columns"])}
    if op[0] == "setall":
        return list(op[1])
    return ed.apply_edit(mod, raw, op)


def job(args: tuple[str, str, str]) -> str:
    d, suite, f = args
    p = os.path.join(GOUT, "renders", suite, f, rt.safe(d) + ".json")
    if os.path.exists(p):
        return d
    o = rt._G["objs"][d]
    m = o["modality"]
    E = rt.jload(os.path.join(GOUT, "edits", rt.safe(d) + ".json"))
    base = np.asarray(tc.render_one(m, o["data"], suite, f))
    base_s = tc.downscale(base)
    rec = []
    t0 = time.time()
    for e in E:
        img = np.asarray(tc.render_one(m, apply_global(m, o["data"], e["op"]), suite, f))
        if img.shape == base.shape and np.array_equal(img, base):
            rec.append([e["eid"], 1, 0, 0, 0, 0, 1])
            continue
        n, mx = tc.pixel_diff(base, img)
        n4, mx4 = tc.pixel_diff(base_s, tc.downscale(img))
        rec.append([e["eid"], 0, n, mx, n4, mx4, int(img.shape == base.shape)])
    rt.jdump(p, {"data_id": d, "suite": suite, "format": f, "records": rec,
                 "seconds": time.time() - t0})
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()
    rt._init_globals()
    objs = rt._G["objs"]
    for d, o in objs.items():
        if o["modality"] == "graph":
            continue
        pe = os.path.join(GOUT, "edits", rt.safe(d) + ".json")
        pa = os.path.join(GOUT, "answers", rt.safe(d) + ".json")
        if not os.path.exists(pe):
            rt.jdump(pe, global_edits(o["modality"], o["data"]))
        if not os.path.exists(pa):
            E = rt.jload(pe)
            rows = [r for r in rt._G["bench_by_obj"][d]
                    if rt._G["qinfo"][r["question_id"]]["solver_included"]]
            changed = {r["question_id"]: {} for r in rows}
            n_none: dict[str, int] = {}
            for e in E:
                new = sv.answers_for_object(rows, o["modality"],
                                            apply_global(o["modality"], o["data"], e["op"]))
                for r in rows:
                    x = new[r["question_id"]]
                    if x is None:
                        n_none[r["question_id"]] = n_none.get(r["question_id"], 0) + 1
                    elif sv.changed(x, r["answer"]):
                        changed[r["question_id"]][str(e["eid"])] = str(x)
            rt.jdump(pa, {"changed": changed, "n_none": n_none, "n_edits": len(E)})
    jobs = [j for j in rt.all_jobs(False) if objs[j[0]]["modality"] != "graph"]
    jobs = [(d, s, f) for d, s, f in jobs]
    import multiprocessing as mp
    t0 = time.time()
    with mp.Pool(a.procs, initializer=rt._init_globals, maxtasksperchild=50) as pool:
        for k, _ in enumerate(pool.imap_unordered(job, jobs)):
            if (k + 1) % 200 == 0 or k + 1 == len(jobs):
                print(f"[global] {k + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
