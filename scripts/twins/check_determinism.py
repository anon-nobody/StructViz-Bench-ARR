#!/usr/bin/env python3
"""Twin-certificate search, step 0: is rendering deterministic, how long does one render take,
and does this environment reproduce the released v2 images?

For one object per modality (plus a few more), renders every format in both suites twice in this
process and once in a fresh subprocess, compares RGB arrays, and times each render. Also compares
against the released v2 PNGs (benchmark/render_v2) as an environment check.

    python scripts/twins/check_determinism.py
Writes scripts/twins/out/determinism.json.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin_core as tc  # noqa: E402


def main() -> None:
    bench = tc.load_bench_rows()
    objs = tc.objects(bench)
    pick = []
    for m in tc.MODS:
        ids = sorted(d for d, o in objs.items() if o["modality"] == m)
        pick += ids[:: max(1, len(ids) // 4)][:4]
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        out = {}
        for d in pick:
            for suite in tc.SUITES:
                for f, img in tc.render_all(objs[d]["modality"], objs[d]["data"], suite).items():
                    out[f"{d}|{suite}|{f}"] = tc.digest(img)
        print(json.dumps(out))
        return
    res = {"objects": pick, "pairs": [], "timing": {}}
    child = json.loads(subprocess.run([sys.executable, __file__, "--child"], capture_output=True,
                                      text=True, check=True).stdout)
    tim = {}
    for d in pick:
        o = objs[d]
        for suite in tc.SUITES:
            t0 = time.time()
            a = tc.render_all(o["modality"], o["data"], suite)
            t1 = time.time()
            b = tc.render_all(o["modality"], o["data"], suite)
            for f in a:
                x, y = np.asarray(a[f]), np.asarray(b[f])
                same = x.shape == y.shape and np.array_equal(x, y)
                same_child = child[f"{d}|{suite}|{f}"] == tc.digest(a[f])
                t2 = time.time()
                one = tc.render_one(o["modality"], o["data"], suite, f)
                tim.setdefault(f"{o['modality']}|{suite}|{f}", []).append(time.time() - t2)
                same_one = tc.digest(one) == tc.digest(a[f])
                rel = tc.released_png(bench, d, f) if suite == "v2" else None
                rel_same = None
                if rel is not None:
                    r = np.asarray(rel)
                    rel_same = r.shape == x.shape and bool(np.array_equal(r, x))
                res["pairs"].append({"data_id": d, "suite": suite, "format": f,
                                     "same_in_process": bool(same),
                                     "same_fresh_process": bool(same_child),
                                     "render_one_equals_render_all": bool(same_one),
                                     "same_as_released_v2": rel_same, "shape": list(x.shape)})
            tim.setdefault(f"{o['modality']}|{suite}", []).append((t1 - t0) / len(a))
    res["timing"] = {k: float(np.mean(v)) for k, v in tim.items()}
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    with open(os.path.join(HERE, "out", "determinism.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    bad = [p for p in res["pairs"] if not (p["same_in_process"] and p["same_fresh_process"]
                                           and p["render_one_equals_render_all"])]
    print("pairs", len(res["pairs"]), "non-deterministic", len(bad))
    for p in bad:
        print("  NONDET", p)
    rel = [p for p in res["pairs"] if p["same_as_released_v2"] is not None]
    print("released v2 comparisons", len(rel), "identical", sum(p["same_as_released_v2"] for p in rel))
    for p in rel:
        if not p["same_as_released_v2"]:
            print("  differs from released:", p["data_id"], p["format"])
    print("mean seconds per render:", json.dumps(res["timing"], indent=1))


if __name__ == "__main__":
    main()
