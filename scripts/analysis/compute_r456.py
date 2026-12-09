#!/usr/bin/env python3
"""Logged model time of the precomputation runs (R4, R5, R6).

    ./.venv/bin/python scripts/analysis/compute_r456.py

Sums the per-query ``latency_s`` field over every row of every raw file
results/r{4,5,6}/raw/*.jsonl (dry runs and reruns included, since they used the GPU). Model time
is wall-clock time of generation on shared GPUs, not GPU-hours: the 72B AWQ model ran split over
two GPUs. Writes scripts/analysis/compute_r456.json (aggregates only).
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "compute_r456.json")


def main():
    out = {"rounds": {}, "models": {}}
    for rnd in ("r4", "r5", "r6"):
        tot, n = 0.0, 0
        for p in sorted(glob.glob(os.path.join(ROOT, "results", rnd, "raw", "*.jsonl"))):
            model = os.path.basename(p).split(".")[0]
            s, k = 0.0, 0
            with open(p) as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r.get("latency_s") is None:
                        continue
                    s += float(r["latency_s"])
                    k += 1
            m = out["models"].setdefault(f"{rnd}/{model}", {"hours": 0.0, "n_rows": 0})
            m["hours"] += s / 3600
            m["n_rows"] += k
            tot += s
            n += k
        out["rounds"][rnd] = {"hours": tot / 3600, "n_rows": n}
    out["total_hours"] = sum(v["hours"] for v in out["rounds"].values())
    json.dump(out, open(OUT, "w"), indent=1)
    for k, v in out["rounds"].items():
        print(f"{k}: {v['hours']:.1f} h over {v['n_rows']} rows")
    for k, v in out["models"].items():
        print(f"  {k:24s} {v['hours']:6.1f} h  {v['n_rows']} rows")
    print(f"total {out['total_hours']:.1f} h")


if __name__ == "__main__":
    main()
