#!/usr/bin/env python3
"""Logged model time of the runs added on 2026-12-08/09 (Compute paragraph of the appendix).

    python scripts/analysis/compute_new_runs.py

Stdlib only. Model time of the five expressive-subset runs = sum of the per-query ``latency_s``
field of results/review/v2sub_*.jsonl (the convention of compute_r456.py). The RobustCQA
zero-shot run stores no per-query latency; its time is the progress line of its log
(scripts/prior_audit/work/rcqa_qwen_run.log, "<done>/<total> <seconds>s"; the log is written by
scripts/prior_audit/code/run_qwen_rcqa.py and is not part of the release).
Writes scripts/analysis/compute_new_runs.json.
"""
from __future__ import annotations

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "compute_new_runs.json")
RUNS = (("InternVL3.5-8B", "v2sub_internvl35_8b"), ("Gemma-4-E4B", "v2sub_gemma4_e4b"),
        ("Qwen2.5-VL-3B", "v2sub_qwen3b"), ("Qwen2.5-VL-72B (AWQ)", "v2sub_qwen72b_awq"),
        ("LLaVA-OneVision-7B", "v2sub_llava_ov_7b"))
RCQA_LOG = os.path.join(ROOT, "scripts", "prior_audit", "work", "rcqa_qwen_run.log")


def main():
    if not os.path.exists(RCQA_LOG):
        raise SystemExit(f"{os.path.relpath(RCQA_LOG, ROOT)} not found: the RobustCQA run log is "
                         "not released (run scripts/prior_audit/code/run_qwen_rcqa.py to produce "
                         "one); the shipped compute_new_runs.json holds the logged values.")
    res = {"subset_runs": {}}
    for name, stem in RUNS:
        rows = [json.loads(ln) for ln in open(os.path.join(ROOT, "results", "review",
                                                           stem + ".jsonl")) if ln.strip()]
        res["subset_runs"][name] = {"n_rows": len(rows),
                                    "hours": sum(float(r["latency_s"]) for r in rows) / 3600}
    res["subset_total_hours"] = sum(v["hours"] for v in res["subset_runs"].values())
    assert len({v["n_rows"] for v in res["subset_runs"].values()}) == 1
    res["subset_queries_per_run"] = next(iter(res["subset_runs"].values()))["n_rows"]
    done = [m for m in re.finditer(r"(\d+)/(\d+) (\d+)s", open(RCQA_LOG, errors="replace").read())
            if m.group(1) == m.group(2)]
    assert done, "no completed progress line in the RobustCQA log"
    m = done[-1]
    res["robustcqa_run"] = {"n_queries": int(m.group(1)), "seconds": int(m.group(3)),
                            "hours": int(m.group(3)) / 3600}
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
