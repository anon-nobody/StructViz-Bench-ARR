#!/usr/bin/env python3
"""Prompt-example control: do the example strings of the system prompt bias the answers?

    python scripts/analysis/promptex_analysis.py

The shared system prompt gives "east_grid" and "first half" as format examples, and both occur as
answer keys (first half / second half: 147 time-series questions in three tasks; east_grid: 4
tabular questions). Qwen2.5-VL-7B was re-run on all expressive-suite renderings of these 151
questions twice in the same session and software stack:
  control   the shared system prompt unchanged;
  neutral   "(e.g. east_grid)" -> "(e.g. unit_alpha)", "(e.g. increasing, higher, first half)"
            -> "(e.g. increasing, higher)"  (eval_local_suite.py --neutral-examples).
Reports, for the half-answer questions: normalised exact match per arm overall, by key and by
format; a wording-insensitive score (first/left and second/right count as the two halves), since
without the example the model changes its wording; the share of answers naming the first half; and the paired difference neutral - control
with an object-cluster bootstrap CI (B=5000, random.Random(0)). Also the best-minus-worst gap of
the three non-lossy formats per arm, and agreement of the control arm with the stored
expressive-suite run. Writes scripts/analysis/promptex_results.json.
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

B = 5000
NONLOSSY = ["line_plot", "heatmap", "text_only"]
OUT = os.path.join(HERE, "promptex_results.json")


def load(name):
    rows = v2a.read_jsonl(os.path.join(ROOT, "results", "review", name))
    good, st = v2a.dedupe(rows)
    return good, st


def side(r):
    """Which half an answer names, whatever its wording: first/left -> 'first half',
    second/right -> 'second half', anything else -> None."""
    t = str(r.get("raw_response") or r.get("prediction") or "").lower().replace("_", " ")
    f = "first" in t or "left" in t
    s2 = "second" in t or "right" in t
    return "first half" if f and not s2 else "second half" if s2 and not f else None


def says_first(r):
    return float(side(r) == "first half")


def boot(items, q2d, rng):
    by = defaultdict(list)
    for q, v in items:
        by[q2d[q]].append(v)
    objs = sorted(by)
    est = 100 * sum(v for _, v in items) / len(items)
    ds = []
    for _ in range(B):
        vs = [v for _ in objs for v in by[objs[rng.randrange(len(objs))]]]
        ds.append(100 * sum(vs) / len(vs))
    ds.sort()
    return {"est": est, "lo": ds[int(0.025 * B)], "hi": ds[int(0.975 * B) - 1], "n": len(items),
            "n_obj": len(objs)}


def main():
    meta = rc.load_bench()
    if any(r.get("ett_redacted") for r in meta.values()):
        sys.exit("ETT-derived items are redacted in this copy of the benchmark; rebuild them "
                 "first with scripts/data/rebuild_ett.py (see README, 'ETT-derived items').")
    q2d = {q: b["data_id"] for q, b in meta.items()}
    ctl, st_c = load("promptex_control_qwen.jsonl")
    neu, st_n = load("promptex_neutral_qwen.jsonl")
    keys = sorted(set(ctl) & set(neu))
    half = [k for k in keys if str(meta[k[0]]["answer"]).strip().lower() in ("first half",
                                                                           "second half")]
    grid = [k for k in keys if str(meta[k[0]]["answer"]).strip().lower() == "east_grid"]
    rng = random.Random(0)
    em = {"control": {k: sc.row_score(ctl[k], "raw_response") for k in keys},
          "neutral": {k: sc.row_score(neu[k], "raw_response") for k in keys}}
    res = {"n_rows": {"control": len(ctl), "neutral": len(neu), "paired": len(keys),
                      "half": len(half), "east_grid": len(grid)},
           "dedupe": {"control": st_c, "neutral": st_n}, "half": {}, "by_format": {},
           "by_key": {}}
    for arm, rows in (("control", ctl), ("neutral", neu)):
        res["half"][arm] = {
            "em": 100 * sum(em[arm][k] for k in half) / len(half),
            "says_first_pct": 100 * sum(says_first(rows[k]) for k in half) / len(half)}
        for key in ("first half", "second half"):
            ks = [k for k in half if str(meta[k[0]]["answer"]).strip().lower() == key]
            res["by_key"].setdefault(key, {})[arm] = {
                "em": 100 * sum(em[arm][k] for k in ks) / len(ks), "n": len(ks)}
        res["half"][arm]["east_grid_em"] = (100 * sum(em[arm][k] for k in grid) / len(grid)
                                            if grid else None)
    # wording-insensitive score: the answer names the keyed half in any wording
    def sem(rows, k):
        return float(side(rows[k]) == str(meta[k[0]]["answer"]).strip().lower())
    for arm, rows in (("control", ctl), ("neutral", neu)):
        res["half"][arm]["em_any_wording"] = 100 * sum(sem(rows, k) for k in half) / len(half)
        res["half"][arm]["verbatim_key_pct"] = 100 * sum(
            str(rows[k].get("raw_response") or "").strip().lower() in ("first half", "second half")
            for k in half) / len(half)
    res["half"]["diff_em_any_wording"] = boot(
        [(k[0], sem(neu, k) - sem(ctl, k)) for k in half], q2d, rng)
    res["by_format_any_wording"] = {}
    for f in sorted({k[1] for k in half}):
        ks = [k for k in half if k[1] == f]
        res["by_format_any_wording"][f] = {
            "control": 100 * sum(sem(ctl, k) for k in ks) / len(ks),
            "neutral": 100 * sum(sem(neu, k) for k in ks) / len(ks)}
    res["half"]["key_first_pct"] = 100 * sum(
        str(meta[k[0]]["answer"]).strip().lower() == "first half" for k in half) / len(half)
    res["half"]["diff_em"] = boot([(k[0], em["neutral"][k] - em["control"][k]) for k in half],
                                  q2d, rng)
    res["half"]["diff_says_first"] = boot(
        [(k[0], says_first(neu[k]) - says_first(ctl[k])) for k in half], q2d, rng)
    res["half"]["answers_changed_pct"] = 100 * sum(
        v2a.norm_pred(ctl[k].get("prediction")) != v2a.norm_pred(neu[k].get("prediction"))
        for k in half) / len(half)
    fmts = sorted({k[1] for k in half})
    for f in fmts:
        ks = [k for k in half if k[1] == f]
        res["by_format"][f] = {
            "control": 100 * sum(em["control"][k] for k in ks) / len(ks),
            "neutral": 100 * sum(em["neutral"][k] for k in ks) / len(ks),
            "diff": boot([(k[0], em["neutral"][k] - em["control"][k]) for k in ks], q2d, rng)}
    res["gap_nonlossy3"] = {}
    for arm in ("control", "neutral"):
        pf = {f: res["by_format"][f][arm] for f in NONLOSSY}
        res["gap_nonlossy3"][arm] = {"gap": max(pf.values()) - min(pf.values()),
                                     "best": max(pf, key=pf.get), "worst": min(pf, key=pf.get)}
    # agreement of the control arm with the stored expressive-suite run
    old, _ = v2a.dedupe(v2a.read_jsonl(os.path.join(ROOT, "results", "v2", "v2_qwen.jsonl")))
    both = [k for k in keys if k in old]
    res["control_vs_stored"] = {
        "n": len(both),
        "same_prediction_pct": 100 * sum(
            v2a.norm_pred(old[k].get("prediction")) == v2a.norm_pred(ctl[k].get("prediction"))
            for k in both) / len(both)}
    json.dump(res, open(OUT, "w"), indent=1)
    h = res["half"]
    print("rows", res["n_rows"])
    print(f"half-answer questions: EM control {h['control']['em']:.1f} neutral "
          f"{h['neutral']['em']:.1f}  diff {h['diff_em']['est']:+.1f} "
          f"[{h['diff_em']['lo']:+.1f},{h['diff_em']['hi']:+.1f}]  (objects {h['diff_em']['n_obj']})")
    print(f"says 'first half': control {h['control']['says_first_pct']:.1f}% neutral "
          f"{h['neutral']['says_first_pct']:.1f}%  key {h['key_first_pct']:.1f}%  diff "
          f"{h['diff_says_first']['est']:+.1f} [{h['diff_says_first']['lo']:+.1f},"
          f"{h['diff_says_first']['hi']:+.1f}]; answers changed {h['answers_changed_pct']:.1f}%")
    print(f"any wording: control {h['control']['em_any_wording']:.1f} neutral "
          f"{h['neutral']['em_any_wording']:.1f} diff {h['diff_em_any_wording']['est']:+.1f} "
          f"[{h['diff_em_any_wording']['lo']:+.1f},{h['diff_em_any_wording']['hi']:+.1f}]; verbatim "
          f"key wording control {h['control']['verbatim_key_pct']:.1f}% neutral "
          f"{h['neutral']['verbatim_key_pct']:.1f}%")
    print("  any wording by format:", {f: (round(v['control'], 1), round(v['neutral'], 1))
                                      for f, v in res["by_format_any_wording"].items()})
    for key, v in res["by_key"].items():
        print(f"  key {key:12s} control {v['control']['em']:.1f} neutral {v['neutral']['em']:.1f} "
              f"(n={v['control']['n']})")
    for f, v in res["by_format"].items():
        print(f"  {f:16s} control {v['control']:.1f} neutral {v['neutral']:.1f} diff "
              f"{v['diff']['est']:+.1f} [{v['diff']['lo']:+.1f},{v['diff']['hi']:+.1f}]")
    print("non-lossy gap:", res["gap_nonlossy3"])
    print("east_grid EM:", h["control"]["east_grid_em"], h["neutral"]["east_grid_em"])
    print("control vs stored run:", res["control_vs_stored"])


if __name__ == "__main__":
    main()
