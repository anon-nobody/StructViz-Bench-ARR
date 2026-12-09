#!/usr/bin/env python3
"""Renderer-limit sweep: how the absent (A) share of the default audit depends on renderer limits.

Stdlib only, no inference. Re-runs the default-suite audit (answerability.py) with its renderer
limits scaled, and reports the share of (question, format) pairs classified absent per modality.

    python scripts/analysis/render_sweep.py

The default audit has seven size limits, all legibility defaults of the 1024x768 renderers:
  tabular    TAB_TABLE_ROWS 12, TAB_TEXT_ROWS 14, TAB_HEAT_ROWS 20     (rows drawn)
  timeseries TS_TEXT_VISIBLE 41                                         (listing lines)
  graph      G_LABEL_NODES_LT 30, G_ADJ_TICKS_LE 24, G_TEXT_VISIBLE_EDGES 41
Every other A label comes from what a format draws, not from a size limit: the bar chart of
column means, the scatter plot of the first two numeric columns, the unlabelled heatmap and the
lossy GAF / recurrence transforms.

Three sweeps:
  joint     every limit multiplied by the same factor s (rounded), s in S_JOINT; s = inf removes
            all size limits, so its A share is what the format designs alone hide (the floor);
  grid      per modality, the full product of {0.5, 1, 2} x default over that modality's limits
            (27 settings for tabular and graph, 3 for time series); min and max A share;
  single    one limit at a time over S_SINGLE, the others at their defaults.
It also reports, per modality, the share of A pairs at the default that turn answerable when the
size limits are removed (truncation-driven A) versus those that stay A (design-driven A).

Writes scripts/analysis/render_sweep.json.
"""
from __future__ import annotations

import itertools
import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import answerability as ans  # noqa: E402

INF = 10 ** 9
LIMITS = {
    "tabular": ["TAB_TABLE_ROWS", "TAB_TEXT_ROWS", "TAB_HEAT_ROWS"],
    "timeseries": ["TS_TEXT_VISIBLE"],
    "graph": ["G_LABEL_NODES_LT", "G_ADJ_TICKS_LE", "G_TEXT_VISIBLE_EDGES"],
}
DEFAULT = {k: getattr(ans, k) for ks in LIMITS.values() for k in ks}
S_JOINT = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, None]  # None = no size limit
S_GRID = [0.5, 1.0, 2.0]
S_SINGLE = [0.25, 0.5, 1.0, 2.0, 4.0, None]


def scaled(base, s):
    return INF if s is None else max(1, round(base * s))


def set_limits(values):
    for k, v in values.items():
        setattr(ans, k, v)


def classify(r):
    """ans.CLASSIFY with the one default-only shortcut made explicit.

    answerability.classify_tabular marks value_extraction V in the row-limited formats without
    checking the row index, which is safe at the defaults (every such question asks about row 0).
    Here the row index is checked against the current limits so the rule stays valid under any
    limit; the assert below confirms it changes nothing at the defaults.
    """
    out = ans.CLASSIFY[r["modality"]](r)
    if r["modality"] == "tabular" and r["task"] == "value_extraction":
        ridx = int(re.search(r"in row (\d+)", r["question"]).group(1))
        for f, lim in (("table_image", ans.TAB_TABLE_ROWS), ("text_only", ans.TAB_TEXT_ROWS),
                       ("heatmap", ans.TAB_HEAT_ROWS)):
            if out[f] == "V" and ridx >= lim:
                out[f] = "A"
    return out


def audit(bench):
    """qid -> {fmt: category} under the current module limits."""
    return {r["question_id"]: classify(r) for r in bench}


def n_flips(bench, base, other, md, fmt=None):
    """Pairs that are A in base and V/D in other."""
    return sum(1 for r in bench if r["modality"] == md
               for f, k in base[r["question_id"]].items()
               if (fmt is None or f == fmt) and k == "A"
               and other[r["question_id"]][f] in ("V", "D"))


def a_share(bench, cat):
    """A share (%) per modality, and pooled over all pairs as "all"."""
    out, n_a, n_tot = {}, 0, 0
    for md in ans.MODS:
        c = Counter()
        for r in bench:
            if r["modality"] == md:
                c.update(cat[r["question_id"]].values())
        tot = sum(c.values())
        out[md] = 100 * c["A"] / tot
        n_a, n_tot = n_a + c["A"], n_tot + tot
    out["all"] = 100 * n_a / n_tot
    return out


def skey(s):
    return "none" if s is None else f"{s:g}"


def main() -> int:
    bench = [json.loads(line) for line in open(ans.BENCH) if line.strip()]
    if any(r.get("ett_redacted") for r in bench):
        sys.exit("ETT-derived items are redacted in this copy of the benchmark; rebuild them "
                 "first with scripts/data/rebuild_ett.py (see README, 'ETT-derived items').")
    res = {"defaults": DEFAULT, "sizes": {}, "joint": {}, "grid": {}, "single": {}}

    # object sizes the limits act on (per question)
    def size_stats(vals):
        vals = sorted(vals)
        n = len(vals)
        return {"min": vals[0], "median": vals[n // 2], "max": vals[-1], "n": n}

    res["sizes"] = {
        "tabular_rows": size_stats([len(r["data"]) for r in bench if r["modality"] == "tabular"]),
        "timeseries_points": size_stats(
            [len(r["data"]) for r in bench if r["modality"] == "timeseries"]),
        "graph_nodes": size_stats(
            [len(r["data"]["nodes"]) for r in bench if r["modality"] == "graph"]),
        "graph_edges": size_stats([len(r["data"]["edges"] if "edges" in r["data"]
                                       else r["data"]["links"])
                                   for r in bench if r["modality"] == "graph"]),
    }

    # joint scaling
    cats = {}
    for s in S_JOINT:
        set_limits({k: scaled(v, s) for k, v in DEFAULT.items()})
        cats[skey(s)] = audit(bench)
        res["joint"][skey(s)] = {"limits": {k: getattr(ans, k) for k in DEFAULT},
                                 "A": a_share(bench, cats[skey(s)])}
    set_limits(DEFAULT)
    assert all(abs(res["joint"]["1"]["A"][md] - v) < 1e-9 for md, v in
               {md: json.load(open(os.path.join(HERE, "answerability_results.json")))
                ["category_fractions"][md]["A"] for md in ans.MODS}.items()), \
        "default sweep point does not reproduce answerability_results.json"

    # truncation-driven vs design-driven A at the default
    d, u = cats["1"], cats["none"]
    split = {}
    for md in ans.MODS:
        n_a = n_trunc = n_pairs = 0
        for r in bench:
            if r["modality"] != md:
                continue
            q = r["question_id"]
            for f, k in d[q].items():
                n_pairs += 1
                if k == "A":
                    n_a += 1
                    if u[q][f] in ("V", "D"):
                        n_trunc += 1
        split[md] = {"n_pairs": n_pairs, "A_default": n_a, "A_truncation": n_trunc,
                     "A_design": n_a - n_trunc,
                     "pct_truncation_of_pairs": 100 * n_trunc / n_pairs,
                     "pct_design_of_pairs": 100 * (n_a - n_trunc) / n_pairs}
    res["split_default"] = split

    # product grid per modality
    for md, keys in LIMITS.items():
        pts = []
        for combo in itertools.product(S_GRID, repeat=len(keys)):
            set_limits(DEFAULT)
            set_limits({k: scaled(DEFAULT[k], s) for k, s in zip(keys, combo)})
            sh = a_share(bench, audit(bench))[md]
            pts.append({"mult": dict(zip(keys, combo)), "A": sh})
        set_limits(DEFAULT)
        lo = min(pts, key=lambda p: p["A"])
        hi = max(pts, key=lambda p: p["A"])
        res["grid"][md] = {"n_settings": len(pts), "min": lo, "max": hi, "points": pts}

    # one limit at a time; flips = default-A pairs that become answerable with this limit removed
    for md, keys in LIMITS.items():
        for k in keys:
            row = {}
            for s in S_SINGLE:
                set_limits(DEFAULT)
                set_limits({k: scaled(DEFAULT[k], s)})
                c = audit(bench)
                row[skey(s)] = a_share(bench, c)[md]
                if s is None:
                    flips = n_flips(bench, d, c, md)
            res["single"][k] = {"modality": md, "A": row, "flips_pairs": flips}
        set_limits(DEFAULT)

    # summary
    j = res["joint"]
    res["summary"] = {
        md: {"default": j["1"]["A"][md], "half": j["0.5"]["A"][md], "double": j["2"]["A"][md],
             "none": j["none"]["A"][md], "grid_min": res["grid"][md]["min"]["A"],
             "grid_max": res["grid"][md]["max"]["A"]}
        for md in ans.MODS}
    res["summary"]["all"] = {"default": j["1"]["A"]["all"], "half": j["0.5"]["A"]["all"],
                             "double": j["2"]["A"]["all"], "none": j["none"]["A"]["all"]}
    # the product grid over {0.5, 1, 2} never leaves the joint half-to-double range
    res["summary"]["grid_within_joint"] = all(
        abs(res["grid"][md]["min"]["A"] - j["2"]["A"][md]) < 1e-9
        and abs(res["grid"][md]["max"]["A"] - j["0.5"]["A"][md]) < 1e-9 for md in ans.MODS)

    with open(os.path.join(HERE, "render_sweep.json"), "w") as fh:
        json.dump(res, fh, indent=1)

    print("object sizes:", json.dumps(res["sizes"]))
    print("\njoint scaling: A share (%) by modality")
    print(f"  {'s':>5s} " + "".join(f"{m:>12s}" for m in ans.MODS))
    for s in S_JOINT:
        a = j[skey(s)]["A"]
        print(f"  {skey(s):>5s} " + "".join(f"{a[m]:12.1f}" for m in ans.MODS))
    print("\ndefault A split (share of all pairs): truncation-driven / design-driven")
    for md in ans.MODS:
        sp = split[md]
        print(f"  {md:10s} {sp['pct_truncation_of_pairs']:5.1f} / {sp['pct_design_of_pairs']:5.1f}")
    print("\nproduct grid {0.5,1,2}^k: min / max A share")
    for md in ans.MODS:
        g = res["grid"][md]
        print(f"  {md:10s} n={g['n_settings']:2d}  {g['min']['A']:5.1f} / {g['max']['A']:5.1f}")
    print("\none limit at a time:")
    for k, v in res["single"].items():
        print(f"  {k:22s} " + "  ".join(f"{s}={x:5.1f}" for s, x in v["A"].items())
              + f"  flips={v['flips_pairs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
