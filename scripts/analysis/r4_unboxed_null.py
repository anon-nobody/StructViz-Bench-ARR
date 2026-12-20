#!/usr/bin/env python3
"""Fixed-reading-rate null counts with scripts/analysis/null_model.py's own draw
sequence (the source of the published 29 / 16 / 2), InternVL2.5-8B pre-specified vs unboxed.
Writes r4_unboxed_null.json (aggregates only)."""
import json, os, random, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis")); sys.path.insert(0, ROOT)
import null_model as nm  # noqa: E402
import r4_analysis as r4a  # noqa: E402
import r5_analysis as r5a  # noqa: E402

if not os.path.isfile(os.path.join(ROOT, "results", "r4", "items.jsonl")):
    raise SystemExit("results/r4 is not present; rerun the experiment (scripts/r4, scripts/r5) "
                     "to produce the per-item outputs this script reads")
items = r4a.read_jsonl(os.path.join(ROOT, "results", "r4", "items.jsonl"))
meta = {it["question_id"]: it for it in items}
rng = random.Random(0)
cells = {"main": {}, "iv25": {}}
for mk in r5a.MODELS:
    rows, _ = r5a.load_rows(r5a.b_paths(mk))
    Sv = {"main": r5a.scores(rows, r4a.canon_raw)}
    Sv["iv25"] = r5a.scores(rows, r4a.unbox) if mk == "internvl" else Sv["main"]
    for md in nm.MODS:
        qs = sorted(q for q in meta if meta[q]["modality"] == md and all(
            (q, c, lv) in Sv["main"] for c in ("text",) + tuple(nm.CHS) for lv in ("P0", "P1")))
        by = defaultdict(list)
        for q in qs:
            by[meta[q]["data_id"]].append(q)
        objs = sorted(by)
        draws = [[objs[rng.randrange(len(objs))] for _ in objs] for _ in range(nm.B)]
        for ch in nm.CHS:
            for v, S in Sv.items():
                e = nm.stat(qs, S, ch)
                d = sorted(nm.stat([q for o in dr for q in by[o]], S, ch)[2] for dr in draws)
                cells[v][f"{mk}|{md}|{ch}"] = {"obs": e[0], "null": e[1], "diff": e[2],
                    "diff_ci": [d[int(0.025 * nm.B)], d[int(0.975 * nm.B) - 1]]}
out = {}
for v, c in cells.items():
    cl = list(c.values())
    out[v] = {"obs_mean": sum(x["obs"] for x in cl) / 36, "null_mean": sum(x["null"] for x in cl) / 36,
              "null_neg": sum(x["null"] < 0 for x in cl), "diff_pos": sum(x["diff"] > 0 for x in cl),
              "diff_sig_pos": sum(x["diff_ci"][0] > 0 for x in cl),
              "diff_sig_neg": sum(x["diff_ci"][1] < 0 for x in cl),
              "internvl": {k: x for k, x in c.items() if k.startswith("internvl|")}}
json.dump(out, open(os.path.join(HERE, "r4_unboxed_null.json"), "w"), indent=1)
for v in out:
    print(v, {k: x for k, x in out[v].items() if k != "internvl"})
    for k, x in out[v]["internvl"].items():
        print("  ", k, round(x["obs"], 1), round(x["null"], 1), round(x["diff"], 1), [round(y, 1) for y in x["diff_ci"]])
