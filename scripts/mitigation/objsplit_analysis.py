#!/usr/bin/env python3
"""Object-disjoint, three-seed LoRA study (r3_objsplit/): the Table-lora quantities per run.

Same definitions as rescore_lora.py (numtol scorer, consistency rate on lower-cased predictions,
"same wrong" = wrong in every format with one identical answer), gap = best minus worst format
on the evaluated questions, all per modality. Evaluation questions come from 22 source objects
that never appear in training. Paired object-cluster bootstrap (B=5000, random.Random(0)) for
each run's change from the base model; across-seed mean and SD per lambda.

Writes scripts/mitigation/objsplit_results.json and acl2027/tables/tab_lora_objsplit.tex.
"""
from __future__ import annotations

import json
import os
import random
import statistics as st

import rescore_lora as rl

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
D = os.path.join(HERE, "r3_objsplit")
RUNS = [("base", "base.jsonl")] + [(f"l{lam}_s{s}", f"l{lam}_s{s}.jsonl")
                                   for lam in ("0.0", "1.0") for s in (1, 2, 3)]
MODS = ["tabular", "timeseries", "graph"]
B = 5000


def q2obj():
    m = {}
    for fn in ("benchmark/base_items.jsonl", "benchmark/realworld_test.jsonl"):
        for line in open(os.path.join(ROOT, fn)):
            r = json.loads(line)
            m[r["question_id"]] = (r["data_id"], str(r["answer"]))
    return m


def per_question(rec, gold):
    fmts = sorted(rec["preds"])
    c = [rl.numtol(str(rec["preds"][f]), gold) for f in fmts]
    preds = [rec["preds"][f] for f in fmts]
    same = len({rl.canon(p) for p in preds}) == 1
    return fmts, c, rl.cr_pairs(preds, True), int(not any(c) and same)


def stats(qs, recs, meta):
    """Per-modality summary over questions qs: mean acc, gap, CR, same-wrong (percent)."""
    fmts = None
    acc_sum, cr, sw = None, 0.0, 0
    for q in qs:
        f, c, crq, swq = per_question(recs[q], meta[q][1])
        if fmts is None:
            fmts, acc_sum = f, [0] * len(f)
        acc_sum = [a + x for a, x in zip(acc_sum, c)]
        cr += crq
        sw += swq
    n = len(qs)
    acc = [100 * a / n for a in acc_sum]
    return {"mean_acc": st.mean(acc), "gap": max(acc) - min(acc), "CR": 100 * cr / n,
            "same_wrong": 100 * sw / n, "per_format": dict(zip(fmts, acc))}


def main():
    meta = q2obj()
    recs = {k: rl.load_first(os.path.join(D, fn))[0] for k, fn in RUNS}
    out = {"n": {}, "runs": {}, "delta_ci": {}, "seed_summary": {}}
    rng = random.Random(0)
    for md in MODS:
        qs = sorted(q for q, r in recs["base"].items() if r["modality"] == md
                    and all(q in recs[k] for k, _ in RUNS)
                    and len(r["preds"]) == len(recs["base"][q]["preds"]))
        # keep questions whose format set is identical across runs
        fs = {q: sorted(recs["base"][q]["preds"]) for q in qs}
        qs = [q for q in qs if all(sorted(recs[k][q]["preds"]) == fs[q] for k, _ in RUNS)]
        nfm = {len(fs[q]) for q in qs}
        objs = sorted({meta[q][0] for q in qs})
        byobj = {o: [q for q in qs if meta[q][0] == o] for o in objs}
        out["n"][md] = {"questions": len(qs), "objects": len(objs), "formats": sorted(nfm)}
        for k, _ in RUNS:
            out["runs"].setdefault(k, {})[md] = stats(qs, recs[k], meta)
        boots = {k: {m: [] for m in ("mean_acc", "gap", "CR", "same_wrong")} for k, _ in RUNS[1:]}
        for _ in range(B):
            samp = [q for _o in objs for q in byobj[objs[rng.randrange(len(objs))]]]
            b0 = stats(samp, recs["base"], meta)
            for k, _ in RUNS[1:]:
                bk = stats(samp, recs[k], meta)
                for m in boots[k]:
                    boots[k][m].append(bk[m] - b0[m])
        for k, _ in RUNS[1:]:
            out["delta_ci"].setdefault(k, {})[md] = {
                m: {"est": out["runs"][k][md][m] - out["runs"]["base"][md][m],
                    "lo": rl.ci(v)[0], "hi": rl.ci(v)[1]} for m, v in boots[k].items()}
        for lam in ("0.0", "1.0"):
            ks = [f"l{lam}_s{s}" for s in (1, 2, 3)]
            out["seed_summary"].setdefault(lam, {})[md] = {
                m: {"mean": st.mean(out["runs"][k][md][m] for k in ks),
                    "sd": st.stdev(out["runs"][k][md][m] for k in ks),
                    "seeds": [out["runs"][k][md][m] for k in ks],
                    "n_ci_excl_0": sum((out["delta_ci"][k][md][m]["hi"] < 0
                                        or out["delta_ci"][k][md][m]["lo"] > 0) for k in ks)}
                for m in ("mean_acc", "gap", "CR", "same_wrong")}
    json.dump(out, open(os.path.join(HERE, "objsplit_results.json"), "w"), indent=1)
    if os.path.isdir(os.path.join(ROOT, "acl2027", "tables")):  # paper sources are not released
        write_table(out)
    print(json.dumps(out["n"]))
    for lam in ("0.0", "1.0"):
        for md in MODS:
            s = out["seed_summary"][lam][md]
            print(lam, md, {m: f"{out['runs']['base'][md][m]:.1f}->{v['mean']:.1f}±{v['sd']:.1f}"
                            f" ({v['n_ci_excl_0']}/3)" for m, v in s.items()})


def write_table(out):
    lab = {"tabular": "Tabular", "timeseries": "Time series", "graph": "Graph"}
    rows = []
    for md in MODS:
        b = out["runs"]["base"][md]
        cells = []
        for m in ("mean_acc", "gap", "CR", "same_wrong"):
            s0, s1 = out["seed_summary"]["0.0"][md][m], out["seed_summary"]["1.0"][md][m]
            cells.append(f"${b[m]:.1f}\\to{s0['mean']:.1f}{{\\pm}}{s0['sd']:.1f}"
                         f"\\to{s1['mean']:.1f}{{\\pm}}{s1['sd']:.1f}$ "
                         f"({s0['n_ci_excl_0']}/{s1['n_ci_excl_0']})")
        rows.append(f"{lab[md]} & {out['n'][md]['questions']} & " + " & ".join(cells) + " \\\\")
    with open(os.path.join(ROOT, "acl2027", "tables", "tab_lora_objsplit.tex"), "w") as fh:
        fh.write("% Generated by scripts/mitigation/objsplit_analysis.py; do not edit by hand.\n"
                 "\\begin{tabular}{lccccc}\n\\toprule\n"
                 "Modality & $n$ & mean acc.\\ (\\%) & gap (pp) & CR (\\%) & same wrong (\\%) \\\\\n"
                 "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    main()
