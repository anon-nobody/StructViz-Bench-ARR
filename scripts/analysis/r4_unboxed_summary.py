#!/usr/bin/env python3
"""Precomputation experiment re-scored with \\boxed{} answers unwrapped.

    ./.venv/bin/python scripts/analysis/r4_unboxed_summary.py

Variants of the scorer assignment (r4_analysis.canon_raw = pre-specified, r4_analysis.unbox):
  main   every model pre-specified                     (published; sanity gate)
  iv25   InternVL2.5-8B unboxed, the rest pre-specified
  ivfam  InternVL2.5-8B and InternVL2-8B unboxed       (the appendix's existing sensitivity)
  all    every model unboxed
Recomputes, with the same bootstrap (cluster_cis B=5000 Random(0); r4_pooled / scale_robustness
draw order; r6 strat_boot_mean), the quantities of Table 4 and Section 6. Reads local raw files
only; writes aggregates to r4_unboxed_summary.json beside this script. Imports the existing analysis
modules without modifying or re-running them.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
AN = os.path.join(ROOT, "scripts", "analysis")
sys.path.insert(0, AN)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "r5"))
import r4_analysis as r4a  # noqa: E402
import r4_pooled as rp  # noqa: E402
import r5_analysis as r5a  # noqa: E402
import r5_common as c5  # noqa: E402
import r6_analysis as r6a  # noqa: E402
import scale_robustness as sr  # noqa: E402


def require_raw():
    """The per-item outputs of the precomputation experiment are not redistributed."""
    if not os.path.isfile(os.path.join(ROOT, "results", "r4", "items.jsonl")):
        raise SystemExit("results/r4 is not present; rerun the experiment (scripts/r4, scripts/r5) "
                         "to produce the per-item outputs this script reads")


cc = r4a.cc
MODS, IMG, CH3 = r4a.MODS, r4a.IMG, r4a.CHANNELS
SIX = list(r5a.MODELS)
VARIANTS = {"main": set(), "iv25": {"internvl"}, "ivfam": {"internvl", "internvl2-8b"},
            "all": set(SIX)}
B = 5000


def per_model(mk, meta, q2d, brows, arows, fn):
    """Per-cell quantities for one model under one scorer."""
    s = r5a.scores(brows, fn)
    sa = dict(s)
    sa.update(r5a.scores({k: r for k, r in arows.items()
                          if not r["channel"].startswith("probe_")}, fn))
    probe = {(r["question_id"], r["channel"]): c5.probe_score(
        r.get("raw_response"), r.get("prediction"), str(r["answer"]))
        for r in arows.values() if r["channel"].startswith("probe_")}
    out = {}
    for md in MODS:
        qs = sorted(q for q in meta if meta[q]["modality"] == md)
        cell = {"acc": {}, "inter": {}, "H": {}, "G": {}, "readout": {}, "read_cost_P0": {}}
        for ch in CH3:
            for lv in ("P0", "P1", "C"):
                v = [s[(q, ch, lv)] for q in qs if (q, ch, lv) in s]
                cell["acc"][f"{ch}/{lv}"] = 100 * sum(v) / len(v)

        def diff(a, b):
            return lambda g: (g(*a) - g(*b)) if r4a.need(g(*a), g(*b)) else None
        for img in IMG:
            def inter(g, img=img):
                v = [g(img, "P1"), g(img, "P0"), g("text", "P1"), g("text", "P0")]
                return None if None in v else (v[0] - v[1]) - (v[2] - v[3])
            cell["inter"][img] = r4a.ci(r4a.paired(qs, s, inter), q2d)
            cell["read_cost_P0"][img] = r4a.ci(
                r4a.paired(qs, s, diff(("text", "P0"), (img, "P0"))), q2d)
            pc = f"{img}+ptext"
            cell["G"][img] = r4a.ci(r4a.paired(qs, sa, diff(("text", "P1"), (img, "P1"))), q2d)
            cell["H"][img] = r4a.ci(r4a.paired(qs, sa, diff(("text", "P1"), (pc, "P1"))), q2d)
            it = [(q, probe[(q, f"probe_{img}")]) for q in qs if (q, f"probe_{img}") in probe]
            cell["readout"][img] = r4a.ci(it, q2d)["est"] if it else None

        def pooled(lv):
            def f(g):
                v = [(g(ch, lv), g(ch, "P0")) for ch in CH3]
                if any(a is None or b is None for a, b in v):
                    return None
                return sum(a - b for a, b in v) / len(v)
            return f
        cell["ctrl_pooled"] = r4a.ci(r4a.paired(qs, s, pooled("C")), q2d)
        cell["p1_pooled"] = r4a.ci(r4a.paired(qs, s, pooled("P1")), q2d)
        out[md] = cell
    return out, s


def criterion(cells):
    """r4_analysis.verdict success cells for one model (|int|>=5, CI excl 0, |ctrl pooled|<2)."""
    hit, ctrl_fail = [], []
    for md in MODS:
        c = cells[md]
        ok_ctrl = abs(c["ctrl_pooled"]["est"]) < 2
        if not ok_ctrl:
            ctrl_fail.append(f"{md}:{c['ctrl_pooled']['est']:+.1f}")
        for img in IMG:
            x = c["inter"][img]
            if abs(x["est"]) >= 5 and (x["lo"] > 0 or x["hi"] < 0) and ok_ctrl:
                hit.append(f"{md}/{img}")
    return hit, ctrl_fail


def panel(cells):
    exp, rem = 0, []
    for md in MODS:
        for img in IMG:
            G, H, ro = cells[md]["G"][img], cells[md]["H"][img], cells[md]["readout"][img]
            exp += H["est"] <= 0.25 * G["est"] and H["lo"] <= 0 <= H["hi"]
            if H["est"] >= 5 and H["lo"] > 0 and ro is not None and ro >= 90:
                rem.append(f"{md}/{img}")
    return exp, rem


def f1(x):
    return f"{x:.1f}".replace("-", "$-$")


def table_row(name, cells, crit):
    ints = [cells[md]["inter"][ch] for md in MODS for ch in IMG]
    hs = [cells[md]["H"][ch] for md in MODS for ch in IMG]
    ro = [cells[md]["readout"][ch] for md in MODS for ch in IMG]
    ie, he = [x["est"] for x in ints], [x["est"] for x in hs]
    return (f"{name} & {f1(sum(ie) / 6)} [{f1(min(ie))}, {f1(max(ie))}] & "
            f"{sum(x['hi'] < 0 for x in ints)} & {min(ro):.0f}--{max(ro):.0f} & "
            f"{f1(sum(he) / 6)} [{f1(min(he))}, {f1(max(he))}] & "
            f"{sum(x['lo'] > 0 for x in hs)} & {'yes' if crit else 'no'} \\\\")


def pooled_and_scale(meta, S):
    """r4_pooled.main and scale_robustness.main, for several scorer assignments at once.
    S[variant][mk] = score dict. Draw sequences are those of the published scripts (they do not
    depend on scores), so 'main' must reproduce r4_pooled.json and scale_robustness.json."""
    res = {}
    # ---- r4_pooled
    LVS, CHS = rp.LVS, rp.CHS
    rng = random.Random(0)
    by, objs = {}, {}
    for md in rp.MODS:
        d = defaultdict(list)
        for q in meta:
            if meta[q]["modality"] == md:
                d[meta[q]["data_id"]].append(q)
        by[md], objs[md] = d, sorted(d)
    st = {}
    for v in S:
        qs = {(mk, md, ch): [q for q in meta if meta[q]["modality"] == md and all(
            (q, c, lv) in S[v][mk] for c in ("text", ch) for lv in LVS)]
            for md in rp.MODS for mk in S[v] for ch in CHS}
        cells = sorted(qs)
        st[v] = {"qs": qs, "cells": cells, "keep": {c: set(qs[c]) for c in cells},
                 "point": {c: rp.cell_stats(qs[c], S[v][c[0]], c[2]) for c in cells},
                 "boots": {c: {k: [] for k in rp.KEYS} for c in cells},
                 "pooled": {k: [] for k in rp.KEYS}}
    for _ in range(rp.B):
        draw = {md: [objs[md][rng.randrange(len(objs[md]))] for _ in objs[md]] for md in rp.MODS}
        for v, t in st.items():
            cur = {}
            for c in t["cells"]:
                Q = [q for o in draw[c[1]] for q in by[c[1]][o] if q in t["keep"][c]]
                cur[c] = rp.cell_stats(Q, S[v][c[0]], c[2]) or t["point"][c]
                for k in rp.KEYS:
                    t["boots"][c][k].append(cur[c][k])
            for k in rp.KEYS:
                t["pooled"][k].append(sum(cur[c][k] for c in t["cells"]) / len(t["cells"]))
    for v, t in st.items():
        cells = t["cells"]
        ps = {k: [rp.boot_p(t["boots"][c][k]) for c in cells] for k in ("interaction", "triple")}
        adj = {k: rp.holm(x) for k, x in ps.items()}
        cl = []
        for i, c in enumerate(cells):
            rec = {"cell": "|".join(c)}
            for k in rp.KEYS:
                rec[k] = t["point"][c][k]
                rec[k + "_ci"] = rp.pct(t["boots"][c][k])
            rec["interaction_p_holm"] = adj["interaction"][i]
            rec["triple_p_holm"] = adj["triple"][i]
            cl.append(rec)
        res[v] = {"pooled": {k: {"mean36": sum(t["point"][c][k] for c in cells) / len(cells),
                                 "ci36": rp.pct(t["pooled"][k])} for k in rp.KEYS},
                  "counts": {
                      "interaction_neg": sum(c["interaction"] < 0 for c in cl),
                      "interaction_sig_neg": sum(c["interaction_ci"][1] < 0 for c in cl),
                      "interaction_sig_neg_holm": sum(
                          c["interaction"] < 0 and c["interaction_p_holm"] < 0.05 for c in cl),
                      "triple_neg": sum(c["triple"] < 0 for c in cl),
                      "triple_sig_neg_holm": sum(
                          c["triple"] < 0 and c["triple_p_holm"] < 0.05 for c in cl),
                      "null_neg": sum(c["null"] < 0 for c in cl),
                      "obs_above_null": sum(c["obs_minus_null"] > 0 for c in cl),
                      "obs_above_null_sig": sum(c["obs_minus_null_ci"][0] > 0 for c in cl),
                      "obs_below_null_sig": sum(c["obs_minus_null_ci"][1] < 0 for c in cl),
                      "obs_below_null_sig_cells": [c["cell"] for c in cl
                                                   if c["obs_minus_null_ci"][1] < 0]},
                  "internvl_cells": {c["cell"]: {k: c[k] for k in (
                      "interaction", "interaction_ci", "interaction_p_holm", "null",
                      "obs_minus_null", "obs_minus_null_ci")} for c in cl
                      if c["cell"].startswith("internvl|")}}
    # ---- scale_robustness (rng consumed model by model, modality by modality)
    rng = random.Random(0)
    sc = {v: [] for v in S}
    for mk in r5a.MODELS:
        for md in sr.MODS:
            qsv = {v: sorted(q for q in meta if meta[q]["modality"] == md and all(
                (q, c, lv) in S[v][mk] for c in ("text", "textimg", "native")
                for lv in ("P0", "P1"))) for v in S}
            ref = qsv["main"]
            assert all(qsv[v] == ref for v in S)
            byd = defaultdict(list)
            for q in ref:
                byd[meta[q]["data_id"]].append(q)
            ob = sorted(byd)
            draws = [[ob[rng.randrange(len(ob))] for _ in ob] for _ in range(sr.B)]
            for ch in sr.CHS:
                for v in S:
                    est = sr.stat(ref, S[v][mk], ch)
                    bs = [sr.stat([q for o in d for q in byd[o]], S[v][mk], ch) for d in draws]

                    def ci(i, bs=bs):
                        x = sorted(b[i] for b in bs)
                        return [x[int(0.025 * sr.B)], x[int(0.975 * sr.B) - 1]]
                    sc[v].append({"cell": f"{mk}|{md}|{ch}", "logit": est[1], "logit_ci": ci(1),
                                  "dret": est[4], "dret_ci": ci(4)})
    for v, cl in sc.items():
        res[v]["scale"] = {
            "logit_neg": sum(r["logit"] < 0 for r in cl),
            "logit_sig_neg": sum(r["logit_ci"][1] < 0 for r in cl),
            "logit_sig_pos": sum(r["logit_ci"][0] > 0 for r in cl),
            "dret_pos": sum(r["dret"] > 0 for r in cl),
            "dret_sig_pos": sum(r["dret_ci"][0] > 0 for r in cl),
            "dret_sig_neg": sum(r["dret_ci"][1] < 0 for r in cl),
            "internvl": [r for r in cl if r["cell"].startswith("internvl|")]}
    return res


def scale_diff(meta, q2d, fn_by_model):
    """Qwen2.5-VL mean-of-six-cells interaction per size and pairwise differences with one
    shared modality-stratified object draw (r6_analysis.strat_boot_mean draw sequence)."""
    per = {}
    for mk in r6a.SCALE:
        rows, _ = r5a.load_rows(r6a.b_paths(mk))
        s = r5a.scores(rows, fn_by_model(mk))
        pc = {}
        for md in MODS:
            qs = sorted(q for q in meta if meta[q]["modality"] == md)
            for img in IMG:
                def inter(g, img=img):
                    v = [g(img, "P1"), g(img, "P0"), g("text", "P1"), g("text", "P0")]
                    return None if None in v else (v[0] - v[1]) - (v[2] - v[3])
                pc[(md, img)] = r4a.paired(qs, s, inter)
        per[mk] = pc
    cells = sorted(next(iter(per.values())))
    mods = sorted({c[0] for c in cells})
    cl = {mk: defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0.0, 0])))
          for mk in per}
    for mk, pc in per.items():
        for (md, ch), items in pc.items():
            for q, v in items:
                a = cl[mk][md][q2d[q]][(md, ch)]
                a[0] += v
                a[1] += 1
    dids = {md: sorted(cl["qwen"][md]) for md in mods}
    same = all(sorted(cl[mk][md]) == dids[md] for mk in per for md in mods)

    def stat(mk, draw):
        tot = {c: [0.0, 0] for c in cells}
        for md in mods:
            for d in draw[md]:
                for c, (s_, n) in cl[mk][md][d].items():
                    tot[c][0] += s_
                    tot[c][1] += n
        return sum(100 * s_ / n for s_, n in tot.values()) / len(cells)
    rng = random.Random(cc.SEED)
    boots = {mk: [] for mk in per}
    for _ in range(cc.B_BOOT):
        draw = {md: [dids[md][int(rng.random() * len(dids[md]))] for _ in dids[md]]
                for md in mods}
        for mk in per:
            boots[mk].append(stat(mk, draw))
    out = {"same_objects_all_sizes": same, "sizes": {}, "diffs": {}}
    for mk in per:
        lo, hi = cc.pct(boots[mk])
        out["sizes"][r6a.SCALE[mk]] = {"est": stat(mk, dids), "lo": lo, "hi": hi}
    for a, b in (("qwen", "qwen32b-hf"), ("qwen", "qwen72b-awq"), ("qwen3b", "qwen32b-hf"),
                 ("qwen3b", "qwen72b-awq"), ("qwen3b", "qwen"), ("qwen32b-hf", "qwen72b-awq")):
        d = [x - y for x, y in zip(boots[a], boots[b])]
        lo, hi = cc.pct(d)
        n = len(d)
        p = min(1.0, 2 * min((sum(x <= 0 for x in d) + 1) / (n + 1),
                             (sum(x >= 0 for x in d) + 1) / (n + 1)))
        out["diffs"][f"{r6a.SCALE[a]} minus {r6a.SCALE[b]}"] = {
            "est": stat(a, dids) - stat(b, dids), "lo": lo, "hi": hi, "boot_p": p}
    return out


def main():  # noqa: C901, PLR0915
    require_raw()
    items = r4a.read_jsonl(os.path.join(ROOT, "results", "r4", "items.jsonl"))
    meta = {it["question_id"]: it for it in items}
    q2d = {q: it["data_id"] for q, it in meta.items()}
    out = {"config": {"B_boot": cc.B_BOOT, "seed": cc.SEED, "variants": {
        k: sorted(v) for k, v in VARIANTS.items()}}, "boxed": {}, "models": {}}
    PM, SC = {}, {}
    for mk in SIX:
        brows, _ = r5a.load_rows(r5a.b_paths(mk))
        arows, _ = r5a.load_rows(r5a.a_paths(mk))
        bx = Counter(r["channel"] for r in brows.values()
                     if "\\boxed" in (r.get("raw_response") or ""))
        bxa = Counter(r["channel"] for r in arows.values()
                      if "\\boxed" in (r.get("raw_response") or ""))
        changed = sum(r4a.unbox(r) != r4a.canon_raw(r) for r in brows.values())
        changed_a = sum(r4a.unbox(r) != r4a.canon_raw(r) for r in arows.values()
                        if not r["channel"].startswith("probe_"))
        ntext = sum(r["channel"] == "text" for r in brows.values())
        out["boxed"][mk] = {"name": r5a.MODELS[mk], "n_rows_main": len(brows),
                            "n_text_rows_main": ntext, "boxed_rows_main_by_channel": dict(bx),
                            "scores_changed_main": changed, "n_rows_panel": len(arows),
                            "boxed_rows_panel_by_channel": dict(bxa),
                            "scores_changed_panel": changed_a}
        PM[mk], SC[mk] = {}, {}
        PM[mk]["canon"], SC[mk]["canon"] = per_model(mk, meta, q2d, brows, arows, r4a.canon_raw)
        if changed or changed_a:
            PM[mk]["unbox"], SC[mk]["unbox"] = per_model(mk, meta, q2d, brows, arows, r4a.unbox)
        else:
            PM[mk]["unbox"], SC[mk]["unbox"] = PM[mk]["canon"], SC[mk]["canon"]
        print(mk, out["boxed"][mk], flush=True)
    out["models"] = PM
    S = {v: {mk: SC[mk]["unbox" if mk in ub else "canon"] for mk in SIX}
         for v, ub in VARIANTS.items()}
    ps = pooled_and_scale(meta, S)
    out["variants"] = {}
    for v, ub in VARIANTS.items():
        cells = {mk: PM[mk]["unbox" if mk in ub else "canon"] for mk in SIX}
        crit = {mk: criterion(cells[mk]) for mk in SIX}
        pan = {mk: panel(cells[mk]) for mk in SIX}
        ints = [(mk, md, ch, cells[mk][md]["inter"][ch]) for mk in SIX for md in MODS for ch in IMG]
        hs = {mk: [cells[mk][md]["H"][ch] for md in MODS for ch in IMG] for mk in SIX}
        rc = [(mk, md, cells[mk][md]["read_cost_P0"]["textimg"]) for mk in SIX for md in MODS]
        qw = ("qwen", "qwen32b-hf", "qwen3vl8b")
        ro = [cells[mk][md]["readout"][ch] for mk in SIX if mk != "llava-ov"
              for md in MODS for ch in IMG]
        rec = {
            "table4_rows": {mk: table_row(r5a.MODELS[mk],
                                          cells[mk], crit[mk][0]) for mk in SIX},
            "text_above_image_P1": sum(
                cells[mk][md]["acc"]["text/P1"] > cells[mk][md]["acc"][f"{ch}/P1"]
                for mk in SIX for md in MODS for ch in IMG),
            "interaction_neg_cc": sum(x["est"] < 0 for *_, x in ints),
            "interaction_sig_neg_cc": sum(x["hi"] < 0 for *_, x in ints),
            "criterion_cells": {mk: crit[mk][0] for mk in SIX},
            "control_rule_failures": {mk: crit[mk][1] for mk in SIX},
            "n_models_meeting_criterion": sum(bool(crit[mk][0]) for mk in SIX),
            "mean_interaction": {mk: sum(cells[mk][md]["inter"][ch]["est"]
                                         for md in MODS for ch in IMG) / 6 for mk in SIX},
            "H_sig_pos": {mk: sum(x["lo"] > 0 for x in hs[mk]) for mk in SIX},
            "H_sig_neg": {mk: sum(x["hi"] < 0 for x in hs[mk]) for mk in SIX},
            "H_three_qwen_pos_neg_of18": [sum(x["lo"] > 0 for mk in qw for x in hs[mk]),
                                          sum(x["hi"] < 0 for mk in qw for x in hs[mk])],
            "H_ivl2_llava_pos_of12": sum(x["lo"] > 0 for mk in ("internvl2-8b", "llava-ov")
                                         for x in hs[mk]),
            "panel_explains_cells": sum(pan[mk][0] for mk in SIX),
            "computing_cost_cells": {mk: pan[mk][1] for mk in SIX},
            "readout_range_excl_llava": [min(ro), max(ro)],
            "text_vs_textimg_P0": {
                "max_cost": max(x["est"] for *_, x in rc),
                "sig_cost_cells": sum(x["lo"] > 0 for *_, x in rc),
                "sig_better_cells": [f"{mk}/{md}" for mk, md, x in rc if x["hi"] < 0]},
            "pooled": ps[v]["pooled"], "pooled_counts": ps[v]["counts"],
            "scale": {k: x for k, x in ps[v]["scale"].items() if k != "internvl"},
            "internvl_pooled_cells": ps[v]["internvl_cells"],
            "internvl_scale_cells": ps[v]["scale"]["internvl"]}
        out["variants"][v] = rec
    out["qwen_scale"] = {
        "main": scale_diff(meta, q2d, lambda mk: r4a.canon_raw),
        "all": scale_diff(meta, q2d, lambda mk: r4a.unbox)}
    for mk in ("qwen3b", "qwen72b-awq"):
        rows, _ = r5a.load_rows(r6a.b_paths(mk))
        out["boxed"][mk] = {"name": r6a.NEW_MODELS[mk], "n_rows_main": len(rows),
                            "boxed_rows_main_by_channel": dict(Counter(
                                r["channel"] for r in rows.values()
                                if "\\boxed" in (r.get("raw_response") or ""))),
                            "scores_changed_main": sum(
                                r4a.unbox(r) != r4a.canon_raw(r) for r in rows.values())}
    blog = json.load(open(os.path.join(ROOT, "results", "r4", "build_log.json")))
    sb = blog["sanity_by_task"]
    n = sum(t["n"] for t in sb.values())
    out["control_quantity"] = {
        "program_acc_from_C": blog["sanity_overall"]["C"]["solver_acc"],
        "program_acc_from_P1": blog["sanity_overall"]["P1"]["solver_acc"],
        "majority_answer_rate_per_task": sum(t["n"] * t["majority_share"] for t in sb.values()) / n,
        "tasks_where_C_program_exceeds_majority": sorted(
            k for k, t in sb.items() if t["C"]["solver_acc"] > t["majority_share"] + 1e-9),
        "program_acc_from_P0_alone": "not available (no P0-only solver in the build log)"}
    json.dump(out, open(os.path.join(HERE, "r4_unboxed_summary.json"), "w"), indent=1)
    print("wrote r4_unboxed_summary.json")


if __name__ == "__main__":
    main()
