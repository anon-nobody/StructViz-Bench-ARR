#!/usr/bin/env python3
"""R6 analysis: Qwen2.5-VL scale points (3B, 72B-AWQ) on the R5 Part A / Part B conditions.

    ./.venv/bin/python scripts/analysis/r6_analysis.py

Inputs (local): results/r4/items.jsonl, results/r6/raw/<m>.{A,B}*.jsonl (new models; all files
of one model/part merged, last non-error row per key, as r5_analysis), and for the scale summary
the existing Qwen2.5-VL-7B (Part B results/r4/raw/qwen.jsonl, Part A results/r5/raw/qwen.A*) and
Qwen2.5-VL-32B (results/r5/raw/qwen32b-hf.{A,B}*) rows, read only.

Per new model, exactly the quantities r5_analysis computes (functions imported unchanged):
  part_b: accuracy per channel x level, INTERACTION_*, control, ... via r4_analysis.analyze_cell,
          and the R4 pre-registered criterion (r4_analysis.verdict) for the two new models and for
          the four Qwen2.5-VL sizes;
  part_a: G, H, panel cost, hybrid control, read-out via r5_analysis.part_a_cell, and the Part A
          criterion (r5_analysis.verdicts).
Scoring: canonical_em + raw fallback (r4_analysis.canon_raw); CIs: object-cluster bootstrap
(cluster = data_id, B=5000, random.Random(0)); sign-flip p (B=10000).
Scale summary (Qwen2.5-VL 3B / 7B / 32B / 72B-AWQ): mean of the 6 (modality x image channel)
INTERACTION cells and of the 6 H cells, each with a 95% CI from an object bootstrap stratified
by modality (data_ids resampled with replacement within each modality, the same draw for both
image channels; B=5000, random.Random(0)); number of cells with CI < 0 / > 0; read-out range
over the 6 image-probe cells (and the 3 text-probe cells).
Writes scripts/analysis/r6_results.json (aggregates only; no data values).
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts", "r5"))

import r4_analysis as r4a  # noqa: E402
import r5_analysis as r5a  # noqa: E402
import r5_common as c5  # noqa: E402

R4 = os.path.join(ROOT, "results", "r4")
R5 = os.path.join(ROOT, "results", "r5")
R6 = os.path.join(ROOT, "results", "r6")
OUT = os.path.join(HERE, "r6_results.json")
NEW_MODELS = {"qwen3b": "Qwen2.5-VL-3B", "qwen72b-awq": "Qwen2.5-VL-72B (AWQ 4-bit)"}
SCALE = {"qwen3b": "3B", "qwen": "7B", "qwen32b-hf": "32B", "qwen72b-awq": "72B-AWQ"}
MODS, IMG = r4a.MODS, r4a.IMG
cc = r4a.cc


def a_paths(mk):
    d = R6 if mk in NEW_MODELS else R5
    return sorted(glob.glob(os.path.join(d, "raw", f"{mk}.A*.jsonl")))


def b_paths(mk):
    if mk in NEW_MODELS:
        return sorted(glob.glob(os.path.join(R6, "raw", f"{mk}.B*.jsonl")))
    return r5a.b_paths(mk)


def strat_boot_mean(per_cell, q2d):
    """per_cell: {(modality, channel): [(qid, value)]}. Mean of the cell means (points) with a
    modality-stratified object bootstrap CI (same data_id draw for every channel of a modality)."""
    cells = sorted(per_cell)
    if not cells or any(not per_cell[c] for c in cells):
        return None
    # cl[md][did][cell] = (sum, n)
    cl = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0.0, 0])))
    for (md, ch), items in per_cell.items():
        for q, v in items:
            a = cl[md][q2d[q]][(md, ch)]
            a[0] += v
            a[1] += 1
    mods = sorted(cl)
    dids = {md: sorted(cl[md]) for md in mods}

    def stat(draw):
        tot = {c: [0.0, 0] for c in cells}
        for md in mods:
            for d in draw[md]:
                for c, (s, n) in cl[md][d].items():
                    tot[c][0] += s
                    tot[c][1] += n
        return sum(100 * s / n for s, n in tot.values()) / len(cells)

    est = stat(dids)
    rng = random.Random(cc.SEED)
    boots = []
    for _ in range(cc.B_BOOT):
        draw = {md: [dids[md][int(rng.random() * len(dids[md]))] for _ in dids[md]]
                for md in mods}
        boots.append(stat(draw))
    lo, hi = cc.pct(boots)
    return {"est": est, "lo": lo, "hi": hi, "n_cells": len(cells),
            "n_obj": sum(len(v) for v in dids.values())}


def part_b_items(rows, meta, q2d):
    s = r5a.scores(rows, r4a.canon_raw)
    out = {}
    for md in MODS:
        qs = sorted(q for q in meta if meta[q]["modality"] == md)
        for img in IMG:
            def inter(g, img=img):
                v = [g(img, "P1"), g(img, "P0"), g("text", "P1"), g("text", "P0")]
                return None if None in v else (v[0] - v[1]) - (v[2] - v[3])
            out[(md, img)] = r4a.paired(qs, s, inter)
    return out


def part_a_items(arows, brows, meta):
    s = r5a.scores(brows, r4a.canon_raw)
    s.update(r5a.scores({k: r for k, r in arows.items()
                         if not r["channel"].startswith("probe_")}, r4a.canon_raw))
    out = {}
    for md in MODS:
        qs = sorted(q for q in meta if meta[q]["modality"] == md)
        for c in IMG:
            pc = f"{c}+ptext"
            out[(md, c)] = r4a.paired(qs, s, lambda g, pc=pc: (g("text", "P1") - g(pc, "P1"))
                                      if r4a.need(g("text", "P1"), g(pc, "P1")) else None)
    return out


def main():  # noqa: C901, PLR0912, PLR0915
    items = r4a.read_jsonl(os.path.join(R4, "items.jsonl"))
    meta = {it["question_id"]: it for it in items}
    q2d = {q: it["data_id"] for q, it in meta.items()}
    d2m = defaultdict(set)
    for it in items:
        d2m[it["data_id"]].add(it["modality"])
    assert all(len(v) == 1 for v in d2m.values()), "a data_id spans several modalities"
    alt = {q for q, it in meta.items() if "P1alt" in it["levels"]}
    blog = json.load(open(os.path.join(R5, "build_log.json")))
    n_a_expected = blog["n_conditions"]
    n_b_expected = sum(len(it["levels"]) * len(r4a.CHANNELS) for it in items)
    out = {"config": {"B_boot": cc.B_BOOT, "B_perm": cc.B_PERM, "seed": cc.SEED,
                      "cluster": "data_id",
                      "scoring": "scoring.canonical_em + raw fallback; probes: r5_common.probe_score",
                      "scale_ci": "object bootstrap stratified by modality, mean of 6 cells"},
           "models": NEW_MODELS, "part_a": {}, "part_b": {}, "scale": {}}
    rows_cache = {}
    for mk in SCALE:
        arows, a_err = r5a.load_rows(a_paths(mk))
        brows, b_err = r5a.load_rows([p for p in b_paths(mk) if os.path.exists(p)])
        rows_cache[mk] = (arows, a_err, brows, b_err)
    for mk, name in NEW_MODELS.items():
        arows, a_err, brows, b_err = rows_cache[mk]
        rev = next((r.get("model_revision") for r in list(brows.values()) + list(arows.values())),
                   None)
        if arows:
            probe = {(r["question_id"], r["channel"]): c5.probe_score(
                r.get("raw_response"), r.get("prediction"), str(r["answer"]))
                for r in arows.values() if r["channel"].startswith("probe_")}
            ma = {"name": name, "revision": rev, "n_rows": len(arows), "n_error_rows": a_err,
                  "n_expected": n_a_expected, "complete": len(arows) >= n_a_expected,
                  "n_partB_rows": len(brows), "partB_source": "results/r6/raw"}
            s = r5a.scores(brows, r4a.canon_raw)
            s.update(r5a.scores({k: r for k, r in arows.items()
                                 if not r["channel"].startswith("probe_")}, r4a.canon_raw))
            ma["main"] = {"by_modality": {}}
            for md in MODS:
                qs = sorted(q for q in meta if meta[q]["modality"] == md)
                ma["main"]["by_modality"][md] = r5a.part_a_cell(qs, s, probe, q2d)
            ma["probe_by_task"] = {}
            for pch in c5.PROBE_CHANNELS:
                byt, tot = Counter(), Counter()
                for (q, ch), v in probe.items():
                    if ch == pch:
                        t = f"{meta[q]['modality']}/{meta[q]['task']}"
                        byt[t] += v
                        tot[t] += 1
                ma["probe_by_task"][pch] = {t: round(100 * byt[t] / tot[t], 1) for t in sorted(tot)}
            out["part_a"][mk] = ma
        if brows:
            mb = {"name": name, "revision": rev, "n_rows": len(brows), "n_error_rows": b_err,
                  "n_expected": n_b_expected, "complete": len(brows) >= n_b_expected}
            s = r5a.scores(brows, r4a.canon_raw)
            mb["main"] = {"overall": 100 * sum(s.values()) / max(len(s), 1), "by_modality": {}}
            for md in MODS:
                qs = sorted(q for q in meta if meta[q]["modality"] == md)
                mb["main"]["by_modality"][md] = r4a.analyze_cell(qs, sorted(set(qs) & alt), s, q2d)
            mb["boxed_rows_by_channel"] = dict(Counter(
                r["channel"] for r in brows.values() if "\\boxed" in (r.get("raw_response") or "")))
            out["part_b"][mk] = mb
    if out["part_a"]:
        out["verdict_part_a"] = {"main": r5a.verdicts(out["part_a"], "main")}
    if out["part_b"]:
        out["verdict_part_b_r4_criterion"] = {
            "new_models_main": r4a.verdict({mk: m["main"] for mk, m in out["part_b"].items()})}
        allq = {}
        for mk in SCALE:
            if mk in out["part_b"]:
                allq[mk] = out["part_b"][mk]["main"]
                continue
            _, _, brows, _ = rows_cache[mk]
            s = r5a.scores(brows, r4a.canon_raw)
            allq[mk] = {"by_modality": {md: r4a.analyze_cell(
                sorted(q for q in meta if meta[q]["modality"] == md),
                sorted(q for q in meta if meta[q]["modality"] == md and q in alt), s, q2d)
                for md in MODS}}
        out["verdict_part_b_r4_criterion"]["qwen25_all_sizes_main"] = r4a.verdict(allq)
    # ---------------- scale summary
    for mk, size in SCALE.items():
        arows, a_err, brows, b_err = rows_cache[mk]
        sm = {"size": size, "n_partA_rows": len(arows), "n_partB_rows": len(brows),
              "partA_complete": len(arows) >= n_a_expected,
              "partB_complete": len(brows) >= n_b_expected,
              "revision": next((r.get("model_revision") for r in brows.values()), None)}
        if brows:
            bi = part_b_items(brows, meta, q2d)
            sm["interaction_mean6"] = strat_boot_mean(bi, q2d)
            cells = {f"{md}/{c}": r4a.ci(v, q2d) for (md, c), v in bi.items() if v}
            sm["interaction_cells"] = {k: {kk: v[kk] for kk in ("est", "lo", "hi")}
                                       for k, v in cells.items() if v}
            sm["n_interaction_ci_lt0"] = sum(v["hi"] < 0 for v in cells.values() if v)
            sm["n_interaction_ci_gt0"] = sum(v["lo"] > 0 for v in cells.values() if v)
            sb = r5a.scores(brows, r4a.canon_raw)
            sm["partB_overall_acc"] = 100 * sum(sb.values()) / max(len(sb), 1)
        if arows:
            ai = part_a_items(arows, brows, meta)
            sm["H_mean6"] = strat_boot_mean(ai, q2d)
            hc = {f"{md}/{c}": r4a.ci(v, q2d) for (md, c), v in ai.items() if v}
            sm["n_H_ci_gt0"] = sum(v["lo"] > 0 for v in hc.values() if v)
            sm["n_H_ci_lt0"] = sum(v["hi"] < 0 for v in hc.values() if v)
            probe = {(r["question_id"], r["channel"]): c5.probe_score(
                r.get("raw_response"), r.get("prediction"), str(r["answer"]))
                for r in arows.values() if r["channel"].startswith("probe_")}
            ro = {}
            for md in MODS:
                for pch in c5.PROBE_CHANNELS:
                    v = [x for (q, ch), x in probe.items()
                         if ch == pch and meta[q]["modality"] == md]
                    if v:
                        ro[f"{md}/{pch}"] = 100 * sum(v) / len(v)
            img_ro = [v for k, v in ro.items() if not k.endswith("probe_text")]
            txt_ro = [v for k, v in ro.items() if k.endswith("probe_text")]
            sm["readout_cells"] = ro
            sm["readout_image_range"] = [min(img_ro), max(img_ro)] if img_ro else None
            sm["readout_text_range"] = [min(txt_ro), max(txt_ro)] if txt_ro else None
        out["scale"][mk] = sm
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    # ---------------- console
    def fmt(c):
        if c is None:
            return "--"
        p = f" p={c['p']:.4f}" if "p" in c else ""
        return f"{c['est']:+6.1f} [{c['lo']:+6.1f},{c['hi']:+6.1f}]{p}"
    for mk, m in out["part_b"].items():
        print(f"\n=== PART B {m['name']} rows={m['n_rows']}/{m['n_expected']} "
              f"err={m['n_error_rows']} overall={m['main']['overall']:.1f}")
        for md in MODS:
            cell = m["main"]["by_modality"][md]
            for ch in r4a.CHANNELS:
                print(f"  {md:10s} {ch:8s} " + "  ".join(
                    f"{lv}={cell['acc'][f'{ch}/{lv}']['est']:5.1f}" for lv in r4a.LEVELS
                    if f"{ch}/{lv}" in cell["acc"]))
            for k in ("INTERACTION_textimg", "INTERACTION_native", "control_C_minus_P0_pooled"):
                print(f"     {k:28s} {fmt(cell['contrasts'][k])}")
    for mk, m in out["part_a"].items():
        print(f"\n=== PART A {m['name']} rows={m['n_rows']}/{m['n_expected']} err={m['n_error_rows']}")
        for md in MODS:
            cell = m["main"]["by_modality"][md]
            print(f"  -- {md}: read-out text={fmt(cell['readout']['probe_text'])}")
            for c in IMG:
                print(f"     {c:8s} G={fmt(cell['contrasts'][f'G_{c}'])}  "
                      f"H={fmt(cell['contrasts'][f'H_{c}'])}  "
                      f"readout={fmt(cell['readout'][f'probe_{c}'])}")
    for k, v in out.get("verdict_part_b_r4_criterion", {}).items():
        print(f"\nPART B R4 criterion [{k}]: {v['verdict']} {v['models_meeting_success_cells']}")
    for k, v in out.get("verdict_part_a", {}).items():
        print(f"PART A criterion [{k}]: panel_explains={v['panel_explains_widening']} "
              f"({v['n_cells_panel_explains']}/{v['n_cells']}); computing_cost="
              f"{v['models_meeting_computing_cost_cells']}")
    print("\n=== SCALE (Qwen2.5-VL)")
    for mk, sm in out["scale"].items():
        ro = sm.get("readout_image_range")
        print(f"  {sm['size']:8s} B={sm['n_partB_rows']} A={sm['n_partA_rows']}  "
              f"interaction={fmt(sm.get('interaction_mean6'))} "
              f"(CI<0: {sm.get('n_interaction_ci_lt0')})  H={fmt(sm.get('H_mean6'))}  "
              f"readout={'%.0f-%.0f' % tuple(ro) if ro else '--'}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
