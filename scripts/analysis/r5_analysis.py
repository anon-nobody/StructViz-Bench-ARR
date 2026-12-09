#!/usr/bin/env python3
"""R5 analysis: limits of R4 (panel-reading confound; model coverage).

    ./.venv/bin/python scripts/analysis/r5_analysis.py

Inputs (local): results/r4/items.jsonl, results/r4/raw/<m>.jsonl (R4 models), results/r5/raw/
<m>.A*.jsonl (Part A), results/r5/raw/<m>.B*.jsonl (Part B = all R4 conditions, new models),
results/r5/build_log.json. Several files per model/part (shards, reverse workers) are merged;
the last non-error row per key wins.

Part A, per model x modality x image channel c in {textimg, native} (points, paired within
question): G = text_P1 - c_P1 and H = text_P1 - (c+ptext)_P1 with object-cluster bootstrap CIs
(cluster = data_id, B=5000, random.Random(0)) and sign-flip p (B=10000); panel cost
(c+ptext)_P1 - c_P1; hybrid control (c+ptext)_C - c_P0; read-out accuracy of the panel probe.
Part B: the R4 table quantities via scripts/analysis/r4_analysis.analyze_cell and the R4
pre-registered criterion (r4_analysis.verdict) for the new models and for all six models.
Scoring as r4_analysis
(canonical_em + raw fallback); InternVL-family models also with the unboxed sensitivity.
The pre-registered block already in r5_results.json is kept verbatim.
Writes scripts/analysis/r5_results.json (aggregates only; no data values).
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import r4_analysis as r4a  # noqa: E402

R4 = os.path.join(ROOT, "results", "r4")
R5 = os.path.join(ROOT, "results", "r5")
OUT = os.path.join(HERE, "r5_results.json")
MODELS = {"qwen": "Qwen2.5-VL-7B", "qwen3vl8b": "Qwen3-VL-8B",
          "internvl": "InternVL2.5-8B (6 tiles)", "qwen32b-hf": "Qwen2.5-VL-32B",
          "internvl2-8b": "InternVL2-8B (6 tiles)", "llava-ov": "LLaVA-OneVision-Qwen2-7B"}
R4_MODELS = ("qwen", "qwen3vl8b", "internvl")
NEW_MODELS = ("qwen32b-hf", "internvl2-8b", "llava-ov")
INTERNVL_FAMILY = ("internvl", "internvl2-8b")
MODS, IMG = r4a.MODS, r4a.IMG
read_jsonl = r4a.read_jsonl


def load_rows(paths):
    rows, n_err = {}, 0
    for p in paths:
        for r in read_jsonl(p):
            if r.get("prediction") == "[ERROR]":
                n_err += 1
                continue
            rows[r["key"]] = r
    return rows, n_err


def scores(rows, scorer):
    return {(r["question_id"], r["channel"], r["level"]): scorer(r) for r in rows.values()}


def b_paths(mk):
    if mk in R4_MODELS:
        return [os.path.join(R4, "raw", f"{mk}.jsonl")]
    return sorted(glob.glob(os.path.join(R5, "raw", f"{mk}.B*.jsonl")))


def a_paths(mk):
    return sorted(glob.glob(os.path.join(R5, "raw", f"{mk}.A*.jsonl")))


def part_a_cell(qids, s, probe, q2d):
    """s: {(qid, channel, level): score} over R4 + Part A rows; probe: {(qid, channel): 0/1}."""
    out = {"n_questions": len(qids), "acc": {}, "contrasts": {}, "readout": {}}

    def acc(ch, lv):
        return r4a.ci([(q, s[(q, ch, lv)]) for q in qids if (q, ch, lv) in s], q2d)

    out["acc"]["text/P1"] = acc("text", "P1")
    out["acc"]["text/P0"] = acc("text", "P0")
    for c in IMG:
        pc = f"{c}+ptext"
        for ch, lv in ((c, "P1"), (c, "P0"), (c, "C"), (pc, "P1"), (pc, "C")):
            out["acc"][f"{ch}/{lv}"] = acc(ch, lv)

        def d(a, b):
            return r4a.ci(r4a.paired(qids, s, lambda g: (g(*a) - g(*b))
                                     if r4a.need(g(*a), g(*b)) else None), q2d, perm=True)
        out["contrasts"][f"G_{c}"] = d(("text", "P1"), (c, "P1"))
        out["contrasts"][f"H_{c}"] = d(("text", "P1"), (pc, "P1"))
        out["contrasts"][f"panelcost_{c}"] = d((pc, "P1"), (c, "P1"))
        out["contrasts"][f"hybrid_control_{c}"] = d((pc, "C"), (c, "P0"))
        out["contrasts"][f"ptext_gain_{c}"] = d((pc, "P1"), (c, "P0"))
    for pch in ("probe_text", "probe_textimg", "probe_native"):
        it = [(q, probe[(q, pch)]) for q in qids if (q, pch) in probe]
        out["readout"][pch] = r4a.ci(it, q2d) if it else None
    return out


def verdicts(part_a, scorer_key):
    cells, n_explain = [], 0
    remains_models = {}
    for mk, m in part_a.items():
        hits = []
        for md in MODS:
            cell = m[scorer_key]["by_modality"].get(md)
            if not cell:
                continue
            for c in IMG:
                G, H = cell["contrasts"][f"G_{c}"], cell["contrasts"][f"H_{c}"]
                ro = cell["readout"].get(f"probe_{c}")
                if G is None or H is None:
                    continue
                explain = H["est"] <= 0.25 * G["est"] and H["lo"] <= 0 <= H["hi"]
                remain = H["est"] >= 5 and H["lo"] > 0
                ro_ok = ro is not None and ro["est"] >= 90
                n_explain += explain
                cells.append({"model": mk, "modality": md, "image_channel": c,
                              "G": G["est"], "H": H["est"], "H_lo": H["lo"], "H_hi": H["hi"],
                              "H_p": H.get("p"), "readout": ro["est"] if ro else None,
                              "panel_explains": explain, "H_ge5_ci_excl0": remain,
                              "readout_ge90": ro_ok})
                if remain and ro_ok:
                    hits.append(f"{md}/{c}")
        remains_models[mk] = hits
    n_rem = sum(1 for v in remains_models.values() if v)
    return {"n_cells": len(cells), "n_cells_panel_explains": n_explain,
            "panel_explains_widening": bool(cells) and n_explain > len(cells) / 2,
            "computing_cost_remains": n_rem >= 2,
            "models_meeting_computing_cost_cells": remains_models,
            "n_models_computing_cost": n_rem,
            "n_cells_H_ge5_ci_excl0": sum(c["H_ge5_ci_excl0"] for c in cells),
            "n_cells_H_ge5_ci_excl0_readout_lt90": sum(
                c["H_ge5_ci_excl0"] and not c["readout_ge90"] for c in cells),
            "cells": cells}


def main():  # noqa: C901, PLR0912, PLR0915
    items = read_jsonl(os.path.join(R4, "items.jsonl"))
    meta = {it["question_id"]: it for it in items}
    q2d = {q: it["data_id"] for q, it in meta.items()}
    alt = {q for q, it in meta.items() if "P1alt" in it["levels"]}
    try:
        prev = json.load(open(OUT))
    except (OSError, json.JSONDecodeError):
        prev = {}
    blog = json.load(open(os.path.join(R5, "build_log.json")))
    out = {"preregistered": prev.get("preregistered"),
           "config": {"B_boot": r4a.cc.B_BOOT, "B_perm": r4a.cc.B_PERM, "seed": r4a.cc.SEED,
                      "cluster": "data_id",
                      "scoring": "scoring.canonical_em + raw fallback; probes: r5_common.probe_score"},
           "build": {k: v for k, v in blog.items() if k != "probe_skipped_qids"},
           "part_a": {}, "part_b": {}}
    n_a_expected = blog["n_conditions"]
    n_b_expected = sum(len(it["levels"]) * len(r4a.CHANNELS) for it in items)
    sys.path.insert(0, os.path.join(ROOT, "scripts", "r5"))
    import r5_common as c5

    for mk, name in MODELS.items():
        ap, bp = a_paths(mk), b_paths(mk)
        bp = [p for p in bp if os.path.exists(p)]
        if not ap and not bp:
            continue
        arows, a_err = load_rows(ap)
        brows, b_err = load_rows(bp)
        scorers = {"main": r4a.canon_raw}
        if mk in INTERNVL_FAMILY:
            scorers["unboxed"] = r4a.unbox
        # ---------------- Part A
        if arows:
            probe = {(r["question_id"], r["channel"]): c5.probe_score(
                r.get("raw_response"), r.get("prediction"), str(r["answer"]))
                for r in arows.values() if r["channel"].startswith("probe_")}
            ma = {"name": name, "n_rows": len(arows), "n_error_rows": a_err,
                  "n_expected": n_a_expected, "complete": len(arows) >= n_a_expected,
                  "n_partB_rows": len(brows),
                  "partB_source": "results/r4/raw" if mk in R4_MODELS else "results/r5/raw"}
            for sk, fn in scorers.items():
                s = scores(brows, fn)
                s.update(scores({k: r for k, r in arows.items()
                                 if not r["channel"].startswith("probe_")}, fn))
                ma[sk] = {"by_modality": {}}
                for md in MODS:
                    qs = sorted(q for q in meta if meta[q]["modality"] == md)
                    ma[sk]["by_modality"][md] = part_a_cell(qs, s, probe, q2d)
            ma["probe_by_task"] = {}
            for pch in ("probe_text", "probe_textimg", "probe_native"):
                byt = Counter()
                tot = Counter()
                for (q, ch), v in probe.items():
                    if ch == pch:
                        t = f"{meta[q]['modality']}/{meta[q]['task']}"
                        byt[t] += v
                        tot[t] += 1
                ma["probe_by_task"][pch] = {t: round(100 * byt[t] / tot[t], 1) for t in sorted(tot)}
            out["part_a"][mk] = ma
        # ---------------- Part B (new models)
        if mk in NEW_MODELS and brows:
            mb = {"name": name, "n_rows": len(brows), "n_error_rows": b_err,
                  "n_expected": n_b_expected, "complete": len(brows) >= n_b_expected,
                  "revision": next(iter(brows.values())).get("model_revision")}
            for sk, fn in scorers.items():
                s = scores(brows, fn)
                mb[sk] = {"overall": 100 * sum(s.values()) / max(len(s), 1), "by_modality": {}}
                for md in MODS:
                    qs = sorted(q for q in meta if meta[q]["modality"] == md)
                    mb[sk]["by_modality"][md] = r4a.analyze_cell(qs, sorted(set(qs) & alt), s, q2d)
            mb["boxed_rows_by_channel"] = dict(Counter(
                r["channel"] for r in brows.values() if "\\boxed" in (r.get("raw_response") or "")))
            out["part_b"][mk] = mb
    # ---------------- verdicts
    out["verdict_part_a"] = {"main": verdicts(out["part_a"], "main")}
    if any("unboxed" in m for m in out["part_a"].values()):
        mixed = {mk: {"main": m.get("unboxed", m["main"])} for mk, m in out["part_a"].items()}
        out["verdict_part_a"]["internvl_unboxed"] = verdicts(mixed, "main")
    if out["part_b"]:
        out["verdict_part_b_r4_criterion"] = {
            "main": r4a.verdict({mk: m["main"] for mk, m in out["part_b"].items()})}
        mixed = {mk: m.get("unboxed", m["main"]) for mk, m in out["part_b"].items()}
        out["verdict_part_b_r4_criterion"]["internvl_unboxed"] = r4a.verdict(mixed)
        # Same criterion over all six models (R4's three recomputed from results/r4/raw).
        for sk in ("main", "internvl_unboxed"):
            allm = {}
            for mk in R4_MODELS:
                rows, _ = load_rows(b_paths(mk))
                f = r4a.unbox if (sk != "main" and mk in INTERNVL_FAMILY) else r4a.canon_raw
                s = scores(rows, f)
                allm[mk] = {"by_modality": {md: r4a.analyze_cell(
                    sorted(q for q in meta if meta[q]["modality"] == md),
                    sorted(q for q in meta if meta[q]["modality"] == md and q in alt), s, q2d)
                    for md in MODS}}
            for mk, m in out["part_b"].items():
                allm[mk] = m["main"] if sk == "main" else m.get("unboxed", m["main"])
            out["verdict_part_b_r4_criterion"][f"all_six_{sk}"] = r4a.verdict(allm)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    # ---------------- console
    def fmt(c):
        if c is None:
            return "--"
        p = f" p={c['p']:.4f}" if "p" in c else ""
        return f"{c['est']:+6.1f} [{c['lo']:+6.1f},{c['hi']:+6.1f}]{p}"
    for mk, m in out["part_a"].items():
        print(f"\n=== PART A {m['name']} rows={m['n_rows']}/{m['n_expected']} err={m['n_error_rows']}"
              f" partB rows={m['n_partB_rows']}")
        for md in MODS:
            cell = m["main"]["by_modality"][md]
            a = cell["acc"]
            print(f"  -- {md}: text P1={a['text/P1']['est'] if a['text/P1'] else float('nan'):.1f}"
                  f"  read-out text={fmt(cell['readout']['probe_text'])}")
            for c in IMG:
                g = lambda k: a[k]["est"] if a.get(k) else float("nan")  # noqa: E731
                print(f"     {c:8s} P1={g(f'{c}/P1'):5.1f} +ptextP1={g(f'{c}+ptext/P1'):5.1f} "
                      f"P0={g(f'{c}/P0'):5.1f} +ptextC={g(f'{c}+ptext/C'):5.1f}  "
                      f"readout={fmt(cell['readout'][f'probe_{c}'])}")
                for k in ("G", "H", "panelcost", "hybrid_control"):
                    print(f"        {k:15s} {fmt(cell['contrasts'][f'{k}_{c}'])}")
    for k, v in out["verdict_part_a"].items():
        print(f"\nPART A verdict [{k}]: panel_explains={v['panel_explains_widening']} "
              f"({v['n_cells_panel_explains']}/{v['n_cells']} cells); computing_cost_remains="
              f"{v['computing_cost_remains']} {v['models_meeting_computing_cost_cells']}")
    for mk, m in out["part_b"].items():
        print(f"\n=== PART B {m['name']} rows={m['n_rows']}/{m['n_expected']} err={m['n_error_rows']}")
        for md in MODS:
            cell = m["main"]["by_modality"][md]
            for ch in r4a.CHANNELS:
                print(f"  {md:10s} {ch:8s} " + "  ".join(
                    f"{lv}={cell['acc'][f'{ch}/{lv}']['est']:5.1f}" for lv in r4a.LEVELS
                    if f"{ch}/{lv}" in cell["acc"]))
            for k in ("INTERACTION_textimg", "INTERACTION_native", "control_C_minus_P0_pooled"):
                print(f"     {k:28s} {fmt(cell['contrasts'][k])}")
    for k, v in out.get("verdict_part_b_r4_criterion", {}).items():
        print(f"\nPART B R4 criterion [{k}]: {v['verdict']} {v['models_meeting_success_cells']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
