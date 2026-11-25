#!/usr/bin/env python3
"""R4 analysis: computational equivalence by intervention (design doc section 10.1).

    ./.venv/bin/python scripts/analysis/r4_analysis.py [--raw-dir results/r4/raw]

Inputs (local, results/r4/): items.jsonl, build_log.json, raw/<model>.jsonl (from
scripts/r4/r4_run.py). Scoring: scoring.canonical_em with the raw-response fallback
(canonical_rescore.canon_raw == scoring.row_score(r, "raw_response")). Per model x modality:
accuracy per (channel, level) and every contrast below with object-cluster bootstrap 95% CIs
(cluster_cis.summarize: cluster = data_id, B=5000, random.Random(0)); key contrasts also get the
object-clustered paired sign-flip permutation p (B=10000, random.Random(0)).

Contrasts (paired within question; points = percentage points):
  reading cost      text - textimg and text - native, at P0
  reasoning cost    P1 - P0, per channel
  KEY interaction   (P1 - P0)_img - (P1 - P0)_text, img in {textimg, native}
  control           C - P0, per channel and pooled over channels
  alternative       P1alt - P0 and P1alt - P1, per channel (P1alt subset only)

Pre-registered criteria:
  success: |interaction| >= 5 with CI excluding 0 in >= 1 modality for >= 2 models, AND
           |C - P0| < 2 (pooled over channels) in those model x modality cells;
  kill:    every interaction CI within [-3, +3] AND the pooled control effect is >= 50% of the
           pooled P1 effect (C - P0 >= 0.5 (P1 - P0)) in every model x modality cell.
Writes scripts/analysis/r4_results.json (aggregates only; no data values).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import cluster_cis as cc  # noqa: E402
import scoring as sc  # noqa: E402

R4 = os.path.join(ROOT, "results", "r4")
OUT = os.path.join(HERE, "r4_results.json")
MODELS = {"qwen": "Qwen2.5-VL-7B", "qwen3vl8b": "Qwen3-VL-8B", "internvl": "InternVL2.5-8B (6 tiles)"}
MODS = ["tabular", "timeseries", "graph"]
CHANNELS = ["text", "textimg", "native"]
LEVELS = ["P0", "P1", "C", "P1alt"]
IMG = ["textimg", "native"]


def read_jsonl(p):
    return [json.loads(ln) for ln in open(p, encoding="utf-8") if ln.strip()]


def canon_raw(r):
    """canonical_rescore.canon_raw."""
    return sc.row_score(r, "raw_response")


BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


def unbox(r):
    """Sensitivity scoring: a LaTeX \\boxed{X} answer (InternVL's pure-text branch emits these)
    re-parsed as X with the same parse_answer, then canonical_em. Applied to every row."""
    from src.models.response_parser import parse_answer

    raw = r.get("raw_response") or ""
    m = BOXED.findall(raw) or BOXED.findall(str(r.get("prediction", "")))
    if not m:
        return canon_raw(r)
    pred = parse_answer(raw_response=m[-1], task=r.get("task"))
    return max(canon_raw(r), sc.canonical_em(pred, m[-1], r["answer"], r.get("task")))


def load_scores(path, scorer=None):
    """{(qid, channel, level): score}; last non-error row per key."""
    scorer = scorer or canon_raw
    rows = {}
    n_err = 0
    for r in read_jsonl(path):
        if r.get("prediction") == "[ERROR]":
            n_err += 1
            continue
        rows[r["key"]] = r
    out = {(r["question_id"], r["channel"], r["level"]): scorer(r) for r in rows.values()}
    strict = {(r["question_id"], r["channel"], r["level"]): float(r.get("exact_match", 0) or 0)
              for r in rows.values()}
    toks = {(r["question_id"], r["level"]): r.get("n_prompt_text_tokens")
            for r in rows.values() if r["channel"] == "text"}
    return out, strict, toks, n_err, len(rows)


def ci(items, q2d, perm=False):
    if not items:
        return None
    s = cc.summarize(cc.clusters_from(items, q2d), perm=perm)
    o = {"est": s["est"], "lo": s["obj_ci"]["lo"], "hi": s["obj_ci"]["hi"], "n": s["n_units"],
         "n_obj": s["n_obj"]}
    if perm:
        o["p"] = s["obj_perm_p"]
    return o


def paired(qids, sc_, fn):
    """[(qid, value)] for questions where every needed cell exists; fn(get) -> value or None."""
    out = []
    for q in qids:
        def get(ch, lv, q=q):
            return sc_.get((q, ch, lv))
        v = fn(get)
        if v is not None:
            out.append((q, v))
    return out


def need(*vals):
    return None if any(v is None for v in vals) else True


def analyze_cell(qids, alt_qids, s, q2d):  # noqa: C901
    res = {"n_questions": len(qids), "n_p1alt_questions": len(alt_qids), "acc": {},
           "contrasts": {}}
    for ch in CHANNELS:
        for lv in LEVELS:
            pool = alt_qids if lv == "P1alt" else qids
            it = [(q, s[(q, ch, lv)]) for q in pool if (q, ch, lv) in s]
            if it:
                res["acc"][f"{ch}/{lv}"] = ci(it, q2d)
    C = res["contrasts"]

    def diff(a, b):
        return lambda g: (g(*a) - g(*b)) if need(g(*a), g(*b)) else None
    for img in IMG:
        C[f"reading_text_minus_{img}_P0"] = ci(paired(qids, s, diff(("text", "P0"),
                                                                    (img, "P0"))), q2d, perm=True)
    for ch in CHANNELS:
        C[f"reasoning_P1_minus_P0_{ch}"] = ci(paired(qids, s, diff((ch, "P1"), (ch, "P0"))), q2d,
                                              perm=True)
        C[f"control_C_minus_P0_{ch}"] = ci(paired(qids, s, diff((ch, "C"), (ch, "P0"))), q2d,
                                           perm=True)
        C[f"alt_P1alt_minus_P0_{ch}"] = ci(paired(alt_qids, s, diff((ch, "P1alt"), (ch, "P0"))),
                                           q2d, perm=True)
        C[f"alt_P1alt_minus_P1_{ch}"] = ci(paired(alt_qids, s, diff((ch, "P1alt"), (ch, "P1"))),
                                           q2d, perm=True)
    for img in IMG:
        def inter(g, img=img):
            v = [g(img, "P1"), g(img, "P0"), g("text", "P1"), g("text", "P0")]
            if None in v:
                return None
            return (v[0] - v[1]) - (v[2] - v[3])
        C[f"INTERACTION_{img}"] = ci(paired(qids, s, inter), q2d, perm=True)

        def inter_alt(g, img=img):
            v = [g(img, "P1alt"), g(img, "P0"), g("text", "P1alt"), g("text", "P0")]
            if None in v:
                return None
            return (v[0] - v[1]) - (v[2] - v[3])
        C[f"interaction_P1alt_{img}"] = ci(paired(alt_qids, s, inter_alt), q2d, perm=True)

    def pooled(lv):
        def f(g):
            v = [(g(ch, lv), g(ch, "P0")) for ch in CHANNELS]
            if any(a is None or b is None for a, b in v):
                return None
            return sum(a - b for a, b in v) / len(v)
        return f
    C["control_C_minus_P0_pooled"] = ci(paired(qids, s, pooled("C")), q2d, perm=True)
    C["reasoning_P1_minus_P0_pooled"] = ci(paired(qids, s, pooled("P1")), q2d, perm=True)
    return res


def per_task(qids, meta, s):
    out = {}
    by = defaultdict(list)
    for q in qids:
        by[meta[q]["task"]].append(q)
    for t, qs in sorted(by.items()):
        row = {"n": len(qs)}
        for ch in CHANNELS:
            for lv in ("P0", "P1", "C"):
                v = [s[(q, ch, lv)] for q in qs if (q, ch, lv) in s]
                if v:
                    row[f"{ch}/{lv}"] = 100 * sum(v) / len(v)
        out[t] = row
    return out


def verdict(results):
    """Pre-registered success / kill evaluation."""
    succ_models = {}
    all_within3 = True
    ctrl_large_all = True
    detail = []
    for mk, mres in results.items():
        cells = []
        for md in MODS:
            cell = mres["by_modality"].get(md)
            if not cell:
                continue
            C = cell["contrasts"]
            ctrl = C["control_C_minus_P0_pooled"]
            p1 = C["reasoning_P1_minus_P0_pooled"]
            for img in IMG:
                x = C[f"INTERACTION_{img}"]
                if x is None:
                    continue
                if not (x["lo"] >= -3 and x["hi"] <= 3):
                    all_within3 = False
                sig = abs(x["est"]) >= 5 and (x["lo"] > 0 or x["hi"] < 0)
                ok_ctrl = ctrl is not None and abs(ctrl["est"]) < 2
                detail.append({"model": mk, "modality": md, "image_channel": img,
                               "interaction": x["est"], "lo": x["lo"], "hi": x["hi"],
                               "p": x.get("p"), "abs_ge5_ci_excl0": sig,
                               "control_pooled": ctrl["est"] if ctrl else None,
                               "control_ok": ok_ctrl})
                if sig and ok_ctrl:
                    cells.append(f"{md}/{img}")
            if ctrl is not None and p1 is not None:
                if not (p1["est"] != 0 and ctrl["est"] >= 0.5 * p1["est"]):
                    ctrl_large_all = False
        succ_models[mk] = sorted(set(cells))
    n_succ = sum(1 for v in succ_models.values() if v)
    success = n_succ >= 2
    kill = all_within3 and ctrl_large_all
    ctrl_all = [abs(c["control_pooled"]) < 2 for c in detail if c["control_pooled"] is not None]
    return {"success": success, "kill": kill,
            "verdict": "SUCCESS" if success else ("KILL" if kill else "INCONCLUSIVE (neither)"),
            "models_meeting_success_cells": succ_models, "n_models_success": n_succ,
            "all_interaction_cis_within_pm3": all_within3,
            "control_ge_half_p1_in_every_cell": ctrl_large_all,
            "control_pooled_lt2_in_every_cell": all(ctrl_all) if ctrl_all else None,
            "cells": detail}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=os.path.join(R4, "raw"))
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    items = read_jsonl(os.path.join(R4, "items.jsonl"))
    meta = {it["question_id"]: it for it in items}
    q2d = {q: it["data_id"] for q, it in meta.items()}
    blog = json.load(open(os.path.join(R4, "build_log.json")))
    alt = {q for q, it in meta.items() if "P1alt" in it["levels"]}
    out = {"config": {"B_boot": cc.B_BOOT, "B_perm": cc.B_PERM, "seed": cc.SEED,
                      "cluster": "data_id", "scoring": "scoring.canonical_em + raw fallback"},
           "items": {"n": len(items),
                     "by_modality_task": {md: dict(sorted(Counter(
                         it["task"] for it in items if it["modality"] == md).items()))
                         for md in MODS},
                     "p1alt_by_modality_task": {md: dict(sorted(Counter(
                         it["task"] for it in items if it["modality"] == md
                         and it["question_id"] in alt).items())) for md in MODS},
                     "n_objects": len(set(q2d.values())),
                     "sources": dict(Counter(it["source"] for it in items))},
           "build": {k: blog.get(k) for k in ("pool", "feasible", "allocation",
                                              "p1alt_allocation", "drop_reasons", "font",
                                              "max_height", "height_max",
                                              "c_over_p1_char_ratio", "sanity_overall",
                                              "sanity_by_task")},
           "models": {}}
    for mk, name in MODELS.items():
        p = os.path.join(a.raw_dir, f"{mk}.jsonl")
        if not os.path.exists(p):
            continue
        s, strict, toks, n_err, n_rows = load_scores(p)
        expected = sum(len(it["levels"]) * len(CHANNELS) for it in items)
        mres = {"name": name, "n_rows": n_rows, "n_error_rows": n_err,
                "n_expected": expected, "complete": n_rows >= expected, "by_modality": {},
                "per_task": {},
                "strict_vs_canonical_overall": {
                    "strict": 100 * sum(strict.values()) / max(len(strict), 1),
                    "canonical": 100 * sum(s.values()) / max(len(s), 1)}}
        for md in MODS:
            qs = sorted(q for q in meta if meta[q]["modality"] == md)
            mres["by_modality"][md] = analyze_cell(qs, sorted(set(qs) & alt), s, q2d)
            mres["per_task"][md] = per_task(qs, meta, s)
        # prompt-length matching in the text channel: added tokens of C vs P1 over P0
        add = defaultdict(list)
        for q in meta:
            t0 = toks.get((q, "P0"))
            for lv in ("P1", "C", "P1alt"):
                t = toks.get((q, lv))
                if t0 is not None and t is not None:
                    add[lv].append(t - t0)
        ratio = sorted((toks[(q, "C")] - toks[(q, "P0")]) / (toks[(q, "P1")] - toks[(q, "P0")])
                       for q in meta if all(toks.get((q, lv)) is not None
                                            for lv in ("P0", "P1", "C"))
                       and toks[(q, "P1")] != toks[(q, "P0")])
        mres["added_text_tokens"] = {
            lv: {"mean": sum(v) / len(v), "n": len(v)} for lv, v in add.items() if v}
        if ratio:
            mres["added_tokens_C_over_P1"] = {"median": ratio[len(ratio) // 2],
                                              "p05": ratio[len(ratio) // 20],
                                              "p95": ratio[-len(ratio) // 20 - 1]}
        sb, _, _, _, _ = load_scores(p, unbox)
        rows_all = read_jsonl(p)
        mres["boxed_rows_by_channel"] = dict(Counter(
            r["channel"] for r in rows_all if "\\boxed" in (r.get("raw_response") or "")))
        sens = {"overall": 100 * sum(sb.values()) / max(len(sb), 1), "by_modality": {}}
        for md in MODS:
            qs = sorted(q for q in meta if meta[q]["modality"] == md)
            cell = analyze_cell(qs, sorted(set(qs) & alt), sb, q2d)
            sens["by_modality"][md] = {"acc": cell["acc"], "contrasts": {
                k: v for k, v in cell["contrasts"].items()
                if k.startswith(("INTERACTION", "reading", "reasoning", "control_C_minus_P0_pooled"))}}
        mres["sensitivity_unboxed"] = sens
        out["models"][mk] = mres
    out["preregistered"] = verdict(out["models"]) if out["models"] else None
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    # ---------------------------------------------------------------- console summary
    def fmt(c):
        if c is None:
            return "--"
        p = f" p={c['p']:.4f}" if "p" in c else ""
        return f"{c['est']:+6.1f} [{c['lo']:+6.1f},{c['hi']:+6.1f}]{p}"
    for mk, m in out["models"].items():
        print(f"\n=== {m['name']}  rows={m['n_rows']}/{m['n_expected']} errors={m['n_error_rows']}")
        for md in MODS:
            cell = m["by_modality"][md]
            print(f"  -- {md} (n={cell['n_questions']}, P1alt n={cell['n_p1alt_questions']})")
            for ch in CHANNELS:
                print("     " + ch.ljust(8) + "  ".join(
                    f"{lv}={cell['acc'][f'{ch}/{lv}']['est']:5.1f}"
                    for lv in LEVELS if f"{ch}/{lv}" in cell["acc"]))
            for k, v in cell["contrasts"].items():
                if k.startswith(("INTER", "reading", "reasoning", "control")):
                    print(f"     {k:34s} {fmt(v)}")
    if out["preregistered"]:
        pr = out["preregistered"]
        print(f"\nPRE-REGISTERED VERDICT: {pr['verdict']}  (success models: "
              f"{pr['models_meeting_success_cells']})")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
