#!/usr/bin/env python3
"""Audit-misclassification sensitivity of the expressive-suite residual gap (ADVISE H8).

Stdlib only, no inference.

    python scripts/analysis/audit_misclass.py

The residual gap is best minus worst format on questions every format encodes under the strict
v2 audit, outside near-constant templates (v2_multimodel.analyse, canonical score). If the audit
wrongly marks some worst-format pairs answerable, those questions should leave the set and the gap
is partly an information effect. How large would the error have to be?

  1  reproduce   recompute every gap and assert it equals canonical_results.json.
  2  uniform     pi_adv  = smallest share of questions whose removal erases the gap: the removed
                 questions are exactly ones the best format gets right and the worst gets wrong,
                 so pi_adv = (n10 - n01) / n = the gap itself (a floor, not an estimate).
                 pi_rand = gap / (B - a): misclassified questions are a random share pi of the
                 set and the worst format scores a on them; a = 0 and a = the no-image accuracy of
                 Qwen2.5-VL-7B (results/v2/noimage_qwen.jsonl) on the same questions.
  3  rules       the audit is deterministic: an error affects a whole (task, format) rule. For
                 each task in the set, drop its questions (as if the worst format's rule for that
                 task were wrong) and recompute the gap, re-selecting best and worst.
  4  cross-model misclassification is a property of the rendering, not the model. On the focal
                 model's discordant questions (best right, worst wrong), every other full-set
                 model's accuracy in the focal worst format, next to its no-image accuracy there.
  5  human       the v2 re-rating (human_eval_package_v2; the two sheets are identical, counted
                 once) restricted to pairs the strict audit marks answerable: illegible share by
                 format, with an exact (Clopper-Pearson) 95% upper bound.

Writes scripts/analysis/audit_misclass.json.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import canonical_rescore as cr  # noqa: E402
import review_common as rc  # noqa: E402
import v2_analysis as v2a  # noqa: E402
import v2_multimodel as mm  # noqa: E402

MODS = ["tabular", "graph"]
FULL = ["Qwen2.5-VL-7B", "Qwen2.5-VL-32B", "Qwen3-VL-8B"]
HUMAN = os.path.join(ROOT, "human_eval_package_v2")


def gap_of(EM, qs, fmts):
    qs = v2a.complete(EM, qs, fmts)
    if not qs:
        return None
    pf = {f: 100 * sum(EM[q][f] for q in qs) / len(qs) for f in fmts}
    b, w = max(pf, key=pf.get), min(pf, key=pf.get)
    return {"n": len(qs), "best": b, "worst": w, "B": pf[b], "W": pf[w], "gap": pf[b] - pf[w],
            "per_format": pf}


def betainv_upper(k, n, alpha=0.05):
    """Exact one-sided-per-tail (alpha/2) Clopper-Pearson upper bound, by bisection."""
    if k >= n:
        return 1.0

    def cdf(p):  # P(X <= k | n, p)
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
    lo, hi = k / n, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if cdf(mid) > alpha / 2:
            lo = mid
        else:
            hi = mid
    return hi


def main() -> int:
    meta = rc.load_bench()
    if any(r.get("ett_redacted") for r in meta.values()):
        sys.exit("ETT-derived items are redacted in this copy of the benchmark; rebuild them "
                 "first with scripts/data/rebuild_ett.py (see README, 'ETT-derived items').")
    q2d = {q: b["data_id"] for q, b in meta.items()}
    nc = rc.near_constant()
    cat2s = rc.v2_cats(meta, strict=True)
    C = json.load(open(os.path.join(HERE, "canonical_results.json")))["v2"]["canonical"]

    # no-image accuracy (Qwen2.5-VL-7B, question alone), canonical score
    mm.SCORER = cr.canon_raw
    rows0 = v2a.read_jsonl(os.path.join(ROOT, "results", "v2", "noimage_qwen.jsonl"))
    good0, _ = v2a.dedupe(rows0)
    noimg = {q: cr.canon_raw(r) for (q, f), r in good0.items()}

    EM, FA = {}, {}
    res = {"models": {}}
    for spec in mm.MODELS:
        m = spec["name"]
        em, _ = mm.load_em(spec["v2"], False)
        EM[m] = em
        present = {q for q in em if any(f in em[q] for f in v2a.FORMATS[meta[q]["modality"]])}
        res["models"][m] = {"subset": spec["subset"]}
        for md in MODS:
            fm = v2a.FORMATS[md]
            fax = [q for q, r in meta.items() if r["modality"] == md and q in present
                   and (md, r["task"]) not in nc and all(cat2s[q][f] in "VD" for f in fm)]
            fax = v2a.complete(em, fax, fm)
            FA[(m, md)] = fax
            g = gap_of(em, fax, fm)
            ref = C[m]["gaps"][md]["all_answerable_exclNC"]
            assert g["n"] == ref["n_q"] and abs(g["gap"] - ref["est"]) < 1e-9, (m, md, g, ref)
            b, w = g["best"], g["worst"]
            n10 = sum(1 for q in fax if em[q][b] == 1 and em[q][w] == 0)
            n01 = sum(1 for q in fax if em[q][b] == 0 and em[q][w] == 1)
            a0 = [noimg[q] for q in fax if q in noimg]
            a_noimg = 100 * sum(a0) / len(a0) if a0 else None
            rec = {"n": g["n"], "best": b, "worst": w, "B": g["B"], "W": g["W"], "gap": g["gap"],
                   "gap_lo": ref["lo"], "gap_hi": ref["hi"], "n10": n10, "n01": n01,
                   "pi_adv": 100 * (n10 - n01) / g["n"],
                   "noimg_acc": a_noimg, "noimg_n": len(a0),
                   "pi_rand_a0": 100 * g["gap"] / g["B"],
                   "pi_rand_noimg": (100 * g["gap"] / (g["B"] - a_noimg)
                                     if a_noimg is not None and g["B"] > a_noimg else None)}
            # rule-level flips: drop one task's questions, re-select best and worst
            by_task = defaultdict(list)
            for q in fax:
                by_task[meta[q]["task"]].append(q)
            drops = {}
            for t, qt in sorted(by_task.items()):
                keep = [q for q in fax if meta[q]["task"] != t]
                h = gap_of(em, keep, fm)
                drops[t] = {"n_task": len(qt), "share": 100 * len(qt) / g["n"],
                            "gap_after": h["gap"] if h else None,
                            "best_after": h["best"] if h else None,
                            "worst_after": h["worst"] if h else None,
                            "worst_minus_best_in_task": 100 * (
                                sum(em[q][w] for q in qt) - sum(em[q][b] for q in qt)) / len(qt)}
            rec["task_drops"] = drops
            ga = [d["gap_after"] for d in drops.values() if d["gap_after"] is not None]
            rec["min_gap_after_one_task_drop"] = min(ga) if ga else None
            rec["task_min"] = min(drops, key=lambda t: drops[t]["gap_after"]) if ga else None
            res["models"][m][md] = rec
    mm.SCORER = None

    # cross-model: focal discordant set, other full-set models in the focal worst format
    res["cross_model"] = {}
    for f_m in FULL:
        for md in MODS:
            r = res["models"][f_m][md]
            b, w = r["best"], r["worst"]
            D = [q for q in FA[(f_m, md)] if EM[f_m][q][b] == 1 and EM[f_m][q][w] == 0]
            out = {"focal_best": b, "focal_worst": w, "n_discordant": len(D)}
            a0 = [noimg[q] for q in D if q in noimg]
            out["noimg_acc_on_D"] = 100 * sum(a0) / len(a0) if a0 else None
            for o in FULL:
                if o == f_m:
                    continue
                qs = [q for q in D if w in EM[o].get(q, {}) and b in EM[o].get(q, {})]
                out[o] = {"n": len(qs),
                          "acc_worst_fmt": 100 * sum(EM[o][q][w] for q in qs) / len(qs),
                          "acc_best_fmt": 100 * sum(EM[o][q][b] for q in qs) / len(qs)}
            right_any = sum(1 for q in D if any(EM[o].get(q, {}).get(w) == 1
                                                 for o in FULL if o != f_m))
            out["share_D_some_other_right_in_worst"] = 100 * right_any / len(D) if D else None
            # if every discordant question that no other model answers in the worst format were
            # misclassified, remove them all and recompute the gap (best and worst re-selected)
            U = {q for q in D if not any(EM[o].get(q, {}).get(w) == 1 for o in FULL if o != f_m)}
            keep = [q for q in FA[(f_m, md)] if q not in U]
            h = gap_of(EM[f_m], keep, v2a.FORMATS[md])
            out["n_unwitnessed"] = len(U)
            out["unwitnessed_share_of_set"] = 100 * len(U) / len(FA[(f_m, md)])
            out["gap_after_removing_unwitnessed"] = h["gap"]
            out["best_worst_after"] = [h["best"], h["worst"]]
            res["cross_model"][f"{f_m}|{md}"] = out

    # human re-rating of v2 renderings, restricted to strict-audit answerable pairs
    items = [json.loads(line) for line in open(os.path.join(HUMAN, "items.jsonl")) if line.strip()]
    rate = {}
    with open(os.path.join(HUMAN, "ratings_annotator1.csv"), newline="") as fh:
        for row in csv.DictReader(fh):
            rate[row["item_id"]] = row["rating"].strip().lower()
    with open(os.path.join(HUMAN, "ratings_annotator2.csv"), newline="") as fh:
        same = all(rate.get(row["item_id"]) == row["rating"].strip().lower()
                   for row in csv.DictReader(fh))
    hum = defaultdict(Counter)
    for it in items:
        q, f = it["question_id"], it["viz_type"]
        cat = cat2s.get(q, {}).get(f)
        key = "answerable" if cat in ("V", "D") else f"cat_{cat}"
        hum[(key, it["modality"], f)][rate[it["item_id"]]] += 1
    # adjudicated legibility failures (analysis/adjudication_v2.txt): only the three ring-lattice
    # circular layouts; the other non-correct verdicts are key conventions or rater arithmetic
    LEGIBILITY_FAIL = {"V011", "V015", "V018"}
    ans_items = [it for it in items if cat2s.get(it["question_id"], {}).get(it["viz_type"])
                 in ("V", "D")]
    k_leg = sum(1 for it in ans_items if it["item_id"] in LEGIBILITY_FAIL)
    assert all(rate[i] == "incorrect" for i in LEGIBILITY_FAIL)
    tot = Counter()
    by_fmt = {}
    for (key, md, f), c in sorted(hum.items()):
        by_fmt[f"{key}|{md}|{f}"] = dict(c)
        if key == "answerable":
            tot.update(c)
    n_ans = sum(tot.values())
    k_inc = tot["incorrect"]
    res["human_v2"] = {"sheets_identical": same, "by_format": by_fmt,
                       "answerable_n": n_ans, "answerable_incorrect": k_inc,
                       "answerable_incorrect_pct": 100 * k_inc / n_ans if n_ans else None,
                       "answerable_incorrect_upper95": 100 * betainv_upper(k_inc, n_ans),
                       "answerable_illegible": k_leg,
                       "answerable_illegible_upper95": 100 * betainv_upper(k_leg, len(ans_items)),
                       "illegible_formats": sorted({it["viz_type"] for it in ans_items
                                                    if it["item_id"] in LEGIBILITY_FAIL})}
    for md in MODS + ["timeseries"]:
        c = Counter()
        for (key, mdd, f), cc in hum.items():
            if key == "answerable" and mdd == md:
                c.update(cc)
        n = sum(c.values())
        res["human_v2"][md] = {"n": n, "incorrect": c["incorrect"],
                               "upper95": 100 * betainv_upper(c["incorrect"], n) if n else None}

    with open(os.path.join(HERE, "audit_misclass.json"), "w") as fh:
        json.dump(res, fh, indent=1)

    print("uniform misclassification needed to erase the gap (% of questions)")
    print(f"  {'model':26s} {'mod':8s} {'n':>4s} {'best':>14s} {'worst':>16s} {'gap':>5s} "
          f"{'lo':>5s} {'adv':>5s} {'a=0':>5s} {'a=noimg':>8s} {'noimg':>6s}  min gap after "
          "one task dropped")
    for m, d in res["models"].items():
        for md in MODS:
            r = d[md]
            pn = r["pi_rand_noimg"]
            print(f"  {m:26s} {md:8s} {r['n']:4d} {r['best']:>14s} {r['worst']:>16s} "
                  f"{r['gap']:5.1f} {r['gap_lo']:5.1f} {r['pi_adv']:5.1f} {r['pi_rand_a0']:5.1f} "
                  f"{(pn if pn is not None else float('nan')):8.1f} "
                  f"{(r['noimg_acc'] or float('nan')):6.1f}  "
                  f"{r['min_gap_after_one_task_drop']:5.1f} ({r['task_min']})")
    print("\ncross-model check on the focal discordant set (worst-format accuracy of others)")
    for k, v in res["cross_model"].items():
        oth = "  ".join(f"{o}: worst {v[o]['acc_worst_fmt']:5.1f} best {v[o]['acc_best_fmt']:5.1f}"
                        for o in FULL if o in v)
        print(f"  {k:24s} D={v['n_discordant']:3d} noimg {v['noimg_acc_on_D'] or float('nan'):5.1f}"
              f"  someone-right {v['share_D_some_other_right_in_worst']:5.1f}  {oth}")
        print(f"  {'':24s} unwitnessed {v['n_unwitnessed']} ({v['unwitnessed_share_of_set']:.1f}% "
              f"of set); gap after removing them {v['gap_after_removing_unwitnessed']:.1f} "
              f"{v['best_worst_after']}")
    h = res["human_v2"]
    print(f"\nhuman v2 (sheets identical: {h['sheets_identical']}): answerable pairs "
          f"{h['answerable_incorrect']}/{h['answerable_n']} incorrect, upper95 "
          f"{h['answerable_incorrect_upper95']:.1f}%; adjudicated illegible "
          f"{h['answerable_illegible']}/{h['answerable_n']} ({h['illegible_formats']}), upper95 "
          f"{h['answerable_illegible_upper95']:.1f}%")
    for md in MODS + ["timeseries"]:
        x = h[md]
        print(f"  {md:10s} {x['incorrect']}/{x['n']}  upper95 {x['upper95']:.1f}%")
    for k, c in h["by_format"].items():
        print(f"  {k:40s} {c}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
