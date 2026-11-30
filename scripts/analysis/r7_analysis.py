#!/usr/bin/env python3
"""R7: ChartQA line charts (human questions) re-rendered as time series -- scoring.

Reads results/r7/r7_items.jsonl (scripts/r7/r7_build.py) and the predictions
results/r7/raw/pred_<model>_<set>.jsonl (scripts/r7/r7_launch.sh -> eval_local_suite.py).
Conventions as the ChartQA table analysis (scripts/analysis/chartqa_score.py): relaxed accuracy
(chartqa_score.relaxed_correct on the stored ``prediction``), cluster = chart (data_id),
chart-cluster bootstrap B=5000 and sign-flip permutation B=10000 with random.Random(0)
(cluster_cis via chartqa_score.summ); complete questions only (all six formats present and
non-error). Selection-corrected gap: review_acl_r3_stats.selection_corrected (2000 random chart
splits, best/worst chosen on one half and measured on the other; cross-fitted mean with split
percentiles, plus crossfit_boot sampling CI).

Per model and subset (no_visual_reference = main, all, no_visual_reference_excl_pew, and two
sensitivity subsets for the original-vs-rerendering contrast: no_visual_reference_table_complete =
charts whose released table has as many time steps as the original has plotted x positions
(ChartQA annotation models[*].x; OWID/OECD tables often keep only labelled ticks), and
no_visual_reference_answer_in_table = gold answer is a table value/label (within 5%)).
Format comparisons among the re-renderings are primary (all from the same table); original minus
best re-rendering is confounded by table completeness and reported with the sensitivity subsets.
  * accuracy per format (line_plot, heatmap, text_only; gaf, recurrence_plot; original_chart);
  * best-worst gap over the three non-lossy renderings (naive, CI, p; cross-fitted);
  * flip rate over the three renderings, and over the three + original;
  * original minus best rendering and minus line_plot (CI, p);
  * lossy vs line plot: gaf - line_plot, recurrence_plot - line_plot (CI, p);
  * consistency check: original_chart predictions vs the earlier ChartQA table run on the same
    question ids (results/review/chartqa/pred_<model>_chartqa.jsonl), share identical.

    .venv/bin/python scripts/analysis/r7_analysis.py [--set full|dry]
Writes scripts/analysis/r7_results.json (or r7_results_dry.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import chartqa_score as cq  # noqa: E402
import review_acl_r3_stats as r3  # noqa: E402
from cluster_cis import clusters_from  # noqa: E402

MAIN = ["line_plot", "heatmap", "text_only"]
LOSSY = ["gaf", "recurrence_plot"]
ORIG = "original_chart"
ALL = [*MAIN, *LOSSY, ORIG]
MODELS = {"qwen": "Qwen2.5-VL-7B", "qwen3vl8b": "Qwen3-VL-8B", "qwen32b-hf": "Qwen2.5-VL-32B"}
OLD_PRED = ROOT / "results/review/chartqa/pred_{}_chartqa.jsonl"
ANN_DIR = ROOT / "data/external/chartqa/test/annotations"


def table_complete(item: dict) -> bool:
    """True iff the released table has at least as many time steps as the original chart has
    plotted x positions (max len of annotation models[*].x). OWID/OECD tables often keep only
    the labelled x ticks; charts without point annotations count as not verified (False)."""
    stem = item["metadata"]["imgname"].rsplit(".", 1)[0]
    ann = json.loads((ANN_DIR / f"{stem}.json").read_text())
    nx = max((len(m.get("x") or []) for m in ann.get("models", [])), default=0)
    return 0 < nx <= item["metadata"]["n_timesteps"]


def contrast(sc: dict, q2d: dict, qs: list[str], a: str, b: str) -> dict:
    return cq.summ(clusters_from(((q, sc[q][a] - sc[q][b]) for q in qs), q2d), perm=True)


def analyse(sc: dict, q2d: dict, qs: list[str]) -> dict:
    res: dict = {"n_questions": len(qs), "n_charts": len({q2d[q] for q in qs})}
    if not qs:
        return res
    res["per_format"] = {v: cq.summ(clusters_from(((q, sc[q][v]) for q in qs), q2d))
                         for v in ALL}
    pf = res["per_format"]
    best = max(MAIN, key=lambda v: pf[v]["est"])
    worst = min(MAIN, key=lambda v: pf[v]["est"])
    res["best_main"], res["worst_main"] = best, worst
    res["gap_main"] = contrast(sc, q2d, qs, best, worst)
    sel = r3.selection_corrected(sc, qs, MAIN, q2d)
    res["gap_main_crossfit"] = {"split_half": sel["split_half"],
                                "crossfit_boot": sel["crossfit_boot"],
                                "reselect_boot": sel["reselect_boot"]}
    res["flip_main"] = cq.summ(clusters_from(
        ((q, int(len({sc[q][v] for v in MAIN}) > 1)) for q in qs), q2d))
    res["flip_main_plus_original"] = cq.summ(clusters_from(
        ((q, int(len({sc[q][v] for v in [*MAIN, ORIG]}) > 1)) for q in qs), q2d))
    res["original_minus_best_main"] = contrast(sc, q2d, qs, ORIG, best)
    res["original_minus_line_plot"] = contrast(sc, q2d, qs, ORIG, "line_plot")
    for v in LOSSY:
        res[f"{v}_minus_line_plot"] = contrast(sc, q2d, qs, v, "line_plot")
    b5 = max(MAIN + LOSSY, key=lambda v: pf[v]["est"])
    w5 = min(MAIN + LOSSY, key=lambda v: pf[v]["est"])
    res["gap_all5"] = {"best": b5, "worst": w5, **contrast(sc, q2d, qs, b5, w5)}
    return res


def old_original_check(model: str, rows: dict, items: dict) -> dict | None:
    path = Path(str(OLD_PRED).format(model))
    if not path.exists():
        return None
    old = {r["question_id"]: r for r in cq.read_jsonl(path) if r.get("viz_type") == ORIG
           and str(r.get("prediction")) != "[ERROR]"}
    common = [q for q in old if (q, ORIG) in rows]
    same = sum(str(old[q]["prediction"]) == str(rows[(q, ORIG)]["prediction"]) for q in common)
    acc_old = sum(cq.relaxed_correct(str(old[q]["prediction"]), items[q]["answer"])
                  for q in common)
    acc_new = sum(cq.relaxed_correct(str(rows[(q, ORIG)]["prediction"]), items[q]["answer"])
                  for q in common)
    return {"file": str(path.relative_to(ROOT)), "n_common": len(common),
            "identical_prediction": same,
            "relaxed_acc_old": 100 * acc_old / len(common) if common else None,
            "relaxed_acc_new": 100 * acc_new / len(common) if common else None}


def score_model(path: Path, model: str, items: dict, q2d: dict) -> dict:
    rows_all = cq.read_jsonl(path)
    rows: dict = {}
    n_err = 0
    for r in rows_all:
        if str(r.get("prediction")) == "[ERROR]" or r.get("error"):
            n_err += 1
            continue
        if r.get("question_id") in items:
            rows[(r["question_id"], r["viz_type"])] = r
    qids = sorted({q for q, _ in rows})
    complete = [q for q in qids if all((q, v) in rows for v in ALL)]
    sc = {q: {v: int(cq.relaxed_correct(str(rows[(q, v)].get("prediction", "")),
                                        str(items[q]["answer"]))) for v in ALL}
          for q in complete}
    md = {q: items[q]["metadata"] for q in complete}
    subsets = {
        "no_visual_reference": [q for q in complete if not md[q]["visual_reference"]],
        "all": complete,
        "no_visual_reference_excl_pew": [q for q in complete if not md[q]["visual_reference"]
                                         and md[q]["chartqa_source"] != "pew"],
        # sensitivity for original-vs-rerendering: re-renderings hold all plotted data
        "no_visual_reference_table_complete": [q for q in complete
                                               if not md[q]["visual_reference"]
                                               and table_complete(items[q])],
        "no_visual_reference_answer_in_table": [q for q in complete
                                                if not md[q]["visual_reference"]
                                                and md[q]["answer_in_table"]],
    }
    out = {"file": str(path.relative_to(ROOT)), "model_name": MODELS.get(model, model),
           "n_rows": len(rows_all), "n_error_rows": n_err, "n_questions_seen": len(qids),
           "n_complete": len(complete),
           "model_id": next((r.get("model_id") for r in rows.values()), None),
           "model_revision": next((r.get("model_revision") for r in rows.values()), None),
           "prompt_sha256": sorted({str(r.get("prompt_sha256")) for r in rows.values()})[:3]}
    out["subsets"] = {k: analyse(sc, q2d, qs) for k, qs in subsets.items()}
    by_src: dict = {}
    for src in sorted({md[q]["chartqa_source"] for q in complete}):
        qs = subsets["no_visual_reference"]
        qs = [q for q in qs if md[q]["chartqa_source"] == src]
        by_src[src] = {"n": len(qs), **{v: 100 * sum(sc[q][v] for q in qs) / len(qs)
                                         for v in ALL}} if qs else {"n": 0}
    out["per_source_no_visual_reference"] = by_src
    out["original_vs_earlier_chartqa_run"] = old_original_check(model, rows, items)
    return out


def fmt_ci(s: dict) -> str:
    return f"{s['est']:5.1f} [{s['ci']['lo']:5.1f},{s['ci']['hi']:5.1f}]"


def fmt_d(s: dict) -> str:
    return (f"{s['est']:+5.1f} [{s['ci']['lo']:+5.1f},{s['ci']['hi']:+5.1f}] "
            f"p={s['perm_p']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="full", choices=["full", "dry"])
    args = ap.parse_args()
    items = {r["question_id"]: r for r in cq.read_jsonl(ROOT / "results/r7/r7_items.jsonl")}
    q2d = {q: r["data_id"] for q, r in items.items()}
    build = json.loads((ROOT / "results/r7/build_counts.json").read_text())
    results = {}
    for model in MODELS:
        path = ROOT / f"results/r7/raw/pred_{model}_{args.set}.jsonl"
        if path.exists():
            results[model] = score_model(path, model, items, q2d)
    meta = [r["metadata"] for r in items.values()]
    payload = {
        "set": args.set, "n_items": len(items), "n_charts": len(set(q2d.values())),
        "build_counts": {k: v for k, v in build.items() if k != "dry_questions"},
        "items_by_source": dict(Counter(m["chartqa_source"] for m in meta)),
        "answer_in_table_by_source": {s: sum(m["answer_in_table"] for m in meta
                                             if m["chartqa_source"] == s)
                                      for s in sorted({m["chartqa_source"] for m in meta})},
        "table_complete_charts": sum(table_complete(r) for r in
                                     {r["data_id"]: r for r in items.values()}.values()),
        "models": results}
    out = HERE / ("r7_results.json" if args.set == "full" else "r7_results_dry.json")
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")
    for model, res in results.items():
        print(f"\n== {res['model_name']}  complete={res['n_complete']}/{len(items)} "
              f"errors={res['n_error_rows']}")
        for sub, a in res["subsets"].items():
            if "per_format" not in a:
                continue
            print(f"  [{sub}] n={a['n_questions']} charts={a['n_charts']}")
            for v in ALL:
                print(f"    {v:16s} {fmt_ci(a['per_format'][v])}")
            sp = a["gap_main_crossfit"]["split_half"]["crossfit"]
            cb = a["gap_main_crossfit"]["crossfit_boot"]
            print(f"    gap3 {a['best_main']}-{a['worst_main']}: {fmt_d(a['gap_main'])}; "
                  f"crossfit {sp['mean']:.1f} [{sp['p2.5']:.1f},{sp['p97.5']:.1f}] "
                  f"boot [{cb['lo']:.1f},{cb['hi']:.1f}]")
            print(f"    flip3 {fmt_ci(a['flip_main'])}  flip3+orig "
                  f"{fmt_ci(a['flip_main_plus_original'])}")
            print(f"    orig-best {fmt_d(a['original_minus_best_main'])}; "
                  f"orig-line {fmt_d(a['original_minus_line_plot'])}")
            for v in LOSSY:
                print(f"    {v}-line {fmt_d(a[f'{v}_minus_line_plot'])}")
        print(f"  original vs earlier run: {res['original_vs_earlier_chartqa_run']}")


if __name__ == "__main__":
    main()
