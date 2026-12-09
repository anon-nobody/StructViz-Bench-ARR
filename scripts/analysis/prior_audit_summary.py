#!/usr/bin/env python3
"""Aggregate summary of the pre-specified audit of two published benchmarks (appendix
"Audit of two published benchmarks").

    python scripts/analysis/prior_audit_summary.py

Aggregates only; the audit itself is not re-run. Inputs (written by
scripts/prior_audit/code/{iso_detect,iso_audit,rcqa_audit,rcqa_mapping,build_rcqa_manifest,
run_qwen_rcqa,analyze}.py under the protocol summarised in scripts/prior_audit/PROTOCOL.md, which
was written, and the audit labels frozen, before per-item outputs were read):

    scripts/prior_audit/work/results_isobench.json        IsoBench graph tasks, per model
    scripts/prior_audit/work/results_rcqa.json            RobustCQA, Qwen2.5-VL-7B
    scripts/prior_audit/labels/{iso,rcqa}_labels.jsonl    frozen audit labels (per item)
    scripts/prior_audit/work/rcqa_manifest.jsonl          the evaluated RobustCQA pairs (per item)

The two per-item inputs are derived from the audited benchmarks and are not redistributed; they
are rebuilt by the code above from the benchmarks' own releases (scripts/prior_audit/README.md).

Deciding quantity: share = 1 - G_present / G_all, with G the format gap and "present" dropping
the pairs certified absent. Supported if share >= 0.5 and the interval's lower bound > 0.25;
rejected if share <= 0.2 and its upper bound < 0.4.

Stdlib only. Writes scripts/analysis/prior_audit_summary.json (counts, shares, accuracies and
intervals; no per-item rows and no question text).
"""
from __future__ import annotations

import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(ROOT, "scripts", "prior_audit")
OUT = os.path.join(HERE, "prior_audit_summary.json")
ISO_TASKS = (("graph_connectivity", "connectivity"), ("graph_isomorphism", "isomorphism"),
             ("graph_maxflow", "maximum flow"))
ISO_MODELS = ("gpt-5-nano", "gemini-2.5-flash", "gemini-2.5-flash-lite")
THRESH = {"supported": {"share_min": 0.5, "ci_low_above": 0.25},
          "rejected": {"share_max": 0.2, "ci_high_below": 0.4}}
RCQA_PRIMARY = "repo_metric"  # the benchmark's own scorer: pre-specified primary


def verdict(share, lo, hi):
    if share >= THRESH["supported"]["share_min"] and lo > THRESH["supported"]["ci_low_above"]:
        return "supported"
    if share <= THRESH["rejected"]["share_max"] and hi < THRESH["rejected"]["ci_high_below"]:
        return "rejected"
    return "undecided"


def jl(path):
    return [json.loads(ln) for ln in open(path) if ln.strip()]


def main():
    need = [os.path.join(SRC, *p) for p in (("work", "results_isobench.json"),
                                            ("work", "results_rcqa.json"),
                                            ("labels", "iso_labels.jsonl"),
                                            ("labels", "rcqa_labels.jsonl"),
                                            ("work", "rcqa_manifest.jsonl"))]
    missing = [os.path.relpath(p, ROOT) for p in need if not os.path.exists(p)]
    if missing:
        raise SystemExit("missing input(s): " + ", ".join(missing) + "\nThe per-item label and "
                         "manifest files are derived from IsoBench and RobustCQA and are not "
                         "redistributed; rebuild them with scripts/prior_audit/code/ (see "
                         "scripts/prior_audit/README.md). The shipped prior_audit_summary.json "
                         "holds the aggregates.")
    iso = json.load(open(os.path.join(SRC, "work", "results_isobench.json")))
    rc = json.load(open(os.path.join(SRC, "work", "results_rcqa.json")))
    iso_lab = jl(os.path.join(SRC, "labels", "iso_labels.jsonl"))
    rc_lab = jl(os.path.join(SRC, "labels", "rcqa_labels.jsonl"))
    res = {"thresholds": THRESH, "isobench": {"n_items": len(iso_lab), "tasks": {}, "models": {}},
           "robustcqa": {}}
    g0 = iso[ISO_MODELS[0]]
    for key, name in ISO_TASKS:
        res["isobench"]["tasks"][name] = {"audited": g0[key]["n_audited"],
                                          "absent": g0[key]["n_absent"]}
        assert all(iso[m][key]["n_absent"] == g0[key]["n_absent"] for m in ISO_MODELS)
    for m in ISO_MODELS:
        assert iso[m]["n_items"] == len(iso_lab)
        p = iso[m]["pooled"]
        rec = {"n_audited": p["n_audited"], "n_absent": p["n_absent"], "gap_all": 100 * p["G_all"],
               "gap_present": 100 * p["G_present"], "share": p["share"],
               "share_ci": p["share_ci"], "verdict": verdict(p["share"], *p["share_ci"]),
               "per_task": {}}
        assert (rec["verdict"] == "rejected") == (p["verdict"] == "H dead")
        for key, name in ISO_TASKS:
            t = iso[m][key]
            rec["per_task"][name] = {
                "share": t["share"], "share_ci": t["share_ci"],
                "verdict": verdict(t["share"], *t["share_ci"]),
                "image_acc_absent": t["absent_image_acc"],
                "image_acc_present": t["present_image_acc"], "prior": t["absent_prior"]}
        res["isobench"]["models"][m] = rec
    res["isobench"]["n_auditable"] = g0["pooled"]["n_audited"]
    assert res["isobench"]["n_auditable"] == sum(t["audited"] for t in res["isobench"]["tasks"].values())
    res["isobench"]["supported_per_task_cells"] = sorted(
        f"{m}|{t}" for m in ISO_MODELS for t, r in res["isobench"]["models"][m]["per_task"].items()
        if r["verdict"] == "supported")

    lab = Counter(r["label"] for r in rc_lab)
    absent = [r for r in rc_lab if r["label"] == "A"]
    fam = Counter(r["family"] for r in absent)
    # pairs left unaudited because the question does not map to at most two table cells
    n_unmapped = sum(r["label"] == "U" and r["why"] == "unmapped" for r in rc_lab)
    a = rc[RCQA_PRIMARY]["annotated_vs_unannotated"]
    pr = a["primary"]
    by = rc[RCQA_PRIMARY]["acc_by_label"]
    res["robustcqa"] = {
        "model": "Qwen2.5-VL-7B", "scorer": RCQA_PRIMARY, "n_pairs": len(rc_lab),
        "label_counts": dict(lab), "n_certified_absent": len(absent),
        "unmapped_question_pairs": {"n": n_unmapped, "share_pct": 100 * n_unmapped / len(rc_lab)},
        "absent_by_perturbation_family": dict(fam),
        "absent_largest_family": {"family": fam.most_common(1)[0][0],
                                  "n": fam.most_common(1)[0][1]},
        "n_scored": rc["n_scored"], "n_questions_mapped": a["n_q_mapped"],
        "annotation_gap": {"est": 100 * pr["G_all"], "lo": 100 * pr["G_all_ci"][0],
                           "hi": 100 * pr["G_all_ci"][1]},
        "share": pr["share"], "share_ci": pr["share_ci"],
        "verdict": verdict(pr["share"], *pr["share_ci"]),
        "n_contrast_pairs_with_absent": pr["n_contrast_pairs_with_absent"],
        # post hoc, not pre-specified: accuracy by how the needed value can be read
        "post_hoc_acc_by_reading": {
            "printed": {"n": by["V"]["n"], "acc": by["V"]["acc"], "prior": by["V"]["prior_same_q"]},
            "axis_quarter_tick": {"n": by["R"]["n"], "acc": by["R"]["acc"],
                                  "prior": by["R"]["prior_same_q"]},
            "finer_reading": {"n": by["D"]["n"], "acc": by["D"]["acc"],
                              "prior": by["D"]["prior_same_q"]}}}
    assert pr["verdict"] == "H dead" and res["robustcqa"]["verdict"] == "rejected"
    # scope of the audit and of the model run
    man = jl(os.path.join(SRC, "work", "rcqa_manifest.jsonl"))
    res["robustcqa"]["n_labelled_present_or_absent"] = sum(lab[k] for k in "VRDA")
    res["robustcqa"]["n_gold_zero"] = lab["C"]
    res["robustcqa"]["labelled_share_pct"] = 100 * sum(lab[k] for k in "VRDA") / len(rc_lab)
    res["robustcqa"]["run"] = {"image_pairs": sum(bool(m["image"]) for m in man),
                               "question_only_items": sum(not m["image"] for m in man),
                               "questions": len({m["qid"] for m in man})}
    assert len(man) == rc["n_scored"]
    res["robustcqa"]["n_contrast_pairs"] = pr["n_contrast_pairs"]
    # absent labels that come from a two-cell mapping of a counting question (flag A2)
    res["robustcqa"]["absent_from_two_cell_mapping"] = sum(bool(r["A2"]) for r in absent)
    res["robustcqa"]["absent_identical_series"] = sum(bool(r["A3"]) for r in absent)
    assert {r["pert"] for r in absent if r["A3"]} == {"4a3"}
    # secondary split fixed in advance: absent or degraded (labels A or D) dropped from "present"
    sec = {}
    for key, name in (("repo_metric", "benchmark_scorer"), ("chartqa_relaxed", "chartqa_relaxed"),
                      ("repo_metric_normalised", "benchmark_scorer_normalised"),
                      ("chartqa_relaxed_normalised", "chartqa_relaxed_normalised")):
        sd = rc[key]["annotated_vs_unannotated"]["secondary"]
        sec[name] = {"share": sd["share"], "share_ci": sd["share_ci"],
                     "verdict": verdict(sd["share"], *sd["share_ci"]),
                     "n_contrast_pairs_dropped": sd["n_contrast_pairs_with_absent"]}
    res["robustcqa"]["secondary_split"] = sec
    pri = [v["prior"] for v in res["robustcqa"]["post_hoc_acc_by_reading"].values()]
    res["robustcqa"]["post_hoc_prior_range"] = [min(pri), max(pri)]
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    i = res["isobench"]
    print("IsoBench", i["n_items"], i["tasks"], i["supported_per_task_cells"])
    for m in ISO_MODELS:
        r = i["models"][m]
        print(f"  {m:22s} share {r['share']:.2f} [{r['share_ci'][0]:.2f},{r['share_ci'][1]:.2f}] "
              f"{r['verdict']}  conn acc absent/present "
              f"{r['per_task']['connectivity']['image_acc_absent']:.2f}/"
              f"{r['per_task']['connectivity']['image_acc_present']:.2f}")
    r = res["robustcqa"]
    print("RobustCQA", r["n_pairs"], r["label_counts"], r["absent_by_perturbation_family"],
          r["annotation_gap"], round(r["share"], 3), r["verdict"], r["n_questions_mapped"],
          {k: (round(v["acc"], 2), round(v["prior"], 2)) for k, v in
           r["post_hoc_acc_by_reading"].items()})


if __name__ == "__main__":
    main()
