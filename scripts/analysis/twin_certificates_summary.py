#!/usr/bin/env python3
"""Aggregate summary of the twin-certificate test (appendix "Twin certificates").

    python scripts/analysis/twin_certificates_summary.py

A (question, format) pair is certified absent when some edit of the data changes the answer
under the benchmark scorer and leaves the rendering identical as an array. The search itself is
not re-run here: this script only aggregates the stored search outputs

    scripts/twins/out/pairs.jsonl                 one row per pair (labels, certificate)
    scripts/twins/out/twin_results.json           solver coverage, sample size
    scripts/twins/out/report_extras.json          mechanisms of certified answerable pairs
    scripts/twins/out/behaviour.json              accuracy minus prior per group
    scripts/twins/out/{determinism,scorer_check,margin_uncertified}.json
    scripts/analysis/twin_behaviour_expressive.json   expressive suite, ten models (run
                                                  twin_behaviour_expressive.py first)
    scripts/twins/out/clipped_column_accuracy.json    accuracy on the clipped-column pairs
    scripts/twins/out/graph_absent_uncertified.json   uncertified absent graph pairs by prior

produced by scripts/twins/{run_twins,global_edits,analyze,report_extras,behaviour,
check_determinism,scorer_check}.py; the two files named last come from one-off checks made with
the rule corrections (scripts/twins/README.md). The audit labels in pairs.jsonl are the ones in
force BEFORE the three rule corrections of 2026-12-09 (non-strict labels unless stated), which is what the
appendix reports as the independent test; twin_agreement_current_labels.py re-tabulates the
certificates against the corrected labels.

Stdlib only. Writes scripts/analysis/twin_certificates_summary.json (counts, shares and
intervals only: no per-pair rows, no question text, no data values) and the two table fragments
acl2027/tables/tab_twin_agreement.tex and tab_twin_behaviour.tex.
"""
from __future__ import annotations

import json
import os
import statistics
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(ROOT, "scripts", "twins", "out")
OUT = os.path.join(HERE, "twin_certificates_summary.json")
TAB = os.path.join(ROOT, "acl2027", "tables")
SUITES = (("v1", "default"), ("v2", "expressive"))
CLASSES = (("A", "absent"), ("VD", "answerable"), ("C", "constant"))
# Whole-series / whole-column edit families (added after the stratified sample was inspected).
WHOLE = {"ser_shift", "ser_scale", "ser_affine", "ser_neg", "col_shift", "col_scale", "col_neg"}
GROUPS = (("VD_cert", "rule-answerable, certified"), ("VD_uncert", "rule-answerable, not certified"),
          ("A_cert", "rule-absent, certified"), ("A_uncert", "rule-absent, not certified"))
# Wall-clock cost of the full search as logged by the run (about 2 h on 32 cores).
COST_CPU_HOURS = 63


def J(name):
    path = os.path.join(SRC, name)
    if not os.path.exists(path):
        raise SystemExit(f"{os.path.relpath(path, ROOT)} not found: this script aggregates the "
                         "stored outputs of the twin-certificate search "
                         "(see scripts/twins/README.md)")
    return json.load(open(path))


def cls(label):
    return "VD" if label in ("V", "D") else label


def families(p):
    """Edit families that certify the pair (for a composition: the families of its witness)."""
    return set(p["families_certifying"]) or {f.rsplit("x", 1)[0]
                                             for f in p["witness"]["family"].split("+")}


def summarise():
    pairs = [json.loads(ln) for ln in open(os.path.join(SRC, "pairs.jsonl")) if ln.strip()]
    tr, ex, bh = J("twin_results.json"), J("report_extras.json"), J("behaviour.json")
    det, sck, mar = J("determinism.json"), J("scorer_check.json"), J("margin_uncertified.json")
    assert len(pairs) == tr["n_pairs_assembled"] == sck["n_pairs"]
    cov = tr["solver_coverage"]
    res = {"labels": "audit labels before the 2026-12-09 rule corrections (non-strict)",
           "n_pairs": len(pairs),
           "templates": {"total": sum(c["templates"] for c in cov.values()),
                         "included": sum(c["templates_included"] for c in cov.values())},
           "questions": {"total": sum(c["questions"] for c in cov.values()),
                         "included": sum(c["questions_included"] for c in cov.values())},
           "solver_min_reproduction_rate": tr["solver_min_rate_included"],
           "sample_pairs": tr["n_sample_pairs_assembled"]}
    assert res["questions"]["included"] == len({p["question_id"] for p in pairs})
    rel = [d for d in det["pairs"] if d.get("same_as_released_v2") is not None]
    res["determinism"] = {"released_expressive_images_checked": len(rel),
                          "byte_identical": sum(bool(d["same_as_released_v2"]) for d in rel),
                          "all_repeat_renders_identical": all(
                              d["same_in_process"] and d["same_fresh_process"] for d in det["pairs"])}
    med = {k: v["tried"]["median"] for k, v in ex["budget"].items()}
    res["single_edits_tried_median"] = {"by_suite_modality": med, "min": min(med.values()),
                                        "max": max(med.values())}
    ach = defaultdict(int)
    for p in pairs:
        ach[p["question_id"]] = max(ach[p["question_id"]], p["n_answer_changing_edits"])
    res["questions_without_answer_changing_single_edit"] = sum(v == 0 for v in ach.values())

    # agreement of the rule label with the certificate
    agr = {}
    for s, sname in SUITES:
        sp = [p for p in pairs if p["suite"] == s]
        rec = {}
        for c, cname in CLASSES:
            cp = [p for p in sp if cls(p["audit"]) == c]
            cert = [p for p in cp if p["certified_absent"]]
            local = [p for p in cert if families(p) - WHOLE]
            rec[cname] = {"pairs": len(cp), "certified": len(cert),
                          "share": 100 * len(cert) / len(cp),
                          "certified_without_whole_series": len(local),
                          "share_without_whole_series": 100 * len(local) / len(cp),
                          "whole_series_only_by_modality": dict(Counter(
                              p["modality"] for p in cert if not families(p) - WHOLE))}
        n_cert = sum(r["certified"] for r in rec.values())
        rec["certified_total"] = n_cert
        rec["share_of_certified_labelled_absent"] = 100 * rec["absent"]["certified"] / n_cert
        agr[sname] = rec
        ag = ex["agreement"]["audit"][f"{s}|ALL"]  # cross-check with the search's own tally
        assert rec["absent"]["certified"] == ag["A|cert"] and rec["answerable"]["certified"] == \
            ag["VD|cert"]
    res["agreement"] = agr

    # certified pairs the rules call answerable: mechanisms (direct checks of report_extras.py)
    ca = [p for p in pairs if p["certified_absent"] and cls(p["audit"]) == "VD"]
    strict_a = sum(p["audit_strict"] == "A" for p in ca)
    mech = Counter()
    for k, v in ex["VD_mechanisms_direct"].items():
        mech[k.rsplit("|", 1)[1]] += v
    rule = {"column_outside_canvas": mech["clip"], "listing_lines": mech["lines"],
            "isolated_nodes": mech["isol"]}
    defn = {"truncation_limit": mech["limit"], "precision_or_tie": mech["prec"]}
    assert len(ca) == strict_a + sum(rule.values()) + sum(defn.values())
    assert len(ex["renderer_fact_counterexamples"]["clip"]) == rule["column_outside_canvas"]
    res["certified_answerable"] = {
        "total": len(ca), "absent_under_strict_labels": strict_a,
        "rule_errors": {**rule, "total": sum(rule.values())},
        "definition_dependent": {**defn, "total": sum(defn.values())}}
    tol = {}
    for s, sname in SUITES:
        cells = [v for k, v in sck["by_suite_modality_class"].items()
                 if k.startswith(s + "|") and k[-1] in "VD"]
        tol[sname] = {"certified": sum(c["scorer"] for c in cells),
                      "certified_with_5pct_numeric_tolerance": sum(c["tolerant"] for c in cells)}
        assert tol[sname]["certified"] == agr[sname]["answerable"]["certified"]
    res["certified_answerable"]["numeric_tolerance"] = tol
    # default suite only: what the 237 certified pairs the rules called answerable are
    d1 = [p for p in ca if p["suite"] == "v1"]
    m1 = Counter()
    for k, v in ex["VD_mechanisms_direct"].items():
        if k.startswith("v1|"):
            m1[k.rsplit("|", 1)[1]] += v
    sa1 = [p for p in d1 if p["audit_strict"] == "A"]
    assert {p["format"] for p in sa1} == {"line_plot"}
    dflt = {"total": len(d1), "rule_errors": m1["clip"] + m1["lines"] + m1["isol"],
            "line_plot_value_reads": len(sa1), "truncation_limit": m1["limit"],
            "precision_or_tie": m1["prec"]}
    dflt["kept"] = dflt["total"] - dflt["rule_errors"]
    assert dflt["total"] == sum(dflt[k] for k in ("rule_errors", "line_plot_value_reads",
                                                  "truncation_limit", "precision_or_tie"))
    res["certified_answerable"]["default"] = dflt
    # expressive scatter plot: pairs absent under either label set, and the value lookups that
    # only the strict labels call absent (drawn, but not readable to exact-match precision)
    sc2 = [p for p in pairs if p["suite"] == "v2" and p["format"] == "scatter_plot"]
    sa = [p for p in sc2 if p["audit"] == "A"]
    so = [p for p in sc2 if p["audit"] == "D" and p["audit_strict"] == "A"
          and p["task"] == "value_extraction"]
    res["expressive_scatter"] = {
        "absent_pairs": len(sa), "absent_certified": sum(p["certified_absent"] for p in sa),
        "absent_certified_share": 100 * sum(p["certified_absent"] for p in sa) / len(sa),
        "strict_only_value_lookups": len(so),
        "strict_only_value_lookups_certified": sum(p["certified_absent"] for p in so)}

    # behaviour: accuracy minus prior, pooled over models, object-cluster bootstrap
    # default suite: the seven default-suite models (behaviour.json); expressive suite: the ten
    # models of the main results table (twin_behaviour_expressive.json)
    be = json.load(open(os.path.join(HERE, "twin_behaviour_expressive.json")))
    assert len(bh["models"]["v1"]) == 7 and len(be["models"]) == 10
    res["behaviour"] = {"n_models": {"default": 7, "expressive": 10}, "default": {},
                        "expressive": {}}
    for g, _ in GROUPS:
        d = bh["diffs"][f"v1|ALL|{g}|acc_minus_prior"]
        pl = bh["pooled"][f"v1|ALL|{g}|ALL"]
        res["behaviour"]["default"][g] = {"est": d["est"], "lo": d["lo"], "hi": d["hi"],
                                          "n_rows": pl["n_rows"], "acc": pl["acc"],
                                          "prior": pl["prior"]}
        e = be["groups"][g]
        res["behaviour"]["expressive"][g] = {k: e[k] for k in ("est", "lo", "hi", "n_rows", "acc",
                                                               "prior")}
    assert res["behaviour"]["default"]["VD_cert"]["n_rows"] == 7 * dflt["total"]
    t = bh["diffs"]["v1|tabular|VD_cert|acc_minus_prior"]
    res["behaviour"]["default_tabular_VD_cert"] = {k: t[k] for k in ("est", "lo", "hi")}
    clip = J("clipped_column_accuracy.json")["clip_41_tabular"]
    assert clip["n"] == rule["column_outside_canvas"]
    res["behaviour"]["clipped_column_pairs"] = {"n": clip["n"], "acc": clip["acc_pooled7"],
                                                "prior": clip["prior"]}
    gd = bh["diffs"]["v1|graph|A_uncert|acc_minus_prior"]
    ad = J("graph_absent_uncertified.json")
    tp = ad["template_prior_check"]["A_uncert"]
    gp = [p for p in pairs if p["suite"] == "v1" and p["modality"] == "graph"
          and p["audit"] == "A" and not p["certified_absent"]]
    assert len(gp) == tp["n_pairs"] == ad["n_A_uncert"]
    assert abs(tp["acc"] - bh["pooled"]["v1|graph|A_uncert|ALL"]["acc"]) < 1e-9
    res["behaviour"]["default_graph_A_uncert"] = {
        "n_pairs": len(gp), "est": gd["est"], "lo": gd["lo"], "hi": gd["hi"], "acc": tp["acc"],
        "task_prior": tp["task_prior"], "template_prior": tp["template_prior"]}
    au = [v["auroc"] for v in mar.values() if v["auroc"] is not None]
    res["pixel_margin_auroc"] = {"cells": len(au), "min": min(au), "max": max(au),
                                 "median": statistics.median(au)}
    res["cost_cpu_hours"] = COST_CPU_HOURS
    return res


def fmt_ci(d):
    f = lambda x: f"{x:+.1f}".replace("-", "$-$").replace("+", "$+$")  # noqa: E731
    g = lambda x: f"{x:.1f}".replace("-", "$-$")  # noqa: E731
    return f"{f(d['est'])} [{g(d['lo'])}, {g(d['hi'])}]"


def write_tex(res, tab_dir):
    rows = []
    for _, sname in SUITES:
        for _, cname in CLASSES:
            r = res["agreement"][sname][cname]
            rows.append(f"{sname} & {cname} & {r['pairs']:,} & {r['certified']:,} & "
                        f"{r['share']:.1f} \\\\".replace(",", "{,}"))
        rows.append("\\midrule")
    with open(os.path.join(tab_dir, "tab_twin_agreement.tex"), "w") as fh:
        fh.write("% Generated by scripts/analysis/twin_certificates_summary.py; do not edit by hand.\n"
                 "\\begin{tabular}{llrrr}\n\\toprule\n"
                 "Suite & Rule label & Pairs & Certified & Share (\\%) \\\\\n\\midrule\n"
                 + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")
    rows = [f"{lab} & {fmt_ci(res['behaviour']['default'][g])} & "
            f"{fmt_ci(res['behaviour']['expressive'][g])} \\\\" for g, lab in GROUPS]
    with open(os.path.join(tab_dir, "tab_twin_behaviour.tex"), "w") as fh:
        fh.write("% Generated by scripts/analysis/twin_certificates_summary.py; do not edit by hand.\n"
                 "\\begin{tabular}{lcc}\n\\toprule\n"
                 "Group & Default & Expressive \\\\\n\\midrule\n"
                 + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def main():
    res = summarise()
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    if os.path.isdir(TAB):  # paper sources are not released
        write_tex(res, TAB)
    print(json.dumps({k: v for k, v in res.items() if k not in ("single_edits_tried_median",)},
                     indent=1)[:3500])


if __name__ == "__main__":
    main()
