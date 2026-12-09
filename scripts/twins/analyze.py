#!/usr/bin/env python3
"""Twin-certificate search: assemble per-pair certificates and the analysis.

    python scripts/twins/analyze.py [--examples]
Writes out/pairs.jsonl (one row per (question, format, suite) with a finished render job),
out/twin_results.json (all numbers), out/fig_margin.png, and with --examples
out/examples/*.png (+ examples.md).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin_core as tc  # noqa: E402

import numpy as np  # noqa: E402

import global_edits as gl  # noqa: E402
import solvers as sv  # noqa: E402

OUT = os.path.join(HERE, "out")
GOUT = os.path.join(OUT, "global")
USE_GLOBAL = os.environ.get("TWINS_NO_GLOBAL") != "1"
MAIN_EXCLUDE = {"subprec"}
CATS = ["V", "D", "A", "C"]


def jl(p):
    with open(p) as fh:
        return json.load(fh)


def safe(s):
    import re
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)


def render_file(d, suite, f, mod, alias):
    s = "v1" if (alias and suite == "v2" and mod == "timeseries" and f != "text_only") else suite
    return os.path.join(OUT, "renders", s, f, safe(d) + ".json")


def q(v, ps=(0, 10, 25, 50, 75, 90, 100)):
    if not v:
        return None
    a = np.asarray(v, dtype=float)
    return {f"p{p}": float(np.percentile(a, p)) for p in ps} | {"n": len(v)}


def auroc(pos, neg):
    """P(score_pos > score_neg) + 0.5 P(tie)."""
    if not pos or not neg:
        return None
    a = np.asarray(pos, float)
    b = np.asarray(neg, float)
    allv = np.concatenate([a, b])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv_ = allv[order]
    i = 0
    while i < len(sv_):
        j = i
        while j + 1 < len(sv_) and sv_[j + 1] == sv_[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    ra = ranks[:len(a)].sum()
    return float((ra - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def assemble():
    prep = jl(os.path.join(OUT, "prep.json"))
    qinfo, alias = prep["qinfo"], prep["ts_drawings_alias"]
    sample = {(a, b, c) for a, b, c in prep["sample"]}
    bench = {r["question_id"]: r for r in tc.load_bench_rows()}
    by_obj = defaultdict(list)
    for qid, i in qinfo.items():
        by_obj[i["data_id"]].append(qid)
    rows, missing_jobs = [], 0
    secs = defaultdict(float)
    seen_jobs = set()
    for d in sorted(by_obj):
        mod = qinfo[by_obj[d][0]]["modality"]
        E = {e["eid"]: e for e in jl(os.path.join(OUT, "edits", safe(d) + ".json"))}
        A = jl(os.path.join(OUT, "answers", safe(d) + ".json"))
        ge = os.path.join(GOUT, "edits", safe(d) + ".json")
        if USE_GLOBAL and os.path.exists(ge):
            E.update({e["eid"]: e for e in jl(ge)})
            GA = jl(os.path.join(GOUT, "answers", safe(d) + ".json"))
            for qq, v in GA["changed"].items():
                A["changed"].setdefault(qq, {}).update(v)
            for qq, v in GA["n_none"].items():
                A["n_none"][qq] = A["n_none"].get(qq, 0) + v
        fam = {k: e["family"] for k, e in E.items()}
        for suite in tc.SUITES:
            for f in tc.formats(mod, suite):
                rp = render_file(d, suite, f, mod, alias)
                if not os.path.exists(rp):
                    missing_jobs += 1
                    continue
                R = jl(rp)
                if rp not in seen_jobs:
                    seen_jobs.add(rp)
                    secs[(mod, R["suite"], f)] += R["seconds"]
                rec = {r[0]: r for r in R["records"]}
                gp = os.path.join(GOUT, "renders", R["suite"], f, safe(d) + ".json")
                if USE_GLOBAL and os.path.exists(gp):
                    rec.update({r[0]: r for r in jl(gp)["records"]})
                    if gp not in seen_jobs:
                        seen_jobs.add(gp)
                        secs[(mod, R["suite"], f + "+global")] += jl(gp)["seconds"]
                # drop edits whose render record is missing (global edits not rendered yet)
                fam_ok = {e for e in fam if e in rec}
                inv_all = {e for e, r in rec.items() if r[1] == 1}
                inv = {e for e in inv_all if fam[e] not in MAIN_EXCLUDE}
                cp = os.path.join(OUT, "compose2", suite, f, safe(d) + ".json")
                C = jl(cp) if os.path.exists(cp) else None
                for qid in by_obj[d]:
                    i = qinfo[qid]
                    if not i["solver_included"]:
                        continue
                    ch = {int(e): a for e, a in A["changed"][qid].items() if int(e) in fam_ok}
                    ach = {e for e in ch if fam[e] not in MAIN_EXCLUDE}
                    ach_sub = {e for e in ch if fam[e] in MAIN_EXCLUDE}
                    cert = sorted(ach & inv)
                    cert_sub = sorted(ach_sub & inv_all)
                    witness, via = None, None
                    if cert:
                        e0 = cert[0]  # lowest edit id (deterministic)
                        witness = {"eids": [e0], "family": fam[e0], "desc": E[e0]["desc"],
                                   "new_answer": ch[e0]}
                        via = "single"
                    elif C and C.get("per_q", {}).get(qid, {}).get("witness"):
                        w = C["per_q"][qid]["witness"]
                        fams = Counter(fam[e] for e in w["eids"])
                        witness = {"eids": w["eids"], "kind": w.get("kind"),
                                   "family": "+".join(f"{k}x{v}" for k, v in sorted(fams.items())),
                                   "desc": " ; ".join(E[e]["desc"] for e in w["eids"]),
                                   "new_answer": w["new_answer"]}
                        via = "composition"
                    n_comp = C["per_q"].get(qid, {}).get("tried", 0) if C else 0
                    vis = [rec[e] for e in ach]
                    margin = None
                    if vis:
                        best = min(vis, key=lambda r: (r[2], r[3]))
                        margin = {"ndiff": best[2], "maxdiff": best[3],
                                  "ndiff448": min(r[4] for r in vis),
                                  "maxdiff448": min(r[5] for r in vis),
                                  "min_maxdiff": min(r[3] for r in vis),
                                  "canvas_changed_all": all(r[6] == 0 for r in vis),
                                  "frac_invisible448": float(np.mean([r[4] == 0 for r in vis]))}
                    lab = i["labels"]
                    rows.append({
                        "question_id": qid, "data_id": d, "modality": mod, "task": i["task"],
                        "template": i["template"], "format": f, "suite": suite,
                        "audit": lab[suite][f], "audit_strict": lab[suite + "_strict"][f],
                        "near_constant": i["near_constant"], "in_sample": (qid, f, suite) in sample,
                        "certified_absent": witness is not None, "certified_via": via,
                        "certified_single": bool(cert), "certified_subprec_only":
                            (not cert) and bool(cert_sub),
                        "witness": witness,
                        "families_certifying": dict(Counter(fam[e] for e in cert)),
                        "n_edits_tried": sum(1 for e in fam_ok if fam[e] not in MAIN_EXCLUDE)
                        + n_comp,
                        "n_compositions_tried": n_comp,
                        "n_invariant_edits": len(inv),
                        "n_answer_changing_edits": len(ach),
                        "n_answer_none_edits": A["n_none"].get(qid, 0),
                        "margin": margin,
                        "key": bench[qid]["answer"],
                    })
    with open(os.path.join(OUT, "pairs.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return rows, missing_jobs, secs, prep


def pct(a, b):
    return None if not b else 100 * a / b


def confusion(rows, key="audit"):
    t = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in rows:
        k = (r["suite"], r["modality"], r["format"])
        c = t[k][r[key]]
        c[0] += 1
        c[1] += r["certified_absent"]
    return {"|".join(k): {cat: {"n": v[0], "cert": v[1], "pct": pct(v[1], v[0])}
                          for cat, v in sorted(d.items())} for k, d in sorted(t.items())}


def by_class(rows, key="audit"):
    t = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        k = (r["suite"], r["modality"], r[key])
        t[k][0] += 1
        t[k][1] += r["certified_absent"]
        t[k][2] += r["certified_single"]
    return {"|".join(k): {"n": v[0], "cert": v[1], "pct": pct(v[1], v[0]), "cert_single": v[2]}
            for k, v in sorted(t.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", action="store_true")
    a = ap.parse_args()
    rows, missing, secs, prep = assemble()
    samp = [r for r in rows if r["in_sample"]]
    res: dict[str, Any] = {"n_pairs_assembled": len(rows), "render_jobs_missing": missing,
                           "n_sample_pairs_assembled": len(samp),
                           "n_sample_pairs_planned": len(prep["sample"])}
    # ---- (a) solver coverage
    val = jl(os.path.join(OUT, "solver_validation.json"))
    tm = val["templates"]
    cov = defaultdict(lambda: [0, 0, 0, 0])
    for k, v in tm.items():
        m = k.split("|")[0]
        cov[m][0] += 1
        cov[m][1] += v["included"]
        cov[m][2] += v["n"]
        cov[m][3] += v["n"] if v["included"] else 0
    res["solver_coverage"] = {m: {"templates": c[0], "templates_included": c[1], "questions": c[2],
                                  "questions_included": c[3]} for m, c in cov.items()}
    res["solver_excluded"] = val["excluded"]
    res["solver_min_rate_included"] = min(v["rate"] for v in tm.values() if v["included"])
    # ---- (b) confusion
    for name, rs in (("all", rows), ("sample", samp)):
        res[f"confusion_{name}"] = confusion(rs)
        res[f"by_class_{name}"] = by_class(rs)
        res[f"by_class_strict_{name}"] = by_class(rs, "audit_strict")
        res[f"confusion_strict_{name}"] = confusion(rs, "audit_strict")
    # certified by family (single edits), per audit class
    fam = defaultdict(Counter)
    for r in rows:
        for f in r["families_certifying"]:
            fam[(r["suite"], r["modality"], r["audit"])][f] += 1
    res["certifying_families"] = {"|".join(k): dict(v) for k, v in sorted(fam.items())}
    res["certified_via"] = {"|".join(map(str, k)): v for k, v in Counter(
        (r["suite"], r["modality"], r["audit"], r["certified_via"])
        for r in rows if r["certified_absent"]).items()}
    GF = {"col_shift", "col_scale", "col_neg", "ser_shift", "ser_scale", "ser_affine", "ser_neg",
          "ser_reverse"}
    res["certified_only_by_global_families"] = {"|".join(k): v for k, v in Counter(
        (r["suite"], r["modality"], r["audit"]) for r in rows
        if r["certified_single"] and set(r["families_certifying"]) <= GF).items()}
    res["subprec_only"] = {"|".join(k): v for k, v in Counter(
        (r["suite"], r["modality"], r["audit"]) for r in rows
        if r["certified_subprec_only"]).items()}
    # A not certified: reasons
    why = defaultdict(Counter)
    for r in rows:
        if r["audit"] == "A" and not r["certified_absent"]:
            reason = ("no answer-changing edit" if r["n_answer_changing_edits"] == 0 else
                      "answer-changing edits all visible")
            why[(r["suite"], r["modality"], r["format"], r["template"])][reason] += 1
    res["A_not_certified"] = {"|".join(k): dict(v) for k, v in sorted(why.items())}
    # by template x audit for certified rate
    tt = defaultdict(lambda: [0, 0])
    for r in rows:
        k = (r["suite"], r["format"], r["template"], r["audit"])
        tt[k][0] += 1
        tt[k][1] += r["certified_absent"]
    res["by_template"] = {"|".join(k): v for k, v in sorted(tt.items())}
    # constant under all edits
    res["no_answer_changing_edit"] = {"|".join(k): v for k, v in Counter(
        (r["modality"], r["template"]) for r in rows
        if r["n_answer_changing_edits"] == 0 and r["suite"] == "v1"
        and r["format"] == tc.formats(r["modality"], "v1")[0]).items()}
    # ---- (c) margins
    mg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["margin"] is None:
            continue
        k = (r["suite"], r["modality"], r["format"])
        for fld in ("ndiff", "maxdiff", "ndiff448", "maxdiff448"):
            mg[(k, r["audit"])][fld].append(r["margin"][fld])
    res["margin_quantiles"] = {"|".join(k[0]) + "|" + k[1]: {f: q(v) for f, v in d.items()}
                               for k, d in sorted(mg.items())}
    sep = {}
    for k in sorted({k[0] for k in mg}):
        vis = mg.get((k, "V"), {}).get("ndiff448", []) + mg.get((k, "D"), {}).get("ndiff448", [])
        ab = mg.get((k, "A"), {}).get("ndiff448", [])
        sep["|".join(k)] = {"auroc_VD_gt_A_ndiff448": auroc(vis, ab),
                            "auroc_V_gt_D_ndiff448": auroc(mg.get((k, "V"), {}).get("ndiff448", []),
                                                           mg.get((k, "D"), {}).get("ndiff448", [])),
                            "n_VD": len(vis), "n_A": len(ab)}
    res["margin_separation"] = sep
    res["margin_undefined"] = {"|".join(k): v for k, v in Counter(
        (r["suite"], r["modality"], r["audit"]) for r in rows if r["margin"] is None).items()}
    # relaxed (448 px) certificate: some answer-changing edit invisible after downscaling
    rel = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        k = (r["suite"], r["modality"], r["audit"])
        rel[k][0] += 1
        rel[k][1] += r["certified_absent"]
        rel[k][2] += bool(r["certified_absent"] or (r["margin"] and r["margin"]["ndiff448"] == 0))
    res["relaxed_448_certificate"] = {"|".join(k): {"n": v[0], "strict_pct": pct(v[1], v[0]),
                                                    "relaxed448_pct": pct(v[2], v[0])}
                                      for k, v in sorted(rel.items())}
    # ---- (d) runtime
    n_pairs_per_job = defaultdict(int)
    for r in rows:
        n_pairs_per_job[(r["modality"], r["suite"], r["format"])] += 1
    tot = sum(secs.values())
    res["runtime"] = {"render_cpu_seconds_total": tot,
                      "render_cpu_seconds_by_job_type": {"|".join(k): v for k, v in secs.items()},
                      "pairs_assembled": len(rows),
                      "cpu_seconds_per_pair": tot / max(1, len(rows))}
    # ---- V/D certified examples
    # examples never use ETT-derived series (release restriction on ETT values)
    src = {b["question_id"]: b["source"] for b in tc.load_bench_rows()}
    ex = [r for r in rows if r["certified_absent"] and r["audit"] in ("V", "D")
          and src[r["question_id"]] != "ett"]
    ex.sort(key=lambda r: (r["suite"], r["modality"], r["format"], r["template"], r["question_id"]))
    pick, seen = [], Counter()
    for r in ex:
        k = (r["suite"], r["format"], r["template"])
        if seen[k] < 1:
            pick.append(r)
            seen[k] += 1
    for r in ex:
        if len(pick) >= 30:
            break
        if r not in pick:
            pick.append(r)
    res["VD_certified_examples"] = [{k: r[k] for k in ("question_id", "suite", "format", "audit",
                                                       "audit_strict", "template", "key",
                                                       "witness")} for r in pick[:30]]
    res["VD_certified_count_by_template"] = {"|".join(k): v for k, v in Counter(
        (r["suite"], r["format"], r["audit"], r["template"]) for r in ex).items()}
    # A not certified examples
    na = [r for r in rows if r["audit"] == "A" and not r["certified_absent"]
          and src[r["question_id"]] != "ett"]
    na.sort(key=lambda r: (r["suite"], r["modality"], r["format"], r["template"], r["question_id"]))
    pk, sn = [], Counter()
    for r in na:
        k = (r["suite"], r["format"], r["template"])
        if sn[k] < 1:
            pk.append({k2: r[k2] for k2 in ("question_id", "suite", "format", "template", "key",
                                            "n_invariant_edits", "n_answer_changing_edits",
                                            "margin")})
            sn[k] += 1
    res["A_not_certified_examples"] = pk
    res["diagnostics"] = diagnostics(rows)
    with open(os.path.join(OUT, "twin_results.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    fig_margin(rows)
    if a.examples:
        save_examples(pick[:30])
    print("pairs", len(rows), "missing jobs", missing, "sample", len(samp))


GLOBAL_F = {"col_shift", "col_scale", "col_neg", "ser_shift", "ser_scale", "ser_affine", "ser_neg",
            "ser_reverse"}
TINY_F = {"num_ulp+", "num_ulp-", "num_rel1e-3+", "num_rel1e-3-"}
BIG_F = {"num_x2", "num_neg", "num_rel5e-2+", "num_rel5e-2-", "col_scale", "col_neg",
         "cat_swap", "cat_fresh", "row_del", "row_swap", "ser_scale", "ser_neg", "ser_affine",
         "ser_reverse"}
APPEND_F = {"row_dup_first", "row_dup_last", "row_append_mean", "append_repeat",
            "append_extrapolate"}


def mechanism(r):
    """Coarse mechanism of a V/D certificate from its certifying edit families."""
    if r["certified_single"]:
        fams = set(r["families_certifying"])
    else:
        # composition witness families are written "<family>x<count>"
        fams = {f.rsplit("x", 1)[0] for f in r["witness"]["family"].split("+")}
    if r["modality"] == "graph":
        if "node_add_isolated" in fams:
            return "graph text: isolated node not listed"
        return "graph text: edge beyond the visible lines"
    if fams & BIG_F:
        return "large edit invisible (region not drawn: right-edge clipping / truncation)"
    if fams & APPEND_F:
        return "row/point appended at the truncation limit (completeness not visible)"
    if fams & (TINY_F | {"col_shift", "ser_shift"}):
        return "one stored unit invisible (display precision / exact tie)"
    return "other"


def diagnostics(rows):
    d: dict[str, Any] = {}
    una = [r for r in rows if r["audit"] == "A" and not r["certified_absent"]]
    d["A_uncertified"] = {"n": len(una), "by_suite": dict(Counter(r["suite"] for r in una)),
                          "with_answer_changing_edits": sum(r["n_answer_changing_edits"] > 0
                                                            for r in una)}
    a_tot = Counter(r["suite"] for r in rows if r["audit"] == "A")
    d["A_uncertified_share"] = {s: d["A_uncertified"]["by_suite"].get(s, 0) / n
                                for s, n in a_tot.items()}
    v1q = {r["question_id"] for r in rows if r["suite"] == "v1"}
    noach = {r["question_id"] for r in rows if r["suite"] == "v1"
             and r["n_answer_changing_edits"] == 0}
    d["questions_without_answer_changing_single_edit_v1_any_format"] = [len(noach), len(v1q)]
    vd = [r for r in rows if r["certified_absent"] and r["audit"] in ("V", "D")]
    uniq = {(r["question_id"], r["format"]) for r in vd if r["modality"] != "timeseries"
            or r["suite"] == "v1" or r["format"] == "text_only"}
    d["VD_certified"] = {"pairs": len(vd), "unique_after_ts_drawing_dedupe": len(uniq),
                         "by_suite_modality": {"|".join(k): v for k, v in Counter(
                             (r["suite"], r["modality"]) for r in vd).items()},
                         "strict_label_of_these": dict(Counter(r["audit_strict"] for r in vd)),
                         "VD_under_strict_labels_too": sum(r["audit_strict"] in ("V", "D")
                                                           for r in vd)}
    mech = Counter()
    mech_strict = Counter()
    for r in vd:
        k = (r["suite"], r["modality"], r["format"], mechanism(r))
        mech[k] += 1
        if r["audit_strict"] in ("V", "D"):
            mech_strict[k] += 1
    d["VD_mechanisms"] = {"|".join(k): {"n": v, "still_VD_under_strict": mech_strict[k]}
                          for k, v in sorted(mech.items())}
    # certificates relying only on tiny / append edits
    tiny = Counter()
    for r in rows:
        if r["certified_single"]:
            f = set(r["families_certifying"])
            k = "|".join((r["suite"], r["modality"], r["audit"]))
            tiny[k + "|n"] += 1
            tiny[k + "|tiny_only"] += f <= TINY_F | {"col_shift", "ser_shift"}
            tiny[k + "|has_append"] += bool(f & (APPEND_F | {"node_add_isolated"}))
    d["single_certificates_tiny_or_append"] = dict(tiny)
    # relaxed: maxdiff448 <= 8
    rel = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        k = "|".join((r["suite"], r["modality"], r["audit"]))
        m = r["margin"]
        rel[k][0] += 1
        rel[k][1] += r["certified_absent"]
        rel[k][2] += bool(r["certified_absent"] or (m is not None and m["maxdiff448"] <= 8))
    d["relaxed_maxdiff448_le8"] = {k: {"n": v[0], "strict_pct": pct(v[1], v[0]),
                                       "relaxed_pct": pct(v[2], v[0])} for k, v in rel.items()}
    # with / without the post-hoc global families
    gw = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        if r["audit"] != "A":
            continue
        only_g = r["certified_single"] and set(r["families_certifying"]) <= GLOBAL_F
        for k in ("|".join((r["suite"], r["modality"])),
                  "|".join((r["suite"], r["modality"], r["format"]))):
            gw[k][0] += 1
            gw[k][1] += r["certified_absent"]
            gw[k][2] += r["certified_absent"] and not only_g
    d["A_certified_with_without_global"] = {k: {"n": v[0], "with_global_pct": pct(v[1], v[0]),
                                                "without_global_pct": pct(v[2], v[0])}
                                            for k, v in sorted(gw.items())}
    # strict-label timeseries summary
    st = defaultdict(lambda: [0, 0])
    for r in rows:
        k = "|".join((r["suite"], r["modality"], r["audit_strict"]))
        st[k][0] += 1
        st[k][1] += r["certified_absent"]
    d["by_class_strict_counts"] = {k: v for k, v in sorted(st.items())}
    d["global_edit_renders"] = sum(len(jl(os.path.join(dp, fn))["records"])
                                   for dp, _, fns in os.walk(os.path.join(GOUT, "renders"))
                                   for fn in fns if fn.endswith(".json"))
    d["single_edit_renders"] = sum(len(jl(os.path.join(dp, fn))["records"])
                                   for dp, _, fns in os.walk(os.path.join(OUT, "renders"))
                                   for fn in fns if fn.endswith(".json"))
    return d


def fig_margin(rows):
    import matplotlib.pyplot as plt
    combos = sorted({(r["suite"], r["modality"], r["format"]) for r in rows})
    n = len(combos)
    cols = 5
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(3.2 * cols, 2.6 * ((n + cols - 1) // cols)))
    axes = np.atleast_1d(axes).ravel()
    colors = {"V": "#1b7837", "D": "#5aae61", "A": "#c51b7d", "C": "#888888"}
    for ax, k in zip(axes, combos):
        for j, c in enumerate(CATS):
            v = [r["margin"]["ndiff448"] for r in rows if (r["suite"], r["modality"], r["format"]) == k
                 and r["audit"] == c and r["margin"] is not None]
            if v:
                x = np.full(len(v), j) + np.random.RandomState(0).uniform(-0.3, 0.3, len(v))
                ax.scatter(x, np.log10(np.asarray(v) + 1), s=3, alpha=0.4, color=colors[c])
        ax.set_xticks(range(4))
        ax.set_xticklabels(CATS)
        ax.set_title("/".join(k), fontsize=7)
        ax.set_ylabel("log10(1+px diff @448)", fontsize=6)
        ax.tick_params(labelsize=6)
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_margin.png"), dpi=110)
    plt.close(fig)


def save_examples(pick):
    from PIL import Image
    bench = tc.load_bench_rows()
    objs = tc.objects(bench)
    qtext = {r["question_id"]: r["question"] for r in bench}
    os.makedirs(os.path.join(OUT, "examples"), exist_ok=True)
    md = ["# V/D pairs with a twin certificate (original | twin, pixel-identical)\n"]
    for k, r in enumerate(pick):
        o = objs[r["data_id"]]
        E = {e["eid"]: e for e in jl(os.path.join(OUT, "edits", safe(r["data_id"]) + ".json"))}
        ge = os.path.join(GOUT, "edits", safe(r["data_id"]) + ".json")
        if os.path.exists(ge):
            E.update({e["eid"]: e for e in jl(ge)})
        raw2 = o["data"]
        for e in r["witness"]["eids"]:
            raw2 = gl.apply_global(o["modality"], raw2, E[e]["op"])
        a = tc.render_one(o["modality"], o["data"], r["suite"], r["format"])
        b = tc.render_one(o["modality"], raw2, r["suite"], r["format"])
        same = np.array_equal(np.asarray(a), np.asarray(b))
        new = sv.answers_for_object([x for x in bench if x["question_id"] == r["question_id"]],
                                    o["modality"], raw2)[r["question_id"]]
        name = f"ex{k:02d}_{r['suite']}_{r['format']}"
        if k < 12:
            canvas = Image.new("RGB", (a.width + b.width + 10, max(a.height, b.height)), "black")
            canvas.paste(a, (0, 0))
            canvas.paste(b, (a.width + 10, 0))
            canvas.save(os.path.join(OUT, "examples", name + ".png"))
        md.append(f"## {name}  ({r['question_id']}, audit {r['audit']}, strict {r['audit_strict']})\n"
                  f"- question: {qtext[r['question_id']]}\n- key: {r['key']}  -> twin answer: {new}\n"
                  f"- witness ({r['witness']['family']}): {r['witness']['desc']}\n"
                  f"- re-rendered pixel-identical: {same}\n")
    with open(os.path.join(OUT, "examples", "examples.md"), "w") as fh:
        fh.write("\n".join(md))


if __name__ == "__main__":
    main()
