#!/usr/bin/env python3
"""Task-level checks of the tabular residual gap on existing outputs (post hoc, no inference).

H  correlation questions: share of responses outside the answer vocabulary (positive/negative
   and their adverbs) per model and format, and the most frequent such response.
I  the earlier-rule 186 questions, three models run on all pairs: gap under the normalised and
   strict scorers and under a scorer that also reads increasing/decreasing as positive/negative
   on correlation questions; the same with correlation questions removed.
J  range-test counts with correlation questions removed: mixed sets (635 and 185) and the
   like-for-like panel (185), both scorers, Holm over ten and over twenty.
K  per-task gaps on the 635 questions, three models, both scorers, with and without the scatter
   plot: naive and cross-fitted gap, range-test p, Holm over the task x model x scorer family.
L  the value lookups of the 635: number of text keys, responses that are a bare number per
   format, accuracy by number of text columns of the table.
M  gaps on the 635 without the lookups, and without the lookups and the correlation questions,
   with and without the scatter plot.
N  comparison questions on the scatter plot: abstentions; ranking and outlier questions on the
   bar chart: answers right under the normalised scorer and wrong under strict that copy the
   row index.
O  earlier-rule 186 questions: gap of Qwen2.5-VL-32B minus gap of Qwen3-VL-8B with shared object
   resamples, under the normalised scorer, the synonym scorer, and without correlation questions.

The task split was chosen after outputs were read. Aggregates only; writes sens_task.json."""
from __future__ import annotations

import json
import os
import re
from collections import Counter

import sens_common as c
import sens_oldrule_tabular as old

meta, q2d, nc, strict, loose = c.base()
EM = {"norm": c.load_em("norm"), "strict": c.load_em("strict")}
NOSC = [f for f in c.TAB if f != "scatter_plot"]
VOCAB = {"positive", "positively", "negative", "negatively"}
SYN = {"increasing": "positive", "decreasing": "negative"}
out = {}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def cell(em, qs, fm):
    s = c.summary(em, qs, fm, q2d)
    s["perm_p"] = c.omnibus(em, qs, fm, q2d)
    return s


def resp(r):
    raw = r.get("raw_response")
    if raw in (None, "None"):
        raw = r.get("prediction", "")
    return str(raw).strip().lower().rstrip(".")


Q635 = c.qset(EM["norm"]["Qwen3-VL-8B"], meta, nc, strict)
Q185 = c.qset(EM["norm"]["InternVL3.5-8B"], meta, nc, strict)
SUBM = [m for m in c.MODELS if m not in c.FULL]
ns = dict(vars(c.v2a))
exec(old.OLD_SOURCE, ns)  # noqa: S102
cur = c.v2a.classify_v2_tabular
c.v2a.classify_v2_tabular = ns["classify_v2_tabular"]
try:
    strict_old = c.rc.v2_cats(meta, strict=True)
finally:
    c.v2a.classify_v2_tabular = cur
Q186 = c.qset(EM["norm"]["Qwen3-VL-8B"], meta, nc, strict_old)
assert (len(Q635), len(Q185), len(Q186)) == (635, 185, 186)
corr = {q for q in meta if meta[q]["task"] == "correlation"}


def nocorr(qs):
    return [q for q in qs if q not in corr]


# ---------------------------------------------------------------- H and the synonym scorer
H, EMS = {}, {}
for m in c.MODELS:
    rows = c.rows_of(m)
    qs = [q for q in (Q635 if m in c.FULL else Q185) if q in corr]
    rec = {"n_q": len(qs), "off_vocab_rate": {}, "top_off_vocab": {}}
    for f in c.TAB:
        off = Counter(resp(rows[(q, f)]) for q in qs if resp(rows[(q, f)]) not in VOCAB)
        rec["off_vocab_rate"][f] = 100 * sum(off.values()) / len(qs)
        rec["top_off_vocab"][f] = (dict(off.most_common(1)) if max(off.values(), default=0) > 2
                                   else {})
    H[m] = rec
    print(f"H {m:26s} n={len(qs)} " + " ".join(
        f"{f}:{rec['off_vocab_rate'][f]:.1f}%{rec['top_off_vocab'][f] or ''}" for f in c.TAB),
        flush=True)
    if m in c.FULL:
        em = {q: dict(v) for q, v in EM["norm"][m].items()}
        for (q, f), r in rows.items():
            if q in corr and q in em and SYN.get(resp(r)) == str(r["answer"]).strip().lower():
                em[q][f] = 1.0
        EMS[m] = em
out["H_correlation_vocab"] = H

# ---------------------------------------------------------------- I
I = {}
for m in c.FULL:
    I[m] = {}
    for sc, em in (("norm", EM["norm"][m]), ("strict", EM["strict"][m]), ("syn", EMS[m])):
        for lab, qs in (("all", Q186), ("no_correlation", nocorr(Q186))):
            I[m][f"{sc}|{lab}"] = s = cell(em, qs, c.TAB)
            print(f"I {m:16s} {sc:6s} {lab:14s} n={s['n_q']} {c.fmt(s['naive'], s['naive_ci'])} "
                  f"cf {c.fmt(s['crossfit'], s['crossfit_ci'])} p={s['perm_p']:.4f} "
                  f"{s['best']}/{s['worst']}", flush=True)
assert [round(I[m]["norm|all"]["naive"], 1) for m in c.FULL[1:]] == [32.8, 11.8]
out["I_earlier_set"] = I

# ---------------------------------------------------------------- J
J = {}
for design in ("mixed", "panel"):
    rec = {}
    for m in c.MODELS:
        qs = nocorr(Q635 if (design == "mixed" and m in c.FULL) else Q185)
        for sc in EM:
            rec[f"{m}|{sc}"] = s = cell(EM[sc][m], qs, c.TAB)
            print(f"J {design:5s} {m:26s} {sc:6s} n={s['n_q']} {c.fmt(s['naive'], s['naive_ci'])} "
                  f"p={s['perm_p']:.4f} {s['best']}/{s['worst']}", flush=True)
    for sc in EM:
        for m, a in zip(c.MODELS, holm([rec[f"{m}|{sc}"]["perm_p"] for m in c.MODELS])):
            rec[f"{m}|{sc}"]["holm10"] = a
    keys = list(rec)
    for k, a in zip(keys, holm([rec[k]["perm_p"] for k in keys])):
        rec[k]["holm20"] = a
    cnt = {sc: {k: {"full": sum(rec[f"{m}|{sc}"][k] < 0.05 for m in c.FULL),
                    "subset": sum(rec[f"{m}|{sc}"][k] < 0.05 for m in SUBM)}
                for k in ("perm_p", "holm10", "holm20")} for sc in EM}
    J[design] = {"tests": rec, "counts": cnt}
    print("J", design, cnt, flush=True)
out["J_no_correlation"] = J

# ---------------------------------------------------------------- K
tasks = sorted({meta[q]["task"] for q in Q635})
K = {}
for lab, fm in (("all5", c.TAB), ("no_scatter", NOSC)):
    rec = {}
    for m in c.FULL:
        for sc in EM:
            for t in tasks:
                qs = [q for q in Q635 if meta[q]["task"] == t]
                rec[f"{m}|{sc}|{t}"] = cell(EM[sc][m], qs, fm)
    keys = list(rec)
    for k, a in zip(keys, holm([rec[k]["perm_p"] for k in keys])):
        rec[k]["holm_family"] = a
    for k in keys:
        s = rec[k]
        print(f"K {lab:10s} {k:42s} n={s['n_q']} obj={s['n_obj']} {s['naive']:.1f} cf "
              f"{c.fmt(s['crossfit'], s['crossfit_ci'])} p={s['perm_p']:.4f} "
              f"holm={s['holm_family']:.4f} {s['best']}/{s['worst']}", flush=True)
    K[lab] = {"family_size": len(keys), "tests": rec}
out["K_per_task"] = K

# ---------------------------------------------------------------- L
NUM = re.compile(r"[-+]?[\d.,%]+")


def isnum(v):
    return bool(NUM.fullmatch(str(v).strip()))


lk = [q for q in Q635 if meta[q]["task"] == "value_extraction"]
ntext = {q: sum(not isnum(v) for v in meta[q]["data"][0].values()) for q in lk}
L = {"n_q": len(lk), "n_text_key": sum(not isnum(meta[q]["answer"]) for q in lk),
     "n_one_text_column": sum(ntext[q] == 1 for q in lk), "models": {}}
for m in c.FULL:
    rows = c.rows_of(m)
    em = EM["norm"][m]
    L["models"][m] = rec = {
        "numeric_responses": {f: sum(isnum(resp(rows[(q, f)])) and em[q][f] == 0 for q in lk)
                              for f in c.TAB},
        "acc_one_text_column": {f: 100 * sum(em[q][f] for q in lk if ntext[q] == 1)
                                / L["n_one_text_column"] for f in c.TAB},
        "acc_more_text_columns": {f: 100 * sum(em[q][f] for q in lk if ntext[q] > 1)
                                  / (len(lk) - L["n_one_text_column"]) for f in c.TAB}}
    print("L", m, rec["numeric_responses"], flush=True)
out["L_lookups"] = L

# ---------------------------------------------------------------- M
M = {}
for name, drop in (("no_lookup", {"value_extraction"}),
                   ("no_lookup_no_correlation", {"value_extraction", "correlation"})):
    qs = [q for q in Q635 if meta[q]["task"] not in drop]
    for m in c.FULL:
        for sc in EM:
            for lab, fm in (("all5", c.TAB), ("no_scatter", NOSC)):
                M[f"{name}|{m}|{sc}|{lab}"] = s = cell(EM[sc][m], qs, fm)
                print(f"M {name:24s} {m:15s} {sc:6s} {lab:10s} n={s['n_q']} "
                      f"{c.fmt(s['naive'], s['naive_ci'])} cf "
                      f"{c.fmt(s['crossfit'], s['crossfit_ci'])} p={s['perm_p']:.4f}", flush=True)
out["M_reduced_sets"] = M

# ---------------------------------------------------------------- N
cmpq = [q for q in Q635 if meta[q]["task"] == "comparison"]
roq = [q for q in Q635 if meta[q]["task"] in ("ranking", "outlier_detection")]
N = {"n_comparison": len(cmpq), "n_ranking_outlier": len(roq), "models": {}}
for m in c.FULL:
    rows = c.rows_of(m)
    d = [q for q in roq if EM["norm"][m][q]["bar_chart"] == 1
         and EM["strict"][m][q]["bar_chart"] == 0]
    N["models"][m] = {
        "scatter_comparison_none": sum(resp(rows[(q, "scatter_plot")]) == "none" for q in cmpq),
        "bar_strict_only_wrong": len(d),
        "bar_strict_only_wrong_index_prefix": sum(
            bool(re.match(r"\d+\s*:", resp(rows[(q, "bar_chart")]))) for q in d)}
    print("N", m, N["models"][m], flush=True)
out["N_answer_form"] = N

# ---------------------------------------------------------------- O
import numpy as np  # noqa: E402


def paired(ems, qs, fm, a="Qwen2.5-VL-32B", b="Qwen3-VL-8B", B=5000):
    """Naive gap of a minus naive gap of b; best and worst fixed per model on the full sample;
    shared object resamples (sens_between.py method)."""
    mats = {m: c.st.obj_matrix(ems[m], qs, fm, q2d) for m in (a, b)}
    Nn = mats[a][1]
    idx = np.random.default_rng(0).integers(0, len(Nn), size=(B, len(Nn)))
    nb = Nn[idx].sum(1)
    gap, boot = {}, {}
    for m, (S, _) in mats.items():
        tot = S.sum(0)
        bi, wi = int(np.argmax(tot)), int(np.argmin(tot))
        sb = S[idx].sum(1)
        boot[m] = 100 * (sb[:, bi] - sb[:, wi]) / nb
        gap[m] = float(100 * (tot[bi] - tot[wi]) / Nn.sum())
    d = boot[a] - boot[b]
    return {"n_q": len(qs), "gaps": gap, "diff": gap[a] - gap[b],
            "ci": [float(x) for x in np.percentile(d, [2.5, 97.5])]}


O = {}
for lab, ems, qs in (("norm|all", EM["norm"], Q186), ("syn|all", EMS, Q186),
                     ("norm|no_correlation", EM["norm"], nocorr(Q186))):
    O[lab] = r = paired(ems, qs, c.TAB)
    print("O", lab, f"n={r['n_q']}", c.fmt(r["diff"], r["ci"]), flush=True)
out["O_earlier_set_difference"] = O

with open(os.path.join(c.HERE, "sens_task.json"), "w") as f:
    json.dump(out, f, indent=1)
print("wrote sens_task.json")
