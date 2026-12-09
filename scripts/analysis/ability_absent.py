#!/usr/bin/env python3
"""Does accuracy on absent pairs rise with model ability? A model-based check of the audit (H3).

Stdlib only, no inference.

    python scripts/analysis/ability_absent.py

If the default-suite audit is right, a pair it marks absent (A) gives no model the answer, so its
accuracy should not rise with model ability as it does on answerable (V/D) pairs. With seven
models, per-pair discrimination cannot be estimated, so the test pools pairs:

  ability   theta_m = logit of model m's accuracy on V/D pairs, computed on one half of the
            objects (data_id split, random.Random(0)) and used for pairs of the other half, so
            ability and the pairs it is tested on never share data (cross-fitting).
  slope     for a group of pairs, the ability slope with a fixed effect per (question, format)
            pair, so item and format difficulty are absorbed:
              LPM   linear probability: beta = sum_p sum_m c_m y_mp / sum_p sum_m c_m^2,
                    c_m = theta_m - mean(theta) (points of accuracy per logit of ability);
              CLOGIT conditional (fixed-effects) logit: P(correct set | k correct) with
                    discrimination beta on theta, maximised by Newton's method.
  ratio     beta(A) / beta(V/D). H3 is falsified (the audit misses information) if the ratio
            is 0.5 or more.
  groups    V/D; A; A split into size-limit A (answerable once every renderer size limit is
            removed, as in render_sweep.py) and design A (still absent without size limits);
            C pairs are excluded.
CIs: object-cluster bootstrap, B=2000, random.Random(0), ability held fixed. The score is the
paper's normalised exact match (canonical_rescore.canon_v1); the audit is the v1 audit
(review_common.v1_cats). Also lists the A cells (task, format) on which the seven models score
furthest above the cross-validated question-only prior, as candidates for audit errors.

Writes scripts/analysis/ability_absent.json.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import answerability as ans  # noqa: E402
import canonical_rescore as cr  # noqa: E402
import review_common as rc  # noqa: E402

B_BOOT = 2000
SEED = 0
MODELS = list(rc.MODELS7)
SIZE_LIMITS = ["TAB_TABLE_ROWS", "TAB_TEXT_ROWS", "TAB_HEAT_ROWS", "TS_TEXT_VISIBLE",
               "G_LABEL_NODES_LT", "G_ADJ_TICKS_LE", "G_TEXT_VISIBLE_EDGES"]
GROUPS = ["VD", "A", "A_size", "A_design"]


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def unlimited_cats(meta):
    saved = {k: getattr(ans, k) for k in SIZE_LIMITS}
    for k in SIZE_LIMITS:
        setattr(ans, k, 10 ** 9)
    try:
        return {q: ans.CLASSIFY[r["modality"]](r) for q, r in meta.items()}
    finally:
        for k, v in saved.items():
            setattr(ans, k, v)


def fit(counts, xs):
    """counts: Counter((half, mask)) -> n; xs[half] = theta vector.

    Returns (lpm, clogit, n_informative); n_informative = pairs with 1..M-1 models correct,
    the only pairs the conditional logit uses."""
    M = len(xs[0])
    num = den = 0.0
    for (h, mask), n in counts.items():
        x = xs[h]
        xb = sum(x) / M
        c = [v - xb for v in x]
        num += n * sum(c[i] for i in range(M) if mask >> i & 1)
        den += n * sum(v * v for v in c)
    lpm = 100 * num / den if den else float("nan")
    # conditional logit: only 0 < k < M carry information
    by_hk = defaultdict(list)
    for (h, mask), n in counts.items():
        k = bin(mask).count("1")
        if 0 < k < M:
            by_hk[(h, k)].append((sum(xs[h][i] for i in range(M) if mask >> i & 1), n))
    n_inf = sum(n for obs in by_hk.values() for _, n in obs)
    if not by_hk:
        return lpm, float("nan"), 0
    sums = {(h, k): [sum(xs[h][i] for i in S) for S in itertools.combinations(range(M), k)]
            for (h, k) in by_hk}
    b = 0.0
    for _ in range(50):
        g = hdiag = 0.0
        for key, obs in by_hk.items():
            ss = sums[key]
            mx = max(b * s for s in ss)
            w = [math.exp(b * s - mx) for s in ss]
            z = sum(w)
            e1 = sum(wi * s for wi, s in zip(w, ss)) / z
            e2 = sum(wi * s * s for wi, s in zip(w, ss)) / z
            ntot = sum(n for _, n in obs)
            g += sum(n * s for s, n in obs) - ntot * e1
            hdiag += ntot * (e2 - e1 * e1)
        step = g / hdiag if hdiag > 0 else 0.0
        b += step
        if abs(step) < 1e-10:
            break
    return lpm, b, n_inf


def main() -> int:
    meta = rc.load_bench()
    if any(r.get("ett_redacted") for r in meta.values()):
        sys.exit("ETT-derived items are redacted in this copy of the benchmark; rebuild them "
                 "first with scripts/data/rebuild_ett.py (see README, 'ETT-derived items').")
    q2d = {q: b["data_id"] for q, b in meta.items()}
    cat = rc.v1_cats(meta)
    cat_free = unlimited_cats(meta)
    prior_q = rc.cv_prior_per_question(meta)
    EM = {}
    for m, fn in rc.MODELS7.items():
        EM[m], _ = cr.em_tables(os.path.join("results", fn), cr.canon_v1)

    objs = sorted({b["data_id"] for b in meta.values()})
    rng = random.Random(SEED)
    sh = objs[:]
    rng.shuffle(sh)
    half_of = {o: (0 if i < len(sh) // 2 else 1) for i, o in enumerate(sh)}

    def group_of(q, f):
        c = cat[q][f]
        if c in ("V", "D"):
            return "VD"
        if c == "A":
            return "A_size" if cat_free[q][f] in ("V", "D") else "A_design"
        return None

    EDGE_COUNT = "If one random edge were removed, would the total edge count decrease by one?"
    nc = rc.near_constant()

    def ci(vals):
        v = sorted(x for x in vals if x == x)
        if not v:
            return [None, None]
        return [v[int(0.025 * (len(v) - 1))], v[int(0.975 * (len(v) - 1))]]

    def run(models, keep, boot):
        """Estimates for the pairs kept by keep(q, f), ability from these models."""
        pairs = [(q, f) for q, r in meta.items() for f in rc.FORMATS[r["modality"]]
                 if group_of(q, f) is not None and keep(q, f)]
        theta = {}
        for h in (0, 1):
            vd = [(q, f) for q, f in pairs if group_of(q, f) == "VD" and half_of[q2d[q]] == h]
            theta[h] = [logit(sum(EM[m][q][f] for q, f in vd) / len(vd)) for m in models]
        xs = {h: theta[1 - h] for h in (0, 1)}  # pairs of half h use ability from half 1-h
        obj_counts = defaultdict(Counter)
        for q, f in pairs:
            o = q2d[q]
            mask = sum(1 << i for i, m in enumerate(models) if EM[m][q][f] == 1)
            g = group_of(q, f)
            md = meta[q]["modality"]
            for gg in ({g, "A"} if g.startswith("A") else {g}):
                obj_counts[o][(md, gg, half_of[o], mask)] += 1

        def estimate(objs_sample):
            tot = Counter()
            for o in objs_sample:
                tot.update(obj_counts[o])
            out = {}
            for md in rc.MODS + ["all"]:
                for g in GROUPS:
                    c = Counter()
                    for (mm_, gg, h, mask), n in tot.items():
                        if gg == g and (md == "all" or mm_ == md):
                            c[(h, mask)] += n
                    if c:
                        out[(md, g)] = fit(c, xs) + (sum(c.values()),)
            return out

        point = estimate(objs)
        rb = random.Random(SEED)
        boots = [estimate([rb.choice(objs) for _ in objs]) for _ in range(boot)]
        est = {}
        for (md, g), (lpm, cl, n_inf, n) in point.items():
            rec = {"n_pairs": n, "n_informative": n_inf, "lpm": lpm, "clogit": cl}
            if boot:
                rec["lpm_ci"] = ci([b[(md, g)][0] for b in boots if (md, g) in b])
                rec["clogit_ci"] = ci([b[(md, g)][1] for b in boots if (md, g) in b])
            if g != "VD" and (md, "VD") in point:
                for k, idx in (("lpm", 0), ("clogit", 1)):
                    base = point[(md, "VD")][idx]
                    rec[f"ratio_{k}"] = point[(md, g)][idx] / base if base else None
                    if boot:
                        rec[f"ratio_{k}_ci"] = ci([
                            b[(md, g)][idx] / b[(md, "VD")][idx] for b in boots
                            if (md, g) in b and (md, "VD") in b and b[(md, "VD")][idx]])
            est[f"{md}|{g}"] = rec
        return theta, est

    def keep_all(q, f):
        return True

    def keep_excl(q, f):
        r = meta[q]
        return (r["modality"], r["task"]) not in nc and r["question"].strip() != EDGE_COUNT

    theta, est = run(MODELS, keep_all, B_BOOT)
    res = {"models": MODELS, "theta_half": {str(h): dict(zip(MODELS, theta[h])) for h in (0, 1)},
           "estimates": est}
    # variant: without near-constant cells and the always-"yes" edge-count template
    _, res["estimates_excl_nearconst"] = run(MODELS, keep_excl, B_BOOT)
    # leave one model out (point estimates)
    res["leave_one_out"] = {}
    for m in MODELS:
        _, e = run([x for x in MODELS if x != m], keep_all, 0)
        res["leave_one_out"][m] = {k: {"ratio_clogit": v.get("ratio_clogit"),
                                       "ratio_lpm": v.get("ratio_lpm")}
                                   for k, v in e.items() if "ratio_clogit" in v}
    lo = defaultdict(list)
    for m, e in res["leave_one_out"].items():
        for k, v in e.items():
            lo[k].append(v["ratio_clogit"])
    res["leave_one_out_range_clogit"] = {k: [min(v), max(v)] for k, v in lo.items()}

    pairs = [(q, f) for q, r in meta.items() for f in rc.FORMATS[r["modality"]]
             if group_of(q, f) is not None]
    # A cells (modality, task, format): mean accuracy of the seven models vs the prior
    cells = defaultdict(list)
    for q, f in pairs:
        if cat[q][f] == "A":
            cells[(meta[q]["modality"], meta[q]["task"], f)].append(q)
    rows = []
    for (md, t, f), qs in cells.items():
        if len(qs) < 20:
            continue
        acc = {m: 100 * sum(EM[m][q][f] for q in qs) / len(qs) for m in MODELS}
        pr = 100 * sum(prior_q[q] for q in qs) / len(qs)
        mean = sum(acc.values()) / len(acc)
        size = sum(cat_free[q][f] in ("V", "D") for q in qs)
        rows.append({"modality": md, "task": t, "format": f, "n": len(qs), "mean_acc": mean,
                     "prior": pr, "mean_minus_prior": mean - pr, "max_acc": max(acc.values()),
                     "size_limit_share": 100 * size / len(qs)})
    rows.sort(key=lambda r: -r["mean_minus_prior"])
    res["a_cells_top"] = rows[:12]
    res["a_cells_n"] = len(rows)

    with open(os.path.join(HERE, "ability_absent.json"), "w") as fh:
        json.dump(res, fh, indent=1)

    print("ability (logit of V/D accuracy) by half:")
    for h in (0, 1):
        print("  half", h, "  ".join(f"{m} {t:+.2f}" for m, t in zip(MODELS, theta[h])))
    def f2(v):
        return "   nan" if v is None or v != v else f"{v:6.2f}"

    def c2(v):
        return f"[{f2(v[0]).strip()},{f2(v[1]).strip()}]" if v and v[0] is not None else "[]"
    for title, E in (("all pairs", res["estimates"]),
                     ("without near-constant cells and the edge-count template",
                      res["estimates_excl_nearconst"])):
        print(f"\nability slope with pair fixed effects, {title}")
        print(f"  {'modality':10s} {'group':9s} {'n':>6s} {'n_inf':>6s} {'LPM':>6s} {'ratio':>6s} "
              f"| {'CLOGIT':>6s} {'CI':>12s} {'ratio':>6s} {'CI':>12s}  LOO ratio")
        for key, r in E.items():
            md, g = key.split("|")
            loo = res["leave_one_out_range_clogit"].get(key) if E is res["estimates"] else None
            print(f"  {md:10s} {g:9s} {r['n_pairs']:6d} {r['n_informative']:6d} {f2(r['lpm'])} "
                  f"{f2(r.get('ratio_lpm'))} | {f2(r['clogit'])} {c2(r.get('clogit_ci')):>12s} "
                  f"{f2(r.get('ratio_clogit'))} {c2(r.get('ratio_clogit_ci')):>12s}  "
                  f"{c2(loo) if loo else ''}")
    print("\nA cells furthest above the prior (mean of seven models):")
    for r in res["a_cells_top"]:
        print(f"  {r['modality']:10s} {r['task']:26s} {r['format']:16s} n={r['n']:4d} "
              f"mean {r['mean_acc']:5.1f} prior {r['prior']:5.1f} max {r['max_acc']:5.1f} "
              f"size-limit {r['size_limit_share']:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
