#!/usr/bin/env python3
"""Do the residual gaps differ between models? (appendix "Statistical details")

    python scripts/analysis/residual_heterogeneity.py

For the three models run on all expressive-suite pairs, the residual gap is computed on one
shared question set per modality (questions answerable in every format under the strict labels,
outside near-constant templates). The object-cluster bootstrap uses the same resamples for all
models, so the difference of two models' gaps has its own interval. Each model keeps the best
and worst format chosen on the full sample (the naive gap of the main table). The comparison is
post hoc and the three pairwise intervals are not adjusted for multiplicity.

Also reports how many data objects (clusters) stand behind each question set.

Writes scripts/analysis/residual_heterogeneity.json (counts, gaps and intervals only).
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
os.chdir(ROOT)
import review_acl_r3_stats as st  # noqa: E402
import review_common as rc  # noqa: E402
import v2_analysis as v2a  # noqa: E402
import v2_multimodel as mm  # noqa: E402

OUT = os.path.join(HERE, "residual_heterogeneity.json")
B = 5000
FULL = ["Qwen2.5-VL-7B", "Qwen2.5-VL-32B", "Qwen3-VL-8B"]
PAIRS = (("Qwen3-VL-8B", "Qwen2.5-VL-7B"), ("Qwen3-VL-8B", "Qwen2.5-VL-32B"),
         ("Qwen2.5-VL-7B", "Qwen2.5-VL-32B"))


def require_ett():
    """Stop with a clear message on a release tree whose ETT-derived items are still redacted."""
    with open(os.path.join(ROOT, "benchmark", "realworld_test.jsonl"), encoding="utf-8") as fh:
        if '"ett_redacted": true' in fh.read():
            raise SystemExit("ETT items are redacted; run scripts/data/rebuild_ett.py --restore . "
                             "first (e.g. python scripts/data/rebuild_ett.py --download --restore .)")


def clusters(qs, q2d):
    c = Counter(q2d[q] for q in qs)
    return {"n_q": len(qs), "n_obj": len(c), "max_q_per_obj": max(c.values()),
            "median_q_per_obj": float(np.median(list(c.values())))}


def main():
    require_ett()
    meta = rc.load_bench()
    q2d = {q: b["data_id"] for q, b in meta.items()}
    nc = rc.near_constant()
    strict, nonstrict = rc.v2_cats(meta, strict=True), rc.v2_cats(meta)
    em_all = st.load_v2_all()
    sub = [s["name"] for s in mm.MODELS if s["subset"] and "1 tile" not in s["name"]]
    sets = {}
    for name in FULL + sub:
        em = em_all[name]
        smp, smp_ns = st.v2_samples(em, meta, nc, strict), st.v2_samples(em, meta, nc, nonstrict)
        for md in ("tabular", "graph"):
            sets[(name, md)] = v2a.complete(em, smp[md]["answerable"], rc.FORMATS[md])
        sets[(name, "tabular_nonstrict")] = v2a.complete(
            em, smp_ns["tabular"]["answerable"], rc.FORMATS["tabular"])
        sets[(name, "series3")] = v2a.complete(
            em, smp["timeseries"]["all_exclNC"], ["line_plot", "heatmap", "text_only"])
    out = {"B": B, "cluster_counts": {}, "heterogeneity": {}}
    for grp, names in (("all_pairs_models", FULL), ("subset_models", sub)):
        rec = {}
        for md in ("tabular", "graph", "tabular_nonstrict", "series3"):
            qsets = {frozenset(sets[(n, md)]) for n in names}
            assert len(qsets) == 1, (grp, md)  # one shared question set per group
            qs = sets[(names[0], md)]
            if qs:
                rec[md] = clusters(qs, q2d)
        out["cluster_counts"][grp] = rec

    for md in ("tabular", "graph"):
        fm = rc.FORMATS[md]
        qs = sets[(FULL[0], md)]
        mats = {n: st.obj_matrix(em_all[n], qs, fm, q2d) for n in FULL}
        n_per_obj = mats[FULL[0]][1]
        idx = np.random.default_rng(0).integers(0, len(n_per_obj), size=(B, len(n_per_obj)))
        nb = n_per_obj[idx].sum(1)
        gaps, boot = {}, {}
        for n in FULL:
            s = mats[n][0]
            tot = s.sum(0)
            b, w = int(np.argmax(tot)), int(np.argmin(tot))
            sb = s[idx].sum(1)
            boot[n] = 100 * (sb[:, b] - sb[:, w]) / nb
            gaps[n] = {"gap": round(100 * (tot[b] - tot[w]) / n_per_obj.sum(), 2),
                       "best": fm[b], "worst": fm[w]}
        diffs = {}
        for a, b_ in PAIRS:
            dd = boot[a] - boot[b_]
            lo, hi = np.percentile(dd, [2.5, 97.5])
            diffs[f"{a} minus {b_}"] = {"est": round(gaps[a]["gap"] - gaps[b_]["gap"], 2),
                                        "lo": round(float(lo), 1), "hi": round(float(hi), 1)}
        out["heterogeneity"][md] = {"n_q": len(qs), "n_obj": len(n_per_obj), "gaps": gaps,
                                    "pairwise_differences": diffs}
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
