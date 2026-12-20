"""Shared loaders for the residual-gap sensitivity analyses. Read-only on project data.

Reuses scripts/analysis helpers: same question-set rule (review_acl_r3_stats.v2_samples),
same estimators (selection_corrected: naive gap with object-cluster CI, cross-fitted gap with
bootstrap CI), same seeds and resample counts.
"""
from __future__ import annotations

import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SA = os.path.join(ROOT, "scripts", "analysis")
sys.path.insert(0, SA)
os.chdir(ROOT)

import canonical_rescore as cr  # noqa: E402
import review_acl_r3_stats as st  # noqa: E402
import review_common as rc  # noqa: E402
import v2_analysis as v2a  # noqa: E402
import v2_multimodel as mm  # noqa: E402

FULL = ["Qwen2.5-VL-7B", "Qwen2.5-VL-32B", "Qwen3-VL-8B"]
MODELS = [s["name"] for s in st.V2_MODELS]
SPEC = {s["name"]: s for s in st.V2_MODELS}
TAB = rc.FORMATS["tabular"]
REL_TOL = 0.05
B_PERM = 10000


def require_ett():
    """Stop with a clear message on a release tree whose ETT-derived items are still redacted."""
    with open(os.path.join(ROOT, "benchmark", "realworld_test.jsonl"), encoding="utf-8") as fh:
        if '"ett_redacted": true' in fh.read():
            raise SystemExit("ETT items are redacted; run scripts/data/rebuild_ett.py --restore . "
                             "first (e.g. python scripts/data/rebuild_ett.py --download --restore .)")


def base():
    require_ett()
    meta = rc.load_bench()
    q2d = {q: b["data_id"] for q, b in meta.items()}
    return meta, q2d, rc.near_constant(), rc.v2_cats(meta, strict=True), rc.v2_cats(meta)


def rows_of(name):
    return v2a.dedupe(v2a.read_jsonl(os.path.join(ROOT, SPEC[name]["v2"])))[0]


def tol5(row, exact):
    """scatter_lookup_tolerance.tol5: exact, or numeric prediction within 5% of a numeric key."""
    if exact == 1:
        return 1.0
    k = rc.to_float(rc.norm(row["answer"]))
    p = rc.to_float(rc.norm(row.get("prediction", "")))
    if k is None or p is None:
        return 0.0
    return float(abs(p - k) <= REL_TOL * abs(k))


def load_em(scorer):
    """scorer in {'norm', 'strict', 'tol5'} -> {model: {q: {fmt: 0/1}}}."""
    if scorer == "norm":
        return {m: e for m, e in st.load_v2_all().items() if m in SPEC}
    if scorer == "strict":
        assert mm.SCORER is None
        return {m: mm.load_em(SPEC[m]["v2"], False)[0] for m in MODELS}
    out = {}
    for m in MODELS:
        em = {}
        for (q, f), r in rows_of(m).items():
            em.setdefault(q, {})[f] = tol5(r, float(cr.canon_raw(r)))
        out[m] = em
    return out


def qset(em, meta, nc, cats, md="tabular"):
    smp = st.v2_samples(em, meta, nc, cats)
    return v2a.complete(em, smp[md]["answerable"], rc.FORMATS[md])


def summary(em, qs, fmts, q2d):
    s = st.selection_corrected(em, qs, fmts, q2d)
    return {"n_q": int(s["n_q"]), "n_obj": int(s["n_obj"]), "best": s["naive"]["best"],
            "worst": s["naive"]["worst"], "naive": float(s["naive"]["est"]),
            "naive_ci": [float(s["naive"]["lo"]), float(s["naive"]["hi"])],
            "crossfit": float(s["split_half"]["crossfit"]["mean"]),
            "crossfit_ci": [float(s["crossfit_boot"]["lo"]), float(s["crossfit_boot"]["hi"])],
            "per_format": {k: float(v) for k, v in s["naive"]["per_format"].items()}}


def omnibus(em, qs, fmts, q2d, seed=0):
    """residual_robust.omnibus with a fresh default_rng(seed) per call (the published script
    shares one generator across models, so Monte Carlo p-values differ in the third decimal)."""
    rng = np.random.default_rng(seed)
    S, N = st.obj_matrix(em, qs, fmts, q2d)
    n = N.sum()
    obs = 100 * (S.sum(0).max() - S.sum(0).min()) / n
    m, F = S.shape
    hits = 0
    for _ in range(B_PERM):
        perm = rng.permuted(np.tile(np.arange(F), (m, 1)), axis=1)
        tot = np.take_along_axis(S, perm, axis=1).sum(0)
        if 100 * (tot.max() - tot.min()) / n >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (B_PERM + 1)


def crossfit_draws(em, qs, fmts, q2d):
    """The bootstrap draws behind selection_corrected's crossfit_boot (same seed and order).
    For models sharing a question set the object order and the random stream are identical,
    so draws are paired across models."""
    S, N = st.obj_matrix(em, qs, fmts, q2d)
    m = len(N)
    order = list(range(m))
    rng = random.Random(0)
    cb = []
    for _ in range(st.B_BOOT):
        rng.shuffle(order)
        A, B = order[: m // 2], order[m // 2:]
        Ar = [A[int(rng.random() * len(A))] for _ in A]
        Br = [B[int(rng.random() * len(B))] for _ in B]
        SA_, SB_, nA, nB = S[Ar].sum(0), S[Br].sum(0), N[Ar].sum(), N[Br].sum()
        b, w = st.pick(SA_)
        gab = 100 * (SB_[b] - SB_[w]) / nB
        b, w = st.pick(SB_)
        gba = 100 * (SA_[b] - SA_[w]) / nA
        cb.append((gab * nB + gba * nA) / (nA + nB))
    return np.array(cb)


def fmt(x, ci=None):
    s = f"{x:.1f}"
    return s if ci is None else f"{s} [{ci[0]:.1f}, {ci[1]:.1f}]"
