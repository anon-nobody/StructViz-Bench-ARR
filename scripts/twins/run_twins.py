#!/usr/bin/env python3
"""Twin-certificate search driver. Resumable and deterministic.

Phases (each skips work whose output file already exists):
  prep     audit labels (v1 / v2, non-strict + strict), near-constant flags, solver coverage,
           stratified sample (seed 0), per-object edit lists, timeseries suite-alias check
  answers  per object: recompute every question's answer on every single edit
  render   per job (data_id, suite, format): render the original once and every edited object;
           record pixel identity, #differing pixels, max abs channel diff (native and 448 px)
  compose  per job: random compositions of image-invariant edits for questions not certified by
           a single edit (only compositions that change some answer are rendered/verified)
  pairs    one row per (question, format, suite): certificate, witness, counts, margin

    python scripts/twins/run_twins.py --phase all --procs 32
    python scripts/twins/run_twins.py --phase render --only-sample
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import traceback
import warnings
from collections import Counter, defaultdict
from multiprocessing import Pool
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin_core as tc  # noqa: E402  (sets thread env + sys.path first)

import numpy as np  # noqa: E402

import edits as ed  # noqa: E402
import solvers as sv  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.path.join(HERE, "out")
SAMPLE_PER_CELL = 25
COMPOSE_TRIES = 40     # random compositions generated per job
COMPOSE_RENDER_MAX = 12  # at most this many are rendered per job
MAIN_EXCLUDE = {"subprec"}  # families not used for the headline certificate


def jdump(path: str, obj: Any) -> None:
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


def jload(path: str) -> Any:
    with open(path) as fh:
        return json.load(fh)


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)


# ------------------------------------------------------------------------------- prep
def audit_labels(bench: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, str]]]:
    """qid -> {"v1": {fmt: cat}, "v1_strict": ..., "v2": ..., "v2_strict": ...}."""
    import review_common as rc
    import v2_analysis as v2a
    meta = {r["question_id"]: r for r in bench}
    v1 = rc.v1_cats(meta)
    v1s = rc.v1_cats(meta, strict=True)
    v2 = rc.v2_cats(meta)
    v2s = rc.v2_cats(meta, strict=True)
    out = {}
    for q, r in meta.items():
        d = {"v1": v1[q], "v1_strict": v1s[q], "v2": dict(v2[q]), "v2_strict": dict(v2s[q])}
        if r["modality"] == "graph":  # text_only_deg is dropped by rc.v2_cats
            full = v2a.classify_v2(r, dict(v2a.V2_DEFAULTS))
            d["v2"]["text_only_deg"] = full["text_only_deg"]
            d["v2_strict"]["text_only_deg"] = v2a.strictify_v2(r, full)["text_only_deg"]
        out[q] = d
    return out


def near_constant_cells(bench: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """(modality, task) whose majority answer covers >= 90% (prior_and_subsets.py 1(c))."""
    cnt: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for b in bench:
        cnt[(b["modality"], b["task"])][str(b["answer"]).strip().lower()] += 1
    cells = {k for k, c in cnt.items() if max(c.values()) / sum(c.values()) >= 0.90}
    n = sum(sum(cnt[k].values()) for k in cells)
    assert len(cells) == 10 and n == 556, (len(cells), n)
    return cells


def check_ts_alias(objs: dict[str, Any]) -> bool:
    """Are the four timeseries drawings identical in v1 and v2 for every original object?"""
    ok = True
    for d, o in objs.items():
        if o["modality"] != "timeseries":
            continue
        for f in ("line_plot", "heatmap", "gaf", "recurrence_plot"):
            a = tc.digest(tc.render_one("timeseries", o["data"], "v1", f))
            b = tc.digest(tc.render_one("timeseries", o["data"], "v2", f))
            ok &= a == b
    return ok


def phase_prep() -> None:
    os.makedirs(OUT, exist_ok=True)
    bench = tc.load_bench_rows()
    objs = tc.objects(bench)
    val_path = os.path.join(OUT, "solver_validation.json")
    if not os.path.exists(val_path):
        raise SystemExit("run validate_solvers.py first")
    val = jload(val_path)
    included = {k for k, v in val["templates"].items() if v["included"]}
    labels = audit_labels(bench)
    ncells = near_constant_cells(bench)
    qinfo = {}
    for r in bench:
        q = r["question_id"]
        qinfo[q] = {"data_id": r["data_id"], "modality": r["modality"], "task": r["task"],
                    "template": sv.template_key(r),
                    "solver_included": sv.template_key(r) in included,
                    "near_constant": (r["modality"], r["task"]) in ncells,
                    "labels": labels[q]}
    # stratified sample: (modality, format, suite, non-strict audit class), seed 0,
    # among questions whose template has a validated solver
    rng = random.Random(0)
    cells: dict[tuple[str, str, str, str], list[str]] = defaultdict(list)
    for q in sorted(qinfo):
        i = qinfo[q]
        if not i["solver_included"]:
            continue
        for suite in tc.SUITES:
            for f in tc.formats(i["modality"], suite):
                cells[(i["modality"], f, suite, i["labels"][suite][f])].append(q)
    sample = []
    for k in sorted(cells):
        qs = cells[k]
        pick = qs if len(qs) <= SAMPLE_PER_CELL else rng.sample(qs, SAMPLE_PER_CELL)
        for q in sorted(pick):
            sample.append([q, k[1], k[2]])
    cell_sizes = {"|".join(k): [len(v), min(len(v), SAMPLE_PER_CELL)] for k, v in cells.items()}
    alias = check_ts_alias(objs)
    jdump(os.path.join(OUT, "prep.json"), {"qinfo": qinfo, "sample": sample,
                                           "cell_sizes": cell_sizes, "ts_drawings_alias": alias})
    n_edits = Counter()
    for d, o in objs.items():
        p = os.path.join(OUT, "edits", safe(d) + ".json")
        if not os.path.exists(p):
            jdump(p, ed.enumerate_edits(o["modality"], o["data"], d))
        n_edits[o["modality"]] += len(jload(p))
    print("prep done: sample pairs", len(sample), "cells", len(cells), "ts alias", alias,
          "edits", dict(n_edits))


# ------------------------------------------------------------------------------- answers
def _answers_job(args: tuple[str]) -> str:
    (d,) = args
    p = os.path.join(OUT, "answers", safe(d) + ".json")
    if os.path.exists(p):
        return d
    bench = _G["bench_by_obj"][d]
    o = _G["objs"][d]
    rows = [r for r in bench if _G["qinfo"][r["question_id"]]["solver_included"]]
    E = jload(os.path.join(OUT, "edits", safe(d) + ".json"))
    base = sv.answers_for_object(rows, o["modality"], o["data"])
    changed: dict[str, dict[str, str]] = {r["question_id"]: {} for r in rows}
    n_none: Counter = Counter()
    t0 = time.time()
    for e in E:
        new = sv.answers_for_object(rows, o["modality"], ed.apply_edit(o["modality"], o["data"],
                                                                       e["op"]))
        for r in rows:
            a = new[r["question_id"]]
            if a is None:
                n_none[r["question_id"]] += 1
            elif sv.changed(a, r["answer"]):
                changed[r["question_id"]][str(e["eid"])] = str(a)
    jdump(p, {"base": base, "changed": changed, "n_none": dict(n_none), "n_edits": len(E),
              "seconds": time.time() - t0})
    return d


# ------------------------------------------------------------------------------- render
def _render_job(args: tuple[str, str, str]) -> tuple[str, str, str, float]:
    d, suite, f = args
    p = os.path.join(OUT, "renders", suite, f, safe(d) + ".json")
    if os.path.exists(p):
        return d, suite, f, 0.0
    o = _G["objs"][d]
    m = o["modality"]
    E = jload(os.path.join(OUT, "edits", safe(d) + ".json"))
    t0 = time.time()
    base = np.asarray(tc.render_one(m, o["data"], suite, f))
    base_s = tc.downscale(base)
    rec = []
    for e in E:
        img = np.asarray(tc.render_one(m, ed.apply_edit(m, o["data"], e["op"]), suite, f))
        same_shape = img.shape == base.shape
        if same_shape and np.array_equal(img, base):
            rec.append([e["eid"], 1, 0, 0, 0, 0, 1])
            continue
        n, mx = tc.pixel_diff(base, img)
        n4, mx4 = tc.pixel_diff(base_s, tc.downscale(img))
        rec.append([e["eid"], 0, n, mx, n4, mx4, int(same_shape)])
    again = np.asarray(tc.render_one(m, o["data"], suite, f))
    assert again.shape == base.shape and np.array_equal(again, base), ("state leak", d, suite, f)
    dt = time.time() - t0
    jdump(p, {"data_id": d, "suite": suite, "format": f, "shape": list(base.shape),
              "fields": ["eid", "identical", "ndiff", "maxdiff", "ndiff448", "maxdiff448",
                         "same_shape"], "records": rec, "seconds": dt})
    return d, suite, f, dt


def render_path(d: str, suite: str, f: str, alias: bool) -> str:
    if alias and suite == "v2" and _G["objs"][d]["modality"] == "timeseries" and \
            f != "text_only":
        suite = "v1"
    return os.path.join(OUT, "renders", suite, f, safe(d) + ".json")


# ------------------------------------------------------------------------------- compose
def _saturated(E: list[dict[str, Any]], inv: list[int]) -> list[list[int]]:
    """One composition per edit family: every image-invariant edit of that family (at most
    one per cell / point), deletions applied from the highest index down."""
    by: dict[str, list[int]] = defaultdict(list)
    for i in inv:
        by[E[i]["family"]].append(i)
    out = []
    for fam_, ids in sorted(by.items()):
        if len(ids) < 2:
            continue
        seen, keep = set(), []
        for i in ids:
            op = E[i]["op"]
            tgt = (tuple(op[1:3]) if len(op) == 4 else (op[1],)) if op[0] == "set" else None
            if tgt is not None and tgt in seen:
                continue
            seen.add(tgt)
            keep.append(i)
        if E[keep[0]]["op"][0] == "del":
            keep.sort(key=lambda i: -E[i]["op"][1])
        out.append(keep)
    return out


def _compose_job(args: tuple[str, str, str]) -> str:
    """Compositions of image-invariant edits for questions with no single-edit certificate:
    first one 'saturated' composition per family, then COMPOSE_TRIES random subsets of 2-8
    invariant edits. A composition is rendered only if it changes an open question's answer;
    a certificate needs the composed image to be pixel-identical (re-verified here)."""
    d, suite, f = args
    p = os.path.join(OUT, "compose2", suite, f, safe(d) + ".json")
    if os.path.exists(p):
        return d
    o = _G["objs"][d]
    m = o["modality"]
    E = jload(os.path.join(OUT, "edits", safe(d) + ".json"))
    R = jload(render_path(d, suite, f, _G["alias"]))
    A = jload(os.path.join(OUT, "answers", safe(d) + ".json"))
    inv = [r[0] for r in R["records"] if r[1] == 1 and E[r[0]]["family"] not in MAIN_EXCLUDE]
    rows = [r for r in _G["bench_by_obj"][d] if _G["qinfo"][r["question_id"]]["solver_included"]]
    inv_set = set(inv)
    open_q = [r for r in rows
              if not any(int(e) in inv_set for e in A["changed"][r["question_id"]])]
    result = {"tried": 0, "rendered": 0, "verified": 0, "per_q": {}}
    if len(inv) < 2 or not open_q:
        jdump(p, result)
        return d
    rng = random.Random(ed.seed_of(f"{d}|{suite}|{f}"))
    combos = _saturated(E, inv)
    for _ in range(COMPOSE_TRIES):
        k = rng.choice([2, 3, 4, 6, 8])
        combos.append(sorted(rng.sample(inv, min(k, len(inv)))))
    base = None
    n_rand_rendered = 0
    for ci, combo in enumerate(combos):
        is_rand = ci >= len(combos) - COMPOSE_TRIES
        if is_rand and n_rand_rendered >= COMPOSE_RENDER_MAX:
            break
        raw2 = ed.apply_ops(m, o["data"], [E[i]["op"] for i in combo])
        result["tried"] += 1
        new = sv.answers_for_object(open_q, m, raw2)
        hit = [r["question_id"] for r in open_q
               if new[r["question_id"]] is not None and sv.changed(new[r["question_id"]],
                                                                    r["answer"])]
        for r in open_q:
            result["per_q"].setdefault(r["question_id"], {"tried": 0, "witness": None})
            result["per_q"][r["question_id"]]["tried"] += 1
        if not hit or all(result["per_q"][q]["witness"] for q in hit):
            continue
        if base is None:
            base = np.asarray(tc.render_one(m, o["data"], suite, f))
        img = np.asarray(tc.render_one(m, raw2, suite, f))
        result["rendered"] += 1
        n_rand_rendered += is_rand
        if img.shape == base.shape and np.array_equal(img, base):
            result["verified"] += 1
            for q in hit:
                if result["per_q"][q]["witness"] is None:
                    result["per_q"][q]["witness"] = {"eids": combo, "new_answer": str(new[q]),
                                                     "kind": "random" if is_rand else
                                                     "saturated"}
    jdump(p, result)
    return d


# ------------------------------------------------------------------------------- driver
_G: dict[str, Any] = {}


def _init_globals() -> None:
    bench = tc.load_bench_rows()
    _G["objs"] = tc.objects(bench)
    by = defaultdict(list)
    for r in bench:
        by[r["data_id"]].append(r)
    _G["bench_by_obj"] = dict(by)
    prep = jload(os.path.join(OUT, "prep.json"))
    _G["qinfo"] = prep["qinfo"]
    _G["sample"] = prep["sample"]
    _G["alias"] = prep["ts_drawings_alias"]


def all_jobs(only_sample: bool) -> list[tuple[str, str, str]]:
    need = set()
    for q, f, s in _G["sample"]:
        need.add((_G["qinfo"][q]["data_id"], s, f))
    jobs = []
    for d, o in _G["objs"].items():
        for s in tc.SUITES:
            for f in tc.formats(o["modality"], s):
                if _G["alias"] and o["modality"] == "timeseries" and s == "v2" and \
                        f != "text_only":
                    continue  # identical to the v1 drawing (checked in prep)
                jobs.append((d, s, f))
    if _G["alias"]:  # sample needs on v2 TS drawings are served by the v1 job
        need = {(d, "v1", f) if (_G["objs"][d]["modality"] == "timeseries" and s == "v2"
                                 and f != "text_only") else (d, s, f) for d, s, f in need}
    cost = {d: len(jload(os.path.join(OUT, "edits", safe(d) + ".json"))) for d in _G["objs"]}
    jobs.sort(key=lambda j: (j not in need, -cost[j[0]], j))
    if only_sample:
        jobs = [j for j in jobs if j in need]
    return jobs


def run_pool(fn, jobs, procs, label):
    t0 = time.time()
    done = 0
    with Pool(procs, initializer=_init_globals, maxtasksperchild=25) as pool:
        for res in pool.imap_unordered(_wrap, [(fn.__name__, j) for j in jobs]):
            done += 1
            if isinstance(res, str) and res.startswith("ERROR"):
                print(res, flush=True)
            if done % 50 == 0 or done == len(jobs):
                print(f"[{label}] {done}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)


def _wrap(arg):
    name, job = arg
    try:
        return globals()[name](job)
    except Exception:  # noqa: BLE001
        return "ERROR " + repr(job) + "\n" + traceback.format_exc()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all",
                    choices=["prep", "answers", "render", "compose", "all"])
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--only-sample", action="store_true")
    ap.add_argument("--only", default=None, help="comma-separated data_ids (timing)")
    a = ap.parse_args()
    if not os.path.exists(os.path.join(OUT, "prep.json")):
        phase_prep()
    _init_globals()
    ids = sorted(_G["objs"]) if not a.only else a.only.split(",")
    if a.phase in ("answers", "all"):
        run_pool(_answers_job, [(d,) for d in ids], a.procs, "answers")
    jobs = all_jobs(a.only_sample)
    if a.only:
        jobs = [j for j in jobs if j[0] in ids]
    if a.phase in ("render", "all"):
        run_pool(_render_job, jobs, a.procs, "render")
    if a.phase in ("compose", "all"):
        cj = []
        for d, s, f in jobs:
            fs = [(d, s, f)]
            if _G["alias"] and _G["objs"][d]["modality"] == "timeseries" and s == "v1" and \
                    f != "text_only":
                fs.append((d, "v2", f))
            cj += [j for j in fs if os.path.exists(render_path(*j, _G["alias"]))]
        run_pool(_compose_job, cj, a.procs, "compose")


if __name__ == "__main__":
    main()
