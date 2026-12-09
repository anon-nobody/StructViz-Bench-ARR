"""Step 2 decomposition (protocol sections c, d; see scripts/prior_audit/PROTOCOL.md). Run only
after the audit labels are frozen.

    python -I scripts/prior_audit/code/analyze.py
Writes work/results.json and prints the result tables.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = 5000
ANCHOR = "7dv"
PRINTED = {"7dv", "7dii", "7dvi"}


# ----------------------------------------------------------------------------- scorers
_REPO_METRIC = None


def modified_modified_relaxed_accuracy(question: str, target: str, prediction: str,
                                       max_relative_change: float = 0.05) -> bool:
    """RobustCQA's own scorer, loaded from a local clone of the benchmark's repository
    (data/robustcqa/repo/Evaluation_Metric.py); the benchmark's code is not redistributed here."""
    global _REPO_METRIC
    if _REPO_METRIC is None:
        path = os.path.join(HERE, "data", "robustcqa", "repo", "Evaluation_Metric.py")
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found: clone the RobustCQA repository into "
                             "data/robustcqa/repo first (see scripts/prior_audit/README.md)")
        spec = importlib.util.spec_from_file_location("robustcqa_evaluation_metric", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _REPO_METRIC = mod.modified_modified_relaxed_accuracy
    return _REPO_METRIC(question, target, prediction, max_relative_change)


def chartqa_relaxed(target: str, prediction: str) -> bool:
    def f(x):
        try:
            x = x.replace(",", "").strip()
            return float(x.rstrip("%")) / (100.0 if x.endswith("%") else 1.0)
        except ValueError:
            return None
    pt, tt = f(prediction), f(target)
    if pt is not None and tt is not None:
        return abs(pt - tt) <= 0.05 * abs(tt) if tt != 0 else pt == 0
    return prediction.strip().lower() == target.strip().lower()


def normalise(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^[$\u20ac\u00a3\u00a5]\s*", "", s)
    s = re.sub(r"\s*(million|billion|thousand|percent|per cent|%)\.?$", "", s, flags=re.I)
    return s.strip()


def clean(raw: str) -> str:
    s = raw.strip().split("\n")[0].strip()
    return s.rstrip(".").strip()


# ----------------------------------------------------------------------------- stats
def boot(fn, units, rng):
    vals = []
    n = len(units)
    for _ in range(B):
        idx = rng.integers(0, n, n)
        vals.append(fn([units[i] for i in idx]))
    return np.array(vals, float)


def ci(a):
    a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [None, None]


def verdict(g_all, g_ci, share, s_ci):
    if g_all is None or g_all < 0.03 or g_ci[0] is None or g_ci[0] <= 0:
        return "no gap to decompose"
    if share >= 0.5 and s_ci[0] is not None and s_ci[0] > 0.25:
        return "H supported"
    if share <= 0.2 and s_ci[1] is not None and s_ci[1] < 0.4:
        return "H dead"
    return "mixed"


# ----------------------------------------------------------------------------- RobustCQA
def rcqa():
    man = {r["pair_id"]: r for r in map(json.loads, open(os.path.join(HERE, "work", "rcqa_manifest.jsonl")))}
    raw = {r["pair_id"]: r["raw"] for r in map(json.loads, open(os.path.join(HERE, "work", "rcqa_qwen_raw.jsonl")))}
    lab = {r["pair_id"]: r for r in map(json.loads, open(os.path.join(HERE, "labels", "rcqa_labels.jsonl")))}
    acc, acc2 = {}, {}
    for pid, r in man.items():
        if pid not in raw:
            continue
        p = clean(raw[pid])
        acc[pid] = float(modified_modified_relaxed_accuracy(r["query"], r["label"], p))
        acc2[pid] = float(chartqa_relaxed(r["label"], p))
    out = {"n_scored": len(acc), "n_manifest": len(man)}
    byq = defaultdict(dict)
    for pid, r in man.items():
        if pid in acc and r["pert"] != "no_image":
            byq[r["qid"]][r["pert"]] = pid

    def present(pid, split):
        l = lab[pid]["label"]
        return l != "A" if split == "primary" else l in ("V", "R")

    mapped_q = [q for q in byq if ANCHOR in byq[q] and lab[byq[q][ANCHOR]]["label"] not in ("U", "C")]
    all_q = [q for q in byq if ANCHOR in byq[q]]
    out["n_questions_mapped"] = len(mapped_q)
    out["n_questions_all"] = len(all_q)

    accn, accn2 = {}, {}
    for pid, r in man.items():
        if pid in raw:
            p = normalise(clean(raw[pid]))
            accn[pid] = float(modified_modified_relaxed_accuracy(r["query"], r["label"], p))
            accn2[pid] = float(chartqa_relaxed(r["label"], p))
    for scorer, A in (("repo_metric", acc), ("chartqa_relaxed", acc2),
                      ("repo_metric_normalised", accn), ("chartqa_relaxed_normalised", accn2)):
        res = {}
        prior = {r["qid"]: A[pid] for pid, r in man.items()
                 if r["pert"] == "no_image" and pid in A}
        # per-family accuracy (descriptive)
        fam = defaultdict(list)
        for pid, r in man.items():
            if pid in A and r["pert"] != "no_image":
                fam[r["family"]].append(A[pid])
        res["family_acc_all"] = {k: [float(np.mean(v)), len(v)] for k, v in sorted(fam.items())}
        res["no_image_acc"] = float(np.mean(list(prior.values())))

        # ---- primary contrast: annotated (7dv) vs unannotated
        def contrast_units(qs, mapped_only):
            units = []
            for q in qs:
                a = byq[q][ANCHOR]
                pairs = []
                for pert, pid in byq[q].items():
                    if pert in PRINTED:
                        continue
                    if mapped_only and lab[pid]["label"] in ("U", "C"):
                        continue
                    pairs.append((A[a] - A[pid], pid))
                if pairs:
                    units.append((q, a, pairs))
            return units

        def g_all(units):
            return float(np.mean([np.mean([c for c, _ in p]) for _, _, p in units])) if units else np.nan

        def g_present(units, split):
            vals = []
            for q, a, p in units:
                if not present(a, split):
                    continue
                keep = [c for c, pid in p if present(pid, split)]
                if keep:
                    vals.append(np.mean(keep))
            return float(np.mean(vals)) if vals else np.nan

        rng = np.random.default_rng(0)
        U_map = contrast_units(mapped_q, True)
        U_all = contrast_units(all_q, False)
        prim = {"G_all_fullset": g_all(U_all), "G_all_fullset_ci": ci(boot(g_all, U_all, rng)),
                "n_q_mapped": len(U_map)}
        for split in ("primary", "secondary"):
            rng = np.random.default_rng(0)
            ga, gp = g_all(U_map), g_present(U_map, split)
            bs_a, bs_p = [], []
            n = len(U_map)
            for _ in range(B):
                idx = rng.integers(0, n, n)
                s = [U_map[i] for i in idx]
                bs_a.append(g_all(s))
                bs_p.append(g_present(s, split))
            bs_a, bs_p = np.array(bs_a), np.array(bs_p)
            sh = 1 - gp / ga if ga else np.nan
            bsh = 1 - bs_p / bs_a
            n_pairs = sum(len(p) for _, _, p in U_map)
            n_abs = sum(1 for _, a, p in U_map for _, pid in p if not (present(a, split) and present(pid, split)))
            prim[split] = {"G_all": ga, "G_all_ci": ci(bs_a), "G_present": gp, "G_present_ci": ci(bs_p),
                           "share": sh, "share_ci": ci(bsh), "n_contrast_pairs": n_pairs,
                           "n_contrast_pairs_with_absent": n_abs,
                           "verdict": verdict(ga, ci(bs_a), sh, ci(bsh))}
        qmap = {q["qid"]: q for q in map(json.loads, open(os.path.join(HERE, "work", "rcqa_qmap.jsonl")))}
        U_single = [u for u in U_map if qmap[u[0]]["kind"] == "single"]
        rng = np.random.default_rng(0)
        bs_a, bs_p = [], []
        for _ in range(B):
            sm = [U_single[i] for i in rng.integers(0, len(U_single), len(U_single))]
            bs_a.append(g_all(sm))
            bs_p.append(g_present(sm, "secondary"))
        ga, gp = g_all(U_single), g_present(U_single, "secondary")
        prim["single_cell_secondary"] = {"n_q": len(U_single), "G_all": ga, "G_present": gp,
                                         "share": 1 - gp / ga if ga else np.nan,
                                         "share_ci": ci(1 - np.array(bs_p) / np.array(bs_a))}
        res["annotated_vs_unannotated"] = prim

        # ---- secondary contrast: best vs worst family (anchored on 7dv)
        def fam_d(qs, split=None):
            d = defaultdict(list)
            for q in qs:
                a = byq[q][ANCHOR]
                if split and not present(a, split):
                    continue
                per = defaultdict(list)
                for pert, pid in byq[q].items():
                    if pert == ANCHOR or lab[pid]["label"] in ("U", "C"):
                        continue
                    if split and not present(pid, split):
                        continue
                    per[man[pid]["family"]].append(A[a] - A[pid])
                for f, v in per.items():
                    d[f].append(np.mean(v))
            return d

        d0 = fam_d(mapped_q)
        npairs = Counter(man[pid]["family"] for q in mapped_q for pert, pid in byq[q].items()
                         if pert != ANCHOR and lab[pid]["label"] not in ("U", "C"))
        elig = {f: float(np.mean(v)) for f, v in d0.items() if npairs[f] >= 60}
        best, worst = min(elig, key=elig.get), max(elig, key=elig.get)
        sec = {"d_F": elig, "n_pairs": {f: npairs[f] for f in elig}, "best": best, "worst": worst}

        def bw(qs, split=None):
            d = fam_d(qs, split)
            if not d.get(worst) or not d.get(best):
                return np.nan
            return float(np.mean(d[worst]) - np.mean(d[best]))

        for split in ("primary", "secondary"):
            rng = np.random.default_rng(0)
            ga, gp = bw(mapped_q), bw(mapped_q, split)
            bs_a, bs_p = [], []
            n = len(mapped_q)
            for _ in range(B):
                s = [mapped_q[i] for i in rng.integers(0, n, n)]
                bs_a.append(bw(s))
                bs_p.append(bw(s, split))
            bs_a, bs_p = np.array(bs_a), np.array(bs_p)
            sh = 1 - gp / ga if ga else np.nan
            sec[split] = {"G_all": ga, "G_all_ci": ci(bs_a), "G_present": gp, "G_present_ci": ci(bs_p),
                          "share": sh, "share_ci": ci(1 - bs_p / bs_a),
                          "verdict": verdict(ga, ci(bs_a), sh, ci(1 - bs_p / bs_a))}
        res["best_vs_worst"] = sec

        # ---- accuracy by label vs question-only prior
        bylab = defaultdict(list)
        for q in mapped_q:
            for pert, pid in byq[q].items():
                l = lab[pid]["label"]
                if l in ("U", "C"):
                    continue
                bylab[l].append((A[pid], prior.get(q, np.nan)))
        res["acc_by_label"] = {l: {"n": len(v), "acc": float(np.mean([a for a, _ in v])),
                                   "prior_same_q": float(np.nanmean([p for _, p in v]))}
                               for l, v in sorted(bylab.items())}
        out[scorer] = res
    return out


# ----------------------------------------------------------------------------- IsoBench
def isobench():
    import pandas as pd

    labs = {(r["task"], r["idx"]): r for r in map(json.loads, open(os.path.join(HERE, "labels", "iso_labels.jsonl")))}
    base = os.path.join(HERE, "data", "isobench_eval", "repo", "isobench_results")
    models = ["gpt-5-nano", "gemini-2.5-flash", "gemini-2.5-flash-lite"]
    tasks = ["graph_connectivity", "graph_maxflow", "graph_isomorphism"]
    prior = {}
    for t in tasks:
        df = pd.read_parquet(os.path.join(HERE, "data", "isobench", "hf", t, "validation-00000-of-00001.parquet"))
        prior[t] = Counter(map(str, df["label"])).most_common(1)[0][1] / len(df)
        if t != "graph_maxflow":
            prior[t] = 0.5
    out = {"prior": prior}
    for mdl in models:
        items = []
        join_bad = 0
        for t in tasks:
            p = os.path.join(base, mdl, t + ".json")
            if not os.path.exists(p):
                continue
            recs = json.load(open(p))
            df = pd.read_parquet(os.path.join(HERE, "data", "isobench", "hf", t, "validation-00000-of-00001.parquet"))
            by = defaultdict(dict)
            for r in recs:
                by[r["sample_index"]][r["modality"]] = r
            for i in range(len(df)):
                if "text" not in by[i] or "image" not in by[i]:
                    continue
                gtl = str(df["label"][i]).lower()
                if str(by[i]["image"]["evaluation"]["ground_truth"]).lower() != gtl:
                    join_bad += 1
                items.append({"task": t, "idx": i, "label": labs[(t, i)]["label"],
                              "text": float(bool(by[i]["text"]["evaluation"]["is_correct"])),
                              "image": float(bool(by[i]["image"]["evaluation"]["is_correct"]))})
        res = {"n_items": len(items), "join_mismatch": join_bad}
        for scope in tasks + ["pooled"]:
            its = [x for x in items if scope == "pooled" or x["task"] == scope]
            aud = [x for x in its if x["label"] != "U"]
            if not aud:
                continue

            def gap(xs):
                return float(np.mean([x["text"] - x["image"] for x in xs])) if xs else np.nan

            def gpres(xs):
                return gap([x for x in xs if x["label"] == "V"])

            rng = np.random.default_rng(0)
            n = len(aud)
            ba, bp = [], []
            for _ in range(B):
                s = [aud[i] for i in rng.integers(0, n, n)]
                ba.append(gap(s))
                bp.append(gpres(s))
            ba, bp = np.array(ba), np.array(bp)
            ga, gp = gap(aud), gpres(aud)
            sh = 1 - gp / ga if ga else np.nan
            absn = [x for x in aud if x["label"] == "A"]
            pr = (np.mean([prior[x["task"]] for x in absn]) if absn else np.nan)
            res[scope] = {
                "n_all": len(its), "n_audited": n, "n_absent": len(absn),
                "G_all_allitems": gap(its), "G_all": ga, "G_all_ci": ci(ba),
                "G_present": gp, "G_present_ci": ci(bp), "share": sh, "share_ci": ci(1 - bp / ba),
                "verdict": verdict(ga, ci(ba), sh, ci(1 - bp / ba)),
                "absent_image_acc": float(np.mean([x["image"] for x in absn])) if absn else None,
                "absent_text_acc": float(np.mean([x["text"] for x in absn])) if absn else None,
                "absent_prior": float(pr) if absn else None,
                "present_image_acc": float(np.mean([x["image"] for x in aud if x["label"] == "V"])),
                "present_text_acc": float(np.mean([x["text"] for x in aud if x["label"] == "V"])),
            }
        out[mdl] = res
    return out


def main():
    res = {"isobench": isobench()}
    if os.path.exists(os.path.join(HERE, "work", "rcqa_qwen_raw.jsonl")):
        res["robustcqa"] = rcqa()
    json.dump(res, open(os.path.join(HERE, "work", "results.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float)[:20000])


if __name__ == "__main__":
    main()
