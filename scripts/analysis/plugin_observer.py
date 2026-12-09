#!/usr/bin/env python3
"""Plug-in observer on default-suite truncated tables (ACL draft, Section 4).

The audit labels a (question, table_image) pair Absent when the table has more than 12 rows
(text listing: more than 14), because the renderer shows only df.head(12) / df.head(14). This
script applies each template's answer function to the visible rows alone, scores the result
with canonical_em like a model answer, and compares it with the cross-validated question-only
prior, with each default-suite model on the same pairs, and with Qwen2.5-VL-7B answering the
question with no image at all. Object-cluster percentile bootstrap, B=5000, random.Random(0).

Writes scripts/analysis/plugin_observer_results.json.
"""
from __future__ import annotations

import ast
import json
import math
import os
import random
import re
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
os.chdir(ROOT)

import review_acl_r3_stats as r3  # noqa: E402
import review_common as rc  # noqa: E402
import scoring as sc  # noqa: E402

B = 5000
VISIBLE = {"table_image": 12, "text_only": 14}
NUM = r"(-?\d+(?:\.\d+)?)"


def load_df(r):
    d = r["data"]
    if isinstance(d, str):
        try:
            d = ast.literal_eval(d)
        except (ValueError, SyntaxError):
            d = json.loads(d)
    return d


def plug_in(q, df):
    def col(c):
        return [r[c] for r in df if isinstance(r.get(c), (int, float))
                and not (isinstance(r.get(c), float) and math.isnan(r[c]))]

    m = re.match(r"What is the (sum|average|median) of '(.+?)' across all rows", q)
    if m:
        v = col(m.group(2))
        if not v:
            return None
        x = {"sum": sum(v), "average": sum(v) / len(v), "median": statistics.median(v)}[m.group(1)]
        return f"{round(x, 2)}"
    m = re.match(r"How many rows have '(.+?)' strictly greater than " + NUM, q)
    if m:
        return str(sum(1 for x in col(m.group(1)) if x > float(m.group(2))))
    m = re.match(r"Which column has the higher average value: '(.+?)' or '(.+?)'", q)
    if m:
        a, b = col(m.group(1)), col(m.group(2))
        if not a or not b:
            return None
        return m.group(1) if sum(a) / len(a) > sum(b) / len(b) else m.group(2)
    m = re.match(r"Which '(.+?)' has the (highest|lowest) '(.+?)' value", q)
    if m:
        lab, hl, c = m.groups()
        rows = [r for r in df if isinstance(r.get(c), (int, float))]
        if not rows:
            return None
        best = max(rows, key=lambda r: r[c]) if hl == "highest" else min(rows, key=lambda r: r[c])
        return str(best.get(lab))
    m = re.match(r"Which '(.+?)' entry deviates most from the mean of '(.+?)'", q)
    if m:
        lab, c = m.groups()
        rows = [r for r in df if isinstance(r.get(c), (int, float))]
        if not rows:
            return None
        mu = sum(r[c] for r in rows) / len(rows)
        return str(max(rows, key=lambda r: abs(r[c] - mu)).get(lab))
    m = re.match(r"Do '(.+?)' and '(.+?)' appear positively or negatively correlated", q)
    if m:
        pairs = [(r[m.group(1)], r[m.group(2)]) for r in df
                 if isinstance(r.get(m.group(1)), (int, float))
                 and isinstance(r.get(m.group(2)), (int, float))]
        if len(pairs) < 3:
            return None
        xs, ys = zip(*pairs)
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        return "positive" if sum((x - mx) * (y - my) for x, y in pairs) > 0 else "negative"
    m = re.match(r"Is '(.+?)' generally increasing or decreasing across rows", q)
    if m:
        v = col(m.group(1))
        if len(v) < 2:
            return None
        mx, my = (len(v) - 1) / 2, sum(v) / len(v)
        return "increasing" if sum((i - mx) * (y - my) for i, y in enumerate(v)) > 0 \
            else "decreasing"
    return None


def boot(groups, rng):
    objs = sorted(groups)
    n = sum(len(v) for v in groups.values())
    est = 100 * sum(sum(v) for v in groups.values()) / n
    bs = []
    for _ in range(B):
        s = c = 0
        for _o in objs:
            v = groups[objs[rng.randrange(len(objs))]]
            s += sum(v)
            c += len(v)
        bs.append(100 * s / c)
    bs.sort()
    return {"est": est, "lo": bs[int(0.025 * B)], "hi": bs[int(0.975 * B) - 1], "n_q": n,
            "n_obj": len(objs)}


def main():
    meta = rc.load_bench()
    q2d = {q: b["data_id"] for q, b in meta.items()}
    cat1 = rc.v1_cats(meta)
    prior = rc.cv_prior_per_question(meta)
    EM1 = r3.load_v1_all()
    noimg = {}
    for line in open("results/v2/noimage_qwen_merged.jsonl"):
        r = json.loads(line)
        noimg[r["question_id"]] = float(sc.canonical_em(r.get("prediction"),
                                                         r.get("raw_response"), r["answer"]))
    rng = random.Random(0)
    out = {"definition": __doc__}
    for f, k in VISIBLE.items():
        g = {"plug_in": defaultdict(list), "prior": defaultdict(list),
             "no_image_qwen7b": defaultdict(list)}
        gm = defaultdict(lambda: defaultdict(list))
        tasks = defaultdict(lambda: defaultdict(list))
        uncovered = defaultdict(int)
        for q, r in meta.items():
            if r["modality"] != "tabular" or cat1[q].get(f) != "A":
                continue
            ans = plug_in(r["question"], load_df(r)[:k])
            if ans is None:
                uncovered[r["task"]] += 1
                continue
            o = q2d[q]
            hit = float(sc.canonical_em(ans, None, r["answer"]))
            g["plug_in"][o].append(hit)
            tasks[r["task"]][o].append(hit)
            g["prior"][o].append(prior[q])
            if q in noimg:
                g["no_image_qwen7b"][o].append(noimg[q])
            for m, EM in EM1.items():
                if f in EM.get(q, {}):
                    gm[m][o].append(EM[q][f])
        res = {kk: boot(v, rng) for kk, v in g.items() if v}
        res["models"] = {m: boot(v, rng) for m, v in gm.items()}
        res["by_task_plug_in"] = {t: boot(v, rng) for t, v in tasks.items()}
        res["uncovered"] = dict(uncovered)
        out[f] = res
    with open(os.path.join(HERE, "plugin_observer_results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for f in VISIBLE:
        x = out[f]
        ms = [v["est"] for v in x["models"].values()]
        print(f, {kk: round(x[kk]["est"], 1) for kk in ("plug_in", "prior", "no_image_qwen7b")},
              "models", round(min(ms), 1), round(max(ms), 1), "n", x["plug_in"]["n_q"],
              "uncovered", x["uncovered"])


if __name__ == "__main__":
    main()
