"""Map each RobustCQA question to the table cells its gold answer depends on (protocol section b,
RobustCQA step 1).

Writes work/rcqa_qmap.jsonl: one record per question with kind in
{single, two_cell, zero (C), unmapped (U)} and the needed cells [(row_idx, col_idx), ...].
"""
from __future__ import annotations

import itertools
import json
import math
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(HERE, "data", "robustcqa", "repo")
OUT = os.path.join(HERE, "work", "rcqa_qmap.jsonl")

NUM_RE = re.compile(r"^[-+]?\d*\.?\d+(e[-+]?\d+)?$", re.I)


def parse_gold(label: str) -> tuple[float | None, int]:
    s = label.strip().replace(",", "").replace("$", "").replace("%", "").strip()
    s = re.sub(r"\s*(billion|million|thousand|percent|k|m|bn)\.?$", "", s, flags=re.I).strip()
    if not NUM_RE.match(s):
        return None, 0
    dec = len(s.split(".")[1]) if "." in s else 0
    return float(s), dec


def close(x: float, g: float, dec: int) -> bool:
    if math.isclose(x, g, rel_tol=1e-9, abs_tol=1e-9):
        return True
    return math.isclose(round(x, dec), g, rel_tol=1e-9, abs_tol=1e-9)


def table_cells(df: pd.DataFrame) -> list[tuple[int, int, float]]:
    cells = []
    for j in range(1, df.shape[1]):
        col = pd.to_numeric(df.iloc[:, j], errors="coerce")
        for i, v in enumerate(col):
            if pd.notna(v):
                cells.append((i, j, float(v)))
    return cells


def mention_score(df: pd.DataFrame, q: str, cells: list[tuple[int, int]]) -> int:
    ql = q.lower()
    s = 0
    for i, j in cells:
        s += str(df.iloc[i, 0]).lower() in ql
        s += str(df.columns[j]).lower() in ql
    return s


def disambiguate(df, q, cands: list[list[tuple[int, int]]]) -> list[list[tuple[int, int]]]:
    if len(cands) <= 1:
        return cands
    sc = [mention_score(df, q, c) for c in cands]
    best = max(sc)
    return [c for c, s in zip(cands, sc) if s == best]


FUNCS = {
    "a+b": lambda a, b: a + b, "a-b": lambda a, b: a - b, "|a-b|": lambda a, b: abs(a - b),
    "a/b": lambda a, b: a / b if b else float("nan"), "mean": lambda a, b: (a + b) / 2,
}


def map_question(split: str, imgname: str, query: str, label: str) -> dict:
    df = pd.read_csv(os.path.join(REPO, "final_data", split, "tables", imgname + ".csv"))
    g, dec = parse_gold(label)
    rec = {"split": split, "imgname": imgname, "query": query, "label": label, "gold": g}
    if g is None:
        return {**rec, "kind": "unmapped", "reason": "non-numeric gold", "needed": []}
    if g == 0:
        return {**rec, "kind": "zero", "reason": "gold 0: scorer divides by zero", "needed": []}
    if "year" in query.lower() and 1900 <= g <= 2100 and float(g).is_integer():
        return {**rec, "kind": "unmapped", "reason": "year answer", "needed": []}
    cells = table_cells(df)
    single = [[(i, j)] for i, j, v in cells if close(v, g, dec)]
    single = disambiguate(df, query, single)
    if single:
        needed = sorted({c for cand in single for c in cand})
        return {**rec, "kind": "single", "func": "cell", "needed": needed,
                "n_candidates": len(single)}
    two = []
    for (i1, j1, a), (i2, j2, b) in itertools.permutations(cells, 2):
        for name, f in FUNCS.items():
            if name in ("a+b", "mean", "|a-b|") and (i1, j1) > (i2, j2):
                continue
            v = f(a, b)
            if v == v and close(v, g, dec):
                two.append(([(i1, j1), (i2, j2)], name))
    if two:
        kept = disambiguate(df, query, [c for c, _ in two])
        funcs = sorted({n for c, n in two if c in kept})
        needed = sorted({c for cand in kept for c in cand})
        if len(kept) > 3:
            return {**rec, "kind": "unmapped", "reason": f"{len(kept)} two-cell candidates",
                    "needed": []}
        return {**rec, "kind": "two_cell", "func": "/".join(funcs), "needed": needed,
                "n_candidates": len(kept)}
    return {**rec, "kind": "unmapped", "reason": "no <=2-cell match", "needed": []}


def main() -> None:
    rows = [json.loads(l) for l in open(os.path.join(HERE, "work", "rcqa_all_pairs.jsonl"))]
    qs = {}
    for r in rows:
        qs.setdefault(r["qid"], r)
    out = []
    for qid in sorted(qs):
        r = qs[qid]
        m = map_question(r["split"], r["imgname"], r["query"], r["label"])
        m["qid"] = qid
        out.append(m)
    with open(OUT, "w") as fh:
        for m in out:
            fh.write(json.dumps(m) + "\n")
    from collections import Counter
    print(Counter(m["kind"] for m in out))
    print(Counter(m.get("reason") for m in out if m["kind"] == "unmapped"))
    print(Counter(m.get("n_candidates") for m in out if m["kind"] in ("single", "two_cell")))


if __name__ == "__main__":
    main()
