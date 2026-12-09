"""Generic single-edit proposals for the twin-certificate search.

Edits are generic (not derived from the audit rules or from any question): they depend only on
the data object and a seed derived from its data_id. Every edit is a dict
    {"eid": int, "family": str, "desc": str, "op": [...]}  (op is JSON-serialisable)
and apply_edit(modality, raw, op) returns a new raw object (the input is not modified).

Plausibility: numeric edits are rounded to the column's / series' stored precision (number of
decimals actually used in the data, capped at 6); integer values stay integers; edits that
round back to the original value are dropped. The family "subprec" (x(1+1e-6), unrounded) is
the only edit below stored precision; it is reported separately and is NOT used for the
headline certificate.

Families
  tabular:    num_ulp(+/-1 unit in the last stored decimal), num_rel1e-3(+/-), num_rel5e-2(+/-),
              num_x2, num_neg, subprec, cat_swap (replace by another label of the same column,
              up to 3), cat_fresh (fresh label: original reversed, or + "Q"), row_del (each row),
              row_dup_first / row_dup_last (append a copy), row_append_mean (append a row whose
              numeric cells are the column means; label cells copied from the last row),
              row_swap (each adjacent pair, plus first<->last)
  timeseries: point edits as tabular num_* / subprec at sampled positions (all if n <= 64;
              else first, last, argmax, argmin + 56 seeded-random positions), append_repeat,
              append_extrapolate, drop_first, drop_last
  graph:      edge_del (every edge), edge_add (every non-edge if <= 100, else 100 seeded),
              node_add_isolated, id_swap (for each node position, swap its id with a seeded
              random partner; node-list positions and edge order are kept, so only the labels move)
"""
from __future__ import annotations

import copy
import hashlib
import math
import random
from typing import Any

import numpy as np

TS_ALL_MAX = 64
TS_RANDOM_POS = 56
GRAPH_ADD_MAX = 100
CAT_SWAP_MAX = 3
MAX_DEC = 6


def seed_of(data_id: str) -> int:
    return int(hashlib.sha256(f"twins-seed0|{data_id}".encode()).hexdigest()[:12], 16)


def is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and \
        not (isinstance(v, float) and not math.isfinite(v))


def decimals(v: Any) -> int:
    """Stored precision of one value. Values with more than MAX_DEC decimals are float32
    numbers printed as doubles (the ETT series; for example 1.100000023841858 is
    float32(1.1)); their precision is the fewest decimals k with
    float32(round(v, k)) == float32(v)."""
    if isinstance(v, int):
        return 0
    s = repr(float(v))
    if "e" in s or "E" in s:
        return MAX_DEC
    if "." not in s:
        return 0
    d = len(s.split(".")[1].rstrip("0"))
    if d <= MAX_DEC:
        return d
    f32 = np.float32(v)
    for k in range(MAX_DEC + 1):
        if np.float32(round(float(v), k)) == f32:
            return k
    return MAX_DEC


def numeric_ladder(v: Any, dec: int) -> list[tuple[str, Any]]:
    """(family, new value) for one numeric value at stored precision `dec`."""
    out: list[tuple[str, Any]] = []
    as_int = isinstance(v, int)
    ulp = 1 if as_int else 10.0 ** (-dec)
    cands = [("num_ulp+", v + ulp), ("num_ulp-", v - ulp),
             ("num_rel1e-3+", v * 1.001), ("num_rel1e-3-", v * 0.999),
             ("num_rel5e-2+", v * 1.05), ("num_rel5e-2-", v * 0.95),
             ("num_x2", v * 2), ("num_neg", -v)]
    seen = {v}
    for fam, x in cands:
        x = int(round(x)) if as_int else round(float(x), dec)
        if not as_int and x == 0:
            x = 0.0  # avoid -0.0
        if x in seen:
            continue
        seen.add(x)
        out.append((fam, x))
    return out


# ------------------------------------------------------------------------------- tabular
def tabular_edits(raw: dict[str, Any], data_id: str) -> list[dict[str, Any]]:
    rows, cols = raw["rows"], raw["columns"]
    rng = random.Random(seed_of(data_id))
    n = len(rows)
    col_dec = {}
    for c in cols:
        vals = [r.get(c) for r in rows if is_num(r.get(c))]
        col_dec[c] = max((decimals(v) for v in vals), default=0)
    edits: list[dict[str, Any]] = []

    def add(fam, desc, op):
        edits.append({"eid": len(edits), "family": fam, "desc": desc, "op": op})

    for i, r in enumerate(rows):
        for c in cols:
            v = r.get(c)
            if is_num(v):
                for fam, x in numeric_ladder(v, col_dec[c]):
                    add(fam, f"cell[{i}][{c!r}] {v!r} -> {x!r}", ["set", i, c, x])
                if isinstance(v, float) and v != 0:
                    x = v * (1 + 1e-6)
                    add("subprec", f"cell[{i}][{c!r}] {v!r} -> {x!r}", ["set", i, c, x])
            elif isinstance(v, str):
                others = sorted({str(rr.get(c)) for rr in rows if isinstance(rr.get(c), str)}
                                - {v})
                rng.shuffle(others)
                for o in others[:CAT_SWAP_MAX]:
                    add("cat_swap", f"cell[{i}][{c!r}] {v!r} -> {o!r}", ["set", i, c, o])
                pool = {str(rr.get(c)) for rr in rows}
                fresh = v[::-1] if v[::-1] != v else v + "Q"
                while fresh in pool:
                    fresh += "Q"
                add("cat_fresh", f"cell[{i}][{c!r}] {v!r} -> {fresh!r}", ["set", i, c, fresh])
    if n > 1:
        for i in range(n):
            add("row_del", f"delete row {i}", ["del", i])
    add("row_dup_first", "append copy of row 0", ["append", copy.deepcopy(rows[0])])
    add("row_dup_last", f"append copy of row {n - 1}", ["append", copy.deepcopy(rows[-1])])
    mean_row = copy.deepcopy(rows[-1])
    for c in cols:
        vals = [r.get(c) for r in rows]
        if vals and all(is_num(x) for x in vals):
            m = sum(vals) / len(vals)
            mean_row[c] = int(round(m)) if all(isinstance(x, int) for x in vals) else float(m)
    add("row_append_mean", "append row of column means", ["append", mean_row])
    for i in range(n - 1):
        add("row_swap", f"swap rows {i},{i + 1}", ["swap", i, i + 1])
    if n > 2:
        add("row_swap", f"swap rows 0,{n - 1}", ["swap", 0, n - 1])
    return edits


def apply_tabular(raw: dict[str, Any], op: list[Any]) -> dict[str, Any]:
    rows = [dict(r) for r in raw["rows"]]
    kind = op[0]
    if kind == "set":
        _, i, c, x = op
        if i < len(rows):
            rows[i][c] = x
    elif kind == "del":
        if op[1] < len(rows) and len(rows) > 1:
            del rows[op[1]]
    elif kind == "append":
        rows.append(dict(op[1]))
    elif kind == "swap":
        i, j = op[1], op[2]
        if i < len(rows) and j < len(rows):
            rows[i], rows[j] = rows[j], rows[i]
    return {"rows": rows, "columns": list(raw["columns"])}


# ------------------------------------------------------------------------------- timeseries
def ts_positions(vals: list[float], data_id: str) -> list[int]:
    n = len(vals)
    if n <= TS_ALL_MAX:
        return list(range(n))
    fixed = {0, n - 1, max(range(n), key=lambda i: vals[i]), min(range(n), key=lambda i: vals[i])}
    rest = sorted(set(range(n)) - fixed)
    rng = random.Random(seed_of(data_id) + 1)
    return sorted(fixed | set(rng.sample(rest, min(TS_RANDOM_POS, len(rest)))))


def timeseries_edits(raw: list[float], data_id: str) -> list[dict[str, Any]]:
    vals = [float(v) for v in raw]
    dec = max(decimals(v) for v in vals)
    edits: list[dict[str, Any]] = []

    def add(fam, desc, op):
        edits.append({"eid": len(edits), "family": fam, "desc": desc, "op": op})

    for i in ts_positions(vals, data_id):
        v = vals[i]
        for fam, x in numeric_ladder(v, dec):
            add(fam, f"x[{i}] {v!r} -> {x!r}", ["set", i, x])
        if v != 0:
            add("subprec", f"x[{i}] {v!r} -> {v * (1 + 1e-6)!r}", ["set", i, v * (1 + 1e-6)])
    add("append_repeat", f"append {vals[-1]!r}", ["append", vals[-1]])
    ext = round(vals[-1] + (vals[-1] - vals[-2]), dec) if len(vals) > 1 else vals[-1]
    add("append_extrapolate", f"append {ext!r}", ["append", ext])
    add("drop_first", "drop x[0]", ["del", 0])
    add("drop_last", f"drop x[{len(vals) - 1}]", ["del", len(vals) - 1])
    return edits


def apply_timeseries(raw: list[float], op: list[Any]) -> list[float]:
    vals = list(raw)
    if op[0] == "set":
        if op[1] < len(vals):
            vals[op[1]] = op[2]
    elif op[0] == "append":
        vals.append(op[1])
    elif op[0] == "del":
        idx = op[1] if op[1] >= 0 else len(vals) + op[1]
        if 0 <= idx < len(vals) and len(vals) > 1:
            del vals[idx]
    return vals


# ------------------------------------------------------------------------------- graph
def _ekey(raw: dict[str, Any]) -> str:
    return "edges" if "edges" in raw else "links"


def graph_edits(raw: dict[str, Any], data_id: str) -> list[dict[str, Any]]:
    ek = _ekey(raw)
    ids = [nd["id"] for nd in raw["nodes"]]
    es = [(e["source"], e["target"]) for e in raw[ek]]
    eset = {frozenset(e) for e in es}
    rng = random.Random(seed_of(data_id) + 2)
    edits: list[dict[str, Any]] = []

    def add(fam, desc, op):
        edits.append({"eid": len(edits), "family": fam, "desc": desc, "op": op})

    for u, v in es:
        add("edge_del", f"remove edge {u}-{v}", ["edge_del", u, v])
    non = [(ids[i], ids[j]) for i in range(len(ids)) for j in range(i + 1, len(ids))
           if frozenset((ids[i], ids[j])) not in eset]
    if len(non) > GRAPH_ADD_MAX:
        non = sorted(rng.sample(non, GRAPH_ADD_MAX), key=lambda p: (ids.index(p[0]),
                                                                    ids.index(p[1])))
    for u, v in non:
        add("edge_add", f"add edge {u}-{v}", ["edge_add", u, v])
    new_id = max(ids) + 1
    add("node_add_isolated", f"add isolated node {new_id}", ["node_add", new_id])
    for i, a in enumerate(ids):
        j = rng.randrange(len(ids) - 1)
        j = j if j < i else j + 1
        add("id_swap", f"swap node ids {a}<->{ids[j]} (positions {i},{j})", ["id_swap", a, ids[j]])
    return edits


def apply_graph(raw: dict[str, Any], op: list[Any]) -> dict[str, Any]:
    out = copy.deepcopy(raw)
    ek = _ekey(out)
    kind = op[0]
    if kind == "edge_del":
        u, v = op[1], op[2]
        out[ek] = [e for e in out[ek] if {e["source"], e["target"]} != {u, v}]
    elif kind == "edge_add":
        u, v = op[1], op[2]
        if not any({e["source"], e["target"]} == {u, v} for e in out[ek]):
            out[ek].append({"source": u, "target": v})
    elif kind == "node_add":
        if all(nd["id"] != op[1] for nd in out["nodes"]):
            out["nodes"].append({"id": op[1]})
    elif kind == "id_swap":
        a, b = op[1], op[2]
        m = {a: b, b: a}
        for nd in out["nodes"]:
            nd["id"] = m.get(nd["id"], nd["id"])
        for e in out[ek]:
            e["source"] = m.get(e["source"], e["source"])
            e["target"] = m.get(e["target"], e["target"])
    return out


# ------------------------------------------------------------------------------- dispatch
def enumerate_edits(modality: str, raw: Any, data_id: str) -> list[dict[str, Any]]:
    return {"tabular": tabular_edits, "timeseries": timeseries_edits,
            "graph": graph_edits}[modality](raw, data_id)


def apply_edit(modality: str, raw: Any, op: list[Any]) -> Any:
    return {"tabular": apply_tabular, "timeseries": apply_timeseries,
            "graph": apply_graph}[modality](raw, op)


def apply_ops(modality: str, raw: Any, ops: list[list[Any]]) -> Any:
    for op in ops:
        raw = apply_edit(modality, raw, op)
    return raw
