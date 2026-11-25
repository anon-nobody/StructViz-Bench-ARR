"""R4 item builder: select items, compute intermediates (P1, P1alt) and controls (C), render.

    ./.venv/bin/python scripts/r4/r4_build.py [--dry-run N] [--no-render]

Selection (design doc section 10.1): 200 questions per modality from realworld_test, random.Random(0),
stratified by task with equal allocation capped by the pool (water-filling). Pool = questions
answerable (V/D) under v2_cats(strict=True) in the two formats R4 uses: the native format
(table_image / line_plot / node_link) AND the text view. (No time-series question is answerable in
every v2 format -- gaf/recurrence plots -- and the all-format tabular pool keeps aggregation,
filtering and trend only for the degenerate '__row_index__' column, so the every-format rule is
replaced by this native+text rule for all modalities; for graph the two rules coincide.)
Excluded: near-constant (modality, task) cells (review_common.near_constant()), value_extraction,
tabular questions whose target column is '__row_index__', and tasks without a meaningful
intermediate (graph: bipartite_check, centrality, clustering, cycle_detection, counterfactual,
community "bridge" template; time series: endpoint_comparison, a pure read).

For every candidate the key is recomputed from the (time series: 4-decimal rounded) data and
must equal the stored answer; P1 must let a parse-only solver recover the key; every condition
image must be <= 2048 px tall (no splitting). Failures are dropped and logged.

Writes (all local, results/r4/): items.jsonl, conditions.jsonl, images/, build_log.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r4_common as rc  # noqa: E402

ROOT = rc.PROJECT_ROOT
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(ROOT / "scripts"))

PER_MODALITY = 200
P1ALT_N = 100
P1ALT_MODALITIES = ("tabular", "graph")

TAB_TASKS = ("aggregation", "comparison", "correlation", "filtering", "outlier_detection",
             "ranking", "trend_analysis")
GRAPH_TASKS = ("community", "degree_query", "diameter", "edge_count", "shortest_path")
TS_TASKS = ("change_volatility", "half_change_intensity", "mean_half_comparison",
            "median_mean_relation", "oscillation_count", "peak_identification",
            "peak_trough_order", "split_trend_consistency", "volatility")
TASKS = {"tabular": TAB_TASKS, "graph": GRAPH_TASKS, "timeseries": TS_TASKS}


class Skip(Exception):
    """Item cannot be used (reason in message)."""


# ----------------------------------------------------------------------------- formatting
def fmt(x: float, nd: int = 4) -> str:
    """Fixed nd decimals, trailing zeros stripped."""
    s = f"{x:.{nd}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def raw_str(v: Any) -> str:
    """A table cell as stored."""
    return "" if v is None else str(v)


def annotation(header: str, entries: list[str]) -> tuple[str, str]:
    """(wrapped annotation block, wrapped header). Entries are '; '-joined in one logical line."""
    h = rc.wrap_text(header)
    body = rc.wrap_text("; ".join(entries))
    return f"{h}\n{body}", h


def parse_entries(ann: str, header: str) -> list[tuple[str, str]]:
    """Inverse of annotation(): [(key, value)] (value after the last ': ')."""
    body = ann[len(header) + 1:]
    flat = " ".join(ln.strip() for ln in body.split("\n"))
    out = []
    for e in flat.split("; "):
        if ": " in e:
            k, v = e.rsplit(": ", 1)
            out.append((k.strip(), v.strip()))
        else:
            out.append(("", e.strip()))
    return out


def to_f(s: str) -> float | None:
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ----------------------------------------------------------------------------- data helpers
def num(v: Any) -> float | None:
    """pd.to_numeric(errors='coerce') for one cell."""
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def tab_columns(rows: list[dict[str, Any]]) -> list[str]:
    cols: list[str] = []
    for r in rows:
        for c in r:
            if c not in cols:
                cols.append(c)
    return cols


def numeric_cols(rows: list[dict[str, Any]]) -> list[str]:
    """Columns with >= 2 numeric cells and numeric cells in at least half of the rows."""
    out = []
    for c in tab_columns(rows):
        nums = [num(r.get(c)) for r in rows]
        k = sum(x is not None for x in nums)
        if k >= 2 and 2 * k >= len(rows):
            out.append(c)
    return out


def col_series(rows: list[dict[str, Any]], col: str) -> list[tuple[int, float]]:
    return [(i, f) for i, r in enumerate(rows) if (f := num(r.get(col))) is not None]


def quoted(q: str) -> list[str]:
    return re.findall(r"'([^']*)'", q)


def other_numeric(rows: list[dict[str, Any]], exclude: set[str], k: int) -> list[str]:
    """Up to k numeric columns not in ``exclude`` (real columns first, __row_index__ last)."""
    cands = [c for c in numeric_cols(rows) if c not in exclude]
    cands.sort(key=lambda c: c == "__row_index__")
    return cands[:k]


def pd_mean(vals: list[float]) -> float:
    return sum(vals) / len(vals)


def pd_std(vals: list[float]) -> float:
    return statistics.stdev(vals) if len(vals) > 1 else 0.0


def pd_quantile(vals: list[float], q: float) -> float:
    """pandas default (linear) quantile."""
    s = sorted(vals)
    pos = (len(s) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def keys_equal(pred: str | None, key: str) -> bool:
    """Exact match with the benchmark's numeric canonicalisation."""
    if pred is None:
        return False
    from src.evaluation.metrics import exact_match

    return exact_match(str(pred), str(key)) >= 1


# ----------------------------------------------------------------------------- serialization
def data_text(item: dict[str, Any], ts_vals: list[float] | None) -> str:
    """P0 content of the text channels (wrapped)."""
    md = item["modality"]
    if md == "tabular":
        from eval_local_suite import serialize_raw_data

        return rc.wrap_text("Table (CSV; the first column is the row index):\n"
                            + serialize_raw_data(item))
    if md == "timeseries":
        assert ts_vals is not None
        ents = [f"{i}: {fmt(v)}" for i, v in enumerate(ts_vals)]
        return rc.wrap_text(f"Time series, {len(ts_vals)} values (timestep: value):\n"
                            + "; ".join(ents))
    g = item["data"]
    n = len(g["nodes"])
    ents = [f"{e['source']}-{e['target']}" for e in g["edges"]]
    return rc.wrap_text(f"Undirected graph with nodes 0..{n - 1}; edge list (u-v):\n"
                        + "; ".join(ents))


# ----------------------------------------------------------------------------- tabular specs
def spec_tabular(item: dict[str, Any]) -> dict[str, Any]:  # noqa: C901, PLR0912, PLR0915
    rows, q, task = item["data"], item["question"], item["task"]
    cols = tab_columns(rows)
    qc = quoted(q)
    for c in qc:
        if c not in cols:
            raise Skip(f"quoted column not in data: {c!r}")
    out: dict[str, Any] = {}

    if task == "comparison":
        a, b = qc[0], qc[1]
        sa = [v for _, v in col_series(rows, a)]
        sb = [v for _, v in col_series(rows, b)]
        ma, mb = pd_mean(sa), pd_mean(sb)
        m = re.search(r"increased by (\d+(?:\.\d+)?)%", q)
        if m:
            f = 1 + float(m.group(1)) / 100

            def rule(x: float, y: float) -> str:
                return "yes" if x * f > y else "no"
        else:
            def rule(x: float, y: float) -> str:
                return a if x > y else b
        out["key"] = rule(ma, mb)
        hdr = "Precomputed column means (column: mean):"
        out["P1"] = annotation(hdr, [f"'{a}': {fmt(ma)}", f"'{b}': {fmt(mb)}"])
        oth = other_numeric(rows, {a, b}, 2)
        if len(oth) == 2:
            cents = [f"'{c}': {fmt(pd_mean([v for _, v in col_series(rows, c)]))}" for c in oth]
            out["C"] = annotation(hdr, cents)
        elif len(oth) == 1:
            s = [v for _, v in col_series(rows, oth[0])]
            out["C"] = annotation("Precomputed column statistics (statistic: value):",
                                  [f"mean of '{oth[0]}': {fmt(pd_mean(s))}",
                                   f"median of '{oth[0]}': {fmt(statistics.median(s))}"])
        out["P1alt"] = annotation(
            "Precomputed column sums and value counts (column: sum over n values):",
            [f"'{a}': {fmt(sum(sa))} over n={len(sa)}", f"'{b}': {fmt(sum(sb))} over n={len(sb)}"])

        def solve(ann: str, hdr: str) -> str | None:
            vals = [to_f(v) for _, v in parse_entries(ann, hdr)]
            if len(vals) < 2 or None in vals[:2]:
                return None
            return rule(vals[0], vals[1])  # type: ignore[arg-type]

        def solve_alt(ann: str, hdr: str) -> str | None:
            ent = parse_entries(ann, hdr)
            xs = []
            for _, v in ent:
                mm = re.fullmatch(r"(\S+) over n=(\d+)", v)
                if not mm:
                    return None
                xs.append(float(mm.group(1)) / int(mm.group(2)))
            return rule(xs[0], xs[1])
        out["solve"], out["solve_alt"] = solve, solve_alt

    elif task == "ranking":
        m = re.fullmatch(r"Which '(.*)' has the (highest|lowest) '(.*)' value\?", q)
        if not m:
            raise Skip("ranking template")
        lab, direction, val = m.group(1), m.group(2), m.group(3)
        asc = direction == "lowest"

        def sorted_rows(col: str) -> list[int]:
            ser = [(i, num(r.get(col))) for i, r in enumerate(rows)]
            good = [(i, v) for i, v in ser if v is not None]
            bad = [i for i, v in ser if v is None]
            good.sort(key=lambda t: t[1] if asc else -t[1])  # stable (mergesort)
            return [i for i, _ in good] + bad
        order = sorted_rows(val)
        out["key"] = raw_str(rows[order[0]].get(lab))
        dword = "lowest to highest" if asc else "highest to lowest"
        hdr = f"Precomputed: rows sorted by '{val}' from {dword} ('{lab}': '{val}'):"
        out["P1"] = annotation(hdr, [f"{raw_str(rows[i].get(lab))}: {raw_str(rows[i].get(val))}"
                                     for i in order if num(rows[i].get(val)) is not None])
        oth = other_numeric(rows, {val, lab}, 1)
        if oth:
            o = oth[0]
            ordo = sorted_rows(o)
            out["C"] = annotation(
                f"Precomputed: rows sorted by '{o}' from {dword} ('{lab}': '{o}'):",
                [f"{raw_str(rows[i].get(lab))}: {raw_str(rows[i].get(o))}"
                 for i in ordo if num(rows[i].get(o)) is not None])
        rank = {i: k + 1 for k, i in enumerate(order)}
        out["P1alt"] = annotation(
            f"Precomputed: rank of each row by '{val}' (1 = {direction}) (row index: rank):",
            [f"row {i}: {rank[i]}" for i in range(len(rows)) if num(rows[i].get(val)) is not None])

        def solve(ann: str, hdr: str) -> str | None:
            ent = parse_entries(ann, hdr)
            return ent[0][0] if ent else None

        def solve_alt(ann: str, hdr: str) -> str | None:
            for k, v in parse_entries(ann, hdr):
                if v == "1":
                    return raw_str(rows[int(k.split()[1])].get(lab))  # label looked up in table
            return None
        out["solve"], out["solve_alt"] = solve, solve_alt

    elif task == "outlier_detection":
        m = re.fullmatch(r"Which '(.*)' entry deviates most from the mean of '(.*)'\?", q)
        if not m:
            raise Skip("outlier template")
        lab, val = m.group(1), m.group(2)

        def devs(col: str) -> tuple[float, list[tuple[int, float]], float]:
            ser = col_series(rows, col)
            mu = pd_mean([v for _, v in ser])
            return mu, [(i, abs(v - mu)) for i, v in ser], pd_std([v for _, v in ser])
        mu, dv, sd = devs(val)
        best = max(dv, key=lambda t: t[1])  # idxmax: first max
        out["key"] = raw_str(rows[best[0]].get(lab))
        hdr = (f"Precomputed: mean of '{val}' = {fmt(mu)}; absolute deviation from the mean "
               f"per row ('{lab}': |'{val}' - mean|):")
        out["P1"] = annotation(hdr, [f"{raw_str(rows[i].get(lab))}: {fmt(d)}" for i, d in dv])
        oth = other_numeric(rows, {val, lab}, 1)
        if oth:
            o = oth[0]
            muo, dvo, _ = devs(o)
            out["C"] = annotation(
                f"Precomputed: mean of '{o}' = {fmt(muo)}; absolute deviation from the mean "
                f"per row ('{lab}': |'{o}' - mean|):",
                [f"{raw_str(rows[i].get(lab))}: {fmt(d)}" for i, d in dvo])
        ser = col_series(rows, val)
        out["P1alt"] = annotation(
            f"Precomputed: z-score of '{val}' per row, (value - mean) / std "
            f"('{lab}': z-score):",
            [f"{raw_str(rows[i].get(lab))}: {fmt((v - mu) / sd if sd else 0.0)}" for i, v in ser])

        def solve(ann: str, hdr: str) -> str | None:
            ent = [(k, to_f(v)) for k, v in parse_entries(ann, hdr)]
            ent = [(k, v) for k, v in ent if v is not None]
            if not ent:
                return None
            return max(ent, key=lambda t: abs(t[1]))[0]
        out["solve"], out["solve_alt"] = solve, solve

    elif task == "filtering":
        m = re.fullmatch(r"How many rows have '(.*)' strictly greater than (-?[\d.]+)\?", q)
        if not m:
            raise Skip("filtering template")
        val, thr = m.group(1), float(m.group(2))
        ser = col_series(rows, val)
        out["key"] = str(sum(v > thr for _, v in ser))
        hdr = f"Precomputed: is '{val}' > {m.group(2)}? (row index: yes/no):"
        out["P1"] = annotation(hdr, [f"row {i}: {'yes' if v > thr else 'no'}" for i, v in ser])
        oth = other_numeric(rows, {val}, 1)
        if oth:
            o = oth[0]
            so = col_series(rows, o)
            t2 = round(pd_quantile([v for _, v in so], 0.5), 2)
            out["C"] = annotation(f"Precomputed: is '{o}' > {fmt(t2, 2)}? (row index: yes/no):",
                                  [f"row {i}: {'yes' if v > t2 else 'no'}" for i, v in so])
        out["P1alt"] = annotation(
            f"Precomputed: values of '{val}' sorted from highest to lowest (rank: value):",
            [f"{k + 1}: {fmt(v)}" for k, v in enumerate(sorted((v for _, v in ser),
                                                                reverse=True))])

        def solve(ann: str, hdr: str) -> str | None:
            return str(sum(v == "yes" for _, v in parse_entries(ann, hdr)))

        def solve_alt(ann: str, hdr: str) -> str | None:
            vals = [to_f(v) for _, v in parse_entries(ann, hdr)]
            return str(sum(v is not None and v > thr for v in vals))
        out["solve"], out["solve_alt"] = solve, solve_alt

    elif task == "aggregation":
        m = re.fullmatch(r"What is the (sum|average|median) of '(.*)' across all rows\? "
                         r"Round to 2 decimals\.", q)
        if not m:
            raise Skip("aggregation template")
        op, val = m.group(1), m.group(2)
        vals = [v for _, v in col_series(rows, val)]
        res = {"sum": sum(vals), "average": pd_mean(vals), "median": statistics.median(vals)}
        out["key"] = str(round(float(res[op]), 2))

        def blocks(col: str) -> tuple[str, list[str]]:
            ser = col_series(rows, col)
            ents = []
            for s in range(0, len(ser), 5):
                blk = ser[s:s + 5]
                ents.append(f"rows {blk[0][0]}-{blk[-1][0]}: {fmt(sum(v for _, v in blk))}")
            hdr_ = (f"Precomputed: partial sums of '{col}' over blocks of 5 consecutive values "
                    f"({len(ser)} values in total) (rows: block sum):")
            return hdr_, ents

        def sorted_list(col: str) -> tuple[str, list[str]]:
            ser = sorted((v, raw_str(rows[i].get(col))) for i, v in col_series(rows, col))
            return (f"Precomputed: values of '{col}' sorted ascending (rank: value):",
                    [f"{k + 1}: {r}" for k, (_, r) in enumerate(ser)])
        mk = sorted_list if op == "median" else blocks
        out["P1"] = annotation(*mk(val))
        oth = other_numeric(rows, {val}, 1)
        if oth:
            out["C"] = annotation(*mk(oth[0]))
        if op == "sum":
            out["P1alt"] = annotation(
                f"Precomputed: mean and count of '{val}' (statistic: value):",
                [f"mean: {fmt(pd_mean(vals), 8)}", f"count: {len(vals)}"])
        elif op == "average":
            out["P1alt"] = annotation(
                f"Precomputed: sum and count of '{val}' (statistic: value):",
                [f"sum: {fmt(sum(vals), 6)}", f"count: {len(vals)}"])

        def solve(ann: str, hdr: str) -> str | None:
            ent = parse_entries(ann, hdr)
            xs = [to_f(v) for _, v in ent]
            if None in xs or not xs:
                return None
            if op == "median":
                return str(round(statistics.median(xs), 2))  # type: ignore[arg-type]
            s = sum(xs)  # type: ignore[arg-type]
            mm = re.search(r"\((\d+) values in total\)", re.sub(r"\s+", " ", hdr))
            n = int(mm.group(1)) if mm else len(xs)
            return str(round(s if op == "sum" else s / n, 2))

        def solve_alt(ann: str, hdr: str) -> str | None:
            d = {k: to_f(v) for k, v in parse_entries(ann, hdr)}
            if op == "sum":
                return str(round(d["mean"] * d["count"], 2))  # type: ignore[operator]
            if op == "average":
                return str(round(d["sum"] / d["count"], 2))  # type: ignore[operator]
            return None
        out["solve"], out["solve_alt"] = solve, solve_alt

    elif task == "correlation":
        m = re.fullmatch(r"Do '(.*)' and '(.*)' appear positively or negatively correlated\?", q)
        if not m:
            raise Skip("correlation template")
        x, y = m.group(1), m.group(2)

        def joint(cx: str, cy: str) -> list[tuple[int, float, float]]:
            return [(i, a, b) for i, r in enumerate(rows)
                    if (a := num(r.get(cx))) is not None and (b := num(r.get(cy))) is not None]
        jt = joint(x, y)
        xs, ys = [a for _, a, _ in jt], [b for _, _, b in jt]
        mx, my = pd_mean(xs), pd_mean(ys)
        cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
        sx = math.sqrt(sum((a - mx) ** 2 for a in xs))
        sy = math.sqrt(sum((b - my) ** 2 for b in ys))
        corr = cov / (sx * sy) if sx > 0 and sy > 0 else float("nan")
        out["key"] = "positive" if corr >= 0 else "negative"

        def prod_ann(cx: str, cy: str) -> tuple[str, str]:
            j = joint(cx, cy)
            mx_ = pd_mean([a for _, a, _ in j])
            my_ = pd_mean([b for _, _, b in j])
            return annotation(
                f"Precomputed: mean of '{cx}' = {fmt(mx_)}; mean of '{cy}' = {fmt(my_)}; "
                f"product of deviations per row, ('{cx}' - mean) * ('{cy}' - mean) "
                f"(row index: product):",
                [f"row {i}: {fmt((a - mx_) * (b - my_))}" for i, a, b in j])
        out["P1"] = prod_ann(x, y)
        oth = other_numeric(rows, {x, y}, 2)
        if len(oth) == 2:
            out["C"] = prod_ann(oth[0], oth[1])
        elif len(oth) == 1:  # one irrelevant column only: its absolute deviations, same layout
            o = oth[0]
            so = col_series(rows, o)
            mo = pd_mean([v for _, v in so])
            out["C"] = annotation(
                f"Precomputed: mean of '{o}' = {fmt(mo)}; absolute deviation from the mean per "
                f"row, |'{o}' - mean| (row index: absolute deviation):",
                [f"row {i}: {fmt(abs(v - mo))}" for i, v in so])
        out["P1alt"] = annotation(
            f"Precomputed: deviations from the column means per row (row index: "
            f"'{x}' - mean, '{y}' - mean):",
            [f"row {i}: ({fmt(a - mx)}, {fmt(b - my)})" for i, a, b in jt])

        def solve(ann: str, hdr: str) -> str | None:
            xs_ = [to_f(v) for _, v in parse_entries(ann, hdr)]
            if None in xs_ or not xs_:
                return None
            return "positive" if sum(xs_) >= 0 else "negative"  # type: ignore[arg-type]

        def solve_alt(ann: str, hdr: str) -> str | None:
            tot = 0.0
            for _, v in parse_entries(ann, hdr):
                mm = re.fullmatch(r"\((\S+), (\S+)\)", v)
                if not mm:
                    return None
                tot += float(mm.group(1)) * float(mm.group(2))
            return "positive" if tot >= 0 else "negative"
        out["solve"], out["solve_alt"] = solve, solve_alt

    elif task == "trend_analysis":
        m = re.fullmatch(r"Is '(.*)' generally increasing or decreasing across rows\?", q)
        if not m:
            raise Skip("trend template")
        val = m.group(1)
        first, last = num(rows[0].get(val)), num(rows[-1].get(val))
        if first is None or last is None:
            raise Skip("trend endpoint missing")
        out["key"] = "increasing" if last > first else "decreasing"
        n = len(rows)

        def ends(col: str) -> tuple[str, str]:
            a, b = raw_str(rows[0].get(col)), raw_str(rows[-1].get(col))
            return annotation(f"Precomputed: first and last value of '{col}' (row index: value):",
                              [f"row 0: {a}", f"row {n - 1}: {b}"])
        out["P1"] = ends(val)
        oth = [c for c in other_numeric(rows, {val}, 5)
               if num(rows[0].get(c)) is not None and num(rows[-1].get(c)) is not None]
        if oth:
            out["C"] = ends(oth[0])
        ser = [num(r.get(val)) for r in rows]
        if None in ser:
            raise Skip("trend column has missing values")
        out["P1alt"] = annotation(
            f"Precomputed: change of '{val}' from the previous row (row index: value - previous "
            f"value):", [f"row {i}: {fmt(ser[i] - ser[i - 1])}" for i in range(1, n)])  # type: ignore[operator]

        def solve(ann: str, hdr: str) -> str | None:
            xs = [to_f(v) for _, v in parse_entries(ann, hdr)]
            if len(xs) < 2 or None in xs:
                return None
            return "increasing" if xs[-1] > xs[0] else "decreasing"  # type: ignore[operator]

        def solve_alt(ann: str, hdr: str) -> str | None:
            xs = [to_f(v) for _, v in parse_entries(ann, hdr)]
            if None in xs:
                return None
            return "increasing" if sum(xs) > 1e-9 else "decreasing"  # type: ignore[arg-type]
        out["solve"], out["solve_alt"] = solve, solve_alt
    else:
        raise Skip(f"task {task} not in R4")
    return out


# ----------------------------------------------------------------------------- graph specs
def spec_graph(item: dict[str, Any]) -> dict[str, Any]:  # noqa: C901, PLR0915
    import networkx as nx

    q, task = item["question"], item["task"]
    g = nx.Graph()
    n = len(item["data"]["nodes"])
    g.add_nodes_from(range(n))
    g.add_edges_from((int(e["source"]), int(e["target"])) for e in item["data"]["edges"])
    deg = dict(g.degree())
    out: dict[str, Any] = {}
    mod7 = annotation("Precomputed: node id modulo 7 for every node (node: id mod 7):",
                      [f"{v}: {v % 7}" for v in range(n)])
    deg_ann = annotation("Precomputed: degree of every node (node: degree):",
                         [f"{v}: {deg[v]}" for v in range(n)])
    adj_ann = annotation("Precomputed: adjacency list (node: neighbours):",
                         [f"{v}: " + (" ".join(str(u) for u in sorted(g[v])) or "-")
                          for v in range(n)])

    def parse_adj(ann: str, hdr: str) -> dict[int, list[int]]:
        return {int(k): ([] if v == "-" else [int(u) for u in v.split()])
                for k, v in parse_entries(ann, hdr)}

    def parse_map(ann: str, hdr: str) -> dict[int, float]:
        return {int(k): float(v) for k, v in parse_entries(ann, hdr)}

    out["P1alt"] = adj_ann
    if task in ("degree_query", "edge_count"):
        if task == "edge_count":
            if q != "How many edges does this graph have?":
                raise Skip("edge_count template")
            out["key"] = str(g.number_of_edges())

            def rule(d: dict[int, float]) -> str:
                return str(int(round(sum(d.values()) / 2)))
        elif m := re.fullmatch(r"(?:What is the degree of node (\d+)\?|How many immediate "
                               r"neighbors does node (\d+) have\?)", q):
            v0 = int(m.group(1) or m.group(2))
            out["key"] = str(deg[v0])

            def rule(d: dict[int, float]) -> str:
                return str(int(d[v0]))
        elif m := re.fullmatch(r"What is the average degree among node (\d+), node (\d+), and "
                               r"node (\d+)\?", q):
            trio = [int(m.group(i)) for i in (1, 2, 3)]
            out["key"] = f"{statistics.mean(deg[v] for v in trio):.3f}"

            def rule(d: dict[int, float]) -> str:
                return f"{statistics.mean(d[v] for v in trio):.3f}"
        elif q == "What is the average degree of the graph?":
            out["key"] = f"{2 * g.number_of_edges() / max(n, 1):.3f}"

            def rule(d: dict[int, float]) -> str:
                return f"{sum(d.values()) / max(len(d), 1):.3f}"
        elif q == "Which node has the highest degree?":
            out["key"] = str(max(range(n), key=lambda v: (deg[v], -v)))

            def rule(d: dict[int, float]) -> str:
                return str(max(d, key=lambda v: (d[v], -v)))
        else:
            raise Skip("degree template")
        out["P1"], out["C"] = deg_ann, mod7

        def solve(ann: str, hdr: str) -> str | None:
            return rule(parse_map(ann, hdr))

        def solve_alt(ann: str, hdr: str) -> str | None:
            return rule({k: float(len(v)) for k, v in parse_adj(ann, hdr).items()})
    elif task == "shortest_path":
        m = re.fullmatch(r"What is the shortest path length between node (\d+) and node (\d+)\?", q)
        if not m:
            raise Skip("shortest_path template")
        s, t = int(m.group(1)), int(m.group(2))
        try:
            out["key"] = str(nx.shortest_path_length(g, s, t))
        except nx.NetworkXNoPath:
            out["key"] = "no_path"
        dist = nx.single_source_shortest_path_length(g, s)
        layers: dict[int, list[int]] = defaultdict(list)
        for v, d in dist.items():
            layers[d].append(v)
        nl = len(layers)
        out["P1"] = annotation(f"Precomputed: breadth-first-search layers from node {s} "
                               f"(distance: nodes):",
                               [f"{d}: " + " ".join(map(str, sorted(layers[d])))
                                for d in sorted(layers)])
        grp: dict[int, list[int]] = defaultdict(list)
        for v in dist:
            grp[v % nl].append(v)
        out["C"] = annotation(f"Precomputed: the same nodes grouped by node id modulo {nl} "
                              f"(id mod {nl}: nodes):",
                              [f"{r}: " + " ".join(map(str, sorted(grp[r]))) for r in sorted(grp)])

        def solve(ann: str, hdr: str) -> str | None:
            for k, v in parse_entries(ann, hdr):
                if str(t) in v.split():
                    return k
            return "no_path"

        def solve_alt(ann: str, hdr: str) -> str | None:
            adj = parse_adj(ann, hdr)
            dd = {s: 0}
            frontier = [s]
            while frontier:
                nxt = []
                for u in frontier:
                    for w in adj.get(u, []):
                        if w not in dd:
                            dd[w] = dd[u] + 1
                            nxt.append(w)
                frontier = nxt
            return str(dd[t]) if t in dd else "no_path"
    elif task == "diameter":
        if q != "What is the diameter of the graph (or largest component)?":
            raise Skip("diameter template")
        comp = max(nx.connected_components(g), key=len)
        sub = g.subgraph(comp)
        ecc = nx.eccentricity(sub) if len(comp) > 1 else {next(iter(comp)): 0}
        out["key"] = str(max(ecc.values()))
        out["P1"] = annotation("Precomputed: eccentricity of every node of the largest connected "
                               "component (node: eccentricity):",
                               [f"{v}: {ecc[v]}" for v in sorted(ecc)])
        out["C"] = annotation("Precomputed: node id modulo 7 for every node of the largest "
                              "connected component (node: id mod 7):",
                              [f"{v}: {v % 7}" for v in sorted(ecc)])

        def solve(ann: str, hdr: str) -> str | None:
            return str(int(max(parse_map(ann, hdr).values())))

        def solve_alt(ann: str, hdr: str) -> str | None:
            adj = parse_adj(ann, hdr)
            h = nx.Graph()
            h.add_nodes_from(adj)
            h.add_edges_from((u, w) for u, ws in adj.items() for w in ws)
            c = max(nx.connected_components(h), key=len)
            return str(nx.diameter(h.subgraph(c)) if len(c) > 1 else 0)
    elif task == "community":
        comps = sorted(nx.connected_components(g), key=min)
        lab = {v: k for k, c in enumerate(comps) for v in c}
        largest = max(len(c) for c in comps)
        if q == "How many nodes are in the largest connected component?":
            out["key"] = str(largest)

            def rule(sizes: Counter, nn: int) -> str:
                return str(max(sizes.values()))
        elif q == "What fraction of nodes belong to the largest connected component?":
            out["key"] = str(round(largest / n, 3))

            def rule(sizes: Counter, nn: int) -> str:
                return str(round(max(sizes.values()) / nn, 3))
        else:
            raise Skip("community template (bridge question excluded)")
        out["P1"] = annotation("Precomputed: connected-component label of every node "
                               "(node: component label):", [f"{v}: {lab[v]}" for v in range(n)])
        out["C"] = mod7

        def solve(ann: str, hdr: str) -> str | None:
            d = parse_map(ann, hdr)
            return rule(Counter(d.values()), len(d))

        def solve_alt(ann: str, hdr: str) -> str | None:
            adj = parse_adj(ann, hdr)
            h = nx.Graph()
            h.add_nodes_from(adj)
            h.add_edges_from((u, w) for u, ws in adj.items() for w in ws)
            sizes = Counter({k: len(c) for k, c in enumerate(nx.connected_components(h))})
            return rule(sizes, len(adj))
    else:
        raise Skip(f"task {task} not in R4")
    out["solve"], out["solve_alt"] = solve, solve_alt
    return out


# ----------------------------------------------------------------------------- time series specs
def spec_timeseries(item: dict[str, Any], x: list[float]) -> dict[str, Any]:  # noqa: C901, PLR0915
    import numpy as np

    q, task = item["question"], item["task"]
    a = np.asarray(x, dtype=float)
    n = len(a)
    split = n // 2
    out: dict[str, Any] = {}
    half_desc = f"(first half = timesteps 0-{split - 1}, second half = timesteps {split}-{n - 1})"
    eo_desc = "(even = even timesteps, odd = odd timesteps)"
    ev, od = a[0::2], a[1::2]

    def two(hdr: str, k1: str, v1: float, k2: str, v2: float) -> tuple[str, str]:
        return annotation(hdr, [f"{k1}: {fmt(v1)}", f"{k2}: {fmt(v2)}"])

    def two_vals(ann: str, hdr: str) -> list[float]:
        return [float(v) for _, v in parse_entries(ann, hdr)]

    if task == "peak_identification":
        is_max = q == "At which timestep does the maximum value occur?"
        if not is_max and q != "At which timestep does the minimum value occur?":
            raise Skip("peak template")
        out["key"] = str(int(np.argmax(a) if is_max else np.argmin(a)))
        order = sorted(range(n), key=lambda i: (-a[i], i) if is_max else (a[i], i))
        word = "largest" if is_max else "smallest"
        out["P1"] = annotation(f"Precomputed: the 5 {word} values, in order (timestep: value):",
                               [f"{i}: {fmt(a[i])}" for i in order[:5]])
        pos = [round(k * (n - 1) / 4) for k in range(5)]
        out["C"] = annotation("Precomputed: values at 5 evenly spaced timesteps (timestep: value):",
                              [f"{i}: {fmt(a[i])}" for i in pos])

        def solve(ann: str, hdr: str) -> str | None:
            ent = [(int(k), float(v)) for k, v in parse_entries(ann, hdr)]
            best = (max if is_max else min)(ent, key=lambda t: (t[1], -t[0]) if is_max
                                            else (t[1], t[0]))
            return str(best[0])
    elif task == "volatility":
        s1, s2 = float(np.std(a[:split])), float(np.std(a[split:]))
        out["key"] = ("equal" if abs(s1 - s2) < 1e-9 else
                      "first half" if s1 > s2 else "second half")
        out["P1"] = two(f"Precomputed: standard deviation of each half {half_desc} "
                        f"(half: std):", "first half", s1, "second half", s2)
        out["C"] = two(f"Precomputed: standard deviation of even and odd timesteps {eo_desc} "
                       f"(subset: std):", "even", float(np.std(ev)), "odd", float(np.std(od)))

        def solve(ann: str, hdr: str) -> str | None:
            u, v = two_vals(ann, hdr)
            return "first half" if u > v else "second half"
    elif task in ("change_volatility", "half_change_intensity"):
        d1 = float(np.mean(np.abs(np.diff(a[:split])))) if split > 1 else 0.0
        d2 = float(np.mean(np.abs(np.diff(a[split:])))) if n - split > 1 else 0.0
        out["key"] = "first half" if d1 >= d2 else "second half"
        out["P1"] = two(f"Precomputed: mean absolute first difference |x[t] - x[t-1]| within "
                        f"each half {half_desc} (half: value):", "first half", d1,
                        "second half", d2)
        dd = np.abs(np.diff(a))  # dd[k] = |x[k+1] - x[k]|, ending at timestep t = k+1
        e_ = float(np.mean(dd[1::2])) if len(dd) > 1 else 0.0  # t even
        o_ = float(np.mean(dd[0::2]))  # t odd
        out["C"] = two(f"Precomputed: mean absolute first difference |x[t] - x[t-1]| at even and "
                       f"odd timesteps t {eo_desc} (subset: value):", "even", e_, "odd", o_)

        def solve(ann: str, hdr: str) -> str | None:
            u, v = two_vals(ann, hdr)
            return "first half" if u >= v else "second half"
    elif task == "mean_half_comparison":
        m1, m2 = float(np.mean(a[:split])), float(np.mean(a[split:]))
        out["key"] = "yes" if m2 - m1 > 0 else "no"
        out["P1"] = two(f"Precomputed: mean of each half {half_desc} (half: mean):",
                        "first half", m1, "second half", m2)
        out["C"] = two(f"Precomputed: mean of even and odd timesteps {eo_desc} (subset: mean):",
                       "even", float(np.mean(ev)), "odd", float(np.mean(od)))

        def solve(ann: str, hdr: str) -> str | None:
            u, v = two_vals(ann, hdr)
            return "yes" if v > u else "no"
    elif task == "median_mean_relation":
        med, mu = float(np.median(a)), float(np.mean(a))
        out["key"] = "above" if med > mu else "below"
        out["P1"] = two("Precomputed: median and mean of all values (statistic: value):",
                        "median", med, "mean", mu)
        out["C"] = two("Precomputed: first and last value of the series (position: value):",
                       "first", float(a[0]), "last", float(a[-1]))

        def solve(ann: str, hdr: str) -> str | None:
            u, v = two_vals(ann, hdr)
            return "above" if u > v else "below"
    elif task == "oscillation_count":
        sg = np.sign(np.diff(a))
        out["key"] = str(int(np.sum(sg[1:] * sg[:-1] < 0)))
        ch = {1.0: "+", -1.0: "-", 0.0: "0"}
        out["P1"] = annotation("Precomputed: sign of the first difference x[t] - x[t-1] for "
                               "t = 1.." + str(n - 1) + " (t: sign):",
                               [f"{t}: {ch[float(sg[t - 1])]}" for t in range(1, n)])
        sm = np.sign(a - np.mean(a))
        out["C"] = annotation("Precomputed: sign of x[t] - mean for t = 1.." + str(n - 1)
                              + " (t: sign):", [f"{t}: {ch[float(sm[t])]}" for t in range(1, n)])

        def solve(ann: str, hdr: str) -> str | None:
            v = {"+": 1, "-": -1, "0": 0}
            s = [v[x] for _, x in parse_entries(ann, hdr)]
            return str(sum(1 for i in range(1, len(s)) if s[i] * s[i - 1] < 0))
    elif task == "peak_trough_order":
        out["key"] = "yes" if int(np.argmax(a)) > int(np.argmin(a)) else "no"
        out["P1"] = annotation("Precomputed: timestep of the maximum and of the minimum "
                               "(statistic: timestep):",
                               [f"maximum: {int(np.argmax(a))}", f"minimum: {int(np.argmin(a))}"])
        mu, med = float(np.mean(a)), float(np.median(a))
        out["C"] = annotation("Precomputed: timestep of the value closest to the mean and to the "
                              "median (statistic: timestep):",
                              [f"mean: {int(np.argmin(np.abs(a - mu)))}",
                               f"median: {int(np.argmin(np.abs(a - med)))}"])

        def solve(ann: str, hdr: str) -> str | None:
            u, v = two_vals(ann, hdr)
            return "yes" if u > v else "no"
    elif task == "split_trend_consistency":
        h1, h2 = a[:split], a[split:]
        c1, c2 = float(h1[-1] - h1[0]), float(h2[-1] - h2[0])
        out["key"] = "yes" if c1 * c2 >= 0 else "no"
        out["P1"] = two(f"Precomputed: change within each half, last minus first value of the "
                        f"half {half_desc} (half: change):", "first half", c1, "second half", c2)

        def ac1(h: Any) -> float:
            h = h - np.mean(h)
            den = float(np.sum(h * h))
            return float(np.sum(h[1:] * h[:-1]) / den) if den > 0 else 0.0
        out["C"] = two(f"Precomputed: lag-1 autocorrelation within each half {half_desc} "
                       f"(half: autocorrelation):", "first half", ac1(h1), "second half", ac1(h2))

        def solve(ann: str, hdr: str) -> str | None:
            u, v = two_vals(ann, hdr)
            return "yes" if u * v >= 0 else "no"
    else:
        raise Skip(f"task {task} not in R4")
    out["solve"] = solve
    return out


# ----------------------------------------------------------------------------- build one item
def ts_values(item: dict[str, Any]) -> list[float]:
    return [round(float(v), 4) for v in item["data"]]


def build_item(item: dict[str, Any]) -> dict[str, Any]:
    """All texts, checks and geometry for one question (no rendering)."""
    md = item["modality"]
    xs = ts_values(item) if md == "timeseries" else None
    if md == "tabular":
        sp = spec_tabular(item)
    elif md == "graph":
        sp = spec_graph(item)
    else:
        sp = spec_timeseries(item, xs)  # type: ignore[arg-type]
    if not keys_equal(sp["key"], item["answer"]):
        raise Skip(f"recomputed key {sp['key']!r} != stored {item['answer']!r}")
    if "C" not in sp:
        raise Skip("no irrelevant column/quantity available for C")
    dtext = data_text(item, xs)
    native = rc.PROJECT_ROOT / "benchmark" / "render_v2" / md / (
        f"{item['question_id']}_{rc.NATIVE_VIZ[md]}.png")
    if not native.exists():
        raise Skip(f"native image missing: {native}")
    from PIL import Image

    with Image.open(native) as im:
        nw, nh = im.size
    levels: dict[str, dict[str, Any]] = {"P0": {"annotation": None, "header": None}}
    for lv in ("P1", "C", "P1alt"):
        if lv in sp:
            ann, hdr = sp[lv]
            levels[lv] = {"annotation": ann, "header": hdr}
    heights: dict[str, dict[str, int]] = {}
    for lv, d in levels.items():
        full = dtext if d["annotation"] is None else f"{dtext}\n\n{d['annotation']}"
        d["text"] = full
        heights[lv] = {"textimg": rc.text_height(full),
                       "native": nh if d["annotation"] is None
                       else rc.native_panel_height(nh, d["annotation"])}
    # sanity: solver on the P1 / C / P1alt annotation text
    sanity: dict[str, Any] = {}
    for lv in ("P1", "C", "P1alt"):
        if lv not in levels:
            continue
        fn = sp["solve_alt"] if lv == "P1alt" else sp["solve"]
        try:
            pred = fn(levels[lv]["annotation"], levels[lv]["header"])
        except Exception as exc:  # noqa: BLE001 - C text often does not fit the P1 rule
            pred = f"[solver error: {type(exc).__name__}]"
        sanity[lv] = {"pred": pred, "correct": keys_equal(pred, item["answer"])}
    return {"sp": sp, "levels": levels, "heights": heights, "native_path": native,
            "native_wh": (nw, nh), "sanity": sanity, "data_text": dtext}


# ----------------------------------------------------------------------------- selection
def water_fill(pools: dict[str, int], total: int) -> dict[str, int]:
    """Equal allocation capped by pool size; leftovers spread over uncapped tasks."""
    alloc = {t: 0 for t in pools}
    left = total
    open_ = sorted(t for t in pools if pools[t] > 0)
    while left > 0 and open_:
        share, extra = divmod(left, len(open_))
        nxt = []
        for k, t in enumerate(open_):
            want = share + (1 if k < extra else 0)
            give = min(want, pools[t] - alloc[t])
            alloc[t] += give
            left -= give
            if alloc[t] < pools[t]:
                nxt.append(t)
        if nxt == open_ and share == 0 and extra == 0:
            break
        open_ = nxt
    return alloc


def candidate_pool(meta: dict[str, dict[str, Any]]) -> dict[str, dict[str, list[str]]]:
    import review_common as rcm

    nc = rcm.near_constant()
    cats = rcm.v2_cats(meta, strict=True)
    pool: dict[str, dict[str, list[str]]] = {m: defaultdict(list) for m in TASKS}
    for q in sorted(meta):
        b = meta[q]
        md, task = b["modality"], b["task"]
        if (md, task) in nc or task not in TASKS[md]:
            continue
        c = cats[q]
        ok = c[rc.NATIVE_VIZ[md]] in "VD" and c["text_only"] in "VD"
        if md == "tabular" and "__row_index__" in quoted(b["question"]):
            ok = False  # degenerate: the target "column" is the row index itself
        if ok:
            pool[md][task].append(q)
    return pool


def main() -> None:  # noqa: C901, PLR0912, PLR0915
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()

    import review_common as rcm

    meta = rcm.load_bench()
    pool = candidate_pool(meta)
    log: dict[str, Any] = {"pool": {m: {t: len(v) for t, v in sorted(p.items())}
                                    for m, p in pool.items()},
                           "dropped": [], "font": {"path": rc.FONT_PATH, "px": rc.FONT_PX,
                                                   "line_px": rc.LINE_PX,
                                                   "wrap_chars": rc.WRAP_CHARS},
                           "max_height": rc.MAX_HEIGHT}
    built: dict[str, dict[str, Any]] = {}
    feasible: dict[str, dict[str, list[str]]] = {m: defaultdict(list) for m in TASKS}
    for md in TASKS:
        for task in sorted(pool[md]):
            for q in pool[md][task]:
                try:
                    b = build_item(meta[q])
                    too_tall = [f"{lv}/{ch}" for lv, hh in b["heights"].items()
                                if lv != "P1alt" for ch, h in hh.items() if h > rc.MAX_HEIGHT]
                    if too_tall:
                        raise Skip(f"image taller than {rc.MAX_HEIGHT}px: {too_tall}")
                    if not b["sanity"]["P1"]["correct"]:
                        raise Skip(f"P1 solver failed: {b['sanity']['P1']['pred']!r} vs "
                                   f"{meta[q]['answer']!r}")
                except Skip as exc:
                    log["dropped"].append({"question_id": q, "modality": md, "task": task,
                                           "reason": str(exc)})
                    continue
                b["p1alt_ok"] = ("P1alt" in b["levels"] and md in P1ALT_MODALITIES
                                 and all(h <= rc.MAX_HEIGHT
                                         for h in b["heights"]["P1alt"].values()))
                built[q] = b
                feasible[md][task].append(q)
    log["feasible"] = {m: {t: len(v) for t, v in sorted(p.items())} for m, p in feasible.items()}

    rng = random.Random(0)
    selected: list[str] = []
    alloc_all: dict[str, dict[str, int]] = {}
    for md in TASKS:
        alloc = water_fill({t: len(v) for t, v in feasible[md].items()}, PER_MODALITY)
        alloc_all[md] = alloc
        for task in sorted(alloc):
            selected += rng.sample(sorted(feasible[md][task]), alloc[task])
    log["allocation"] = alloc_all
    p1alt: set[str] = set()
    alloc_alt: dict[str, dict[str, int]] = {}
    for md in P1ALT_MODALITIES:
        byt: dict[str, list[str]] = defaultdict(list)
        for q in selected:
            if meta[q]["modality"] == md and built[q]["p1alt_ok"]:
                byt[meta[q]["task"]].append(q)
        al = water_fill({t: len(v) for t, v in byt.items()}, P1ALT_N)
        alloc_alt[md] = al
        rng2 = random.Random(0)
        for task in sorted(al):
            p1alt.update(rng2.sample(sorted(byt[task]), al[task]))
    log["p1alt_allocation"] = alloc_alt

    # ------------------------------------------------------------ write items/conditions/images
    rc.OUT_DIR.mkdir(parents=True, exist_ok=True)
    conds: list[dict[str, Any]] = []
    with open(rc.ITEMS_PATH, "w", encoding="utf-8") as fi:
        for q in selected:
            b, it = built[q], meta[q]
            lv_used = ["P0", "P1", "C"] + (["P1alt"] if q in p1alt else [])
            rec = {"question_id": q, "data_id": it["data_id"], "modality": it["modality"],
                   "task": it["task"], "question": it["question"], "answer": it["answer"],
                   "source": it["source"], "native_path": str(b["native_path"].relative_to(ROOT)),
                   "levels": {lv: {"annotation": b["levels"][lv]["annotation"],
                                   "header": b["levels"][lv]["header"],
                                   "text": b["levels"][lv]["text"]} for lv in lv_used},
                   "sanity": {lv: b["sanity"][lv] for lv in lv_used if lv in b["sanity"]},
                   "heights": {lv: b["heights"][lv] for lv in lv_used}}
            fi.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stem = rc.safe_name(q)
            for lv in lv_used:
                for ch in rc.CHANNELS:
                    c = {"key": rc.cond_key(q, ch, lv), "question_id": q, "channel": ch,
                         "level": lv, "modality": it["modality"], "task": it["task"]}
                    if ch == "text":
                        c["image_path"] = None
                    elif ch == "native" and lv == "P0":
                        c["image_path"] = str(b["native_path"].relative_to(ROOT))
                    else:
                        p = rc.IMG_DIR / it["modality"] / f"{stem}__{ch}__{lv}.png"
                        c["image_path"] = str(p.relative_to(ROOT))
                        if not args.no_render:
                            if ch == "textimg":
                                wh = rc.render_text_png(b["levels"][lv]["text"], p)
                            else:
                                wh = rc.render_native_with_panel(b["native_path"],
                                                                 b["levels"][lv]["annotation"], p)
                            c["image_wh"] = wh
                    conds.append(c)
    with open(rc.CONDITIONS_PATH, "w", encoding="utf-8") as fc:
        for c in conds:
            fc.write(json.dumps(c) + "\n")

    # ------------------------------------------------------------ sanity summary
    san: dict[str, Any] = {}
    for md in TASKS:
        for task in TASKS[md]:
            qs = [q for q in selected if meta[q]["modality"] == md and meta[q]["task"] == task]
            if not qs:
                continue
            row = {"n": len(qs)}
            for lv in ("P1", "C", "P1alt"):
                vals = [built[q]["sanity"][lv]["correct"] for q in qs
                        if lv in built[q]["sanity"] and (lv != "P1alt" or q in p1alt)]
                if vals:
                    row[lv] = {"n": len(vals), "solver_acc": sum(vals) / len(vals)}
            maj = Counter(str(meta[q]["answer"]).strip().lower() for q in qs).most_common(1)[0]
            row["majority_share"] = maj[1] / len(qs)
            san[f"{md}/{task}"] = row
    tot = {lv: [built[q]["sanity"][lv]["correct"] for q in selected
                if lv in built[q]["sanity"] and (lv != "P1alt" or q in p1alt)]
           for lv in ("P1", "C", "P1alt")}
    log["sanity_by_task"] = san
    log["sanity_overall"] = {lv: {"n": len(v), "solver_acc": sum(v) / len(v)}
                             for lv, v in tot.items() if v}
    # P1/C length matching (characters of the annotation block; tokens added in r4_tokens.py)
    ratios = [len(built[q]["levels"]["C"]["annotation"]) / len(built[q]["levels"]["P1"]["annotation"])
              for q in selected]
    ratios.sort()
    log["c_over_p1_char_ratio"] = {"median": statistics.median(ratios), "p05": ratios[len(ratios) // 20],
                                   "p95": ratios[-len(ratios) // 20 - 1], "min": ratios[0],
                                   "max": ratios[-1]}
    hs = [h for q in selected for lv, hh in built[q]["heights"].items()
          if lv != "P1alt" or q in p1alt for h in hh.values()]
    log["height_max"] = max(hs)
    log["n_items"] = len(selected)
    log["n_conditions"] = len(conds)
    log["n_p1alt_items"] = len(p1alt)
    log["drop_reasons"] = Counter(d["reason"].split(":")[0] for d in log["dropped"])
    with open(rc.OUT_DIR / "build_log.json", "w") as f:
        json.dump(log, f, indent=1, default=str)
    print(json.dumps({k: log[k] for k in ("pool", "feasible", "allocation", "p1alt_allocation",
                                          "sanity_overall", "c_over_p1_char_ratio", "height_max",
                                          "n_items", "n_conditions", "n_p1alt_items",
                                          "drop_reasons")}, indent=1, default=str))


if __name__ == "__main__":
    main()
