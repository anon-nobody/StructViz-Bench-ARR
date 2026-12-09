"""Answer functions answer(question_row, raw_object) -> str | None for the twin-certificate search.

The question text is fixed (columns, thresholds, node ids are parsed from it); the answer is
recomputed on the (possibly edited) raw object with the benchmark generators' own logic:
  tabular     mirrors src/generation/tabular_generator.py (generate_* methods)
  timeseries  calls src/generation/timeseries_generator.py pool builders on a stub dataset
              and looks the question up by its exact text
  graph       mirrors src/generation/graph_generator.py
None means "not covered" or "the question is ill-posed on this object".
Templates that read generator metadata rather than the data are not solvable (METADATA_TASKS).
"""
from __future__ import annotations

import math
import re
from statistics import mean, median
from typing import Any

import networkx as nx
import pandas as pd

import twin_core as tc  # noqa: I001  (sets sys.path for scoring / src)
import scoring as sc
from src.generation.data_sources.timeseries_sources import TimeSeriesDataset, TimeSeriesMeta
from src.generation.timeseries_generator import TimeSeriesBenchmarkGenerator

METADATA_TASKS = {("timeseries", "seasonality_detection"): "answer = metadata.pattern_type in "
                  "{seasonal, trend_seasonal, multimodal} (generator label, not the values)",
                  ("timeseries", "change_point"): "answer = metadata.known_anomaly_indices[0] "
                  "(generator annotation, not the values)",
                  ("timeseries", "pattern_label_lookup"): "answer = metadata.pattern_type"}

NUM = r"(-?\d+(?:\.\d+)?)"
ISO_TS = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}")


def template_key(row: dict[str, Any]) -> str:
    t = re.sub(r"'[^']*'", "'X'", row["question"])
    t = re.sub(r"-?\d+(\.\d+)?", "N", t)
    return f"{row['modality']}|{row['task']}|{t}"


# ------------------------------------------------------------------------------- tabular
def _df(raw: dict[str, Any]) -> pd.DataFrame:
    return tc.to_payload("tabular", raw)


def _num_df(df: pd.DataFrame) -> pd.DataFrame:
    return df.select_dtypes(include="number")


def tabular_answer(q: str, raw: dict[str, Any]) -> str | None:
    df = _df(raw)
    if df.empty:
        return None
    m = re.fullmatch(r"What is the value of '(.+)' in row (\d+)\?", q)
    if m:
        col, i = m.group(1), int(m.group(2))
        if col not in df.columns or i >= len(df):
            return None
        work = df.copy()
        work["data_id"] = "x"  # generator adds this column before taking df.iloc[0]
        v = work.iloc[i][col]
        # datetime columns were pandas Timestamps at generation time (str -> "YYYY-MM-DD
        # HH:MM:SS") and were serialised to ISO strings in the released JSON.
        if isinstance(v, str) and ISO_TS.fullmatch(v):
            return str(pd.Timestamp(v))
        return str(v)
    m = re.fullmatch(r"Which '(.+)' has the (highest|lowest) '(.+)' value\?", q)
    if m:
        lab, hl, val = m.groups()
        if lab not in df.columns or val not in df.columns:
            return None
        s = df.sort_values(by=val, ascending=(hl == "lowest"), kind="mergesort")
        return str(s.iloc[0][lab])
    m = re.fullmatch(r"Which '(.+)' entry deviates most from the mean of '(.+)'\?", q)
    if m:
        lab, val = m.groups()
        if lab not in df.columns or val not in df.columns:
            return None
        valid = pd.to_numeric(df[val], errors="coerce").dropna()
        if valid.empty:
            return None
        idx = (valid - float(valid.mean())).abs().idxmax()
        return str(df.loc[idx, lab])
    m = re.fullmatch(r"What is the (sum|average|median) of '(.+)' across all rows\? "
                     r"Round to 2 decimals\.", q)
    if m:
        op, col = m.groups()
        if col not in df.columns:
            return None
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            return None
        v = {"sum": lambda: float(s.sum()), "average": lambda: float(s.mean()),
             "median": lambda: float(median(s.tolist()))}[op]()
        return str(round(v, 2))
    m = re.fullmatch(r"How many rows have '(.+)' strictly greater than " + NUM + r"\?", q)
    if m:
        col, thr = m.group(1), float(m.group(2))
        if col not in df.columns:
            return None
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        return str(int((s > thr).sum()))
    m = re.fullmatch(r"Is '(.+)' generally increasing or decreasing across rows\?", q)
    if m:
        col = m.group(1)
        nd = _num_df(df)
        if col not in nd.columns or len(nd) < 3:
            return None
        return "increasing" if float(nd[col].iloc[-1]) > float(nd[col].iloc[0]) else "decreasing"
    m = re.fullmatch(r"Which column has the higher average value: '(.+)' or '(.+)'\?", q)
    if m:
        a, b = m.groups()
        nd = _num_df(df)
        if a not in nd.columns or b not in nd.columns:
            return None
        return a if float(nd[a].mean()) > float(nd[b].mean()) else b
    m = re.fullmatch(r"If all values in '(.+)' were increased by " + NUM
                     + r"%, would it still exceed '(.+)' on average\?", q)
    if m:
        a, pct, b = m.group(1), float(m.group(2)), m.group(3)
        nd = _num_df(df)
        if a not in nd.columns or b not in nd.columns:
            return None
        return "yes" if float(nd[a].mean()) * (1 + pct / 100) > float(nd[b].mean()) else "no"
    m = re.fullmatch(r"If all values in '(.+)' were multiplied by " + NUM
                     + r", would '(.+)' remain above '(.+)' on average\?", q)
    if m:
        a, mult, a2, b = m.group(1), float(m.group(2)), m.group(3), m.group(4)
        if a not in df.columns or b not in df.columns or a != a2:
            return None
        ma = float(pd.to_numeric(df[a], errors="coerce").dropna().mean())
        mb = float(pd.to_numeric(df[b], errors="coerce").dropna().mean())
        return "yes" if (ma > mb) == (ma * mult > mb) else "no"
    m = re.fullmatch(r"Do '(.+)' and '(.+)' appear positively or negatively correlated\?", q)
    if m:
        a, b = m.groups()
        if a not in df.columns or b not in df.columns:
            return None
        x = pd.to_numeric(df[a], errors="coerce")
        y = pd.to_numeric(df[b], errors="coerce")
        j = pd.concat([x, y], axis=1).dropna()
        if len(j) < 3:
            return None
        corr = float(j.iloc[:, 0].corr(j.iloc[:, 1]))
        return "positive" if corr >= 0 else "negative"
    return None


# ------------------------------------------------------------------------------- timeseries
_TSGEN = TimeSeriesBenchmarkGenerator()


def timeseries_answers(raw: list[float]) -> dict[str, str]:
    """question text -> answer for every generator template computable from the values."""
    vals = [float(v) for v in raw]
    if len(vals) < 5:
        return {}
    meta = TimeSeriesMeta(name="x", domain="x", description="x", pattern_type="__stub__",
                          length=len(vals), sampling_rate="x", sampling_info="x",
                          known_anomaly_indices=[])
    ds = TimeSeriesDataset(data_id="x", values=vals, metadata=meta)
    out: dict[str, str] = {}
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for pool in (_TSGEN._build_one_hop_pool(ds), _TSGEN._build_two_hop_pool(ds),
                     _TSGEN._build_three_hop_pool(ds), _TSGEN._build_counterfactual_pool(ds)):
            for p in pool:
                out.setdefault(p.question, p.answer)
    return out


def timeseries_answer(row: dict[str, Any], raw: list[float],
                      cache: dict[str, str] | None = None) -> str | None:
    if (row["modality"], row["task"]) in METADATA_TASKS:
        return None
    ans = cache if cache is not None else timeseries_answers(raw)
    return ans.get(row["question"])


# ------------------------------------------------------------------------------- graph
def _graph(raw: dict[str, Any]) -> nx.Graph:
    return tc.to_payload("graph", raw)


def graph_answer(q: str, raw: dict[str, Any], g: nx.Graph | None = None) -> str | None:
    g = _graph(raw) if g is None else g
    if g.number_of_nodes() == 0:
        return None
    ids = [int(x) for x in re.findall(r"node (-?\d+)", q)]
    if any(i not in g for i in ids):
        return None
    if q == "Is this graph bipartite?":
        return "yes" if nx.is_bipartite(g) else "no"
    if q == "Which node has the highest betweenness centrality?":
        c = nx.betweenness_centrality(g, normalized=True)
        return str(int(max(sorted(g.nodes), key=lambda n: (c[n], -int(n)))))
    if q == "What is the approximate clustering coefficient of the graph?":
        return f"{round(float(nx.average_clustering(g)), 3):.3f}"
    if q == "How many nodes are in the largest connected component?":
        return str(max(len(c) for c in nx.connected_components(g)))
    if q == ("If one bridge edge were removed, would the number of connected components "
             "likely increase?"):
        return "yes" if g.number_of_edges() > g.number_of_nodes() - 1 else "no"
    if q == "What fraction of nodes belong to the largest connected component?":
        largest = max(len(c) for c in nx.connected_components(g))
        return str(round(largest / g.number_of_nodes(), 3))
    if re.fullmatch(r"Are node -?\d+ and node -?\d+ connected\?", q) or \
            re.fullmatch(r"Is there a path between node -?\d+ and node -?\d+\?", q):
        return "yes" if nx.has_path(g, ids[0], ids[1]) else "no"
    if re.fullmatch(r"If an edge were added between node -?\d+ and node -?\d+, would they be "
                    r"directly connected\?", q):
        return "yes"
    if q == "If one random edge were removed, would the total edge count decrease by one?":
        return "yes" if g.number_of_edges() > 0 else "no"
    if re.fullmatch(r"If the edge between node -?\d+ and node -?\d+ were removed, would the "
                    r"number of connected components increase\?", q):
        u, v = ids
        if not g.has_edge(u, v):
            return "no"
        now = nx.number_connected_components(g)
        h = g.copy()
        h.remove_edge(u, v)
        return "yes" if nx.number_connected_components(h) > now else "no"
    if q == "Does this graph contain a cycle?":
        return "yes" if any(nx.cycle_basis(g)) else "no"
    if re.fullmatch(r"How many immediate neighbors does node -?\d+ have\?", q) or \
            re.fullmatch(r"What is the degree of node -?\d+\?", q):
        return str(int(g.degree(ids[0])))
    if re.fullmatch(r"What is the average degree among node -?\d+, node -?\d+, and node -?\d+\?",
                    q):
        return f"{mean([g.degree(i) for i in ids]):.3f}"
    if q == "What is the average degree of the graph?":
        return f"{((2 * g.number_of_edges()) / max(g.number_of_nodes(), 1)):.3f}"
    if q == "Which node has the highest degree?":
        return str(int(max(sorted(g.nodes), key=lambda n: (g.degree(n), -int(n)))))
    if q == "What is the diameter of the graph (or largest component)?":
        comp = max(nx.connected_components(g), key=len)
        sub = g.subgraph(comp).copy()
        return str(int(nx.diameter(sub) if sub.number_of_nodes() > 1 else 0))
    if q == "How many edges does this graph have?":
        return str(g.number_of_edges())
    if re.fullmatch(r"What is the shortest path length between node -?\d+ and node -?\d+\?", q):
        try:
            return str(nx.shortest_path_length(g, source=ids[0], target=ids[1]))
        except nx.NetworkXNoPath:
            return "no_path"
    if q == "How many nodes have degree 1?":
        return str(sum(1 for _, d in g.degree() if d == 1))
    if q == "What is the graph density?":
        return f"{nx.density(g):.3f}"
    return None


# ------------------------------------------------------------------------------- dispatch
def answers_for_object(rows: list[dict[str, Any]], modality: str, raw: Any) -> dict[str, Any]:
    """question_id -> answer (str or None) for all questions on one (edited) object."""
    out: dict[str, Any] = {}
    if modality == "timeseries":
        cache = timeseries_answers(raw)
        for r in rows:
            out[r["question_id"]] = timeseries_answer(r, raw, cache)
    elif modality == "graph":
        g = _graph(raw)
        for r in rows:
            try:
                out[r["question_id"]] = graph_answer(r["question"], raw, g)
            except (nx.NetworkXError, ValueError, ZeroDivisionError):
                out[r["question_id"]] = None
    else:
        for r in rows:
            try:
                out[r["question_id"]] = tabular_answer(r["question"], raw)
            except (KeyError, ValueError, TypeError, IndexError, ZeroDivisionError):
                out[r["question_id"]] = None
    for k, v in out.items():
        if isinstance(v, float) and math.isnan(v):
            out[k] = None
    return out


def changed(new: Any, key: str) -> bool:
    """Answer-changing under the benchmark's own scoring: the twin's answer scored against the
    original key is wrong AND the original key scored against the twin's answer is wrong."""
    if new is None:
        return False
    return sc.canonical_em(str(new), None, key) == 0 and sc.canonical_em(key, None, str(new)) == 0

