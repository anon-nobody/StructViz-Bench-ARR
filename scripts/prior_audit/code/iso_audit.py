"""Structural audit of the IsoBench graph subset (protocol section b, IsoBench). No model outputs are read.

Per image: detect node discs and drawn straight segments (iso_detect). Collinear drawn pieces
(a-c, c-b with the a-b segment passing through disc c) form "chains"; any set of straight edges whose
union draws exactly the same pieces is an equally valid reading of the picture. An item is A if some
valid reading changes the gold answer (or the query/source/sink nodes are not uniquely identifiable);
V otherwise; U if the detector cannot reproduce the true graph as one of the readings.

Max flow additionally needs node identities (digit templates) and edge-label placement (green
capacity labels): collisions, hidden labels and ambiguous label-to-edge assignment give alternative
capacity readings.

    python -I scripts/prior_audit/code/iso_audit.py
Writes labels/iso_labels.jsonl.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import random
import sys
from multiprocessing import Pool

import networkx as nx
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "code"))

from iso_detect import (detect_nodes, ink_mask, load_rgb, point_seg_dist,  # noqa: E402
                        seg_drawn, to_work)

DATA = os.path.join(HERE, "data", "isobench", "hf")
OUT = os.path.join(HERE, "labels", "iso_labels.jsonl")
CAP = 20000
PASS_FRAC = 1.0  # pass-through threshold as a fraction of disc radius (protocol: < r)


# ----------------------------------------------------------------------------- visual graph
def panel_graphs(rgb, n, pm=None):
    """Visual graphs for every node-detection candidate (larger radius first)."""
    return [panel_graph(rgb, n, pm, cand=c) for c in detect_nodes(rgb, n, pm, return_all=True)]


def validated(rgb, n, gt, rng, pm=None):
    """First candidate visual graph of which the true graph is a valid reading."""
    cands = panel_graphs(rgb, n, pm)
    for vg in cands:
        if not vg["complex"] and truth_is_reading(vg, gt, rng):
            return vg, len(cands)
    return None, len(cands)


def panel_graph(rgb, n, pm=None, pass_frac=None, cand=None):
    if pass_frac is None:
        pass_frac = PASS_FRAC
    centres, r, info = cand if cand is not None else detect_nodes(rgb, n, pm)
    if centres is None:
        return None
    ink = ink_mask(rgb, 25)
    m = len(centres)
    # elementary pieces: drawn segments that pass through no other disc; a drawn segment that
    # passes a disc off-centre (its sub-pieces through that disc's centre are not all drawn) is
    # visibly a single edge and is kept as its own piece.
    pieces = set()
    through = {}
    drawn = {}
    for a in range(m):
        for b in range(a + 1, m):
            th = []
            for c in range(m):
                if c in (a, b):
                    continue
                d, t = point_seg_dist(centres[c], centres[a], centres[b])
                if d < pass_frac * r and 0 < t < 1:
                    th.append((t, c))
            through[(a, b)] = [c for _, c in sorted(th)]
            drawn[(a, b)] = seg_drawn(ink, centres[a], centres[b], r) >= 0.9
    for (a, b), th in through.items():
        if not drawn[(a, b)]:
            continue
        if not th:
            pieces.add((a, b))
            continue
        seq = [a] + th + [b]
        subs = [tuple(sorted((seq[i], seq[i + 1]))) for i in range(len(seq) - 1)]
        if not all(drawn[sp] for sp in subs):
            pieces.add((a, b))
            through[(a, b)] = []
    # chains: pieces joined when the outer segment passes through the shared disc
    parent = {p: p for p in pieces}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pl = sorted(pieces)
    for p1, p2 in itertools.combinations(pl, 2):
        shared = set(p1) & set(p2)
        if len(shared) != 1:
            continue
        c = shared.pop()
        a = p1[0] if p1[1] == c else p1[1]
        b = p2[0] if p2[1] == c else p2[1]
        if c in through[tuple(sorted((a, b)))] and drawn[tuple(sorted((a, b)))]:
            parent[find(p1)] = find(p2)
    groups = {}
    for p in pl:
        groups.setdefault(find(p), []).append(p)
    chains, fixed, complex_ = [], [], False
    for g in groups.values():
        if len(g) == 1:
            fixed.append(g[0])
            continue
        nodes = sorted({x for p in g for x in p})
        p0, p1 = np.array(centres[nodes[0]]), None
        # order along principal direction
        pts = np.array([centres[x] for x in nodes])
        u = np.linalg.svd(pts - pts.mean(0))[2][0]
        order = [nodes[i] for i in np.argsort(pts @ u)]
        consec = {tuple(sorted((order[i], order[i + 1]))) for i in range(len(order) - 1)}
        if consec != set(g):
            complex_ = True
            fixed.extend(g)
            continue
        chains.append(order)
    return {"centres": centres, "r": r, "pieces": pieces, "chains": chains, "fixed": fixed,
            "complex": complex_, "info": info}


def chain_covers(k: int, minimal_only: bool):
    """Sets of intervals [i,j] over k pieces (k+1 nodes) whose union is all pieces."""
    ivs = [(i, j) for i in range(k + 1) for j in range(i + 1, k + 1)]
    out = []
    if not minimal_only and len(ivs) <= 15:
        for mask in range(1, 1 << len(ivs)):
            s = [ivs[t] for t in range(len(ivs)) if mask >> t & 1]
            cov = set()
            for i, j in s:
                cov.update(range(i, j))
            if len(cov) == k:
                out.append(s)
        return out
    res = set()

    def rec(chosen, cov):
        if len(res) > CAP:
            return
        unc = [p for p in range(k) if p not in cov]
        if not unc:
            # minimality
            for t in range(len(chosen)):
                rest = set()
                for q, (i, j) in enumerate(chosen):
                    if q != t:
                        rest.update(range(i, j))
                if len(rest) == k:
                    return
            res.add(tuple(sorted(chosen)))
            return
        p = unc[0]
        for i in range(0, p + 1):
            for j in range(p + 1, k + 1):
                rec(chosen + [(i, j)], cov | set(range(i, j)))

    rec([], set())
    out = [list(s) for s in res]
    if not minimal_only:
        out.append([(i, i + 1) for i in range(k)])
        out.append(ivs)
    return out


def readings(vg, minimal_only: bool, rng: random.Random):
    """Yield edge sets (list of node-index pairs) consistent with the drawn picture."""
    per_chain = []
    for order in vg["chains"]:
        covs = chain_covers(len(order) - 1, minimal_only)
        per_chain.append([[(order[i], order[j]) for i, j in c] for c in covs])
    total = 1
    for c in per_chain:
        total *= len(c)
    base = list(vg["fixed"])
    if total <= CAP:
        for combo in itertools.product(*per_chain):
            yield base + [e for part in combo for e in part]
    else:
        for _ in range(CAP):
            yield base + [e for c in per_chain for e in rng.choice(c)]


def graph_of(m, edges):
    g = nx.Graph()
    g.add_nodes_from(range(m))
    g.add_edges_from(edges)
    return g


def true_graph(adj, directed=False):
    a = np.array(adj)
    g = nx.DiGraph() if directed else nx.Graph()
    g.add_nodes_from(range(len(a)))
    for i, j in zip(*np.nonzero(a)):
        if directed:
            g.add_edge(int(i), int(j), capacity=int(a[i, j]))
        else:
            g.add_edge(int(i), int(j))
    return g


def truth_is_reading(vg, gt, rng):
    m = len(vg["centres"])
    h = nx.weisfeiler_lehman_graph_hash(gt)
    for e in readings(vg, False, rng):
        g = graph_of(m, e)
        if g.number_of_edges() == gt.number_of_edges() and \
                nx.weisfeiler_lehman_graph_hash(g) == h and nx.is_isomorphic(g, gt):
            return True
    return False


def disc_fill(rgb, c, r):
    x, y = c
    H, W = rgb.shape[:2]
    yy, xx = np.mgrid[max(0, int(y - r)):min(H, int(y + r) + 1), max(0, int(x - r)):min(W, int(x + r) + 1)]
    d = np.hypot(xx - x, yy - y)
    ring = (d > 0.6 * r) & (d < 0.8 * r)
    px = rgb[yy[ring], xx[ring]].astype(int)
    px = px[px.mean(1) > 60]  # drop glyph strokes
    return tuple(int(v) for v in np.median(px, 0)) if len(px) else (0, 0, 0)


def nonwhite(col):
    return max(255 - v for v in col) > 30


# ----------------------------------------------------------------------------- tasks
def audit_connectivity(i, row, rng):
    rgb, _ = to_work(load_rgb(row["image"]["bytes"]))
    adj = json.loads(row["adjacency_matrix"])
    gt = true_graph(adj)
    rec = {"task": "graph_connectivity", "idx": i, "n": len(adj), "m": gt.number_of_edges(),
           "gold": bool(row["label"]), "query_color": row["query_nodes_color"]}
    vg, ncand = validated(rgb, len(adj), gt, rng)
    rec["valid"] = vg is not None
    if vg is None:
        return {**rec, "label": "U", "why": "node detection failed" if ncand == 0
                else "truth not among readings (detector)"}
    m = len(vg["centres"])
    fills = [disc_fill(rgb, c, vg["r"]) for c in vg["centres"]]
    q = [k for k, f in enumerate(fills) if nonwhite(f)]
    rec.update(n_chains=len(vg["chains"]), chain_lens=[len(c) for c in vg["chains"]],
               query_fill=[fills[k] for k in q])
    if len(q) != 2:
        cols = np.array(fills)
        maj = np.median(cols, 0)
        dist = np.abs(cols - maj).sum(1)
        q = [k for k in np.argsort(-dist)[:2] if dist[k] > 60]
        if len(q) != 2:
            return {**rec, "label": "A", "why": "query nodes not uniquely identifiable by fill"}
    if not vg["chains"]:
        return {**rec, "label": "V", "why": "no collinear chains"}
    a, b = q
    if rec["gold"]:
        for e in readings(vg, True, rng):
            if not nx.has_path(graph_of(m, e), a, b):
                return {**rec, "label": "A", "why": "a valid reading disconnects the query"}
    else:
        if nx.has_path(graph_of(m, list(vg["pieces"])), a, b):
            return {**rec, "label": "A", "why": "elementary reading connects the query"}
    return {**rec, "label": "V", "why": "chains present but answer invariant"}


def audit_isomorphism(i, row, rng):
    rgb, _ = to_work(load_rgb(row["image"]["bytes"]))
    W = rgb.shape[1]
    rec = {"task": "graph_isomorphism", "idx": i, "gold": bool(row["label"])}
    vgs, gts = [], []
    for key, (lo, hi) in (("adjacency_matrix_G", (0, W // 2)), ("adjacency_matrix_H", (W // 2, W))):
        adj = json.loads(row[key])
        pm = np.zeros(rgb.shape[:2], bool)
        pm[:, lo:hi] = True
        gt = true_graph(adj)
        vg, ncand = validated(rgb, len(adj), gt, rng, pm)
        if vg is None:
            return {**rec, "label": "U", "valid": False,
                    "why": (f"node detection failed ({key[-1]})" if ncand == 0
                            else "truth not among readings (detector)")}
        vgs.append(vg)
        gts.append(gt)
    rec.update(n=[len(v["centres"]) for v in vgs], m=[g.number_of_edges() for g in gts],
               n_chains=[len(v["chains"]) for v in vgs],
               chain_lens=[[len(c) for c in v["chains"]] for v in vgs])
    rec["valid"] = True
    if not any(v["chains"] for v in vgs):
        return {**rec, "label": "V", "why": "no collinear chains"}
    if rec["gold"]:
        return {**rec, "label": "A", "why": "chain admits readings with a different edge count"}
    hashes = []
    for v in vgs:
        m = len(v["centres"])
        hs = {}
        for e in readings(v, False, rng):
            g = graph_of(m, e)
            hs.setdefault(nx.weisfeiler_lehman_graph_hash(g), g)
        hashes.append(hs)
    for h in set(hashes[0]) & set(hashes[1]):
        if nx.is_isomorphic(hashes[0][h], hashes[1][h]):
            return {**rec, "label": "A", "why": "isomorphic pair of valid readings exists"}
    return {**rec, "label": "V", "why": "chains present but answer invariant"}


_TEMPL = None


def glyph_vec(mask):
    ys, xs = np.nonzero(mask)
    if len(ys) < 5:
        return None
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
    v = np.asarray(Image.fromarray(crop).resize((24, 32), Image.BILINEAR)).astype(float).ravel()
    v -= v.mean()
    nv = np.linalg.norm(v)
    return v / nv if nv else None


def templates():
    global _TEMPL
    if _TEMPL is None:
        import matplotlib.font_manager as fm

        font = ImageFont.truetype(fm.findfont("DejaVu Sans"), 64)
        _TEMPL = {}
        for d in "0123456789":
            im = Image.new("L", (80, 90), 0)
            ImageDraw.Draw(im).text((10, 5), d, fill=255, font=font)
            _TEMPL[d] = glyph_vec(np.asarray(im) > 128)
    return _TEMPL


def read_digit(rgb, c, r):
    x, y = c
    sl = (slice(max(0, int(y - 0.8 * r)), int(y + 0.8 * r) + 1),
          slice(max(0, int(x - 0.8 * r)), int(x + 0.8 * r) + 1))
    g = rgb[sl].astype(int).mean(-1)
    yy, xx = np.mgrid[sl[0], sl[1]]
    inside = np.hypot(xx - x, yy - y) < 0.7 * r
    v = glyph_vec((g < 100) & inside)
    if v is None:
        return None, 0.0
    sc = {d: float(v @ t) for d, t in templates().items()}
    d = max(sc, key=sc.get)
    return d, sc[d]


def maxflow(g, s, t):
    return nx.maximum_flow_value(g, s, t, capacity="capacity") if s in g and t in g else 0


def audit_maxflow(i, row, rng):
    rgb, _ = to_work(load_rgb(row["image"]["bytes"]))
    adj = np.array(json.loads(row["adjacency_matrix"]))
    n = len(adj)
    s, t = int(row["source_node"]), int(row["sink_node"])
    gt = true_graph(adj, directed=True)
    gold = int(row["label"])
    rec = {"task": "graph_maxflow", "idx": i, "n": n, "m": gt.number_of_edges(), "gold": gold}
    rec["gold_matches_matrix"] = maxflow(gt, s, t) == gold
    cands = detect_nodes(rgb, n, return_all=True)
    if not cands:
        return {**rec, "label": "U", "why": "node detection failed"}
    for centres, r, info in cands:
        digits = [read_digit(rgb, c, r) for c in centres]
        ids = [int(d) if d is not None else -1 for d, _ in digits]
        if sorted(ids) == list(range(n)):
            break
    else:
        return {**rec, "label": "U", "why": f"node digits not a permutation {ids}"}
    pos = {ids[k]: centres[k] for k in range(n)}
    fills = {ids[k]: disc_fill(rgb, centres[k], r) for k in range(n)}
    coloured = [u for u, f in fills.items() if nonwhite(f)]
    rec["fills"] = {str(k): v for k, v in fills.items()}
    if sorted(coloured) != sorted([s, t]):
        return {**rec, "label": "A", "why": f"source/sink not uniquely coloured {coloured}"}
    src_red = fills[s][0] > fills[s][2]
    snk_blue = fills[t][2] > fills[t][0]
    rec["colour_roles_ok"] = bool(src_red and snk_blue)
    edges = [(int(u), int(v)) for u, v in gt.edges()]
    # validation: every true edge is drawn
    ink = ink_mask(rgb)
    drawn = [seg_drawn(ink, pos[u], pos[v], r) for u, v in edges]
    rec["min_drawn_frac"] = float(min(drawn))
    if min(drawn) < 0.9:
        return {**rec, "label": "U", "why": "a true edge not detected as drawn"}
    alts = []
    # pass-through: edge u->v through disc w -> reading u->w, w->v
    for u, v in edges:
        for w in range(n):
            if w in (u, v):
                continue
            d, tt = point_seg_dist(pos[w], pos[u], pos[v])
            if d < PASS_FRAC * r and 0 < tt < 1:
                g2 = gt.copy()
                c = g2[u][v]["capacity"]
                g2.remove_edge(u, v)
                for a, b in ((u, w), (w, v)):
                    g2.add_edge(a, b, capacity=g2[a][b]["capacity"] + c if g2.has_edge(a, b) else c)
                alts.append(("pass_through", g2))
    # capacity labels (green glyphs)
    a = rgb.astype(int)
    green = (a[..., 1] > a[..., 0] + 40) & (a[..., 1] > a[..., 2] + 40)
    lab, nl = ndi.label(ndi.binary_dilation(green, iterations=1))
    comps = []
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        msk = lab[sl] == k
        if msk.sum() < 8:
            continue
        cy, cx = ndi.center_of_mass(msk)
        comps.append({"x": cx + sl[1].start, "y": cy + sl[0].start,
                      "h": sl[0].stop - sl[0].start, "w": sl[1].stop - sl[1].start,
                      "box": (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)})
    rec["n_label_comps"] = len(comps)
    hmed = float(np.median([c["h"] for c in comps])) if comps else 0.0
    own = {}
    ambiguous = set()
    for ci, c in enumerate(comps):
        ds = sorted((point_seg_dist((c["x"], c["y"]), pos[u], pos[v])[0], (u, v)) for u, v in edges)
        if ds[0][0] > 1.5 * hmed:
            continue
        own.setdefault(ds[0][1], []).append(ci)
        if len(ds) > 1 and ds[1][0] < 1.5 * hmed and ds[1][0] < 1.5 * ds[0][0] + 2:
            ambiguous.add(frozenset((ds[0][1], ds[1][1])))
    hidden = [e for e in edges if e not in own]
    # overlapping padded boxes between labels of different edges
    pad = 0.4 * hmed
    lab_of = {e: comps[cs[0]] for e, cs in own.items()}
    for e1, e2 in itertools.combinations(list(lab_of), 2):
        b1, b2 = lab_of[e1]["box"], lab_of[e2]["box"]
        if (min(b1[2], b2[2]) + pad > max(b1[0], b2[0]) - pad
                and min(b1[3], b2[3]) + pad > max(b1[1], b2[1]) - pad):
            ambiguous.add(frozenset((e1, e2)))
    rec.update(hidden_labels=[list(e) for e in hidden],
               ambiguous_pairs=[sorted(list(p)) for p in ambiguous])
    capmax = int(adj.max())
    for pr in ambiguous:
        e1, e2 = list(pr)
        g2 = gt.copy()
        c1, c2 = g2[e1[0]][e1[1]]["capacity"], g2[e2[0]][e2[1]]["capacity"]
        g2[e1[0]][e1[1]]["capacity"], g2[e2[0]][e2[1]]["capacity"] = c2, c1
        alts.append(("label_swap", g2))
    for e in hidden:
        for c in range(1, max(capmax, 9) + 1):
            g2 = gt.copy()
            g2[e[0]][e[1]]["capacity"] = c
            alts.append(("label_hidden", g2))
    changed = sorted({kind for kind, g2 in alts if maxflow(g2, s, t) != maxflow(gt, s, t)})
    rec["alt_kinds"] = sorted({k for k, _ in alts})
    if changed:
        return {**rec, "label": "A", "why": "alternative reading changes max flow: " + ",".join(changed)}
    return {**rec, "label": "V", "why": "no answer-changing ambiguity" if not alts
            else "ambiguities present but answer invariant"}


def run(job):
    task, i = job
    rng = random.Random(1000 * len(task) + i)
    row = pd.read_parquet(os.path.join(DATA, task, "validation-00000-of-00001.parquet")).iloc[i]
    try:
        fn = {"graph_connectivity": audit_connectivity, "graph_isomorphism": audit_isomorphism,
              "graph_maxflow": audit_maxflow}[task]
        return fn(i, row, rng)
    except Exception as e:  # noqa: BLE001
        return {"task": task, "idx": i, "label": "U", "why": "error: " + repr(e)[:200]}


def main():
    global PASS_FRAC
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--pass-frac", type=float, default=1.0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tasks", default="graph_connectivity,graph_isomorphism,graph_maxflow")
    args = ap.parse_args()
    PASS_FRAC = args.pass_frac
    jobs = [(t, i) for t in args.tasks.split(",") for i in range(128)]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with Pool(24, initializer=_set_frac, initargs=(PASS_FRAC,)) as pool:
        res = pool.map(run, jobs, chunksize=2)
    with open(args.out, "w") as fh:
        for r in res:
            fh.write(json.dumps(r, default=str) + "\n")
    from collections import Counter
    for t in args.tasks.split(","):
        print(t, Counter(r["label"] for r in res if r["task"] == t),
              Counter(r["why"][:60] for r in res if r["task"] == t).most_common(6))


def _set_frac(f):
    global PASS_FRAC
    PASS_FRAC = f


if __name__ == "__main__":
    main()
