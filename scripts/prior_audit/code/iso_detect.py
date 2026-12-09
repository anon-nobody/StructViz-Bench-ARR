"""Pixel-level node and edge detection for IsoBench graph images (no model outputs used).

Nodes: ink mask (non-background) -> fill holes (outline rings become discs) -> morphological
opening with a disc of radius k (removes edge lines and glyph strokes) -> circular components.
k is lowered from large to small until exactly n circular components of similar area appear.
Edges: for every pair of detected discs, sample the segment between the two disc boundaries and call
it drawn if >= 90% of samples (with a 2-px perpendicular search) are ink.
"""
from __future__ import annotations

import io
import math

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

WORK_LONG = 2400  # analysis resolution (longer side, px)


def load_rgb(img_bytes: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"))


def to_work(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    s = WORK_LONG / max(rgb.shape[:2])
    return cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


def ink_mask(rgb: np.ndarray, thr: int = 40) -> np.ndarray:
    x = rgb.astype(int)
    return (np.abs(x - 255).max(-1) > thr)


def detect_nodes(rgb: np.ndarray, n: int, panel_mask: np.ndarray | None = None,
                 return_all: bool = False):
    """Return (centres [(x,y)], radius, info) or (None, None, info) if exactly n not found."""
    ink = ink_mask(rgb)
    if panel_mask is not None:
        ink &= panel_mask
    holes = ndi.binary_fill_holes(ink) & ~ink
    hl, nh = ndi.label(holes)
    filled_small, filled_round = ink, ink
    if nh:
        sizes = ndi.sum(holes, hl, index=np.arange(1, nh + 1))
        small = np.zeros(nh + 1, bool)
        rnd = np.zeros(nh + 1, bool)
        for idx, sl in enumerate(ndi.find_objects(hl), 1):
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            solid = ndi.binary_fill_holes(hl[sl] == idx).sum()  # include enclosed glyphs
            circ = solid / (math.pi * (max(h, w) / 2) ** 2)
            small[idx] = sizes[idx - 1] < math.pi * (0.04 * max(ink.shape)) ** 2
            rnd[idx] = small[idx] and circ > 0.7  # node interiors, not polygonal edge faces
        filled_small, filled_round = ink | small[hl], ink | rnd[hl]
    found = []
    for variant, mask in (("ink", ink), ("filled_small", filled_small),
                          ("filled_round", filled_round)):
      best = None
      dt = ndi.distance_transform_edt(mask)
      for k in range(80, 2, -1):
          lab, nl = ndi.label(dt >= k)
          if nl < n:
              continue
          objs = ndi.find_objects(lab)
          comps = []
          for idx, sl in enumerate(objs, 1):
              m = lab[sl] == idx
              area = m.sum()
              h, w = m.shape
              circ = area / (math.pi * (max(h, w) / 2) ** 2) if max(h, w) > 2 else 1.0
              cy, cx = ndi.center_of_mass(m)
              r_eq = math.sqrt(area / math.pi) + k
              comps.append((cx + sl[1].start, cy + sl[0].start, r_eq, circ, area))
          circ_comps = [c for c in comps if c[3] > 0.6]
          if len(circ_comps) >= n:
              rr = np.array(sorted(c[2] for c in circ_comps))[-n:]
              med = float(np.median(rr))
              same = [c for c in circ_comps if abs(c[2] - med) <= 0.2 * med]
              if len(same) == n:
                  best = (same, k, len(comps) - len(same), variant)
                  break
      if best is not None:
          found.append(best)
    # arrowheads/blobs can mimic small discs: prefer the variant with the larger node radius
    found.sort(key=lambda b: -np.median([c[2] for c in b[0]]))
    if return_all:
        return [([(c[0], c[1]) for c in b[0]],
                 float(np.median([c[2] for c in b[0]])),
                 {"k": b[1], "extra_components": b[2], "variant": b[3]}) for b in found]
    best = found[0] if found else None
    if best is None:
        return None, None, {"reason": "node count mismatch"}
    same, k, extra, variant = best
    r = float(np.median([c[2] for c in same]))
    return [(c[0], c[1]) for c in same], r, {"k": k, "extra_components": extra, "variant": variant}


def seg_drawn(ink: np.ndarray, p, q, r: float, thr: float = 0.9) -> float:
    """Fraction of samples on segment p->q (outside both discs) that hit ink within 2 px."""
    (x0, y0), (x1, y1) = p, q
    L = math.hypot(x1 - x0, y1 - y0)
    if L <= 2.2 * r:
        return 1.0  # touching discs: nothing to sample
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    nx, ny = -uy, ux
    ts = np.arange(r * 1.15, L - r * 1.15, 1.0)
    w = max(2, int(round(0.1 * r)))  # tolerance for centre error / line width
    offs = range(-w, w + 1)
    hit = 0
    H, W = ink.shape
    for t in ts:
        cx, cy = x0 + ux * t, y0 + uy * t
        ok = False
        for o in offs:
            xx, yy = int(round(cx + nx * o)), int(round(cy + ny * o))
            if 0 <= xx < W and 0 <= yy < H and ink[yy, xx]:
                ok = True
                break
        hit += ok
    return hit / max(len(ts), 1)


def point_seg_dist(c, p, q) -> tuple[float, float]:
    """Distance of point c to segment p-q and the projection parameter t in [0,1]."""
    (x, y), (x0, y0), (x1, y1) = c, p, q
    dx, dy = x1 - x0, y1 - y0
    L2 = dx * dx + dy * dy
    t = ((x - x0) * dx + (y - y0) * dy) / L2 if L2 else 0.0
    t = min(max(t, 0.0), 1.0)
    return math.hypot(x - (x0 + t * dx), y - (y0 + t * dy)), t


def visual_edges(rgb: np.ndarray, centres, r: float, thr: float = 0.9):
    """Drawn elementary segments: pairs (a,b) whose segment passes through no other disc (< r)
    and is drawn. Also returns, for every drawn pair (elementary or not), the discs it passes."""
    ink = ink_mask(rgb, 25)
    m = len(centres)
    elem, frac = set(), {}
    for a in range(m):
        for b in range(a + 1, m):
            through = []
            for c in range(m):
                if c in (a, b):
                    continue
                d, t = point_seg_dist(centres[c], centres[a], centres[b])
                if d < r and 0 < t < 1:
                    through.append(c)
            if through:
                continue
            f = seg_drawn(ink, centres[a], centres[b], r)
            frac[(a, b)] = f
            if f >= thr:
                elem.add((a, b))
    return elem, frac


def refine_centres(rgb: np.ndarray, centres, r: float):
    """Re-centre each disc on the circle that best matches its boundary (a merged edge face can
    bias the component centroid): maximise ink on a ring of radius rho in [0.8r, 1.05r] minus ink
    on the ring at 1.3r, over centres within +-0.4r."""
    ink = ink_mask(rgb).astype(np.float32)
    H, W = ink.shape
    ang = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    cs, sn = np.cos(ang), np.sin(ang)
    out = []
    span = np.arange(-0.4 * r, 0.4 * r + 1e-9, max(1.0, r / 25))
    for (x, y) in centres:
        best, bxy = -9, (x, y)
        for dx in span:
            for dy in span:
                cx, cy = x + dx, y + dy
                outer = ink[np.clip((cy + 1.3 * r * sn).astype(int), 0, H - 1),
                            np.clip((cx + 1.3 * r * cs).astype(int), 0, W - 1)].mean()
                inner = max(ink[np.clip((cy + rho * r * sn).astype(int), 0, H - 1),
                                np.clip((cx + rho * r * cs).astype(int), 0, W - 1)].mean()
                            for rho in (0.8, 0.9, 0.97, 1.03))
                sc = inner - outer
                if sc > best:
                    best, bxy = sc, (cx, cy)
        out.append(bxy)
    return out
