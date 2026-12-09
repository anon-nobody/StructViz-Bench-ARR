#!/usr/bin/env python3
"""Figure: absent share of the default audit vs. a common multiplier on every renderer size limit.

Reads scripts/analysis/render_sweep.json (render_sweep.py). Writes
acl2027/figures/fig_render_sweep.pdf and .png.
"""
from __future__ import annotations

import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "acl2027", "figures", "fig_render_sweep")
MODS = [("tabular", "Tables", "#3b6ea5"), ("timeseries", "Series", "#c8742b"),
        ("graph", "Graphs", "#4a8c5a")]
NONE_X = 6.0  # plotted position of "no size limit" on the log2 axis (beyond 4x = 2)


def main() -> int:
    r = json.load(open(os.path.join(HERE, "render_sweep.json")))
    j = r["joint"]
    ss = sorted(float(k) for k in j if k != "none")
    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    ax.axvspan(math.log2(0.5), math.log2(2), color="0.93", lw=0)
    ax.axvline(0, color="0.5", lw=0.6, ls=":")
    for md, name, col in MODS:
        xs = [math.log2(s) for s in ss]
        ys = [j[f"{s:g}"]["A"][md] for s in ss]
        ax.plot(xs, ys, "-o", color=col, ms=2.5, lw=1.1, label=name)
        yn = j["none"]["A"][md]
        ax.plot([xs[-1], NONE_X], [ys[-1], yn], ":", color=col, lw=0.9)
        ax.plot([NONE_X], [yn], "s", color=col, ms=3)
    ax.set_xticks([math.log2(s) for s in (0.25, 0.5, 1, 2, 4)] + [NONE_X])
    ax.set_xticklabels(["¼×", "½×", "1×\n(default)", "2×", "4×", "no\nlimit"])
    ax.set_xlabel("multiplier on every size limit (rows, lines, labelled nodes)")
    ax.set_ylabel("absent pairs (%)")
    ax.set_ylim(0, 80)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}.{ext}", dpi=200)
    print("wrote", OUT + ".{pdf,png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
