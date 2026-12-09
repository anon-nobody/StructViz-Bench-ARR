#!/usr/bin/env python3
"""Figure for Section 6: gain from the printed intermediate (P1 - P0) for text vs image input,
per model and modality. Reads r4_results.json and r5_results.json; writes
acl2027/figures/fig_r45.pdf."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ORDER = [("qwen", "Q2.5-7B"), ("qwen32b-hf", "Q2.5-32B"), ("qwen3vl8b", "Q3-8B"),
         ("internvl2-8b", "IVL2-8B"), ("internvl", "IVL2.5-8B"), ("llava-ov", "LLaVA-OV")]
MODS = [("tabular", "Tables"), ("timeseries", "Series"), ("graph", "Graphs")]


def main():
    r4 = json.load(open(os.path.join(HERE, "r4_results.json")))["models"]
    r5 = json.load(open(os.path.join(HERE, "r5_results.json")))["part_b"]
    B = {m: r4[m]["by_modality"] for m in r4}
    B.update({m: r5[m]["main"]["by_modality"] for m in r5})
    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 1.9), sharey=True)
    w = 0.26
    for ax, (md, lab) in zip(axes, MODS):
        xs = range(len(ORDER))
        for k, (ch, name, col) in enumerate((("text", "text", "#2b6cb0"),
                                              ("textimg", "text image", "#dd8452"),
                                              ("native", "native image", "#c44e52"))):
            vals = [B[m][md]["contrasts"][f"reasoning_P1_minus_P0_{ch}"]["est"] for m, _ in ORDER]
            lo = [B[m][md]["contrasts"][f"reasoning_P1_minus_P0_{ch}"]["lo"] for m, _ in ORDER]
            hi = [B[m][md]["contrasts"][f"reasoning_P1_minus_P0_{ch}"]["hi"] for m, _ in ORDER]
            ax.bar([x + (k - 1) * w for x in xs], vals, w, color=col, label=name,
                   yerr=[[v - a for v, a in zip(vals, lo)], [b - v for v, b in zip(vals, hi)]],
                   error_kw={"elinewidth": 0.5, "capsize": 0.8})
        ax.axhline(0, color="black", lw=0.5)
        ax.set_title(lab)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([n for _, n in ORDER], fontsize=5.5, rotation=35, ha="right")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Gain from intermediate (pp)")
    h, lab_ = axes[0].get_legend_handles_labels()
    fig.legend(h, lab_, frameon=False, fontsize=6.5, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.93))
    out = os.path.join(ROOT, "acl2027", "figures", "fig_r45.pdf")
    if os.path.isdir(os.path.dirname(out)):
        fig.savefig(out)


if __name__ == "__main__":
    main()
