"""Shared helpers for the RobustCQA audit: load a table + title/y-label exactly as the scripts do,
render a perturbation to an RGB array with the extracted renderers (rcqa_renderers.py, written by gen_rcqa_renderers.py)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

pd.set_option("future.infer_string", False)  # pandas<3 object dtype, as the scripts assume

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(HERE, "data", "robustcqa", "repo")
sys.path.insert(0, os.path.join(HERE, "code"))

import rcqa_renderers  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

RANDOM_PIDS = {
    "11bi", "2bii2", "4a1", "12a", "2bii1", "12b", "2biii1", "3b", "4a2", "2biii2", "4eiv", "4eii",
    "4a3", "2bi2", "2ci2", "2aii1", "4eiii", "2aiii1", "2bi1", "2ci1", "2cii2", "4dii", "3aii",
    "4cii", "4ci", "2ciii1", "4di", "4diii", "2ai1", "2ciii2", "6a", "7evi", "7ci", "2cii1", "7eiv",
    "7ev",
}


def load_table(split: str, imgname: str) -> tuple[pd.DataFrame, str, str]:
    """Copied from the scripts' loop header: table, title, y_label."""
    table = pd.read_csv(os.path.join(REPO, "final_data", split, "tables", imgname + ".csv"))
    title, y_label = "", ""
    json_path = os.path.join(REPO, "final_data", split, "annotations", imgname + ".json")
    try:
        if os.path.exists(json_path):
            with open(json_path) as f:
                annotations = json.load(f)
                gen_info = annotations["general_figure_info"]
                if "title" in gen_info:
                    title = gen_info["title"]["text"]
                if "y_axis" in gen_info and "label" in gen_info["y_axis"]:
                    y_label = gen_info["y_axis"]["label"]["text"]
    except Exception:
        pass
    return table, title, y_label


def render(pid: str, table: pd.DataFrame, title: str, y_label: str, seed: int = 0):
    """Return (fig, rgb uint8 array) or (None, None) if the script skips this table."""
    plt.close("all")
    fig = rcqa_renderers.RENDERERS[pid](table.copy(), title, y_label, seed)
    if fig is None:
        return None, None
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    return fig, rgb


def released(split: str, pid: str, imgname: str) -> np.ndarray:
    from PIL import Image

    p = os.path.join(REPO, "final_data", split, "plots", pid, imgname + ".png")
    return np.asarray(Image.open(p).convert("RGB"))
