"""Tabular expressive-suite answerability rule as first written (2026-09-23), before the
scatter-plot corrections of 2026-11-08 (comparison of two co-plotted columns, printed short
labels, the row-index column, pair-panel order). Kept verbatim for sens_oldset.py, which
recomputes the residual gap on the earlier question set. Executed inside the namespace of
v2_analysis; do not import directly."""
OLD_SOURCE = r'''
def classify_v2_tabular(r, const):
    task, q, rows = r["task"], r["question"], r["data"]
    nrows = len(rows)
    num_list = ans.numeric_cols(rows)
    num = set(num_list)
    qc = ans.quoted(q)
    has_avg = "average" in re.sub(r"'[^']*'", "", q).lower()
    lab_max = const["V2_ROW_LABEL_MAX_CHARS"]
    bar_cap = const["V2_BAR_MAX_PANELS"]
    bar_cols = set(num_list[:bar_cap] if bar_cap else num_list)
    annotated = nrows <= const["V2_BAR_ANNOTATE_MAX_ROWS"]
    first2 = set(num_list[:2]) if len(num_list) >= 2 else set()
    k_pairs = const["V2_SCATTER_MAX_PAIR_PANELS"]
    pairs = [p for p in combinations(range(len(num_list)), 2) if p != (0, 1)][:k_pairs]
    pair_sets = [{num_list[i], num_list[j]} for i, j in pairs]

    def heat_vis(c):  # heatmap shows numeric columns (annotated) and the index
        return c in num or c == ROW_INDEX

    def bar_vis(c, need_values):
        if c == ROW_INDEX:
            return True
        return c in bar_cols and (annotated or not need_values)

    out = {"table_image": "D", "text_only": "D"}
    if task == "value_extraction":
        col = re.search(r"value of '([^']*)' in row (\d+)", q).group(1)
        out["table_image"] = out["text_only"] = "V"
        lab = _label_visible(r, col, num, lab_max, True)
        out["heatmap"] = "V" if (col in num or lab) else "A"
        out["bar_chart"] = "V" if (bar_vis(col, True) or (col not in num and lab)) else "A"
        out["scatter_plot"] = "D" if col in first2 else "A"
        BRANCH[f"v2tab.value_extraction col_numeric={col in num} label_visible={lab}"] += 1
    elif task == "comparison" or (task not in ("aggregation", "counterfactual") and has_avg):
        a, b = qc[0], qc[1]
        out["heatmap"] = "D" if heat_vis(a) and heat_vis(b) else "A"
        # Lead-specified: bar chart mean comparison = V (row bars; means must be estimated).
        out["bar_chart"] = "V" if bar_vis(a, False) and bar_vis(b, False) else "A"
        out["scatter_plot"] = "A"
        BRANCH[f"v2tab.comparison-rule[{task}] both_numeric={a in num and b in num}"] += 1
    elif task in ("aggregation", "filtering", "trend_analysis"):
        col = qc[0]
        need = task != "trend_analysis"
        out["heatmap"] = "D" if heat_vis(col) else "A"
        out["bar_chart"] = "D" if bar_vis(col, need) else "A"
        out["scatter_plot"] = "A"
        BRANCH[f"v2tab.{task} col_numeric={col in num} row_index={col == ROW_INDEX} "
               f"bar_annotated={annotated}"] += 1
    elif task in ("ranking", "outlier_detection"):
        label_col, val_col = qc[0], qc[1]
        lab_h = _label_visible(r, label_col, num, lab_max, True)
        lab_s = _label_visible(r, label_col, num, SCATTER_LABEL_MAX_CHARS, False)
        out["heatmap"] = "D" if heat_vis(val_col) and lab_h else "A"
        out["bar_chart"] = ("D" if bar_vis(val_col, task == "outlier_detection") and lab_h
                            else "A")
        out["scatter_plot"] = "D" if val_col in first2 and lab_s else "A"
        BRANCH[f"v2tab.{task} value_numeric={val_col in num or val_col == ROW_INDEX} "
               f"label_visible={lab_h}"] += 1
    elif task == "correlation":
        a, b = qc[0], qc[1]
        out["heatmap"] = "D" if heat_vis(a) and heat_vis(b) else "A"
        out["bar_chart"] = "D" if bar_vis(a, False) and bar_vis(b, False) else "A"
        vis = {a, b} == first2 or {a, b} in pair_sets
        out["scatter_plot"] = "V" if vis else "A"
        BRANCH[f"v2tab.correlation first_pair={{a,b}}=={first2 == {a, b}} "
               f"pair_panel={{a, b}} in pair_sets"] += 1
    elif task == "counterfactual":
        cols = qc[:2] if len(qc) >= 2 else qc
        out["heatmap"] = "D" if all(heat_vis(c) for c in cols) else "A"
        out["bar_chart"] = "D" if all(bar_vis(c, False) for c in cols) else "A"
        out["scatter_plot"] = "A"
        BRANCH[f"v2tab.counterfactual cols_numeric={all(c in num for c in cols)}"] += 1
    else:
        raise ValueError(task)
    return out
'''
