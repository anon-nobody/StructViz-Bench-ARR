# Audit of two published benchmarks

Code and aggregate results behind the appendix "Audit of two published benchmarks": the IsoBench
graph tasks and RobustCQA. The protocol is summarised in `PROTOCOL.md`. Hypothesis, deciding
quantity and thresholds were pre-specified, and the audit labels were frozen before per-item
outputs were read.

## What is here

| Path | Content |
|---|---|
| `code/iso_detect.py`, `code/iso_audit.py` | IsoBench: node and edge detection on the released images; alternative readings; labels |
| `code/rcqa_mapping.py`, `code/rcqa_common.py`, `code/rcqa_audit.py` | RobustCQA: question-to-cell mapping; re-rendering; structural labels and twin certificate |
| `code/gen_rcqa_renderers.py` | builds `code/rcqa_renderers.py` from the plotting scripts in a local clone of the RobustCQA repository |
| `code/build_rcqa_manifest.py`, `code/run_qwen_rcqa.py` | the evaluated sample and the zero-shot Qwen2.5-VL-7B run |
| `code/analyze.py` | the decomposition (gap on all pairs, gap on present pairs, share, bootstrap intervals) |
| `work/results_isobench.json`, `work/results_rcqa.json` | aggregate results of `analyze.py` (counts, accuracies, shares, intervals) |

`scripts/analysis/prior_audit_summary.py` turns the two result files and the label files into
`scripts/analysis/prior_audit_summary.json`, which holds the numbers of the appendix.

## What is not here, and why

We release no data, images, per-item predictions or per-item labels of the audited benchmarks:

- IsoBench (dataset card: CC-BY-SA-4.0) and the per-item predictions of the IsoBench-Eval
  repository: obtain them from their sources.
- RobustCQA: its repository carries no licence file. Obtain it from its source. For the same
  reason `code/rcqa_renderers.py` (plotting code extracted from the benchmark's perturbation
  scripts) is not included; `code/gen_rcqa_renderers.py` regenerates it from a local clone. The
  benchmark's scorer is loaded from the clone (`Evaluation_Metric.py`), not copied.
- Our per-item audit labels (`labels/iso_labels.jsonl`, `labels/rcqa_labels.jsonl`), the evaluated
  manifest (`work/rcqa_manifest.jsonl`), the raw model outputs and the run log are derived from the
  benchmarks' items and are not included. The code regenerates them.

Because the label and manifest files are absent, `prior_audit_summary.py` stops with a message that
names them; the shipped `prior_audit_summary.json` holds its output. `compute_new_runs.py` likewise
needs the run log.

## Re-running

Place the sources under `scripts/prior_audit/data/`:

```
data/isobench/hf/<task>/validation-00000-of-00001.parquet   # graph_connectivity, graph_isomorphism, graph_maxflow
data/isobench_eval/repo/                                    # clone of the IsoBench-Eval repository
data/robustcqa/repo/                                        # clone of the RobustCQA repository
```

then, from the repository root (extra packages: `opencv-python`, `scipy`, `pandas`, `pyarrow`):

```bash
python -I scripts/prior_audit/code/iso_audit.py             # labels/iso_labels.jsonl
python -I scripts/prior_audit/code/gen_rcqa_renderers.py    # code/rcqa_renderers.py
python -I scripts/prior_audit/code/build_rcqa_manifest.py   # work/rcqa_manifest.jsonl, rcqa_all_pairs.jsonl
python -I scripts/prior_audit/code/rcqa_mapping.py          # work/rcqa_qmap.jsonl
python -I scripts/prior_audit/code/rcqa_audit.py            # labels/rcqa_labels.jsonl
CUDA_VISIBLE_DEVICES=0 python scripts/prior_audit/code/run_qwen_rcqa.py   # work/rcqa_qwen_raw.jsonl
python -I scripts/prior_audit/code/analyze.py               # work/results.json
python scripts/analysis/prior_audit_summary.py
```

`analyze.py` writes one file, `work/results.json`; the two shipped result files are its IsoBench
and RobustCQA parts.
