# StructViz-Bench

A Unified Benchmark for Evaluating MLLM Reasoning over Visualized Structured Data

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

StructViz-Bench is a unified benchmark for systematically evaluating how visualization format affects MLLM reasoning across tabular, time-series, and graph data. By keeping underlying data and question semantics fixed while varying the visual representation, it enables direct measurement of visualization sensitivity across 14 visualization types (18,315 rendered instances per model; seven models on the default suite and ten on the expressive suite in the paper).

## What's new in this update

- **Ten expressive-suite models.** Four open models were added on the 1,096-question strict
  subset (5,480 question-format rows each): InternVL3.5-8B, Gemma-4-E4B, Qwen2.5-VL-3B and
  Qwen2.5-VL-72B with 4-bit AWQ weights. With Qwen2.5-VL-7B, Qwen2.5-VL-32B and Qwen3-VL-8B (all
  questions) and InternVL2-4B, InternVL2-8B and InternVL2.5-8B with 6 tiles (subset) this gives
  the ten models of the paper's expressive-suite table. Predictions:
  `results/review/v2sub_{internvl35_8b,gemma4_e4b,qwen3b,qwen72b_awq}.jsonl`. See "Expressive-suite
  models" below.
- **LLaVA-OneVision-7B** was run on the same subset (`results/review/v2sub_llava_ov_7b.jsonl`) and
  is kept out of the gap tables: it answers in sentences at a rate that depends on the format, so
  its exact-match gap partly measures answer style (`scripts/analysis/llava_sentence_check.py`).
- **Twin-certificate test of the audit** (`scripts/twins/`, `scripts/analysis/twin_certificates_summary.py`).
  A (question, format) pair is certified absent when an edit of the data changes the answer and
  leaves the rendering identical as an array. See "Twin certificates" below.
- **Audit of two published benchmarks** (`scripts/prior_audit/`, `scripts/analysis/prior_audit_summary.py`):
  the IsoBench graph tasks and RobustCQA. Code and aggregate results only. See "Audit of two
  published benchmarks" below.
- **Three audit rules corrected (52 pairs).** The twin test found 52 default-suite pairs that the
  rules called answerable and that are absent. `scripts/analysis/answerability.py` is corrected
  and every result file that depends on the labels was regenerated. See "Rule corrections" below.
- **Sensitivity to the strict scatter-plot label** (`scripts/analysis/scatter_label_sensitivity.py`,
  `scatter_lookup_tolerance.py`). See "Additional analyses".

## What was new in the previous version

- **Expressive-suite multi-model runs.** The corrected (v2) rendering suite is now also run with
  Qwen2.5-VL-32B and Qwen3-VL-8B on all questions, and with InternVL2-4B, InternVL2-8B and
  InternVL2.5-8B (6 tiles) on the 1,096-question strict subset. Predictions are in
  `results/review/v2_*.jsonl` and `results/review/v2sub_*.jsonl`, summarised by
  `scripts/analysis/v2_multimodel.py` and `v2_multimodel_normalized.py`.
- **Canonical scoring.** `scripts/analysis/scoring.py` defines `canonical_em`, a label-normalised
  exact match applied to every result file (`canonical_rescore.py`, `canonical_extras.py`; unit
  tests in `tests/test_scoring.py`). `python scripts/acl_numbers/recompute.py` recomputes every
  data-derived number of the paper under this metric into `scripts/acl_numbers/recomputed.json`;
  it needs the model output text of all rows, which this release withholds on ETT-derived rows
  (see "ETT-derived items"), so on the released rows it stops with a message.
- **Transcription experiment.** In transcribe-then-answer, Qwen2.5-VL-7B first transcribes each
  rendering to plain text and then answers from its own transcript alone
  (`results/review/tta_qwen.jsonl`, `scripts/analysis/tta_analysis.py`). Chain-of-thought
  re-runs are in `results/review/cot_*` (`scripts/analysis/cot_v2_audit.py`).
- **ChartQA external test (scripts only).** `scripts/review/fetch_chartqa.py` and
  `build_chartqa.py` download ChartQA and build the test items; `scripts/review/eval_lora_chartqa.py`,
  `scripts/analysis/chartqa_score.py` and `chartqa_lora_paired.py` score them. ChartQA is
  GPL-3.0, so its data, renderings and per-question predictions are not included; only the
  aggregate results (`scripts/analysis/chartqa_*.json`) are.
- **ETT rebuild.** The ETT-derived items ship without their series and answers, together with a
  script that rebuilds them from the original ETT files (see "ETT-derived items" below).
- **Further analyses** with their result JSONs in `scripts/analysis/`: error taxonomy, template
  difficulty, renderer-parameter sensitivity, the answer-absent bound (`h1_bound.py`) and a
  signal-detection view of the format gap (`h7_sdt.py`).

## Key Results

### Overall Leaderboard
| Model | Overall EM (%) | Tabular (%) | Time Series (%) | Graph (%) |
|---|---|---|---|---|
| Gemini-2.0-Flash | 36.2 | 42.4 | 27.2 | 39.3 |
| GPT-4o | 34.4 | 41.4 | 21.8 | 43.6 |
| Qwen2.5-VL-7B | 32.4 | 37.7 | 24.3 | 35.3 |
| Claude Sonnet 4 | 26.8 | 30.2 | 17.5 | 39.7 |

### Visualization Sensitivity Gaps
| Model | Tabular Gap (pp) | Time Series Gap (pp) | Graph Gap (pp) |
|---|---|---|---|
| Gemini-2.0-Flash | 40.5 | 19.2 | 21.7 |
| GPT-4o | 36.7 | 25.7 | 23.0 |
| Qwen2.5-VL-7B | 37.1 | 13.6 | 14.8 |
| Claude Sonnet 4 | 28.4 | 12.0 | 14.7 |


### Extension Experiments

| Experiment | Description | Status |
|---|---|---|
| Viz-Removal Ablation | Leave-one-out pooling analysis | Run, but not used in the paper (the pooled mean rises by construction when the worst format is removed) |
| Prompt Sensitivity | 4 prompt variants (concise, detailed, CoT, minimal) | Complete |
| Mixed-Type (Level 2) | Cross-modal pilot: one (table, series, graph) triple, 30 unique problems, 600 item ids (15–25 repeats each) | Pilot only; no significance claims |


## Benchmark Structure

```text
StructViz-Bench
├── Level 1: Single-Type
│   ├── Tabular      (value extraction, trend analysis, comparison)
│   ├── Time Series  (forecasting, anomaly detection, pattern classification)
│   └── Graph        (connectivity, shortest path, community)
├── Level 2: Mixed-Type
│   ├── Tabular + Time Series
│   ├── Tabular + Graph
│   └── Time Series + Graph
└── Level 3: Reasoning Depth
    ├── 1-hop
    ├── 2-hop
    ├── 3-hop
    └── Counterfactual
```

- **Total items:** 3,795
- **Rendered instances per model:** 18,315
- **Models in the paper:** 7 (GPT-4o, Gemini-2.0-Flash, Gemini-2.5-Flash, Claude Sonnet 4, Qwen2.5-VL-7B/32B, InternVL2.5-8B); an eighth run (`results/full_llava.jsonl`, LLaVA-OneVision) is released but not used in the paper because it is degenerate: exact match is identical across all formats of every modality and the per-question flip rate is 0%, i.e. its outputs did not depend on the image

## Visualization Families

- **Tabular:** `bar_chart`, `heatmap`, `table_image`, `scatter_plot`, `text_only`
- **Time Series:** `line_plot`, `gaf`, `recurrence_plot`, `heatmap`, `text_only`
- **Graph:** `node_link`, `adjacency_matrix`, `circular_layout`, `text_only`

## Quick Start

```bash
# Clone and setup
git clone <repo-url>
cd StructViz-Bench
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=.

# 1. Generate benchmark data (synthetic only)
python scripts/generate_benchmark.py \
  --config configs/generation.yaml \
  --output benchmark/base_items.jsonl

# 1b. Include real-world datasets (requires data/external/)
python scripts/generate_benchmark.py \
  --config configs/generation.yaml \
  --output benchmark/realworld_test.jsonl \
  --include-realworld

# 2. Render visualizations
python scripts/render_all.py \
  --input benchmark/base_items.jsonl \
  --output-dir benchmark/rendered/

# 3. Run evaluation (single model, requires API keys)
python scripts/run_fullscale_eval.py \
  --model gpt4o \
  --benchmark benchmark/realworld_test.jsonl \
  --output-dir results/

# 4. Generate analysis report
python scripts/analyze_fullscale_results.py --results-dir results/

# 5. Ablation studies (offline recomputation from predictions; stops on the released rows,
#    whose model outputs are withheld for ETT-derived items)
python scripts/run_ablation.py viz-removal \
  --results-dir results/ --output-dir results/ablation/

# 5b. Prompt sensitivity (requires live model inference)
python scripts/run_ablation.py prompt-sensitivity \
  --model gpt4o --benchmark benchmark/realworld_test.jsonl

```

## Repository Layout

```
StructViz-Bench/
├── README.md
├── REPRODUCTION.md          # Step-by-step reproduction guide
├── DATASET_CARD.md          # HuggingFace dataset card
├── LICENSE                  # Apache-2.0 (code); CC-BY-4.0 (data)
├── requirements.txt
├── configs/                 # Experiment configurations
├── data/                    # Benchmark data (generated)
├── results/                 # Evaluation outputs
├── scripts/                 # All runnable scripts (analysis/, twins/, prior_audit/, ...)
├── src/                     # Source modules
└── tests/                   # Unit tests
```

## Citation

```bibtex
@misc{structvizbench2026,
  title={StructViz-Bench: A Controlled Study of Visualization-Format Dependence in Multimodal LLM Reasoning over Structured Data},
  author={Anonymous},
  note={Under review},
  year={2026}
}
```

## License

- **Code**: Apache-2.0
- **Benchmark data**: CC-BY-4.0, except the ETT-derived items (see below), which are not
  redistributed and must be rebuilt from the original ETT files

## ETT-derived items

The 840 time-series questions built from ETT windows (`source == "ett"`, `data_id` starting with
`ett_`) are released **without** their series and answer keys. ETT
([zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset)) is licensed CC BY-ND 4.0, which
does not permit sharing adapted material. The windowed series, the answers computed from them and
the two human-audit images that render them are therefore not distributed. In
`benchmark/realworld_test.jsonl` these rows keep their question, task, difficulty and metadata,
with `data` and `answer` set to `null` and `"ett_redacted": true`. In `results/` and the human-eval
files their `answer` / `ground_truth` is null or empty.

**Model outputs on these rows are withheld as well; only scores are released for them.** A
prediction, raw response, transcript or reasoning text about an ETT question can repeat series
values or the answer key, so on the ETT rows of every result file under `results/` the fields
`prediction`, `raw_response`, `prediction_raw`, `transcript` and the text fields derived from a
chain-of-thought response are null, with `"model_output_redacted": true`
(`"prediction_redacted": true` in `results/v2/rawtext_qwen.jsonl`). The stored scores
(`exact_match`, `f1`, `numeric_accuracy`, ...) and the run metadata are kept, and each such row
carries `canonical_em`, the label-normalised exact match of `scripts/analysis/scoring.py`
computed before the text was removed (not available for `results/review/tta_qwen.jsonl`). Rows
of all other sources are released in full.

The rebuild below restores series and answers; it cannot regenerate model outputs, because they
are not derived from ETT by our code, so they stay withheld after a restore. Consequences:

- Analyses that need only scores still run on the rebuilt tree and reproduce their shipped
  JSON, because `scoring.row_score` uses the stored `canonical_em` on these rows: for example
  `answerability.py`, `review_acl_r3_stats.py` (with the ChartQA items), `v2_multimodel.py`,
  `ability_absent.py`, `audit_misclass.py`, `h1_bound.py`, `residual_robust.py`,
  `param_sensitivity.py`, `prior_and_subsets.py`, the two scatter scripts,
  `twin_behaviour_expressive.py` and `llava_sentence_check.py`. `analyze_fullscale_results.py`,
  `compute_confidence_intervals.py` and `generate_paper_figures.py` read stored scores only
  and give the same output with and without the model output text.
- Analyses that parse model output text cannot be recomputed from the released rows without
  re-running the models. They stop with a message that says so, and their shipped result
  files hold our runs: `canonical_rescore.py` and `canonical_extras.py`
  (`canonical_results.json`), `cluster_cis.py`, `cot_audit.py`, `cot_v2_audit.py`,
  `error_taxonomy.py`, `h7_sdt.py`, `v2_multimodel_normalized.py`, `tta_analysis.py`, and
  therefore `scripts/acl_numbers/recompute.py` as a whole; also `run_ablation.py viz-removal`
  and `recompute_with_extraction.py`, which recompute metrics from predictions.
  `scripts/verify_paper_numbers.py` skips its two majority-vote ensemble checks for the same
  reason.

To rebuild the items from the original ETT CSVs (fetched from ETDataset at commit `1d16c8f`,
sha256-checked) and restore every other redacted value byte-for-byte:

```bash
pip install -r requirements.txt
python scripts/data/rebuild_ett.py --download --restore .
```

Pass `--data-dir <path/to/ETT-small>` instead of `--download` to use a local copy. The script
regenerates the items with the benchmark's own generator and config, checks each one against the
hashes in `data/ett_redaction_manifest.json` (hashes only, no values), re-renders the removed
images and verifies every restored file against its sha256: files without model outputs against
the original, result files against the original minus the withheld model outputs.
`scripts/verify_paper_numbers.py` asks for this step when it finds redacted items. The 30 rows
labelled `ett` whose `data_id` starts with `nx_` are NetworkX degree sequences (Karate Club,
Les Misérables, Florentine Families), not ETT data, and ship in full.

## Corrected rendering suite (v2), no-image baseline, and calculation-aid experiment

The audit in the paper found that many v1 renderings do not encode the queried answer
(bar charts draw column means only, scatter plots two columns, table/text views the first
12/14 rows, graph drawings label nodes only below 30 nodes). `scripts/render_suite.py --suite v2`
re-renders every item so that this "absent" share drops to 18% / 42% / 0% (tables / series /
graphs, strict audit; GAF and recurrence plots are kept as deliberately lossy transforms), and
`--suite assist` renders the 255 mean-comparison questions in a 2x2 (table / row-level bars,
with / without the column means). The v1 renderers are byte-identical
(`scripts/analysis/check_v1_unchanged.py`).

- Renderer size limits: `scripts/analysis/render_sweep.py` re-runs the v1 audit with every
  size limit (rows, listing lines, labelled nodes) scaled by a common factor and writes
  `render_sweep.json` (no inference; needs the rebuilt ETT items; `fig_render_sweep.py` draws
  the curve). Halving to doubling
  the limits gives 65.6-45.2% absent for tables, 51.5-49.8% for series and 50.2-28.3% for graphs;
  with no size limit, 42.6% / 35.5% / 3.2% remain (values after the rule corrections below).
- Audit errors: `scripts/analysis/audit_misclass.py` asks how many expressive-suite pairs the
  strict audit would have to misclassify to erase each residual gap (uniform and rule-level
  removal, a cross-model check on the focal model's discordant questions, and the v2 human
  re-rating); writes `audit_misclass.json` (needs the rebuilt ETT items).
- Audit rule fix (2026-12-08): the graph template "If one random edge were removed, would the
  total edge count decrease by one?" is "yes" for any graph with an edge, so it is now class C
  (constant) in both suites, like the add-edge template. The default-suite absent share of graph
  pairs is 44% (was 47%) and the expressive-suite graph set has 508 questions (was 528); all
  result files under `scripts/analysis/` were regenerated.
- Rule corrections (2026-12-09): see "Rule corrections" below. With them the default-suite absent
  share is 57.3% of tabular pairs (was 56.8%) and 44.6% of graph pairs (was 44.2%); the series
  share and all expressive-suite labels are unchanged.
- Audit validity from model data: `scripts/analysis/ability_absent.py` compares the ability slope
  on absent and answerable pairs (pair fixed effects, cross-fitted ability, seven models) and
  writes `ability_absent.json`.
- Residual gaps: `scripts/analysis/residual_robust.py` recomputes the expressive-suite gaps with
  one format left out (scatter plot, adjacency matrix), with an omnibus permutation test that needs
  no choice of best and worst format, and without two near-constant graph templates
  (`residual_robust.json`).
- Differences between models: `scripts/analysis/residual_heterogeneity.py` compares the residual
  gaps of the three models run on all expressive-suite pairs on one shared question set per
  modality, with the same object-cluster resamples for every model, and counts the data objects
  behind each question set (`residual_heterogeneity.json`; needs the rebuilt ETT items). The
  comparison is post hoc and not adjusted for multiplicity.
- Sensitivity of the tabular residual gap: `scripts/analysis/sens_grid.py` recomputes the gap of
  the three models run on all pairs under both label sets, normalised and strict exact match,
  with and without the scatter plot, each with the naive and the cross-fitted estimate and a
  range permutation test (`sens_grid.json`). `sens_between.py` gives the differences between
  those models in every cell (`sens_between.json`), and `sens_tolerance.py` rescores all ten
  models with answers within 5% of a numeric key counted as correct (`sens_tolerance.json`).
  `sens_certified.py` and `sens_certified_addendum.py` check whether expressive-suite pairs
  that hold a twin certificate fall in the residual question sets, and tabulate the
  default-suite gap decomposition per modality (`sens_certified.json`,
  `sens_certified_addendum.json`). `sens_tables.py` formats the tables. All of these need the
  rebuilt ETT items and share `sens_common.py`. They were added after results were seen.
- Further post hoc checks of the same gap: `sens_allmodels.py` gives it under both scorers for
  all ten expressive-suite models, with the range permutation test (`sens_allmodels.json`);
  `sens_oldset.py` recomputes it on the 186 questions that the scatter-plot rule as first written
  (`sens_oldrule_tabular.py`) marks answerable in every format (`sens_oldset.json`); and
  `sens_composition.py` tabulates the task composition of the question sets with per-task
  accuracy by format (`sens_composition.json`). `sens_tables.py` formats these as well.
- Where the tabular gap sits (split chosen after outputs were read): `sens_task.py` gives the
  gap per task for the three models run on all pairs, with and without the scatter plot; counts
  the value lookups that ask for a text cell and the bare-number responses per format; rescores
  the correlation questions with increasing/decreasing read as positive/negative; and recomputes
  the gap without the lookups, the correlation questions, and the scatter plot
  (`sens_task.json`). `sens_tables.py` formats the per-task table.
- Precomputation experiment with `\boxed{}` answers unwrapped:
  `scripts/analysis/r4_unboxed_summary.py` recomputes the summary quantities with the wrapper
  removed for one model, two models or all models, and `r4_unboxed_null.py` repeats the
  fixed-reading-rate counts (`r4_unboxed_summary.json`, `r4_unboxed_null.json`). Both read the
  per-item outputs under `results/r4` to `results/r6`, which are not redistributed; the JSON
  files hold aggregates only.
- Prompt-example control: `scripts/eval_local_suite.py --neutral-examples` replaces the two
  example strings of the system prompt that coincide with answer keys; it was run with Qwen2.5-VL-7B
  on `benchmark/render_v2/manifest_promptex.jsonl` (755 pairs, with and without the flag).
  `scripts/analysis/promptex_analysis.py` → `promptex_results.json` (aggregates; the two raw
  result files are not shipped).
- Manifests with image sha256 and sizes: `benchmark/render_v2/manifest.jsonl`,
  `benchmark/render_assist/manifest.jsonl` (images regenerate deterministically; 1.6 GB, not shipped).
- Evaluation: `scripts/eval_local_suite.py` (Qwen2.5-VL-7B, revision cc594898, greedy, raw
  responses kept; `--no-image` sends the question alone with the image phrase removed from the
  system prompt); `scripts/run_v2_queue.sh` schedules the runs on shared GPUs;
  `scripts/merge_shards.py` merges and checks shards.
- Results: `results/v2/v2_qwen.jsonl` (18,975 rows), `results/v2/noimage_qwen.jsonl` (3,795),
  `results/v2/assist_qwen.jsonl` (1,020), `results/v2/rawtext_qwen.jsonl` (3,795; the same
  model given the data as text, `--raw-text`). A second open model, InternVL2.5-8B (revision
  e9e4c0dc, 448-px single tile), was run on the 1,096 strictly fully-answerable questions
  (`benchmark/render_v2/fully_answerable_qids.txt`, `manifest_subset32b.jsonl`):
  `results/v2/v2_internvl_subset.jsonl` (5,480), `noimage_internvl.jsonl` (1,096),
  `assist_internvl.jsonl` (1,020). Analysis: `scripts/analysis/v2_analysis.py`
  (`v2_analysis_output.txt`, `v2_results.json`; `--strict-answerable` writes
  `v2_results_strict.json`, `--model internvl` writes `v2_results_internvl_strict.json`);
  `verify_paper_numbers.py` checks the expressive-suite (v2) numbers against these files.
- Human audits: `human_eval_package/` (100 v1 renderings, two raters) and `human_eval_package_v2/`
  (30 corrected renderings re-judged by the same two raters; 22 repeat v1 items). Each holds the
  items, images, returned sheets (notes withheld until de-anonymisation), a recomputation of every
  disputed key (`analysis/`), and the aggregation scripts; the harness recomputes the appendix counts.

## Expressive-suite models

| Model | Hugging Face id | Revision | Rows | Result file |
|---|---|---|---|---|
| Qwen2.5-VL-7B | `Qwen/Qwen2.5-VL-7B-Instruct` | `cc594898` | 18,975 | `results/v2/v2_qwen.jsonl` |
| Qwen2.5-VL-32B | `Qwen/Qwen2.5-VL-32B-Instruct` | `7cfb30d7` | 18,975 | `results/review/v2_qwen32b.jsonl` |
| Qwen3-VL-8B | `Qwen/Qwen3-VL-8B-Instruct` | `0c351dd0` | 18,975 | `results/review/v2_qwen3vl8b.jsonl` |
| InternVL2-4B | `OpenGVLab/InternVL2-4B` | `6eb21ec2` | 5,480 | `results/review/v2sub_internvl2_4b.jsonl` |
| InternVL2-8B | `OpenGVLab/InternVL2-8B` | `6fb9ad69` | 5,480 | `results/review/v2sub_internvl2_8b.jsonl` |
| InternVL2.5-8B (6 tiles) | `OpenGVLab/InternVL2_5-8B` | `e9e4c0dc` | 5,480 | `results/review/v2sub_internvl25_8b_tiles6.jsonl` |
| InternVL3.5-8B (new) | `OpenGVLab/InternVL3_5-8B-HF` | `741a7d03` | 5,480 | `results/review/v2sub_internvl35_8b.jsonl` |
| Gemma-4-E4B (new) | `google/gemma-4-E4B-it` | `4ecc2ba6` | 5,480 | `results/review/v2sub_gemma4_e4b.jsonl` |
| Qwen2.5-VL-3B (new) | `Qwen/Qwen2.5-VL-3B-Instruct` | `66285546` | 5,480 | `results/review/v2sub_qwen3b.jsonl` |
| Qwen2.5-VL-72B, 4-bit AWQ (new) | `Qwen/Qwen2.5-VL-72B-Instruct-AWQ` | `c8b87d4b` | 5,480 | `results/review/v2sub_qwen72b_awq.jsonl` |
| LLaVA-OneVision-7B (not in the gap tables) | `llava-hf/llava-onevision-qwen2-7b-ov-hf` | `0d506805` | 5,480 | `results/review/v2sub_llava_ov_7b.jsonl` |

Every row of a result file records `model_id` and the full `model_revision`. The subset is
`benchmark/render_v2/manifest_subset32b.jsonl` (1,096 questions in five formats). On ETT-derived
rows the `answer` field and the model output (`prediction`, `raw_response`) are null and only
the scores are released, as in every result file (see "ETT-derived items").

The new runs use `scripts/eval_local_suite.py` with the flags of the earlier subset runs:

```bash
python scripts/eval_local_suite.py --model internvl35-8b \
    --manifest benchmark/render_v2/manifest_subset32b.jsonl --suite v2_subset \
    --output results/review/v2sub_internvl35_8b.jsonl --gpu 0 --resume
```

with `--model` one of `internvl35-8b`, `gemma4-e4b`, `qwen3b`, `qwen72b-awq`, `llava-ov-7b`.
`internvl35-8b` needs transformers 4.55 or later and `gemma4-e4b` transformers 5.5 or later (the
script checks this); `qwen72b-awq` needs `autoawq`. The processor settings are in
`HF_CHAT_PROCESSOR_KWARGS` in the script and in the `processor_kwargs` field of each row
(InternVL3.5-8B: up to 6 tiles; Gemma-4-E4B: 1,120 visual tokens). The images are regenerated
with `scripts/render_suite.py --suite v2` (needs the rebuilt ETT items).

Tabular and graph gaps of the ten models (best minus worst format, normalised exact match, on
questions answerable in every format outside near-constant templates; object-cluster 95%
interval) are in `scripts/analysis/review_acl_r3_stats.json` under `s1_selection.v2`:

| Model | Tabular gap (pp) [95% CI], n | Graph gap (pp) [95% CI], n |
|---|---|---|
| Qwen2.5-VL-7B | 6.9 [3.3, 10.8], 635 | 5.1 [1.8, 8.4], 508 |
| Qwen2.5-VL-32B | 6.1 [0.6, 11.7], 635 | 13.6 [9.6, 17.5], 508 |
| Qwen3-VL-8B | 24.7 [19.0, 30.3], 635 | 18.5 [15.2, 22.4], 508 |
| InternVL2-4B | 24.3 [15.1, 33.3], 185 | 1.6 [-1.2, 4.1], 508 |
| InternVL2-8B | 11.4 [3.8, 18.7], 185 | 3.5 [-0.3, 7.6], 508 |
| InternVL2.5-8B (6 tiles) | 21.1 [14.0, 28.4], 185 | 6.1 [3.6, 8.6], 508 |
| InternVL3.5-8B | 15.7 [7.8, 24.0], 185 | 8.3 [4.3, 12.4], 508 |
| Gemma-4-E4B | 10.3 [0.5, 20.0], 185 | 14.6 [9.7, 20.2], 508 |
| Qwen2.5-VL-3B | 11.9 [-1.2, 24.5], 185 | 4.3 [1.6, 7.0], 508 |
| Qwen2.5-VL-72B (AWQ) | 10.8 [-0.5, 22.9], 185 | 12.0 [8.0, 15.9], 508 |

These are gaps between two formats picked after looking at the data; the same file holds the
split-half and cross-fitted estimates. `scripts/analysis/v2_multimodel.py` and
`v2_multimodel_normalized.py` give the per-format accuracies and the strict-scored variants for
the same models (they also list the earlier one-tile InternVL2.5-8B run, which is not one of the
ten).

LLaVA-OneVision-7B: the share of responses longer than six words is 19.8% for the table image,
54.0% for the bar chart and 75.2% for the adjacency matrix. On the 185 tabular questions its
best-worst gap is 18.4 points under normalised exact match and 6.5 points when any response that
contains the key counts as correct; on the 508 graph questions the two scores give 4.1 and 4.7
points (`scripts/analysis/llava_sentence_check.json`).

## Twin certificates

`scripts/twins/` tests the audit without using its rules. Solvers recompute the answer from the
data for 57 of the 60 question wordings (3,474 of 3,795 questions). A pair is certified absent
if, for some edit of the data, the new answer is scored wrong against the key, the key is scored
wrong against the new answer, and the two renderings are equal as arrays. A certificate is
one-sided: an uncertified pair is not shown to be present.

- Of all certified pairs, 96.6% (default suite) and 94.1% (expressive suite) carry the rule
  label absent, over 34,080 pairs.
- 360 certified pairs carried an answerable rule label. 102 of them are absent under the strict
  labels; 52 were rule errors, now corrected (next section); 206 depend on a definition (39 at a
  silent truncation limit, 167 below the printed precision or deciding an exact tie) and keep
  their labels.
- `scripts/analysis/twin_certificates_summary.py` → `twin_certificates_summary.json` and
  `twin_behaviour_expressive.py` → `twin_behaviour_expressive.json` aggregate the stored search
  outputs in `scripts/twins/out/`. Both run on the released files (the second needs the rebuilt
  ETT items).
- `scripts/analysis/twin_agreement_current_labels.py` → `twin_agreement_current_labels.json`
  re-tabulates the same certificates against the labels now in force (needs the rebuilt ETT
  items). The rule corrections were
  prompted by the certificates, so this table is not an independent test; the independent test
  is the table before the corrections.
- **Labels in the twin files are pre-correction labels.** All numbers of this test were measured
  before the three rules were corrected and use the non-strict labels; `scripts/twins/out/pairs.jsonl`
  therefore carries the earlier labels in `audit` and `audit_strict`, and the agreement is not
  recomputed with the corrected rules. `scripts/twins/README.md` describes the files; the stored
  outputs are projections without answer keys, witness values or question text.

## Rule corrections

Three rules of `scripts/analysis/answerability.py` were corrected on 2026-12-09. They move 52
(question, format) pairs of the default suite's text view from answerable to absent:

| Rule | Pairs |
|---|---|
| Tabular text view: the queried column is drawn outside the canvas | 41 |
| Graph text view: the listing shows 41 edges, not 43 | 4 |
| Graph text view: an edge list does not show isolated nodes | 7 |

No expressive-suite label changes. `answerability_matrix.md`, `answerability_results.json` and
the result files that depend on the labels were regenerated (`ability_absent.json`,
`audit_misclass.json`, `canonical_results.json`, `h1_bound_results.json`,
`param_sensitivity_results.json`, `plugin_observer_results.json`, `render_sweep.json`,
`residual_robust.json`, `review_acl_r3_stats.json`, `review_acl_r3_tta.json`, `v2_results*.json`,
`v2_analysis*_output.txt`, `v2_multimodel*_results.json`, `cot_audit_results.json`,
`error_taxonomy_results.json`, `template_difficulty_results.json`). Files that record what was run or rated
before the correction are unchanged: the question lists and manifests under `benchmark/render_v2/`,
the human-rating packages, and the twin-certificate outputs named above.

## Audit of two published benchmarks

`scripts/prior_audit/` holds the code and the aggregate results of an audit of the IsoBench graph
tasks and of RobustCQA; `scripts/prior_audit/PROTOCOL.md` summarises the protocol. Hypothesis,
deciding quantity and thresholds were pre-specified, and the audit labels were frozen before
per-item outputs were read. Aggregate accuracies from the benchmarks' own papers and releases
had been seen, and the specification was hashed locally, not deposited with a third party.

The hypothesis is that pairs whose image does not determine the answer account for at least half
of the benchmark's own gap; the deciding quantity is s = 1 - G_present / G_all.

- IsoBench: 368 of 384 graph items are auditable; 76 are labelled absent (17 of 121 for
  connectivity, 54 of 124 for isomorphism, 5 of 123 for maximum flow). Pooled s is 0.06
  [-0.04, 0.17] for gpt-5-nano, 0.20 [0.06, 0.34] for gemini-2.5-flash and 0.13 [0.04, 0.23] for
  gemini-2.5-flash-lite. The hypothesis is rejected for all three.
- RobustCQA: of 9,388 published pairs, 5,344 are labelled present or absent and 9 are certified
  absent. With Qwen2.5-VL-7B run zero-shot on 5,985 image pairs, the annotated minus unannotated
  gap on 234 mapped questions is 26.7 points [22.0, 31.7] and s is 0.00. The hypothesis is
  rejected.

The numbers are in `scripts/analysis/prior_audit_summary.json`. We release no data, images,
per-item predictions or per-item labels of either benchmark, and no code extracted from them;
`scripts/prior_audit/README.md` says how to obtain the sources and re-run the audit.
`prior_audit_summary.py` needs the per-item label files and stops with a message without them.

## Additional analyses

- **Strict scatter-plot label** (`scripts/analysis/scatter_label_sensitivity.py` →
  `scatter_label_sensitivity.json`). Under the strict labels a numeric value lookup on the scatter
  plot is absent, because the value is drawn as a position. With these 168 lookups counted
  answerable, the tabular question set grows from 635 to 803 (from 185 to 353 for the subset
  models), the tabular gaps lie between 21.7 and 45.6 points, and the scatter plot is the worst
  format for all ten models. `scatter_lookup_tolerance.py` → `scatter_lookup_tolerance.json`
  scores the 168 lookups with a 5% relative tolerance: the scatter plot scores 4.2-20.2% under
  exact match and 28.0-73.2% within the tolerance, against 88.1-99.4% for the table image. Both
  scripts need the rebuilt ETT items.
- **Model time of the added runs** (`scripts/analysis/compute_new_runs.py` →
  `compute_new_runs.json`): sums the per-query `latency_s` of the five subset runs and reads the
  RobustCQA run time from its log. The log is not released, so the script stops with a message;
  the JSON holds the values.

- **Precomputation intervention** (`scripts/r4/`, `scripts/analysis/r4_analysis.py` →
  `r4_results.json`, `r4_table.py`). 600 questions are posed as text, as the same text rendered
  into an image, and as the native visualization. Each is posed with the data only (P0), with a
  task-specific intermediate result added (P1), or with an irrelevant quantity of the same length
  added (C). `r4_build.py` builds the items and images, and `r4_run.py` / `r4_launch.sh` run the
  open models. Rebuilding needs the ETT data (`scripts/data/rebuild_ett.py`), because some series
  items are ETT-derived.
- **Panel test and three more models** (`scripts/r5/`, `scripts/analysis/r5_analysis.py` →
  `r5_results.json`, `r5_tables.py`). This extends the precomputation experiment with two parts.
  Hybrid conditions keep the data image but move the intermediate into the prompt, and a
  read-out question asks for one printed panel entry. The experiment also runs on
  Qwen2.5-VL-32B, InternVL2-8B and LLaVA-OneVision-Qwen2-7B (`llava_ov.py` wraps the last one).
- **Scale within Qwen2.5-VL** (`scripts/r6/`, `scripts/analysis/r6_analysis.py` → `r6_results.json`).
  This runs the precomputation experiment and the panel test on Qwen2.5-VL-3B and on
  Qwen2.5-VL-72B with 4-bit AWQ weights. Every condition is complete for both models
  (`partA_complete` and `partB_complete` in `r6_results.json`).
  `compute_r456.py` → `compute_r456.json` sums the logged per-query model time of these runs.
- **Scale of measurement** (`scripts/analysis/scale_robustness.py` → `scale_robustness.json`).
  Recomputes the precomputation interaction per cell on the log-odds scale and as the change in
  retention (the share of text-correct questions that the image channel also answers), with
  object-cluster bootstrap intervals.
  `null_model.py` → `null_model.json` compares each cell's interaction with the interaction a
  reader with fixed per-level reading rates would show, `(r0 - w0 - 1) * (A1 - A0)`.
- Pooled precomputation analysis: `scripts/analysis/r4_pooled.py` → `r4_pooled.json` gives the
  interaction pooled over the 36 cells with an object-cluster interval, the per-channel control
  contrast (C - P0, image minus text), the interaction net of the control, and Holm-adjusted
  per-cell tests.
- **ChartQA line charts** (`scripts/r7/`, `scripts/analysis/r7_analysis.py` → `r7_results.json`).
  This uses the human-written ChartQA test questions about line charts whose source table parses.
  Each table is re-rendered with the expressive time-series renderers. ChartQA is GPL-3.0, so only
  the scripts and aggregate results are released; `r7_build.py` rebuilds the items from a local
  ChartQA copy.
- **Plug-in observer on truncated tables** (`scripts/analysis/plugin_observer.py`). Applies each
  template's answer function to the rows a truncated table image shows.
- **Object-disjoint, three-seed LoRA** (`scripts/mitigation/build_object_split.py`,
  `run_r3_gpu.sh`, `objsplit_analysis.py` → `objsplit_results.json`, per-run records in
  `r3_objsplit/`). Predictions on ETT-derived questions are withheld in the released records.
- **Selection-corrected gaps, gap decomposition, sensitivity, ties, latency**
  (`scripts/analysis/review_acl_r3_stats.py`, `review_acl_r3_tta.py`).
