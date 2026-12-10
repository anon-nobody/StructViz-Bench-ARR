---
language:
- en
license: cc-by-4.0
task_categories:
- visual-question-answering
- question-answering
tags:
- multimodal
- reasoning
- structured-data
- visualization
- benchmark
size_categories:
- 10K<n<100K
---

# Dataset Card for StructViz-Bench

## Dataset Summary

StructViz-Bench is a comprehensive benchmark for evaluating Multimodal Large Language Model (MLLM) reasoning over visualized structured data. It systematically measures **visualization sensitivity**—the degree to which a model's reasoning performance changes when the same underlying data is presented in different visual formats. The benchmark covers three primary modalities: tabular, time-series, and graph data, across 14 distinct visualization types.

## Supported Tasks

- **Visual Question Answering (VQA):** Answering questions based on visualized structured data.
- **Multimodal Reasoning:** Evaluating the model's ability to perform multi-hop and counterfactual reasoning over visual inputs.
- **Visualization Robustness Evaluation:** Measuring the consistency of model performance across different visual representations of the same data.

## Languages

The dataset is in English.

## Dataset Structure

### Data Instances

The benchmark consists of 3,795 base items, which are expanded into 18,315 rendered instances per model evaluation (depending on the number of visualization variants per item).

### Data Fields

- `question_id`: Unique identifier for the question.
- `question`: The natural language question.
- `answer`: The ground truth answer.
- `modality`: The data modality (tabular, timeseries, or graph).
- `source`: The source of the data (synthetic or real-world).
- `viz_type`: The specific visualization type used for the instance.
- `difficulty`: The reasoning depth (1-hop, 2-hop, 3-hop, or counterfactual).
- `task_type`: The type of reasoning task (e.g., extraction, comparison, trend).
- `image_path`: Path to the rendered visualization image.

### Data Splits

StructViz-Bench is an evaluation-only benchmark. It does not provide training or validation splits.

## Dataset Creation

### Curation Rationale

Existing benchmarks often focus on a single data type or a fixed visualization style. StructViz-Bench was created to address the gap in understanding how visualization choices impact MLLM reasoning consistency.

### Source Data

- **Synthetic:** Programmatically generated data from parameterized templates to ensure controlled complexity.
- **Real-world:**
    - Tabular: Derived from SciTabAlign+.
    - Time Series: 840 items derived from ETT (Electricity Transformer Temperature) datasets, released as a rebuild script (see "ETT-derived items" below); plus 30 NetworkX degree-sequence time-series items (Karate Club, Les Misérables, Florentine Families; `data_id` `nx_*_degree`), which carry the label `source` `ett` in the released file and are not ETT data.
    - Graph: 4 real-world social network datasets from NetworkX (Karate Club, Les Miserables, Florentine Families, Davis Southern Women) plus 12 topology-template graphs generated from standard models (Watts-Strogatz, Barabasi-Albert, Caveman, Random Geometric). Each graph carries a `source_category` field (`real_world` or `topology_template`) to distinguish provenance.

### ETT-derived items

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

### Annotations

Annotations (questions and answers) are automated using quality-validated templates and programmatic solvers to ensure accuracy and scalability.

### Answerability labels and model outputs

The dataset files hold questions, data and answers only. The answerability labels used in the
paper (whether a rendering encodes the queried answer) are not stored in the dataset files; they
are computed by rule in `scripts/analysis/answerability.py`, and the per-format counts are in
`scripts/analysis/answerability_matrix.md` and `answerability_results.json`.

- Three rules were corrected on 2026-12-09. They move 52 (question, format) pairs of the default
  suite's text view from answerable to absent: 41 tabular pairs whose queried column is drawn
  outside the canvas, 4 graph pairs (the listing shows 41 edges, not 43) and 7 graph pairs (an
  edge list does not show isolated nodes). No expressive-suite label changes. The label files
  above and the analysis outputs that depend on them were regenerated.
- The corrections came from a twin-certificate test (`scripts/twins/`). Its stored per-pair file
  `scripts/twins/out/pairs.jsonl` carries the labels in force before the corrections, because the
  test was run and is reported with those labels.
- Model outputs on the expressive (corrected) rendering suite are released for ten models, plus
  LLaVA-OneVision-7B, which the paper keeps out of its gap tables (`results/v2/`,
  `results/review/v2_*.jsonl`, `results/review/v2sub_*.jsonl`; the README lists model ids and
  revisions). On ETT-derived rows the answer and the model output are null and only scores are
  released (see "ETT-derived items").
- An audit of two published benchmarks (IsoBench graph tasks, RobustCQA) is released as code and
  aggregate results only (`scripts/prior_audit/`); no data, images, predictions or per-item labels
  of those benchmarks are part of this dataset.

## Considerations for Using the Data

### Intended Use

- Benchmarking the multimodal reasoning capabilities of MLLMs.
- Researching visualization sensitivity and robustness in vision-language models.

### Limitations

- **Not intended for training:** This is an evaluation benchmark; using it for training may lead to overfitting on the specific templates and visualization styles.
- **Synthetic Bias:** While it includes real-world data, the synthetic generation component may not capture the full complexity and noise of all real-world visualization scenarios.

## Citation

```bibtex
@misc{structvizbench2026,
  title={StructViz-Bench: A Controlled Study of Visualization-Format Dependence in Multimodal LLM Reasoning over Structured Data},
  author={Anonymous},
  note={Under review},
  year={2026}
}
```
