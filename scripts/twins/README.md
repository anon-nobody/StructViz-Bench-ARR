# Twin-certificate search

Code and stored outputs behind the appendix "Twin certificates". A (question, format) pair is
certified absent when some edit of the data changes the answer under the benchmark scorer (the new
answer is scored wrong against the key and the key is scored wrong against the new answer) and
leaves the rendering identical as an array. A certificate is one-sided: certified implies absent;
an uncertified pair is not shown to be present.

## Files

| File | Role |
|---|---|
| `twin_core.py` | shared helpers: loads the benchmark, renders through the benchmark's own `RenderPipeline` |
| `solvers.py`, `validate_solvers.py` | recompute an answer from (edited) data; per-template reproduction rate on the original data |
| `edits.py`, `global_edits.py` | single-edit families; whole-series and whole-column families |
| `run_twins.py` | the search (phases `prep`, `answers`, `render`, `compose`, `pairs`); resumable and deterministic |
| `analyze.py` | assembles `out/pairs.jsonl` and `out/twin_results.json` |
| `report_extras.py`, `behaviour.py`, `scorer_check.py`, `check_determinism.py`, `make_tables.py` | follow-up checks and tables |
| `export_release.py` | writes the release copies of the stored outputs (see below) |

`scripts/analysis/twin_certificates_summary.py` and `twin_behaviour_expressive.py` aggregate the
stored outputs into the numbers of the appendix.

## Stored outputs (`out/`)

The files in `out/` are the outputs of the run reported in the paper, written by
`export_release.py`. They are projections: the full search outputs hold, per pair, the answer key,
the witness edit with its old and new values, and question text, which for ETT-derived series are
ETT-derived values (CC BY-ND 4.0, not redistributable).

- `pairs.jsonl`: one row per pair (34,080 rows) with ids, suite, format, task, audit labels,
  certificate flags, edit counts and certifying edit families; of the witness only its edit family.
  No answer key, no question text, no data values, no pixel margins.
- `twin_results.json`: aggregates of `analyze.py`, without its two per-item example lists.
- `report_extras.json`: aggregates of `report_extras.py`; counterexample rows reduced to question
  id, suite, format and label.
- `behaviour.json`, `scorer_check.json`, `determinism.json`, `margin_uncertified.json`: aggregates
  (`determinism.json` lists data ids and booleans per checked rendering).
- `clipped_column_accuracy.json`, `graph_absent_uncertified.json`: two one-off aggregate checks made
  together with the rule corrections (accuracy on the clipped-column pairs; uncertified absent
  graph pairs against task-level and template-level priors). The scripts that wrote them compare
  two snapshots of the analysis tree (before and after the corrections) and are not included.

**The audit labels in `pairs.jsonl` (`audit`, `audit_strict`) are the labels in force before the
three rule corrections** (see the README, "Rule corrections"). The appendix reports agreement with
those labels on purpose and does not recompute it with the corrected rules. For the current labels
use `scripts/analysis/answerability.py`.

## Running

The two aggregate scripts run on the stored outputs:

```bash
python scripts/analysis/twin_behaviour_expressive.py   # needs the rebuilt ETT items
python scripts/analysis/twin_certificates_summary.py
```

`twin_behaviour_expressive.py` rescores model outputs against the answer keys, so it needs the ETT
items rebuilt first (`python scripts/data/rebuild_ett.py --download --restore .`).

`behaviour.py`, `report_extras.py`, `make_tables.py` and `scorer_check.py` read the full
`pairs.jsonl` written by `analyze.py` (with keys and witnesses), not the released projection, so
they run only after the search has been re-run.

Re-running the search itself (`run_twins.py --phase all --procs 32`, then `global_edits.py`,
`analyze.py`, `scorer_check.py`, `report_extras.py`, `behaviour.py`) also needs the rebuilt ETT
items and took about 63 CPU-hours. It overwrites `out/` with the full, unprojected outputs; do not
redistribute those for ETT-derived items.
