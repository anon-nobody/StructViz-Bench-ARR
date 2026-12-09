#!/usr/bin/env python3
"""Write the release copies of the stored twin-certificate outputs.

    python scripts/twins/export_release.py <destination directory>

The search outputs in scripts/twins/out/ hold, per pair, the answer key, the witness edit with
its old and new values, and question text; for series built from ETT these are ETT-derived
values, which the ETT licence (CC BY-ND 4.0) does not allow us to redistribute. The release
therefore carries projections that keep everything the aggregate scripts
(scripts/analysis/twin_certificates_summary.py, twin_behaviour_expressive.py) read and nothing
else per item:

  pairs.jsonl          per pair: ids, suite, format, task, audit labels, certificate flags, edit
                       counts, certifying edit families; of the witness only its edit family.
                       Dropped: key, template, margin, and the rest of the witness.
  twin_results.json    without the two per-item example lists.
  report_extras.json   counterexample rows reduced to question id, suite, format and label.
  the other JSON files are aggregates and are copied unchanged, except that a free-text
  "definition" field (a copy of the generating script's docstring) is replaced by a pointer to
  that script.

Stdlib only. The aggregate scripts give the same output on the full and on the projected files.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
PAIR_FIELDS = (
    "question_id", "data_id", "modality", "task", "format", "suite", "audit", "audit_strict",
    "near_constant", "in_sample", "certified_absent", "certified_via", "certified_single",
    "certified_subprec_only", "families_certifying", "n_edits_tried", "n_compositions_tried",
    "n_invariant_edits", "n_answer_changing_edits", "n_answer_none_edits",
)
DROP = {"twin_results.json": ("VD_certified_examples", "A_not_certified_examples")}
EXAMPLE_FIELDS = ("question_id", "suite", "format", "audit")
DEFINED_BY = {"behaviour.json": "behaviour.py", "report_extras.json": "report_extras.py",
              "scorer_check.json": "scorer_check.py"}
COPY = ("twin_results.json", "report_extras.json", "behaviour.json", "determinism.json",
        "scorer_check.json", "margin_uncertified.json", "clipped_column_accuracy.json",
        "graph_absent_uncertified.json")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    dest = sys.argv[1]
    os.makedirs(dest, exist_ok=True)
    n = 0
    with open(os.path.join(OUT, "pairs.jsonl")) as src, \
            open(os.path.join(dest, "pairs.jsonl"), "w") as out:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            slim = {k: row[k] for k in PAIR_FIELDS}
            wit = row.get("witness")
            slim["witness"] = {"family": wit["family"]} if wit else None
            out.write(json.dumps(slim) + "\n")
            n += 1
    print(f"pairs.jsonl: {n} rows, {len(PAIR_FIELDS) + 1} fields each")
    for name in COPY:
        obj = json.load(open(os.path.join(OUT, name)))
        for key in DROP.get(name, ()):
            obj.pop(key)
        if name == "report_extras.json":
            obj["renderer_fact_counterexamples"] = {
                k: [{f: row[f] for f in EXAMPLE_FIELDS} for row in rows]
                for k, rows in obj["renderer_fact_counterexamples"].items()}
        if name in DEFINED_BY:
            obj["definition"] = f"see scripts/twins/{DEFINED_BY[name]}"
        with open(os.path.join(dest, name), "w") as fh:
            json.dump(obj, fh, indent=1)
        print(f"{name}: written" + (f" (dropped {', '.join(DROP[name])})" if name in DROP else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
