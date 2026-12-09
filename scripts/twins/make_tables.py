#!/usr/bin/env python3
"""Markdown tables from out/twin_results.json and out/pairs.jsonl.

    python scripts/twins/make_tables.py > scripts/twins/out/tables.md
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
CATS = ["V", "D", "A", "C"]


def cell(d, c):
    if c not in d or not d[c]["n"]:
        return "-"
    x = d[c]
    return f"{x['cert']}/{x['n']} ({x['pct']:.0f}%)"


def main():
    res = json.load(open(os.path.join(OUT, "twin_results.json")))
    rows = [json.loads(line) for line in open(os.path.join(OUT, "pairs.jsonl"))]
    print(f"pairs assembled: {res['n_pairs_assembled']}; render jobs missing: "
          f"{res['render_jobs_missing']}; sample pairs {res['n_sample_pairs_assembled']}/"
          f"{res['n_sample_pairs_planned']}\n")

    print("## (a) solver coverage\n")
    print("| modality | templates | included | questions | covered |\n|---|---|---|---|---|")
    for m, c in res["solver_coverage"].items():
        print(f"| {m} | {c['templates']} | {c['templates_included']} | {c['questions']} | "
              f"{c['questions_included']} ({100 * c['questions_included'] / c['questions']:.1f}%) |")
    print()
    for k, v in res["solver_excluded"].items():
        print(f"- excluded `{k}`: {v}")
    print()

    for name in ("all", "sample"):
        for key in ("", "strict_"):
            print(f"## (b) certified / n by audit class ({name}, {'strict' if key else 'non-strict'}"
                  " labels)\n")
            print("| suite | modality | format | V | D | A | C |\n|---|---|---|---|---|---|---|")
            for k, d in res[f"confusion_{key}{name}"].items():
                s, m, f = k.split("|")
                print(f"| {s} | {m} | {f} | " + " | ".join(cell(d, c) for c in CATS) + " |")
            print()
            print("| suite | modality | V | D | A | C |\n|---|---|---|---|---|---|")
            agg = defaultdict(dict)
            for k, v in res[f"by_class_{key}{name}"].items():
                s, m, c = k.split("|")
                agg[(s, m)][c] = v
            for (s, m), d in sorted(agg.items()):
                print(f"| {s} | {m} | " + " | ".join(cell(d, c) for c in CATS) + " |")
            print()

    print("## certified via\n")
    for k, v in sorted(res["certified_via"].items()):
        print(f"- {k}: {v}")
    print("\n## certifying edit families (single edits; pairs with >=1 such family)\n")
    for k, v in res["certifying_families"].items():
        print(f"- {k}: " + ", ".join(f"{f} {n}" for f, n in sorted(v.items(), key=lambda x: -x[1])))
    print("\n## certified ONLY by the supplementary global families (added post hoc)\n")
    for k, v in sorted(res["certified_only_by_global_families"].items()):
        print(f"- {k}: {v}")
    print("\n## sub-precision-only certificates (x(1+1e-6); not counted above)\n")
    for k, v in sorted(res["subprec_only"].items()):
        print(f"- {k}: {v}")

    print("\n## V/D pairs certified, by template\n")
    print("| suite | format | audit | template | n |\n|---|---|---|---|---|")
    for k, v in sorted(res["VD_certified_count_by_template"].items(), key=lambda x: -x[1]):
        s, f, a, t = k.split("|", 3)
        print(f"| {s} | {f} | {a} | {t} | {v} |")

    print("\n## A pairs not certified: reason by template\n")
    print("| suite | format | template | no answer-changing edit | all visible |\n|---|---|---|---|---|")
    for k, v in res["A_not_certified"].items():
        s, m, f, t = k.split("|", 3)
        print(f"| {s} | {f} | {t} | {v.get('no answer-changing edit', 0)} | "
              f"{v.get('answer-changing edits all visible', 0)} |")

    print("\n## (c) visibility margin (min #pixels changed at 448 px over answer-changing edits; "
          "uncertified pairs only have margin > 0)\n")
    print("| suite | modality | format | class | n | p10 | p25 | p50 | p75 | p90 | "
          "median maxdiff448 |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for k, d in res["margin_quantiles"].items():
        s, m, f, c = k.split("|")
        x = d["ndiff448"]
        y = d["maxdiff448"]
        print(f"| {s} | {m} | {f} | {c} | {x['n']} | {x['p10']:.0f} | {x['p25']:.0f} | "
              f"{x['p50']:.0f} | {x['p75']:.0f} | {x['p90']:.0f} | {y['p50']:.0f} |")
    print("\n| suite | modality | format | AUROC(V+D > A) | AUROC(V > D) | n VD | n A |\n"
          "|---|---|---|---|---|---|---|")
    for k, v in res["margin_separation"].items():
        s, m, f = k.split("|")
        a1 = "-" if v["auroc_VD_gt_A_ndiff448"] is None else f"{v['auroc_VD_gt_A_ndiff448']:.2f}"
        a2 = "-" if v["auroc_V_gt_D_ndiff448"] is None else f"{v['auroc_V_gt_D_ndiff448']:.2f}"
        print(f"| {s} | {m} | {f} | {a1} | {a2} | {v['n_VD']} | {v['n_A']} |")

    print("\n## relaxed certificate: some answer-changing edit is identical after 448-px "
          "downscaling\n")
    print("| suite | modality | class | n | strict % | relaxed@448 % |\n|---|---|---|---|---|---|")
    for k, v in res["relaxed_448_certificate"].items():
        s, m, c = k.split("|")
        print(f"| {s} | {m} | {c} | {v['n']} | {v['strict_pct']:.1f} | {v['relaxed448_pct']:.1f} |")

    print("\n## (d) runtime\n")
    rt = res["runtime"]
    print(f"render CPU seconds total {rt['render_cpu_seconds_total']:.0f}; pairs "
          f"{rt['pairs_assembled']}; CPU s/pair {rt['cpu_seconds_per_pair']:.2f}")
    for k, v in sorted(rt["render_cpu_seconds_by_job_type"].items()):
        print(f"- {k}: {v:.0f} s")

    print("\n## no answer-changing single edit (questions; counted once)\n")
    for k, v in sorted(res["no_answer_changing_edit"].items(), key=lambda x: -x[1]):
        print(f"- {k}: {v}")

    nc = Counter((r["suite"], r["near_constant"], r["certified_absent"]) for r in rows)
    print("\n## near-constant tasks\n")
    for k, v in sorted(nc.items()):
        print(f"- suite={k[0]} near_constant={k[1]} certified={k[2]}: {v}")


if __name__ == "__main__":
    main()
