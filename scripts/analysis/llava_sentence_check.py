#!/usr/bin/env python3
"""LLaVA-OneVision-7B on the expressive subset: why it is kept out of the gap tables.

    python scripts/analysis/llava_sentence_check.py

The model often answers in a sentence, at a rate that depends on the format, so its exact-match
gap partly measures answer style. Stdlib only, no inference. Reports, per format:
  sentence_rate  share of responses longer than 6 whitespace tokens (raw_response), all subset
                 questions of the modality;
  em             normalised exact match (scoring.canonical_em via canonical_rescore.canon_raw);
  contain        1 if em == 1 or the normalised key occurs in the normalised response as a whole
                 token sequence (so a correct value inside a sentence counts);
on the questions answerable in every format outside near-constant templates (the gap set of
Table v2: review_acl_r3_stats.v2_samples + v2_analysis.complete), with the best-minus-worst gap
under each score. Writes scripts/analysis/llava_sentence_check.json.
"""
from __future__ import annotations

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import canonical_rescore as cr  # noqa: E402
import review_acl_r3_stats as st  # noqa: E402
import review_common as rc  # noqa: E402
import v2_analysis as v2a  # noqa: E402

FILE = "results/review/v2sub_llava_ov_7b.jsonl"
OUT = os.path.join(HERE, "llava_sentence_check.json")
MAX_TOKENS_SHORT = 6


def norm_tokens(s):
    return re.sub(r"[^0-9a-z.\-_ ]+", " ", str(s).lower()).split()


def contains(key, resp):
    k, r = norm_tokens(key), norm_tokens(resp)
    r = [t.rstrip(".") for t in r]
    k = [t.rstrip(".") for t in k]
    return bool(k) and any(r[i:i + len(k)] == k for i in range(len(r) - len(k) + 1))


def require_ett():
    """Stop with a clear message on a release tree whose ETT-derived items are still redacted."""
    with open(os.path.join(ROOT, "benchmark", "realworld_test.jsonl"), encoding="utf-8") as fh:
        if '"ett_redacted": true' in fh.read():
            raise SystemExit("ETT items are redacted; run scripts/data/rebuild_ett.py --restore . "
                             "first (e.g. python scripts/data/rebuild_ett.py --download --restore .)")


def main():
    require_ett()
    meta = rc.load_bench()
    nc = rc.near_constant()
    cat2s = rc.v2_cats(meta, strict=True)
    rows, dd = v2a.dedupe(v2a.read_jsonl(os.path.join(ROOT, FILE)))
    assert dd["keys_error_only"] == 0, dd
    em, cont, long_ = {}, {}, {}
    for (q, f), r in rows.items():
        if r.get("model_output_redacted"):  # release tree: ETT series rows, not used below
            assert meta[q]["modality"] == "timeseries", (q, f)
            continue
        raw = r.get("raw_response")
        assert raw not in (None, "None"), (q, f)  # never default a missing response
        e = float(cr.canon_raw(r))
        em.setdefault(q, {})[f] = e
        cont.setdefault(q, {})[f] = 1.0 if e == 1 or contains(r["answer"], raw) else 0.0
        long_.setdefault(q, {})[f] = float(len(str(raw).split()) > MAX_TOKENS_SHORT)
    smp = st.v2_samples(em, meta, nc, cat2s)
    res = {"file": FILE, "n_rows": len(rows), "dedupe": dd,
           "sentence_rule": f"more than {MAX_TOKENS_SHORT} whitespace tokens", "modalities": {}}
    for md in ("tabular", "graph"):
        fm = rc.FORMATS[md]
        allq = [q for q in em if meta[q]["modality"] == md and all(f in em[q] for f in fm)]
        qs = v2a.complete(em, smp[md]["answerable"], fm)
        rec = {"n_q_all": len(allq), "n_q_gap_set": len(qs), "per_format": {}}
        for f in fm:
            rec["per_format"][f] = {
                "sentence_rate": 100 * sum(long_[q][f] for q in allq) / len(allq),
                "em": 100 * sum(em[q][f] for q in qs) / len(qs),
                "contain": 100 * sum(cont[q][f] for q in qs) / len(qs)}
        for k in ("em", "contain"):
            v = {f: rec["per_format"][f][k] for f in fm}
            b, w = max(v, key=v.get), min(v, key=v.get)
            rec[f"gap_{k}"] = {"est": v[b] - v[w], "best": b, "worst": w}
        res["modalities"][md] = rec
        print(md, f"n={len(qs)} (sentence rate on {len(allq)})")
        for f in fm:
            p = rec["per_format"][f]
            print(f"  {f:18s} sentence {p['sentence_rate']:5.1f}  em {p['em']:5.1f}  "
                  f"contain {p['contain']:5.1f}")
        print(f"  gap em {rec['gap_em']['est']:.1f} ({rec['gap_em']['best']}/"
              f"{rec['gap_em']['worst']})  gap contain {rec['gap_contain']['est']:.1f} "
              f"({rec['gap_contain']['best']}/{rec['gap_contain']['worst']})")
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
