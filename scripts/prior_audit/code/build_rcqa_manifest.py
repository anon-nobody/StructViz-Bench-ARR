"""Build the RobustCQA zero-shot manifest (protocol: 7dv + 14 sampled perturbations per
question, seed 0).

    python -I scripts/prior_audit/code/build_rcqa_manifest.py
"""
from __future__ import annotations

import glob
import json
import os
import random

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(HERE, "data", "robustcqa", "repo")
OUT = os.path.join(HERE, "work", "rcqa_manifest.jsonl")
N_OTHER = 14
ANCHOR = "7dv"


def load_pairs() -> list[dict]:
    seen, rows = set(), []
    for f in sorted(glob.glob(os.path.join(REPO, "perturb_jsons", "*", "*.json"))):
        split, family = f.split(os.sep)[-2], os.path.basename(f)[:-5]
        for r in json.load(open(f)):
            key = (split, r["imgname"], r["query"], r["perturbation"])
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "split": split, "family": family, "imgname": r["imgname"], "query": r["query"],
                "label": str(r["label"]), "q_set": r["q_set"], "pert": r["perturbation"],
            })
    return rows


def main() -> None:
    rows = load_pairs()
    qids: dict[tuple, int] = {}
    for r in rows:
        k = (r["split"], r["imgname"], r["query"])
        qids.setdefault(k, len(qids))
        r["qid"] = qids[k]
        r["pair_id"] = f"q{r['qid']:03d}_{r['pert']}"
        r["image"] = os.path.join("final_data", r["split"], "plots", r["pert"], r["imgname"] + ".png")
    by_q: dict[int, list[dict]] = {}
    for r in rows:
        by_q.setdefault(r["qid"], []).append(r)
    rng = random.Random(0)
    out = []
    for qid in sorted(by_q):
        items = sorted(by_q[qid], key=lambda r: r["pert"])
        anchor = [r for r in items if r["pert"] == ANCHOR]
        others = [r for r in items if r["pert"] != ANCHOR]
        pick = rng.sample(others, min(N_OTHER, len(others)))
        out.extend(anchor + sorted(pick, key=lambda r: r["pert"]))
        q = items[0]
        out.append({**{k: q[k] for k in ("split", "imgname", "query", "label", "q_set", "qid")},
                    "family": "no_image", "pert": "no_image", "pair_id": f"q{qid:03d}_noimg",
                    "image": None})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    with open(os.path.join(HERE, "work", "rcqa_all_pairs.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    n_img = sum(r["image"] is not None for r in out)
    print(f"all published pairs {len(rows)}; questions {len(by_q)}; manifest image pairs {n_img}; "
          f"no-image {len(out) - n_img}; anchors {sum(r['pert'] == ANCHOR for r in out)}")


if __name__ == "__main__":
    main()
