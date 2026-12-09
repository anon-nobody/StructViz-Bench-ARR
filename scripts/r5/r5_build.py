"""Build the R5 Part A conditions from the R4 items/conditions (no new images are rendered).

    ./.venv/bin/python scripts/r5/r5_build.py

Writes results/r5/conditions_a.jsonl (one row per query, with the exact user turn, image path,
system-prompt kind and, for probes, the expected value) and results/r5/build_log.json (counts,
probe skips with reasons; no data values).
"""

from __future__ import annotations

import json
from collections import Counter

import r5_common as c5

rc = c5.rc


def main() -> None:
    items = {it["question_id"]: it for it in rc.read_jsonl(rc.ITEMS_PATH)}
    r4c = {c["key"]: c for c in rc.read_jsonl(rc.CONDITIONS_PATH)}
    rows: list[dict] = []
    skipped: list[dict] = []
    for qid in sorted(items, key=rc.qhash):
        it = items[qid]
        base = {"question_id": qid, "modality": it["modality"], "task": it["task"]}
        for ch in c5.PTEXT_CHANNELS:
            img_ch = ch.split("+")[0]
            p0_img = r4c[rc.cond_key(qid, img_ch, "P0")]["image_path"]
            for lv in c5.PTEXT_LEVELS:
                ann = it["levels"][lv]["annotation"]
                rows.append({**base, "key": rc.cond_key(qid, ch, lv), "channel": ch, "level": lv,
                             "user_text": c5.ptext_message(ann, it["question"]),
                             "image_path": p0_img, "system": "img",
                             "expected": str(it["answer"])})
        lv1 = it["levels"]["P1"]
        k, v = c5.probe_target(lv1["annotation"], lv1["header"])
        if k is None:
            skipped.append({"question_id": qid, "modality": it["modality"], "task": it["task"],
                            "reason": v})
            continue
        pq = c5.PROBE_QUESTION.format(key=k)
        for ch in c5.PROBE_CHANNELS:
            src = ch.split("_")[1]
            if src == "text":
                user, img, sp = rc.text_message(lv1["text"], pq), None, "txt"
            else:
                user, img, sp = pq, r4c[rc.cond_key(qid, src, "P1")]["image_path"], "img"
            rows.append({**base, "key": rc.cond_key(qid, ch, "P1"), "channel": ch, "level": "P1",
                         "user_text": user, "image_path": img, "system": sp,
                         "probe_task": c5.PROBE_TASK, "expected": v})
    keys = [r["key"] for r in rows]
    assert len(keys) == len(set(keys))
    for r in rows:
        if r["image_path"] is not None:
            assert (rc.PROJECT_ROOT / r["image_path"]).exists(), r["image_path"]
    c5.OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(c5.COND_A_PATH, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log = {"n_items": len(items), "n_conditions": len(rows),
           "by_channel": dict(Counter(r["channel"] for r in rows)),
           "probe_items": len(items) - len(skipped), "probe_skipped": len(skipped),
           "probe_skipped_by_modality_task": dict(Counter(
               f"{s['modality']}/{s['task']}" for s in skipped)),
           "probe_skip_reasons": dict(Counter(s["reason"].split(" occurs")[0][:3] == "key" and
                                              "key not unique" or s["reason"] for s in skipped)),
           "probe_skipped_qids": [s["question_id"] for s in skipped]}
    with open(c5.BUILD_LOG, "w") as f:
        json.dump(log, f, indent=1)
    print(json.dumps({k: v for k, v in log.items() if k != "probe_skipped_qids"}, indent=1))


if __name__ == "__main__":
    main()
