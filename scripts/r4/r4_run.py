"""R4 runner: one local model over every (question, channel, level) condition. Resumable.

    PYTHONPATH=.tf_new (qwen3vl8b only) ./.venv/bin/python scripts/r4/r4_run.py \
        --model qwen --gpu 0 --output results/r4/raw/qwen.jsonl --log logs/r4_qwen.log

Model construction, prompting, greedy decoding and answer parsing are imported unchanged from
scripts/eval_local_suite.py (not modified): Qwen2.5-VL-7B / Qwen3-VL-8B via build_model (+ the
Qwen2.5 vision-mask patch with vision_attn_chunk=1024, the runner's default), InternVL2.5-8B
4-bit NF4 with official dynamic tiling (6 tiles + thumbnail, internvl_tiled_answer).
Channel ``text``: no image, user turn = data+annotation text + "\\n\\nQuestion: ...", system
prompt with the image phrase removed (no_image_system_prompt, as --raw-text); InternVL uses its
pure-text chat branch (internvl_text_only). Channels ``textimg``/``native``: image + question,
default system prompt. Rows whose prediction is "[ERROR]" are retried on the next run.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r4_common as rc  # noqa: E402

MODEL_KEYS = ("qwen", "qwen3vl8b", "internvl")
INTERNVL_TILES = 6


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, choices=MODEL_KEYS)
    p.add_argument("--gpu", type=str, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--log", type=Path, default=None)
    p.add_argument("--shard", type=str, default="0/1", help="i/n over question ids")
    p.add_argument("--dry-items", type=int, default=None,
                   help="Only the first N questions (hash order, modalities interleaved).")
    p.add_argument("--also-done", type=Path, nargs="*", default=[],
                   help="Extra result files whose answered keys are skipped (read only).")
    p.add_argument("--reverse", action="store_true",
                   help="Process pending conditions in reverse order (second worker).")
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--checkpoint-every", type=int, default=25)
    return p.parse_args()


_LOG: Any = None


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOG is not None:
        _LOG.write(line + "\n")
        _LOG.flush()


def load_done(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with open(path, encoding="utf-8") as f:
        for ln in f:
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if r.get("prediction") != "[ERROR]":
                done.add(r["key"])
    return done


def pick_qids(items: list[dict[str, Any]], args: argparse.Namespace) -> list[str]:
    order = sorted(items, key=lambda it: rc.qhash(it["question_id"]))
    if args.dry_items is not None:
        by: dict[str, list[str]] = {}
        for it in order:
            by.setdefault(it["modality"], []).append(it["question_id"])
        mods = sorted(by)
        out: list[str] = []
        k = 0
        while len(out) < args.dry_items and any(by.values()):
            m = mods[k % len(mods)]
            if by[m]:
                out.append(by[m].pop(0))
            k += 1
        return out
    i, n = (int(x) for x in args.shard.split("/"))
    return [it["question_id"] for it in order if int(rc.qhash(it["question_id"]), 16) % n == i]


def main() -> None:  # noqa: C901, PLR0912, PLR0915
    global _LOG
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    root = rc.PROJECT_ROOT
    args.output = args.output if args.output.is_absolute() else root / args.output
    if args.log is not None:
        args.log = args.log if args.log.is_absolute() else root / args.log
        args.log.parent.mkdir(parents=True, exist_ok=True)
        _LOG = open(args.log, "a", encoding="utf-8")  # noqa: SIM115
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "scripts"))
    import eval_local_suite as els  # unchanged; heavy imports happen inside its functions
    from PIL import Image

    from src.evaluation.metrics import compute_metrics

    items = {it["question_id"]: it for it in rc.read_jsonl(rc.ITEMS_PATH)}
    conds = rc.read_jsonl(rc.CONDITIONS_PATH)
    qids = pick_qids(list(items.values()), args)
    qpos = {q: k for k, q in enumerate(qids)}
    work = [c for c in conds if c["question_id"] in qpos]
    work.sort(key=lambda c: (qpos[c["question_id"]], rc.CHANNELS.index(c["channel"]),
                             rc.LEVELS.index(c["level"])))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.output)
    for extra in args.also_done:
        done |= load_done(extra if extra.is_absolute() else root / extra)
    pending = [c for c in work if c["key"] not in done]
    if args.reverse:
        pending.reverse()
    log(f"model={args.model} questions={len(qids)} conditions={len(work)} done={len(work) - len(pending)} "
        f"pending={len(pending)} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    if not pending:
        log("Nothing to do.")
        return

    model_id = els.MODEL_IDS[args.model]
    revision = els.PINNED_REVISIONS.get(args.model) or els.hf_revision(model_id)
    if args.model in els.QWEN25_KEYS:
        log(f"Qwen vision-mask patch applied: {els.patch_qwen_vision_mask(query_chunk=1024)}")
    t0 = time.time()
    model = els.build_model(args.model, "nf4")
    if hasattr(model, "_load") and getattr(model, "_model", None) is None:
        model._load()  # noqa: SLF001
    log(f"model loaded in {time.time() - t0:.1f}s revision={revision}")
    is_internvl = args.model in els.INTERNVL_KEYS
    sp_img = model.system_prompt
    sp_txt = els.no_image_system_prompt(sp_img)
    tokenizer = (getattr(model, "_tokenizer", None) if is_internvl
                 else getattr(getattr(model, "_processor", None), "tokenizer", None))
    tf_version = None
    if args.model == "qwen3vl8b":
        import transformers

        tf_version = transformers.__version__
    import torch

    shutdown = False

    def _handle(sig: int, _frame: Any) -> None:
        nonlocal shutdown
        log(f"signal {sig}: finishing current row and exiting")
        shutdown = True

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)
    out = open(args.output, "a", encoding="utf-8")  # noqa: SIM115
    n_new = n_err = 0
    t_run = time.time()
    try:
        for k, c in enumerate(pending, 1):
            if shutdown:
                break
            it = items[c["question_id"]]
            lv, ch, task = c["level"], c["channel"], it["task"]
            image = None
            meta: dict[str, Any] = {"image_path": c["image_path"], "image_sha256": None,
                                    "image_w": None, "image_h": None}
            if ch == "text":
                question = rc.text_message(it["levels"][lv]["text"], it["question"])
                model.system_prompt = sp_txt
            else:
                question = it["question"]
                model.system_prompt = sp_img
                data = (root / c["image_path"]).read_bytes()
                image = Image.open(io.BytesIO(data))
                image.load()
                meta.update(image_sha256=hashlib.sha256(data).hexdigest(), image_w=image.width,
                            image_h=image.height)
                if args.model in els.QWEN25_KEYS:
                    meta.update(els.visual_geometry(image.width, image.height))
            n_prompt_tokens = None
            if tokenizer is not None and ch == "text":
                n_prompt_tokens = len(tokenizer(question, add_special_tokens=False)["input_ids"])
            raw: str | None = None
            pred = "[ERROR]"
            err: str | None = None
            t_row = time.time()
            for attempt in range(args.max_retries + 1):
                try:
                    if is_internvl and image is not None:
                        raw, pred, tm = els.internvl_tiled_answer(model, question, image, task,
                                                                  INTERNVL_TILES)
                        meta.update(tm)
                    else:
                        raw, pred = els.run_model(model, question, image, task)
                    if args.model == "qwen3vl8b" and image is not None and \
                            getattr(model, "last_geometry", None):
                        meta.update(model.last_geometry)
                    err = None
                    break
                except Exception as exc:  # noqa: BLE001
                    err = f"{type(exc).__name__}: {str(exc)[:400]}"
                    log(f"  error {c['key']} attempt {attempt + 1}: {err[:200]}")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    time.sleep(2.0 * (attempt + 1))
            bundle = compute_metrics(prediction=pred, answer=str(it["answer"]))
            row = {"key": c["key"], "question_id": it["question_id"], "data_id": it["data_id"],
                   "modality": it["modality"], "task": task, "channel": ch, "level": lv,
                   "question": it["question"], "answer": it["answer"], "prediction": pred,
                   "raw_response": raw, "exact_match": bundle.exact, "model": args.model,
                   "model_id": model_id, "model_revision": revision, **meta,
                   "prompt_sha256": els.prompt_hash(model, question, image is not None),
                   "n_prompt_text_tokens": n_prompt_tokens,
                   "system_prompt_sha256": hashlib.sha256(
                       model.system_prompt.encode()).hexdigest(),
                   "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "latency_s": round(time.time() - t_row, 3)}
            if is_internvl:
                row.update(internvl_max_tiles=INTERNVL_TILES if image is not None else None,
                           internvl_quant="nf4")
            if tf_version:
                row["transformers_version"] = tf_version
            if err is not None:
                row["error"] = err
                n_err += 1
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_new += 1
            if k % args.checkpoint_every == 0:
                out.flush()
                os.fsync(out.fileno())
                el = time.time() - t_run
                log(f"{k}/{len(pending)} err={n_err} rate={n_new / el * 60:.1f}/min "
                    f"ETA={(len(pending) - k) / (n_new / el) / 3600:.2f}h "
                    f"peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB")
    finally:
        out.flush()
        os.fsync(out.fileno())
        out.close()
        log(f"{'STOPPED' if shutdown else 'DONE'}: new={n_new} err={n_err} "
            f"elapsed={time.time() - t_run:.0f}s")


if __name__ == "__main__":
    main()
