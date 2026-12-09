"""R5 runner: one local model over the Part A (panel-confound) or Part B (= all R4) conditions.

    [PYTHONPATH=.tf_new] ./.venv/bin/python scripts/r5/r5_run.py --model qwen --part A \
        --gpu 0 [--output results/r5/raw/qwen.A.jsonl] [--log logs/r5_qwen_A.log]

Model construction, prompting, greedy decoding and parsing follow scripts/r4/r4_run.py and
scripts/eval_local_suite.py (imported unchanged): Qwen2.5-VL-7B / Qwen3-VL-8B via build_model
(+ the Qwen2.5 vision-mask patch, vision_attn_chunk=1024), InternVL2.5-8B / InternVL2-8B 4-bit
NF4 with official dynamic tiling (6 tiles + thumbnail) and the pure-text branch without an
image, Qwen2.5-VL-32B bf16 via build_qwen_hf_sharded (device_map=auto, max_memory = free memory
minus 4 GiB on every visible GPU; aborts on CPU/disk offload), LLaVA-OneVision-7B via
scripts/r5/llava_ov.py. ``system`` = "img": default system prompt; "txt": image phrase removed
(no_image_system_prompt). Resumable: keys already answered (prediction != "[ERROR]") are
skipped.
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
import r5_common as c5  # noqa: E402

rc = c5.rc
MODEL_KEYS = ("qwen", "qwen3vl8b", "internvl", "qwen32b-hf", "internvl2-8b", "llava-ov")
INTERNVL_TILES = 6
EXIT_OOM = 75


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, choices=MODEL_KEYS)
    p.add_argument("--part", required=True, choices=("A", "B"))
    p.add_argument("--gpu", type=str, default=None, help="CUDA_VISIBLE_DEVICES (e.g. 0 or 1,2)")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--log", type=Path, default=None)
    p.add_argument("--shard", type=str, default="0/1", help="i/n over question ids")
    p.add_argument("--dry-items", type=int, default=None,
                   help="Only the first N questions (hash order, modalities interleaved).")
    p.add_argument("--channels", type=str, default=None, help="comma list: only these channels")
    p.add_argument("--also-done", type=Path, nargs="*", default=[],
                   help="Extra result files whose answered keys are skipped (read only).")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--headroom-gb", type=float, default=4.0)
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
    """Same order / dry selection / sharding as r4_run.pick_qids."""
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


def build(args: argparse.Namespace, els: Any) -> tuple[Any, str, str | None]:
    """(model, model_id, revision)."""
    if args.model == "llava-ov":
        import llava_ov

        m = llava_ov.LlavaOVModel()
        m._load()  # noqa: SLF001
        return m, llava_ov.MODEL_ID, llava_ov.REVISION
    model_id = els.MODEL_IDS[args.model]
    revision = els.PINNED_REVISIONS.get(args.model) or els.hf_revision(model_id)
    if args.model in els.QWEN25_KEYS:
        log(f"Qwen vision-mask patch applied: {els.patch_qwen_vision_mask(query_chunk=1024)}")
    if args.model == "qwen32b-hf":
        caps = els.free_memory_caps(args.headroom_gb)
        log("max_memory caps GiB: " + ", ".join(f"{k}:{v / 2**30:.1f}" for k, v in caps.items()))
        model = els.build_qwen_hf_sharded(model_id, revision, caps)
    else:
        model = els.build_model(args.model, "nf4")
    if hasattr(model, "_load") and getattr(model, "_model", None) is None:
        model._load()  # noqa: SLF001
    dmap = getattr(getattr(model, "_model", None), "hf_device_map", None) or {}
    off = sorted({str(d) for d in dmap.values() if str(d) in ("cpu", "disk")})
    if off:
        raise SystemExit(f"ABORT: device_map offloaded modules to {off}")
    if dmap:
        log(f"device_map devices: {sorted({str(d) for d in dmap.values()})}")
    return model, model_id, revision


def main() -> None:  # noqa: C901, PLR0912, PLR0915
    global _LOG
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    root = rc.PROJECT_ROOT
    if args.output is None:
        args.output = c5.RAW_DIR / f"{args.model}.{args.part}.jsonl"
    args.output = args.output if args.output.is_absolute() else root / args.output
    if args.log is not None:
        args.log = args.log if args.log.is_absolute() else root / args.log
        args.log.parent.mkdir(parents=True, exist_ok=True)
        _LOG = open(args.log, "a", encoding="utf-8")  # noqa: SIM115
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "scripts"))
    import eval_local_suite as els  # unchanged
    from PIL import Image

    from src.evaluation.metrics import compute_metrics

    items = {it["question_id"]: it for it in rc.read_jsonl(rc.ITEMS_PATH)}
    jobs = c5.a_jobs() if args.part == "A" else c5.b_jobs(items)
    chan_order = list(c5.A_CHANNELS if args.part == "A" else rc.CHANNELS)
    if args.channels:
        keep = set(args.channels.split(","))
        jobs = [j for j in jobs if j["channel"] in keep]
    qids = pick_qids(list(items.values()), args)
    qpos = {q: k for k, q in enumerate(qids)}
    work = [j for j in jobs if j["question_id"] in qpos]
    work.sort(key=lambda j: (qpos[j["question_id"]], chan_order.index(j["channel"]),
                             rc.LEVELS.index(j["level"])))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.output)
    for extra in args.also_done:
        done |= load_done(extra if extra.is_absolute() else root / extra)
    pending = [j for j in work if j["key"] not in done]
    if args.reverse:
        pending.reverse()
    log(f"model={args.model} part={args.part} questions={len(qids)} conditions={len(work)} "
        f"done={len(work) - len(pending)} pending={len(pending)} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    if not pending:
        log("Nothing to do.")
        return

    t0 = time.time()
    try:
        model, model_id, revision = build(args, els)
    except Exception as exc:  # noqa: BLE001
        if "OutOfMemoryError" in type(exc).__name__ or "out of memory" in str(exc):
            log(f"OOM while loading the model: exiting with code {EXIT_OOM}")
            sys.exit(EXIT_OOM)
        raise
    log(f"model loaded in {time.time() - t0:.1f}s revision={revision}")
    is_internvl = args.model in els.INTERNVL_KEYS
    sp_img = model.system_prompt
    sp_txt = els.no_image_system_prompt(sp_img)
    tokenizer = (getattr(model, "_tokenizer", None) if is_internvl
                 else getattr(getattr(model, "_processor", None), "tokenizer", None))
    import torch
    import transformers

    shutdown = False

    def _handle(sig: int, _frame: Any) -> None:
        nonlocal shutdown
        log(f"signal {sig}: finishing current row and exiting")
        shutdown = True

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)
    out = open(args.output, "a", encoding="utf-8")  # noqa: SIM115
    n_new = n_err = 0
    oom_exit = False
    t_run = time.time()
    try:
        for k, j in enumerate(pending, 1):
            if shutdown:
                break
            it = items[j["question_id"]]
            ch, lv = j["channel"], j["level"]
            task = j.get("probe_task") or j["task"]
            question = j["user_text"]
            model.system_prompt = sp_img if j["system"] == "img" else sp_txt
            image = None
            meta: dict[str, Any] = {"image_path": j["image_path"], "image_sha256": None,
                                    "image_w": None, "image_h": None}
            if j["image_path"] is not None:
                data = (root / j["image_path"]).read_bytes()
                image = Image.open(io.BytesIO(data))
                image.load()
                meta.update(image_sha256=hashlib.sha256(data).hexdigest(), image_w=image.width,
                            image_h=image.height)
                if args.model in els.QWEN25_KEYS:
                    meta.update(els.visual_geometry(image.width, image.height))
            n_prompt_tokens = None
            if tokenizer is not None:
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
                    if args.model == "llava-ov":
                        meta["n_input_tokens"] = getattr(model, "last_n_input_tokens", None)
                    err = None
                    break
                except Exception as exc:  # noqa: BLE001
                    err = f"{type(exc).__name__}: {str(exc)[:400]}"
                    log(f"  error {j['key']} attempt {attempt + 1}: {err[:200]}")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    time.sleep(2.0 * (attempt + 1))
            if err is not None and "OutOfMemoryError" in err:
                # Shared GPU filled up: do not write an error row; exit so the launcher
                # releases the GPU and waits for memory again (resumes from this row).
                log(f"OOM persists at {j['key']}: exiting with code {EXIT_OOM}")
                oom_exit = True
                break
            bundle = compute_metrics(prediction=pred, answer=str(j["expected"]))
            row = {"key": j["key"], "question_id": it["question_id"], "data_id": it["data_id"],
                   "modality": it["modality"], "task": it["task"], "parse_task": task,
                   "channel": ch, "level": lv, "part": args.part, "question": it["question"],
                   "answer": j["expected"], "prediction": pred, "raw_response": raw,
                   "exact_match": bundle.exact, "model": args.model, "model_id": model_id,
                   "model_revision": revision, **meta,
                   "prompt_sha256": els.prompt_hash(model, question, image is not None),
                   "n_prompt_text_tokens": n_prompt_tokens,
                   "system_prompt_sha256": hashlib.sha256(
                       model.system_prompt.encode()).hexdigest(),
                   "transformers_version": transformers.__version__,
                   "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "latency_s": round(time.time() - t_row, 3)}
            if ch.startswith("probe_"):
                row["probe_correct"] = c5.probe_score(raw, pred, j["expected"])
            if is_internvl:
                row.update(internvl_max_tiles=INTERNVL_TILES if image is not None else None,
                           internvl_quant="nf4")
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
        state = "OOM-EXIT" if oom_exit else ("STOPPED" if shutdown else "DONE")
        log(f"{state}: new={n_new} err={n_err} elapsed={time.time() - t_run:.0f}s")
    if oom_exit:
        sys.exit(EXIT_OOM)


if __name__ == "__main__":
    main()
