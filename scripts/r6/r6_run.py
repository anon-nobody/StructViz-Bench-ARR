"""R6 runner: Qwen2.5-VL scale points (3B, 72B-AWQ) over the R5 Part A / Part B conditions.

    ./.venv/bin/python scripts/r6/r6_run.py --model qwen3b --part B --gpu 0 \
        --output results/r6/raw/qwen3b.B.jsonl --log logs/r6_qwen3b.B.log
    PYTHONPATH=.awq027 ./.venv/bin/python scripts/r6/r6_run.py --model qwen72b-awq ...

Thin wrapper around scripts/r5/r5_run.py (imported unchanged): conditions, prompts, system
prompts, greedy decoding, parsing, scoring, row format, resume and OOM exit (75) are r5_run's.
Only the two model keys and their construction are added here:

- ``qwen3b``: Qwen/Qwen2.5-VL-3B-Instruct, bf16, the QwenVLModel path of Qwen2.5-VL-7B
  (eval_local_suite.build_qwen_hf_sharded = QwenVLModel with a pinned revision; one GPU).
- ``qwen72b-awq``: Qwen/Qwen2.5-VL-72B-Instruct-AWQ (official 4-bit AWQ, GEMM), activations in
  the checkpoint's dtype (float16), device_map=auto over the visible GPUs with max_memory = free
  memory minus --headroom-gb; aborts on CPU/disk offload. Needs autoawq 0.2.7.post3 on
  PYTHONPATH (installed with --no-deps into .awq027/, outside .venv; torch / transformers
  unchanged; triton GEMM path, no awq_ext kernels).

Both keys are added to eval_local_suite.QWEN25_KEYS at run time, so they get the same Qwen2.5-VL
vision-mask patch (query_chunk=1024) and visual-geometry metadata as qwen / qwen32b-hf.
Raw outputs go to results/r6/raw/ (local only; ETT-derived content).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "r5"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT))
import eval_local_suite as els  # noqa: E402  (unchanged; patched in memory only)
import r5_run  # noqa: E402

RAW_DIR = PROJECT_ROOT / "results" / "r6" / "raw"
MODEL_IDS = {"qwen3b": "Qwen/Qwen2.5-VL-3B-Instruct",
             "qwen72b-awq": "Qwen/Qwen2.5-VL-72B-Instruct-AWQ"}
PINNED_REVISIONS = {"qwen3b": "66285546d2b821cf421d4f5eb2576359d3770cd3",
                    "qwen72b-awq": "c8b87d4b81f34b6a147577a310d7e75f0698f6c2"}


def build_qwen_awq(checkpoint: str, revision: str, max_memory: dict[Any, int]) -> Any:
    """QwenVLModel with the AWQ checkpoint loaded by transformers' AWQ integration.

    As eval_local_suite.build_qwen_hf_sharded, except torch_dtype follows the checkpoint
    config (float16 for the official AWQ release) instead of bfloat16.
    """
    from dataclasses import dataclass, field
    import importlib

    from src.models.local_models import QwenVLModel

    @dataclass(slots=True)
    class QwenVLModelAWQ(QwenVLModel):
        revision: str | None = None
        max_memory: dict[Any, int] = field(default_factory=dict)

        def _load(self) -> None:
            tf = importlib.import_module("transformers")
            cfg = tf.AutoConfig.from_pretrained(self.checkpoint, revision=self.revision)
            q = getattr(cfg, "quantization_config", None) or {}
            if (q.get("quant_method") if isinstance(q, dict) else q.quant_method) != "awq":
                raise SystemExit(f"ABORT: {self.checkpoint} is not an AWQ checkpoint: {q}")
            self._processor = tf.AutoProcessor.from_pretrained(
                self.checkpoint, revision=self.revision)
            self._model = tf.Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.checkpoint,
                revision=self.revision,
                torch_dtype=cfg.torch_dtype,
                device_map="auto",
                max_memory=self.max_memory or None,
            )
            self._model.eval()

    return QwenVLModelAWQ(
        name=checkpoint.split("/")[-1], checkpoint=checkpoint, device="cuda",
        revision=revision, max_memory=max_memory,
    )


def build(args: Any, els_: Any) -> tuple[Any, str, str | None]:
    """(model, model_id, revision); replaces r5_run.build for the R6 keys."""
    model_id = MODEL_IDS[args.model]
    revision = PINNED_REVISIONS[args.model]
    r5_run.log(f"Qwen vision-mask patch applied: {els_.patch_qwen_vision_mask(query_chunk=1024)}")
    if args.model == "qwen72b-awq":
        import awq  # noqa: F401  (fail early if autoawq is not on PYTHONPATH)

        caps = els_.free_memory_caps(args.headroom_gb)
        r5_run.log("max_memory caps GiB: " + ", ".join(
            f"{k}:{v / 2**30:.1f}" for k, v in caps.items()))
        r5_run.log(f"autoawq {awq.__version__}")
        model = build_qwen_awq(model_id, revision, caps)
    else:
        model = els_.build_qwen_hf_sharded(model_id, revision, {})
    model._load()  # noqa: SLF001
    dmap = getattr(model._model, "hf_device_map", None) or {}  # noqa: SLF001
    off = sorted({str(d) for d in dmap.values() if str(d) in ("cpu", "disk")})
    if off:
        raise SystemExit(f"ABORT: device_map offloaded modules to {off}")
    if dmap:
        r5_run.log(f"device_map devices: {sorted({str(d) for d in dmap.values()})}")
    r5_run.log(f"model dtype: {model._model.dtype}")  # noqa: SLF001
    return model, model_id, revision


def main() -> None:
    els.MODEL_IDS.update(MODEL_IDS)
    els.PINNED_REVISIONS.update(PINNED_REVISIONS)
    els.QWEN25_KEYS = tuple(els.QWEN25_KEYS) + tuple(MODEL_IDS)
    r5_run.MODEL_KEYS = tuple(MODEL_IDS)
    r5_run.build = build
    r5_run.c5.RAW_DIR = RAW_DIR  # default --output location
    r5_run.main()


if __name__ == "__main__":
    main()
