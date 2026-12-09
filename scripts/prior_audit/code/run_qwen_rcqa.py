"""Zero-shot Qwen2.5-VL-7B on the RobustCQA manifest. Resumable; writes raw outputs only (no scoring).

Uses the project's QwenVLModel (chat template via its processor, greedy) with the vLLM backend,
batched, on one GPU. The HF backend ran at ~6 s/item (10+ h), so vLLM is used.

    CUDA_VISIBLE_DEVICES=0 python scripts/prior_audit/code/run_qwen_rcqa.py
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = HERE  # repository root: the nearest parent directory that holds src/
while not os.path.isdir(os.path.join(ROOT, "src", "models")):
    if os.path.dirname(ROOT) == ROOT:
        raise SystemExit("src/models not found above " + HERE)
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)

from PIL import Image  # noqa: E402

from src.models.local_models import QwenVLModel  # noqa: E402

MANIFEST = os.path.join(HERE, "work", "rcqa_manifest.jsonl")
OUT = os.path.join(HERE, "work", "rcqa_qwen_raw.jsonl")
REPO = os.path.join(HERE, "data", "robustcqa", "repo")
PROMPT = "Answer the question using a single word or number.\n{q}"
CHUNK = 8
GPU_UTIL = 0.45
MAX_LEN = 10240


class QwenVLLMShared(QwenVLModel):
    """QwenVLModel whose vLLM engine takes a fraction of the GPU (others share it)."""

    def _load(self) -> None:
        vllm = importlib.import_module("vllm")
        tf = importlib.import_module("transformers")
        self._processor = tf.AutoProcessor.from_pretrained(self.checkpoint)
        self._vllm_engine = vllm.LLM(
            model=self.checkpoint, dtype=self.dtype, tensor_parallel_size=1,
            max_model_len=MAX_LEN, gpu_memory_utilization=GPU_UTIL,
            limit_mm_per_prompt={"image": 1}, trust_remote_code=True, seed=0,
        )


def main() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "run with CUDA_VISIBLE_DEVICES=0"
    rows = [json.loads(l) for l in open(MANIFEST)]
    done = set()
    if os.path.exists(OUT):
        done = {json.loads(l)["pair_id"] for l in open(OUT) if l.strip()}
    todo = [r for r in rows if r["pair_id"] not in done]
    print(f"{len(rows)} rows, {len(done)} done, {len(todo)} to do", flush=True)
    model = QwenVLLMShared(name="Qwen2.5-VL-7B-Instruct", device="cuda", use_vllm=True,
                           max_tokens=64, system_prompt="You are a helpful assistant.")
    model._load()
    vllm = importlib.import_module("vllm")
    sampling = vllm.SamplingParams(max_tokens=64, temperature=0.0)
    t0 = time.time()
    with open(OUT, "a") as fh:
        for s in range(0, len(todo), CHUNK):
            batch = todo[s:s + CHUNK]
            reqs = []
            for r in batch:
                has_img = r["image"] is not None
                req = {"prompt": model.build_prompt_text(PROMPT.format(q=r["query"]), has_img)}
                if has_img:
                    img = Image.open(os.path.join(REPO, r["image"])).convert("RGB")
                    req["multi_modal_data"] = {"image": img}
                reqs.append(req)
            outs = model._vllm_engine.generate(reqs, sampling, use_tqdm=False)
            for r, o in zip(batch, outs):
                fh.write(json.dumps({"pair_id": r["pair_id"], "raw": o.outputs[0].text}) + "\n")
            fh.flush()
            n = s + len(batch)
            el = time.time() - t0
            print(f"{n}/{len(todo)} {el:.0f}s ({el / n:.2f}s/it)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
