"""LLaVA-OneVision-Qwen2-7B (llava-hf/llava-onevision-qwen2-7b-ov-hf) wrapper for R5.

Same interface the R4 runner uses for the Qwen wrapper (src/models/local_models.QwenVLModel):
``system_prompt`` attribute (default: the StructViz system prompt), ``max_tokens`` = 256,
greedy decoding, ``answer_with_raw(question, image, metadata) -> (raw, parsed)`` with
``parse_answer(raw, task)``; ``image=None`` runs the text-only chat path (no image tokens).
bf16, single GPU, HF processor defaults (anyres_max_9 tiling).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

from src.models.api_models import _STRUCTVIZ_SYSTEM_PROMPT
from src.models.response_parser import parse_answer

MODEL_ID = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
REVISION = "0d50680527681998e456c7b78950205bedd8a068"


@dataclass
class LlavaOVModel:
    checkpoint: str = MODEL_ID
    revision: str = REVISION
    max_tokens: int = 256
    temperature: float = 0.0
    system_prompt: str = _STRUCTVIZ_SYSTEM_PROMPT
    _processor: Any = None
    _model: Any = None

    def _load(self) -> None:
        tf = importlib.import_module("transformers")
        torch = importlib.import_module("torch")
        self._processor = tf.AutoProcessor.from_pretrained(self.checkpoint, revision=self.revision)
        self._model = tf.LlavaOnevisionForConditionalGeneration.from_pretrained(
            self.checkpoint, revision=self.revision, torch_dtype=torch.bfloat16,
            device_map="cuda:0", low_cpu_mem_usage=True).eval()

    def build_messages(self, question: str, image: object | None) -> list[dict[str, Any]]:
        user: list[dict[str, Any]] = []
        if image is not None:
            user.append({"type": "image"})
        user.append({"type": "text", "text": question})
        return [{"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
                {"role": "user", "content": user}]

    def build_prompt_text(self, question: str, has_image: bool = True) -> str:
        if self._model is None:
            self._load()
        return str(self._processor.apply_chat_template(
            self.build_messages(question, object() if has_image else None),
            add_generation_prompt=True))

    def _generate_raw(self, question: str, image: object | None) -> str:
        if self._model is None:
            self._load()
        torch = importlib.import_module("torch")
        text = self.build_prompt_text(question, has_image=image is not None)
        if image is not None:
            rgb = image.convert("RGB") if getattr(image, "mode", "RGB") != "RGB" else image
            inputs = self._processor(images=rgb, text=text, return_tensors="pt")
        else:
            inputs = self._processor(text=text, return_tensors="pt")
        inputs = inputs.to(self._model.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        self.last_n_input_tokens = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            out = self._model.generate(**inputs, max_new_tokens=self.max_tokens,
                                       do_sample=False, temperature=None, top_p=None)
        gen = out[0][inputs["input_ids"].shape[1]:]
        return str(self._processor.decode(gen, skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False))

    def answer_with_raw(self, question: str, image: object | None,
                        metadata: dict[str, Any]) -> tuple[str, str]:
        torch = importlib.import_module("torch")
        task = str(metadata.get("task", "generic"))
        try:
            raw = self._generate_raw(question, image)
            return raw, parse_answer(raw_response=raw, task=task)
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def answer(self, question: str, image: object, metadata: dict[str, Any]) -> str:
        return self.answer_with_raw(question=question, image=image, metadata=metadata)[1]
