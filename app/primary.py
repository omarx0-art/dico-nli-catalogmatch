"""Primary model: a small fine-tuned English encoder served on CPU."""

from __future__ import annotations

import time
from typing import Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .labels import LABELS


def _normalize(text: str) -> str:
    return " ".join(str(text).split())


class PrimaryModel:
    def __init__(self, model_id: str, max_length: int, threads: int) -> None:
        torch.set_num_threads(max(1, threads))
        self.model_id = model_id
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.model.eval()

        id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.id2label = id2label
        if set(id2label.values()) != set(LABELS):
            raise ValueError(
                f"Checkpoint labels {sorted(id2label.values())} do not match the official "
                f"DiCo-NLI inventory {sorted(LABELS)}."
            )

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def predict_batch(self, pairs: Sequence[tuple[str, str]]) -> list[dict]:
        if not pairs:
            return []
        texts1 = [_normalize(p[0]) for p in pairs]
        texts2 = [_normalize(p[1]) for p in pairs]
        started = time.perf_counter()
        with torch.inference_mode():
            encoded = self.tokenizer(
                texts1,
                texts2,
                padding=True,
                truncation="only_second",
                max_length=self.max_length,
                return_tensors="pt",
            )
            # Transformers 4.x returns token_type_ids for some tokenizers while
            # DistilBERT does not accept them; keep only the model's inputs.
            inputs = {k: v for k, v in encoded.items() if k in ("input_ids", "attention_mask")}
            logits = self.model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1).tolist()
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        results: list[dict] = []
        for row in probabilities:
            best = max(range(len(row)), key=row.__getitem__)
            results.append(
                {
                    "label": self.id2label[best],
                    "confidence": float(row[best]),
                    "probabilities": {self.id2label[i]: float(v) for i, v in enumerate(row)},
                    "inference_ms": elapsed_ms / max(1, len(pairs)),
                }
            )
        return results
