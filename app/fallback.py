"""Fallback predictor.

Two layers, both cheap and dependency-light:
1. A TF-IDF + logistic-regression shadow model trained on the same data
   (a few MB, sub-millisecond inference, ~0.58 dev Weighted F1).
2. A direction-aware lexical heuristic used if the shadow model is missing,
   so the service never depends on an external artefact to answer.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import scipy.sparse as sp

from .labels import LABELS

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def _prefix_view(pairs: Sequence[tuple[str, str]]) -> list[str]:
    return [
        " ".join(f"a:{t}" for t in _tokens(a)) + " " + " ".join(f"b:{t}" for t in _tokens(b))
        for a, b in pairs
    ]


def _set_view(pairs: Sequence[tuple[str, str]]) -> list[str]:
    out = []
    for a, b in pairs:
        set_a, set_b = set(_tokens(a)), set(_tokens(b))
        parts = [f"onlya:{t}" for t in set_a - set_b]
        parts += [f"onlyb:{t}" for t in set_b - set_a]
        parts += [f"both:{t}" for t in set_a & set_b]
        parts += [
            f"na:{min(len(set_a), 12)}",
            f"nb:{min(len(set_b), 12)}",
            f"nd:{max(-4, min(4, len(set_a) - len(set_b)))}",
        ]
        out.append(" ".join(parts))
    return out


def lexical_heuristic(text1: str, text2: str) -> dict:
    a = _tokens(text1)
    b = _tokens(text2)
    set_a, set_b = set(a), set(b)

    if set_a == set_b:
        label = "EQUIVALENCE"
    elif set_b <= set_a:
        # text1 is at least as specific as text2 -> premise entails hypothesis.
        label = "FORWARD_ENTAILMENT"
    elif set_a <= set_b:
        label = "BACKWARD_ENTAILMENT"
    else:
        overlap = len(set_a & set_b) / max(1, len(set_a | set_b))
        label = "EQUIVALENCE" if overlap >= 0.85 else "NEGATIVE_OTHER"

    confidence = 0.55 if label == "NEGATIVE_OTHER" else 0.62
    probabilities = {name: (1.0 - confidence) / (len(LABELS) - 1) for name in LABELS}
    probabilities[label] = confidence
    return {"label": label, "confidence": confidence, "probabilities": probabilities}


class FallbackModel:
    def __init__(self, path: str) -> None:
        self.path = path
        self.bundle = None
        self.kind = "lexical"
        self._load()

    def _load(self) -> None:
        if not Path(self.path).is_file():
            return
        try:
            import joblib  # optional dependency

            bundle = joblib.load(self.path)
            if {"vectorizer_prefix", "vectorizer_set", "classifier"} <= set(bundle):
                self.bundle = bundle
                self.kind = "tfidf_logreg"
        except Exception as exc:  # pragma: no cover - defensive only
            print(f"[fallback] could not load {self.path}: {exc}", flush=True)
            self.bundle = None
            self.kind = "lexical"

    def predict_batch(self, pairs: Sequence[tuple[str, str]]) -> list[dict]:
        if not pairs:
            return []
        if self.bundle is None:
            return [lexical_heuristic(a, b) for a, b in pairs]

        bundle = self.bundle
        try:
            matrix = sp.hstack(
                [
                    bundle["vectorizer_prefix"].transform(_prefix_view(pairs)),
                    bundle["vectorizer_set"].transform(_set_view(pairs)),
                ]
            ).tocsr()
            probabilities = bundle["classifier"].predict_proba(matrix)
            classes = [str(c) for c in bundle["classifier"].classes_]

            results: list[dict] = []
            for row in probabilities:
                best = max(range(len(row)), key=row.__getitem__)
                results.append(
                    {
                        "label": classes[best],
                        "confidence": float(row[best]),
                        "probabilities": {name: float(row[classes.index(name)]) if name in classes else 0.0
                                          for name in LABELS},
                    }
                )
            return results
        except Exception as exc:  # version mismatch / corrupt artefact: never fail the request
            print(f"[fallback] tfidf failed ({type(exc).__name__}: {exc}); using lexical heuristic", flush=True)
            return [lexical_heuristic(a, b) for a, b in pairs]
