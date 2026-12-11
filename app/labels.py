"""Official DiCo-NLI label inventory and the deterministic reversal operator."""

from __future__ import annotations

# Must match the training order (alphabetical, same as the starter-kit LabelEncoder).
LABELS: tuple[str, ...] = (
    "BACKWARD_ENTAILMENT",
    "EQUIVALENCE",
    "FORWARD_ENTAILMENT",
    "NEGATIVE_OTHER",
)

REVERSIBLE_LABELS = frozenset({"EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"})

REVERSE: dict[str, str] = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
    "NEGATIVE_OTHER": "NEGATIVE_OTHER",
}


def reverse_label(label: str) -> str:
    return REVERSE[label]


def soft_consistent(label: str, reverse_prediction: str) -> bool | None:
    """None when the pair is outside the reversible subset (NEGATIVE_OTHER)."""
    if label in REVERSIBLE_LABELS and reverse_prediction in REVERSIBLE_LABELS:
        return reverse_prediction == reverse_label(label)
    return None
