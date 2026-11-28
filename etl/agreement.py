"""Agreement metrics between two labellers (a person and a model, or two models).

Accuracy alone flatters a classifier when one label dominates, so every
comparison in this project reports Cohen's kappa and per-label precision and
recall next to it.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class LabelScore:
    label: str
    support: int
    precision: float | None
    recall: float | None


def cohen_kappa(reference: pd.Series, predicted: pd.Series) -> float | None:
    """Agreement beyond what the two label mixes would produce by chance.

    Returns None when chance agreement is already total (both sides used a
    single, identical label), because kappa is undefined there.
    """
    observed = (reference.to_numpy() == predicted.to_numpy()).mean()
    reference_share = reference.value_counts(normalize=True)
    predicted_share = predicted.value_counts(normalize=True)
    expected = reference_share.mul(predicted_share, fill_value=0).sum()
    if expected >= 1:
        return None
    return float((observed - expected) / (1 - expected))


def accuracy(reference: pd.Series, predicted: pd.Series) -> float:
    return float((reference.to_numpy() == predicted.to_numpy()).mean())


def majority_baseline(reference: pd.Series) -> float:
    """Accuracy of always answering the reference's most common label."""
    return float(reference.value_counts(normalize=True).iloc[0])


def per_label_scores(reference: pd.Series, predicted: pd.Series) -> list[LabelScore]:
    reference_values = reference.to_numpy()
    predicted_values = predicted.to_numpy()
    scores = []
    for label in sorted(set(reference_values) | set(predicted_values)):
        is_reference = reference_values == label
        is_predicted = predicted_values == label
        true_positives = int((is_reference & is_predicted).sum())
        scores.append(LabelScore(
            label=str(label),
            support=int(is_reference.sum()),
            precision=true_positives / is_predicted.sum() if is_predicted.any() else None,
            recall=true_positives / is_reference.sum() if is_reference.any() else None,
        ))
    return scores


def to_markdown(table: pd.DataFrame) -> str:
    """Render a small table as Markdown without pulling in `tabulate`."""
    header = [table.index.name or ""] + [str(column) for column in table.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    # itertuples keeps each column's dtype; iterrows would turn 28 into 28.0.
    for index, row in zip(table.index, table.itertuples(index=False), strict=True):
        lines.append("| " + " | ".join([str(index)] + [str(value) for value in row]) + " |")
    return "\n".join(lines)
