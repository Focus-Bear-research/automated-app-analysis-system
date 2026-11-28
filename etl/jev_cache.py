"""Reuse saved Jev answers only when they answer the question being asked now.

Every script that calls Jev saves its answers to a CSV so a re-run is free.
Without a fingerprint of the question, editing a theme description or
switching model would silently keep reporting answers to the old question.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from typesafe_sdk import Choice

REVIEW_ID_COLUMN = "review_id"
PROMPT_VERSION_COLUMN = "prompt_version"
FINGERPRINT_LENGTH = 12


def prompt_fingerprint(model: str, questions: dict[str, Choice]) -> str:
    """Short hash that changes whenever the model or any question's wording does."""
    wording = {name: [question.instructions, question.criteria] for name, question in questions.items()}
    payload = json.dumps([model, wording], sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:FINGERPRINT_LENGTH]


def load_current_answers(
    cache_csv: Path,
    columns: list[str],
    prompt_version: str,
    legacy_prompt_version: str | None = None,
) -> pd.DataFrame:
    """Saved answers made with `prompt_version`; stale ones are dropped so they get re-asked.

    `legacy_prompt_version` is the fingerprint to assume for a cache file
    written before the prompt_version column existed.
    """
    if not cache_csv.exists():
        return pd.DataFrame(columns=columns)

    answers = pd.read_csv(cache_csv, dtype={REVIEW_ID_COLUMN: str, PROMPT_VERSION_COLUMN: str})
    if PROMPT_VERSION_COLUMN not in answers.columns:
        answers[PROMPT_VERSION_COLUMN] = legacy_prompt_version or ""

    is_stale = answers[PROMPT_VERSION_COLUMN] != prompt_version
    if is_stale.any():
        print(f"Ignoring {is_stale.sum():,} saved answers from an older question/model; they will be asked again.")
    return answers[~is_stale]
