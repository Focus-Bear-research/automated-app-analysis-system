import pandas as pd
from typesafe_sdk import Choice

from etl.jev_cache import load_current_answers, prompt_fingerprint

COLUMNS = ["review_id", "jev_label", "prompt_version"]
QUESTION = Choice(instructions="Main complaint?", criteria={"pricing": "Too expensive.", "other": "Anything else."})


def test_fingerprint_changes_with_wording_and_model():
    reworded = Choice(instructions="Main complaint?", criteria={"pricing": "Costs too much.", "other": "Anything else."})
    base = prompt_fingerprint("jev-1", {"theme": QUESTION})
    assert base == prompt_fingerprint("jev-1", {"theme": QUESTION})
    assert base != prompt_fingerprint("jev-1", {"theme": reworded})
    assert base != prompt_fingerprint("jev-2", {"theme": QUESTION})


def test_missing_cache_file_gives_empty_table(tmp_path):
    answers = load_current_answers(tmp_path / "none.csv", COLUMNS, "abc")
    assert answers.empty and list(answers.columns) == COLUMNS


def test_stale_answers_are_dropped(tmp_path):
    cache = tmp_path / "cache.csv"
    pd.DataFrame({
        "review_id": ["0012", "0013"],
        "jev_label": ["pricing", "other"],
        "prompt_version": ["current", "old"],
    }).to_csv(cache, index=False)
    answers = load_current_answers(cache, COLUMNS, "current")
    assert answers["review_id"].tolist() == ["0012"]


def test_cache_without_version_column_uses_the_legacy_fingerprint(tmp_path):
    cache = tmp_path / "cache.csv"
    pd.DataFrame({"review_id": ["1"], "jev_label": ["pricing"]}).to_csv(cache, index=False)
    assert len(load_current_answers(cache, COLUMNS, "v1", legacy_prompt_version="v1")) == 1
    assert load_current_answers(cache, COLUMNS, "v2", legacy_prompt_version="v1").empty
    assert load_current_answers(cache, COLUMNS, "v2").empty
