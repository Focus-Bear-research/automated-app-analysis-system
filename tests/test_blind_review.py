import pandas as pd
import pytest

from llm.app_taxonomy import AppType
from llm.feature_registry import LyngsCluster
from scripts.blind_review import FLAG_COLUMNS, build_sample, compare, sample_app_keys
from scripts.blind_review_ui import InvalidAnswer, ReviewSession, validated_answer

MODELS = {"jev": 40, "sonnet": 60}
ALL_ABSENT = {flag: 0 for flag in FLAG_COLUMNS}


def coded_frame() -> pd.DataFrame:
    rows = [{"app_key": f"{model}-{n}", "feature": cluster.value, "predicted_flag": 1, "model": model, "error": None}
            for model, count in MODELS.items() for n in range(count) for cluster in LyngsCluster]
    return pd.DataFrame(rows)


def apps_frame(coded: pd.DataFrame) -> pd.DataFrame:
    keys = coded["app_key"].unique()
    return pd.DataFrame({"app_key": keys, "store": "playstore", "category": "Productivity", "title": keys,
                         "store_url": "https://example.com", "description": "blocks sites"})


def test_a_fifth_of_each_models_apps_is_sampled_the_same_way_every_time():
    coded = coded_frame()
    sampled = sample_app_keys(coded)
    assert sum(key.startswith("jev") for key in sampled) == 8
    assert sum(key.startswith("sonnet") for key in sampled) == 12
    assert sampled == sample_app_keys(coded)


def test_the_sample_holds_listings_and_no_model_output():
    coded = coded_frame()
    sample = build_sample(apps_frame(coded), coded)
    assert not {"predicted_flag", "model", "reasoning", "app_type"} & set(sample.columns)


def test_a_relevant_app_needs_every_question_answered():
    with pytest.raises(InvalidAnswer):
        validated_answer({"app_key": "a", "app_type": "habit_routine", "flags": {"block_removal": 0}}, {"a"})
    row = validated_answer({"app_key": "a", "app_type": "habit_routine", "flags": {**ALL_ABSENT, "habit_building": 1}}, {"a"})
    assert row["habit_building"] == 1
    assert row["block_removal"] == 0


def test_an_app_marked_not_relevant_needs_no_further_answers():
    row = validated_answer({"app_key": "a", "app_type": AppType.NOT_RELEVANT.value}, {"a"})
    assert all(row[flag] is None for flag in FLAG_COLUMNS)


def test_unknown_apps_and_types_are_rejected():
    with pytest.raises(InvalidAnswer):
        validated_answer({"app_key": "zzz", "app_type": "habit_routine", "flags": ALL_ABSENT}, {"a"})
    with pytest.raises(InvalidAnswer):
        validated_answer({"app_key": "a", "app_type": "spaceship", "flags": ALL_ABSENT}, {"a"})


def test_answers_survive_a_restart_and_a_second_save_replaces_the_first(tmp_path):
    sample = pd.DataFrame({"app_key": ["a", "b"], "title": ["A", "B"]})
    answers_csv = tmp_path / "answers_test.csv"
    session = ReviewSession(sample, answers_csv)
    session.save({"app_key": "a", "app_type": "habit_routine", "flags": ALL_ABSENT})
    session.save({"app_key": "a", "app_type": "planner_todo", "flags": ALL_ABSENT, "reviewer_notes": "changed my mind"})
    resumed = ReviewSession(sample, answers_csv)
    assert list(resumed.answers["app_key"]) == ["a"]
    assert resumed.state()["answers"]["a"]["app_type"] == "planner_todo"
    assert "predicted_flag" not in str(resumed.state())


def test_raters_are_compared_on_type_for_all_apps_and_on_flags_for_relevant_ones():
    def answers(types: list[str], block: list[int]) -> pd.DataFrame:
        return pd.DataFrame({"app_key": ["a", "b", "c"], "app_type": types, **{flag: [0, 0, 0] for flag in FLAG_COLUMNS},
                             "block_removal": block})

    scores = pd.DataFrame(compare(answers(["app_blocker", "habit_routine", "not_relevant"], [1, 0, 0]),
                                  answers(["app_blocker", "planner_todo", "not_relevant"], [1, 1, 0]), "x vs y")).set_index("label")
    assert scores.loc["app_type", "apps"] == 3
    assert scores.loc["app_type", "agreement"] == pytest.approx(2 / 3)
    assert scores.loc["block_removal", "apps"] == 2
    assert scores.loc["block_removal", "agreement"] == pytest.approx(0.5)
