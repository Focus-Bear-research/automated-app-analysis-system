import pandas as pd
import pytest

from llm.feature_registry import LyngsCluster
from scripts.blind_review import CLUSTER_COLUMNS, build_sheet, sample_app_keys, score_sheet

MODELS = {"jev": 40, "sonnet": 60}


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


def test_the_sheet_has_empty_answers_and_no_model_output():
    coded = coded_frame()
    sheet = build_sheet(apps_frame(coded), coded)
    assert (sheet[CLUSTER_COLUMNS] == "").all().all()
    assert not {"predicted_flag", "model", "reasoning"} & set(sheet.columns)


def test_scoring_reports_agreement_and_refuses_an_unfinished_sheet():
    coded = coded_frame()
    sheet = build_sheet(apps_frame(coded), coded)
    with pytest.raises(ValueError):
        score_sheet(sheet, coded)
    filled = sheet.assign(**{column: 1 for column in CLUSTER_COLUMNS})
    filled.loc[0, "block_removal"] = 0
    scores = score_sheet(filled, coded).set_index("group")
    assert scores.loc["ALL", "decisions"] == 80
    assert scores.loc["ALL", "agreement"] == pytest.approx(79 / 80, abs=0.001)
    assert scores.loc["block_removal", "agreement"] == pytest.approx(19 / 20)
