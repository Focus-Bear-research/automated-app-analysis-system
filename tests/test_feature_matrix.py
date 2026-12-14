import pandas as pd
import pytest

from etl import build_feature_matrix as matrix
from llm.feature_registry import (
    ALL_FEATURES,
    FEATURES_HEURISTIC_CSV,
    FEATURES_LLM_CSV,
    FEATURES_LYNGS_CODER_CSV,
    FEATURES_MATRIX_FLAGS_CSV,
    HEURISTIC_FEATURES,
    FlagSource,
    LlmStatus,
    LyngsCluster,
)

APP_WITH_BLOCKING = "ios:blocker"
APP_PLAIN = "cws:plain"
APP_NOT_EVALUATED = "play:no-listing"
NO_THRESHOLD = 0.0


def heuristic_rows(app_key: str, present: dict[str, float]) -> list[dict]:
    """One regex row per feature; `present` maps flagged features to confidence."""
    return [
        {
            "app_key": app_key,
            "feature": feature,
            "flag": int(feature in present),
            "confidence": present.get(feature, 0.0),
            "signals": "description" if feature in present else "",
            "review_hits": 0,
            "evidence": "",
        }
        for feature in HEURISTIC_FEATURES
    ]


def llm_row(app_key: str, feature: str, status: LlmStatus, flag: int | None) -> dict:
    return {
        "app_key": app_key,
        "feature": feature,
        "llm_status": status.value,
        "llm_flag": flag,
        "llm_confidence": 0.9,
        "llm_evidence": "",
        "llm_model": "test-model",
        "llm_error": "",
    }


@pytest.fixture
def in_dir(tmp_path):
    rows = heuristic_rows(APP_WITH_BLOCKING, {"blocking": 0.6, "rewards": 0.8}) + heuristic_rows(APP_PLAIN, {})
    pd.DataFrame(rows).to_csv(tmp_path / FEATURES_HEURISTIC_CSV, index=False)
    return tmp_path


def flags_by_app(long: pd.DataFrame) -> pd.DataFrame:
    return matrix.pivot_feature_values(long, "flag").set_index("app_key")


def test_only_registry_features_become_columns_even_with_stray_files(in_dir):
    # The old builder globbed features_*.csv and turned this file into a
    # "long_llm" feature that was 1 for every app.
    pd.DataFrame({"app_key": [APP_PLAIN], "feature": ["x"], "confidence": [0.95], "review_hits": [10]}).to_csv(
        in_dir / "features_long_llm.csv", index=False
    )
    flags = matrix.pivot_feature_values(matrix.build_long_table(in_dir, NO_THRESHOLD, None), "flag")
    assert list(flags.columns) == ["app_key", *ALL_FEATURES]


def test_description_evidence_flags_without_any_review_hits(in_dir):
    flags = flags_by_app(matrix.build_long_table(in_dir, 0.6, None))
    assert flags.loc[APP_WITH_BLOCKING, "blocking"] == 1
    assert flags.loc[APP_PLAIN, "blocking"] == 0


def test_min_confidence_downgrades_weak_flags_only(in_dir):
    flags = flags_by_app(matrix.build_long_table(in_dir, 0.7, None))
    assert flags.loc[APP_WITH_BLOCKING, "blocking"] == 0
    assert flags.loc[APP_WITH_BLOCKING, "rewards"] == 1


def test_apps_without_any_evidence_source_are_unknown_not_zero(in_dir, tmp_path):
    long = matrix.build_long_table(in_dir, NO_THRESHOLD, [APP_WITH_BLOCKING, APP_PLAIN, APP_NOT_EVALUATED])
    matrix.write_outputs(long, None, None, tmp_path / "out")
    written = pd.read_csv(tmp_path / "out" / FEATURES_MATRIX_FLAGS_CSV)
    assert written["app_key"].tolist() == sorted([APP_WITH_BLOCKING, APP_PLAIN, APP_NOT_EVALUATED])
    unknown = written.set_index("app_key").loc[APP_NOT_EVALUATED]
    assert unknown.isna().all()
    assert written.set_index("app_key").loc[APP_PLAIN].eq(0).all()


def test_lyngs_clusters_are_derived_from_mapped_regex_features(in_dir):
    long = matrix.build_long_table(in_dir, NO_THRESHOLD, None)
    flags = flags_by_app(long)
    assert flags.loc[APP_WITH_BLOCKING, "block_removal"] == 1
    assert flags.loc[APP_WITH_BLOCKING, "reward_punishment"] == 1
    assert flags.loc[APP_WITH_BLOCKING, "self_tracking"] == 0
    derived = long[long["feature"] == "block_removal"]
    assert derived["source"].eq(FlagSource.HEURISTIC_DERIVED.value).all()


def test_llm_judgement_overrides_regex_but_llm_failure_does_not(in_dir):
    llm_rows = [
        llm_row(APP_WITH_BLOCKING, "blocking", LlmStatus.ABSENT, 0),
        llm_row(APP_WITH_BLOCKING, "rewards", LlmStatus.ERROR, None),
        llm_row(APP_PLAIN, "timer", LlmStatus.UNVERIFIED, None),
        llm_row(APP_PLAIN, "pomodoro", LlmStatus.PRESENT, 1),
    ]
    pd.DataFrame(llm_rows).to_csv(in_dir / FEATURES_LLM_CSV, index=False)
    long = matrix.build_long_table(in_dir, NO_THRESHOLD, None).set_index(["app_key", "feature"])
    assert long.loc[(APP_WITH_BLOCKING, "blocking"), "flag"] == 0
    assert long.loc[(APP_WITH_BLOCKING, "blocking"), "source"] == FlagSource.LLM.value
    assert long.loc[(APP_WITH_BLOCKING, "rewards"), "flag"] == 1
    assert long.loc[(APP_WITH_BLOCKING, "rewards"), "source"] == FlagSource.HEURISTIC.value
    assert long.loc[(APP_PLAIN, "timer"), "flag"] == 0
    assert long.loc[(APP_PLAIN, "pomodoro"), "flag"] == 1


def test_lyngs_coder_label_wins_for_clusters_and_a_failed_app_falls_back(in_dir):
    cluster = LyngsCluster.BLOCK_REMOVAL.value
    coder_rows = [
        {"app_key": APP_WITH_BLOCKING, "feature": cluster, "predicted_flag": 0, "error": ""},
        {"app_key": APP_PLAIN, "feature": cluster, "predicted_flag": None, "error": "HTTP 400"},
    ]
    pd.DataFrame(coder_rows).to_csv(in_dir / FEATURES_LYNGS_CODER_CSV, index=False)
    long = matrix.build_long_table(in_dir, NO_THRESHOLD, None).set_index(["app_key", "feature"])
    assert long.loc[(APP_WITH_BLOCKING, cluster), "flag"] == 0
    assert long.loc[(APP_WITH_BLOCKING, cluster), "source"] == FlagSource.LYNGS_CODER.value
    assert long.loc[(APP_PLAIN, cluster), "source"] == FlagSource.HEURISTIC_DERIVED.value
    assert long.loc[(APP_WITH_BLOCKING, "blocking"), "source"] == FlagSource.HEURISTIC.value


def test_bundle_carries_app_metadata_and_app_level_sentiment(in_dir):
    long = matrix.build_long_table(in_dir, NO_THRESHOLD, None)
    apps = pd.DataFrame({"app_key": [APP_WITH_BLOCKING, APP_PLAIN], "store": ["appstore", "chromews"], "title": ["B", "P"]})
    sentiment = pd.DataFrame(
        {
            "app_key": [APP_WITH_BLOCKING, APP_WITH_BLOCKING],
            "country": ["au", "us"],
            "n_reviews": [10, 30],
            "n_nd": [1, 2],
            "pct_positive": [1.0, 0.6],
        }
    )
    per_app = matrix.collapse_sentiment_to_app(sentiment)
    assert per_app.loc[0, "n_reviews"] == 40
    assert per_app.loc[0, "n_nd"] == 3
    assert per_app.loc[0, "pct_positive"] == pytest.approx(0.7)  # (10*1.0 + 30*0.6) / 40, not the mean 0.8
    bundle = matrix.build_bundle(long, apps, per_app)
    assert bundle["app_key"].notna().all()
    assert len(bundle) == 2 * len(ALL_FEATURES)
    assert bundle.loc[bundle["app_key"] == APP_PLAIN, "n_reviews"].isna().all()
