import numpy as np
import pandas as pd

from etl.survival_model import adjusted_survival, fit_feature, model_frame

FEATURE = "Reward/punish: Gain points/streaks"
NOISE_FEATURE = "Block: Scheduled"
RARE_FEATURE = "Whitelist"


def synthetic_apps(effect: float, n: int = 600) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apps whose survival depends on popularity, and on FEATURE only as strongly as `effect`."""
    rng = np.random.default_rng(0)
    popular = rng.random(n) < 0.5
    # The feature is far more common among popular apps, so a raw comparison flatters it.
    has_feature = rng.random(n) < np.where(popular, 0.7, 0.1)
    log_odds = -2 + 3 * popular + effect * has_feature
    survived = rng.random(n) < 1 / (1 + np.exp(-log_odds))
    urls = [f"app{i}" for i in range(n)]
    apps = pd.DataFrame({"url": urls, "store": rng.choice(["Google Play", "Chrome Web Store"], n),
                         "Status": np.where(survived, "Operational", "Defunct"), FEATURE: has_feature.astype(int),
                         NOISE_FEATURE: rng.integers(0, 2, n), RARE_FEATURE: [1] * 5 + [0] * (n - 5)})
    snapshot = pd.DataFrame({"url": urls, "rating_count_2018": np.where(popular, 5000, 5), "last_updated_2018": "2018-06-01",
                             "released": "2016-01-01"})
    return apps, snapshot


def test_a_feature_that_only_rides_on_popularity_is_not_credited():
    frame = model_frame(*synthetic_apps(effect=0.0))
    has_feature = frame[FEATURE] == 1
    assert frame.loc[has_feature, "survived"].mean() - frame.loc[~has_feature, "survived"].mean() > 0.2
    fitted = fit_feature(frame, FEATURE, ["log_ratings_2018", "months_since_update_2018"])
    assert fitted["low"] < 1 < fitted["high"]


def test_a_real_effect_is_found_after_adjustment():
    fitted = fit_feature(model_frame(*synthetic_apps(effect=1.5)), FEATURE, ["log_ratings_2018", "months_since_update_2018"])
    assert fitted["low"] > 1


def test_features_with_too_few_apps_are_left_out():
    adjusted = adjusted_survival(model_frame(*synthetic_apps(effect=0.0)))
    assert RARE_FEATURE not in set(adjusted["feature"])
    assert {FEATURE, NOISE_FEATURE} <= set(adjusted["feature"])
