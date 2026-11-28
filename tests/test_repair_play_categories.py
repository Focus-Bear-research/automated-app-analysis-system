import pandas as pd

from scripts.repair_play_categories import apply_genres, play_packages


def app_list() -> pd.DataFrame:
    return pd.DataFrame({
        "app_key": ["play:cc.forestapp", "play:gone.app", "ios:id1"],
        "store": ["playstore", "PlayStore", "appstore"],
        "category": ["Kids", "Kids", "Productivity"],
    })


def test_play_packages_ignores_other_stores():
    assert play_packages([app_list()]) == ["cc.forestapp", "gone.app"]


def test_apply_genres_only_changes_apps_with_a_known_genre():
    apps = app_list()
    changed = apply_genres(apps, {"play:cc.forestapp": "Productivity"})
    assert changed == 1
    assert apps["category"].tolist() == ["Productivity", "Kids", "Productivity"]
