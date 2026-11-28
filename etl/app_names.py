"""app_key -> display name, from every app list in the repo."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

CURATED_DIR = Path(__file__).resolve().parents[1] / "data" / "curated"

# Names fetched for reviewed apps that are in neither app list
# (scripts/fetch_missing_app_names.py).
EXTRA_APP_NAMES_CSV = CURATED_DIR / "app_names_extra.csv"
APP_NAME_CSVS = (CURATED_DIR / "apps_all_clean.csv", CURATED_DIR / "competitor_apps.csv")


def load_app_names(name_csvs: tuple[Path, ...] = (*APP_NAME_CSVS, EXTRA_APP_NAMES_CSV)) -> dict[str, str]:
    """Later files win; callers fall back to the app_key for apps in none of them."""
    names: dict[str, str] = {}
    for names_csv in name_csvs:
        if not names_csv.exists():
            continue
        apps = pd.read_csv(names_csv, usecols=["app_key", "title"]).dropna()
        names.update(zip(apps["app_key"], apps["title"], strict=True))
    return names
