"""The competitor app list, shaped for display."""

from __future__ import annotations

import pandas as pd

from dashboard.data import APPS_CSV, COMPETITOR_APPS_CSV, load_csv

STORE_DISPLAY_NAMES = {"playstore": "Google Play", "appstore": "App Store", "chromews": "Chrome Web Store"}
GROUP_DISPLAY_NAMES = {
    "app_blocker": "App & site blockers",
    "focus_timer": "Focus timers",
    "habit_routine": "Habits & routines",
    "planner_todo": "Planners & to-dos",
    "adhd": "ADHD-specific",
    "meditation_wellbeing": "Meditation & wellbeing",
    "parental_control": "Parental controls",
    "other": "Other",
}
UNGROUPED = "Not grouped"


def load_apps() -> pd.DataFrame:
    """Every discovered app, with its competitor group where one was assigned."""
    apps = load_csv(APPS_CSV).copy()
    groups = load_csv(COMPETITOR_APPS_CSV)[["app_key", "group"]].drop_duplicates("app_key")
    apps = apps.merge(groups, on="app_key", how="left")
    apps["Store"] = apps["store"].map(STORE_DISPLAY_NAMES).fillna(apps["store"])
    apps["Group"] = apps["group"].map(GROUP_DISPLAY_NAMES).fillna(UNGROUPED)
    # Stores without a public install count (App Store) record 0.
    apps["installs_or_users"] = apps["installs_or_users"].where(apps["installs_or_users"] > 0)
    apps["rating_avg"] = apps["rating_avg"].where(apps["rating_count"] > 0)
    return apps
