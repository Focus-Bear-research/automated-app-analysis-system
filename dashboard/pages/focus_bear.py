"""Focus Bear against the market: what competitors offer that it does not, and the reverse."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.data import DASHBOARD_DIR, load_csv, require

TITLE = "Focus Bear vs market"
FEATURE_GAP_CSV = DASHBOARD_DIR / "focus_bear_feature_gap.csv"
BUILD_COMMAND = "python -m etl.feature_gap"
# A feature most direct competitors share is a gap worth a look; one few have is a point of difference.
COMMON_SHARE = 0.25
RARE_SHARE = 0.25
PERCENT = 100
COLUMN_LABELS = {
    "feature": "Feature",
    "kind": "Kind",
    "share_direct_competitors": "Direct competitors with it (%)",
    "share_top_direct_competitors": "Top 20 direct competitors with it (%)",
    "share_all_competitors": "All apps with it (%)",
    "praise_to_complaint_ratio": "Praise : complaint in reviews",
}
SHARE_COLUMNS = ["share_direct_competitors", "share_top_direct_competitors", "share_all_competitors"]


def display_table(gap: pd.DataFrame) -> pd.DataFrame:
    table = gap[list(COLUMN_LABELS)].copy()
    table["feature"] = table["feature"].str.replace("_", " ").str.capitalize()
    table["kind"] = table["kind"].str.replace("_", " ")
    table[SHARE_COLUMNS] = (table[SHARE_COLUMNS] * PERCENT).round(0)
    return table.rename(columns=COLUMN_LABELS)


def render() -> None:
    st.title(TITLE)
    require(FEATURE_GAP_CSV, BUILD_COMMAND)
    gap = load_csv(FEATURE_GAP_CSV)
    st.caption(
        "Focus Bear's features are read from its store listings and website by the same models that label the "
        "competitors, so a feature the listings do not mention shows as missing. Direct competitors are blockers, "
        "focus timers, habit, planner and ADHD apps. Praise : complaint is how often 4-5 star reviews of highly "
        "rated apps mention the feature against 1-2 star reviews; above 1 means it earns more praise than complaints."
    )
    missing, present = gap[~gap["focus_bear_has"]], gap[gap["focus_bear_has"]]

    st.subheader("Common among direct competitors, not in Focus Bear's listings")
    st.dataframe(display_table(missing[missing["share_direct_competitors"] >= COMMON_SHARE]), hide_index=True, width="stretch")

    st.subheader("Focus Bear has it, few direct competitors do")
    rare = present[present["share_direct_competitors"] < RARE_SHARE].sort_values("share_direct_competitors")
    st.dataframe(display_table(rare), hide_index=True, width="stretch")

    with st.expander("Every feature"):
        st.dataframe(display_table(gap).assign(**{"Focus Bear has it": gap["focus_bear_has"].to_numpy()}),
                     hide_index=True, width="stretch")
