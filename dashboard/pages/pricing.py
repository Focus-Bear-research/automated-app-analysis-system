"""What competitors charge, by app type, and where Focus Bear sits."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.data import DASHBOARD_DIR, load_csv, require

TITLE = "Pricing"
PRICING_APPS_CSV = DASHBOARD_DIR / "pricing_apps.csv"
PRICING_BY_TYPE_CSV = DASHBOARD_DIR / "pricing_by_type.csv"
BUILD_COMMAND = "python -m scrapers.pricing && python -m etl.pricing_summary"
MODEL_UNKNOWN = "unknown"
FOCUS_BEAR_LABEL = "Focus Bear"
PRICE_COLUMNS = {"monthly_price": "Monthly plan (US$)", "yearly_price": "Yearly plan (US$)",
                 "highest_purchase": "Most expensive purchase listed (US$)"}


def display_type(app_type: str) -> str:
    return app_type.replace("_", " ").capitalize()


def render_by_type(by_type: pd.DataFrame) -> None:
    st.subheader("By app type")
    st.dataframe(
        by_type.assign(app_type=by_type["app_type"].map(display_type)), hide_index=True, width="stretch",
        column_config={
            "app_type": "App type", "apps": "Apps with known pricing",
            "share_fully_free": st.column_config.NumberColumn("Fully free", format="percent"),
            "share_paid_download": st.column_config.NumberColumn("Paid download", format="percent"),
            "median_highest_purchase": st.column_config.NumberColumn("Typical top purchase", format="$%.2f"),
            "median_monthly_price": st.column_config.NumberColumn("Typical monthly plan", format="$%.2f"),
            "apps_with_monthly_price": "Apps naming a monthly plan",
            "median_yearly_price": st.column_config.NumberColumn("Typical yearly plan", format="$%.2f"),
            "apps_with_yearly_price": "Apps naming a yearly plan",
            "share_with_lifetime_option": st.column_config.NumberColumn("Offer a lifetime purchase", format="percent"),
            "median_pricing_complaint_share": st.column_config.NumberColumn("Bad reviews about pricing", format="percent"),
            "mean_stars": st.column_config.NumberColumn("Average stars", format="%.2f"),
        },
    )


def render_distribution(apps: pd.DataFrame) -> None:
    st.subheader("Where Focus Bear sits")
    price_column = st.selectbox("Price", list(PRICE_COLUMNS), format_func=PRICE_COLUMNS.get)
    priced = apps.dropna(subset=[price_column])
    competitors, own = priced[~priced["is_focus_bear"]], priced[priced["is_focus_bear"]]
    chart = px.box(competitors.assign(Type=competitors["app_type"].map(display_type)), x=price_column, y="Type",
                   points="all", hover_name="title", labels={price_column: PRICE_COLUMNS[price_column], "Type": ""})
    for price in own[price_column]:
        chart.add_vline(x=price, line_dash="dash", annotation_text=FOCUS_BEAR_LABEL)
    chart.update_xaxes(type="log")
    chart.update_layout(height=520)
    st.plotly_chart(chart, width="stretch")
    if own.empty:
        st.caption(f"{FOCUS_BEAR_LABEL} has no price of this kind on record.")
        return
    cheaper_share = (competitors[price_column] < own[price_column].max()).mean()
    st.caption(f"{cheaper_share:.0%} of the {len(competitors):,} competitors with this price charge less than {FOCUS_BEAR_LABEL}.")


def render() -> None:
    st.title(TITLE)
    require(PRICING_APPS_CSV, BUILD_COMMAND)
    apps = load_csv(PRICING_APPS_CSV)
    known = apps[apps["pricing_model"] != MODEL_UNKNOWN]
    st.caption(
        "US prices from each app's store page. Monthly, yearly and lifetime prices come from the names of App Store "
        "purchases, so they exist only for App Store apps that name their plans; Google Play shows a price range "
        "only, and the Chrome Web Store shows no prices. Pricing complaints are the share of an app's classified "
        "1-2 star reviews that are mainly about price or paywalls."
    )
    models = known.loc[~known["is_focus_bear"], "pricing_model"].value_counts(normalize=True)
    st.dataframe(models.rename("Share of apps").rename_axis("Pricing model").reset_index(), hide_index=True,
                 column_config={"Share of apps": st.column_config.NumberColumn(format="percent")})
    render_by_type(load_csv(PRICING_BY_TYPE_CSV))
    render_distribution(known)
