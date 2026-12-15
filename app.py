"""Focus Bear competitor review dashboard.

    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from dashboard.apps import render_sidebar_filters
from dashboard.data import data_as_of
from dashboard.navigation import PAGES

st.set_page_config(page_title="Focus Bear competitor reviews", page_icon="🐻", layout="wide")
st.sidebar.title("Focus Bear")
st.sidebar.caption("Competitor review analysis")
selected_page = st.sidebar.radio("Page", list(PAGES), label_visibility="collapsed")
render_sidebar_filters()
st.sidebar.caption(data_as_of())
PAGES[selected_page]()
