"""Every dashboard page renders from the committed tables without raising."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from dashboard.navigation import PAGES

APP_SCRIPT = Path(__file__).resolve().parents[1] / "app.py"
RENDER_TIMEOUT_SECONDS = 60


@pytest.mark.parametrize("page_title", list(PAGES))
def test_page_renders(page_title):
    dashboard = AppTest.from_file(str(APP_SCRIPT), default_timeout=RENDER_TIMEOUT_SECONDS).run()
    dashboard.sidebar.radio[0].set_value(page_title).run()
    assert not dashboard.exception, [error.value for error in dashboard.exception]
    assert dashboard.title[0].value == page_title
    assert not dashboard.warning, [warning.value for warning in dashboard.warning]
