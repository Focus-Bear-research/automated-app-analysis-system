"""The dashboard's pages, in sidebar order."""

from __future__ import annotations

from dashboard.pages import (
    competitors,
    complaints,
    features,
    focus_bear,
    neurodivergent,
    overview,
    pricing,
    sentiment,
    summary,
    survivorship,
)

PAGE_MODULES = (summary, focus_bear, overview, competitors, pricing, sentiment, complaints, neurodivergent, features, survivorship)
PAGES = {module.TITLE: module.render for module in PAGE_MODULES}
