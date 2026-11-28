"""The dashboard's pages, in sidebar order."""

from __future__ import annotations

from dashboard.pages import (
    competitors,
    complaints,
    features,
    neurodivergent,
    overview,
    sentiment,
    summary,
    survivorship,
)

PAGE_MODULES = (summary, overview, competitors, sentiment, complaints, neurodivergent, features, survivorship)
PAGES = {module.TITLE: module.render for module in PAGE_MODULES}
