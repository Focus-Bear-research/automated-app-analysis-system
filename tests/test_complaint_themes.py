from etl.complaint_themes import PROMPT_VERSION, THEME_DISPLAY_NAMES, THEME_UNCERTAIN, THEMES

# Fingerprint of jev-1.16.0 + the "version 2" theme wording. The committed
# labels in data/curated/competitor_complaint_labels.csv were made with it, so
# this test failing means those labels are now stale and must be re-asked.
COMMITTED_LABELS_PROMPT_VERSION = "a555d8bf6077"


def test_every_theme_has_a_display_name():
    assert set(THEME_DISPLAY_NAMES) == set(THEMES) | {THEME_UNCERTAIN}


def test_prompt_version_still_matches_the_committed_labels():
    assert PROMPT_VERSION == COMMITTED_LABELS_PROMPT_VERSION
