import pandas as pd

from etl.stats_review_themes import TOPIC, stats_reviews

REVIEWS = pd.DataFrame({
    "app_key": ["play:habit", "play:habit", "play:habit", "play:junk", "play:habit"],
    "rating": [5, 2, 4, 5, 3],
    "body": ["Love the weekly stats", "I reported a bug", "screen time report is wrong", "great charts", "my browsing history"],
})
TAXONOMY = pd.DataFrame({"app_key": ["play:habit", "play:junk"], "app_type": ["habit_routine", "not_relevant"]})


def test_stats_mentions_of_relevant_apps_are_kept_but_bug_reports_are_not():
    selected = stats_reviews(REVIEWS, TAXONOMY)
    assert selected["body"].tolist() == ["Love the weekly stats", "screen time report is wrong"]
    assert selected["app_type"].tolist() == ["habit_routine", "habit_routine"]


def test_every_theme_is_in_the_prompt():
    assert all(theme in TOPIC.system_prompt for theme in TOPIC.themes)
