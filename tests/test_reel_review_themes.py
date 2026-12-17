import pandas as pd

from etl.reel_review_themes import TOPIC, short_video_reviews

REVIEWS = pd.DataFrame({
    "app_key": ["play:blocker", "play:blocker", "play:other", "play:blocker"],
    "rating": [5, 1, 1, 3],
    "body": ["Blocks reels, saved me hours", "Shorts are back after the update", "reels everywhere", "nice timer"],
})
FINE = pd.DataFrame({"app_key": ["play:blocker", "play:other"], "in_app_content_blocking": [1, 0]})


def test_only_short_video_reviews_of_in_app_blockers_are_kept():
    assert short_video_reviews(REVIEWS, FINE)["body"].tolist() == ["Blocks reels, saved me hours", "Shorts are back after the update"]


def test_every_theme_is_in_the_prompt():
    assert all(theme in TOPIC.system_prompt for theme in TOPIC.themes)
