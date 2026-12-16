import json

import pandas as pd

from etl.reel_review_themes import (
    COL_STANCE,
    COL_THEMES,
    code_reviews,
    parse_reply,
    short_video_reviews,
    summarise,
)
from llm.llm_client import ChatReply, ChatRequest, ResponseCache

REVIEWS = pd.DataFrame({
    "app_key": ["play:blocker", "play:blocker", "play:other", "play:blocker"],
    "rating": [5, 1, 1, 3],
    "body": ["Blocks reels, saved me hours", "Shorts are back after the update", "reels everywhere", "nice timer"],
})
FINE = pd.DataFrame({"app_key": ["play:blocker", "play:other"], "in_app_content_blocking": [1, 0]})


def test_only_short_video_reviews_of_in_app_blockers_are_kept():
    assert short_video_reviews(REVIEWS, FINE)["body"].tolist() == ["Blocks reels, saved me hours", "Shorts are back after the update"]


def test_reply_keeps_known_themes_and_skips_reviews_without_a_valid_stance():
    reply = json.dumps({"0": {"stance": "positive", "themes": ["praise_time_saved", "invented"]},
                        "1": {"stance": "angry", "themes": []}})
    assert parse_reply(reply, pd.Index([0, 1])) == {0: ("positive", "praise_time_saved")}


def test_reviews_are_coded_in_batches_and_joined_back(tmp_path):
    selected = short_video_reviews(REVIEWS, FINE)

    def send(request: ChatRequest) -> ChatReply:
        return ChatReply(json.dumps({"0": {"stance": "positive", "themes": ["praise_time_saved"]},
                                     "1": {"stance": "negative", "themes": ["broke_after_update", "stops_working"]}}), "stop")

    coded = code_reviews(selected, "model", send, ResponseCache(tmp_path))
    assert coded[COL_STANCE].tolist() == ["positive", "negative"]
    assert coded[COL_THEMES].tolist() == ["praise_time_saved", "broke_after_update;stops_working"]


def test_summary_counts_themes_over_reviews_about_the_feature():
    coded = pd.DataFrame({"app_key": ["a", "a", "b", "b"], "rating": [5, 1, 2, 4],
                          COL_STANCE: ["positive", "negative", "negative", "not_about_feature"],
                          COL_THEMES: ["praise_time_saved", "stops_working", "stops_working;paywall", ""]})
    summary = summarise(coded).set_index("theme")
    assert summary.loc["stops_working", "reviews"] == 2
    assert summary.loc["stops_working", "share_of_reviews"] == 2 / 3
    assert summary.loc["stops_working", "share_of_unhappy_reviews"] == 1.0
    assert summary.loc["stops_working", "apps"] == 2
    assert "" not in summary.index
