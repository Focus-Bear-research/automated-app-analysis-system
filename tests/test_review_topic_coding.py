import json

import pandas as pd

from etl.review_topic_coding import COL_STANCE, COL_THEMES, ReviewTopic, code_reviews, parse_reply, summarise
from llm.llm_client import ChatReply, ChatRequest, ResponseCache

THEMES = {"good": "it is good", "broken": "it broke"}
TOPIC = ReviewTopic(name="test", system_prompt="system", themes=THEMES)


def test_reply_keeps_known_themes_and_skips_reviews_without_a_valid_stance():
    reply = json.dumps({"0": {"stance": "positive", "themes": ["good", "invented"]}, "1": {"stance": "angry", "themes": []}})
    assert parse_reply(reply, pd.Index([0, 1]), THEMES) == {0: ("positive", "good")}


def test_reviews_are_coded_and_joined_back_whatever_their_index(tmp_path):
    reviews = pd.DataFrame({"app_key": ["a", "b"], "rating": [5, 1], "body": ["nice", "broken"]}, index=[7, 9])

    def send(request: ChatRequest) -> ChatReply:
        return ChatReply(json.dumps({"0": {"stance": "positive", "themes": ["good"]}, "1": {"stance": "negative", "themes": ["broken"]}}), "stop")

    coded = code_reviews(reviews, TOPIC, "model", send, ResponseCache(tmp_path))
    assert coded[COL_STANCE].tolist() == ["positive", "negative"]
    assert coded[COL_THEMES].tolist() == ["good", "broken"]


def test_summary_counts_themes_over_reviews_about_the_topic():
    coded = pd.DataFrame({"app_key": ["a", "a", "b", "b"], "rating": [5, 1, 2, 4],
                          COL_STANCE: ["positive", "negative", "negative", "not_about_feature"],
                          COL_THEMES: ["good", "broken", "broken;good", ""]})
    summary = summarise(coded).set_index("theme")
    assert summary.loc["broken", "reviews"] == 2
    assert summary.loc["broken", "share_of_reviews"] == 2 / 3
    assert summary.loc["broken", "share_of_unhappy_reviews"] == 1.0
    assert summary.loc["broken", "apps"] == 2
