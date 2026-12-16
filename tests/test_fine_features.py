import json

import pandas as pd
import pytest

from llm.fine_features import (
    COL_EVIDENCE,
    COL_SCREENSHOTS_SEEN,
    FEATURE_SPECS,
    REVIEW_RECOMMENDED,
    SYSTEM_PROMPT,
    FineFeature,
    label_apps,
    parse_reply,
)
from llm.llm_client import ChatReply, ChatRequest, LlmRequestError, ResponseCache
from llm.llm_json import LlmParseError
from llm.lyngs_coder import COL_ERROR
from scrapers.screenshots import app_directory

APPS = pd.DataFrame({"app_key": ["play:a", "play:b"], "title": ["A", "B"], "description": ["blocks shorts", "a timer"]})


def reply(**present: str) -> str:
    return json.dumps({feature.value: {"present": feature.value in present, "evidence": present.get(feature.value, ""),
                                       "source": "listing" if feature.value in present else ""} for feature in FineFeature})


def test_every_feature_is_defined_and_in_the_prompt():
    assert set(FEATURE_SPECS) == set(FineFeature)
    assert all(feature.value in SYSTEM_PROMPT for feature in FineFeature)


def test_how_an_app_blocks_is_not_counted_as_a_review_recommendation():
    assert FineFeature.CROSS_DEVICE_BLOCKING in REVIEW_RECOMMENDED
    assert FineFeature.IN_APP_CONTENT_BLOCKING in REVIEW_RECOMMENDED
    assert FineFeature.STRICT_MODE not in REVIEW_RECOMMENDED


def test_reply_gives_a_flag_per_feature_and_evidence_for_the_present_ones():
    labels = parse_reply(reply(in_app_content_blocking="Hide YouTube Shorts"))
    assert labels["in_app_content_blocking"] == 1
    assert labels["cross_device_blocking"] == 0
    assert json.loads(labels[COL_EVIDENCE]) == {"in_app_content_blocking": {"evidence": "Hide YouTube Shorts", "source": "listing"}}


@pytest.mark.parametrize("bad_reply", ["not json", json.dumps({"cross_device_blocking": {"present": "yes"}}),
                                       json.dumps({"cross_device_blocking": True})])
def test_a_missing_or_malformed_flag_is_an_error(bad_reply):
    with pytest.raises(LlmParseError):
        parse_reply(bad_reply)


def test_screenshots_are_sent_with_the_listing_and_counted(tmp_path):
    directory = app_directory("play:a", tmp_path / "shots")
    directory.mkdir(parents=True)
    (directory / "0.jpg").write_bytes(b"image")
    requests: list[ChatRequest] = []

    def send(request: ChatRequest) -> ChatReply:
        requests.append(request)
        return ChatReply(reply(), "stop")

    labelled = label_apps(APPS, "model", send, ResponseCache(tmp_path / "cache"), screenshot_dir=tmp_path / "shots")
    assert labelled.set_index("app_key")[COL_SCREENSHOTS_SEEN].to_dict() == {"play:a": 1, "play:b": 0}
    assert {request.image_paths for request in requests} == {(directory / "0.jpg",), ()}


def test_a_failed_call_leaves_the_flags_empty_and_records_the_error(tmp_path):
    def send(request: ChatRequest) -> ChatReply:
        raise LlmRequestError("no login")

    labelled = label_apps(APPS, "model", send, ResponseCache(tmp_path))
    assert labelled[COL_ERROR].tolist() == ["no login", "no login"]
    assert labelled["strict_mode"].isna().all()
