import json

import pandas as pd
import pytest

from llm.app_taxonomy import (
    COL_APP_TYPE,
    COL_IN_SCOPE,
    AppType,
    ExtendedMechanism,
    build_user_prompt,
    classify_apps,
    parse_reply,
    with_earlier_labels,
)
from llm.llm_client import ChatReply, ChatRequest, LlmRequestError, ResponseCache
from llm.llm_json import LlmParseError
from llm.lyngs_coder import COL_ERROR, Listing

NO_MECHANISMS = {mechanism.value: False for mechanism in ExtendedMechanism}


def reply(app_type: str, **mechanisms: bool) -> str:
    return json.dumps({"reasoning": "because", COL_APP_TYPE: app_type, **NO_MECHANISMS, **mechanisms})


def test_reply_gives_type_scope_and_mechanism_flags():
    labels = parse_reply(reply("habit_routine", habit_building=True))
    assert labels[COL_APP_TYPE] == "habit_routine"
    assert labels[COL_IN_SCOPE] == 1
    assert labels["habit_building"] == 1
    assert labels["mood_journaling"] == 0


def test_not_relevant_apps_are_out_of_scope():
    assert parse_reply(reply(AppType.NOT_RELEVANT.value))[COL_IN_SCOPE] == 0


@pytest.mark.parametrize("bad_reply", [reply("spaceship"), json.dumps({COL_APP_TYPE: "adhd"}), "not json"])
def test_an_unknown_type_or_missing_flag_is_an_error(bad_reply):
    with pytest.raises(LlmParseError):
        parse_reply(bad_reply)


def test_prompt_carries_the_listing_and_store_category():
    prompt = build_user_prompt(Listing("a", "Calm", "guided meditation"), "Health & Fitness")
    assert "Title: Calm" in prompt
    assert "Store category: Health & Fitness" in prompt


def test_a_failed_call_leaves_labels_empty_and_records_the_error(tmp_path):
    def send(request: ChatRequest) -> ChatReply:
        if "Title: broken" in request.user_prompt:
            raise LlmRequestError("HTTP 400")
        return ChatReply(text=reply("meditation_wellbeing", mindfulness_relaxation=True), finish_reason="stop")

    apps = pd.DataFrame({"app_key": ["ok", "broken"], "title": ["ok", "broken"], "description": ["breathe", "x"],
                         "category": ["Health", "Tools"]})
    labelled = classify_apps(apps, "test-model", send, ResponseCache(tmp_path)).set_index("app_key")
    assert labelled.loc["ok", COL_APP_TYPE] == "meditation_wellbeing"
    assert labelled.loc["ok", "mindfulness_relaxation"] == 1
    assert pd.isna(labelled.loc["broken", COL_APP_TYPE])
    assert labelled.loc["broken", COL_ERROR] == "HTTP 400"


def test_prompt_includes_the_website_when_there_is_one():
    prompt = build_user_prompt(Listing("a", "Calm", "guided meditation", website_text="Sleep stories and breathing"), "Health")
    assert "Sleep stories and breathing" in prompt


def test_labels_of_apps_missing_from_a_rerun_are_kept(tmp_path):
    from llm.app_taxonomy import OUTPUT_COLUMNS

    earlier_csv = tmp_path / "app_taxonomy.csv"
    pd.DataFrame([{"app_key": "chatbot", "app_type": "not_relevant", "in_scope": 0}, {"app_key": "calm", "app_type": "other", "in_scope": 1}],
                 columns=OUTPUT_COLUMNS).to_csv(earlier_csv, index=False)
    rerun = pd.DataFrame([{"app_key": "calm", "app_type": "meditation_wellbeing", "in_scope": 1}], columns=OUTPUT_COLUMNS)
    merged = with_earlier_labels(rerun, earlier_csv).set_index("app_key")
    assert merged.loc["chatbot", "app_type"] == "not_relevant"
    assert merged.loc["calm", "app_type"] == "meditation_wellbeing"
    assert len(merged) == 2
