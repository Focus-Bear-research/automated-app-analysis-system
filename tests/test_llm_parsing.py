import json

import httpx
import pandas as pd
import pytest

from llm import feature_llm, llm_client
from llm.feature_llm import AppContext, judge_reply, label_app, load_llm_features, run_labelling
from llm.feature_registry import ALL_FEATURES, LlmStatus
from llm.llm_client import ChatReply, ChatRequest, LlmTransientError, ResponseCache
from llm.llm_json import LlmParseError, extract_json_object

APP_TEXT = "Forest helps you stay focused. Block distracting apps with one tap. Includes a Pomodoro timer."
CONTEXT = AppContext(app_key="play:forest", title="Forest", description=APP_TEXT, website_excerpt="", reviews=())
TAXONOMY = feature_llm.load_taxonomy(feature_llm.DEFAULT_TAXONOMY_PATH)
MODEL = "test-model"
PRESENT_FEATURES = {"blocking": "Block distracting apps", "pomodoro": "a Pomodoro timer"}


def full_reply(overrides: dict | None = None) -> str:
    features = {name: {"present": False, "evidence": "", "confidence": 0.8} for name in ALL_FEATURES}
    for name, quote in PRESENT_FEATURES.items():
        features[name] = {"present": True, "evidence": quote, "confidence": 0.9}
    features.update(overrides or {})
    return json.dumps({"features": features})


class FakeSender:
    """Stands in for the HTTP sender; records how often it was called."""

    def __init__(self, reply_text: str = "", finish_reason: str = "stop", error: Exception | None = None):
        self.reply = ChatReply(text=reply_text, finish_reason=finish_reason)
        self.error = error
        self.calls = 0

    def __call__(self, request: ChatRequest) -> ChatReply:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.reply


# ---- tolerant JSON extraction -------------------------------------------------

@pytest.mark.parametrize(
    "reply",
    [
        '{"a": 1, "b": [1, 2]}',
        '```json\n{"a": 1, "b": [1, 2]}\n```',
        'Sure! Here is the JSON you asked for:\n{"a": 1, "b": [1, 2]}\nLet me know if you need more.',
        '{"a": 1, "b": [1, 2,],}',
        '```\n{"a": 1,\n "b": [1, 2],\n}\n``` trailing prose with a } brace',
    ],
)
def test_messy_replies_parse_to_the_same_object(reply):
    assert extract_json_object(reply) == {"a": 1, "b": [1, 2]}


def test_braces_and_commas_inside_strings_are_left_alone():
    reply = 'Result: {"evidence": "use {tags}, lists,] and \\"quotes\\"", "ok": true,}'
    assert extract_json_object(reply) == {"evidence": 'use {tags}, lists,] and "quotes"', "ok": True}


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "I could not find any features.",
        '{"features": {"blocking": {"present": true, "evidence": "Block distr',
        "[1, 2, 3]",
        "{not json at all}",
    ],
)
def test_unparseable_or_truncated_replies_raise(reply):
    with pytest.raises(LlmParseError):
        extract_json_object(reply)


# ---- judgements ---------------------------------------------------------------

def test_present_needs_a_quote_that_occurs_in_the_app_text():
    judgements = judge_reply(full_reply(), APP_TEXT)
    assert judgements["blocking"].status is LlmStatus.PRESENT
    assert judgements["blocking"].flag == 1
    assert judgements["timer"].status is LlmStatus.ABSENT
    assert judgements["timer"].flag == 0


def test_asserted_feature_without_evidence_is_dropped_to_unverified():
    reply = full_reply({"rewards": {"present": True, "evidence": "", "confidence": 0.9}})
    judgement = judge_reply(reply, APP_TEXT)["rewards"]
    assert judgement.status is LlmStatus.UNVERIFIED
    assert judgement.flag is None


def test_invented_quote_is_unverified_not_present():
    reply = full_reply({"rewards": {"present": True, "evidence": "earn coins for every session", "confidence": 0.9}})
    assert judge_reply(reply, APP_TEXT)["rewards"].status is LlmStatus.UNVERIFIED


def test_quote_matching_ignores_case_whitespace_and_ellipsis():
    reply = full_reply({"blocking": {"present": True, "evidence": "block  distracting apps ... pomodoro TIMER", "confidence": 1}})
    assert judge_reply(reply, APP_TEXT)["blocking"].status is LlmStatus.PRESENT


def test_feature_missing_from_reply_is_an_error_not_absent():
    features = json.loads(full_reply())["features"]
    del features["timer"]
    judgement = judge_reply(json.dumps({"features": features}), APP_TEXT)["timer"]
    assert judgement.status is LlmStatus.ERROR
    assert judgement.flag is None


def test_non_boolean_present_is_an_error():
    reply = full_reply({"timer": {"present": "maybe", "evidence": "", "confidence": 0.5}})
    assert judge_reply(reply, APP_TEXT)["timer"].status is LlmStatus.ERROR


def test_list_shaped_features_are_accepted():
    as_list = [{"name": name, **answer} for name, answer in json.loads(full_reply())["features"].items()]
    judgements = judge_reply(json.dumps({"features": as_list}), APP_TEXT)
    assert judgements["pomodoro"].status is LlmStatus.PRESENT


def test_reply_without_features_key_raises():
    with pytest.raises(LlmParseError):
        judge_reply('{"blocking": true}', APP_TEXT)


# ---- failures are errors, never "absent" ---------------------------------------

@pytest.mark.parametrize(
    "sender",
    [
        FakeSender(error=LlmTransientError("HTTP 429")),
        FakeSender(reply_text='{"features": {"blocking": {"present": tr', finish_reason="length"),
        FakeSender(reply_text="Sorry, I cannot help with that."),
    ],
)
def test_failed_call_yields_error_rows_for_every_feature(sender, tmp_path):
    judgements = label_app(CONTEXT, TAXONOMY, MODEL, sender, ResponseCache(tmp_path))
    assert set(judgements) == set(ALL_FEATURES)
    assert all(judgement.status is LlmStatus.ERROR for judgement in judgements.values())
    assert all(judgement.flag is None for judgement in judgements.values())


def test_truncated_reply_is_not_cached(tmp_path):
    sender = FakeSender(reply_text='{"features": {', finish_reason="length")
    label_app(CONTEXT, TAXONOMY, MODEL, sender, ResponseCache(tmp_path))
    assert list(tmp_path.iterdir()) == []


# ---- cache ------------------------------------------------------------------------

def test_second_run_is_served_from_the_cache(tmp_path):
    cache = ResponseCache(tmp_path)
    sender = FakeSender(reply_text=full_reply())
    first = label_app(CONTEXT, TAXONOMY, MODEL, sender, cache)
    second = label_app(CONTEXT, TAXONOMY, MODEL, sender, cache)
    assert sender.calls == 1
    assert first == second


def test_cache_key_depends_on_model_and_prompt():
    base = ChatRequest(model="m1", system_prompt="s", user_prompt="u")
    assert base.cache_key() == ChatRequest(model="m1", system_prompt="s", user_prompt="u").cache_key()
    assert base.cache_key() != ChatRequest(model="m2", system_prompt="s", user_prompt="u").cache_key()
    assert base.cache_key() != ChatRequest(model="m1", system_prompt="s", user_prompt="u2").cache_key()


# ---- retries ----------------------------------------------------------------------

def make_response(status_code: int, payload: dict) -> httpx.Response:
    return httpx.Response(status_code, json=payload, request=httpx.Request("POST", "https://example.invalid"))


def test_rate_limit_is_retried_then_succeeds(monkeypatch):
    responses = [
        make_response(429, {"error": "slow down"}),
        make_response(503, {"error": "overloaded"}),
        make_response(200, {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}),
    ]
    calls = []

    def fake_post(url, **kwargs):
        calls.append(kwargs["json"])
        return responses[len(calls) - 1]

    monkeypatch.setattr(llm_client.httpx, "post", fake_post)
    monkeypatch.setattr(llm_client, "BACKOFF_MULTIPLIER_SECONDS", 0)
    send = llm_client.make_http_sender(api_key="test-key", base_url="https://example.invalid")
    reply = send(ChatRequest(model=MODEL, system_prompt="s", user_prompt="u"))
    assert reply == ChatReply(text="{}", finish_reason="stop")
    assert len(calls) == 3
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert calls[0]["model"] == MODEL


def test_persistent_rate_limit_gives_up_with_a_transient_error(monkeypatch):
    monkeypatch.setattr(llm_client.httpx, "post", lambda url, **kwargs: make_response(429, {}))
    monkeypatch.setattr(llm_client, "BACKOFF_MULTIPLIER_SECONDS", 0)
    send = llm_client.make_http_sender(api_key="test-key", base_url="https://example.invalid")
    with pytest.raises(LlmTransientError):
        send(ChatRequest(model=MODEL, system_prompt="s", user_prompt="u"))


def test_bad_request_is_not_retried(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append(url)
        return make_response(401, {"error": "bad key"})

    monkeypatch.setattr(llm_client.httpx, "post", fake_post)
    send = llm_client.make_http_sender(api_key="bad", base_url="https://example.invalid")
    with pytest.raises(llm_client.LlmRequestError):
        send(ChatRequest(model=MODEL, system_prompt="s", user_prompt="u"))
    assert len(calls) == 1


# ---- resume ------------------------------------------------------------------------

def test_resume_appends_and_only_relabels_failed_apps(tmp_path):
    out_csv = tmp_path / "features_llm.csv"
    cache = ResponseCache(tmp_path / "cache")
    first_app = CONTEXT
    second_app = AppContext(app_key="ios:2", title="Other", description=APP_TEXT + " v2", website_excerpt="", reviews=())

    run_labelling([first_app], TAXONOMY, MODEL, FakeSender(reply_text=full_reply()), cache, out_csv, resume=False)
    run_labelling([second_app], TAXONOMY, MODEL, FakeSender(error=LlmTransientError("down")), cache, out_csv, resume=True)

    retry_sender = FakeSender(reply_text=full_reply())
    run_labelling([first_app, second_app], TAXONOMY, MODEL, retry_sender, cache, out_csv, resume=True)

    assert retry_sender.calls == 1  # only the app that errored
    raw = pd.read_csv(out_csv)
    assert len(raw) == 3 * len(ALL_FEATURES)  # nothing was overwritten
    latest = load_llm_features(out_csv)
    assert len(latest) == 2 * len(ALL_FEATURES)
    assert (latest["llm_status"] != LlmStatus.ERROR.value).all()


def test_without_resume_the_output_starts_fresh(tmp_path):
    out_csv = tmp_path / "features_llm.csv"
    cache = ResponseCache(tmp_path / "cache")
    for _ in range(2):
        run_labelling([CONTEXT], TAXONOMY, MODEL, FakeSender(reply_text=full_reply()), cache, out_csv, resume=False)
    assert len(pd.read_csv(out_csv)) == len(ALL_FEATURES)


# ---- prompt -------------------------------------------------------------------------

def test_prompt_lists_every_registry_feature_and_fences_app_text():
    prompt = feature_llm.build_user_prompt(TAXONOMY, CONTEXT)
    assert all(f"- {feature}:" in prompt for feature in ALL_FEATURES)
    assert prompt.index(feature_llm.APP_TEXT_OPEN) < prompt.index(APP_TEXT) < prompt.index(feature_llm.APP_TEXT_CLOSE)
