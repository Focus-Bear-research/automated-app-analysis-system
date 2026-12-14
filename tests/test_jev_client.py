import pytest

from llm.jev_client import (
    JevCache,
    JevReply,
    JevRequest,
    ask_jev,
    confidence,
    make_jev_asker,
    parse_jev_response,
)
from llm.llm_client import LlmRequestError

REQUEST = JevRequest(model="test-jev", state={"tool": "a site blocker"}, questions={"blocks": "Does it block sites?"})
RESPONSE = {"model": "test-jev", "answers": {"blocks": {"type": "noul", "noul": 0.9}},
            "usage": {"input_tokens": 40, "output_tokens": 3}}


def test_body_sends_each_question_as_a_yes_no_question():
    assert REQUEST.body() == {
        "state": {"tool": "a site blocker"},
        "model": "test-jev",
        "questions": {"blocks": {"type": "noul", "instructions": "Does it block sites?"}},
    }


def test_response_gives_the_yes_probability_and_tokens():
    assert parse_jev_response(RESPONSE, REQUEST) == JevReply({"blocks": 0.9}, input_tokens=40)


@pytest.mark.parametrize("payload", [
    {"answers": {}, "usage": {"input_tokens": 1}},
    {"answers": {"blocks": {"noul": "high"}}, "usage": {"input_tokens": 1}},
    {"answers": {"blocks": {"noul": 1.4}}, "usage": {"input_tokens": 1}},
    {"answers": {"blocks": {"noul": 0.9}}},
    "not json",
])
def test_a_malformed_response_is_an_error_not_an_answer(payload):
    with pytest.raises(LlmRequestError):
        parse_jev_response(payload, REQUEST)


def test_confidence_is_the_distance_from_a_coin_flip():
    assert confidence(0.5) == 0
    assert confidence(1.0) == 1
    assert confidence(0.25) == pytest.approx(0.5)


def test_a_cached_reply_is_not_asked_again(tmp_path):
    asked: list[JevRequest] = []

    def ask(request: JevRequest) -> JevReply:
        asked.append(request)
        return JevReply({"blocks": 0.9}, input_tokens=40)

    cache = JevCache(tmp_path)
    assert ask_jev(REQUEST, ask, cache) == ask_jev(REQUEST, ask, cache)
    assert len(asked) == 1


def test_a_missing_key_fails_before_any_call():
    with pytest.raises(LlmRequestError):
        make_jev_asker("")
