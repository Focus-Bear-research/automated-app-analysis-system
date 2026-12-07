import pytest
from botocore.exceptions import ClientError, NoCredentialsError

from llm import llm_client
from llm.llm_client import (
    FINISH_REASON_LENGTH,
    PROVIDER_OPENAI,
    ChatReply,
    ChatRequest,
    LlmRequestError,
    LlmTransientError,
    TokenMeter,
    build_converse_arguments,
    make_bedrock_sender,
    make_sender,
)

CLAUDE_REQUEST = ChatRequest("us.anthropic.claude-sonnet-4-6", "system text", "user text")
NOVA_REQUEST = ChatRequest("us.amazon.nova-2-lite-v1:0", "system text", "user text")
OPERATION = "Converse"


def converse_response(text: str, stop_reason: str = "end_turn") -> dict:
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": stop_reason,
        "usage": {"inputTokens": 120, "outputTokens": 30},
    }


def client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "x"}}, OPERATION)


class FakeBedrock:
    """Returns or raises each queued outcome in turn."""

    def __init__(self, *outcomes) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []

    def converse(self, **arguments):
        self.calls.append(arguments)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(llm_client, "BACKOFF_MULTIPLIER_SECONDS", 0)


def test_request_is_sent_in_converse_shape():
    arguments = build_converse_arguments(CLAUDE_REQUEST)
    assert arguments["modelId"] == CLAUDE_REQUEST.model
    assert arguments["system"] == [{"text": "system text"}]
    assert arguments["messages"] == [{"role": "user", "content": [{"text": "user text"}]}]


def test_temperature_is_pinned_only_for_models_that_accept_it():
    assert "temperature" not in build_converse_arguments(CLAUDE_REQUEST)["inferenceConfig"]
    assert build_converse_arguments(NOVA_REQUEST)["inferenceConfig"]["temperature"] == 0.0


def test_reply_carries_text_and_token_counts():
    reply = make_bedrock_sender(FakeBedrock(converse_response('{"a": 1}')))(CLAUDE_REQUEST)
    assert reply == ChatReply(text='{"a": 1}', finish_reason="end_turn", input_tokens=120, output_tokens=30)


def test_hitting_the_output_limit_is_reported_as_truncation():
    reply = make_bedrock_sender(FakeBedrock(converse_response("{", stop_reason="max_tokens")))(CLAUDE_REQUEST)
    assert reply.finish_reason == FINISH_REASON_LENGTH


def test_throttling_is_retried_until_it_succeeds():
    client = FakeBedrock(client_error("ThrottlingException"), client_error("ServiceUnavailableException"),
                         converse_response("{}"))
    assert make_bedrock_sender(client)(CLAUDE_REQUEST).text == "{}"
    assert len(client.calls) == 3


def test_persistent_throttling_gives_up_with_a_transient_error():
    client = FakeBedrock(*[client_error("ThrottlingException")] * llm_client.MAX_ATTEMPTS)
    with pytest.raises(LlmTransientError):
        make_bedrock_sender(client)(CLAUDE_REQUEST)


def test_access_denied_is_not_retried():
    client = FakeBedrock(client_error("AccessDeniedException"))
    with pytest.raises(LlmRequestError, match="AccessDeniedException"):
        make_bedrock_sender(client)(CLAUDE_REQUEST)
    assert len(client.calls) == 1


def test_missing_credentials_point_to_sso_login():
    with pytest.raises(LlmRequestError, match="aws sso login"):
        make_bedrock_sender(FakeBedrock(NoCredentialsError()))(CLAUDE_REQUEST)


def test_malformed_response_is_a_request_error():
    with pytest.raises(LlmRequestError):
        make_bedrock_sender(FakeBedrock({"stopReason": "end_turn"}))(CLAUDE_REQUEST)


def test_openai_provider_without_a_key_exits(monkeypatch):
    monkeypatch.delenv(llm_client.API_KEY_ENV_VAR, raising=False)
    with pytest.raises(SystemExit):
        make_sender(PROVIDER_OPENAI, llm_client.DEFAULT_BASE_URL)


def test_meter_counts_only_calls_that_reach_the_provider(tmp_path):
    meter = TokenMeter(make_bedrock_sender(FakeBedrock(converse_response("{}"))))
    cache = llm_client.ResponseCache(tmp_path)
    llm_client.complete(CLAUDE_REQUEST, meter, cache)
    cached = llm_client.complete(CLAUDE_REQUEST, meter, cache)
    assert (meter.calls, meter.input_tokens, meter.output_tokens) == (1, 120, 30)
    assert cached.input_tokens == 120
    assert "1 paid calls" in meter.summary()
