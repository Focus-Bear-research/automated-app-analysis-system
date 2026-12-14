import json

import pytest

from llm.llm_client import (
    CLAUDE_CLI_ISOLATION_FLAGS,
    ChatReply,
    ChatRequest,
    LlmTransientError,
    build_claude_cli_command,
    parse_claude_cli_output,
)

REQUEST = ChatRequest("claude-sonnet-5-5", "system prompt", "user prompt")


def test_command_carries_the_model_and_system_prompt_and_isolates_the_call():
    command = build_claude_cli_command(REQUEST)
    assert command[command.index("--model") + 1] == "claude-sonnet-5-5"
    assert command[command.index("--system-prompt") + 1] == "system prompt"
    assert command[command.index("--tools") + 1] == ""
    assert command[-len(CLAUDE_CLI_ISOLATION_FLAGS):] == list(CLAUDE_CLI_ISOLATION_FLAGS)
    assert "user prompt" not in command


def test_output_gives_the_reply_and_counts_cached_input_tokens():
    stdout = json.dumps({"is_error": False, "result": '{"ok": true}',
                         "usage": {"input_tokens": 2, "cache_creation_input_tokens": 600, "output_tokens": 30}})
    assert parse_claude_cli_output(stdout) == ChatReply('{"ok": true}', "stop", input_tokens=602, output_tokens=30)


@pytest.mark.parametrize("stdout", ["", "not json", json.dumps({"is_error": True, "result": "rate limited"}), json.dumps({"result": "x"})])
def test_an_error_or_unreadable_output_is_retryable(stdout):
    with pytest.raises(LlmTransientError):
        parse_claude_cli_output(stdout)
