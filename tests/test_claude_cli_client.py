import json

import pytest

from llm.llm_client import (
    CLAUDE_CLI_IMAGE_TOOL,
    CLAUDE_CLI_ISOLATION_FLAGS,
    ChatReply,
    ChatRequest,
    LlmTransientError,
    build_claude_cli_command,
    claude_cli_input,
    parse_claude_cli_output,
    stage_images,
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


def test_a_request_with_images_is_allowed_only_the_read_tool(tmp_path):
    image = tmp_path / "0.jpg"
    image.write_bytes(b"image")
    command = build_claude_cli_command(ChatRequest("claude-sonnet-5-5", "system prompt", "user prompt", (image,)))
    assert command[command.index("--tools") + 1] == CLAUDE_CLI_IMAGE_TOOL
    assert command[command.index("--allowedTools") + 1] == CLAUDE_CLI_IMAGE_TOOL


def test_images_are_copied_next_to_the_call_and_named_in_the_prompt(tmp_path):
    image = tmp_path / "source" / "0.jpg"
    image.parent.mkdir()
    image.write_bytes(b"image")
    request = ChatRequest("claude-sonnet-5-5", "system prompt", "user prompt", (image,))
    staged = stage_images(request.image_paths, tmp_path)
    assert staged == [tmp_path / "screenshot_1.jpg"]
    assert staged[0].read_bytes() == b"image"
    prompt = claude_cli_input(request, staged)
    assert prompt.startswith("user prompt")
    assert str(staged[0]) in prompt


def test_the_prompt_is_unchanged_without_images():
    assert claude_cli_input(REQUEST, []) == "user prompt"


def test_cache_key_changes_with_the_image_contents_but_not_without_images(tmp_path):
    image = tmp_path / "0.jpg"
    image.write_bytes(b"first")
    with_image = ChatRequest("m", "s", "u", (image,))
    first_key = with_image.cache_key()
    assert first_key != ChatRequest("m", "s", "u").cache_key()
    image.write_bytes(b"second")
    assert with_image.cache_key() != first_key
