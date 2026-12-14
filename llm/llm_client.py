"""Chat client for AWS Bedrock (default) or an OpenAI-compatible API, with
retries and an on-disk cache.

Bedrock calls go through the Converse API with the standard AWS credential
chain (set ``AWS_PROFILE`` and run ``aws sso login``), so no API key is stored.

Every successful raw reply is cached under a hash of (model, system prompt,
user prompt). Re-running the pipeline on unchanged inputs therefore costs
nothing and reproduces the same labels, and a parsing fix can be replayed over
old replies without calling the API again.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

# Pinned snapshot, not the floating "gpt-4.1-mini" alias, so labels do not
# drift when the provider updates the alias.
DEFAULT_MODEL = "gpt-4.1-mini-2025-04-14"
PROVIDER_BEDROCK = "bedrock"
PROVIDER_OPENAI = "openai"
# The local Claude Code CLI in print mode: uses the machine's Claude login, so
# it needs no API key and bills the Claude plan, not an API account.
PROVIDER_CLAUDE_CLI = "claude-cli"
PROVIDERS: tuple[str, ...] = (PROVIDER_BEDROCK, PROVIDER_OPENAI, PROVIDER_CLAUDE_CLI)
DEFAULT_PROVIDER = PROVIDER_BEDROCK
# Cross-region inference profile, as used by the systematic-review pipeline.
DEFAULT_BEDROCK_MODEL = "us.anthropic.claude-sonnet-4-6"
DEFAULT_CLAUDE_CLI_MODEL = "claude-sonnet-5-5"
DEFAULT_MODEL_BY_PROVIDER: dict[str, str] = {
    PROVIDER_BEDROCK: DEFAULT_BEDROCK_MODEL,
    PROVIDER_OPENAI: DEFAULT_MODEL,
    PROVIDER_CLAUDE_CLI: DEFAULT_CLAUDE_CLI_MODEL,
}
CLAUDE_CLI_EXECUTABLE = "claude"
CLAUDE_CLI_EFFORT = "high"
CLAUDE_CLI_TIMEOUT_SECONDS = 900.0
# No tools, no user or project settings and no MCP servers: the call must carry
# only the two prompts, or CLAUDE.md files and memories would leak into coding.
CLAUDE_CLI_ISOLATION_FLAGS: tuple[str, ...] = (
    "--tools", "", "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence", "--output-format", "json",
)
BEDROCK_REGION_ENV_VAR = "AWS_REGION"
DEFAULT_BEDROCK_REGION = "us-east-1"
BEDROCK_SERVICE = "bedrock-runtime"
# Newer Anthropic models reject a temperature; other families default to a
# high one, so they are pinned to TEMPERATURE.
BEDROCK_NO_TEMPERATURE_MARKER = "anthropic."
BEDROCK_STOP_REASON_MAX_TOKENS = "max_tokens"
BEDROCK_TRANSIENT_ERROR_CODES: frozenset[str] = frozenset({
    "ThrottlingException", "ServiceUnavailableException", "ModelTimeoutException", "InternalServerException",
    "ModelNotReadyException",
})
API_KEY_ENV_VAR = "OPENAI_API_KEY"
BASE_URL_ENV_VAR = "OPENAI_BASE_URL"
DEFAULT_BASE_URL = "https://api.openai.com"
CHAT_COMPLETIONS_PATH = "/v1/chat/completions"
DEFAULT_CACHE_DIR = Path("data/cache/llm_responses")

TEMPERATURE = 0.0
# Best-effort determinism on providers that honour it.
SEED = 20260101
# 24 features x (flag + short quote) fits comfortably; the old limit of 400
# truncated replies mid-JSON.
MAX_OUTPUT_TOKENS = 3000
# Reasoning models reject a temperature and spend output tokens on thinking
# before the answer, so they get their own limit and no sampling settings.
REASONING_MODEL_PREFIXES: tuple[str, ...] = ("gpt-5", "gpt-6", "o3")
MAX_REASONING_OUTPUT_TOKENS = 12000
REQUEST_TIMEOUT_SECONDS = 120.0

MAX_ATTEMPTS = 5
BACKOFF_MULTIPLIER_SECONDS = 2.0
BACKOFF_MAX_SECONDS = 60.0
HTTP_TOO_MANY_REQUESTS = 429
HTTP_SERVER_ERROR_MIN = 500

FINISH_REASON_LENGTH = "length"
RESPONSE_FORMAT_JSON = {"type": "json_object"}
CACHE_FILE_SUFFIX = ".json"


class LlmTransientError(RuntimeError):
    """Worth retrying: rate limit, server error or network failure."""


class LlmRequestError(RuntimeError):
    """Not worth retrying: bad request, bad key, malformed API response."""


class LlmTruncatedError(RuntimeError):
    """The model hit the output-token limit, so the reply is incomplete."""


@dataclass(frozen=True)
class ChatRequest:
    model: str
    system_prompt: str
    user_prompt: str

    def cache_key(self) -> str:
        payload = json.dumps([self.model, self.system_prompt, self.user_prompt], ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ChatReply:
    text: str
    finish_reason: str
    input_tokens: int = 0
    output_tokens: int = 0


SendChat = Callable[[ChatRequest], ChatReply]


def read_api_key() -> str:
    return os.environ.get(API_KEY_ENV_VAR, "")


def read_base_url() -> str:
    return os.environ.get(BASE_URL_ENV_VAR, DEFAULT_BASE_URL)


class ResponseCache:
    """One JSON file per request hash."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}{CACHE_FILE_SUFFIX}"

    def get(self, request: ChatRequest) -> ChatReply | None:
        path = self._path(request.cache_key())
        if not path.exists():
            return None
        stored = json.loads(path.read_text(encoding="utf-8"))
        return ChatReply(text=stored["text"], finish_reason=stored["finish_reason"],
                         input_tokens=stored.get("input_tokens", 0), output_tokens=stored.get("output_tokens", 0))

    def put(self, request: ChatRequest, reply: ChatReply) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        record = {"model": request.model, **asdict(reply)}
        self._path(request.cache_key()).write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")


def is_reasoning_model(model: str) -> bool:
    return model.startswith(REASONING_MODEL_PREFIXES)


def build_payload(request: ChatRequest) -> dict[str, object]:
    payload: dict[str, object] = {
        "model": request.model,
        "messages": [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": request.user_prompt},
        ],
        "response_format": RESPONSE_FORMAT_JSON,
    }
    if is_reasoning_model(request.model):
        return {**payload, "max_completion_tokens": MAX_REASONING_OUTPUT_TOKENS}
    return {**payload, "temperature": TEMPERATURE, "seed": SEED, "max_tokens": MAX_OUTPUT_TOKENS}


def is_transient_status(status_code: int) -> bool:
    return status_code == HTTP_TOO_MANY_REQUESTS or status_code >= HTTP_SERVER_ERROR_MIN


def parse_api_response(response: httpx.Response) -> ChatReply:
    if is_transient_status(response.status_code):
        raise LlmTransientError(f"HTTP {response.status_code}")
    if response.is_error:
        raise LlmRequestError(f"HTTP {response.status_code}: {response.text[:200]}")
    try:
        body = response.json()
        choice = body["choices"][0]
        usage = body.get("usage") or {}
        return ChatReply(text=choice["message"]["content"] or "", finish_reason=choice.get("finish_reason") or "",
                         input_tokens=usage.get("prompt_tokens", 0), output_tokens=usage.get("completion_tokens", 0))
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise LlmRequestError(f"unexpected API response shape: {error}") from error


def post_chat_once(request: ChatRequest, api_key: str, base_url: str) -> ChatReply:
    url = base_url.rstrip("/") + CHAT_COMPLETIONS_PATH
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        response = httpx.post(url, headers=headers, json=build_payload(request), timeout=REQUEST_TIMEOUT_SECONDS)
    except httpx.TransportError as error:
        raise LlmTransientError(f"network error: {error}") from error
    return parse_api_response(response)


def retry_transient_failures() -> Retrying:
    return Retrying(
        retry=retry_if_exception_type(LlmTransientError),
        wait=wait_exponential(multiplier=BACKOFF_MULTIPLIER_SECONDS, max=BACKOFF_MAX_SECONDS),
        stop=stop_after_attempt(MAX_ATTEMPTS),
        reraise=True,
    )


def make_http_sender(api_key: str, base_url: str) -> SendChat:
    """A sender that retries transient failures with exponential backoff."""
    retrying = retry_transient_failures()

    def send(request: ChatRequest) -> ChatReply:
        return retrying(post_chat_once, request, api_key, base_url)

    return send


def build_converse_arguments(request: ChatRequest) -> dict[str, Any]:
    inference_config: dict[str, Any] = {"maxTokens": MAX_OUTPUT_TOKENS}
    if BEDROCK_NO_TEMPERATURE_MARKER not in request.model:
        inference_config["temperature"] = TEMPERATURE
    return {
        "modelId": request.model,
        "system": [{"text": request.system_prompt}],
        "messages": [{"role": "user", "content": [{"text": request.user_prompt}]}],
        "inferenceConfig": inference_config,
    }


def parse_converse_response(response: dict[str, Any]) -> ChatReply:
    try:
        blocks = response["output"]["message"]["content"]
    except (KeyError, TypeError) as error:
        raise LlmRequestError(f"unexpected Bedrock response shape: {error}") from error
    is_truncated = response.get("stopReason") == BEDROCK_STOP_REASON_MAX_TOKENS
    usage = response.get("usage") or {}
    return ChatReply(
        text="".join(block.get("text", "") for block in blocks),
        finish_reason=FINISH_REASON_LENGTH if is_truncated else response.get("stopReason") or "",
        input_tokens=usage.get("inputTokens", 0),
        output_tokens=usage.get("outputTokens", 0),
    )


def converse_once(client: Any, request: ChatRequest) -> ChatReply:
    # Imported here so the OpenAI path and the offline steps do not need boto3.
    from botocore.exceptions import BotoCoreError, ClientError

    try:
        response = client.converse(**build_converse_arguments(request))
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code", "")
        if code in BEDROCK_TRANSIENT_ERROR_CODES:
            raise LlmTransientError(code) from error
        raise LlmRequestError(f"Bedrock {code}: {error}") from error
    except BotoCoreError as error:
        raise LlmRequestError(f"AWS credentials or connection problem (try `aws sso login`): {error}") from error
    return parse_converse_response(response)


def make_bedrock_client(region: str) -> Any:
    import boto3

    return boto3.client(BEDROCK_SERVICE, region_name=region)


def make_bedrock_sender(client: Any) -> SendChat:
    """A sender for a ``bedrock-runtime`` client that retries throttling and outages."""
    retrying = retry_transient_failures()

    def send(request: ChatRequest) -> ChatReply:
        return retrying(converse_once, client, request)

    return send


def read_bedrock_region() -> str:
    return os.environ.get(BEDROCK_REGION_ENV_VAR, DEFAULT_BEDROCK_REGION)


def build_claude_cli_command(request: ChatRequest) -> list[str]:
    return [CLAUDE_CLI_EXECUTABLE, "-p", "--model", request.model, "--effort", CLAUDE_CLI_EFFORT,
            "--system-prompt", request.system_prompt, *CLAUDE_CLI_ISOLATION_FLAGS]


def parse_claude_cli_output(stdout: str) -> ChatReply:
    """
    Raises:
        LlmTransientError: the CLI printed no JSON or reported an error (rate limit, overload, login expired).
    """
    try:
        result = json.loads(stdout)
        if result["is_error"]:
            raise LlmTransientError(f"claude CLI error: {str(result.get('result'))[:200]}")
        usage = result.get("usage", {})
        input_tokens = sum(usage.get(key, 0) for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        return ChatReply(text=result["result"], finish_reason="stop",
                         input_tokens=input_tokens, output_tokens=usage.get("output_tokens", 0))
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise LlmTransientError(f"unreadable claude CLI output: {stdout[:200]!r}") from error


def run_claude_cli_once(request: ChatRequest) -> ChatReply:
    try:
        # A fresh temporary directory, so no CLAUDE.md is discovered from the working directory.
        with tempfile.TemporaryDirectory() as empty_directory:
            completed = subprocess.run(build_claude_cli_command(request), input=request.user_prompt, capture_output=True,
                                       text=True, cwd=empty_directory, timeout=CLAUDE_CLI_TIMEOUT_SECONDS, check=False)
    except FileNotFoundError as error:
        raise LlmRequestError(f"the {CLAUDE_CLI_EXECUTABLE!r} CLI is not installed") from error
    except subprocess.TimeoutExpired as error:
        raise LlmTransientError("claude CLI timed out") from error
    return parse_claude_cli_output(completed.stdout)


def make_claude_cli_sender() -> SendChat:
    """A sender that retries transient failures with exponential backoff."""
    retrying = retry_transient_failures()
    return lambda request: retrying(run_claude_cli_once, request)


def make_sender(provider: str, base_url: str) -> SendChat:
    """The sender for a provider. Exits with a clear message when OpenAI is chosen without a key."""
    if provider == PROVIDER_BEDROCK:
        return make_bedrock_sender(make_bedrock_client(read_bedrock_region()))
    if provider == PROVIDER_CLAUDE_CLI:
        return make_claude_cli_sender()
    api_key = read_api_key()
    if not api_key:
        raise SystemExit(f"{API_KEY_ENV_VAR} is not set")
    return make_http_sender(api_key, base_url)


@dataclass
class TokenMeter:
    """Counts the tokens of calls that really reached the provider (cache hits never do)."""

    send: SendChat
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __call__(self, request: ChatRequest) -> ChatReply:
        reply = self.send(request)
        with self._lock:
            self.calls += 1
            self.input_tokens += reply.input_tokens
            self.output_tokens += reply.output_tokens
        return reply

    def summary(self) -> str:
        return f"{self.calls} paid calls, {self.input_tokens:,} input and {self.output_tokens:,} output tokens"


def complete(request: ChatRequest, send: SendChat, cache: ResponseCache) -> ChatReply:
    """Return the cached reply if present, else call the model and cache it.

    Truncated replies raise and are not cached: they are unusable, and caching
    them would make the failure permanent.
    """
    cached = cache.get(request)
    if cached is not None:
        return cached
    reply = send(request)
    if reply.finish_reason == FINISH_REASON_LENGTH:
        raise LlmTruncatedError("reply truncated at the output-token limit")
    cache.put(request, reply)
    return reply
