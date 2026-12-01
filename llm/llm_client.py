"""OpenAI-compatible chat client with JSON mode, retries and an on-disk cache.

Every successful raw reply is cached under a hash of (model, system prompt,
user prompt). Re-running the pipeline on unchanged inputs therefore costs
nothing and reproduces the same labels, and a parsing fix can be replayed over
old replies without calling the API again.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

# Pinned snapshot, not the floating "gpt-4.1-mini" alias, so labels do not
# drift when the provider updates the alias.
DEFAULT_MODEL = "gpt-4.1-mini-2025-04-14"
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
REASONING_MODEL_PREFIXES: tuple[str, ...] = ("gpt-5", "o3")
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
        return ChatReply(text=stored["text"], finish_reason=stored["finish_reason"])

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
        choice = response.json()["choices"][0]
        return ChatReply(text=choice["message"]["content"] or "", finish_reason=choice.get("finish_reason") or "")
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


def make_http_sender(api_key: str, base_url: str) -> SendChat:
    """A sender that retries transient failures with exponential backoff."""
    retrying = Retrying(
        retry=retry_if_exception_type(LlmTransientError),
        wait=wait_exponential(multiplier=BACKOFF_MULTIPLIER_SECONDS, max=BACKOFF_MAX_SECONDS),
        stop=stop_after_attempt(MAX_ATTEMPTS),
        reraise=True,
    )

    def send(request: ChatRequest) -> ChatReply:
        return retrying(post_chat_once, request, api_key, base_url)

    return send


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
