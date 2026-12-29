"""Client for Jev, TypeSafe AI's typed-decision model.

Jev does not write text. It is sent some state and a set of yes/no questions
and returns, for each, the probability that the answer is yes. That makes it
roughly a thousand times cheaper per token than a frontier chat model and
gives a usable confidence, so it suits a first pass whose unsure cases go to a
stronger model.

Set ``TYPESAFE_AI_API_KEY``. Replies are cached under a hash of the whole
request, like chat replies.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from llm.llm_client import LlmRequestError, LlmTransientError, is_transient_status, retry_transient_failures

JEV_API_URL = "https://api.typesafe.ai/v1/systemone"
JEV_API_KEY_ENV_VAR = "TYPESAFE_AI_API_KEY"
# Pinned to TypeSafe's first long-term-support (LTSafe) model, supported until at least 16 Dec 2028.
# Jev alone on the Lyngs held-out half: 91.1% accuracy (kappa 0.82) against 1.13's 90.2% (0.79).
DEFAULT_JEV_MODEL = "jev-1.16.0"
DEFAULT_JEV_CACHE_DIR = Path("data/cache/jev_responses")
JEV_QUESTION_TYPE_YES_NO = "noul"
JEV_REQUEST_TIMEOUT_SECONDS = 60.0
CACHE_FILE_SUFFIX = ".json"


@dataclass(frozen=True)
class JevRequest:
    """State to judge and yes/no questions about it, keyed by a name of the caller's choosing."""

    model: str
    state: dict[str, object]
    questions: dict[str, str]

    def body(self) -> dict[str, object]:
        questions = {
            key: {"type": JEV_QUESTION_TYPE_YES_NO, "instructions": instructions}
            for key, instructions in self.questions.items()
        }
        return {"state": self.state, "model": self.model, "questions": questions}

    def cache_key(self) -> str:
        payload = json.dumps(self.body(), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class JevReply:
    yes_probabilities: dict[str, float]
    input_tokens: int = 0


AskJev = Callable[[JevRequest], JevReply]


def read_jev_api_key() -> str:
    return os.environ.get(JEV_API_KEY_ENV_VAR, "")


def confidence(yes_probability: float) -> float:
    """0 for a coin flip, 1 for a certain yes or no (TypeSafe's scale for yes/no answers)."""
    return abs(2 * yes_probability - 1)


def parse_jev_response(payload: object, request: JevRequest) -> JevReply:
    """
    Raises:
        LlmRequestError: an answer is missing or is not a probability.
    """
    try:
        answers = payload["answers"]  # type: ignore[index]
        probabilities = {key: float(answers[key][JEV_QUESTION_TYPE_YES_NO]) for key in request.questions}
        input_tokens = int(payload["usage"]["input_tokens"])  # type: ignore[index]
    except (KeyError, TypeError, ValueError) as error:
        raise LlmRequestError(f"malformed Jev response: {error!r}") from error
    if not all(0.0 <= probability <= 1.0 for probability in probabilities.values()):
        raise LlmRequestError("Jev returned a probability outside 0-1")
    return JevReply(probabilities, input_tokens)


def post_jev_once(request: JevRequest, api_key: str) -> JevReply:
    try:
        response = httpx.post(JEV_API_URL, json=request.body(), headers={"Authorization": f"Bearer {api_key}"},
                              timeout=JEV_REQUEST_TIMEOUT_SECONDS)
    except httpx.HTTPError as error:
        raise LlmTransientError(f"network error: {error!r}") from error
    if is_transient_status(response.status_code):
        raise LlmTransientError(f"Jev HTTP {response.status_code}")
    if not response.is_success:
        raise LlmRequestError(f"Jev HTTP {response.status_code}")
    return parse_jev_response(response.json(), request)


def make_jev_asker(api_key: str) -> AskJev:
    """An asker that retries transient failures with exponential backoff."""
    if not api_key:
        raise LlmRequestError(f"{JEV_API_KEY_ENV_VAR} is not set")
    retrying = retry_transient_failures()
    return lambda request: retrying(post_jev_once, request, api_key)


class JevCache:
    """One JSON file per request hash."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _path(self, request: JevRequest) -> Path:
        return self.directory / f"{request.cache_key()}{CACHE_FILE_SUFFIX}"

    def get(self, request: JevRequest) -> JevReply | None:
        path = self._path(request)
        if not path.exists():
            return None
        stored = json.loads(path.read_text(encoding="utf-8"))
        return JevReply(stored["yes_probabilities"], stored["input_tokens"])

    def put(self, request: JevRequest, reply: JevReply) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        record = {"model": request.model, "yes_probabilities": reply.yes_probabilities,
                  "input_tokens": reply.input_tokens}
        self._path(request).write_text(json.dumps(record, indent=1), encoding="utf-8")


@dataclass
class JevMeter:
    """Counts the tokens of calls that really reached Jev (cache hits never do)."""

    ask: AskJev
    calls: int = 0
    input_tokens: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __call__(self, request: JevRequest) -> JevReply:
        reply = self.ask(request)
        with self._lock:
            self.calls += 1
            self.input_tokens += reply.input_tokens
        return reply

    def summary(self) -> str:
        return f"{self.calls} paid calls, {self.input_tokens:,} input tokens"


def ask_jev(request: JevRequest, ask: AskJev, cache: JevCache) -> JevReply:
    """Return the cached reply if present, else ask Jev and cache the reply."""
    cached = cache.get(request)
    if cached is not None:
        return cached
    reply = ask(request)
    cache.put(request, reply)
    return reply
