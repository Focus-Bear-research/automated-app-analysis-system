"""Local web page for coding the blind-review sample, one app at a time.

Standard library only. It shows the listing and never loads the model's
labels. Answers are saved to the reviewer's own file after every app, so the
work can be stopped and resumed.

    python scripts/blind_review_ui.py --reviewer jeremy
    # then open http://localhost:8010

Keyboard: 1-9 choose the app type; y / n answer the highlighted question and
move to the next; arrow keys move between questions; Enter saves and goes to
the next app; [ and ] go to the previous and next app without saving.
"""
from __future__ import annotations

import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from llm.app_taxonomy import (  # noqa: E402
    APP_TYPE_DEFINITIONS,
    COL_APP_TYPE,
    EXTENDED_MECHANISM_DEFINITIONS,
    AppType,
)
from llm.feature_registry import COL_APP_KEY  # noqa: E402
from scripts.blind_review import (  # noqa: E402
    ANSWER_ABSENT,
    ANSWER_COLUMNS,
    ANSWER_PRESENT,
    CLUSTER_DEFINITIONS,
    COL_NOTES,
    FLAG_COLUMNS,
    SAMPLE_CSV,
    answers_path,
)

DEFAULT_PORT = 8010
LOCALHOST = "127.0.0.1"
PAGE_HTML = Path(__file__).with_name("blind_review_ui.html")
ROUTE_PAGE, ROUTE_STATE, ROUTE_SAVE = "/", "/api/state", "/api/save"
JSON_CONTENT_TYPE = "application/json"
HTML_CONTENT_TYPE = "text/html; charset=utf-8"


class InvalidAnswer(ValueError):
    """The submitted answer is incomplete or names an unknown app or type."""


def validated_answer(submitted: dict[str, object], sample_keys: set[str]) -> dict[str, object]:
    """One row for the answers file.

    A relevant app needs a 0 or 1 for every question; an app marked not
    relevant has no cluster answers, so they are stored empty.

    Raises:
        InvalidAnswer: unknown app, unknown app type, or a missing yes/no.
    """
    app_key = submitted.get(COL_APP_KEY)
    if app_key not in sample_keys:
        raise InvalidAnswer(f"{app_key!r} is not in the sample")
    try:
        app_type = AppType(submitted.get(COL_APP_TYPE))
    except ValueError as error:
        raise InvalidAnswer("choose an app type") from error
    row: dict[str, object] = {COL_APP_KEY: app_key, COL_APP_TYPE: app_type.value, COL_NOTES: str(submitted.get(COL_NOTES, ""))}
    if app_type is AppType.NOT_RELEVANT:
        return {**row, **{flag: None for flag in FLAG_COLUMNS}}
    flags = submitted.get("flags") or {}
    unanswered = [flag for flag in FLAG_COLUMNS if flags.get(flag) not in (ANSWER_PRESENT, ANSWER_ABSENT)]
    if unanswered:
        raise InvalidAnswer(f"answer yes or no for: {', '.join(unanswered)}")
    return {**row, **{flag: flags[flag] for flag in FLAG_COLUMNS}}


class ReviewSession:
    """The sample and one reviewer's answers, kept on disk after every save."""

    def __init__(self, sample: pd.DataFrame, answers_csv: Path) -> None:
        self.sample = sample.fillna("")
        self.answers_csv = answers_csv
        self.answers = (pd.read_csv(answers_csv, dtype={COL_NOTES: str}) if answers_csv.exists()
                        else pd.DataFrame(columns=ANSWER_COLUMNS))

    def save(self, submitted: dict[str, object]) -> None:
        row = validated_answer(submitted, set(self.sample[COL_APP_KEY]))
        others = self.answers[self.answers[COL_APP_KEY] != row[COL_APP_KEY]]
        self.answers = pd.concat([others, pd.DataFrame([row], columns=ANSWER_COLUMNS)], ignore_index=True)
        self.answers_csv.parent.mkdir(parents=True, exist_ok=True)
        self.answers.to_csv(self.answers_csv, index=False)

    def state(self) -> dict[str, object]:
        """Everything the page needs: listings, this reviewer's answers so far, and the question definitions."""
        answered = self.answers.astype(object).where(self.answers.notna(), None).set_index(COL_APP_KEY).to_dict("index")
        return {
            "apps": self.sample.to_dict("records"),
            "answers": answered,
            "app_types": [{"value": app_type.value, "definition": definition} for app_type, definition in APP_TYPE_DEFINITIONS.items()],
            "questions": [{"value": label.value, "definition": definition}
                          for label, definition in {**CLUSTER_DEFINITIONS, **EXTENDED_MECHANISM_DEFINITIONS}.items()],
            "not_relevant": AppType.NOT_RELEVANT.value,
        }


def make_handler(session: ReviewSession) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: HTTPStatus, payload: object) -> None:
            self._send(status, JSON_CONTENT_TYPE, json.dumps(payload).encode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
            if self.path == ROUTE_PAGE:
                self._send(HTTPStatus.OK, HTML_CONTENT_TYPE, PAGE_HTML.read_bytes())
            elif self.path == ROUTE_STATE:
                self._send_json(HTTPStatus.OK, session.state())
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
            if self.path != ROUTE_SAVE:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            try:
                session.save(json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)))))
            except (InvalidAnswer, json.JSONDecodeError) as error:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                return
            self._send_json(HTTPStatus.OK, {"saved": len(session.answers)})

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - signature fixed by the base class
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reviewer", required=True, help="your name; answers go to answers_<reviewer>.csv")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    session = ReviewSession(pd.read_csv(SAMPLE_CSV), answers_path(args.reviewer))
    print(f"[blind-review] {len(session.answers)} of {len(session.sample)} apps already coded by {args.reviewer}")
    print(f"[blind-review] open http://localhost:{args.port}  (Ctrl+C to stop; answers are saved after every app)")
    ThreadingHTTPServer((LOCALHOST, args.port), make_handler(session)).serve_forever()


if __name__ == "__main__":
    main()
