"""Pre-filter for discovered apps: drop obvious non-competitors, keep the rest.

The exclude terms describe what an app *is* (a wallpaper pack, a game), so
they are matched as whole words against the title only. Matching them as
substrings of the description - the old behaviour - dropped ~60% of real
competitors, because focus apps routinely *mention* widgets, browsers, music
and blocking video sites.
"""
from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from functools import lru_cache

# A title containing one of these is a focus/blocking/ND product no matter what
# else it mentions, so exclude terms never apply to it.
STRONG_TITLE_SIGNALS: tuple[str, ...] = (
    "focus", "block", "adhd", "autis", "neurodiverg", "pomodoro", "screen time",
    "distraction", "habit", "routine", "productiv", "planner", "digital detox",
)


@lru_cache(maxsize=64)
def _stem_pattern(terms: tuple[str, ...]) -> re.Pattern[str] | None:
    """Matches any term at the start of a word: 'block' hits 'blocker', not 'unblock'."""
    cleaned = [re.escape(term.strip().lower()) for term in terms if term and term.strip()]
    return re.compile(r"\b(?:" + "|".join(cleaned) + ")", re.IGNORECASE) if cleaned else None


@lru_cache(maxsize=64)
def _whole_word_pattern(terms: tuple[str, ...]) -> re.Pattern[str] | None:
    """Matches a term only as a complete word (optionally plural): 'icon', 'icons', not 'iconic'."""
    cleaned = [re.escape(term.strip().lower()) for term in terms if term and term.strip()]
    return re.compile(r"\b(?:" + "|".join(cleaned) + r")s?\b", re.IGNORECASE) if cleaned else None


def _matches(pattern: re.Pattern[str] | None, text: str) -> bool:
    return bool(pattern and pattern.search(text))


def has_strong_title_signal(title: str | None) -> bool:
    return _matches(_stem_pattern(STRONG_TITLE_SIGNALS), title or "")


def keep_title_or_desc(
    title: str | None,
    desc: str | None,
    include_terms: Iterable[str],
    exclude_terms: Iterable[str],
    app_id: str | None = None,
    protected_ids: Collection[str] = (),
) -> bool:
    """True when a discovered app should stay in the candidate list.

    Seed-list apps (`protected_ids`) and apps whose title carries a strong
    focus/blocker/ADHD signal are always kept.
    """
    title = title or ""
    if app_id is not None and app_id in protected_ids:
        return True
    if has_strong_title_signal(title):
        return True
    if _matches(_whole_word_pattern(tuple(exclude_terms)), title):
        return False
    return _matches(_stem_pattern(tuple(include_terms)), f"{title} {desc or ''}")
