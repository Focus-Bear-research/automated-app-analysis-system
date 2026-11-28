"""Regex detection of neurodivergent (ND) mentions in app-review text.

Single source of truth for "does this review mention ADHD / autism / another
neurodivergent condition". The scraper, the corpus loader and every count
script import from here so their definitions cannot drift apart.

Measured precision/recall notes live in docs/nd_detection_validation.md.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

import pandas as pd

CATEGORY_ADHD: Final = "adhd"
CATEGORY_AUTISM: Final = "autism"
CATEGORY_OTHER_ND: Final = "other_nd"
ND_CATEGORIES: Final[tuple[str, ...]] = (CATEGORY_ADHD, CATEGORY_AUTISM, CATEGORY_OTHER_ND)

# Letter lookarounds are used instead of \b because \b treats Japanese/Korean
# characters as word characters, so "ADHDでも" would never match.
_NOT_AFTER_LETTER = r"(?<![A-Za-z])"
_NOT_BEFORE_LETTER = r"(?![A-Za-z])"
# "ADHDer", "ADHDers", "ADHD'er", "ADHD's", "ADHDr" - but not "adhdvision".
_ADHD_SUFFIX = r"(?:['’]?e?rs?|['’]s)?"

# AuDHD / AuADHD is the community's term for having both ADHD and autism, so it
# is listed under both categories.
_AUDHD = rf"{_NOT_AFTER_LETTER}au[-\s]?a?dhd{_ADHD_SUFFIX}{_NOT_BEFORE_LETTER}"

_ADHD_INSENSITIVE = re.compile(
    "|".join(
        (
            rf"{_NOT_AFTER_LETTER}a\.?d\.?h\.?d{_ADHD_SUFFIX}{_NOT_BEFORE_LETTER}",
            _AUDHD,
            r"\battention[-\s]deficit\b",
            # German / French-Spanish-Portuguese names for ADHD: the iOS corpus
            # covers 18 storefronts and these are written far more often than
            # the English acronym there.
            rf"{_NOT_AFTER_LETTER}adhs{_NOT_BEFORE_LETTER}",
            rf"{_NOT_AFTER_LETTER}tdah{_NOT_BEFORE_LETTER}",
            r"\bd[eé]ficit de aten",
        )
    ),
    re.IGNORECASE,
)

# "ADD" is spelled like the verb "add", and reviewers shout "PLEASE ADD DARK
# MODE", so the acronym only counts when it is upper-case AND sits in a
# diagnostic context. The context words are deliberately matched in lower or
# Capitalised case only: in an all-caps sentence "ADD" carries no signal.
_ADD_STRONG_LEFT_CONTEXT = (
    r"(?:[Mm]y|[Hh]ave|[Hh]as|[Hh]aving|[Ww]ith|w/|[Aa]m|I['’]m|[Ss]uffer(?:s|ing)?(?: from)?"
    r"|[Ss]evere|[Ss]light|[Mm]ild|[Mm]assive|[Ee]xtreme|[Aa]dult|[Ii]nattentive|[Ii]nactive"
    r"|\(?[Uu]ndiagnosed\)?|[Dd]iagnosed(?: with)?|(?:form|kind|type) of|who is)"
)
# These also precede the shouted verb ("pay more for ADD to be removed"), so
# they only count when the next word is not one that follows the verb.
_ADD_WEAK_LEFT_CONTEXT = r"(?:[Ff]or|[Ff]rom|[Vv]ery|more)"
_ADD_VERB_OBJECT_START = r"(?:a|an|the|some|more|to|this|that|it|new|free)"
_ADD_RELATED_CONDITION = r"(?:A\.?D\.?H\.?D|ASD|OCD|[Aa]dhd|[Aa]utis\w+|[Aa]nxiety|[Dd]epression|[Dd]yslexia)"
_ADD_JOINER = r"\s?(?:/|-|,|&|\+|and|or)\s?"
_ADD_RIGHT_CONTEXT = (
    r"(?:brain|mind|meds|medication|medicine|tendenc\w+|symptoms?|diagnosis|kids?|child|children"
    r"|wom[ae]n|m[ae]n|person|people|sufferers?|approves|issues|problems|struggles|burnout|anxiety"
    r"|is (?:now|pretty|real|my))\b"
)
_ADHD_ADD_ACRONYM = re.compile(
    "|".join(
        (
            rf"\b{_ADD_STRONG_LEFT_CONTEXT}\s+\(?ADD\b",
            rf"\b{_ADD_WEAK_LEFT_CONTEXT}\s+ADD\b(?!\s+{_ADD_VERB_OBJECT_START}\b)",
            rf"\bADD{_ADD_JOINER}{_ADD_RELATED_CONDITION}",
            rf"{_ADD_RELATED_CONDITION}{_ADD_JOINER}ADD\b",
            rf"\bADD['’]?s?\s+{_ADD_RIGHT_CONTEXT}",
            r"\bA\.D\.D\b",
        )
    )
)

_AUTISM_INSENSITIVE = re.compile(
    "|".join(
        (
            # "autis" also covers autismo / autiste / Autismus / "autisitic".
            rf"{_NOT_AFTER_LETTER}autis\w*",
            r"\basperger",
            r"\baspies?\b",
            _AUDHD,
            # Directly adjacent only: "on the bipolar spectrum" must not match.
            r"\bon the (?:autis\w+ |asd )?spectrum\b",
        )
    ),
    re.IGNORECASE,
)

# Lower-case "asd" is usually a keyboard-mash typo ("so I can asd them to a
# list"), so it needs diagnostic context; upper-case ASD is reliable alone.
_ASD_LEFT_CONTEXT = r"(?:with|have|has|having|for|my|diagnosed|suspected|possible|level\s?\d|lvl\s?\d)"
_ASD_JOINER = r"\s?(?:/|,|&|and|or)\s?"
_AUTISM_ASD_ACRONYM = re.compile(
    r"\bASD\b"
    rf"|(?i:\b{_ASD_LEFT_CONTEXT}\s+asd\b)"
    rf"|(?i:\basd{_ASD_JOINER}(?:adhd|add)\b)"
    rf"|(?i:\b(?:adhd|tdah|tsa){_ASD_JOINER}asd\b)"
)

_OTHER_ND_INSENSITIVE = re.compile(
    "|".join(
        (
            r"\bneuro[-\s]?diver[gs]\w*",
            r"\bneuro[-\s]?spic\w+",
            r"\bneuro[-\s]?atypical",
            r"\bdyslexi\w*",
            r"\bdyscalculi\w*",
            r"\bdysprax\w*",
            r"\bdysgraphi\w*",
            r"\btourette",
            # Bare "sensory" is mostly meditation/ASMR copy ("a sensory
            # experience") and "sensory overload" is everyday hyperbole, so only
            # the clinical collocations count.
            r"\bsensory[-\s](?:processing|issues?|needs|sensitiv\w+|friendly|seeking|gating)\b",
            r"\bexecutive\s+d[yi]sfunction\w*",
            # "executive function" on its own also appears in neutral copy
            # ("builds executive function skills"), so require a stated difficulty.
            r"\bexecutive\s+function\w*\s+(?:issues?|difficult\w+|deficits?|problems?|disorders?"
            r"|challenges?|struggles?|impairments?)\b",
            r"\b(?:struggl\w+ with|problems? with|lack of|no|zero|low|poor|bad|terrible|impaired|affect\w*)"
            r"\s+(?:my\s+)?executive\s+function\w*",
            r"\brejection[-\s]sensitiv\w+",
            r"\bpathological demand avoidance\b",
        )
    ),
    re.IGNORECASE,
)

# Upper-case only: "nd" is a common typo for "and", "PDA" is also a handheld
# organiser, and "spd" is used as an abbreviation for "speed".
_OTHER_ND_ACRONYMS = re.compile(
    r"\bND[-\s]?(?:friendly|people|ppl|folks?|folx|persons?|brains?|community|users?|individuals?"
    r"|friends?|famil\w+|households?|kids?|coach|approved|helper|space|life)\b"
    r"|\b(?:I['’]m|I am|is also|[Dd]iagnosed|with|and|my|for|of|us|fellow)\s+ND\b(?!\s+[a-z]+(?:ed|ing)\b)"
    r"|\bND['’]s\b"
    r"|\bADHD\s?/\s?ND\b"
    r"|\bND or not\b"
    r"|\bSPD\b"
    r"|\bRSD\b"
    r"|\bPDA\s+(?:profile|tendenc\w+)\b"
)

@dataclass(frozen=True)
class _Rule:
    """A compiled pattern plus the literal substrings every match must contain.

    The anchors let nd_category_flags skip the ~95% of reviews that cannot
    match with a plain substring test, which is ~10x faster than running the
    regex over the whole corpus. tests/test_nd_detection.py checks that the
    anchored path and the plain regex path agree.
    """

    pattern: re.Pattern[str]
    anchors: tuple[str, ...]
    anchors_are_lowercase: bool

    def candidates(self, text: pd.Series, lowered_text: pd.Series) -> pd.Series:
        haystack = lowered_text if self.anchors_are_lowercase else text
        is_candidate = pd.Series(False, index=text.index)
        for anchor in self.anchors:
            is_candidate |= haystack.str.contains(anchor, regex=False)
        return is_candidate


_CATEGORY_RULES: Final[dict[str, tuple[_Rule, ...]]] = {
    CATEGORY_ADHD: (
        _Rule(_ADHD_INSENSITIVE, ("dh", "d.h", "adhs", "tdah", "deficit", "déficit"), anchors_are_lowercase=True),
        _Rule(_ADHD_ADD_ACRONYM, ("ADD", "A.D.D"), anchors_are_lowercase=False),
    ),
    CATEGORY_AUTISM: (
        _Rule(_AUTISM_INSENSITIVE, ("autis", "asperger", "aspie", "dhd", "spectrum"), anchors_are_lowercase=True),
        _Rule(_AUTISM_ASD_ACRONYM, ("asd",), anchors_are_lowercase=True),
    ),
    CATEGORY_OTHER_ND: (
        _Rule(
            _OTHER_ND_INSENSITIVE,
            ("neuro", "dys", "tourette", "sensory", "executive", "rejection", "demand avoidance"),
            anchors_are_lowercase=True,
        ),
        _Rule(_OTHER_ND_ACRONYMS, ("ND", "SPD", "RSD", "PDA"), anchors_are_lowercase=False),
    ),
}

_TITLE_BODY_SEPARATOR = "\n"


def _join_title_and_body(title: str | None, body: str | None) -> str:
    return f"{title or ''}{_TITLE_BODY_SEPARATOR}{body or ''}"


def get_nd_categories(title: str | None, body: str | None) -> list[str]:
    """Return the ND categories a review mentions, in ND_CATEGORIES order."""
    text = _join_title_and_body(title, body)
    return [
        category
        for category, rules in _CATEGORY_RULES.items()
        if any(rule.pattern.search(text) for rule in rules)
    ]


def is_special_review(title: str | None, body: str | None) -> bool:
    """True when the review mentions any neurodivergent condition."""
    return bool(get_nd_categories(title, body))


def nd_category_flags(titles: pd.Series, bodies: pd.Series) -> pd.DataFrame:
    """Vectorised get_nd_categories: one boolean column per ND category.

    Uses the same compiled patterns as get_nd_categories, so the two cannot
    disagree; this form exists because the corpus has ~900k rows.
    """
    text = titles.fillna("").astype(str) + _TITLE_BODY_SEPARATOR + bodies.fillna("").astype(str)
    lowered_text = text.str.lower()
    flags = pd.DataFrame(index=text.index)
    for category, rules in _CATEGORY_RULES.items():
        matched = pd.Series(False, index=text.index)
        for rule in rules:
            candidates = text[rule.candidates(text, lowered_text)]
            matched.loc[candidates.index] |= candidates.str.contains(rule.pattern, regex=True)
        flags[category] = matched
    return flags
