"""Words that one group of reviews uses unusually often compared with another.

Uses the weighted log-odds ratio with an informative Dirichlet prior (Monroe,
Colaresi & Quinn 2008, "Fightin' Words"). Raw frequency differences surface
common words and plain ratios surface rare ones; this score shrinks every
term towards the combined usage, so a term has to be both frequent enough and
skewed enough to rank.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable

import pandas as pd

# Two letters minimum, so stray fragments ("s", "m") never become terms.
TOKEN_PATTERN = re.compile(r"[a-z]{2,}(?:'[a-z]+)?")
TYPOGRAPHIC_APOSTROPHE = "\u2019"
MAX_NGRAM_WORDS = 2
NGRAM_SEPARATOR = " "

# A term must appear this often in the target group to be reported at all.
MIN_TARGET_COUNT = 15

# Scale of the prior: how many pseudo-observations of the combined corpus
# each group is shrunk towards.
PRIOR_STRENGTH = 1000.0

STOPWORDS = frozenset("""
a about above after again all also am an and any are aren't as at be because been before being below between both but
by can can't cannot could couldn't did didn't do does doesn't doing don't down during each even few for from further
get got had hadn't has hasn't have haven't having he her here hers herself him himself his how i i'd i'll i'm i've if
in into is isn't it it's its itself just let's me more most my myself no nor not of off on once only or other our ours
ourselves out over own same she should shouldn't so some such than that that's the their theirs them themselves then
there these they they're this those through to too under until up very was wasn't we we're were weren't what when
where which while who whom why will with won't would wouldn't you you'd you'll you're you've your yours yourself
app apps really one use using used much many
""".split())

TERM_COLUMNS = ["term", "target_count", "comparison_count", "z_score"]


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower().replace(TYPOGRAPHIC_APOSTROPHE, "'"))


def ngrams(tokens: list[str], excluded_words: frozenset[str]) -> Iterable[str]:
    """Unigrams and bigrams, skipping stopwords and any excluded word."""
    for width in range(1, MAX_NGRAM_WORDS + 1):
        for start in range(len(tokens) - width + 1):
            words = tokens[start:start + width]
            if any(word in excluded_words for word in words):
                continue
            if words[0] in STOPWORDS or words[-1] in STOPWORDS:
                continue
            yield NGRAM_SEPARATOR.join(words)


def count_terms(texts: Iterable[str], excluded_words: frozenset[str]) -> Counter[str]:
    """Number of reviews each term appears in (a review counts once per term)."""
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(set(ngrams(tokenize(text), excluded_words)))
    return counts


def distinctive_terms(
    target_texts: Iterable[str],
    comparison_texts: Iterable[str],
    excluded_words: frozenset[str] = frozenset(),
    min_target_count: int = MIN_TARGET_COUNT,
    prior_strength: float = PRIOR_STRENGTH,
) -> pd.DataFrame:
    """Terms ranked by how strongly they mark the target group (highest z-score first).

    `excluded_words` drops terms containing words that define the target group
    itself, which would otherwise top the list and tell us nothing.
    """
    target_counts = count_terms(target_texts, excluded_words)
    comparison_counts = count_terms(comparison_texts, excluded_words)
    target_total = sum(target_counts.values())
    comparison_total = sum(comparison_counts.values())
    combined_total = target_total + comparison_total
    if target_total == 0 or comparison_total == 0:
        return pd.DataFrame(columns=TERM_COLUMNS)

    rows = []
    for term, target_count in target_counts.items():
        if target_count < min_target_count:
            continue
        comparison_count = comparison_counts.get(term, 0)
        prior = prior_strength * (target_count + comparison_count) / combined_total
        target_log_odds = math.log((target_count + prior) / (target_total + prior_strength - target_count - prior))
        comparison_log_odds = math.log(
            (comparison_count + prior) / (comparison_total + prior_strength - comparison_count - prior))
        variance = 1 / (target_count + prior) + 1 / (comparison_count + prior)
        rows.append({
            "term": term,
            "target_count": target_count,
            "comparison_count": comparison_count,
            "z_score": round((target_log_odds - comparison_log_odds) / math.sqrt(variance), 2),
        })
    terms = pd.DataFrame(rows, columns=TERM_COLUMNS)
    return terms.sort_values("z_score", ascending=False, ignore_index=True)
