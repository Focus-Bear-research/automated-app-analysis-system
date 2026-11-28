from etl.distinctive_terms import count_terms, distinctive_terms, tokenize

NO_EXCLUSIONS = frozenset()


def test_tokenize_lowercases_and_keeps_contractions():
    assert tokenize("Can't FOCUS, at all!") == ["can't", "focus", "at", "all"]


def test_tokenize_handles_typographic_apostrophes_and_drops_single_letters():
    assert tokenize("I\u2019m a fan, it\u2019s great") == ["fan", "it's", "great"]


def test_terms_skip_stopwords_and_count_each_review_once():
    counts = count_terms(["the timer timer is great", "great timer"], NO_EXCLUSIONS)
    assert counts["timer"] == 2
    assert counts["great timer"] == 1
    assert "the" not in counts and "the timer" not in counts


def test_excluded_words_remove_unigrams_and_bigrams():
    counts = count_terms(["adhd brain loves timers"], frozenset({"adhd"}))
    assert "adhd" not in counts and "adhd brain" not in counts
    assert counts["brain"] == 1


def test_term_overused_by_the_target_group_ranks_first():
    target = ["time blindness ruins mornings"] * 30 + ["great timer"] * 30
    comparison = ["great timer"] * 300 + ["time blindness ruins mornings"] * 3
    terms = distinctive_terms(target, comparison, min_target_count=5)
    scores = terms.set_index("term")["z_score"]
    assert scores["time blindness"] > 0
    assert scores["time blindness"] == scores.max()
    assert terms.set_index("term").loc["timer", "z_score"] < 0


def test_rare_terms_are_not_reported():
    terms = distinctive_terms(["unique snowflake"] + ["timer"] * 20, ["timer"] * 20, min_target_count=5)
    assert "snowflake" not in terms["term"].tolist()


def test_empty_groups_give_an_empty_table():
    assert distinctive_terms([], ["timer"]).empty
