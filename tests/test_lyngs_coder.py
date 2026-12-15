import json

import pandas as pd
import pytest

from llm.feature_registry import LyngsCluster
from llm.jev_client import JevCache, JevReply, JevRequest
from llm.llm_client import (
    ChatReply,
    ChatRequest,
    LlmRequestError,
    LlmTransientError,
    ResponseCache,
    build_payload,
)
from llm.llm_json import LlmParseError
from llm.lyngs_coder import (
    COL_ERROR,
    COL_PREDICTED_FLAG,
    FOLD_DEVELOPMENT,
    FOLD_HELD_OUT,
    CodedExample,
    Coder,
    ExampleIndex,
    JevFirstPass,
    Listing,
    build_jev_request,
    build_user_prompt,
    code_listings,
    coded_sub_features,
    fold_of,
    format_example,
    in_fold,
    load_examples,
    load_website_text,
    parse_reply,
    to_listings,
)

MODEL = "test-model"
NO_SUB_FEATURES = {cluster: () for cluster in LyngsCluster}
ALL_FALSE_REPLY = {cluster.value: False for cluster in LyngsCluster}


def example(app_key: str, description: str, **sub_features: tuple[str, ...]) -> CodedExample:
    coded = {**NO_SUB_FEATURES, **{LyngsCluster(cluster): names for cluster, names in sub_features.items()}}
    return CodedExample(Listing(app_key, app_key, description), coded)


BLOCKER = example("blocker", "block distracting websites with a blacklist", block_removal=("Block",))
TREE = example("tree", "grow a tree while you stay off your phone; the tree dies if you leave",
               reward_punishment=("Reward/punish: Points represented as lifeform",))
TRACKER = example("tracker", "charts of your phone usage history", self_tracking=("Self-tracking: Record history",))
GARDEN = example("garden", "plant a tree in your garden; the tree dies when you leave the app",
                 reward_punishment=("Reward/punish: Points represented as lifeform",))
FILLER = [example(f"filler{n}", f"unrelated words number{n} alpha beta") for n in range(4)]
# Words found in a single example are ignored, hence two lifeform apps.
INDEX = ExampleIndex([BLOCKER, TREE, GARDEN, TRACKER, *FILLER])


def test_the_most_similar_examples_come_first():
    nearest = INDEX.nearest(Listing("new", "Forest clone", "a tree grows and it dies when you leave"), count=2)
    assert {item.listing.app_key for item in nearest} == {"tree", "garden"}


def test_an_app_is_never_shown_its_own_coding():
    nearest = INDEX.nearest(TREE.listing, count=len(INDEX.examples))
    assert TREE not in nearest
    assert len(nearest) == len(INDEX.examples) - 1


def test_example_shows_the_sub_features_and_cluster_answer():
    text = format_example(TREE)
    assert "Coded sub-features: Reward/punish: Points represented as lifeform" in text
    answer = json.loads(text.split("Answer: ")[1].split("\n")[0])
    assert answer == {**ALL_FALSE_REPLY, "reward_punishment": True}
    assert "Coded sub-features: none" in format_example(FILLER[0])


def test_prompt_puts_the_closest_example_next_to_the_listing():
    prompt = build_user_prompt(Listing("new", "New app", "some description"), [TREE, BLOCKER])
    assert prompt.index("Title: blocker") < prompt.index("Title: tree") < prompt.index("Title: New app")


def test_sub_features_are_read_from_the_coding_sheet_by_cluster():
    coding_row = pd.Series({"Block": 1, "Blacklist": "1", "Whitelist": 0, "Self-tracking: Record history": None,
                            "Reward/punish: Gain points/streaks": 1.0, "title": "x"})
    coded = coded_sub_features(coding_row)
    assert coded[LyngsCluster.BLOCK_REMOVAL] == ("Block", "Blacklist")
    assert coded[LyngsCluster.SELF_TRACKING] == ()
    assert coded[LyngsCluster.REWARD_PUNISHMENT] == ("Reward/punish: Gain points/streaks",)


def test_only_listings_the_study_coded_become_examples():
    listings = pd.DataFrame({"app_key": ["a", "uncoded"], "title": ["A", "U"], "description": ["text", "text"]})
    coding = pd.DataFrame({"url": ["a"], "Block": [1]})
    examples = load_examples(listings, coding)
    assert [item.listing.app_key for item in examples] == ["a"]
    assert examples[0].sub_features[LyngsCluster.BLOCK_REMOVAL] == ("Block",)


def test_fold_filter_keeps_one_half_or_everything():
    app_keys = pd.Series([f"https://example.com/{n}" for n in range(40)])
    held_out = app_keys[in_fold(app_keys, FOLD_HELD_OUT)]
    assert set(held_out.map(fold_of)) == {FOLD_HELD_OUT}
    assert len(held_out) + in_fold(app_keys, FOLD_DEVELOPMENT).sum() == len(app_keys)
    assert in_fold(app_keys, None).all()


def test_reply_needs_a_true_or_false_for_every_cluster():
    flags, reasoning = parse_reply(json.dumps({**ALL_FALSE_REPLY, "block_removal": True, "reasoning": "like blocker"}))
    assert flags[LyngsCluster.BLOCK_REMOVAL] == 1
    assert flags[LyngsCluster.SELF_TRACKING] == 0
    assert reasoning == "like blocker"
    with pytest.raises(LlmParseError):
        parse_reply(json.dumps({"block_removal": "yes"}))


def test_a_failed_call_is_recorded_as_an_error_not_as_absent(tmp_path):
    def send(request: ChatRequest) -> ChatReply:
        if "Title: broken" in request.user_prompt:
            raise LlmRequestError("HTTP 400")
        return ChatReply(text=json.dumps({**ALL_FALSE_REPLY, "self_tracking": True}), finish_reason="stop")

    listings = [Listing("ok", "ok", "usage charts"), Listing("broken", "broken", "anything")]
    coded = code_listings(listings, Coder(INDEX, 2, MODEL, send, ResponseCache(tmp_path))).set_index(["app_key", "feature"])
    assert coded.loc[("ok", "self_tracking"), COL_PREDICTED_FLAG] == 1
    assert coded.loc[("ok", "block_removal"), COL_PREDICTED_FLAG] == 0
    assert coded.loc["broken", COL_PREDICTED_FLAG].isna().all()
    assert (coded.loc["broken", COL_ERROR] == "HTTP 400").all()


JEV_MODEL = "test-jev"
MIN_CONFIDENCE = 0.5
SURE_NO, SURE_YES, UNSURE = 0.02, 0.97, 0.6


def jev_coder(tmp_path, yes_probabilities: dict[str, float] | Exception, chat_calls: list[str]) -> Coder:
    def ask(request: JevRequest) -> JevReply:
        if isinstance(yes_probabilities, Exception):
            raise yes_probabilities
        return JevReply({cluster.value: SURE_NO for cluster in LyngsCluster} | yes_probabilities)

    def send(request: ChatRequest) -> ChatReply:
        chat_calls.append(request.user_prompt)
        return ChatReply(text=json.dumps({**ALL_FALSE_REPLY, "reward_punishment": True}), finish_reason="stop")

    first_pass = JevFirstPass(ask, JevCache(tmp_path / "jev"), JEV_MODEL, MIN_CONFIDENCE)
    return Coder(INDEX, 2, MODEL, send, ResponseCache(tmp_path / "chat"), first_pass)


def test_jev_request_asks_one_question_per_cluster_about_the_listing():
    request = build_jev_request(Listing("new", "New tool", "blocks sites"), [BLOCKER], JEV_MODEL)
    assert set(request.questions) == {cluster.value for cluster in LyngsCluster}
    assert request.state["tool_to_code"] == {"title": "New tool", "listing": "blocks sites"}
    assert "Title: blocker" in request.state["worked_examples"]


def test_a_confident_jev_answer_is_used_without_calling_the_chat_model(tmp_path):
    chat_calls: list[str] = []
    coder = jev_coder(tmp_path, {"block_removal": SURE_YES}, chat_calls)
    coded = code_listings([Listing("app", "app", "blocks sites")], coder).set_index("feature")
    assert coded.loc["block_removal", COL_PREDICTED_FLAG] == 1
    assert coded.loc["self_tracking", COL_PREDICTED_FLAG] == 0
    assert (coded["model"] == JEV_MODEL).all()
    assert chat_calls == []


def test_one_unsure_cluster_sends_the_whole_app_to_the_chat_model(tmp_path):
    chat_calls: list[str] = []
    coder = jev_coder(tmp_path, {"block_removal": SURE_YES, "goal_advancement": UNSURE}, chat_calls)
    coded = code_listings([Listing("app", "app", "blocks sites")], coder).set_index("feature")
    assert len(chat_calls) == 1
    assert (coded["model"] == MODEL).all()
    assert coded.loc["reward_punishment", COL_PREDICTED_FLAG] == 1
    assert coded.loc["block_removal", COL_PREDICTED_FLAG] == 0


def test_a_jev_failure_falls_back_to_the_chat_model(tmp_path):
    chat_calls: list[str] = []
    coder = jev_coder(tmp_path, LlmTransientError("Jev HTTP 503"), chat_calls)
    coded = code_listings([Listing("app", "app", "blocks sites")], coder)
    assert len(chat_calls) == 1
    assert (coded["model"] == MODEL).all()
    assert (coded[COL_ERROR] == "").all()


def test_reasoning_models_get_no_temperature():
    for reasoning_model in ("gpt-5.5-2026-04-23", "gpt-6.2-sol"):
        reasoning_payload = build_payload(ChatRequest(reasoning_model, "system", "user"))
        assert "temperature" not in reasoning_payload
        assert "max_tokens" not in reasoning_payload
        assert "max_completion_tokens" in reasoning_payload
    chat_payload = build_payload(ChatRequest("gpt-4.1-mini-2025-04-14", "system", "user"))
    assert chat_payload["temperature"] == 0.0
    assert "max_tokens" in chat_payload


SUMMARISED = CodedExample(BLOCKER.listing, BLOCKER.sub_features, summary="blocks sites; shows an angry face when blocked")


def test_the_chat_prompt_shows_the_coders_summary_and_the_jev_request_does_not():
    listing = Listing("new", "New tool", "blocks sites")
    assert "Coders' one-line summary: blocks sites; shows an angry face" in build_user_prompt(listing, [SUMMARISED])
    assert "angry face" not in build_jev_request(listing, [SUMMARISED], JEV_MODEL).state["worked_examples"]


def test_examples_carry_the_summary_from_the_coding_sheet():
    listings = pd.DataFrame({"app_key": ["a"], "title": ["A"], "description": ["blocks sites"]})
    coding = pd.DataFrame({"url": ["a"], "summary": ["blocks sites on a list"], "Block": [1]})
    assert load_examples(listings, coding)[0].summary == "blocks sites on a list"


def test_website_text_reaches_the_chat_prompt_but_not_jev(tmp_path):
    web_csv = tmp_path / "websites.csv"
    pd.DataFrame({"app_key": ["new", "other"], "website_text": ["Earn   coins for every focused hour", None]}).to_csv(web_csv, index=False)
    apps = pd.DataFrame({"app_key": ["new", "other"], "title": ["New tool", "Other"], "description": ["blocks sites", "x"]})
    with_site, without_site = to_listings(apps, load_website_text(web_csv))
    assert with_site.website_text == "Earn coins for every focused hour"
    assert "Earn coins for every focused hour" in build_user_prompt(with_site, [BLOCKER])
    assert "Developer's website" not in build_user_prompt(without_site, [BLOCKER])
    assert "Earn coins" not in json.dumps(build_jev_request(with_site, [BLOCKER], JEV_MODEL).state)


def test_no_website_file_means_no_website_text(tmp_path):
    assert load_website_text(None) == {}
    assert load_website_text(tmp_path / "missing.csv") == {}
