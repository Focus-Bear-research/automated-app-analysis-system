import pandas as pd

from etl.app_scope import DROP_REASON_NOT_RELEVANT, split_by_scope
from scripts.build_competitor_list import with_taxonomy_groups

APPS = pd.DataFrame({"app_key": ["blocker", "chatbot", "new"], "title": ["Blocker", "Chatbot", "New app"],
                     "group": ["app_blocker", "other", "planner_todo"]})
TAXONOMY = pd.DataFrame({"app_key": ["blocker", "chatbot"], "in_scope": [1, 0], "app_type": ["focus_timer", "not_relevant"]})


def test_only_apps_labelled_out_of_scope_are_dropped():
    kept, dropped = split_by_scope(APPS, TAXONOMY)
    assert list(kept["app_key"]) == ["blocker", "new"]
    assert list(dropped["app_key"]) == ["chatbot"]
    assert (dropped["drop_reason"] == DROP_REASON_NOT_RELEVANT).all()


def test_competitor_groups_follow_the_app_type_and_fall_back_to_keywords():
    grouped = with_taxonomy_groups(APPS, TAXONOMY).set_index("app_key")
    assert "chatbot" not in grouped.index
    assert grouped.loc["blocker", "group"] == "focus_timer"
    assert grouped.loc["new", "group"] == "planner_todo"
