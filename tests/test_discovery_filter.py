import json
from pathlib import Path

import pytest
import yaml

from scrapers.discovery.filtering import has_strong_title_signal, keep_title_or_desc
from scrapers.scrape_pipeline import cap_per_store, prefilter_rows

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRAPED_APPS_PATH = REPO_ROOT / "data" / "raw" / "apps_full_all.jsonl"
DISCOVERY_CONFIG_PATH = REPO_ROOT / "scrapers" / "discovery.yml"

# Real competitors the substring-based filter used to drop, by store id.
NAMED_COMPETITORS = {
    "cc.forestapp": "Forest (Play)",
    "id866450515": "Forest (iOS)",
    "com.withopal.opal": "Opal (Play)",
    "id1497465230": "Opal (iOS)",
    "to.freedom.android2": "Freedom (Play)",
    "id1269788228": "Freedom (iOS)",
    "abdkjmofmjelgafcdffaimhgdgpagmop": "Freedom (Chrome)",
    "id1480220328": "Tiimo (iOS)",
    "laankejkbhbdhmipfmgcngdelahlfoji": "StayFocusd (Chrome)",
    "io.unorderly.structured": "Structured (Play)",
    "id1499198946": "Structured (iOS)",
    "co.blocksite": "BlockSite (Play)",
    "id1474967653": "BlockSite (iOS)",
    "eiimnmioipafcokbfikbljfdeojpcgbh": "BlockSite (Chrome)",
    "wtf.riedel.onesec": "one sec (Play)",
    "id1110684238": "Brain.fm (iOS)",
}
MIN_SHARE_KEPT = 0.85


@pytest.fixture(scope="module")
def filter_terms():
    filters = yaml.safe_load(DISCOVERY_CONFIG_PATH.read_text())["filters"]
    return filters["include_terms"], filters["exclude_terms"]


@pytest.fixture(scope="module")
def scraped_apps():
    with SCRAPED_APPS_PATH.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_named_competitors_survive_with_their_real_metadata(scraped_apps, filter_terms):
    include_terms, exclude_terms = filter_terms
    apps_by_id = {app["id"]: app for app in scraped_apps}
    missing = sorted(set(NAMED_COMPETITORS) - set(apps_by_id))
    assert not missing, f"fixture data no longer has: {missing}"
    dropped = [
        name for app_id, name in NAMED_COMPETITORS.items()
        if not keep_title_or_desc(apps_by_id[app_id]["title"], apps_by_id[app_id]["description"],
                                  include_terms, exclude_terms)
    ]
    assert dropped == []


def test_filter_keeps_most_scraped_apps(scraped_apps, filter_terms):
    include_terms, exclude_terms = filter_terms
    kept = prefilter_rows(scraped_apps, include_terms, exclude_terms, protected_ids=set())
    assert len(kept) / len(scraped_apps) >= MIN_SHARE_KEPT


@pytest.mark.parametrize("title", [
    "Neon Wallpaper Themes HD",
    "Brave Browser & Search Engine",
    "Free VPN Proxy",
    "Meditation Music",
    "Icon Pack Studio",
])
def test_non_competitors_are_excluded_by_title(title, filter_terms):
    include_terms, exclude_terms = filter_terms
    assert not keep_title_or_desc(title, "Boost your productivity and focus.", include_terms, exclude_terms)


def test_exclude_terms_only_match_whole_words_in_the_title(filter_terms):
    include_terms, exclude_terms = filter_terms
    description = "A habit tracker with a home-screen widget, music and video lessons in your browser."
    assert keep_title_or_desc("Daily Streaks", description, include_terms, exclude_terms)
    # "icon" must not fire inside "iconic", nor "game" inside "gamefied".
    assert keep_title_or_desc("Iconic Gamefied Tasks", "build a study routine", include_terms, exclude_terms)


def test_strong_title_signal_beats_an_exclude_term(filter_terms):
    include_terms, exclude_terms = filter_terms
    assert has_strong_title_signal("Brain.fm: Focus & Sleep Music")
    assert keep_title_or_desc("Focus Widget Launcher", "", include_terms, exclude_terms)
    assert keep_title_or_desc("ADHD Games for Adults", "", include_terms, exclude_terms)


def test_seed_apps_are_never_dropped(filter_terms):
    include_terms, exclude_terms = filter_terms
    rows = [{"id": "seed.app", "title": "Wallpaper Game", "description": ""},
            {"id": "other.app", "title": "Wallpaper Game", "description": ""}]
    kept = prefilter_rows(rows, include_terms, exclude_terms, protected_ids={"seed.app"})
    assert [row["id"] for row in kept] == ["seed.app"]


def test_apps_matching_nothing_are_dropped(filter_terms):
    include_terms, exclude_terms = filter_terms
    assert not keep_title_or_desc("Google Slides", "Create presentations.", include_terms, exclude_terms)


def test_candidate_cap_is_applied_per_store():
    ids_by_store = {
        "PlayStore": [f"play{i}" for i in range(10)] + ["play0"],
        "ChromeWS": [f"cws{i}" for i in range(4)],
        "AppStore": [f"id{i}" for i in range(7)],
    }
    items = cap_per_store(ids_by_store, max_per_store=5)
    per_store = {store: [item["id"] for item in items if item["store"] == store] for store in ids_by_store}
    assert per_store["PlayStore"] == [f"play{i}" for i in range(5)]
    assert len(per_store["ChromeWS"]) == 4
    # iOS used to get only the room Play and CWS left under one shared cap.
    assert len(per_store["AppStore"]) == 5


def test_excluded_apps_are_dropped_even_from_the_seeds(filter_terms):
    include_terms, exclude_terms = filter_terms
    rows = [{"id": "seed.app", "app_key": "play:seed.app", "title": "Focus Timer", "description": ""},
            {"id": "listed.app", "app_key": "play:listed.app", "title": "ADHD Focus Timer", "description": ""},
            {"id": "chat.app", "app_key": "play:chat.app", "title": "Grok • Smartest AI Advisor",
             "description": "Focus on your productivity."}]
    kept = prefilter_rows(rows, include_terms, exclude_terms, protected_ids={"seed.app", "chat.app"},
                          excluded_app_keys={"play:listed.app"})
    assert [row["id"] for row in kept] == ["seed.app"]
