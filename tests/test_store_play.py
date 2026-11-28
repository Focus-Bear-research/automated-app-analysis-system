from scrapers.store_play import pick_play_category

KIDS_NAV_LINK = {"href": "/store/apps/category/FAMILY", "text": "Kids", "itemprop": None}


def test_site_navigation_kids_link_is_not_the_category():
    links = [KIDS_NAV_LINK, {"href": "/store/apps/category/PRODUCTIVITY", "text": "Productivity", "itemprop": "genre"}]
    assert pick_play_category(links) == "Productivity"


def test_genre_marked_link_wins_over_earlier_links():
    links = [
        KIDS_NAV_LINK,
        {"href": "/store/apps/category/GAME", "text": "Games", "itemprop": None},
        {"href": "/store/apps/category/HEALTH_AND_FITNESS", "text": " Health & Fitness ", "itemprop": "genre"},
    ]
    assert pick_play_category(links) == "Health & Fitness"


def test_falls_back_to_first_non_navigation_link_without_itemprop():
    links = [KIDS_NAV_LINK, {"href": "https://play.google.com/store/apps/category/EDUCATION?hl=en", "text": "Education"}]
    assert pick_play_category(links) == "Education"


def test_family_subcategories_are_real_categories():
    assert pick_play_category([KIDS_NAV_LINK, {"href": "/store/apps/category/FAMILY_EDUCATION", "text": "Education"}]) == "Education"


def test_no_usable_link_gives_none():
    assert pick_play_category([]) is None
    assert pick_play_category([KIDS_NAV_LINK, {"href": "/store/apps/details?id=x", "text": "x"}]) is None
