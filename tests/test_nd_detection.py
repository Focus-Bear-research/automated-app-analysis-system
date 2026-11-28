import pandas as pd
import pytest

from etl.nd_detection import (
    CATEGORY_ADHD,
    CATEGORY_AUTISM,
    CATEGORY_OTHER_ND,
    ND_CATEGORIES,
    get_nd_categories,
    is_special_review,
    nd_category_flags,
)

ADHD, AUTISM, OTHER = CATEGORY_ADHD, CATEGORY_AUTISM, CATEGORY_OTHER_ND

# (review body, expected categories)
POSITIVE_CASES = [
    # --- ADHD
    ("As someone with ADHD this app really helps me focus", [ADHD]),
    ("great for adhd brains", [ADHD]),
    ("So helpful for ADHDers!!!", [ADHD]),
    ("as an ADHD-er I love it", [ADHD]),
    ("Perfect for an ADHDer.", [ADHD]),
    ("imho great for ADHD’ers", [ADHD]),
    ("My ADHD's worst enemy is this paywall", [ADHD]),
    ("those suffering from A.D.H.D and P.T.S.D", [ADHD]),
    ("ADHDでもだいぶ集中できます", [ADHD]),
    ("Inflow has helped me with my attention deficit", [ADHD]),
    ("diagnosed Attention-Deficit, this app helps", [ADHD]),
    ("Für Erwachsene mit ADHS ist es super", [ADHD]),
    ("Para quem tem TDAH é ótimo", [ADHD]),
    ("para quem tem déficit de atenção", [ADHD]),
    ("I have ADD and this timer helps a lot", [ADHD]),
    ("Keeps my ADD in check", [ADHD]),
    ("I was diagnosed with ADD a few years ago", [ADHD]),
    ("Great for people with ADD who forget chores", [ADHD]),
    ("perfect for ADD/ADHD people", [ADHD]),
    ("high functioning ADHD/ADD here", [ADHD]),
    ("Having ADD and working from home is hard", [ADHD]),
    ("I have severe ADD and this helps", [ADHD]),
    ("This ADD brain thanks you!", [ADHD]),
    ("I have A.D.D. so it helps keep me in check", [ADHD]),
    # --- autism
    ("My autism makes routines hard, this app helps", [AUTISM]),
    ("I am autistic and this is great", [AUTISM]),
    ("diagnosticada com autismo", [AUTISM]),
    ("Diagnosed with Asperger's last year, this app helps a ton", [AUTISM]),
    ("I have aspergers and find this useful", [AUTISM]),
    ("turns out I'm an Aspie", [AUTISM]),
    ("My son is on the spectrum and loves it", [AUTISM]),
    ("I am on the autism spectrum", [AUTISM]),
    ("actually a good app for kids with ASD", [AUTISM]),
    ("I have level 1 asd and this app helps me", [AUTISM]),
    ("best app for asd kids", [AUTISM]),
    # --- both
    ("I am autistic and have ADHD, this app is great for both", [ADHD, AUTISM]),
    ("as an AuDHD adult the routine builder is the only thing that sticks", [ADHD, AUTISM]),
    ("Finally something intuitive for my AuADHD brain", [ADHD, AUTISM]),
    ("I'm AUDHD and bipolar", [ADHD, AUTISM]),
    ("My 9 year old has ASD and ADHD", [ADHD, AUTISM]),
    ("The BEST schedule App for adult ASD + ADD", [ADHD, AUTISM]),
    ("suspect myself to have adhd or asd", [ADHD, AUTISM]),
    # --- other ND
    ("As a neurodivergent adult, I use this daily", [OTHER]),
    ("made for neurodiverse people", [OTHER]),
    ("support for neuro-divergence", [OTHER]),
    ("Neuro divergents unite!", [OTHER]),
    ("Neurospicy? Get it!!", [OTHER]),
    ("I have two neuro-spicey kiddos", [OTHER]),
    ("I have dyslexia and this font helps", [OTHER]),
    ("dyspraxia and dyscalculia make this hard", [OTHER]),
    ("my Tourette's makes typing hard", [OTHER]),
    ("great sensory processing support for my kid", [OTHER]),
    ("as someone with sensory issues the haptics bother me", [OTHER]),
    ("such a calming sensory-friendly app", [OTHER]),
    ("helps with my executive dysfunction", [OTHER]),
    ("helps with executive disfunction", [OTHER]),
    ("I struggle with executive functioning", [OTHER]),
    ("Best app for executive functioning issues ever", [OTHER]),
    ("Great for ND folk", [OTHER]),
    ("The app is not ND friendly", [OTHER]),
    ("So useful! I'm ND and struggle with task initiation", [OTHER]),
    ("My 5 yo daughter with SPD struggles with tasks", [OTHER]),
    ("learning about Rejection Sensitive Dysphoria", [OTHER]),
    ("We have a child with a PDA profile", [OTHER]),
    ("ADHD, dyslexic and dyspraxic", [ADHD, OTHER]),
]

NEGATIVE_CASES = [
    "Please add dark mode",
    "PLEASE PLEASE ADD WIDGETS. THIS APP IS OTHERWISE PERFECT",
    "EDITED TO ADD: I did a reinstall and it works",
    "THIS ADD IS ANNOYING IT LITERALLY DOES NOT END",
    "WAYYYYYY TO MANY ADD",
    "I HAVE TO PAY MONEY JUST TO ADD A REMINDER?",
    "they charge more for ADD free version",
    "I can add tasks quickly",
    "I heard about this on the adhdvision channel",
    "so I can asd them to a list and check them off",
    "asd",
    "A wide spectrum of meditation types",
    "recovery on the bipolar spectrum",
    "The VPN disables my Spectrum TV app",
    "gud ND surprised",
    "its simple ND clean",
    "2 ND reason I will always use it",
    "a cool sensory experience as well as visual",
    "Too technical, didn't like it. Sensory overload",
    "Soft, soothing voice in the Sensory-Awareness guided meditation",
    "helps kids build executive function skills",
    "set the spd to fast",
    "that old-school PDA feel",
    "I'm very OCD about my lists",
    "Great pomodoro timer, keeps me focused",
    "",
]


@pytest.mark.parametrize(("body", "expected"), POSITIVE_CASES)
def test_mentions_are_detected(body, expected):
    assert get_nd_categories("", body) == expected


@pytest.mark.parametrize("body", NEGATIVE_CASES)
def test_lookalikes_are_not_flagged(body):
    assert get_nd_categories("", body) == []
    assert not is_special_review("", body)


def test_title_is_searched_too():
    assert get_nd_categories("ADHD friendly", "love it") == [ADHD]
    assert is_special_review("Autistic and happy", None)


def test_none_inputs_are_safe():
    assert get_nd_categories(None, None) == []


def test_vectorised_flags_agree_with_per_review_detector():
    # nd_category_flags pre-screens rows with literal anchors; this guards
    # against an anchor list drifting out of sync with its regex.
    bodies = pd.Series([body for body, _ in POSITIVE_CASES] + NEGATIVE_CASES)
    titles = pd.Series([""] * len(bodies))
    flags = nd_category_flags(titles, bodies)
    assert list(flags.columns) == list(ND_CATEGORIES)
    for index, body in bodies.items():
        expected = get_nd_categories("", body)
        assert [category for category in ND_CATEGORIES if flags.at[index, category]] == expected, body


def test_vectorised_flags_handle_missing_text():
    flags = nd_category_flags(pd.Series([None, "ADHD"]), pd.Series(["I have autism", None]))
    assert flags[AUTISM].tolist() == [True, False]
    assert flags[ADHD].tolist() == [False, True]
