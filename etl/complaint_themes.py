# etl/complaint_themes.py
# =====================================================================
# Complaint themes and the Jev question   (complaint analysis)
# =====================================================================
# One place for the themes, so the agreement test
# (scripts/compare_jev_test_set.py) and the full analysis
# (scripts/analyze_competitor_complaints.py) always ask Jev the same thing.
#
# The descriptions are "version 2": rewritten after reviewing the 28
# disagreements in the first agreement test (mainly: a broken app is
# bugs_crashes, not too_rigid). They match the theme rules in the
# labelling notes. If you change a description here, re-run
# scripts/compare_jev_test_set.py to check agreement again.
# =====================================================================

import hashlib
import json

from typesafe_sdk import Choice

# Exact Jev model, so results don't change when TypeSafe releases a new one.
# 1.16 is TypeSafe's first long-term-support (LTSafe) model: supported until
# at least 16 Dec 2028, with 12 months' notice before it is retired.
JEV_MODEL = "jev-1.16.0"

# Below this confidence, the full analysis stores the theme as "uncertain"
# instead of trusting Jev. In the test set, answers at >= 0.5 confidence
# agreed with the hand labels 86% of the time.
MIN_CONFIDENCE = 0.5

# label -> description Jev reads to decide.
THEMES = {
    "pricing": "Too expensive, a paywall, subscription, billing or refund problems (surprise charges, can't cancel), a free version that's too limited, the price is hidden until after setup, or barriers put there to make users pay.",
    "bugs_crashes": "The app is broken: it crashes, freezes, is slow, gives wrong results, or a feature doesn't work as it should. Includes being locked out or unable to log in or reach their content because the app is failing.",
    "too_easy_to_bypass": "Blocking or limits leak for any reason: the user can get around them, or some apps or sites are not actually blocked or stopped when they should be.",
    "too_rigid": "The app's rules are too strict on purpose: it blocks things the person needs, has no way out in an emergency, or won't let them change or turn off a block. Includes kids complaining that parental controls restrict them. NOT when the app is broken or failing (that is bugs_crashes).",
    "notifications": "Too many, too few, or annoying phone notifications or reminders. Not pop-ups inside the app.",
    "onboarding": "Problems when first setting up or signing up: confusing setup, can't register, stuck on a setup step, needs an invite code, or hard to learn at first.",
    "sync": "Data, purchases or accounts don't carry across devices: no sync between devices, data lost when switching, or problems after getting a new phone or resetting the phone.",
    "missing_feature": "They wanted something the app doesn't have.",
    "other": "None of the above, e.g. ads, can't uninstall, pop-ups asking for a rating, design, or not really a complaint.",
}

# Stored instead of Jev's answer when its confidence is below MIN_CONFIDENCE.
THEME_UNCERTAIN = "uncertain"

# Plain-English theme names for reports and the dashboard.
THEME_DISPLAY_NAMES = {
    "pricing": "Pricing & billing",
    "bugs_crashes": "Bugs & crashes",
    "too_easy_to_bypass": "Too easy to bypass",
    "too_rigid": "Too rigid",
    "notifications": "Notifications",
    "onboarding": "Onboarding & setup",
    "sync": "Sync & devices",
    "missing_feature": "Missing feature",
    "other": "Other",
    THEME_UNCERTAIN: "Uncertain",
}

INSTRUCTIONS = ("This is a negative app store review of a productivity or focus app. "
                "What is the reviewer's MAIN complaint? If there are several, pick the one "
                "they write the most about or are angriest about.")

# The question sent to Jev with each review. Jev must pick exactly one label.
QUESTION = Choice(instructions=INSTRUCTIONS, criteria=THEMES)

# Short fingerprint of the model + question. Both scripts store it next to
# each cached answer and only reuse answers with the same fingerprint, so
# editing a description or the model re-asks Jev instead of silently
# reusing answers to the old question.
PROMPT_VERSION = hashlib.sha256(
    json.dumps([JEV_MODEL, INSTRUCTIONS, THEMES], sort_keys=True).encode()
).hexdigest()[:12]
