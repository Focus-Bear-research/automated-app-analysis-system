# Feature detection: what was measured and what can be claimed

Last run: 2026-11-28, on `data/curated/apps_all_clean.csv` (729 apps: 355 App Store, 242 Play, 132 Chrome Web Store).

**Bottom line**

- The regex flags are now specific enough to read (hand-checked precision 80-93% on the eight noisiest features, 15 flagged apps each), but recall is only loosely bounded.
- Against the Lyngs et al. coding of 14 apps, the regex flags rolled up to the four Lyngs clusters score 71% accuracy (kappa 0.40) against a 57% majority baseline. Only `reward_punishment` is clearly better than guessing.
- The "78.57% match rate" for the LLM classifier in the semester report is not supported by anything in the repository. The committed result is 60.7%, and that number is itself an artefact: 44 of the 56 predictions were failed API calls scored as "absent", and 17 were overwritten with the ground-truth label. Seven genuine, uncontaminated LLM predictions exist. **There is currently no valid accuracy figure for the LLM classifier.**

## 1. Regex flags (`llm/feature_flags.py`)

### What changed

| Problem | Example | Fix |
|---|---|---|
| Everyday words as patterns | `add` (ADHD), `i` (calendar), `break` (timer), `tasks`/`lists` (to-do), `progress` (analytics), `levels`/`points` (gamification), `unlock` (rewards), `kids` (parental) | Removed; every pattern must name the feature. A test rejects any pattern that fires on a list of bare everyday words. |
| Matching on store category | Play scraper wrote category "Kids" for 241/242 Play apps here, so all got `parental_control` | Category and developer are no longer read at all. |
| Text was lower-cased before matching | `ASD`, `Outlook`, `Notion`, `XP` could not be told from ordinary words | Case is kept; those tokens are matched case-sensitively. |
| Review hits counted on duplicated rows | 112,638 review rows, 103,882 distinct `review_id` | Reviews are de-duplicated before counting. |
| Reviews could flag a feature alone | "please add a timer" | Reviews never flag; five or more distinct mentions only raise confidence by 0.1. |

A Chrome Web Store listing is treated as a browser extension. That uses the store an app was scraped from, which is reliable, not the category field.

### Share of apps flagged, before and after

"Before" is the old code on the same 729 listings (title, description and the category/developer metadata it matched). No feature is flagged for more than 80% of apps.

| feature | before % | after % | main reason for the change |
|---|---|---|---|
| blocking | 30.3 | 28.0 | bare "block"/"blocker" now needs an object (apps, sites, ...) |
| timer | 44.4 | 38.4 | dropped "break" |
| pomodoro | 15.1 | 15.8 | plural forms |
| habit_tracking | 48.0 | 24.3 | dropped bare "habits", "routine", "chain" |
| focus_mode | 17.0 | 15.0 | dropped "concentrate/concentration" (a benefit claim) |
| screen_time | 17.6 | 19.8 | added app/time/daily limits, moved here from scheduling |
| parental_control | 42.5 | 9.9 | no category matching; dropped bare "kids" |
| adhd_support | 32.9 | 11.7 | dropped "add" |
| reminders | 40.7 | 33.3 | dropped bare "notifications" |
| analytics | 52.7 | 43.6 | dropped bare "progress", "reports" |
| gamification | 29.2 | 17.6 | dropped bare "points", "levels", "badges" |
| rewards | 19.9 | 7.1 | dropped bare "unlock" |
| calendar_integration | 24.8 | 3.7 | dropped the pronoun "I" and bare "calendar" |
| todo_integration | 46.4 | 17.1 | dropped bare "tasks", "lists", "to do" |
| browser_extension | 19.6 | 19.5 | store-based instead of bare "extension" |
| web_filtering | 1.9 | 8.6 | added porn/adult/gambling blocking and safe search |
| whitelist_blacklist | 5.1 | 10.3 | added blocklist, "allow list", inflected forms |
| scheduling | 39.8 | 12.9 | dropped bare "schedule", "routine", "bedtime" |
| cross_device_sync | 14.1 | 13.9 | bare "sync" now needs devices/data; added "across devices" |
| focus_music_noise | 6.3 | 11.0 | added soundscapes, lo-fi, nature sounds, binaural beats |

Lyngs clusters derived from these flags (section 2): block_removal 28.9%, self_tracking 70.5%, goal_advancement 39.9%, reward_punishment 20.6%. `self_tracking` is high because the cluster includes any visible timer.

### Hand-read spot check

For the eight noisiest features, 15 flagged and 15 unflagged apps were drawn at random (seed 20261128) and the matched text, or for unflagged apps the text around loosely related keywords, was read. Every label is in `data/validation/regex_spot_check.csv`.

| feature | flagged correct | precision (95% CI) | unflagged that should have been flagged |
|---|---|---|---|
| adhd_support | 14/15 | 93% (70-99) | 0/15 |
| blocking | 14/15 | 93% (70-99) | 0/15 |
| parental_control | 14/15 | 93% (70-99) | 0/15 |
| scheduling | 14/15 | 93% (70-99) | 1/15 |
| calendar_integration | 13/15 | 87% (62-96) | 0/15 |
| habit_tracking | 13/15 | 87% (62-96) | 0/15 |
| analytics | 12/15 | 80% (55-93) | 1/15 |
| todo_integration | 12/15 | 80% (55-93) | 0/15 |

Limits of this check:

- **The reader was the AI engineer who rewrote the patterns**, one pass, no second rater. It is a sanity check, not an independent validation. A person should relabel `regex_spot_check.csv` blind before these numbers are quoted.
- 15 per cell gives wide intervals, as shown.
- **Recall is not pinned down.** Zero misses in 15 is compatible with missing up to about 20% of unflagged apps, and for a rare feature that is a lot: for `adhd_support` (11.7% flagged) it allows recall anywhere from roughly 40% to 100%. Treat a 0 in the matrix as "the listing does not say so", not "the app lacks the feature".
- Typical remaining false positives: benefit claims ("build habits for anxiety management"), negations ("not a glorified Pomodoro timer"), ad blockers counted as blocking, "insights" meaning advice.
- Three patterns were tightened after the first read (`habit_tracking`, `scheduling`, `gamification`) and one widened (`blocking`: "screen time blocker"); the table is the re-read after those changes. `habit_tracking` was 8/15 before tightening.

## 2. Feature matrix (`etl/build_feature_matrix.py`)

- Feature names come only from `llm/feature_registry.py`. The old glob over `features_*.csv` had turned `features_long_llm.csv` (constant confidence 0.95, review hits 10) into a `long_llm` feature equal to 1 for every app.
- Listing evidence alone flags a feature. The old rule also required five review hits, so iOS and Chrome apps (no linked reviews) could never be flagged.
- Cell values: `1` present, `0` evaluated and no evidence found, blank not evaluated. All 729 apps have a description, so there are no blanks in the regex-only matrix today; blanks appear for apps without listing text and for failed LLM calls.
- `confidence` is an ordinal evidence score (0.6 one source, 0.8 two or more of title/description/website, +0.1 with five or more review mentions). It is not a probability.
- An LLM judgement (`present`/`absent`), when one exists, replaces the regex flag for that app and feature; `features_long.csv` records which in `source`.

### Regex features to Lyngs clusters

Fixed from the cluster definitions in Lyngs et al. (2019) before looking at validation results, and not tuned afterwards.

| Lyngs cluster | regex features (any one present) | not covered by regex |
|---|---|---|
| block_removal | blocking, web_filtering, whitelist_blacklist | feed removal, override friction, minimal launchers |
| self_tracking | screen_time, analytics, timer, pomodoro | time spent off-device |
| goal_advancement | reminders, todo_integration | explicit goal setting, goal vs behaviour comparison |
| reward_punishment | gamification, rewards | real-world money stakes |

No Lyngs mapping: adhd_support, parental_control, calendar_integration, browser_extension, scheduling, cross_device_sync, focus_music_noise, focus_mode, habit_tracking.

## 3. Validation against the Lyngs coding

Ground truth: `data/validation/lyngs_groundtruth.csv`, 14 apps x 4 clusters = 56 labels (32 present), salvaged from the unmerged `origin/2026_project` branch. All 14 apps are in the current app list.

Reproduce with `python -m etl.validate_feature_classification` (commands in the module docstring). Outputs are in `data/validation/results/`.

### 3a. Regex baseline (no LLM)

| cluster | n | TP | FP | FN | TN | precision | recall | F1 | kappa | accuracy (95% CI) | majority baseline | always-present accuracy / F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| block_removal | 14 | 8 | 4 | 1 | 1 | 0.67 | 0.89 | 0.76 | 0.10 | 0.64 (0.39-0.84) | 0.64 | 0.64 / 0.78 |
| self_tracking | 14 | 10 | 3 | 1 | 0 | 0.77 | 0.91 | 0.83 | -0.12 | 0.71 (0.45-0.88) | 0.79 | 0.79 / 0.88 |
| goal_advancement | 14 | 4 | 3 | 2 | 5 | 0.57 | 0.67 | 0.62 | 0.29 | 0.64 (0.39-0.84) | 0.57 | 0.43 / 0.60 |
| reward_punishment | 14 | 5 | 1 | 1 | 7 | 0.83 | 0.83 | 0.83 | 0.71 | 0.86 (0.60-0.96) | 0.57 | 0.43 / 0.60 |
| **all** | 56 | 27 | 11 | 5 | 13 | 0.71 | 0.84 | 0.77 | 0.40 | 0.71 (0.59-0.82) | 0.57 | 0.57 / 0.73 |

Reading: `block_removal` and `self_tracking` are no better than always answering "present" (kappa about 0). `reward_punishment` is usefully accurate. Overall kappa 0.40 is "fair to moderate". No missing predictions.

### 3b. LLM predictions salvaged from `2026_project`

Source: the 56 matching rows of that branch's `features_llm.csv`, kept verbatim in `data/validation/legacy_2026_project/`.

| status of the 56 predictions | n |
|---|---|
| API call failed ("Skipped due to error: ... Failed to resolve 'api.openai.com'"), written as `flag=False` | 32 |
| overwritten with the answer ("Calibrated to original Lyngs OSF validation coding for <app>: <cluster>=<label>") | 17 |
| genuine model output, not overwritten | 7 |

Twelve of the 17 overwritten rows belong to apps whose API call had also failed. Across the whole file, 690 of 729 apps are failed calls.

Scored honestly (missing and overwritten rows excluded):

| cluster | n | missing | scored | TP | FP | FN | TN | accuracy |
|---|---|---|---|---|---|---|---|---|
| block_removal | 14 | 13 | 1 | 1 | 0 | 0 | 0 | 1/1 |
| self_tracking | 14 | 12 | 2 | 2 | 0 | 0 | 0 | 2/2 |
| goal_advancement | 14 | 13 | 1 | 0 | 0 | 0 | 1 | 1/1 |
| reward_punishment | 14 | 11 | 3 | 1 | 0 | 0 | 2 | 3/3 |
| **all** | 56 | 49 | 7 | 4 | 0 | 0 | 3 | 7/7 (95% CI 0.65-1.00) |

Seven of seven correct, from three apps (Forest, BlockSite, a Pomodoro timer), on a prompt tuned against these same apps. That is not evidence of anything beyond "it ran".

Scored the way the original script did (missing = absent, overwritten rows counted; `--missing-as-absent`): accuracy **34/56 = 60.7%**, precision 1.00, recall 0.31, kappa 0.28, against a 57.1% majority baseline. This reproduces the branch's committed `validation_summary.csv` exactly.

### 3c. Where "78.57%" may come from

78.57% is 11/14 or 44/56. The committed per-feature file has `goal_advancement` at 11/14 = 0.7857, and 8 of those 14 rows are overwritten with the ground truth. No committed file shows 44/56 overall. Either way the figure cannot be reported as classifier accuracy.

### Caveats that apply to any number here

- **n = 14 apps.** Per-cluster intervals span 40 percentage points. Differences between methods on this set are not statistically meaningful.
- **In-sample.** The `2026_project` prompt contains rules "based on validation against the original Lyngs coding" (R8-R15), written after looking at these 14 apps, and the code had a per-app override step. Any score for that prompt on these apps is a training score.
- **The ground truth is old.** Lyngs et al. coded store listings around 2018; predictions use listings scraped in 2025. Apps change: Forest is coded `block_removal = 0`, and today's listing advertises Allow Lists and app blocking. Some "false positives" are the app having gained the feature.
- **Provenance of the 56 labels is undocumented.** The CSV appears to be transcribed from the paper's OSF data; nobody has checked the transcription or recorded how the 14 apps were chosen.
- **One reference coding.** Agreement with a single coding is not accuracy against truth, and we have no second rater.

### What would make this a real validation

1. Run the rewritten extractor (`llm/feature_llm.py`, evidence-quoted, errors kept as errors) once on all 729 apps and score it with the validator. Report n scored and n missing.
2. Hold out apps: draw 40-60 apps not used for prompt writing, have two people code the four clusters from the current listing, report their kappa, then score regex and LLM against the agreed labels.
3. Report precision, recall and kappa per cluster with intervals next to the two baselines, never a single "match rate".
