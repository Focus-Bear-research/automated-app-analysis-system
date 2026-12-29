# Focus Bear competitor review analysis

Scrapes listings and reviews of focus, blocking, habit and ADHD apps from Google Play, the
App Store and the Chrome Web Store, and turns them into a dashboard that answers:

- what do users of competing apps complain about, and praise?
- what do reviewers who mention ADHD, autism or another ND condition say?
- which features do competitors advertise?
- which of the apps studied by [Lyngs et al. (2019)](https://www.sciencedirect.com/science/article/pii/S1071581922000957) are still around?

## Quick start

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/streamlit run app.py
```

The dashboard reads small committed tables (`data/dashboard/`, `data/curated/`), so it works
from a plain clone. Rebuilding those tables needs the full review corpus, which is in Git LFS:

```bash
git lfs install && git lfs pull
.venv/bin/python -m etl.build_dashboard_tables
```

## Pipeline

`python scripts/refresh_all.py --dry-run` prints every step as a command you can also run by hand.

| Step | Command | Output |
|---|---|---|
| `scrape` | `scrapers.scrape_pipeline full` | `data/input/full_dump.jsonl` |
| `normalize`, `clean` | `etl/normalize_apps.py`, `etl.clean_apps` | `data/curated/apps_all_clean.csv` |
| `websites` | `etl.scrape_websites` | `data/curated/websites.csv` |
| `reviews` | `scrapers.reviews_pipeline all` | `data/curated/reviews_latest.csv` (merged into the corpus on load) |
| `play-reviews` | `scrapers.reviews_pipeline all --only-new --stores play` | `data/curated/play_reviews.csv.gz`: Play reviews newer than the newest saved one per app (also run monthly) |
| `features` | `llm.feature_flags` | `data/curated/features_heuristic.csv` |
| `features-llm` (opt-in, `--use-llm`) | `llm.feature_llm` | `data/curated/features_llm.csv` |
| `app-taxonomy`, `app-scope` (opt-in, `--use-llm`) | `llm.app_taxonomy`, `etl.app_scope` | `data/curated/app_taxonomy.csv` (app type and seven mechanisms beyond the Lyngs clusters); apps labelled not relevant move from `apps_all_clean.csv` to `apps_dropped.csv` |
| `features-lyngs-coder` (opt-in, `--use-llm`) | `llm.lyngs_coder` | `data/curated/features_lyngs_coder.csv` (the four Lyngs clusters; preferred over the other two sources) |
| `feature-matrix` | `etl.build_feature_matrix` | `data/curated/features_matrix_*.csv` |
| `complaints` | `scripts/analyze_competitor_complaints.py` | `data/curated/competitor_complaints_*.csv` |
| `dashboard` | `etl.build_dashboard_tables` | `data/dashboard/*` |

Steps that call a model are off by default: `--use-llm` labels features with Claude Sonnet 5.5 through the local `claude` CLI (needs a Claude Code login; no API key, and each run prints the tokens it used) and with Jev (`TYPESAFE_AI_API_KEY`). `--provider bedrock` is the alternative on a machine without that login. OpenAI is not used anywhere. And
`--classify-complaints` needs `TYPESAFE_API_KEY` (Jev).

## The review corpus

`etl/review_corpus.py` is the only way code should read reviews. `load_review_corpus()` merges
`data/curated/reviews.csv.gz` (the archive, scraped on 21 Oct 2026), `data/curated/ios_reviews.csv.gz` and
`data/curated/play_reviews.csv.gz` (the Play reviews since the archive) (all Git LFS) and, when present, a fresh
scrape in `reviews_latest.csv`; repairs rows with a missing store or app key; removes duplicates;
flags reviews that mention an ND condition (`etl/nd_detection.py`); and detects language.

Reviews that only Apple's "most helpful" feed returned are marked `is_helpful_only`. They are not a random
sample, so use `representative_reviews()` for rating shares, averages and trends.

## How far to trust each number

| Measure | Method | Check | Write-up |
|---|---|---|---|
| Sentiment | Star rating (`etl/sentiment.py`) | 89% agreement with hand labels on 150 multilingual reviews; VADER scored 32% | `docs/sentiment_validation.md` |
| Complaint themes | Jev (`etl/complaint_themes.py`) | 82% agreement, kappa 0.77, on 100 hand-labelled reviews | `data/labels/complaint_analysis_agreement_report.md` |
| ND mentions | Keyword rules (`etl/nd_detection.py`) | 199 of 200 randomly sampled flagged reviews are real mentions; recall not measured | `docs/nd_detection_validation.md` |
| Features | Keyword rules over listings (`llm/feature_flags.py`) | Against the Lyngs hand coding on 188 held-out apps (2018 listings): keyword rules 79% agreement, kappa 0.56; LLM extractor (Sonnet 5.5) 88%, kappa 0.74; Lyngs coder (`llm/lyngs_coder.py`, the study's codebook plus its most similar coded apps as examples) 91%, kappa 0.82. The pipeline runs it as Jev first, then Sonnet 5.5 for the 41% of apps Jev is unsure about: 92%, kappa 0.84 (Jev alone: 90%, kappa 0.80). On the 72 surviving apps: keyword rules 79%, kappa 0.58; LLM extractor 85%, kappa 0.71 | `docs/lyngs_comparison.md`, `docs/feature_validation.md` |
| App survival | One rule per store (`scripts/survivorship_scraper.py`) | Spot-checked against live store pages | - |
| 2018 baseline for the Lyngs apps | The study's own store scrape from OSF (`scripts/build_lyngs_2018_snapshot.py`) | All 380 apps matched by store id | - |

The earlier "78.57% LLM match rate" does not hold up: most of the predictions behind it were failed
API calls recorded as "absent" or copies of the answer key. See `docs/feature_validation.md`.

## Layout

```
app.py, dashboard/     Streamlit dashboard: a router and one module per page
scrapers/              store listing and review scrapers, app discovery
etl/                   corpus loader, cleaning, summaries, dashboard tables, metrics
llm/                   feature registry, keyword flags, optional LLM extraction
scripts/               pipeline runner and one-off analyses and validations
data/curated/          app lists, review corpus, complaint labels, feature tables
data/dashboard/        tables the dashboard reads
data/labels/           hand-labelled review sets and model answers
data/validation/       feature ground truth and validation results
tests/                 pytest suite (`.venv/bin/pytest`); CI also runs `ruff check`
docs/                  validation write-ups and the original project reports
```

## Development

```bash
.venv/bin/pytest          # tests marked `corpus` skip themselves without the LFS file
.venv/bin/ruff check .
```

## Two category lists

- **Lyngs clusters** (block/removal, self-tracking, goal advancement, reward/punishment): the study's own scheme, coded by `llm/lyngs_coder.py`, and what the survivorship analysis uses.
- **App type and extended mechanisms** (`llm/app_taxonomy.py`): what kind of app it is (blocker, focus timer, habit, planner, meditation, parental control, ADHD, other, not relevant) and seven mechanisms the Lyngs clusters have no word for (planning, habit building, mindfulness, mood journaling, social accountability, coaching, external supervision). These have no hand-coded ground truth yet; the blind review (`docs/blind_review_instructions.md`) is what checks them.

## Refresh cadence

- **Monthly, automatic:** `.github/workflows/monthly-refresh.yml` re-checks which Lyngs apps are still listed and what every app charges, adds the Google Play reviews posted since the last run, rebuilds the tables derived from them, and opens a pull request with the changes. It can also be started by hand from the Actions tab.
- **By hand, when a fresh picture is wanted:** `python scripts/refresh_all.py --use-llm` on a machine with a Claude Code login and `TYPESAFE_AI_API_KEY`. This is the full scrape, review collection and Sonnet/Jev labelling, which cannot run in GitHub Actions. App Store reviews are refreshed by hand with `python -m scrapers.ios_reviews --method rss`.

The dashboard sidebar shows the date of the newest review in each store and of the last store-listing check. If one store's date is well behind the other's, its reviews have not been refreshed.
