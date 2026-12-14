# Blind review of the Lyngs cluster labels

The sheet `data/validation/blind_review/lyngs_cluster_review_sheet.csv` holds 146 apps (20% of the 729), drawn at random. For each app, decide the four clusters yourself from the store listing (open `store_url` and look at the screenshots too). Do not open `data/curated/features_lyngs_coder.csv` or the dashboard until you have finished: the point is that you have not seen the model's answer.

Fill each cluster column with `1` (the app has it) or `0` (it does not). Use `reviewer_notes` for anything you were unsure about.

| Column | Code 1 when the app... |
|---|---|
| `block_removal` | blocks or limits sites, apps, the internet, notifications or calls; hides or removes parts of a site or app (newsfeed, recommendations); uses a blacklist or whitelist; makes a block hard to switch off |
| `self_tracking` | shows the user their own behaviour: a timer or countdown, a history of use or of focus sessions, statistics or charts |
| `goal_advancement` | lets the user set tasks, goals or time limits as targets; reminds them of a goal or of their values; shows motivational quotes; compares behaviour with a goal; redirects them to something more useful |
| `reward_punishment` | gives or takes away points or streaks; has a plant or pet that grows or dies; achievements; sharing or leaderboards; praises, scolds or annoys the user; real-world rewards or penalties (money) |

These are the definitions from Lyngs et al. (2019). Many of the apps are habit trackers, planners or meditation apps, which the study did not cover; apply the definitions as written and note any app where they fit badly.

When the sheet is complete, commit it and run:

    python scripts/blind_review.py score

It prints agreement and kappa per cluster, and separately for the apps Jev decided and the apps Sonnet decided.
