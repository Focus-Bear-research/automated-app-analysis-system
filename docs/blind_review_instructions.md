# Blind review of the app labels

A fifth of the apps (146) are coded by people who have not seen the model's answers. This checks three things the models were never tested on for today's apps: whether each app belongs in the dataset, what type of app it is, and which mechanisms it has (the four Lyngs clusters plus seven wider ones).

## How to do it

    python scripts/blind_review_ui.py --reviewer <your-name>

Then open http://localhost:8010. For each app:

1. Read the listing and open the store page to look at the screenshots.
2. Choose the app type (keys `1`–`9`). If it is not a tool for managing attention, time, habits or self-control, choose "not relevant" and save; no further answers are needed.
3. Answer yes or no for each of the eleven mechanisms (`y` / `n` answers the highlighted one and moves on; arrow keys move).
4. Press `Enter` to save and go to the next app.

Answers are saved after every app to `data/validation/blind_review/answers_<your-name>.csv`, so you can stop and resume. `[` and `]` let you go back and change an answer.

## Staying blind

Do not open `features_lyngs_coder.csv`, `app_taxonomy.csv`, `features_long.csv`, the dashboard, or another reviewer's answers file until you have finished. The UI never shows any of them.

## When you have finished

Commit your answers file and run:

    python scripts/blind_review.py score

It prints agreement and Cohen's kappa for the app type and for every mechanism, between each reviewer and the model, and between reviewers. Agreement between two people is the ceiling to hold the model to.
