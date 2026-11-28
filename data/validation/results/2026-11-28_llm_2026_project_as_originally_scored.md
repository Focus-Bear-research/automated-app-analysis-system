# Feature validation: llm_2026_project_as_originally_scored (2026-11-28)

Blank cells are undefined (for example precision when nothing was predicted present).

| feature | n | n_missing | n_scored | tp | fp | fn | tn | precision | recall | f1 | kappa | accuracy | accuracy_ci95_low | accuracy_ci95_high | baseline_majority_accuracy | baseline_always_positive_accuracy | baseline_always_positive_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| block_removal | 14 | 0 | 14 | 2 | 0 | 7 | 5 | 1.0 | 0.222 | 0.364 | 0.169 | 0.5 | 0.268 | 0.732 | 0.643 | 0.643 | 0.783 |
| goal_advancement | 14 | 0 | 14 | 3 | 0 | 3 | 8 | 1.0 | 0.5 | 0.667 | 0.533 | 0.786 | 0.524 | 0.924 | 0.571 | 0.429 | 0.6 |
| reward_punishment | 14 | 0 | 14 | 2 | 0 | 4 | 8 | 1.0 | 0.333 | 0.5 | 0.364 | 0.714 | 0.454 | 0.883 | 0.571 | 0.429 | 0.6 |
| self_tracking | 14 | 0 | 14 | 3 | 0 | 8 | 3 | 1.0 | 0.273 | 0.429 | 0.138 | 0.429 | 0.214 | 0.674 | 0.786 | 0.786 | 0.88 |
| ALL | 56 | 0 | 56 | 10 | 0 | 22 | 24 | 1.0 | 0.312 | 0.476 | 0.28 | 0.607 | 0.476 | 0.724 | 0.571 | 0.571 | 0.727 |
