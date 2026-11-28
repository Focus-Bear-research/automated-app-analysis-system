# Feature validation: regex_baseline (2026-11-28)

Blank cells are undefined (for example precision when nothing was predicted present).

| feature | n | n_missing | n_scored | tp | fp | fn | tn | precision | recall | f1 | kappa | accuracy | accuracy_ci95_low | accuracy_ci95_high | baseline_majority_accuracy | baseline_always_positive_accuracy | baseline_always_positive_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| block_removal | 14 | 0 | 14 | 8 | 4 | 1 | 1 | 0.667 | 0.889 | 0.762 | 0.103 | 0.643 | 0.388 | 0.837 | 0.643 | 0.643 | 0.783 |
| goal_advancement | 14 | 0 | 14 | 4 | 3 | 2 | 5 | 0.571 | 0.667 | 0.615 | 0.286 | 0.643 | 0.388 | 0.837 | 0.571 | 0.429 | 0.6 |
| reward_punishment | 14 | 0 | 14 | 5 | 1 | 1 | 7 | 0.833 | 0.833 | 0.833 | 0.708 | 0.857 | 0.601 | 0.96 | 0.571 | 0.429 | 0.6 |
| self_tracking | 14 | 0 | 14 | 10 | 3 | 1 | 0 | 0.769 | 0.909 | 0.833 | -0.12 | 0.714 | 0.454 | 0.883 | 0.786 | 0.786 | 0.88 |
| ALL | 56 | 0 | 56 | 27 | 11 | 5 | 13 | 0.711 | 0.844 | 0.771 | 0.398 | 0.714 | 0.585 | 0.816 | 0.571 | 0.571 | 0.727 |
