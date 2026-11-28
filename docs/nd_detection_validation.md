# ND detection validation

How the regexes in `etl/nd_detection.py` were checked against the real corpus
(`etl.review_corpus.load_review_corpus()`: 921,256 unique reviews, Nov 2026).
Re-run the counts with `python verify_nd_count.py`; cross-check the flags with
`python audit_nd_count.py`.

## Counts before and after

"Before" is the regex that lived in `scrapers/reviews_pipeline.py`, run on the
same de-duplicated corpus with the same junk-title rule.

| Category | Before | After | Gained | Dropped |
|---|---:|---:|---:|---:|
| ADHD | 7,985 | 8,717 | 732 | 0 |
| Autism | 906 | 1,076 | 175 | 5 |
| Other ND | 881 | 1,100 | 310 | 91 |
| **Any ND** | **9,142** | **10,015** | 930 | 57 |

ND reviews by store: Play 5,816 of 743,986 (0.78%), App Store 4,199 of 177,270
(2.37%). 522 reviews are flagged both ADHD and autism.

## Precision: hand-read sample

200 flagged reviews were drawn at random (`random_state=42`), stratified by
category, and each matched passage was read. A "true mention" means the text
refers to the condition (the reviewer's own, someone else's, or the app's
target audience); a false positive is the term used with another meaning.

| Category | Read | True mentions | Precision |
|---|---:|---:|---:|
| ADHD | 80 | 80 | 100% |
| Autism | 60 | 59 | 98% |
| Other ND | 60 | 60 | 100% |
| **Total** | **200** | **199** | **99.5%** |

The one miss is a word-salad review that contains the word "Autism". With
n=200 and one miss, the 95% upper bound on the false-positive rate is about 2.7%.

The random sample is dominated by the unambiguous words ("ADHD", "autistic",
"neurodivergent"), so the risky acronym rules were also read exhaustively or
in large samples:

| Rule | Matches | Read | False positives |
|---|---:|---:|---|
| Upper-case `ADD` in diagnostic context | 320 (255 not otherwise ADHD) | 183 | 0 (one figurative: "Shmoogle's A.D.D. sound byte") |
| Upper-case `ND` + noun / "I'm ND" | ~60 | all | 0 |
| `ASD` | ~130 | all 135 candidates | 0 after the change |
| `SPD`, `RSD`, `PDA profile` | ~25 | all | 0 |

## What changed and why

Recall:
- `ADHDer(s)`, `ADHD'ers`, `ADHD's`, `A.D.H.D`, "attention deficit".
- `AuDHD` / `AuADHD` now counts as both ADHD **and** autism.
- "ADHD" glued to Japanese/Korean text (`ADHDでも…`): `\b` never fires there, so
  letter look-arounds are used instead.
- German `ADHS`, French/Spanish/Portuguese `TDAH`, "déficit de atención/atenção"
  (the iOS file covers 18 storefronts; 393 flagged reviews are not in English).
- `ADD` only in upper case and in a diagnostic context ("I have ADD", "my ADD",
  "ADD/ADHD", "diagnosed with ADD", "ADD brain"). Of 483 upper-case `ADD`
  tokens, 320 match; the rest are the shouted verb ("PLEASE ADD WIDGETS") or
  "ad" misspelt.
- "on the (autism) spectrum", "aspie", neurospicy, `ND folks` / `ND-friendly`,
  `SPD`, `RSD`, rejection sensitivity, PDA profile, dysgraphia, "executive
  disfunction".

Precision:
- Lower-case `asd` needs context ("with asd", "level 1 asd"): alone it is a
  typo ("so I can asd them to a list").
- Bare `ND` is usually a typo for "and"; it needs a noun or "I'm ND".
- "executive function" needs a stated difficulty ("struggle with executive
  functioning", "executive function issues"). This is the main source of the
  91 dropped Other-ND reviews; some were genuine, most were neutral copy.
- "sensory" counts only as "sensory processing / issues / needs /
  sensitivities / -friendly / seeking". "Sensory overload" and "a sensory
  experience" are everyday or marketing language.
- Titles that are an app name or version string are never scanned (see
  `flag_junk_titles` in `etl/review_corpus.py`): 30 keyless rows per app carry
  titles such as "Inflow - Manage your ADHD".

Deliberately not counted: `OCD` (184 mentions, roughly a quarter are jokes such
as "my OCD heart", and it is not in the project's ND definition), "time
blindness", "hyperfocus", "neurotypical", and `TDA`/`TSA`/`TEA` (too ambiguous).

## Limits

- Recall was improved against the gaps found by searching the corpus for
  candidate terms; it has not been measured against a hand-labelled set of
  unflagged reviews, so the true miss rate is unknown.
- Non-English coverage is limited to the acronyms above.
- A "true mention" is not the same as "written by a neurodivergent user":
  "I don't have ADHD but…" and "great for kids with autism" both count.
