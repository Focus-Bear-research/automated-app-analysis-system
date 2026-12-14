"""Remove apps that llm/app_taxonomy.py judged not relevant from the app list.

The scrape keeps anything that matches a keyword such as "focus" or "block",
which lets in general AI assistants, office suites, call blockers and prayer
apps. Once an app has been labelled ``not_relevant`` it is moved from the
clean list to the dropped list, with the reason recorded.

    python -m etl.app_scope --apps data/curated/apps_all_clean.csv \
        --dropped data/curated/apps_dropped.csv --taxonomy data/curated/app_taxonomy.csv

Apps the taxonomy has not labelled yet are kept.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

COL_APP_KEY = "app_key"
COL_IN_SCOPE = "in_scope"
COL_DROP_REASON = "drop_reason"
OUT_OF_SCOPE = 0
DROP_REASON_NOT_RELEVANT = "not_relevant_app_type"


def split_by_scope(apps: pd.DataFrame, taxonomy: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(apps to keep, apps to drop). Only an explicit out-of-scope label drops an app."""
    out_of_scope_keys = set(taxonomy.loc[taxonomy[COL_IN_SCOPE] == OUT_OF_SCOPE, COL_APP_KEY])
    is_out_of_scope = apps[COL_APP_KEY].isin(out_of_scope_keys)
    return apps[~is_out_of_scope], apps[is_out_of_scope].assign(**{COL_DROP_REASON: DROP_REASON_NOT_RELEVANT})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apps", type=Path, required=True)
    parser.add_argument("--dropped", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    args = parser.parse_args()
    kept, newly_dropped = split_by_scope(pd.read_csv(args.apps, low_memory=False), pd.read_csv(args.taxonomy))
    already_dropped = pd.read_csv(args.dropped, low_memory=False) if args.dropped.exists() else pd.DataFrame()
    kept.to_csv(args.apps, index=False)
    pd.concat([already_dropped, newly_dropped], ignore_index=True).drop_duplicates(COL_APP_KEY, keep="last").to_csv(args.dropped, index=False)
    print(f"[app-scope] kept={len(kept)} dropped as not relevant={len(newly_dropped)} -> {args.apps} / {args.dropped}")


if __name__ == "__main__":
    main()
