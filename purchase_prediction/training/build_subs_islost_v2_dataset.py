"""
Build the labeled dataset for is_lost, redesigned per explicit 2026-09-15
correction: the cohort must be EVERY first-time subs visitor (any outcome —
app_exit at subs, navigate to real content, or unresolved), NOT restricted
to users already known to app_exit at subs. "app_exit at subs" is only a
CONDITION inside the is_lost label itself, not a cohort filter:

    is_lost = 1  iff  (user has an app_exit event while up_screen_open='subs',
                        at ANY point — not just during this specific visit)
                       AND (user never views SummaryVC, ever)
    is_lost = 0  otherwise (includes: navigated to real content, no app_exit
                 at subs ever found, or did return to SummaryVC)

Cohort/checkpoint-boundary mechanics (entry, exit-for-feature-bounding,
outlier cap) reuse build_subs_exit_type_dataset.py's "reached real content
OR app_exit" resolution unchanged — that boundary only bounds which
elapsed_sec checkpoints are valid for a visit, it is NOT what determines the
is_lost label (which is computed globally per user, independent of this
visit's own resolution type).

Usage:
  python build_subs_islost_v2_dataset.py --days 90 [--output parquet]
"""
import argparse, datetime, os, sys

import pandas as pd
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import CH_HOST, CH_PORT, CH_USER, CH_PASSWORD, SOURCE_TABLE
from training.build_d0_dismiss_dataset import fetch_d0_dismiss_dataset
from training.build_subs_exit_type_dataset import fetch_cohort, expand_checkpoints as _expand_base
from training.build_subs_dwell_dataset import fetch_clicks
from features.feature_engineering import D0_DISMISS_FEATURE_COLS
from features.labeling import fetch_return_activity_events, label_is_lost

# ── is_lost's "app_exit at subs, ANY time" half — global per user, not
# bounded to this specific visit (see module docstring).
APP_EXIT_AT_SUBS_SQL = """
SELECT DISTINCT user_pseudo_id
FROM {source}
WHERE event_name='app_exit' AND up_screen_open='subs'
"""


def fetch_app_exit_at_subs_users(client: Client) -> set:
    rows = client.execute(APP_EXIT_AT_SUBS_SQL.format(source=SOURCE_TABLE))
    return {r[0] for r in rows}


def expand_checkpoints(cohort: pd.DataFrame, clicks: pd.DataFrame) -> pd.DataFrame:
    """Same checkpoint/click mechanics as build_subs_exit_type_dataset.py,
    just drops that script's is_app_exit column (replaced by is_lost,
    computed separately below since it's a GLOBAL per-user fact, not
    something expand_checkpoints can know from a single visit's rows)."""
    df = _expand_base(cohort, clicks)
    return df.drop(columns=["is_app_exit"])


def fetch_subs_islost_v2_dataset(client: Client, min_date: str, max_date: str) -> pd.DataFrame:
    cohort = fetch_cohort(client, min_date, max_date)
    if cohort.empty:
        return cohort

    from training.build_subs_exit_type_dataset import COHORT_SQL
    cohort_sql_filled = COHORT_SQL.format(source=SOURCE_TABLE, min_date=min_date, max_date=max_date)
    clicks = fetch_clicks(client, cohort_sql_filled)
    print(f"  click_btn_ev rows fetched for cohort users: {len(clicks):,}")

    expanded = expand_checkpoints(cohort, clicks)
    print(f"  Checkpoint rows (data augmentation): {len(expanded):,} from {len(cohort):,} visits")

    print("  Fetching static 16-feature profile (reusing build_d0_dismiss_dataset)...")
    min_profile_date = (datetime.date.fromisoformat(min_date) - datetime.timedelta(days=3)).isoformat()
    max_profile_date = datetime.date.today().isoformat()
    profile_df = fetch_d0_dismiss_dataset(client, min_profile_date, max_profile_date)
    keep_cols = ["user_pseudo_id"] + D0_DISMISS_FEATURE_COLS
    profile_df = profile_df[[c for c in keep_cols if c in profile_df.columns]]

    df = expanded.merge(profile_df, on="user_pseudo_id", how="left")
    missing_profile = df[D0_DISMISS_FEATURE_COLS[0]].isna().mean() * 100
    print(f"  Rows missing static profile: {missing_profile:.1f}%")
    before = len(df)
    df = df.dropna(subset=[D0_DISMISS_FEATURE_COLS[0]]).reset_index(drop=True)
    print(f"  Dropped {before - len(df):,} rows without a profile match -> {len(df):,} rows remain")

    # ── is_lost: (app_exit at subs, ANY time) AND (never SummaryVC) ──────
    print("  Computing is_lost = (app_exit at subs, any time) AND (never SummaryVC)...")
    app_exit_users = fetch_app_exit_at_subs_users(client)
    df["_had_app_exit_at_subs"] = df["user_pseudo_id"].isin(app_exit_users)
    print(f"    Users with app_exit at subs (any time, global check): {len(app_exit_users):,}")

    min_ev_churn = min_date
    max_ev_churn = datetime.date.today().isoformat()
    activity_rows = fetch_return_activity_events(client, SOURCE_TABLE, min_ev_churn, max_ev_churn)
    never_summaryvc = label_is_lost(
        zip(df["user_pseudo_id"], [None] * len(df)), activity_rows
    )
    df["_never_summaryvc"] = pd.Series(never_summaryvc, index=df.index).astype(bool)

    df["is_lost"] = (df["_had_app_exit_at_subs"] & df["_never_summaryvc"]).astype(int)
    df = df.drop(columns=["_had_app_exit_at_subs", "_never_summaryvc"])

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--output", choices=["parquet", "clickhouse"], default="parquet")
    args = parser.parse_args()

    client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)
    max_date = datetime.date.today().isoformat()
    min_date = (datetime.date.today() - datetime.timedelta(days=args.days)).isoformat()

    print(f"Fetching subs is_lost-v2 dataset [{min_date} .. {max_date}] ...")
    df = fetch_subs_islost_v2_dataset(client, min_date, max_date)
    if df.empty:
        print("  No rows returned - nothing to save.")
        return df

    print(f"  Final rows: {len(df):,}  |  distinct visits: {df['user_pseudo_id'].nunique():,}")
    print(f"  is_lost rate: {df['is_lost'].mean()*100:.2f}%")

    if args.output == "parquet":
        os.makedirs("data", exist_ok=True)
        df.to_parquet("data/subs_islost_v2_dataset.parquet", index=False)
        print("\nSaved: data/subs_islost_v2_dataset.parquet")

    return df


if __name__ == "__main__":
    main()
