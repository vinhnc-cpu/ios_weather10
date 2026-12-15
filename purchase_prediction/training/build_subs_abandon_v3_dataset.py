"""
Build the labeled dataset for "will this user abandon (app_exit) at their
first subs visit" — redesigned per explicit 2026-09-15 correction: cohort
must be EVERY ob_done user (32,473 in the 90-day window), not just those
who reached subs — verified real base rate on this full population is
35.71% (11,596/32,473), vs 77.53% on the narrower "reached subs with a
resolved outcome" population used earlier.

Because the cohort includes users who never reach the subs screen at all
(4.7%) or reach it but never resolve (45.1% of subs-reachers), the
elapsed_sec/click-behavior features from build_subs_dismiss_dataset.py
CANNOT be used — they're only defined for someone already on the subs
screen. This model uses ONLY the 16-feature D0 static profile (known at
ob_done, before the paywall has even shown) — same feature contract as
the ORIGINAL D0 dismiss-button model, just with a different, more directly
relevant target label.

Label:
  is_app_exit_at_first_subs = 1  iff  the user's first-ever subs visit
    resolves via app_exit while up_screen_open='subs' (same is_subs_exit
    condition as build_subs_dismiss_dataset.py / build_subs_exit_type_dataset.py)
  = 0  otherwise — covers ALL other cases: never reached subs, reached but
    navigated to real content instead, or reached but the outcome never
    resolved before data ran out. Not distinguishing these sub-cases is
    intentional here (matches the plain yes/no framing requested), unlike
    build_subs_exit_type_dataset.py which excluded the "never resolved"
    case entirely.

Usage:
  python build_subs_abandon_v3_dataset.py --days 90 [--output parquet]
"""
import argparse, datetime, os, sys

import pandas as pd
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import CH_HOST, CH_PORT, CH_USER, CH_PASSWORD, SOURCE_TABLE
from training.build_d0_dismiss_dataset import fetch_d0_dismiss_dataset
from features.feature_engineering import D0_DISMISS_FEATURE_COLS

# Users whose FIRST-EVER subs visit resolved via app_exit while
# up_screen_open='subs' — same up_screen_open state-machine entry/exit
# logic as build_subs_dismiss_dataset.py, just returning the 0/1 outcome
# directly instead of a row-per-checkpoint expansion.
FIRST_SUBS_APP_EXIT_SQL = """
WITH seq AS (
    SELECT
        user_pseudo_id, event_timestamp, event_name, up_screen_open,
        lagInFrame(up_screen_open) OVER (PARTITION BY user_pseudo_id ORDER BY event_timestamp) AS prev_screen,
        lagInFrame(event_timestamp) OVER (PARTITION BY user_pseudo_id ORDER BY event_timestamp) AS prev_ts
    FROM {source}
    WHERE user_pseudo_id IN ({uid_list})
),
seq2 AS (
    SELECT *,
        (up_screen_open='subs' AND (
            prev_screen != 'subs' OR prev_screen IS NULL OR prev_ts IS NULL
            OR (event_timestamp - prev_ts) > 1800000000
        )) AS is_subs_entry,
        (prev_screen='subs' AND event_name='app_exit') AS is_subs_exit
    FROM seq
),
first_entry AS (
    SELECT user_pseudo_id, min(event_timestamp) AS entry_ts
    FROM seq2 WHERE is_subs_entry GROUP BY user_pseudo_id
)
SELECT s.user_pseudo_id,
    maxIf(1, s.is_subs_exit AND s.event_timestamp > fe.entry_ts) AS is_app_exit_at_first_subs
FROM seq2 s
INNER JOIN first_entry fe ON s.user_pseudo_id = fe.user_pseudo_id
GROUP BY s.user_pseudo_id
"""


def fetch_first_subs_app_exit(client: Client, uids: list) -> dict:
    """Returns {user_pseudo_id: 0/1}. Users who never reach subs at all
    (not in first_entry) simply don't appear here — handled by the caller
    defaulting to 0 (see module docstring: 'never reached subs' -> 0)."""
    result = {}
    batch_size = 3000
    for i in range(0, len(uids), batch_size):
        batch = uids[i:i + batch_size]
        uid_list = ",".join(f"'{u}'" for u in batch)
        rows = client.execute(FIRST_SUBS_APP_EXIT_SQL.format(source=SOURCE_TABLE, uid_list=uid_list))
        for uid, val in rows:
            result[uid] = int(val)
    return result


def fetch_subs_abandon_v3_dataset(client: Client, min_date: str, max_date: str) -> pd.DataFrame:
    print("  Fetching static 16-feature profile for ALL ob_done users (reusing build_d0_dismiss_dataset)...")
    profile_df = fetch_d0_dismiss_dataset(client, min_date, max_date)
    keep_cols = ["user_pseudo_id"] + D0_DISMISS_FEATURE_COLS
    df = profile_df[[c for c in keep_cols if c in profile_df.columns]].copy()
    print(f"  Total ob_done users (full cohort): {len(df):,}")

    print("  Resolving first-subs-visit app_exit outcome per user...")
    outcome_map = fetch_first_subs_app_exit(client, df["user_pseudo_id"].tolist())
    df["is_app_exit_at_first_subs"] = df["user_pseudo_id"].map(outcome_map).fillna(0).astype(int)

    n_reached_subs = len(outcome_map)
    print(f"  Reached subs at least once: {n_reached_subs:,} / {len(df):,} "
          f"({n_reached_subs/len(df)*100:.1f}%)")

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--output", choices=["parquet", "clickhouse"], default="parquet")
    args = parser.parse_args()

    client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)
    max_date = datetime.date.today().isoformat()
    min_date = (datetime.date.today() - datetime.timedelta(days=args.days)).isoformat()

    print(f"Fetching subs-abandon-v3 dataset [{min_date} .. {max_date}] ...")
    df = fetch_subs_abandon_v3_dataset(client, min_date, max_date)
    if df.empty:
        print("  No rows returned - nothing to save.")
        return df

    print(f"  Final rows: {len(df):,}")
    print(f"  is_app_exit_at_first_subs rate: {df['is_app_exit_at_first_subs'].mean()*100:.2f}%")

    if args.output == "parquet":
        os.makedirs("data", exist_ok=True)
        df.to_parquet("data/subs_abandon_v3_dataset.parquet", index=False)
        print("\nSaved: data/subs_abandon_v3_dataset.parquet")

    return df


if __name__ == "__main__":
    main()
