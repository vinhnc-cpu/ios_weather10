"""
Build the labeled dataset for "will this user app_exit in the NEXT 2
SECONDS, AND never come back (is_lost)" — a combined label merging
build_subs_imminent_exit_dataset.py's SHORT-TERM timing signal (about to
leave right now) with build_d0_dismiss_dataset.py's LONG-TERM outcome
signal (is that departure permanent) — explicit 2026-09-18 request:
"dự báo xem 2 giây tiếp user có rời bỏ hẳn không" (predict whether, in the
next 2 seconds, the user leaves FOR GOOD).

Why combine instead of using either alone:
  - imminent_exit_2s alone can't tell a permanent departure from a user
    who steps away and comes right back (checks a notification, switches
    apps) — most app_exit events are NOT permanent.
  - is_lost alone doesn't know WHEN — it can fire confidently at t=0 from
    static profile alone, which is good for lead-time but says nothing
    about whether THIS PARTICULAR 2-second window is when they leave.
  - Together: "are they about to leave, AND if they do, is it for good" —
    directly the two things product logic actually cares about combined
    into one target, rather than 2 separate scores + an ad hoc combination
    rule chosen after the fact.

Label: imminent_permanent_exit_2s = imminent_exit_2s AND is_lost
  (both must be 1 — reuses imminent_exit_2s's cohort/checkpoint mechanism
  UNCHANGED via build_subs_imminent_exit_dataset.py's own
  fetch_subs_imminent_exit_dataset(), then merges in is_lost from
  build_d0_dismiss_dataset.py's fetch_d0_dismiss_dataset() — same global,
  unbounded is_lost definition used everywhere else, not redefined here).

Usage:
  python build_subs_imminent_permanent_exit_dataset.py --days 90 [--output parquet]
"""
import argparse, datetime, os, sys

import pandas as pd
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import CH_HOST, CH_PORT, CH_USER, CH_PASSWORD
from training.build_d0_dismiss_dataset import fetch_d0_dismiss_dataset
from training.build_subs_imminent_exit_dataset import fetch_subs_imminent_exit_dataset


def fetch_subs_imminent_permanent_exit_dataset(client: Client, min_date: str, max_date: str) -> pd.DataFrame:
    df = fetch_subs_imminent_exit_dataset(client, min_date, max_date)
    if df.empty:
        return df

    print("  Fetching is_lost label (reusing build_d0_dismiss_dataset)...")
    min_profile_date = (datetime.date.fromisoformat(min_date) - datetime.timedelta(days=3)).isoformat()
    max_profile_date = datetime.date.today().isoformat()
    profile_df = fetch_d0_dismiss_dataset(client, min_profile_date, max_profile_date)
    is_lost_df = profile_df[["user_pseudo_id", "is_lost"]].drop_duplicates(subset=["user_pseudo_id"])

    before = len(df)
    df = df.merge(is_lost_df, on="user_pseudo_id", how="inner")
    print(f"  Dropped {before - len(df):,} rows without an is_lost match -> {len(df):,} rows remain")

    df["imminent_permanent_exit_2s"] = (df["imminent_exit_2s"].astype(int) & df["is_lost"].astype(int)).astype(int)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--output", choices=["parquet", "clickhouse"], default="parquet")
    args = parser.parse_args()

    client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)
    max_date = datetime.date.today().isoformat()
    min_date = (datetime.date.today() - datetime.timedelta(days=args.days)).isoformat()

    print(f"Fetching subs-imminent-permanent-exit dataset [{min_date} .. {max_date}] ...")
    df = fetch_subs_imminent_permanent_exit_dataset(client, min_date, max_date)
    if df.empty:
        print("  No rows returned - nothing to save.")
        return df

    print(f"  Final rows: {len(df):,}  |  distinct visits: {df['user_pseudo_id'].nunique():,}")
    print(f"  imminent_exit_2s rate (component): {df['imminent_exit_2s'].mean()*100:.3f}%")
    print(f"  is_lost rate (component, whole-visit outcome): {df['is_lost'].mean()*100:.2f}%")
    print(f"  imminent_permanent_exit_2s rate (combined label): {df['imminent_permanent_exit_2s'].mean()*100:.3f}%")

    if args.output == "parquet":
        os.makedirs("data", exist_ok=True)
        df.to_parquet("data/subs_imminent_permanent_exit_dataset.parquet", index=False)
        print("\nSaved: data/subs_imminent_permanent_exit_dataset.parquet")

    return df


if __name__ == "__main__":
    main()
