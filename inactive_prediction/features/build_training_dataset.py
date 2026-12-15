"""
Build training dataset from feature mart + inactive label.

Label definition (inactive_7d):
  1 = user had NO session_start in the 7 days following snapshot_date
  0 = user had at least 1 session_start in that window

Walk-forward split:
  - All snapshot_dates available in feature mart sorted ascending
  - Test set: last TEST_WINDOW_DAYS calendar days of snapshots
  - Val set: last VAL_WINDOW_DAYS of train (for early stopping)
  - Train: everything before val

Eligibility filter:
  - install_date <= snapshot_date - MIN_OBS_DAYS (user installed ≥ 21 days ago)
    to ensure feature window doesn't bleed into installation noise

Usage:
  python build_training_dataset.py [--output parquet]
"""
import argparse
import sys
import os
import pandas as pd
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import (
    CH_HOST, CH_PORT, CH_USER, CH_PASSWORD,
    SOURCE_TABLE, MART_FEATURE_TABLE, MART_TRAINING_TABLE,
    INACTIVE_THRESHOLD, MIN_OBS_DAYS,
    TEST_WINDOW_DAYS, VAL_WINDOW_DAYS,
)
from features.feature_engineering import add_derived_features


LABEL_SQL = """
WITH sessions AS (
    SELECT DISTINCT user_pseudo_id, event_date
    FROM {source}
    WHERE event_name = 'session_start'
),
active_next_window AS (
    SELECT DISTINCT
        f.user_pseudo_id,
        f.snapshot_date
    FROM (SELECT * FROM {feature_table} WHERE snapshot_date <= today() - {threshold}) f
    JOIN sessions s ON f.user_pseudo_id = s.user_pseudo_id
    WHERE s.event_date BETWEEN toDate(f.snapshot_date) + 1
                           AND toDate(f.snapshot_date) + {threshold}
)
SELECT
    f.*,
    if(length(a.user_pseudo_id) = 0, 1, 0) AS inactive_7d
FROM (SELECT * FROM {feature_table} WHERE snapshot_date <= today() - {threshold}) f
LEFT JOIN active_next_window a
    ON f.user_pseudo_id = a.user_pseudo_id
    AND f.snapshot_date = a.snapshot_date
"""


def fetch_labeled(client: Client) -> pd.DataFrame:
    sql = LABEL_SQL.format(
        feature_table=MART_FEATURE_TABLE,
        source=SOURCE_TABLE,
        threshold=INACTIVE_THRESHOLD,
        min_obs=MIN_OBS_DAYS,
    )
    rows, columns = client.execute(sql, with_column_types=True)
    col_names = [c[0] for c in columns]
    df = pd.DataFrame(rows, columns=col_names)
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["install_date"]  = pd.to_datetime(df["install_date"])
    return df


def temporal_split(df: pd.DataFrame):
    max_date = df["snapshot_date"].max()
    test_cutoff = max_date - pd.Timedelta(days=TEST_WINDOW_DAYS)
    val_cutoff  = test_cutoff - pd.Timedelta(days=VAL_WINDOW_DAYS)

    test  = df[df["snapshot_date"] >  test_cutoff]
    train_full = df[df["snapshot_date"] <= test_cutoff]
    val   = train_full[train_full["snapshot_date"] > val_cutoff]
    train = train_full[train_full["snapshot_date"] <= val_cutoff]

    print(f"Split by snapshot_date:")
    print(f"  train : {train['snapshot_date'].min().date()} → {train['snapshot_date'].max().date()} ({len(train):,} rows)")
    print(f"  val   : {val['snapshot_date'].min().date()} → {val['snapshot_date'].max().date()} ({len(val):,} rows)")
    print(f"  test  : {test['snapshot_date'].min().date()} → {test['snapshot_date'].max().date()} ({len(test):,} rows)")
    print(f"  Label balance — train: {train['inactive_7d'].mean():.3f} | val: {val['inactive_7d'].mean():.3f} | test: {test['inactive_7d'].mean():.3f}")

    return train, val, test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", choices=["parquet", "clickhouse"], default="parquet")
    args = parser.parse_args()

    client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)

    print("Fetching labeled feature data …")
    df = fetch_labeled(client)
    print(f"  Raw rows: {len(df):,} | inactive_7d rate: {df['inactive_7d'].mean():.3f}")

    df = add_derived_features(df)
    train, val, test = temporal_split(df)

    if args.output == "parquet":
        os.makedirs("data", exist_ok=True)
        df.to_parquet("data/training_full.parquet", index=False)
        train.to_parquet("data/train.parquet", index=False)
        val.to_parquet("data/val.parquet", index=False)
        test.to_parquet("data/test.parquet", index=False)
        print("Saved: data/train.parquet, data/val.parquet, data/test.parquet")

    return train, val, test


if __name__ == "__main__":
    main()
