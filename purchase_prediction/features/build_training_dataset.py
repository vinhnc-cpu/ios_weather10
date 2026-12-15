"""
Build purchase training dataset: features + will_pay_7d label.

Label definition (corrected 2026-08-04, REVISED 2026-09-07):
  will_pay_7d = 1 if user has a TRUE purchase (no-trial) in next 7 days after snapshot_date.

  TRUE purchase = GA4 `purchase` event AND NOT rc_trial_start in same window

  Rationale:
  - total_sub_verifyOK_notrial1stpurchased DROPPED entirely 2026-09-07 (was
    `total_sub_verifyOK_notrial1stpurchased OR purchase`) — fires for BOTH
    trial and no-trial (misleading name, verified 2026-08-03), and spot-
    checking real will_pay_7d=1 users found several where it fired within
    days of an rc_trial_start — unreliable enough to never count. See
    configs/settings.py's PURCHASE_EVENTS comment.
  - rc_trial_start is trial-ONLY → must be excluded from purchase label
  - True trial = rc_trial_start (handled by trial model M2)

  Implementation: 3-query + Python-side label (avoids ClickHouse ANY LEFT JOIN chunk bug)

Cohorts (--cohort):
  d0  — install-day users (days_since_install = 0); features = geo/device/ATT/sub2_d0
  all  — all users from D0 (days_since_install >= 0); unified model
  d1_6 — early returners D1-D6 (days_since_install 1-6); CVR peak 0.37-0.49%
  d7   — returning users (days_since_install >= 7); full behavioral features
  d21  — returning users (days_since_install >= 21); full behavioral features

Walk-forward temporal split (no random shuffle):
  test : last TEST_WINDOW_DAYS of snapshot_dates
  val  : last VAL_WINDOW_DAYS of train (for LightGBM early stopping)
  train: everything before val

Usage:
  python build_training_dataset.py --cohort all [--output parquet]
  python build_training_dataset.py --cohort d0  [--output parquet]
  python build_training_dataset.py --cohort d7  [--output parquet]
  python build_training_dataset.py --cohort d21 [--output parquet]
"""
import argparse, datetime, os, sys
import pandas as pd
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import (
    CH_HOST, CH_PORT, CH_USER, CH_PASSWORD,
    SOURCE_TABLE, MART_FEATURE_TABLE,
    PURCHASE_WINDOW, MIN_OBS_DAYS_D0, MIN_OBS_DAYS_D21,
    TEST_WINDOW_DAYS, VAL_WINDOW_DAYS,
)
from features.feature_engineering import add_derived_features
from features.labeling import fetch_purchase_trial_events, label_will_pay_7d

# DSI filter per cohort (no table alias — single-table queries)
_DSI_FILTER = {
    "d0":   "days_since_install = 0",
    "all":  "days_since_install >= 0",
    "d1_6": "days_since_install >= 1 AND days_since_install <= 6",
    "d7":   "days_since_install >= 7",
    "d21":  "days_since_install >= 21",
}

# ── SQLs ───────────────────────────────────────────────────────────────────────

FEATURE_SQL = """
SELECT *
FROM {feature_table} FINAL
WHERE {dsi_filter}
  AND snapshot_date <= today() - {window}
"""

def fetch_labeled(client: Client, cohort: str) -> pd.DataFrame:
    dsi_filter = _DSI_FILTER[cohort]

    # 1. Fetch features (no JOIN — avoids ClickHouse ANY LEFT JOIN chunk bug)
    rows, cols = client.execute(
        FEATURE_SQL.format(
            feature_table=MART_FEATURE_TABLE,
            dsi_filter=dsi_filter,
            window=PURCHASE_WINDOW,
        ),
        with_column_types=True,
    )
    col_names = [c[0] for c in cols]
    df = pd.DataFrame(rows, columns=col_names)
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["install_date"]  = pd.to_datetime(df["install_date"])

    if df.empty:
        return df

    # Date range covering all label windows
    min_ev = (df["snapshot_date"].min().date() + datetime.timedelta(days=1)).isoformat()
    max_ev = (df["snapshot_date"].max().date() + datetime.timedelta(days=PURCHASE_WINDOW)).isoformat()

    # 2-3. Fetch purchase + trial events (shared logic — features/labeling.py)
    pu_rows, tr_rows = fetch_purchase_trial_events(client, SOURCE_TABLE, min_ev, max_ev)

    # 4. Python-side label: true purchase = notrial_ev AND NOT trial
    df["will_pay_7d"] = label_will_pay_7d(
        zip(df["user_pseudo_id"], df["snapshot_date"]), pu_rows, tr_rows
    )

    df = df.sort_values("will_pay_7d", ascending=False).drop_duplicates(
        subset=["user_pseudo_id", "snapshot_date"], keep="first"
    )
    return df


def temporal_split(df: pd.DataFrame):
    max_date  = df["snapshot_date"].max()
    test_cut  = max_date - pd.Timedelta(days=TEST_WINDOW_DAYS)
    val_cut   = test_cut - pd.Timedelta(days=VAL_WINDOW_DAYS)

    test       = df[df["snapshot_date"] >  test_cut]
    train_full = df[df["snapshot_date"] <= test_cut]
    val        = train_full[train_full["snapshot_date"] >  val_cut]
    train      = train_full[train_full["snapshot_date"] <= val_cut]

    for name, split in [("train", train), ("val", val), ("test", test)]:
        rate = split["will_pay_7d"].mean()
        n    = len(split)
        print(f"  {name:5s}: {split['snapshot_date'].min().date()} → "
              f"{split['snapshot_date'].max().date()}  "
              f"n={n:,}  purchase_rate={rate:.4f} ({rate*100:.2f}%)")
    return train, val, test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["d0", "all", "d1_6", "d7", "d21"], required=True,
                        help="all=D0+; d0=install-day; d1_6=early returners D1-6 (CVR peak); d7=7d+; d21=21d+")
    parser.add_argument("--output", choices=["parquet", "clickhouse"], default="parquet")
    args = parser.parse_args()

    client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)

    print(f"Fetching labeled data  [cohort={args.cohort}] …")
    df = fetch_labeled(client, args.cohort)
    print(f"  Raw rows  : {len(df):,}")
    print(f"  Purchasers: {df['will_pay_7d'].sum():,}  ({df['will_pay_7d'].mean()*100:.2f}%)")
    imbalance = (1 - df['will_pay_7d'].mean()) / max(df['will_pay_7d'].mean(), 1e-9)
    print(f"  Imbalance : ~{imbalance:.0f}:1")

    df = add_derived_features(df)
    print("\nTemporal split:")
    train, val, test = temporal_split(df)

    if args.output == "parquet":
        os.makedirs("data", exist_ok=True)
        suffix = args.cohort
        df.to_parquet(f"data/training_full_{suffix}.parquet", index=False)
        train.to_parquet(f"data/train_{suffix}.parquet", index=False)
        val.to_parquet(f"data/val_{suffix}.parquet",     index=False)
        test.to_parquet(f"data/test_{suffix}.parquet",   index=False)
        print(f"\nSaved: data/train_{suffix}.parquet, data/val_{suffix}.parquet, data/test_{suffix}.parquet")

    return train, val, test


if __name__ == "__main__":
    main()
