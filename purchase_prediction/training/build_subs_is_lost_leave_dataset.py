"""
Build the labeled dataset for "will this user leave the subs screen (for
ANY reason — app_exit OR navigating to other content, NOT restricted to
app_exit) in the NEXT 2 SECONDS, AND never come back (is_lost)".

2026-09-18 rename: this is the same label previously named
imminent_permanent_leave_2s (build_subs_imminent_permanent_leave_dataset.py),
renamed to is_lost_leave_2s per explicit request "chỉ dùng is lost và will
pay, những nhãn thay đổi thành leave_2s" (only use is_lost and will_pay as
the long-term component; rename the combined labels to the leave_2s
convention). The imminent_exit_2s / imminent_summaryvc_2s /
imminent_permanent_exit_2s family (all app_exit- or SummaryVC-specific) is
retired in favor of this and will_pay_leave_2s
(build_subs_willpay_leave_dataset.py).

2026-09-18 (2nd pass): COHORT SWITCHED — dropped
build_subs_imminent_exit_dataset.py's cohort/checkpoint-grid (app_exit-
tracking cohort, MAX_VISIT_DUR_SEC=1800, checkpoints only 0-28s) per
explicit request "loại bỏ cohort app exit dùng cohort như is lost gốc"
(remove the app_exit cohort, use the cohort like the original is_lost
model). Now reuses build_subs_dismiss_1s_dataset.py's cohort/checkpoint
grid instead — the same self-contained, no-"must-resolve" cohort
(MAX_VISIT_DUR_SEC=1500) plus its 2s-early + wide-tail (30..1500s)
checkpoint grid, which is the exact setup that gave the original is_lost
model its best confirmed test-tail AUC (0.6066). This cohort never tracked
is_app_exit at all (that concept belonged only to the retired
imminent_exit_2s family) — is_lost itself still comes from
build_d0_dismiss_dataset.py's whole-visit-outcome label, merged in below,
completely independent of how this visit's own exit_ts/checkpoints were
computed.

Label: is_lost_leave_2s = 1 iff is_lost=1 AND
(total_dur_sec - elapsed_sec) <= 2.0 at this checkpoint — i.e. this visit's
actual "leaves subs" moment (whatever the reason) is within the next 2
seconds, AND this user never returns to SummaryVC afterward. 0 otherwise
(covers: not is_lost, or is_lost but more than 2s still to go before
leaving subs).

Usage:
  python build_subs_is_lost_leave_dataset.py --days 90 [--output parquet]
"""
import argparse, datetime, os, sys

import pandas as pd
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import CH_HOST, CH_PORT, CH_USER, CH_PASSWORD, SOURCE_TABLE
from training.build_d0_dismiss_dataset import fetch_d0_dismiss_dataset
from training.build_subs_dwell_dataset import fetch_clicks
from training.build_subs_dismiss_1s_dataset import (
    fetch_cohort, COHORT_SQL, CHECKPOINTS_1S, NO_CLICK_SENTINEL,
)
from features.feature_engineering import D0_DISMISS_FEATURE_COLS, SUBS_BUTTON_NAMES, SUBS_BUTTON_COUNT_COLS

IMMINENT_WINDOW_SEC = 2.0


def expand_checkpoints(cohort: pd.DataFrame, clicks: pd.DataFrame, is_lost_by_user: dict) -> pd.DataFrame:
    clicks_by_user = {
        uid: g[["event_timestamp", "ep_click_btn_ev_name"]].sort_values("event_timestamp").to_numpy()
        for uid, g in clicks.groupby("user_pseudo_id")
    }

    out_rows = []
    for visit in cohort.itertuples(index=False):
        is_lost = is_lost_by_user.get(visit.user_pseudo_id)
        if is_lost is None:
            continue
        user_clicks = clicks_by_user.get(visit.user_pseudo_id)
        for elapsed in CHECKPOINTS_1S:
            if elapsed >= visit.total_dur_sec:
                continue
            checkpoint_ts = visit.entry_ts + elapsed * 1_000_000
            n_clicks, last_btn = 0, "none"
            time_to_first_click = NO_CLICK_SENTINEL
            sec_since_last_click = NO_CLICK_SENTINEL
            per_button_counts = [0] * len(SUBS_BUTTON_NAMES)
            if user_clicks is not None:
                mask = (user_clicks[:, 0] >= visit.entry_ts) & (user_clicks[:, 0] <= checkpoint_ts)
                matched = user_clicks[mask]
                n_clicks = len(matched)
                if n_clicks:
                    last_btn = matched[-1, 1]
                    time_to_first_click = (matched[0, 0] - visit.entry_ts) / 1_000_000.0
                    sec_since_last_click = (checkpoint_ts - matched[-1, 0]) / 1_000_000.0
                    for i, name in enumerate(SUBS_BUTTON_NAMES):
                        per_button_counts[i] = int((matched[:, 1] == name).sum())

            # No app_exit gate here — just: leaves subs (any reason)
            # within 2s AND is_lost=1.
            sec_to_actual_leave = visit.total_dur_sec - elapsed
            is_lost_leave_2s = int(bool(is_lost) and sec_to_actual_leave <= IMMINENT_WINDOW_SEC)

            out_rows.append((
                visit.user_pseudo_id, visit.entry_ts, elapsed, is_lost_leave_2s,
                n_clicks, last_btn, time_to_first_click, sec_since_last_click, *per_button_counts,
            ))

    return pd.DataFrame(out_rows, columns=[
        "user_pseudo_id", "entry_ts", "elapsed_sec", "is_lost_leave_2s",
        "n_subs_btn_clicks_so_far", "last_subs_btn_clicked",
        "time_to_first_subs_click_sec", "sec_since_last_subs_click",
        *SUBS_BUTTON_COUNT_COLS,
    ])


def fetch_subs_is_lost_leave_dataset(client: Client, min_date: str, max_date: str) -> pd.DataFrame:
    cohort = fetch_cohort(client, min_date, max_date)
    if cohort.empty:
        return cohort

    cohort_sql_filled = COHORT_SQL.format(source=SOURCE_TABLE, min_date=min_date, max_date=max_date)
    clicks = fetch_clicks(client, cohort_sql_filled)
    print(f"  click_btn_ev rows fetched for cohort users: {len(clicks):,}")

    print("  Fetching is_lost label + static 16-feature profile (reusing build_d0_dismiss_dataset)...")
    min_profile_date = (datetime.date.fromisoformat(min_date) - datetime.timedelta(days=3)).isoformat()
    max_profile_date = datetime.date.today().isoformat()
    profile_df = fetch_d0_dismiss_dataset(client, min_profile_date, max_profile_date)
    is_lost_by_user = dict(zip(profile_df["user_pseudo_id"], profile_df["is_lost"]))

    expanded = expand_checkpoints(cohort, clicks, is_lost_by_user)
    print(f"  Checkpoint rows (2s early + wide tail 30-1500s): {len(expanded):,} from {len(cohort):,} visits")

    keep_cols = ["user_pseudo_id"] + D0_DISMISS_FEATURE_COLS
    profile_keep = profile_df[[c for c in keep_cols if c in profile_df.columns]]
    df = expanded.merge(profile_keep, on="user_pseudo_id", how="left")
    missing_profile = df[D0_DISMISS_FEATURE_COLS[0]].isna().mean() * 100
    print(f"  Rows missing static profile: {missing_profile:.1f}%")

    before = len(df)
    df = df.dropna(subset=[D0_DISMISS_FEATURE_COLS[0]]).reset_index(drop=True)
    print(f"  Dropped {before - len(df):,} rows without a profile match -> {len(df):,} rows remain")

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--output", choices=["parquet", "clickhouse"], default="parquet")
    args = parser.parse_args()

    client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)
    max_date = datetime.date.today().isoformat()
    min_date = (datetime.date.today() - datetime.timedelta(days=args.days)).isoformat()

    print(f"Fetching subs-is_lost-leave dataset [{min_date} .. {max_date}] ...")
    df = fetch_subs_is_lost_leave_dataset(client, min_date, max_date)
    if df.empty:
        print("  No rows returned - nothing to save.")
        return df

    print(f"  Final rows: {len(df):,}  |  distinct visits: {df['user_pseudo_id'].nunique():,}")
    print(f"  is_lost_leave_2s rate: {df['is_lost_leave_2s'].mean()*100:.3f}%")

    if args.output == "parquet":
        os.makedirs("data", exist_ok=True)
        df.to_parquet("data/subs_is_lost_leave_dataset.parquet", index=False)
        print("\nSaved: data/subs_is_lost_leave_dataset.parquet")

    return df


if __name__ == "__main__":
    main()
