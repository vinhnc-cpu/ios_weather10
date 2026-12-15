"""
Build the labeled dataset for the "subs-dismiss v2" model — same is_lost /
will_pay_7d targets as the original D0 dismiss-button model
(build_d0_dismiss_dataset.py), but decided WHILE the user is already on the
subs paywall screen instead of once at ob_done, so it can react to real
in-the-moment behavior (elapsed_sec, button clicks) — see the 2026-09-14
conversation for the full design rationale.

Cohort: EVERY user's first-ever subs-screen visit (SubOnboarding funnel
paywall), regardless of how that visit ends — purchase, navigate away, or
app_exit. This is the critical difference from build_subs_dwell_dataset.py's
cohort (which only kept app_exit-ending visits, fine for THAT model since
"time until app_exit" is meaningless for a purchaser, but would badly bias
is_lost/will_pay_7d here — purchasers and navigators are exactly the
population those labels most need to see).

Visit-end boundary (used only to bound how many elapsed_sec checkpoints are
valid for a visit, NOT part of the labels themselves): the next "milestone"
event after subs entry — any of screen_open_ev (left to another screen),
app_exit, or a purchase-path event (purchase / rc_trial_start /
total_sub_verifyOK_notrial1stpurchased). Same >1800s outlier drop as the
dwell-time dataset. Known approximation: a benign re-fire of screen_open_ev
for the SAME subs screen (rare, not filtered out) would understate a visit's
true length — accepted rather than adding more chaining logic for this
already-complex query.

Feature set: identical 18 features to build_subs_dwell_dataset.py (16-col
D0 static profile + elapsed_sec + n_subs_btn_clicks_so_far +
last_subs_btn_clicked). Labels: is_lost, will_pay_7d (both already computed
by build_d0_dismiss_dataset.py's fetch_d0_dismiss_dataset — reused here
rather than recomputed, kept instead of dropped like the dwell-time script
does).

Usage:
  python build_subs_dismiss_dataset.py --days 90 [--output parquet]
"""
import argparse, datetime, os, sys

import pandas as pd
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import CH_HOST, CH_PORT, CH_USER, CH_PASSWORD, SOURCE_TABLE
from training.build_d0_dismiss_dataset import fetch_d0_dismiss_dataset
from training.build_subs_dwell_dataset import CHECKPOINTS_SEC, MAX_VISIT_DUR_SEC, fetch_clicks
from features.feature_engineering import D0_DISMISS_FEATURE_COLS, SUBS_BUTTON_NAMES, SUBS_BUTTON_COUNT_COLS

# ── Cohort: EVERY user's first-ever subs entry, bounded by leaving the subs
# screen for ANY reason (navigate away OR app_exit) — not just app_exit
# outcomes like build_subs_dwell_dataset.py's cohort.
#
# Both entry AND exit use the up_screen_open user-property state machine
# (2026-09-14, reverted from a screen_open_ev/ep_screen_name attempt — that
# approach's "first screen_open_ev/subs" didn't reliably mean "first-ever",
# it could be re-fires or a later non-onboarding funnel; up_screen_open is
# the same mechanism already validated for build_subs_dwell_dataset.py).
# is_subs_entry: transition INTO 'subs' (prior screen differs, or a >30min
# gap even if unchanged — persists across app restarts). is_subs_exit:
# transition OUT of 'subs' (prior screen WAS 'subs', current one is
# something else) OR an app_exit while still marked 'subs'.
#
# install_date restriction (kept from the screen_open_ev attempt): without
# it, "first subs entry observed in our window" can include users who
# installed long before the window and only now hit the subs screen via a
# later funnel (SubAutoShow/SubFeature*) — verified this caused near-zero
# overlap with the D0 profile population (their real install_date falls
# outside the profile fetch window).
COHORT_SQL = """
WITH installs_all AS (
    SELECT user_pseudo_id, minIf(event_date, event_name='first_open') AS install_date
    FROM {source}
    WHERE event_name='first_open'
    GROUP BY user_pseudo_id
    HAVING install_date BETWEEN toDate('{min_date}') AND toDate('{max_date}')
),
-- 2026-09-15 fix: require ob_done to exist HERE, in SQL, INNER JOINed before
-- the cohort is even built — NOT as a pandas LEFT JOIN + dropna afterward.
-- Verified a real, unexplained discrepancy: a manual re-check of "cohort
-- visits with valid ob_done" gave 28,914/30,136 (95.9%) match, but the
-- actual pipeline (cohort first, pandas-merge profile_df afterward) only
-- kept 14,962/30,136 (49.6%) — investigation ongoing, but doing the ob_done
-- join in SQL up front sidesteps whatever pandas-merge step is losing rows,
-- and gives a result whose count is unambiguous (SQL INNER JOIN semantics).
ob_done AS (
    SELECT f.user_pseudo_id, min(f.event_timestamp) AS ob_done_ts
    FROM {source} f
    INNER JOIN installs_all c ON f.user_pseudo_id = c.user_pseudo_id
    WHERE f.event_name='onboarding_step' AND f.ep_step_name='settings' AND f.ep_completed='1'
      AND f.event_date = c.install_date
    GROUP BY f.user_pseudo_id
),
installs AS (
    SELECT i.user_pseudo_id, i.install_date
    FROM installs_all i
    INNER JOIN ob_done o ON i.user_pseudo_id = o.user_pseudo_id
),
seq AS (
    SELECT
        f.user_pseudo_id, f.event_timestamp, f.event_name, f.up_screen_open,
        lagInFrame(f.up_screen_open) OVER (PARTITION BY f.user_pseudo_id ORDER BY f.event_timestamp) AS prev_screen,
        lagInFrame(f.event_timestamp) OVER (PARTITION BY f.user_pseudo_id ORDER BY f.event_timestamp) AS prev_ts
    FROM {source} f
    INNER JOIN installs i ON f.user_pseudo_id = i.user_pseudo_id
),
-- 2026-09-15: reverted back to requiring a CLEAR app_exit event (tried
-- broadening to "reached real content OR app_exit OR ran out of data" —
-- AUC collapsed to near-random 0.555, the fallback-to-last-event group was
-- too heterogeneous/noisy). Back to the narrow, clean definition.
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
    FROM seq2
    WHERE is_subs_entry
    GROUP BY user_pseudo_id
),
next_exit AS (
    -- minIfOrNull (2026-09-15 fix, kept): minIf() returns 0 (not NULL) when
    -- NO row matches — silently produced a huge negative total_dur_sec for
    -- users with no matching app_exit, which slipped past both the NULL
    -- check and the outlier cap. minIfOrNull returns real NULL instead, so
    -- "WHERE exit_ts IS NOT NULL" below correctly excludes them (users
    -- without a clear app_exit are dropped from this cohort, per reverted
    -- decision above — see build_subs_dwell_dataset.py, same narrow
    -- app_exit-only definition).
    SELECT s.user_pseudo_id, fe.entry_ts,
        minIfOrNull(s.event_timestamp, s.is_subs_exit AND s.event_timestamp > fe.entry_ts) AS exit_ts
    FROM seq2 s
    INNER JOIN first_entry fe ON s.user_pseudo_id = fe.user_pseudo_id
    GROUP BY s.user_pseudo_id, fe.entry_ts
)
SELECT
    user_pseudo_id, entry_ts, exit_ts,
    (exit_ts - entry_ts) / 1000000.0 AS total_dur_sec
FROM next_exit
WHERE exit_ts IS NOT NULL
"""


def fetch_cohort(client: Client, min_date: str, max_date: str) -> pd.DataFrame:
    rows, cols = client.execute(
        COHORT_SQL.format(source=SOURCE_TABLE, min_date=min_date, max_date=max_date),
        with_column_types=True,
    )
    df = pd.DataFrame(rows, columns=[c[0] for c in cols])
    before = len(df)
    df = df[df["total_dur_sec"] <= MAX_VISIT_DUR_SEC].reset_index(drop=True)
    print(f"  Cohort rows: {before:,} -> {len(df):,} after dropping >{MAX_VISIT_DUR_SEC}s outliers "
          f"({(before - len(df)) / before * 100:.2f}%)" if before else "  Cohort rows: 0")
    return df


NO_CLICK_SENTINEL = -1.0  # same convention as time_on_permission_sec in feature_engineering.py


def expand_checkpoints(cohort: pd.DataFrame, clicks: pd.DataFrame) -> pd.DataFrame:
    """One row per (visit, checkpoint) with elapsed_sec + subs-screen
    button-click-so-far features — same mechanics as
    build_subs_dwell_dataset.py's version, minus the remaining_sec target
    (this model's targets are is_lost/will_pay_7d, merged in separately).

    2026-09-15: added time_to_first_subs_click_sec / sec_since_last_subs_click
    (click TIMING) plus a per-button-name count column per SUBS_BUTTON_NAMES
    (explicit request: "trial 5 lần riêng, purchase 3 lần riêng") — mirrors
    build_subs_dwell_dataset.py's identical addition, kept as a separate
    copy here since this script's cohort/exit logic differs."""
    clicks_by_user = {
        uid: g[["event_timestamp", "ep_click_btn_ev_name"]].sort_values("event_timestamp").to_numpy()
        for uid, g in clicks.groupby("user_pseudo_id")
    }

    out_rows = []
    for visit in cohort.itertuples(index=False):
        user_clicks = clicks_by_user.get(visit.user_pseudo_id)
        for elapsed in CHECKPOINTS_SEC:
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
            out_rows.append((
                visit.user_pseudo_id, visit.entry_ts, elapsed, n_clicks, last_btn,
                time_to_first_click, sec_since_last_click, *per_button_counts,
            ))

    return pd.DataFrame(out_rows, columns=[
        "user_pseudo_id", "entry_ts", "elapsed_sec",
        "n_subs_btn_clicks_so_far", "last_subs_btn_clicked",
        "time_to_first_subs_click_sec", "sec_since_last_subs_click",
        *SUBS_BUTTON_COUNT_COLS,
    ])


def fetch_subs_dismiss_dataset(client: Client, min_date: str, max_date: str) -> pd.DataFrame:
    cohort = fetch_cohort(client, min_date, max_date)
    if cohort.empty:
        return cohort

    cohort_sql_filled = COHORT_SQL.format(source=SOURCE_TABLE, min_date=min_date, max_date=max_date)
    clicks = fetch_clicks(client, cohort_sql_filled)
    print(f"  click_btn_ev rows fetched for cohort users: {len(clicks):,}")

    expanded = expand_checkpoints(cohort, clicks)
    print(f"  Checkpoint rows (data augmentation): {len(expanded):,} from {len(cohort):,} visits")

    # Static 16-feature profile + is_lost/will_pay_7d labels (kept this
    # time, unlike build_subs_dwell_dataset.py which drops them).
    print("  Fetching static 16-feature profile + is_lost/will_pay_7d labels "
          "(reusing build_d0_dismiss_dataset)...")
    min_profile_date = (datetime.date.fromisoformat(min_date) - datetime.timedelta(days=3)).isoformat()
    max_profile_date = datetime.date.today().isoformat()
    profile_df = fetch_d0_dismiss_dataset(client, min_profile_date, max_profile_date)
    keep_cols = ["user_pseudo_id"] + D0_DISMISS_FEATURE_COLS + ["is_lost", "will_pay_7d"]
    profile_df = profile_df[[c for c in keep_cols if c in profile_df.columns]]

    df = expanded.merge(profile_df, on="user_pseudo_id", how="left")
    missing_profile = df[D0_DISMISS_FEATURE_COLS[0]].isna().mean() * 100
    print(f"  Rows missing static profile: {missing_profile:.1f}%")

    before = len(df)
    df = df.dropna(subset=[D0_DISMISS_FEATURE_COLS[0], "is_lost", "will_pay_7d"]).reset_index(drop=True)
    print(f"  Dropped {before - len(df):,} rows without a profile/label match -> {len(df):,} rows remain")

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--output", choices=["parquet", "clickhouse"], default="parquet")
    args = parser.parse_args()

    client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)

    max_date = datetime.date.today().isoformat()
    min_date = (datetime.date.today() - datetime.timedelta(days=args.days)).isoformat()

    print(f"Fetching subs-dismiss dataset [{min_date} .. {max_date}] ...")
    df = fetch_subs_dismiss_dataset(client, min_date, max_date)
    if df.empty:
        print("  No rows returned - nothing to save.")
        return df

    print(f"  Final rows: {len(df):,}")
    print(f"  is_lost rate: {df['is_lost'].mean()*100:.2f}%")
    print(f"  will_pay_7d rate: {df['will_pay_7d'].mean()*100:.2f}%")

    if args.output == "parquet":
        os.makedirs("data", exist_ok=True)
        df.to_parquet("data/subs_dismiss_dataset.parquet", index=False)
        print("\nSaved: data/subs_dismiss_dataset.parquet")

    return df


if __name__ == "__main__":
    main()
