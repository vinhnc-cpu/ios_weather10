"""
Build the labeled dataset for the "subs screen dwell-time" model.

Predicts, while a user is on the paywall screen (SubscribeOpVC2/SubscribeVC,
GA4 ep_screen_name='subs'), how many more seconds until they exit the app
from that screen without purchasing — i.e. remaining_sec = total_dur -
elapsed_sec, called repeatedly as elapsed_sec grows, so the app can decide
WHEN to fire a retention intervention (see project_paywall_funnels memory /
2026-09-14 conversation for the full design discussion).

Cohort scope: only each user's FIRST-EVER subs-screen encounter (the
mandatory SubOnboarding-funnel paywall right after onboarding — see
project_paywall_funnels memory), not every later repeat visit. This keeps
the population aligned with the D0 dismiss-button model's own cohort (see
feature reuse below) and avoids a "does a 600-day-old onboarding profile
still describe this user" question for later visits.

Label construction (validated by hand against real data 2026-09-14 before
writing this script):
  1. "Entered subs" = a state change in the up_screen_open user property to
     'subs', OR a >30min gap since the previous event even if up_screen_open
     was already 'subs' (this property PERSISTS across app restarts — a
     naive "value changed" check alone wrongly walks back to an entry from
     days earlier when the user backgrounds without visiting another
     screen first; the 30min gap rule fixes that, matching GA4's own
     session-timeout convention).
  2. "Left via exit" = event_name='app_exit' while up_screen_open='subs'.
     (screen_open_ev's own ep_screen_name is ALWAYS NULL on app_exit rows —
     confirmed empirically — so up_screen_open is the only reliable link.)
  3. total_dur = app_exit's event_timestamp - the entry timestamp found in
     (1), capped at 1800s (0.66% of rows exceed this — verified these are
     multi-hour tails, almost certainly screen-on-but-idle artifacts, not
     real deliberation; dropped rather than capped-in-place since the cap
     value itself would otherwise inject a spike at exactly 1800s).
  Naive alternatives tried and rejected (2026-09-14): (a) ep_duration on
  screen_view_ev/ep_screen_name='subs' — real GA4 engagement_time_msec,
  well-populated, but ties to a DIFFERENT screen-naming scheme than the one
  up_screen_open/app_exit uses, and doesn't itself indicate exit-via-app_exit
  vs. exit-via-navigation; (b) chaining screen_open_ev->next screen_open_ev/
  app_exit directly — only 334/24,704 (1.35%) subs opens had app_exit as the
  literal next milestone event, with delays up to ~20 DAYS (the same
  cross-session persistence problem as (1) above, one layer earlier).

Feature set (2026-09-14, explicit request): reuse the existing 16-feature
D0 dismiss-button contract AS-IS as a static per-user profile (same
computation, same ob_done anchor — see build_d0_dismiss_dataset.py; a
subs-screen visit long after onboarding still carries that user's onboarding
behavior as a fixed trait, not recomputed per-visit), plus 2 NEW
visit-dynamic features:
  - elapsed_sec: seconds already spent on THIS subs visit at prediction time.
    Synthetic checkpoints per visit (0/5/10/15/20/30/45/60/90/120/180/300/
    600/900/1200/1500s, kept only while < that visit's total_dur) — this is
    what lets remaining_sec = total_dur - elapsed_sec be learned as a
    function of "how long already waited", matching how the model will
    actually be called repeatedly in production.
  - n_subs_btn_clicks_so_far / last_subs_btn_clicked: click_btn_ev events
    (ep_click_btn_ev_name) that fired between subs entry and the checkpoint
    — mirrors has_clicked_any_button/last_clicked_button's field pair from
    the D0 model, scoped to THIS screen visit instead of onboarding.

Usage:
  python build_subs_dwell_dataset.py --days 90 --output parquet
"""
import argparse, datetime, os, sys

import numpy as np
import pandas as pd
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import CH_HOST, CH_PORT, CH_USER, CH_PASSWORD, SOURCE_TABLE
from training.build_d0_dismiss_dataset import fetch_d0_dismiss_dataset
from features.feature_engineering import (
    D0_DISMISS_FEATURE_COLS, SUBS_ELAPSED_SEC_CHECKPOINTS,
    SUBS_BUTTON_NAMES, SUBS_BUTTON_COUNT_COLS,
)

MAX_VISIT_DUR_SEC = 1800  # see module docstring — 0.66% excluded as outliers

# Synthetic re-prediction checkpoints (seconds since subs entry). A visit
# only contributes rows for checkpoints strictly less than its own
# total_dur (can't predict "remaining" once already gone). Shared with
# build_subs_dismiss_dataset.py and both train_subs_*.py scripts via
# feature_engineering.SUBS_ELAPSED_SEC_CHECKPOINTS — single source of truth
# (2026-09-14, see normalize_elapsed_sec() there for the serving-time
# counterpart that snaps a live elapsed value to one of these).
CHECKPOINTS_SEC = SUBS_ELAPSED_SEC_CHECKPOINTS

# ── Cohort: every subs-visit that ends in app_exit, with its entry ts and
# total duration. Mirrors the up_screen_open state-tracking validated by
# hand via direct ClickHouse queries on 2026-09-14 (30min gap rule to
# defeat the user-property's cross-session persistence).
COHORT_SQL = """
WITH target_users AS (
    SELECT DISTINCT user_pseudo_id
    FROM {source}
    WHERE up_screen_open='subs' AND event_name='app_exit'
      AND event_date BETWEEN toDate('{min_date}') AND toDate('{max_date}')
),
seq AS (
    SELECT
        user_pseudo_id, event_timestamp, event_name, up_screen_open,
        lagInFrame(up_screen_open) OVER (PARTITION BY user_pseudo_id ORDER BY event_timestamp) AS prev_screen,
        lagInFrame(event_timestamp) OVER (PARTITION BY user_pseudo_id ORDER BY event_timestamp) AS prev_ts
    FROM {source}
    WHERE user_pseudo_id IN (SELECT user_pseudo_id FROM target_users)
),
seq2 AS (
    SELECT *, (up_screen_open='subs' AND (
        prev_screen != 'subs' OR prev_screen IS NULL OR prev_ts IS NULL
        OR (event_timestamp - prev_ts) > 1800000000
    )) AS is_subs_entry
    FROM seq
),
seq3 AS (
    SELECT *, max(if(is_subs_entry, event_timestamp, NULL))
        OVER (PARTITION BY user_pseudo_id ORDER BY event_timestamp ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS entry_ts
    FROM seq2
),
-- Restrict to each user's FIRST-EVER subs-screen encounter (2026-09-14,
-- explicit request: "màn subs đầu tiên sau onboarding") — this is the
-- SubOnboarding funnel's mandatory paywall (see project_paywall_funnels
-- memory: install -> onboarding -> paywall -> Home), so every user has
-- exactly one. Two benefits: (a) removes the "does the D0 profile even
-- apply to a user 600 days later" ambiguity that plagues later, repeat
-- subs visits; (b) this population overlaps almost exactly with
-- build_d0_dismiss_dataset.py's own cohort, so the static 16-feature
-- profile join actually matches instead of 93.5% NULL (verified 2026-09-14
-- on a 7-day test pull before this restriction was added).
first_entry AS (
    SELECT user_pseudo_id, min(event_timestamp) AS first_entry_ts
    FROM seq2
    WHERE is_subs_entry
    GROUP BY user_pseudo_id
)
SELECT
    s.user_pseudo_id AS user_pseudo_id,
    s.entry_ts AS entry_ts,
    s.event_timestamp AS exit_ts,
    (s.event_timestamp - s.entry_ts) / 1000000.0 AS total_dur_sec
FROM seq3 s
INNER JOIN first_entry fe
    ON s.user_pseudo_id = fe.user_pseudo_id AND s.entry_ts = fe.first_entry_ts
WHERE s.event_name='app_exit' AND s.up_screen_open='subs' AND s.entry_ts IS NOT NULL
"""

# ── Raw click_btn_ev events for the same users, restricted to a window that
# comfortably covers every visit (entry to exit is at most MAX_VISIT_DUR_SEC
# by construction once outliers are dropped) — fetched once per user rather
# than per-visit-per-checkpoint to keep this a single query.
#
# up_screen_open='subs' (2026-09-15 fix, kept as first-pass filter): without
# it, clicks on OTHER screens that merely fall within the same
# [entry_ts, checkpoint_ts] TIME window get miscounted as subs-screen
# clicks. Cut contamination a lot (49 -> 20 distinct last_subs_btn_clicked
# values) but NOT to zero — up_screen_open updates with a lag (confirmed
# empirically elsewhere: it's NULL on the very screen_open_ev row that
# opens a screen, only reflecting the change on a LATER event), so a
# handful of genuinely-other-screen clicks still slip through right around
# a transition.
#
# ep_click_btn_ev_name IN SUBS_BUTTON_NAMES (2026-09-15, explicit request:
# remove the residual entirely): a direct whitelist on the button name
# itself is exact and doesn't depend on up_screen_open's update timing at
# all — only these 5 known real subs-screen buttons can ever be counted,
# full stop.
CLICKS_SQL = """
SELECT user_pseudo_id, event_timestamp, ep_click_btn_ev_name
FROM {source}
WHERE user_pseudo_id IN (SELECT DISTINCT user_pseudo_id FROM ({cohort_sql}))
  AND event_name='click_btn_ev' AND ep_click_btn_ev_name != ''
  AND up_screen_open='subs'
  AND ep_click_btn_ev_name IN {subs_button_names}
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
          f"({(before - len(df)) / before * 100:.2f}%)")
    return df


def fetch_clicks(client: Client, cohort_sql_filled: str) -> pd.DataFrame:
    subs_button_names_sql = "(" + ",".join(f"'{n}'" for n in SUBS_BUTTON_NAMES) + ")"
    rows, cols = client.execute(
        CLICKS_SQL.format(source=SOURCE_TABLE, cohort_sql=cohort_sql_filled,
                           subs_button_names=subs_button_names_sql),
        with_column_types=True,
    )
    return pd.DataFrame(rows, columns=[c[0] for c in cols])


NO_CLICK_SENTINEL = -1.0  # same convention as time_on_permission_sec in feature_engineering.py


def expand_checkpoints(cohort: pd.DataFrame, clicks: pd.DataFrame) -> pd.DataFrame:
    """One row per (visit, checkpoint) with elapsed_sec, remaining_sec, and
    subs-screen button-click features computed from clicks that fell inside
    [entry_ts, entry_ts + elapsed_sec] for that specific checkpoint.

    2026-09-15: added time_to_first_subs_click_sec / sec_since_last_subs_click
    (click TIMING, not just the count) plus a per-button-name count column
    for each of SUBS_BUTTON_NAMES (e.g. n_clicks_buy_weekly_trial=2,
    n_clicks_restore=0) — n_subs_btn_clicks_so_far (kept, now the sum of
    these) only ever said "how many clicks total", not which button."""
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
                visit.user_pseudo_id, visit.entry_ts, elapsed,
                visit.total_dur_sec - elapsed,  # remaining_sec (target)
                n_clicks, last_btn, time_to_first_click, sec_since_last_click,
                *per_button_counts,
            ))

    return pd.DataFrame(out_rows, columns=[
        "user_pseudo_id", "entry_ts", "elapsed_sec", "remaining_sec",
        "n_subs_btn_clicks_so_far", "last_subs_btn_clicked",
        "time_to_first_subs_click_sec", "sec_since_last_subs_click",
        *SUBS_BUTTON_COUNT_COLS,
    ])


def fetch_subs_dwell_dataset(client: Client, min_date: str, max_date: str) -> pd.DataFrame:
    cohort = fetch_cohort(client, min_date, max_date)
    if cohort.empty:
        return cohort

    cohort_sql_filled = COHORT_SQL.format(source=SOURCE_TABLE, min_date=min_date, max_date=max_date)
    clicks = fetch_clicks(client, cohort_sql_filled)
    print(f"  click_btn_ev rows fetched for cohort users: {len(clicks):,}")

    expanded = expand_checkpoints(cohort, clicks)
    print(f"  Checkpoint rows (data augmentation): {len(expanded):,} from {len(cohort):,} visits")

    # Static 16-feature D0 dismiss-button profile, reused AS-IS per user
    # (see module docstring — NOT recomputed per visit).
    #
    # Profile install-date window MUST match the cohort's own [min_date,
    # max_date] (a few days of slack either side), NOT
    # build_d0_dismiss_dataset.py's own CHURN_WINDOW_DAYS+1 buffer — that
    # buffer exists only so is_lost/will_pay_7d have had time to resolve,
    # which we don't need (we only want the raw 16 feature columns, not
    # the labels). Our cohort's "first subs visit" happens right after
    # onboarding, i.e. right after install — so it clusters in exactly the
    # recent-install range that buffer would exclude. Using it here caused
    # 93%+ of rows to miss their profile (verified 2026-09-14) before this
    # fix — install_date for nearly the whole cohort fell inside the
    # excluded last-91-days window.
    print("  Fetching static 16-feature profile (reusing build_d0_dismiss_dataset)...")
    min_profile_date = (datetime.date.fromisoformat(min_date) - datetime.timedelta(days=3)).isoformat()
    max_profile_date = datetime.date.today().isoformat()
    profile_df = fetch_d0_dismiss_dataset(client, min_profile_date, max_profile_date)
    profile_cols = ["user_pseudo_id"] + D0_DISMISS_FEATURE_COLS
    profile_df = profile_df[[c for c in profile_cols if c in profile_df.columns]]

    df = expanded.merge(profile_df, on="user_pseudo_id", how="left")
    missing_profile = df[D0_DISMISS_FEATURE_COLS[0]].isna().mean() * 100
    print(f"  Rows missing static profile (no ob_done match, e.g. install "
          f"predates the {min_profile_date}..{max_profile_date} window): {missing_profile:.1f}%")

    # Drop rather than impute (2026-09-14 decision): no ob_done match means
    # no real 16-feature profile exists for that user at all — imputing
    # would fabricate values, not recover missing ones.
    before = len(df)
    df = df.dropna(subset=[D0_DISMISS_FEATURE_COLS[0]]).reset_index(drop=True)
    print(f"  Dropped {before - len(df):,} rows without a profile match -> {len(df):,} rows remain")

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=90,
                        help="How many days of app_exit-while-subs events to pull, "
                             "ending today (unlike the D0 script, this cohort has no "
                             "delayed-label buffer to wait out — total_dur is known "
                             "immediately at app_exit).")
    parser.add_argument("--output", choices=["parquet", "clickhouse"], default="parquet")
    args = parser.parse_args()

    client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)

    max_date = datetime.date.today().isoformat()
    min_date = (datetime.date.today() - datetime.timedelta(days=args.days)).isoformat()

    print(f"Fetching subs-dwell dataset [{min_date} .. {max_date}] ...")
    df = fetch_subs_dwell_dataset(client, min_date, max_date)
    if df.empty:
        print("  No rows returned - nothing to save.")
        return df

    print(f"  Final rows: {len(df):,}")
    print(f"  remaining_sec: mean={df['remaining_sec'].mean():.1f}s "
          f"median={df['remaining_sec'].median():.1f}s p90={df['remaining_sec'].quantile(0.9):.1f}s")

    if args.output == "parquet":
        os.makedirs("data", exist_ok=True)
        df.to_parquet("data/subs_dwell_dataset.parquet", index=False)
        print("\nSaved: data/subs_dwell_dataset.parquet")

    return df


if __name__ == "__main__":
    main()
