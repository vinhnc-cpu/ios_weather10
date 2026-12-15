"""
Build the labeled dataset for the "will this user app_exit from the subs
screen" model — predicts, for EVERY first-time subs visitor (not just those
already known to have app_exit'd — that population has a constant label,
nothing to predict), whether their visit resolves via app_exit vs
navigating on to real in-app content.

Cohort: every user's first-ever subs entry (install_date in window +
ob_done matched, same as build_subs_dismiss_dataset.py), where a
RESOLUTION is found — either app_exit, or reaching a real content screen
(anything not onboarding, not subs itself). Visits that resolve neither
way before data runs out are EXCLUDED (not given a fallback label) —
2026-09-15: this exact "unresolved -> fallback to last event" idea was
tried for build_subs_dismiss_dataset.py's cohort and collapsed is_lost's
test AUC to near-random (0.555) because the fallback population was too
heterogeneous/noisy; excluding them here for the same reason.

Label: is_app_exit = 1 if the resolution was app_exit, 0 if it was
reaching real content (screen_open_ev to anything outside the onboarding
screen list and 'subs' itself).

Features: identical 26-feature set to build_subs_dismiss_dataset.py (16
D0 static profile + elapsed_sec + click timing/counts) — same
CHECKPOINTS_SEC / SUBS_BUTTON_NAMES source of truth
(features/feature_engineering.py).

Usage:
  python build_subs_exit_type_dataset.py --days 90 [--output parquet]
"""
import argparse, datetime, os, sys

import pandas as pd
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import CH_HOST, CH_PORT, CH_USER, CH_PASSWORD, SOURCE_TABLE
from training.build_d0_dismiss_dataset import fetch_d0_dismiss_dataset
from training.build_subs_dwell_dataset import CHECKPOINTS_SEC, MAX_VISIT_DUR_SEC, fetch_clicks
from features.feature_engineering import D0_DISMISS_FEATURE_COLS, SUBS_BUTTON_NAMES, SUBS_BUTTON_COUNT_COLS

ONBOARDING_SCREENS_SQL = (
    "'PermissionVC', 'IntroduceMainVC', 'IntroduceVC', "
    "'OnboardingWelcome', 'OnboardingIntroRadar', 'OnboardingIntroRainChart', "
    "'OnboardingLocationPermission', 'OnboardingNotiPermission', 'OnboardingIntro30Days'"
)

COHORT_SQL = """
WITH installs_all AS (
    SELECT user_pseudo_id, minIf(event_date, event_name='first_open') AS install_date
    FROM {source}
    WHERE event_name='first_open'
    GROUP BY user_pseudo_id
    HAVING install_date BETWEEN toDate('{min_date}') AND toDate('{max_date}')
),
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
-- is_subs_exit here is BROADER than build_subs_dismiss_dataset.py's
-- (app_exit only): it also fires on reaching real content, since the
-- point of THIS model is to distinguish those two outcomes, not just
-- detect app_exit.
seq2 AS (
    SELECT *,
        (up_screen_open='subs' AND (
            prev_screen != 'subs' OR prev_screen IS NULL OR prev_ts IS NULL
            OR (event_timestamp - prev_ts) > 1800000000
        )) AS is_subs_entry,
        (prev_screen='subs' AND event_name='app_exit') AS is_exit_via_app_exit,
        (prev_screen='subs' AND up_screen_open != 'subs' AND up_screen_open NOT IN ({onboarding_screens})) AS is_exit_via_content
    FROM seq
),
first_entry AS (
    SELECT user_pseudo_id, min(event_timestamp) AS entry_ts
    FROM seq2 WHERE is_subs_entry GROUP BY user_pseudo_id
),
resolution AS (
    SELECT s.user_pseudo_id, fe.entry_ts,
        minIfOrNull(s.event_timestamp, (s.is_exit_via_app_exit OR s.is_exit_via_content) AND s.event_timestamp > fe.entry_ts) AS exit_ts,
        argMinIf(s.is_exit_via_app_exit, s.event_timestamp,
            (s.is_exit_via_app_exit OR s.is_exit_via_content) AND s.event_timestamp > fe.entry_ts) AS is_app_exit
    FROM seq2 s
    INNER JOIN first_entry fe ON s.user_pseudo_id = fe.user_pseudo_id
    GROUP BY s.user_pseudo_id, fe.entry_ts
)
SELECT
    user_pseudo_id, entry_ts, exit_ts, is_app_exit,
    (exit_ts - entry_ts) / 1000000.0 AS total_dur_sec
FROM resolution
WHERE exit_ts IS NOT NULL
""".replace("{onboarding_screens}", ONBOARDING_SCREENS_SQL)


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


NO_CLICK_SENTINEL = -1.0


def expand_checkpoints(cohort: pd.DataFrame, clicks: pd.DataFrame) -> pd.DataFrame:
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
                visit.user_pseudo_id, visit.entry_ts, elapsed, int(visit.is_app_exit),
                n_clicks, last_btn, time_to_first_click, sec_since_last_click, *per_button_counts,
            ))

    return pd.DataFrame(out_rows, columns=[
        "user_pseudo_id", "entry_ts", "elapsed_sec", "is_app_exit",
        "n_subs_btn_clicks_so_far", "last_subs_btn_clicked",
        "time_to_first_subs_click_sec", "sec_since_last_subs_click",
        *SUBS_BUTTON_COUNT_COLS,
    ])


def fetch_subs_exit_type_dataset(client: Client, min_date: str, max_date: str) -> pd.DataFrame:
    cohort = fetch_cohort(client, min_date, max_date)
    if cohort.empty:
        return cohort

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

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--output", choices=["parquet", "clickhouse"], default="parquet")
    args = parser.parse_args()

    client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)
    max_date = datetime.date.today().isoformat()
    min_date = (datetime.date.today() - datetime.timedelta(days=args.days)).isoformat()

    print(f"Fetching subs-exit-type dataset [{min_date} .. {max_date}] ...")
    df = fetch_subs_exit_type_dataset(client, min_date, max_date)
    if df.empty:
        print("  No rows returned - nothing to save.")
        return df

    print(f"  Final rows: {len(df):,}  |  distinct visits: {df['user_pseudo_id'].nunique():,}")
    print(f"  is_app_exit rate: {df['is_app_exit'].mean()*100:.2f}%")

    if args.output == "parquet":
        os.makedirs("data", exist_ok=True)
        df.to_parquet("data/subs_exit_type_dataset.parquet", index=False)
        print("\nSaved: data/subs_exit_type_dataset.parquet")

    return df


if __name__ == "__main__":
    main()
