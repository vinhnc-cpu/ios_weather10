"""
Build the labeled dataset for "will this user app_exit in the NEXT 1
SECOND" — a much shorter-horizon question than build_subs_dismiss_dataset.py
(is_lost, whole-visit outcome) or build_subs_exit_type_dataset.py
(app_exit vs real-content, no timing). Scoped to the subs screen only
(explicit 2026-09-17 request).

Motivation: analysis/analyze_subs_dismiss_lead_time.py found waiting longer
on the subs screen does NOT improve is_lost accuracy (theoretical ceiling
was NEGATIVE), and 9.1% of visits get essentially zero lead time before
they exit. This model asks a different, narrower question that a
short-horizon "about to leave RIGHT NOW" signal might answer better:
imminent-exit detection, sampled every 1 SECOND (not the coarse 5s+
checkpoints used elsewhere), for the first 30 seconds of each visit — the
window where analyze_subs_dismiss_lead_time.py found the action actually
happens (median lead-time 22s).

Cohort: originally reused build_subs_exit_type_dataset.py's
COHORT_SQL/fetch_cohort (every first-ever subs visit with a RESOLVED
outcome — either app_exit or reaching real content). 2026-09-18: dropped
that "must resolve" requirement entirely (explicit request, "cohort đúng
50% lost" — verified the resolved-only cohort had is_app_exit-adjacent
selection bias just like the earlier is_lost case, but more extreme:
checking is_lost on THAT cohort gave literally 0%, since "generated a
resolution event at all" already means "still active enough to reach
SummaryVC eventually" almost tautologically). Now self-contained: EVERY
first-ever subs entry is kept; exit_ts falls back to
COALESCE(real resolution ts, this user's own last observed event in the
window) purely to bound checkpoint sampling (mirrors
build_subs_dismiss_1s_dataset.py's identical 4th-pass fix); is_app_exit
defaults to 0 ("not (yet) app_exit") when unresolved — a legitimate
negative for a hazard-style label, not a guess about the eventual outcome.

Label: imminent_exit_2s = 1 iff this row's visit resolves via app_exit AND
the actual exit happens within 2.0 SECONDS of this checkpoint (i.e.
total_dur_sec - elapsed_sec <= 2.0). 0 otherwise — covers both "resolves
via real content" (never 1, by construction) and "resolves via app_exit
but not yet, more than 2s still to go".

Checkpoints: 0..29s, 1-SECOND spacing (IMMINENT_EXIT_CHECKPOINTS_SEC below)
— deliberately NOT reusing the shared 5s+-spaced SUBS_ELAPSED_SEC_CHECKPOINTS/
CHECKPOINTS_SEC (build_subs_dwell_dataset.py), since a "next 1 second"
question needs 1-second resolution to even be answerable meaningfully.

Features: identical 26-feature set to build_subs_exit_type_dataset.py (16
D0 static profile + click count/timing/per-button so far) + elapsed_sec.

Usage:
  python build_subs_imminent_exit_dataset.py --days 90 [--output parquet]
"""
import argparse, datetime, os, sys

import pandas as pd
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import CH_HOST, CH_PORT, CH_USER, CH_PASSWORD, SOURCE_TABLE
from training.build_d0_dismiss_dataset import fetch_d0_dismiss_dataset
from training.build_subs_dwell_dataset import fetch_clicks
from features.feature_engineering import D0_DISMISS_FEATURE_COLS, SUBS_BUTTON_NAMES, SUBS_BUTTON_COUNT_COLS

ONBOARDING_SCREENS_SQL = (
    "'PermissionVC', 'IntroduceMainVC', 'IntroduceVC', "
    "'OnboardingWelcome', 'OnboardingIntroRadar', 'OnboardingIntroRainChart', "
    "'OnboardingLocationPermission', 'OnboardingNotiPermission', 'OnboardingIntro30Days'"
)

# Self-contained cohort — EVERY first-ever subs entry, no "must resolve"
# requirement (see module docstring). exit_ts falls back to the user's own
# last observed event in the window when no app_exit/content transition is
# found, purely to bound checkpoint sampling; is_app_exit defaults to 0
# when unresolved.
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
last_event AS (
    SELECT user_pseudo_id, max(event_timestamp) AS last_ts
    FROM seq2
    GROUP BY user_pseudo_id
),
resolution AS (
    SELECT s.user_pseudo_id, fe.entry_ts,
        minIfOrNull(s.event_timestamp, (s.is_exit_via_app_exit OR s.is_exit_via_content) AND s.event_timestamp > fe.entry_ts) AS resolved_exit_ts,
        argMinIf(s.is_exit_via_app_exit, s.event_timestamp,
            (s.is_exit_via_app_exit OR s.is_exit_via_content) AND s.event_timestamp > fe.entry_ts) AS resolved_is_app_exit
    FROM seq2 s
    INNER JOIN first_entry fe ON s.user_pseudo_id = fe.user_pseudo_id
    GROUP BY s.user_pseudo_id, fe.entry_ts
)
SELECT
    r.user_pseudo_id AS user_pseudo_id,
    r.entry_ts        AS entry_ts,
    coalesce(r.resolved_is_app_exit, 0) AS is_app_exit,
    (coalesce(r.resolved_exit_ts, le.last_ts) - r.entry_ts) / 1000000.0 AS total_dur_sec
FROM resolution r
INNER JOIN last_event le ON r.user_pseudo_id = le.user_pseudo_id
""".replace("{onboarding_screens}", ONBOARDING_SCREENS_SQL)

MAX_VISIT_DUR_SEC = 1800


def fetch_cohort(client: Client, min_date: str, max_date: str) -> pd.DataFrame:
    rows, cols = client.execute(
        COHORT_SQL.format(source=SOURCE_TABLE, min_date=min_date, max_date=max_date),
        with_column_types=True,
    )
    df = pd.DataFrame(rows, columns=[c[0] for c in cols])
    before = len(df)
    df = df[(df["total_dur_sec"] >= 0) & (df["total_dur_sec"] <= MAX_VISIT_DUR_SEC)].reset_index(drop=True)
    print(f"  Cohort rows: {before:,} -> {len(df):,} after dropping <0 or >{MAX_VISIT_DUR_SEC}s "
          f"({(before - len(df)) / before * 100:.2f}%)" if before else "  Cohort rows: 0")
    print(f"  is_app_exit rate (whole visit outcome): {df['is_app_exit'].mean()*100:.2f}%")
    return df

# 2026-09-18: widened 1s -> 2s (explicit request: "mốc 0 là dự báo trong
# 2s tới ... lặp lại liên tục mỗi 2s") — both the loop's re-predict cadence
# AND the "imminent" window it asks about now match at 2s, so checkpoint=0
# means "will app_exit happen within [0s, 2s) of right now", checkpoint=2
# means "...within [2s, 4s) from now", etc. — no gap and no overlap between
# consecutive loop iterations.
IMMINENT_EXIT_CHECKPOINTS_SEC = list(range(0, 30, 2))  # 0,2,4,...,28 — 2s spacing
NO_CLICK_SENTINEL = -1.0
IMMINENT_WINDOW_SEC = 2.0


def expand_checkpoints(cohort: pd.DataFrame, clicks: pd.DataFrame) -> pd.DataFrame:
    clicks_by_user = {
        uid: g[["event_timestamp", "ep_click_btn_ev_name"]].sort_values("event_timestamp").to_numpy()
        for uid, g in clicks.groupby("user_pseudo_id")
    }

    out_rows = []
    for visit in cohort.itertuples(index=False):
        user_clicks = clicks_by_user.get(visit.user_pseudo_id)
        for elapsed in IMMINENT_EXIT_CHECKPOINTS_SEC:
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

            sec_to_actual_exit = visit.total_dur_sec - elapsed
            imminent_exit_2s = int(bool(visit.is_app_exit) and sec_to_actual_exit <= IMMINENT_WINDOW_SEC)

            out_rows.append((
                visit.user_pseudo_id, visit.entry_ts, elapsed, imminent_exit_2s,
                n_clicks, last_btn, time_to_first_click, sec_since_last_click, *per_button_counts,
            ))

    return pd.DataFrame(out_rows, columns=[
        "user_pseudo_id", "entry_ts", "elapsed_sec", "imminent_exit_2s",
        "n_subs_btn_clicks_so_far", "last_subs_btn_clicked",
        "time_to_first_subs_click_sec", "sec_since_last_subs_click",
        *SUBS_BUTTON_COUNT_COLS,
    ])


def fetch_subs_imminent_exit_dataset(client: Client, min_date: str, max_date: str) -> pd.DataFrame:
    cohort = fetch_cohort(client, min_date, max_date)
    if cohort.empty:
        return cohort

    cohort_sql_filled = COHORT_SQL.format(source=SOURCE_TABLE, min_date=min_date, max_date=max_date)
    clicks = fetch_clicks(client, cohort_sql_filled)
    print(f"  click_btn_ev rows fetched for cohort users: {len(clicks):,}")

    expanded = expand_checkpoints(cohort, clicks)
    print(f"  Checkpoint rows (2s resolution, 0-28s window): {len(expanded):,} from {len(cohort):,} visits")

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

    print(f"Fetching subs-imminent-exit dataset [{min_date} .. {max_date}] ...")
    df = fetch_subs_imminent_exit_dataset(client, min_date, max_date)
    if df.empty:
        print("  No rows returned - nothing to save.")
        return df

    print(f"  Final rows: {len(df):,}  |  distinct visits: {df['user_pseudo_id'].nunique():,}")
    print(f"  imminent_exit_2s rate: {df['imminent_exit_2s'].mean()*100:.3f}%")

    if args.output == "parquet":
        os.makedirs("data", exist_ok=True)
        df.to_parquet("data/subs_imminent_exit_dataset.parquet", index=False)
        print("\nSaved: data/subs_imminent_exit_dataset.parquet")

    return df


if __name__ == "__main__":
    main()
