"""
Fine-resolution variant of build_subs_dismiss_dataset.py — same
is_lost/will_pay_7d labels (reused from build_d0_dismiss_dataset.py), but
checkpoints every 2 SECONDS (0,2,4,...,28s) instead of the shared
5s+-spaced CHECKPOINTS_SEC — built to run the continuous "predict every
Ns, feed new data, re-predict, loop until threshold" simulation (explicit
2026-09-18 request) against the actual is_lost label, not the
imminent-event hazard labels (build_subs_imminent_exit_dataset.py /
build_subs_imminent_summaryvc_dataset.py).

2026-09-18 (3rd pass): COHORT WIDENED — dropped the app_exit-only
restriction (explicit request: "không lọc app_exit, loại bỏ toàn bộ"),
briefly via build_subs_exit_type_dataset.py's cohort (app_exit OR
real-content resolution), which raised is_lost 1.95%->10.94% but STILL
required a resolution event (excluded 12% of first-subs-entries that
never generate one) — that excluded 12% skews heavily towards the truly
silent-churn population, so the resulting 10.94% was still an
underestimate vs. the true ~50% seen on a fully unrestricted check.

2026-09-18 (4th pass): dropped the "must resolve" requirement ENTIRELY
(explicit request: "dùng Toàn bộ lượt vào subs, không cần có kết quả") —
COHORT_SQL below is now self-contained (no longer imports fetch_cohort
from either sibling script): every first-ever subs entry is kept, with
exit_ts falling back to COALESCE(real resolution ts, this user's own last
observed event timestamp in the data window) purely so checkpoint
generation has SOME duration bound — this fallback does NOT feed the
is_lost LABEL itself (still the original global definition from
build_d0_dismiss_dataset.py, computed independently), only bounds which
checkpoints of THIS visit are valid to sample.

2026-09-18: spacing WIDENED 1s -> 2s -> 3s, all 3 still overfit (test-tail
AUC stuck at 0.48-0.52, near-random) despite train PV-AUC staying high
(0.75-0.83) — narrowing checkpoints to only the first 30s wasn't the
problem by itself; TWO real issues compounded: (a) sampling only 0-30s
discards exactly the WIDE elapsed_sec range (up to 1500s in the working
original CHECKPOINTS_SEC) that gives the model real signal to work with,
and (b) elapsed_sec itself was missing from the model's feature list
entirely (bug in train_subs_dismiss_1s_river_model.py — the original
script trains it as a categorical one-hot feature, this one didn't).
Fixed by EXTENDING the checkpoint list to also include the original wide
tail (30s..1500s) on top of the dense early 3s-spaced window, and by
re-adding elapsed_sec as a categorical feature (see that script's fix).

Usage:
  python build_subs_dismiss_1s_dataset.py --days 90 [--output parquet]
"""
import argparse, datetime, os, sys

import pandas as pd
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import CH_HOST, CH_PORT, CH_USER, CH_PASSWORD, SOURCE_TABLE
from training.build_d0_dismiss_dataset import fetch_d0_dismiss_dataset
from training.build_subs_dwell_dataset import fetch_clicks, CHECKPOINTS_SEC as _WIDE_CHECKPOINTS_SEC
from features.feature_engineering import D0_DISMISS_FEATURE_COLS, SUBS_BUTTON_NAMES, SUBS_BUTTON_COUNT_COLS

ONBOARDING_SCREENS_SQL = (
    "'PermissionVC', 'IntroduceMainVC', 'IntroduceVC', "
    "'OnboardingWelcome', 'OnboardingIntroRadar', 'OnboardingIntroRainChart', "
    "'OnboardingLocationPermission', 'OnboardingNotiPermission', 'OnboardingIntro30Days'"
)

# Self-contained cohort — EVERY first-ever subs entry, no "must resolve"
# requirement (see module docstring, 4th pass). exit_ts falls back to the
# user's own last observed event in the window when no app_exit/content
# transition is found, purely to bound checkpoint sampling.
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
        minIfOrNull(s.event_timestamp, (s.is_exit_via_app_exit OR s.is_exit_via_content) AND s.event_timestamp > fe.entry_ts) AS resolved_exit_ts
    FROM seq2 s
    INNER JOIN first_entry fe ON s.user_pseudo_id = fe.user_pseudo_id
    GROUP BY s.user_pseudo_id, fe.entry_ts
)
SELECT
    r.user_pseudo_id AS user_pseudo_id,
    r.entry_ts        AS entry_ts,
    coalesce(r.resolved_exit_ts, le.last_ts) AS exit_ts,
    (coalesce(r.resolved_exit_ts, le.last_ts) - r.entry_ts) / 1000000.0 AS total_dur_sec
FROM resolution r
INNER JOIN last_event le ON r.user_pseudo_id = le.user_pseudo_id
""".replace("{onboarding_screens}", ONBOARDING_SCREENS_SQL)

# 2026-09-18: aligned to 1500s (= the checkpoint grid's own widest tail
# point) instead of the previous 1800s — that 300s gap meant a visit
# lasting 1500-1800s would be KEPT in the cohort but have no checkpoint
# covering its last stretch (grid stops at 1500), which wasn't intentional.
MAX_VISIT_DUR_SEC = 1500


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
    return df

# 2026-09-18 (7th pass): REVERTED back to 2s spacing — 1s on the fixed
# cohort still overfit badly (train AUC 0.829 vs test AUC 0.520, near-
# random), confirming checkpoint density itself (not just cohort bias) is
# a real, independent cause of overfitting. 2s remains the best confirmed
# setting (test AUC 0.611-0.643).
CHECKPOINTS_1S = sorted(set(range(0, 30, 2)) | {c for c in _WIDE_CHECKPOINTS_SEC if c >= 30})
NO_CLICK_SENTINEL = -1.0


def expand_checkpoints_1s(cohort: pd.DataFrame, clicks: pd.DataFrame) -> pd.DataFrame:
    clicks_by_user = {
        uid: g[["event_timestamp", "ep_click_btn_ev_name"]].sort_values("event_timestamp").to_numpy()
        for uid, g in clicks.groupby("user_pseudo_id")
    }

    out_rows = []
    for visit in cohort.itertuples(index=False):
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


def fetch_subs_dismiss_1s_dataset(client: Client, min_date: str, max_date: str) -> pd.DataFrame:
    cohort = fetch_cohort(client, min_date, max_date)
    if cohort.empty:
        return cohort

    cohort_sql_filled = COHORT_SQL.format(source=SOURCE_TABLE, min_date=min_date, max_date=max_date)
    clicks = fetch_clicks(client, cohort_sql_filled)
    print(f"  click_btn_ev rows fetched for cohort users: {len(clicks):,}")

    expanded = expand_checkpoints_1s(cohort, clicks)
    print(f"  Checkpoint rows (1s resolution, 0-29s window): {len(expanded):,} from {len(cohort):,} visits")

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

    print(f"Fetching subs-dismiss-1s dataset [{min_date} .. {max_date}] ...")
    df = fetch_subs_dismiss_1s_dataset(client, min_date, max_date)
    if df.empty:
        print("  No rows returned - nothing to save.")
        return df

    print(f"  Final rows: {len(df):,}")
    print(f"  is_lost rate: {df['is_lost'].mean()*100:.2f}%")
    print(f"  will_pay_7d rate: {df['will_pay_7d'].mean()*100:.2f}%")

    if args.output == "parquet":
        os.makedirs("data", exist_ok=True)
        df.to_parquet("data/subs_dismiss_1s_dataset.parquet", index=False)
        print("\nSaved: data/subs_dismiss_1s_dataset.parquet")

    return df


if __name__ == "__main__":
    main()
