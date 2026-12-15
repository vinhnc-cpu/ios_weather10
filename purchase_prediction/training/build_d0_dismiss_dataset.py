"""
Build the labeled dataset for the D0 "dismiss paywall button" River model.

Unlike the rest of this pipeline, this does NOT read from the daily feature
mart (ios_weather10_user_purchase_features_v2) — that mart only knows values
"as of end of snapshot_date", which is too coarse for a live decision made at
one precise instant (ob_done, i.e. onboarding_step ep_step_name='settings'
ep_completed='1' — confirmed strictly BEFORE the paywall's first show).

Instead this queries ios_weather10_ga4_staging_flat (+ ios_weather10_ga4_raw
for geo/device, same source build_feature_mart.py already uses for that) and
computes every feature from events with event_timestamp <= the user's own
ob_done_ts. This is what makes it safe to reuse live at serving time: the app
already knows every one of these values locally the instant it fires
ob_done, so it can report the identical vector in the /v1/dismiss-button-
decision request — see purchase_prediction/api/dismiss_model.py.

Feature groups (19 total, see feature_engineering.py D0_DISMISS_FEATURE_COLS).
Revised 2026-09-03: has_intro_step, has_permission_step,
n_onboarding_steps_seen, n_session_start_events, has_app_exit, and
has_purchased_before/has_trialed_before were dropped — verified either
near-zero single-feature AUC (~0.50, structurally uninformative at this
decision point) or architecturally dead (their source field never
populates before ob_done). has_clicked_any_button/n_button_clicks/
time_to_first_click_sec/last_clicked_button were added (click_btn_ev before
ob_done) — verified sparse (1.19% of cohort, 264/22,142), kept per explicit
request rather than because it's proven informative.
  A. Onboarding-flow behavior : onboarding_duration_sec, att_status,
     n_user_engagement_events
  B. Attribution (may be unresolved — only ~21-32% resolve before ob_done,
     varies with how close the training cohort's install dates are to
     2026-07-17, when af_attribution_received first has data):
     attribution_resolved, acq_media_source, is_organic
  C. Static device/geo (derived Python-side via feature_engineering.py's
     exact helpers, so this matches the rest of the pipeline byte-for-byte):
     ios_major_version, device_generation, is_pro_model, is_high_end_device,
     market_tier, is_english_language, sub_continent
  D. In-app button clicks before ob_done: has_clicked_any_button,
     n_button_clicks, time_to_first_click_sec, last_clicked_button

Excluded vs. the old D0_ALL_FEATURE_COLS: sub2_views_d0, dlg_shows_since_install
— both are paywall-dialog-exposure signals (build_feature_mart.py:566), i.e.
only accumulate AFTER the paywall has shown at least once. Always 0 at the
very first paywall show — not usable for this decision moment.

Computes BOTH labels (one query pass, two targets — used by DIFFERENT
models now, see training/train_d0_dismiss_river_model.py):
  is_lost — "potential buyer at risk of loss" churn proxy (never reaches
    SummaryVC — see features/labeling.py). iOS/Firebase has no reliable
    uninstall event, so this is the closest measurable stand-in. PRIMARY
    decision model target.
  will_pay_7d — purchase-likelihood (2026-09-04: RE-ADDED — briefly
    removed as dead code after the 2026-09-03 pivot to is_lost, but now
    used again as a separate purchase-intent FILTER model on top of the
    is_lost decision, see train_d0_dismiss_river_model.py module docstring).
    Same definition as features/build_training_dataset.py, shared via
    features/labeling.py.

Usage:
  python build_d0_dismiss_dataset.py --days 90 --output parquet
"""
import argparse, datetime, os, sys

import pandas as pd
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import (
    CH_HOST, CH_PORT, CH_USER, CH_PASSWORD,
    SOURCE_TABLE, CHURN_WINDOW_DAYS, PURCHASE_WINDOW, PURCHASE_REAL_WINDOW,
)
from features.labeling import (
    fetch_return_activity_events, label_is_lost,
    fetch_purchase_trial_events, label_will_pay_7d,
    fetch_purchase_only_events, label_purchase_real,
)
from features.feature_engineering import (
    _ios_major_version, _device_generation, _PRO_MODEL_IDENTIFIERS, _market_tier_from_country,
    cap_outlier_seconds, ONBOARDING_DURATION_CAP_SEC, TIME_ON_PERMISSION_CAP_SEC,
    TIME_ON_PERMISSION_SENTINEL, SUBS_BUTTON_NAMES, SUBS_CLICK_10S_SENTINEL,
)

RAW_GEO_TABLE = "ios_weather10.ios_weather10_ga4_raw"

# One big query: cohort -> ob_done timestamp -> every feature computed only
# from events at/before that timestamp. Each feature group is its own CTE,
# LEFT JOINed back so a group with zero matching events still yields a row
# (coalesced to a safe default, matching build_feature_mart.py's convention).
DATASET_SQL = """
WITH cohort AS (
    SELECT user_pseudo_id,
        minIf(event_date, event_name='first_open') AS install_date,
        minIf(event_timestamp, event_name='first_open') AS install_ts
    FROM {source}
    WHERE event_name='first_open'
    GROUP BY user_pseudo_id
    HAVING install_date BETWEEN toDate('{min_date}') AND toDate('{max_date}')
),
ob_done AS (
    SELECT f.user_pseudo_id, min(f.event_timestamp) AS ob_done_ts
    FROM {source} f
    INNER JOIN cohort c ON f.user_pseudo_id = c.user_pseudo_id
    WHERE f.event_name='onboarding_step' AND f.ep_step_name='settings' AND f.ep_completed='1'
      AND f.event_date = c.install_date
    GROUP BY f.user_pseudo_id
),
-- Edge case (rare, ~1 per few thousand): purchase/trial fired before ob_done
-- itself. The dismiss-button decision is moot for these users — drop them.
early_purchase AS (
    SELECT DISTINCT f.user_pseudo_id
    FROM {source} f
    INNER JOIN ob_done o ON f.user_pseudo_id = o.user_pseudo_id
    WHERE f.event_name IN ('purchase', 'total_sub_verifyOK_notrial1stpurchased', 'rc_trial_start')
      AND f.event_timestamp <= o.ob_done_ts
),
-- Added 2026-09-04: timestamp of the first onboarding_step row with
-- ep_step_name='permission' — verified 99.95% coverage (22,081/22,092) and
-- strictly monotonic (permission never after ob_done, never before intro)
-- on the real D0 cohort, so time_on_permission_sec below is reliable
-- almost everywhere (sentinel -1.0 for the rare miss).
onboarding_steps AS (
    SELECT f.user_pseudo_id,
        minIf(f.event_timestamp, f.ep_step_name='permission') AS permission_ts
    FROM {source} f
    INNER JOIN ob_done o ON f.user_pseudo_id = o.user_pseudo_id
    WHERE f.event_name='onboarding_step' AND f.event_timestamp <= o.ob_done_ts
    GROUP BY f.user_pseudo_id
),
session_counts AS (
    SELECT f.user_pseudo_id,
        countIf(f.event_name='user_engagement')           AS n_user_engagement_events,
        -- Added 2026-09-03: engagement_time (GA4's own per-event foreground
        -- duration, ms) summed before ob_done — verified real signal
        -- (AUC 0.5464 vs is_lost, 10,519 distinct values), a continuous
        -- complement to the event-count-based n_user_engagement_events.
        sum(f.engagement_time)                             AS total_engagement_ms
    FROM {source} f
    INNER JOIN ob_done o ON f.user_pseudo_id = o.user_pseudo_id
    WHERE f.event_timestamp <= o.ob_done_ts
    GROUP BY f.user_pseudo_id
),
-- Added 2026-09-03: any click_btn_ev before ob_done, using
-- ep_click_btn_ev_name/ep_click_btn_ev_time (the richer field pair —
-- values like subs_btn_buy_weekly/subs_btn_restore — NOT click_button_name/
-- click_screen_name, a narrower, less complete pair on this table).
-- ep_click_btn_ev_time is already "seconds since app open" per event (not
-- an event_timestamp), so it's used directly rather than re-derived from
-- event_timestamp - install_ts. Verified sparse before ob_done (1.19% of
-- cohort, 263/22,092) — dominated by the app-rating dialog — kept per
-- explicit request.
button_clicks AS (
    SELECT f.user_pseudo_id,
        count()                                              AS n_button_clicks,
        min(f.ep_click_btn_ev_time)                            AS first_click_time_sec,
        argMax(f.ep_click_btn_ev_name, f.event_timestamp)      AS last_clicked_button
    FROM {source} f
    INNER JOIN ob_done o ON f.user_pseudo_id = o.user_pseudo_id
    WHERE f.event_name='click_btn_ev' AND f.ep_click_btn_ev_name != ''
      AND f.event_timestamp <= o.ob_done_ts
    GROUP BY f.user_pseudo_id
),
-- Added 2026-09-03: up_allow_permission — a running user-property (rides on
-- most events, same pattern as ep_att_value below), values 'noti_location'/
-- 'location'/'noti'/NULL(not yet granted anything). Verified 71.05% of the
-- D0 cohort already has this resolved by ob_done (15,692/22,092) — far
-- richer than the has_permission_step flag it replaces (which only said
-- "did they see the permission screen", not "did they actually grant it").
permission AS (
    SELECT f.user_pseudo_id, argMax(f.up_allow_permission, f.event_timestamp) AS permission_status
    FROM {source} f
    INNER JOIN ob_done o ON f.user_pseudo_id = o.user_pseudo_id
    WHERE f.event_timestamp <= o.ob_done_ts AND f.up_allow_permission != ''
    GROUP BY f.user_pseudo_id
),
att AS (
    -- ep_att_value rides on any event once known (same pattern as
    -- build_feature_mart.py's user_props CTE), not just a dedicated event —
    -- broader coverage than the 'att_status' event alone.
    SELECT f.user_pseudo_id, argMax(f.ep_att_value, f.event_timestamp) AS att_status
    FROM {source} f
    INNER JOIN ob_done o ON f.user_pseudo_id = o.user_pseudo_id
    WHERE f.event_timestamp <= o.ob_done_ts AND f.ep_att_value != ''
    GROUP BY f.user_pseudo_id
),
attribution AS (
    SELECT f.user_pseudo_id,
        toUInt8(1)                                        AS attribution_resolved,
        toUInt8(maxIf(1, f.ep_af_status='organic'))        AS is_organic,
        argMax(multiIf(
            f.ep_af_status = 'organic',                          'organic',
            f.ep_media_source = 'googleadwords_int',             'google',
            f.ep_media_source = 'moloco_int',                    'moloco',
            f.ep_media_source = 'Apple Search Ads',              'apple_search',
            f.ep_media_source = 'tiktokglobal_int',              'tiktok',
            f.ep_media_source != '' AND f.ep_media_source != 'NA', f.ep_media_source,
            'paid_other'
        ), f.event_timestamp)                                 AS acq_media_source
    FROM {source} f
    INNER JOIN ob_done o ON f.user_pseudo_id = o.user_pseudo_id
    WHERE f.event_name='af_attribution_received' AND f.event_timestamp <= o.ob_done_ts
    GROUP BY f.user_pseudo_id
),
geo AS (
    -- Standard GA4 dimensions (geo/device), attached to every event by the
    -- SDK — same source table build_feature_mart.py already uses for these.
    SELECT g.user_pseudo_id,
        argMax(g.geo.country, g.event_timestamp)                     AS country,
        argMax(g.geo.sub_continent, g.event_timestamp)               AS sub_continent,
        argMax(g.device.language, g.event_timestamp)                 AS language,
        argMax(g.device.operating_system_version, g.event_timestamp) AS os_version,
        argMax(g.device.mobile_os_hardware_model, g.event_timestamp) AS device_model
    FROM {geo_source} g
    INNER JOIN ob_done o ON g.user_pseudo_id = o.user_pseudo_id
    WHERE g.event_timestamp <= o.ob_done_ts
    GROUP BY g.user_pseudo_id
)
SELECT
    c.user_pseudo_id AS user_pseudo_id,
    c.install_date   AS install_date,
    o.ob_done_ts      AS ob_done_ts,
    (o.ob_done_ts - c.install_ts) / 1000000.0                    AS onboarding_duration_sec,
    coalesce(at.att_status, 'not_resolved')                       AS att_status,
    coalesce(sc.n_user_engagement_events, 0)                      AS n_user_engagement_events,
    coalesce(sc.total_engagement_ms, 0)                           AS total_engagement_ms,
    if(coalesce(os.permission_ts, 0) != 0, (o.ob_done_ts - os.permission_ts) / 1000000.0, -1.0) AS time_on_permission_sec,
    coalesce(attr.acq_media_source, 'unknown')                    AS acq_media_source,
    -- attribution_resolved/is_organic REMOVED 2026-09-03 (100% redundant
    -- with acq_media_source, see feature_engineering.py D0_DISMISS_NUMERIC_COLS
    -- comment) — the attribution CTE still computes them internally, just
    -- not selected here.
    -- n_button_clicks/time_to_first_click_sec REMOVED 2026-09-03 (~perfectly
    -- rank-correlated with has_clicked_any_button/last_clicked_button given
    -- how rare any click is before ob_done — see feature_engineering.py).
    toUInt8(coalesce(bc.n_button_clicks, 0) > 0)                  AS has_clicked_any_button,
    coalesce(bc.last_clicked_button, 'none')                      AS last_clicked_button,
    coalesce(perm.permission_status, 'none')                      AS permission_status,
    coalesce(geo.country, '')                                     AS country,
    coalesce(geo.sub_continent, '')                                AS sub_continent,
    coalesce(geo.language, '')                                    AS language,
    coalesce(geo.os_version, '')                                  AS os_version,
    coalesce(geo.device_model, '')                                AS device_model
FROM cohort c
INNER JOIN ob_done o ON c.user_pseudo_id = o.user_pseudo_id
LEFT JOIN onboarding_steps os  ON c.user_pseudo_id = os.user_pseudo_id
LEFT JOIN session_counts sc   ON c.user_pseudo_id = sc.user_pseudo_id
LEFT JOIN button_clicks bc     ON c.user_pseudo_id = bc.user_pseudo_id
LEFT JOIN permission perm     ON c.user_pseudo_id = perm.user_pseudo_id
LEFT JOIN att AS at            ON c.user_pseudo_id = at.user_pseudo_id
LEFT JOIN attribution attr    ON c.user_pseudo_id = attr.user_pseudo_id
LEFT JOIN geo                 ON c.user_pseudo_id = geo.user_pseudo_id
WHERE c.user_pseudo_id NOT IN (SELECT user_pseudo_id FROM early_purchase)
"""


# ── purchase_real_7d-ONLY extra features (2026-09-05) ──────────────────────
# Post-ob_done "app usage in days 1-3" — see feature_engineering.py's
# D0_PURCHASE_REAL_USAGE_NUMERIC_COLS comment for the full rationale/
# benchmark. Pure engagement signals only, deliberately excludes anything
# from the purchase/IAP/subscription-button funnel.
USAGE_DAYS1_3_SQL = """
SELECT
    f.user_pseudo_id,
    countIf(f.event_name='session_start')                            AS n_sessions_d3,
    countIf(f.event_name IN ('screen_view_ev','screen_view'))         AS n_screen_views_d3,
    countIf(f.event_name='user_engagement')                          AS n_user_engagement_events_d3,
    sumIf(f.engagement_time, f.event_name='user_engagement')         AS total_engagement_ms_d3,
    countIf(f.event_name='open_app_from_ev')                         AS n_app_opens_d3,
    countIf(f.event_name IN ('load_ad_ev','paid_ad_impression'))     AS n_ad_impressions_d3,
    countIf(f.event_name='app_exit')                                 AS n_app_exit_d3
FROM {source} f
INNER JOIN (
    SELECT user_pseudo_id, minIf(event_date, event_name='first_open') AS install_date
    FROM {source}
    WHERE event_name='first_open'
    GROUP BY user_pseudo_id
    HAVING install_date BETWEEN toDate('{min_date}') AND toDate('{max_date}')
) c ON f.user_pseudo_id = c.user_pseudo_id
WHERE f.event_date > c.install_date AND f.event_date <= c.install_date + 3
GROUP BY f.user_pseudo_id
"""

USAGE_DAYS1_3_NUMERIC_COLS = [
    "n_sessions_d3", "n_screen_views_d3", "n_user_engagement_events_d3",
    "total_engagement_ms_d3", "n_app_opens_d3", "n_ad_impressions_d3", "n_app_exit_d3",
]


def fetch_usage_days1_3(client: Client, min_date: str, max_date: str) -> pd.DataFrame:
    rows, cols = client.execute(
        USAGE_DAYS1_3_SQL.format(source=SOURCE_TABLE, min_date=min_date, max_date=max_date),
        with_column_types=True,
    )
    col_names = [c[0] for c in cols]
    return pd.DataFrame(rows, columns=col_names)


# ── Subs-screen first-10s click behavior (2026-09-16) ──────────────────────
# Explicit request: supplement the ORIGINAL D0 dismiss dataset (unchanged
# cohort/is_lost/will_pay_7d labels) with how many subs-screen buttons the
# user clicked, and WHEN, in the first 10 SECONDS after their first-ever
# entry into the 'subs' screen — click COUNT + click TIMING only, NOT raw
# screen dwell-time (elapsed_sec explicitly rejected as a feature, mirrors
# train_subs_dismiss_river_model.py's 2026-09-16 change). Same up_screen_open
# entry state-machine already validated in build_subs_dismiss_dataset.py.
# NOTE: this shifts the earliest point THIS SPECIFIC extra behavior is
# knowable to "10s after subs entry" — after the paywall has already shown
# once, unlike every other feature in this script (all knowable strictly
# before ob_done/the paywall's first show). Users who never reach subs
# simply don't appear in this query's result (handled by the caller
# defaulting to 0/sentinel, same convention as build_subs_dismiss_dataset.py).
#
# 2026-09-16 (same day, 2nd change): briefly tried PER-BUTTON counts instead
# of one combined n_subs_btn_clicks_10s, then REVERTED same day (3rd change)
# back to this combined total — a real head-to-head on the held-out test
# tail found the two variants statistically indistinguishable on users
# correctly shown the button (1,025/1,500=68.3% combined vs.
# 1,019/1,500=67.9% per-button, a 6-user/0.4pp difference — noise-level),
# and 2 of the 5 buttons (yearly ones) are clicked by <0.15% of users in the
# first 10s, too sparse to reliably carry their own weight. Kept the
# simpler single-feature form.
SUBS_ENTRY_10S_CLICKS_SQL = """
WITH cohort AS (
    SELECT user_pseudo_id, minIf(event_date, event_name='first_open') AS install_date
    FROM {source}
    WHERE event_name='first_open'
    GROUP BY user_pseudo_id
    HAVING install_date BETWEEN toDate('{min_date}') AND toDate('{max_date}')
),
subs_seq AS (
    SELECT
        f.user_pseudo_id, f.event_timestamp, f.event_name, f.up_screen_open, f.ep_click_btn_ev_name,
        lagInFrame(f.up_screen_open) OVER (PARTITION BY f.user_pseudo_id ORDER BY f.event_timestamp) AS prev_screen,
        lagInFrame(f.event_timestamp) OVER (PARTITION BY f.user_pseudo_id ORDER BY f.event_timestamp) AS prev_ts
    FROM {source} f
    INNER JOIN cohort c ON f.user_pseudo_id = c.user_pseudo_id
),
subs_entry AS (
    SELECT user_pseudo_id, min(event_timestamp) AS entry_ts
    FROM subs_seq
    WHERE up_screen_open = 'subs' AND (
        prev_screen != 'subs' OR prev_screen IS NULL OR prev_ts IS NULL
        OR (event_timestamp - prev_ts) > 1800000000
    )
    GROUP BY user_pseudo_id
)
SELECT
    se.user_pseudo_id AS user_pseudo_id,
    se.entry_ts        AS entry_ts,
    countIf(s.event_name='click_btn_ev' AND s.up_screen_open='subs'
            AND s.ep_click_btn_ev_name IN ({subs_button_names})
            AND s.event_timestamp BETWEEN se.entry_ts AND se.entry_ts + 10000000)     AS n_subs_btn_clicks_10s,
    minIfOrNull(s.event_timestamp, s.event_name='click_btn_ev' AND s.up_screen_open='subs'
            AND s.ep_click_btn_ev_name IN ({subs_button_names})
            AND s.event_timestamp BETWEEN se.entry_ts AND se.entry_ts + 10000000)     AS first_click_ts,
    maxIfOrNull(s.event_timestamp, s.event_name='click_btn_ev' AND s.up_screen_open='subs'
            AND s.ep_click_btn_ev_name IN ({subs_button_names})
            AND s.event_timestamp BETWEEN se.entry_ts AND se.entry_ts + 10000000)     AS last_click_ts
FROM subs_entry se
INNER JOIN subs_seq s ON s.user_pseudo_id = se.user_pseudo_id
GROUP BY se.user_pseudo_id, se.entry_ts
"""


def fetch_subs_entry_10s_clicks(client: Client, min_date: str, max_date: str) -> pd.DataFrame:
    subs_button_names_sql = ", ".join(f"'{n}'" for n in SUBS_BUTTON_NAMES)
    rows, cols = client.execute(
        SUBS_ENTRY_10S_CLICKS_SQL.format(
            source=SOURCE_TABLE, min_date=min_date, max_date=max_date,
            subs_button_names=subs_button_names_sql,
        ),
        with_column_types=True,
    )
    col_names = [c[0] for c in cols]
    return pd.DataFrame(rows, columns=col_names)


def _add_static_device_geo_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mirrors features/feature_engineering.py add_derived_features()'s
    geo/device block — reuses the same private helpers/constants
    (_ios_major_version, _device_generation, _PRO_MODEL_IDENTIFIERS,
    _market_tier_from_country) so it can't silently diverge on the
    underlying parsing logic, but the assignment lines themselves are a
    separate copy here (add_derived_features expects a much wider
    feature-mart dataframe this script doesn't build) — keep both in sync
    by hand when editing."""
    df["ios_major_version"]       = df["os_version"].apply(_ios_major_version)
    df["device_generation"]       = df["device_model"].apply(_device_generation)
    df["is_pro_model"]            = df["device_model"].isin(_PRO_MODEL_IDENTIFIERS).astype("int8")
    df["is_high_end_device"]      = (df["device_generation"] >= 14).astype("int8")
    df["market_tier"]             = df["country"].apply(_market_tier_from_country)
    # is_western_market REMOVED 2026-09-03 (100% redundant with continent,
    # already a one-hot-encoded categorical feature — see
    # feature_engineering.py D0_DISMISS_NUMERIC_COLS comment).
    # is_english_language REPLACED 2026-09-04 by the raw `language` column
    # (already selected by DATASET_SQL) — see feature_engineering.py
    # D0_DISMISS_CATEGORICAL_COLS comment.

    # Outlier cap (2026-09-04) — see feature_engineering.py's
    # ONBOARDING_DURATION_CAP_SEC/TIME_ON_PERMISSION_CAP_SEC comment for the
    # benchmark this is based on. time_on_permission_sec's -1.0 sentinel
    # ("never saw permission step") is preserved untouched.
    df["onboarding_duration_sec"] = df["onboarding_duration_sec"].apply(
        lambda v: cap_outlier_seconds(v, ONBOARDING_DURATION_CAP_SEC)
    )
    df["time_on_permission_sec"] = df["time_on_permission_sec"].apply(
        lambda v: cap_outlier_seconds(v, TIME_ON_PERMISSION_CAP_SEC, sentinel=TIME_ON_PERMISSION_SENTINEL)
    )
    return df


def fetch_d0_dismiss_dataset(client: Client, min_date: str, max_date: str) -> pd.DataFrame:
    rows, cols = client.execute(
        DATASET_SQL.format(
            source=SOURCE_TABLE, geo_source=RAW_GEO_TABLE,
            min_date=min_date, max_date=max_date,
        ),
        with_column_types=True,
    )
    col_names = [c[0] for c in cols]
    df = pd.DataFrame(rows, columns=col_names)
    if df.empty:
        return df
    df["install_date"] = pd.to_datetime(df["install_date"])

    df = _add_static_device_geo_features(df)
    df = df.drop_duplicates(subset=["user_pseudo_id"], keep="first")

    # is_lost — "potential buyer at risk of loss" target. Not anchored to
    # ob_done at all (SummaryVC is a shared screen — same-day passes are
    # the majority and must be included, see features/labeling.py), so the
    # fetch starts from install_date itself (not +1) through today.
    min_ev_churn = df["install_date"].min().date().isoformat()
    max_ev_churn = datetime.date.today().isoformat()
    activity_rows = fetch_return_activity_events(client, SOURCE_TABLE, min_ev_churn, max_ev_churn)
    df["is_lost"] = label_is_lost(
        zip(df["user_pseudo_id"], df["install_date"]), activity_rows
    )

    # will_pay_7d — anchored the day after install_date (label window opens
    # the day after the anchor — see features/labeling.py). Re-added
    # 2026-09-04 for the purchase-intent FILTER model (see
    # train_d0_dismiss_river_model.py).
    min_ev_purchase = (df["install_date"].min().date() + datetime.timedelta(days=1)).isoformat()
    max_ev_purchase = (df["install_date"].max().date() + datetime.timedelta(days=PURCHASE_WINDOW)).isoformat()
    pu_rows, tr_rows = fetch_purchase_trial_events(client, SOURCE_TABLE, min_ev_purchase, max_ev_purchase)
    df["will_pay_7d"] = label_will_pay_7d(
        zip(df["user_pseudo_id"], df["install_date"]), pu_rows, tr_rows
    )

    # purchase_real_7d — 3RD, standalone label (2026-09-05), NOT wired into
    # the dismiss-button decision. `purchase` event only — see
    # features/labeling.py's label_purchase_real() docstring for why
    # total_sub_verifyOK_notrial1stpurchased/rc_trial_start are excluded.
    min_ev_purchase_real = (df["install_date"].min().date() + datetime.timedelta(days=1)).isoformat()
    max_ev_purchase_real = (df["install_date"].max().date() + datetime.timedelta(days=PURCHASE_REAL_WINDOW)).isoformat()
    pu_only_rows = fetch_purchase_only_events(client, SOURCE_TABLE, min_ev_purchase_real, max_ev_purchase_real)
    df["purchase_real_7d"] = label_purchase_real(
        zip(df["user_pseudo_id"], df["install_date"]), pu_only_rows
    )

    # Post-ob_done day1-3 usage features — ONLY consumed by purchase_real_7d
    # training (see feature_engineering.py D0_PURCHASE_REAL_USAGE_NUMERIC_COLS).
    # Left-joined + filled 0: a user with no rows here simply had zero usage
    # in days 1-3 (not missing data).
    usage_df = fetch_usage_days1_3(client, min_date, max_date)
    df = df.merge(usage_df, on="user_pseudo_id", how="left")
    for col in USAGE_DAYS1_3_NUMERIC_COLS:
        df[col] = df[col].fillna(0)

    # Subs-screen first-10s click behavior (2026-09-16) — see
    # SUBS_ENTRY_10S_CLICKS_SQL docstring above. A user missing from
    # subs10_df never reached 'subs' at all -> 0 clicks / sentinel timing,
    # same as one who reached it but clicked nothing in the first 10s.
    subs10_df = fetch_subs_entry_10s_clicks(client, min_date, max_date)
    df = df.merge(subs10_df, on="user_pseudo_id", how="left")
    df["n_subs_btn_clicks_10s"] = df["n_subs_btn_clicks_10s"].fillna(0).astype(int)
    df["time_to_first_subs_click_10s_sec"] = df.apply(
        lambda r: (r["first_click_ts"] - r["entry_ts"]) / 1_000_000.0
        if pd.notna(r["first_click_ts"]) else SUBS_CLICK_10S_SENTINEL,
        axis=1,
    )
    df["sec_since_last_subs_click_10s"] = df.apply(
        lambda r: (r["entry_ts"] + 10_000_000 - r["last_click_ts"]) / 1_000_000.0
        if pd.notna(r["last_click_ts"]) else SUBS_CLICK_10S_SENTINEL,
        axis=1,
    )
    df = df.drop(columns=["entry_ts", "first_click_ts", "last_click_ts"], errors="ignore")

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=120,
                         help="How many days of D0 installs to pull, ending "
                              "CHURN_WINDOW_DAYS+1 days ago. is_lost is "
                              "unbounded (checks through today) but "
                              "benefits from the same headroom so its 'ever "
                              "passes' label has converged close to its true "
                              "value rather than still being in the long tail "
                              "(verified 2026-09-03: 90d captures 99.2% of "
                              "eventual SummaryVC-reachers — see features/"
                              "labeling.py). Default raised 60->90 2026-09-04, "
                              "then 90->120 same day (2nd pass, AFTER adding "
                              "the outlier cap in feature_engineering.py):"
                              "the original 45/90/120 sweep (pre-outlier-cap) "
                              "found 90 was the sweet spot and 120 plateaued at "
                              "the same AUC. Re-tested 90 vs 120 with the cap "
                              "in place, on the IDENTICAL test tail (same "
                              "install_date window, since only min_date moves) "
                              "— 120 now wins on every metric (AUC 0.6208->"
                              "0.6255, accuracy 57.05%%->57.13%%, precision "
                              "54.95%%->55.01%%, same recall, fewer FP), despite "
                              "attribution coverage dropping further (11.9%%->"
                              "8.9%%, since af_attribution_received only has "
                              "data from 2026-07-17+) — the extra history "
                              "outweighs the coverage loss once the outlier "
                              "tail isn't distorting StandardScaler anymore.")
    parser.add_argument("--output", choices=["parquet", "clickhouse"], default="parquet")
    parser.add_argument("--buffer-days", type=int, default=None,
                         help="Override the default CHURN_WINDOW_DAYS+1 (91d) "
                              "headroom before 'today' for cohort selection. "
                              "Verified 2026-09-03: SummaryVC-reach capture vs. "
                              "the eventual all-time rate is already ~96%% by "
                              "20d and ~98%% by 35d (not just 91%%/99%% at "
                              "30d/90d as an earlier, coarser check found) — "
                              "so a much smaller buffer (e.g. 21d) sacrifices "
                              "little label accuracy while bringing the cohort "
                              "into the date range where af_attribution_received "
                              "actually has data (>= 2026-07-17; it has zero "
                              "rows before that, so attribution_resolved/"
                              "acq_media_source/is_organic are constant/dead "
                              "for any cohort pulled with the old 91d default "
                              "right now). Only affects this ad hoc backfill "
                              "script, not the live DAG's delayed-label task.")
    args = parser.parse_args()

    client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)

    buffer_days = args.buffer_days if args.buffer_days is not None else CHURN_WINDOW_DAYS + 1
    max_date = (datetime.date.today() - datetime.timedelta(days=buffer_days)).isoformat()
    min_date = (datetime.date.today() - datetime.timedelta(days=buffer_days + args.days)).isoformat()

    print(f"Fetching D0 dismiss-button dataset [{min_date} .. {max_date}] …")
    df = fetch_d0_dismiss_dataset(client, min_date, max_date)
    print(f"  Raw rows  : {len(df):,}")
    if df.empty:
        print("  No rows returned — nothing to save.")
        return df

    print(f"  is_lost (never returned): {df['is_lost'].sum():,}  ({df['is_lost'].mean()*100:.2f}%)")
    print(f"  will_pay_7d purchasers: {df['will_pay_7d'].sum():,}  ({df['will_pay_7d'].mean()*100:.2f}%)")
    print(f"  purchase_real_7d purchasers: {df['purchase_real_7d'].sum():,}  ({df['purchase_real_7d'].mean()*100:.2f}%)")
    print(f"  Attribution resolved by ob_done: {(df['acq_media_source'] != 'unknown').mean()*100:.1f}%")
    print(f"  ATT resolved by ob_done: {(df['att_status'] != 'not_resolved').mean()*100:.1f}%")
    print(f"  Clicked a subs button within 10s of subs entry: "
          f"{(df['n_subs_btn_clicks_10s'] > 0).sum():,} ({(df['n_subs_btn_clicks_10s'] > 0).mean()*100:.2f}%)")

    if args.output == "parquet":
        os.makedirs("data", exist_ok=True)
        df.to_parquet("data/d0_dismiss_dataset.parquet", index=False)
        print("\nSaved: data/d0_dismiss_dataset.parquet")

    return df


if __name__ == "__main__":
    main()
