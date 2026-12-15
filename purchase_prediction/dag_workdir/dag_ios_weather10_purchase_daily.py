"""
DAG: ios_weather10_purchase_daily

Lịch  : 12:00 UTC (19:00 VN) hằng ngày
        — dữ liệu ngày hôm trước chỉ thực sự đầy đủ sau 19:00 VN (xác nhận 2026-08-06);
          lịch cũ 11:00 UTC (18:00 VN) chạy sớm hơn 1 tiếng, có thể build feature mart
          trên dữ liệu event chưa đầy đủ của snapshot_date.
        — vẫn sau dag_raw_to_staging (10 UTC) để đảm bảo flat table đã sẵn sàng

Flow  :
  build_feature_mart (geo/device doc truc tiep tu ga4_raw, khong qua bang geo trung gian nua)
    → predict_all
        → reload_paywall_api_cache

  retrain_dismiss_fixed6s_models (độc lập, song song với nhánh trên — xem
    Task 5 bên dưới)

Dùng clickhouse_connect (HTTP port 8123) — cùng cách các DAG khác trong project.
clickhouse_driver (TCP port 9000) bị firewall block từ Docker subnet.

Manual trigger:
  airflow dags trigger ios_weather10_purchase_daily \
    --conf '{"snapshot_date": "2026-08-04"}'
"""
import logging
import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

# Container path: host /home/toh/airflow/dags/ios_weather10_purchase → container /opt/airflow/dags/ios_weather10_purchase
PROJECT_DIR  = "/opt/airflow/dags/ios_weather10_purchase"
CH_HOST      = os.environ.get("CH_HOST", "localhost")
CH_HTTP_PORT = 8123
CH_USER      = os.environ.get("CH_USER", "default")
CH_PASSWORD  = os.environ.get("CH_PASSWORD", "")

logger = logging.getLogger(__name__)

default_args = {
    "owner":            "ml-team",
    "retries":          1,
    "retry_delay":      timedelta(minutes=20),
    "email_on_failure": False,
}


def _ch_client():
    """Return a clickhouse_connect client (HTTP port 8123)."""
    import clickhouse_connect
    return clickhouse_connect.get_client(
        host=CH_HOST, port=CH_HTTP_PORT,
        username=CH_USER, password=CH_PASSWORD,
    )


# ── Task 1: Build feature mart ──────────────────────────────────────────────────────────────
# Geo/device (country, continent, language, os_version, device_model) doc truc tiep
# tu ios_weather10_ga4_raw trong FEATURE_SQL (features/build_feature_mart.py) --
# da bo buoc insert rieng vao bang ios_weather10_user_device_geo (2026-08-06).
# Luu y: bang do van con duoc ios_weather10_inactive tham chieu, nhung project do
# hien khong co DAG nao chay trong Airflow nen khong co rui ro chuc nang.

# ── Task 2: Build feature mart ────────────────────────────────────────────────

def _build_feature_mart(**context) -> None:
    import sys
    sys.path.insert(0, PROJECT_DIR)
    os.chdir(PROJECT_DIR)

    from features.build_feature_mart import FEATURE_SQL, FEATURE_WINDOW_DAYS
    from configs.settings import MART_FEATURE_TABLE, SOURCE_TABLE

    snap = (context["dag_run"].conf or {}).get("snapshot_date") or context["ds"]
    logger.info(f"[feature_mart] building for date={snap}")

    sql = FEATURE_SQL.format(
        mart_table=MART_FEATURE_TABLE,
        source=SOURCE_TABLE,
        snapshot_date=snap,
        window=FEATURE_WINDOW_DAYS,
    )
    cc = _ch_client()
    cc.command(sql, settings={"use_client_time_zone": 1})

    count = cc.query(
        f"SELECT count() FROM {MART_FEATURE_TABLE} FINAL WHERE snapshot_date = toDate('{snap}')"
    ).first_row[0]
    logger.info(f"[feature_mart] [{snap}] inserted {count:,} rows")


# ── Task 3: Predict all ───────────────────────────────────────────────────────

FETCH_SQL = """
SELECT *
FROM {table} FINAL
WHERE snapshot_date = toDate('{date}')
"""

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS ios_weather10.ios_weather10_user_all_scores
(
    prediction_date   Date,
    user_pseudo_id    String,
    purchase_score    Float32,
    trial_score       Float32,
    churn_score       Float32,
    frustration_score Float32,
    show_paywall      UInt8,
    paywall_name      String,
    experiment_group  String,
    segment           String,
    risk_tier         String,
    decision          String,
    inserted_at       DateTime
) ENGINE = ReplacingMergeTree(inserted_at)
ORDER BY (prediction_date, user_pseudo_id)
"""

OUTPUT_TABLE = "ios_weather10.ios_weather10_user_all_scores"


def _predict_all(**context) -> None:
    import sys, datetime
    sys.path.insert(0, PROJECT_DIR)
    os.chdir(PROJECT_DIR)

    import numpy as np
    import pandas as pd
    from configs.settings import (
        MART_FEATURE_TABLE,
        MODEL_FILE_D0, MODEL_FILE_D1_6, MODEL_FILE_D7, MODEL_FILE_TRIAL_D0,
    )
    from features.feature_engineering import add_derived_features
    from prediction.export_paywall_targets import paywall_name as get_paywall_name, THRESH_VIRGIN, THRESH_LAPSED
    from analysis.experiment import experiment_group
    from prediction.predict_all import (
        load_artifact, score_model, assign_risk_tier, assign_segment,
        make_decision, compute_frustration, DSI_D1_MIN, DSI_D1_MAX,
    )

    snap = (context["dag_run"].conf or {}).get("snapshot_date") or context["ds"]
    logger.info(f"[predict_all] scoring date={snap}")

    cc = _ch_client()
    cc.command(CREATE_TABLE_SQL)

    df = cc.query_df(FETCH_SQL.format(table=MART_FEATURE_TABLE, date=snap))
    if df.empty:
        logger.warning(f"[predict_all] no feature rows for {snap} — skipping")
        return

    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["install_date"]  = pd.to_datetime(df["install_date"])
    df = add_derived_features(df)
    logger.info(f"[predict_all] loaded {len(df):,} users")

    # Load models
    MODEL_FILE_TRIAL = "models/lgbm_trial_7d.pkl"
    MODEL_FILE_CHURN = "models/lgbm_churn_30d.pkl"
    art_d7    = load_artifact(MODEL_FILE_D7)
    art_d1_6  = load_artifact(MODEL_FILE_D1_6)
    art_d0    = load_artifact(MODEL_FILE_D0)
    art_tr_d0 = load_artifact(MODEL_FILE_TRIAL_D0)
    art_trial = load_artifact(MODEL_FILE_TRIAL)
    art_churn = load_artifact(MODEL_FILE_CHURN)

    # Score
    dsi       = df["days_since_install"]
    mask_d0   = dsi < DSI_D1_MIN
    mask_d1_6 = (dsi >= DSI_D1_MIN) & (dsi <= DSI_D1_MAX)
    mask_d7   = dsi > DSI_D1_MAX

    pu = np.zeros(len(df), dtype=np.float32)
    if mask_d7.any():   pu[mask_d7.values]   = score_model(df[mask_d7],   art_d7)
    if mask_d1_6.any(): pu[mask_d1_6.values] = score_model(df[mask_d1_6], art_d1_6)
    if mask_d0.any():   pu[mask_d0.values]   = score_model(df[mask_d0],   art_d0)
    df["purchase_score"] = pu

    tr = np.zeros(len(df), dtype=np.float32)
    if mask_d0.any():    tr[mask_d0.values]  = score_model(df[mask_d0],  art_tr_d0)
    if (~mask_d0).any(): tr[~mask_d0.values] = score_model(df[~mask_d0], art_trial)
    df["trial_score"] = tr
    df["churn_score"] = score_model(df, art_churn)

    df["frustration_score"] = compute_frustration(df)
    df["segment"]   = [assign_segment(bool(r.has_purchased_before), bool(r.has_trialed_before),
                                      bool(r.is_expired_subscriber), bool(r.is_trial_active))
                       for r in df.itertuples()]
    df["risk_tier"] = [assign_risk_tier(s) for s in df["purchase_score"]]

    decisions           = [make_decision(r.purchase_score, r.trial_score, r.churn_score,
                                         r.frustration_score, is_lapsed=(r.segment == "lapsed"),
                                         thresh_virgin=THRESH_VIRGIN, thresh_lapsed=THRESH_LAPSED)
                           for r in df.itertuples()]
    df["decision"]      = [d[0] for d in decisions]
    df["show_paywall"]  = [int(d[1]) for d in decisions]
    df["paywall_name"]  = [get_paywall_name(r.purchase_score, r.segment == "lapsed")
                           for r in df.itertuples()]
    df["experiment_group"] = df["user_pseudo_id"].apply(experiment_group)

    pred_date   = datetime.date.fromisoformat(snap)
    inserted_at = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    df["prediction_date"] = pred_date
    df["inserted_at"]     = inserted_at

    cols = ["prediction_date", "user_pseudo_id", "purchase_score", "trial_score",
            "churn_score", "frustration_score", "show_paywall", "paywall_name",
            "experiment_group", "segment", "risk_tier", "decision", "inserted_at"]
    cc.insert_df(OUTPUT_TABLE, df[cols])

    show_n = df["show_paywall"].sum()
    logger.info(f"[predict_all] {len(df):,} rows inserted | "
                f"show_paywall={show_n:,} ({show_n/len(df)*100:.1f}%) | "
                f"purchase_score_mean={df['purchase_score'].mean():.4f}")


# ── Task 4: Reload Paywall Decision API cache ─────────────────────────────────
# API chay tren host tai 0.0.0.0:8000 (ngoai container) -- tu trong container Airflow
# goi qua gateway IP cua docker bridge network (172.18.0.1), verify 2026-08-06.
# Khong co buoc nay thi API chi tu reload cache sau 2h sang hom sau (_refresh_loop
# trong api/main.py), tre vo ich ~7 tieng so voi luc predict_all vua insert xong.
PAYWALL_API_BASE = "http://172.18.0.1:8000"
PAYWALL_API_KEY  = "test-key"   # TODO: thay bang Airflow Variable/Connection khi co key that


def _reload_paywall_cache(**context) -> None:
    import json
    import urllib.request
    import urllib.error

    url = f"{PAYWALL_API_BASE}/v1/cache/reload"
    req = urllib.request.Request(
        url, method="POST",
        headers={"X-Api-Key": PAYWALL_API_KEY},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode())
    except urllib.error.URLError as e:
        logger.error(f"[reload_cache] khong goi duoc {url}: {e}")
        raise
    logger.info(f"[reload_cache] {body}")


# ── Task 5: Subs Close-button fixed-6s models — FULL daily retrain ───────────
# REPLACES the old delayed-label learn_one() task (2026-09-25) — that task
# targeted a DIFFERENT, now-abandoned model (D0_DISMISS_FEATURE_COLS,
# anchored at ob_done, fed from a live decisions-log table that was never
# actually populated since the app never shipped that architecture — the
# task had in fact been failing for days with KeyError: 'n_subs_btn_clicks_10s'
# because the ClickHouse decisions-log table was missing 3 columns Python
# expected). The CURRENT shipped architecture (see reports/
# ios_client_implementation_spec.html) is the "fixed-6s" one: is_lost (23
# feature) + will_pay (11 feature) both score once at t=6s after the user's
# FIRST-EVER entry into the subs screen, computed ON-DEVICE from 2 bundled
# JSON weight files — no live decisions-log, no learn_one() needed. This task
# retrains BOTH models from scratch every day on a rolling window of fresh
# ClickHouse data and re-exports the 2 JSON files, so a fresh app release (or
# a future Firebase-based pull — not wired yet, see report) always ships an
# up-to-date model.
#
# Methodology matches training/train_final_production.py (the script used to
# hand-verify this end-to-end before wiring it into the DAG — see
# training/test_retrain_task.py for the standalone HTTP-only dry run this was
# validated against): progressive predict-then-learn (river) over the full
# window, chronological order, so the threshold is picked from honest
# out-of-sample-style scores AND the final model state has learned from every
# row. is_lost threshold = score cut hitting 80% target recall (find_threshold).
# will_pay threshold = score cut excluding the top 15% (percentile_filter_threshold)
# — see train_d0_dismiss_river_model.py's module docstring for why will_pay
# uses a percentile tail-cut instead of a recall target (too weak standalone).
#
# Data window: cohort install/entry dates in
#   [today - (LABEL_MATURITY_BUFFER_DAYS + TRAINING_WINDOW_DAYS), today - LABEL_MATURITY_BUFFER_DAYS]
# LABEL_MATURITY_BUFFER_DAYS=35 keeps both labels resolved (is_lost's "ever
# reaches SummaryVC" signal is ~98% converged by 35d per the 2026-09-03
# benchmark in build_d0_dismiss_dataset.py; will_pay_7d only needs 8d) AND
# avoids the ClickHouse ingestion-lag artifact found earlier in the project
# (very recent dates have incomplete event volume). TRAINING_WINDOW_DAYS=180
# is a rolling window so the task's daily runtime stays bounded (~40s
# end-to-end on the validated dry run) instead of reprocessing all-time
# history every day.
#
# Uses clickhouse_connect (HTTP, port 8123) exclusively, like every other
# task in this DAG — clickhouse_driver (TCP) is firewalled from the Docker
# subnet (see file docstring). The SQL text/pure-Python pieces are IMPORTED
# from the existing training/ and features/ modules (single source of truth,
# no duplicated logic) — only the DB *execution* layer is swapped from
# clickhouse_driver.Client.execute() to cc.query_df()/cc.query() calls made
# directly in this task, since those modules' own fetch_*() helper functions
# are hardcoded to clickhouse_driver and would hang/fail inside this
# container. (All project-module imports happen inside the task function
# below, after sys.path.insert(0, PROJECT_DIR) — same convention as every
# other task in this file. A top-level import here would break DAG parsing.)

LABEL_MATURITY_BUFFER_DAYS = 35
TRAINING_WINDOW_DAYS       = 180
DISMISS_FIXED6S_MAX_VISIT_DUR_SEC = 1500
DISMISS_FIXED6S_CHECKPOINT_SEC    = 6
DISMISS_FIXED6S_NO_CLICK_SENTINEL = -1.0
DISMISS_FIXED6S_ISLOST_JSON  = os.path.join(PROJECT_DIR, "models", "is_lost_weights.json")
DISMISS_FIXED6S_WILLPAY_JSON = os.path.join(PROJECT_DIR, "models", "will_pay_weights.json")

# market/language tier lookup — mirrors the exact 3 lists validated during
# feature ablation (see reports/subs_dismiss_fixed6s_report.html mục 03/05.A)
_DISMISS_TIER_HIGH = {"US","CA","GB","IE","DE","FR","NL","BE","LU","AT","CH","DK","SE","NO","FI","IS",
    "IT","ES","PT","GR","EE","LV","LT","SI","SK","CY","MT","AU","NZ","JP","KR","SG","HK","TW","MO","IL",
    "AE","SA","QA","KW","BH","OM"}
_DISMISS_TIER_MEDIUM = {"BR","MX","AR","CL","CO","PE","UY","CR","PA","DO","EC","CN","MY","TH","TR","RU",
    "BY","KZ","PL","CZ","HU","RO","BG","HR","RS","ME","MK","BA","AL","ZA","MU"}
_DISMISS_TIER_LOW = {"VN","IN","ID","PH","KH","LA","MM","PK","BD","LK","NP","BT","MV","EG","MA","TN",
    "DZ","JO","IQ","LB","UA","MD","GE","AM","AZ","UZ","KG","TJ","TM","MN","BO","PY","GT","HN","SV","NI",
    "VE","NG","KE","GH","TZ","UG"}


def _dismiss_tier_from_locale(lang):
    if not isinstance(lang, str) or "-" not in lang:
        return "unknown"
    cc_ = lang.rsplit("-", 1)[-1].upper()
    if cc_ in _DISMISS_TIER_HIGH:
        return "high"
    if cc_ in _DISMISS_TIER_MEDIUM:
        return "medium"
    if cc_ in _DISMISS_TIER_LOW:
        return "low"
    return "unknown"


_DISMISS_SUBCONT_TO_CONTINENT = {
    "Southeast Asia": "Asia", "Southern Asia": "Asia", "Eastern Asia": "Asia", "Western Asia": "Asia", "Central Asia": "Asia",
    "Southern Europe": "Europe", "Western Europe": "Europe", "Eastern Europe": "Europe", "Northern Europe": "Europe",
    "South America": "Americas", "Northern America": "Americas", "Central America": "Americas", "Caribbean": "Americas",
    "Western Africa": "Africa", "Northern Africa": "Africa", "Southern Africa": "Africa", "Eastern Africa": "Africa", "Middle Africa": "Africa",
    "Australasia": "Oceania", "Micronesian Region": "Oceania", "Melanesia": "Oceania", "Polynesia": "Oceania",
}


def _dismiss_continent_from_subcont(sc):
    return _DISMISS_SUBCONT_TO_CONTINENT.get(sc, "unknown")


DISMISS_FIXED6S_NUMERIC_LOST = [
    "onboarding_duration_sec", "n_user_engagement_events", "total_engagement_ms", "time_on_permission_sec",
    "ios_major_version", "device_generation", "is_pro_model", "is_high_end_device", "has_clicked_any_button",
    "n_subs_btn_clicks_so_far", "time_to_first_subs_click_sec", "sec_since_last_subs_click",
    "n_clicks_buy_weekly", "n_clicks_buy_weekly_trial", "n_clicks_buy_yearly", "n_clicks_buy_yearly_trial", "n_clicks_restore",
]
DISMISS_FIXED6S_CATEGORICAL_LOST = [
    "att_status", "permission_status", "last_clicked_button", "last_subs_btn_clicked", "language_tier", "continent_bucket",
]
DISMISS_FIXED6S_NUMERIC_PAY = [
    "onboarding_duration_sec", "n_user_engagement_events", "time_on_permission_sec",
    "device_generation", "is_pro_model", "is_high_end_device", "has_clicked_any_button", "n_subs_btn_clicks_6s",
]
DISMISS_FIXED6S_CATEGORICAL_PAY = ["att_status", "permission_status", "continent_bucket"]


def _dismiss_fixed6s_extract_json(pipeline_model, threshold: float) -> dict:
    """River pipeline -> the {intercept, numeric_mean, numeric_std, weights,
    threshold} schema documented in reports/ios_client_implementation_spec.html
    mục 04 — weight keys already match exactly (numeric: feature name;
    categorical: "{field}_{value}", river's own OneHotEncoder key format)."""
    import math
    inner = getattr(pipeline_model, "classifier", pipeline_model)  # unwrap RandomUnderSampler if present (will_pay only)
    lr = inner["LogisticRegression"]
    tu = inner["TransformerUnion"]
    scaler = tu.transformers["Pipeline"]["StandardScaler"]
    return {
        "intercept": float(lr.intercept),
        "numeric_mean": {k: float(v) for k, v in scaler.means.items()},
        "numeric_std": {k: float(math.sqrt(v)) if v > 0 else 1.0 for k, v in scaler.vars.items()},
        "weights": {k: float(v) for k, v in lr.weights.items()},
        "threshold": float(threshold),
    }


def _retrain_dismiss_fixed6s_models(**context) -> None:
    import sys, time, json, datetime as _dt
    sys.path.insert(0, PROJECT_DIR)
    os.chdir(PROJECT_DIR)

    import pandas as pd
    from river import metrics

    from training.train_d0_dismiss_river_model import (
        build_model, _row_to_x, find_threshold, percentile_filter_threshold,
    )
    from training.build_d0_dismiss_dataset import DATASET_SQL, RAW_GEO_TABLE, _add_static_device_geo_features
    from training.build_subs_dismiss_1s_dataset import COHORT_SQL
    from training.build_subs_dwell_dataset import CLICKS_SQL
    from features.labeling import (
        RETURN_ACTIVITY_EV_SQL, PURCHASE_EV_SQL, TRIAL_EV_SQL, _sql_in_list,
        label_is_lost, label_will_pay_7d,
    )
    from features.feature_engineering import SUBS_BUTTON_NAMES, SUBS_BUTTON_COUNT_COLS
    from configs.settings import SOURCE_TABLE, PURCHASE_EVENTS, TRIAL_EVENTS, PURCHASE_WINDOW

    t_start = time.time()
    cc = _ch_client()
    ds = context["ds"]
    today = _dt.date.fromisoformat(ds)
    max_date = (today - _dt.timedelta(days=LABEL_MATURITY_BUFFER_DAYS)).isoformat()
    min_date = (today - _dt.timedelta(days=LABEL_MATURITY_BUFFER_DAYS + TRAINING_WINDOW_DAYS)).isoformat()
    logger.info(f"[retrain_dismiss] ds={ds}  training window: [{min_date} .. {max_date}]")

    # 1) Cohort — first-ever subs entry per user + dwell duration
    cohort_sql_filled = COHORT_SQL.format(source=SOURCE_TABLE, min_date=min_date, max_date=max_date)
    cohort = cc.query_df(cohort_sql_filled)
    cohort = cohort[(cohort["total_dur_sec"] >= 0) & (cohort["total_dur_sec"] <= DISMISS_FIXED6S_MAX_VISIT_DUR_SEC)].reset_index(drop=True)
    cohort = cohort[cohort["total_dur_sec"] >= DISMISS_FIXED6S_CHECKPOINT_SEC].reset_index(drop=True)
    logger.info(f"[retrain_dismiss] cohort with >= {DISMISS_FIXED6S_CHECKPOINT_SEC}s dwell: {len(cohort):,}")
    if len(cohort) < 500:
        logger.warning("[retrain_dismiss] cohort too small — skipping this run, keeping last good JSON artifacts")
        return

    # 2) Raw click_btn_ev rows for that cohort (subs screen only, 5 subs buttons)
    subs_button_names_sql = "(" + ",".join(f"'{n}'" for n in SUBS_BUTTON_NAMES) + ")"
    clicks_sql = CLICKS_SQL.format(source=SOURCE_TABLE, cohort_sql=cohort_sql_filled, subs_button_names=subs_button_names_sql)
    clicks = cc.query_df(clicks_sql)
    logger.info(f"[retrain_dismiss] click_btn_ev rows: {len(clicks):,}")

    # 3) Single t=6s checkpoint behavior features per user — same logic as
    #    training/build_subs_dismiss_1s_dataset.py's expand_checkpoints_1s,
    #    trimmed to exactly ONE checkpoint (elapsed=6) instead of a full sweep.
    clicks_by_user = {
        uid: g[["event_timestamp", "ep_click_btn_ev_name"]].sort_values("event_timestamp").to_numpy()
        for uid, g in clicks.groupby("user_pseudo_id")
    } if not clicks.empty else {}

    rows = []
    for visit in cohort.itertuples(index=False):
        checkpoint_ts = visit.entry_ts + DISMISS_FIXED6S_CHECKPOINT_SEC * 1_000_000
        user_clicks = clicks_by_user.get(visit.user_pseudo_id)
        n_clicks, last_btn = 0, "none"
        t_first, t_last = DISMISS_FIXED6S_NO_CLICK_SENTINEL, DISMISS_FIXED6S_NO_CLICK_SENTINEL
        per_button = [0] * len(SUBS_BUTTON_NAMES)
        if user_clicks is not None:
            mask = (user_clicks[:, 0] >= visit.entry_ts) & (user_clicks[:, 0] <= checkpoint_ts)
            matched = user_clicks[mask]
            n_clicks = len(matched)
            if n_clicks:
                last_btn = matched[-1, 1]
                t_first = (matched[0, 0] - visit.entry_ts) / 1_000_000.0
                t_last = (checkpoint_ts - matched[-1, 0]) / 1_000_000.0
                for i, name in enumerate(SUBS_BUTTON_NAMES):
                    per_button[i] = int((matched[:, 1] == name).sum())
        rows.append((visit.user_pseudo_id, n_clicks, last_btn, t_first, t_last, *per_button))

    behavior = pd.DataFrame(rows, columns=[
        "user_pseudo_id", "n_subs_btn_clicks_so_far", "last_subs_btn_clicked",
        "time_to_first_subs_click_sec", "sec_since_last_subs_click", *SUBS_BUTTON_COUNT_COLS,
    ])

    # 4) Static 14-field profile (same date window)
    static_df = cc.query_df(DATASET_SQL.format(source=SOURCE_TABLE, geo_source=RAW_GEO_TABLE, min_date=min_date, max_date=max_date))
    static_df["install_date"] = pd.to_datetime(static_df["install_date"])
    static_df = _add_static_device_geo_features(static_df)
    static_df = static_df.drop_duplicates(subset=["user_pseudo_id"], keep="first")
    logger.info(f"[retrain_dismiss] static profile rows: {len(static_df):,}")

    # 5) Labels — is_lost (through ds, unbounded like the original backfill
    #    script) + will_pay_7d (window anchored to install_date)
    min_ev_churn = static_df["install_date"].min().date().isoformat()
    activity_rows = list(cc.query(RETURN_ACTIVITY_EV_SQL.format(source=SOURCE_TABLE, min_date=min_ev_churn, max_date=ds)).result_rows)
    static_df["is_lost"] = label_is_lost(zip(static_df["user_pseudo_id"], static_df["install_date"]), activity_rows)

    min_ev_purchase = (static_df["install_date"].min().date() + _dt.timedelta(days=1)).isoformat()
    max_ev_purchase = (static_df["install_date"].max().date() + _dt.timedelta(days=PURCHASE_WINDOW)).isoformat()
    pu_rows = list(cc.query(PURCHASE_EV_SQL.format(source=SOURCE_TABLE, events=_sql_in_list(PURCHASE_EVENTS), min_date=min_ev_purchase, max_date=max_ev_purchase)).result_rows)
    tr_rows = list(cc.query(TRIAL_EV_SQL.format(source=SOURCE_TABLE, events=_sql_in_list(TRIAL_EVENTS), min_date=min_ev_purchase, max_date=max_ev_purchase)).result_rows)
    static_df["will_pay_7d"] = label_will_pay_7d(zip(static_df["user_pseudo_id"], static_df["install_date"]), pu_rows, tr_rows)
    logger.info(f"[retrain_dismiss] is_lost={static_df['is_lost'].mean()*100:.2f}%  will_pay_7d={static_df['will_pay_7d'].mean()*100:.2f}%")

    # 6) Merge — INNER on user_pseudo_id (must have a subs-entry with >=6s
    #    dwell AND a resolvable static profile)
    df = cohort[["user_pseudo_id", "entry_ts"]].merge(behavior, on="user_pseudo_id", how="left")
    df = df.merge(static_df, on="user_pseudo_id", how="inner")
    logger.info(f"[retrain_dismiss] final merged rows: {len(df):,}")
    if len(df) < 500:
        logger.warning("[retrain_dismiss] merged dataset too small — skipping this run, keeping last good JSON artifacts")
        return

    df["language_tier"] = df["language"].map(_dismiss_tier_from_locale)
    df["continent_bucket"] = df["sub_continent"].map(_dismiss_continent_from_subcont)
    cap = df["total_engagement_ms"].quantile(0.99)
    df["total_engagement_ms"] = df["total_engagement_ms"].clip(upper=cap)
    df["n_subs_btn_clicks_6s"] = df["n_subs_btn_clicks_so_far"]
    df = df.sort_values("entry_ts").reset_index(drop=True)
    logger.info(f"[retrain_dismiss] data prep done in {round(time.time() - t_start)}s")

    def _train_and_export(name, label_col, use_undersample, numeric_cols, categorical_cols,
                           threshold_kind, threshold_arg, out_path):
        t0 = time.time()
        feat = numeric_cols + categorical_cols
        model = build_model(use_undersample, numeric_cols, categorical_cols)
        y_true, scores = [], []
        auc = metrics.ROCAUC()
        for _, row in df.iterrows():
            x = _row_to_x(row, feat)
            y = bool(row[label_col])
            p = model.predict_proba_one(x).get(True, 0.0)
            y_true.append(y)
            scores.append(p)
            auc.update(y, p)
            model.learn_one(x, y)
        if threshold_kind == "recall":
            threshold, achieved = find_threshold(y_true, scores, target_recall=threshold_arg)
            logger.info(f"[retrain_dismiss:{name}] PV-AUC={auc.get():.4f} threshold(target_recall={threshold_arg})={threshold:.4f} recall={achieved:.3f}")
        else:
            threshold = percentile_filter_threshold(scores, threshold_arg)
            excl = sum(1 for s in scores if s >= threshold) / len(scores) * 100
            logger.info(f"[retrain_dismiss:{name}] PV-AUC={auc.get():.4f} threshold(exclude_top={threshold_arg}%)={threshold:.4f} actual_excluded={excl:.1f}%")

        payload = _dismiss_fixed6s_extract_json(model, threshold)
        tmp_path = out_path + ".tmp"
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(tmp_path, "w") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, out_path)   # atomic write — never leave a half-written JSON on disk
        logger.info(f"[retrain_dismiss:{name}] {len(payload['weights'])} weight keys, "
                    f"trained on {len(df):,} rows, wrote {out_path} in {round(time.time() - t0)}s")

    _train_and_export("is_lost", "is_lost", False,
                       DISMISS_FIXED6S_NUMERIC_LOST, DISMISS_FIXED6S_CATEGORICAL_LOST,
                       "recall", 0.80, DISMISS_FIXED6S_ISLOST_JSON)
    _train_and_export("will_pay", "will_pay_7d", True,
                       DISMISS_FIXED6S_NUMERIC_PAY, DISMISS_FIXED6S_CATEGORICAL_PAY,
                       "percentile", 15.0, DISMISS_FIXED6S_WILLPAY_JSON)

    logger.info(f"[retrain_dismiss] TOTAL {round(time.time() - t_start)}s. "
                f"JSON files ready at {DISMISS_FIXED6S_ISLOST_JSON} / {DISMISS_FIXED6S_WILLPAY_JSON} — "
                f"Firebase upload NOT wired yet (deliberately out of scope for now, per explicit request "
                f"2026-09-25 — add a new task here once the Firebase mechanism/credentials are decided).")


# ── DAG definition ────────────────────────────────────────────────────────────

with DAG(
    dag_id="ios_weather10_purchase_daily",
    description="Daily: update geo → build feature mart → predict all → write paywall targets",
    default_args=default_args,
    schedule_interval="0 12 * * *",   # 12:00 UTC = 19:00 VN — khớp thời điểm data ngày hôm trước thực sự sẵn sàng
    start_date=datetime(2026, 8, 4),
    catchup=False,
    tags=["ios-weather10", "purchase", "predict"],
    max_active_runs=1,
) as dag:

    t_feat = PythonOperator(task_id="build_feature_mart", python_callable=_build_feature_mart)
    t_pred = PythonOperator(task_id="predict_all",        python_callable=_predict_all)
    t_reload = PythonOperator(task_id="reload_paywall_api_cache", python_callable=_reload_paywall_cache)
    t_retrain_dismiss = PythonOperator(task_id="retrain_dismiss_fixed6s_models",
                                        python_callable=_retrain_dismiss_fixed6s_models)

    t_feat >> t_pred >> t_reload

    # retrain_dismiss_fixed6s_models is independent of the purchase_score
    # pipeline (its own ClickHouse cohort/table, its own JSON artifacts) —
    # runs in parallel with build_feature_mart→predict_all rather than
    # serialized after reload_paywall_api_cache, so a slow/failed retrain
    # never delays the existing paywall-decision cache refresh.
    t_retrain_dismiss
