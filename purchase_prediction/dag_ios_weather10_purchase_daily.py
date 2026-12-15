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


# ── Task 5: D0 dismiss-button delayed-label learner ───────────────────────────
# will_pay_7d only resolves 7 days after the decision — this task finds
# decisions old enough to have a resolved label, calls learn_one() on the
# persisted River model for each, re-pickles it, and asks the API to reload.
#
# The live API process (api/main.py) NEVER calls learn_one() itself — this
# task is the single writer, avoiding multi-worker divergence if the API ever
# scales beyond 1 process. See plan doc for the full rationale.
#
# IMPORTANT deployment assumption (flag for whoever wires this up): this task
# re-pickles models/river_d0_dismiss.pkl from inside the Airflow container's
# filesystem (PROJECT_DIR). That file must live on storage shared with the
# Paywall Decision API host (same pattern the existing model artifacts under
# models/ presumably already rely on) — the POST /v1/dismiss-model/reload call
# at the end only tells the API to re-read the file, it does not transfer it.
# If the two hosts do NOT share that path, this task needs to push the pickled
# bytes to the API host instead (e.g. via a new authenticated upload endpoint)
# rather than reload-in-place.
#
# Uses clickhouse_connect (HTTP, port 8123) like the other tasks in this DAG —
# clickhouse_driver (TCP) is firewalled from the Docker subnet (see file
# docstring). features/labeling.py's label_will_pay_7d() is pure Python (no DB
# calls) so it's reused as-is; only the row-fetching goes through cc.query_df.
# (All project-module imports happen inside the task function below, after
# sys.path.insert(0, PROJECT_DIR) — same convention as every other task in
# this file. A top-level import here would break DAG parsing.)

def _learn_one_dismiss_model(cc, ds: str, *, model_file: str, label_col: str,
                              label_delay_days: int, learned_flag_col: str) -> None:
    """
    Shared learn_one logic for ONE of the two dismiss-button models — see
    api/dismiss_model.py module docstring for why there are two (is_lost
    PRIMARY decision model, will_pay_7d purchase-intent FILTER model), each
    on its OWN artifact file, OWN label-resolution delay, and OWN idempotency
    flag column (learned / learned_willpay — a shared single flag would be
    wrong since is_lost needs 91d to resolve but will_pay_7d only 8d; using
    one flag would either block will_pay_7d's faster learning cadence or
    prematurely mark rows "done" before is_lost could ever see them).

    `pending` is fetched via SELECT * (all columns, including the OTHER
    model's learned flag) and re-inserted with only THIS model's flag
    changed — the other flag's current value passes through unchanged,
    safe under ReplacingMergeTree's whole-row-replace semantics.
    """
    import datetime as _dt
    import joblib
    from configs.settings import SOURCE_TABLE, DISMISS_DECISIONS_LOG_TABLE
    from features.feature_engineering import D0_DISMISS_FEATURE_COLS
    from features.labeling import label_will_pay_7d, label_is_lost

    if not os.path.exists(model_file):
        logger.info(f"[learn_dismiss:{label_col}] artifact not found at {model_file} — skipping "
                     f"(not trained/deployed yet)")
        return
    artifact = joblib.load(model_file)

    cutoff = (_dt.datetime.strptime(ds, "%Y-%m-%d") - _dt.timedelta(days=label_delay_days)).date()
    logger.info(f"[learn_dismiss:{label_col}] resolving labels for decisions on/before {cutoff}")

    pending = cc.query_df(f"""
        SELECT * FROM {DISMISS_DECISIONS_LOG_TABLE} FINAL
        WHERE decision_date <= toDate('{cutoff.isoformat()}') AND {learned_flag_col} = 0
    """)
    if pending.empty:
        logger.info(f"[learn_dismiss:{label_col}] no pending decisions to learn from — nothing to do")
        return
    logger.info(f"[learn_dismiss:{label_col}] {len(pending):,} pending decisions")

    # Resolve the label for exactly these users (features/labeling.py is
    # the single source of truth for both definitions).
    if label_col == "will_pay_7d":
        min_ev = (pending["decision_date"].min() + _dt.timedelta(days=1)).isoformat()
        max_ev = (pending["decision_date"].max() + _dt.timedelta(days=label_delay_days - 1)).isoformat()
        pu_rows = list(cc.query(f"""
            SELECT user_pseudo_id, event_date FROM {SOURCE_TABLE}
            WHERE event_name IN ('total_sub_verifyOK_notrial1stpurchased', 'purchase')
              AND event_date >= toDate('{min_ev}') AND event_date <= toDate('{max_ev}')
        """).result_rows)
        tr_rows = list(cc.query(f"""
            SELECT user_pseudo_id, event_date FROM {SOURCE_TABLE}
            WHERE event_name = 'rc_trial_start'
              AND event_date >= toDate('{min_ev}') AND event_date <= toDate('{max_ev}')
        """).result_rows)
        labels = label_will_pay_7d(
            zip(pending["user_pseudo_id"], pending["decision_date"]), pu_rows, tr_rows,
        )
    else:  # is_lost — "got past the paywall" = reaches SummaryVC at all,
           # NOT anchored to decision_date (shared screen — see features/
           # labeling.py). NOT session_start: reopening the app and hitting
           # the same paywall again is still "not passed it".
        min_ev = pending["decision_date"].min().isoformat()
        max_ev = (pending["decision_date"].max() + _dt.timedelta(days=label_delay_days - 1)).isoformat()
        activity_rows = list(cc.query(f"""
            SELECT user_pseudo_id, event_date FROM {SOURCE_TABLE}
            WHERE event_name = 'screen_view_ev' AND ep_screen_name = 'SummaryVC'
              AND event_date >= toDate('{min_ev}') AND event_date <= toDate('{max_ev}')
        """).result_rows)
        labels = label_is_lost(
            zip(pending["user_pseudo_id"], pending["decision_date"]), activity_rows,
        )

    pending = pending.copy()
    pending["_resolved_label"] = labels
    logger.info(f"[learn_dismiss:{label_col}] resolved {sum(labels):,} positives / {len(labels):,} "
                f"({sum(labels)/len(labels)*100:.2f}%)")

    # learn_one on the persisted model, one row at a time, oldest first.
    model = artifact["model"]
    pending = pending.sort_values("decision_date")
    for _, row in pending.iterrows():
        x = {col: row[col] for col in D0_DISMISS_FEATURE_COLS}
        model.learn_one(x, bool(row["_resolved_label"]))
    artifact["model"] = model
    artifact["n_learned"] = artifact.get("n_learned", 0) + len(pending)

    tmp_path = model_file + ".tmp"
    joblib.dump(artifact, tmp_path)
    os.replace(tmp_path, model_file)   # atomic — API never reads a half-written file
    logger.info(f"[learn_dismiss:{label_col}] learned {len(pending):,} rows, re-pickled {model_file} "
                f"(n_learned total={artifact['n_learned']:,})")

    # Mark processed (ReplacingMergeTree re-insert — same insert-only pattern
    # as every other table in this pipeline, no UPDATE). Only THIS model's
    # flag changes; the other model's learned/learned_willpay column passes
    # through with its current value from the SELECT * above.
    now = _dt.datetime.now()
    pending[learned_flag_col] = 1
    pending["learned_at"] = now
    pending["inserted_at"] = now
    pending = pending.drop(columns=["_resolved_label"])
    cc.insert_df(DISMISS_DECISIONS_LOG_TABLE, pending)


def _learn_dismiss_from_delayed_labels(**context) -> None:
    import sys
    sys.path.insert(0, PROJECT_DIR)
    os.chdir(PROJECT_DIR)

    from configs.settings import (
        DISMISS_LABEL_DELAY_DAYS, DISMISS_LOST_LABEL_DELAY_DAYS,
        MODEL_FILE_DISMISS_D0, MODEL_FILE_DISMISS_WILLPAY,
    )

    cc = _ch_client()
    ds = context["ds"]

    # Two independent passes — is_lost (91d delay, primary decision model)
    # and will_pay_7d (8d delay, purchase-intent filter model). See
    # _learn_one_dismiss_model docstring for why they can't share one flag.
    _learn_one_dismiss_model(
        cc, ds, model_file=MODEL_FILE_DISMISS_D0, label_col="is_lost",
        label_delay_days=DISMISS_LOST_LABEL_DELAY_DAYS, learned_flag_col="learned",
    )
    _learn_one_dismiss_model(
        cc, ds, model_file=MODEL_FILE_DISMISS_WILLPAY, label_col="will_pay_7d",
        label_delay_days=DISMISS_LABEL_DELAY_DAYS, learned_flag_col="learned_willpay",
    )

    # Ask the live API to pick up whichever pickle(s) changed immediately
    # (fallback: its own 5-min mtime-poll loop will catch it anyway — see
    # api/main.py). Single reload call refreshes both artifacts.
    import json, urllib.request, urllib.error
    url = f"{PAYWALL_API_BASE}/v1/dismiss-model/reload"
    req = urllib.request.Request(url, method="POST", headers={"X-Api-Key": PAYWALL_API_KEY})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode())
        logger.info(f"[learn_dismiss] {body}")
    except urllib.error.URLError as e:
        logger.error(f"[learn_dismiss] reload call failed (mtime-poll fallback will catch it): {e}")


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
    t_learn_dismiss = PythonOperator(task_id="learn_dismiss_button_model",
                                      python_callable=_learn_dismiss_from_delayed_labels)

    t_feat >> t_pred >> t_reload

    # learn_dismiss_button_model is independent of the purchase_score pipeline
    # (its own table/model) — runs in parallel with build_feature_mart→predict_all
    # rather than serialized after reload_paywall_api_cache, so a slow/failed
    # dismiss-button learner never delays the existing paywall-decision cache refresh.
    t_learn_dismiss
