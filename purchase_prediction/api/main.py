"""
Paywall Decision API

GET /v1/paywall-decision?user_id=<user_pseudo_id>
  → { show_paywall, paywall_type, score, recommended_action, segment }

Flow:
  1. iOS app gọi endpoint khi session_start
  2. API lookup user trong in-memory cache (< 1ms)
  3. Cache reload mỗi ngày lúc 19:00 VN (sau predict_all DAG) từ ios_weather10_user_all_scores
  4. User không có trong cache → show_paywall=false (cold/new user)

Data lag: ingestion hoàn tất sau 18:00 VN — predict_all DAG chạy lúc 19:00 VN với
snapshot_date = yesterday → prediction_date = yesterday. Cache load dùng yesterday.

Auth: API-Key header  X-Api-Key: <key>  (set trong env var API_KEY)

Run:
  uvicorn api.main:app --host 0.0.0.0 --port 8000
"""
import os, datetime, logging, asyncio
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Header, Query, Depends
from clickhouse_driver import Client

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import (
    CH_HOST, CH_PORT, CH_USER, CH_PASSWORD,
    MART_FEATURE_TABLE,
)
from analysis.experiment import experiment_group
from api import dismiss_model, geo_from_ip
from features.feature_engineering import D0_DISMISS_FEATURE_COLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

API_KEY = os.environ.get("PAYWALL_API_KEY", "change-me-in-production")

ALL_SCORES_TABLE = "ios_weather10.ios_weather10_user_all_scores"

# ── In-memory cache ────────────────────────────────────────────────────────────
# Dict: user_pseudo_id → decision dict
# Loaded once at startup, refreshed daily in background

_cache: dict[str, dict] = {}
_cache_date: Optional[datetime.date] = None

# Đọc từ ios_weather10_user_all_scores — tất cả fields đã được pre-compute bởi predict_all DAG.
# JOIN feature mart để lấy days_since_install (không có trong all_scores).
# Dùng prediction_date = yesterday vì DAG chạy với snapshot_date = yesterday.
LOAD_SQL = """
SELECT
    s.user_pseudo_id,
    s.purchase_score,
    s.risk_tier,
    s.segment,
    s.show_paywall,
    s.paywall_name,
    s.experiment_group,
    s.decision,
    coalesce(f.days_since_install, -1) AS days_since_install
FROM {all_scores_table} s FINAL
ANY LEFT JOIN (
    SELECT user_pseudo_id, days_since_install
    FROM {feat_table} f2 FINAL
    WHERE snapshot_date = toDate('{date}')
) f ON s.user_pseudo_id = f.user_pseudo_id
WHERE s.prediction_date = toDate('{date}')
"""


def _ch_client() -> Client:
    return Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)


def _target_date() -> datetime.date:
    """Ngày prediction cần load: yesterday (DAG chạy với snapshot=yesterday)."""
    return datetime.date.today() - datetime.timedelta(days=1)


def _load_cache(date_str: str) -> dict[str, dict]:
    log.info(f"Loading cache for {date_str} …")
    client = _ch_client()
    sql = LOAD_SQL.format(
        all_scores_table=ALL_SCORES_TABLE,
        feat_table=MART_FEATURE_TABLE,
        date=date_str,
    )
    rows, cols = client.execute(sql, with_column_types=True)
    col_names = [c[0] for c in cols]

    import pandas as pd
    df = pd.DataFrame(rows, columns=col_names)

    if df.empty:
        log.warning(f"No predictions for {date_str}")
        return {}

    cache = {}
    show_count = 0
    for _, row in df.iterrows():
        show = bool(row["show_paywall"])
        if show:
            show_count += 1
        cache[row["user_pseudo_id"]] = {
            "show_paywall":       show,
            "paywall_name":       str(row["paywall_name"]) if show else "none",
            "trigger_source":     "ml_model",
            "experiment_group":   str(row["experiment_group"]),
            "segment":            str(row["segment"]),
            "score":              round(float(row["purchase_score"]), 4),
            "risk_tier":          str(row["risk_tier"]),
            "recommended_action": "",
            "top_intent_signal":  "",
            "days_since_install": int(row.get("days_since_install") or -1),
        }

    log.info(f"Cache loaded: {len(cache)} users ({show_count} show_paywall=True) "
             f"from prediction_date={date_str}")
    return cache


async def _refresh_loop():
    """Background task: reload cache khi sang ngày mới (sau 19:30 VN = 12:30 UTC)."""
    global _cache, _cache_date
    while True:
        await asyncio.sleep(300)   # check every 5 minutes
        target = _target_date()
        if target != _cache_date:
            now = datetime.datetime.now()
            # Đợi đến 12:30 UTC (19:30 VN) để predict_all DAG chắc chắn xong
            if now.hour > 12 or (now.hour == 12 and now.minute >= 30) or _cache_date is None:
                try:
                    new_cache = _load_cache(target.isoformat())
                    if new_cache or _cache_date is None:
                        _cache = new_cache
                        _cache_date = target
                        log.info(f"Cache refreshed — prediction_date={target}")
                except Exception as e:
                    log.error(f"Cache refresh failed for {target}: {e}")


async def _dismiss_model_refresh_loop():
    """Background fallback: poll models/river_d0_dismiss.pkl's mtime every 5
    min and reload if it changed. Primary pickup is the DAG's explicit
    POST /v1/dismiss-model/reload right after the daily learner task
    re-pickles it — this loop only matters if that HTTP call fails."""
    while True:
        await asyncio.sleep(300)
        try:
            if dismiss_model.reload_if_stale():
                log.info("Dismiss model reloaded (mtime changed)")
        except Exception as e:
            log.error(f"Dismiss model reload_if_stale failed: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _cache, _cache_date
    target = _target_date()
    try:
        _cache = _load_cache(target.isoformat())
        _cache_date = target
    except Exception as e:
        log.error(f"Initial cache load failed: {e}")
        _cache = {}
        _cache_date = target

    dismiss_model.load()          # OK if artifact doesn't exist yet — serves safe default
    dismiss_model.load_willpay()  # optional filter model — OK if artifact doesn't exist yet

    refresh_task = asyncio.create_task(_refresh_loop())
    dismiss_refresh_task = asyncio.create_task(_dismiss_model_refresh_loop())
    yield
    refresh_task.cancel()
    dismiss_refresh_task.cancel()


app = FastAPI(
    title="Paywall Decision API",
    version="1.0",
    lifespan=lifespan,
)


# ── Auth ──────────────────────────────────────────────────────────────────────

def verify_api_key(x_api_key: str = Header(..., alias="X-Api-Key")):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/v1/paywall-decision")
def paywall_decision(
    user_id: str = Query(..., description="user_pseudo_id from Firebase Analytics"),
    _key: str = Depends(verify_api_key),
):
    """
    Returns paywall decision for a user.

    Call on every session_start. Response is cached — latency < 2ms.

    show_paywall=false → do nothing
    show_paywall=true  → show paywall_type at appropriate moment in session
    """
    decision = _cache.get(user_id)

    if decision:
        return decision

    # User hoàn toàn không có trong feature mart hôm nay (chưa active / chưa được
    # chấm điểm / đã bị loại premium) — genuinely không có data thật để trả.
    # User có score nhưng dưới threshold giờ đã có trong _cache (xem _load_cache),
    # không rơi vào nhánh này nữa.
    exp_grp = experiment_group(user_id)
    return {
        "show_paywall":       False,
        "paywall_name":       "none",
        "trigger_source":     "ml_model",
        "experiment_group":   exp_grp,
        "segment":            "cold",
        "score":              0.0,
        "risk_tier":          "cold",
        "recommended_action": "",
        "top_intent_signal":  "",
        "days_since_install": -1,
    }


@app.get("/v1/health")
def health():
    return {
        "status": "ok",
        "cache_date": _cache_date.isoformat() if _cache_date else None,
        "cache_size": len(_cache),
    }


@app.get("/v1/dismiss-button-decision")
def dismiss_button_decision(
    user_id: str = Query(..., description="user_pseudo_id from Firebase Analytics"),
    onboarding_duration_sec: float = Query(...),
    n_user_engagement_events: int = Query(...),
    total_engagement_ms: float = Query(...),
    time_on_permission_sec: float = Query(...),
    ios_major_version: int = Query(...),
    device_generation: int = Query(...),
    is_pro_model: int = Query(...),
    is_high_end_device: int = Query(...),
    has_clicked_any_button: int = Query(...),
    att_status: str = Query(...),
    acq_media_source: str = Query(...),
    last_clicked_button: str = Query(...),
    permission_status: str = Query(...),
    language: str = Query(..., description="device locale, e.g. 'vi-vn'"),
    cf_ip_country: Optional[str] = Header(None, alias="CF-IPCountry"),
    _key: str = Depends(verify_api_key),
):
    """
    Live D0 "show dismiss paywall button" decision — River model, called
    fresh right at ob_done (before the paywall's first show), NOT cached.

    Every feature value is something the client already knows locally at
    that instant (see features/feature_engineering.py's
    D0_DISMISS_FEATURE_COLS docstring for why) — no DB round-trip in this
    request path, matching the low-latency requirement of sitting directly
    on paywall render. Exceptions: sub_continent/market_tier (2026-09-04) —
    these are geo-IP-resolved fields in the training data (GA4's own
    backend resolves them from the request IP), which the client has no
    reliable local equivalent for (device locale is a user/carrier
    SETTING, not IP geolocation, and can disagree with it arbitrarily) — so
    they're resolved here server-side from the CF-IPCountry header
    (Cloudflare's edge-computed IP country, present on every request when
    behind a Cloudflare Tunnel) via geo_from_ip.resolve_geo(), not sent by
    the client at all. market_tier is a 3-tier (high/medium/low/unknown)
    income classification, replacing an earlier binary is_high_purchase_market.

    show_dismiss_button=true  -> low predicted purchase potential, safe to
                                  offer the escape hatch
    show_dismiss_button=false -> high predicted potential OR model not yet
                                  warmed up — safe default, protect the
                                  possible conversion
    """
    sub_continent, market_tier = geo_from_ip.resolve_geo(cf_ip_country)
    features = {
        "onboarding_duration_sec": onboarding_duration_sec,
        "n_user_engagement_events": n_user_engagement_events,
        "total_engagement_ms": total_engagement_ms,
        "time_on_permission_sec": time_on_permission_sec,
        "ios_major_version": ios_major_version,
        "device_generation": device_generation,
        "is_pro_model": is_pro_model,
        "is_high_end_device": is_high_end_device,
        "market_tier": market_tier,
        "has_clicked_any_button": has_clicked_any_button,
        "att_status": att_status,
        "acq_media_source": acq_media_source,
        "sub_continent": sub_continent,
        "last_clicked_button": last_clicked_button,
        "permission_status": permission_status,
        "language": language,
    }
    assert set(features) == set(D0_DISMISS_FEATURE_COLS), \
        "feature dict must exactly match D0_DISMISS_FEATURE_COLS"

    # Cap the same outlier tail training does (feature_engineering.py) —
    # applied ONCE here so predict() and log_decision() see identical
    # (capped) values, keeping the offline re-learn loop train/serve-consistent.
    features = dismiss_model.apply_outlier_caps(features)

    show_dismiss_button, is_lost_score, will_pay_score = dismiss_model.predict(features)
    exp_grp = experiment_group(user_id)

    dismiss_model.log_decision(user_id, features, is_lost_score, will_pay_score,
                                show_dismiss_button, exp_grp)

    return {
        "show_dismiss_button": show_dismiss_button,
        "score": round(is_lost_score, 4),
        "will_pay_score": round(will_pay_score, 4) if will_pay_score is not None else None,
        "threshold_used": dismiss_model.threshold(),
        "willpay_filter_threshold": (
            dismiss_model.willpay_filter_threshold() if dismiss_model.is_willpay_loaded() else None
        ),
        "model_version": dismiss_model.model_version(),
        "model_label": dismiss_model.label(),
        "decision_source": "river_online" if dismiss_model.is_loaded() else "fallback_not_loaded",
        "experiment_group": exp_grp,
    }


@app.post("/v1/dismiss-model/reload")
def reload_dismiss_model(_key: str = Depends(verify_api_key)):
    """Force-reload both dismiss-button artifacts (is_lost primary +
    will_pay_7d filter) — called by the DAG's daily learner task right
    after it re-pickles either model. Reloading the filter is a no-op if
    that artifact hasn't been trained/deployed yet."""
    ok = dismiss_model.load()
    ok_willpay = dismiss_model.load_willpay()
    return {
        "reloaded": ok,
        "model_version": dismiss_model.model_version(),
        "threshold": dismiss_model.threshold(),
        "willpay_reloaded": ok_willpay,
        "willpay_model_version": dismiss_model.willpay_model_version() if dismiss_model.is_willpay_loaded() else None,
        "willpay_filter_threshold": dismiss_model.willpay_filter_threshold() if dismiss_model.is_willpay_loaded() else None,
    }


@app.post("/v1/cache/reload")
def reload_cache(
    date: Optional[str] = Query(None, description="YYYY-MM-DD — mặc định là yesterday (prediction_date của DAG)"),
    _key: str = Depends(verify_api_key),
):
    """
    Force cache reload từ ios_weather10_user_all_scores.

    Mặc định load yesterday vì DAG chạy với snapshot_date = yesterday và ghi
    prediction_date = yesterday. Truyền date để test/debug với ngày cụ thể.
    """
    global _cache, _cache_date
    target = datetime.date.fromisoformat(date) if date else _target_date()
    _cache = _load_cache(target.isoformat())
    _cache_date = target
    return {"reloaded": True, "date": target.isoformat(), "targets": len(_cache)}
