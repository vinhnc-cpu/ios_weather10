"""
D0 dismiss-button River models — load/predict/reload + decision-log insert.

TWO separate models, TWO separate roles (2026-09-04 redesign — see
training/train_d0_dismiss_river_model.py's module docstring for the full
rationale):
  - is_lost (PRIMARY): churn-risk model. show_dismiss_button CANDIDATE when
    score >= threshold.
  - will_pay_7d (FILTER): purchase-intent model. SUPPRESSES the button for
    the clearest highest-intent tail, even if is_lost said "candidate" —
    protects against sacrificing a real sale to a user who'd have stayed
    and paid anyway under the hard paywall.
Combined rule: show_dismiss_button = is_lost_candidate AND NOT willpay_excluded.
If the willpay filter artifact hasn't been trained/deployed yet, it degrades
gracefully to is_lost-only behavior (no suppression) — this is an ADD-ON,
not a hard dependency.

Kept separate from api/main.py (mirrors how prediction/predict_all.py and
prediction/export_paywall_targets.py are separate importable modules) so the
River pipeline/inference logic is independently testable without booting
FastAPI, and so main.py stays a thin router.

The live API process only ever calls predict() (-> predict_proba_one) on
either model. It NEVER calls learn_one() — that only happens in the offline
daily learner task (dag_ios_weather10_purchase_daily.py's
learn_dismiss_button_model), which re-pickles the model files this module
reloads. See the plan doc for why: a single offline writer avoids
multi-worker divergence if the API process ever scales beyond 1 worker.
"""
import datetime
import logging
import os
import threading

import joblib
from clickhouse_driver import Client

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import (
    CH_HOST, CH_PORT, CH_USER, CH_PASSWORD,
    MODEL_FILE_DISMISS_D0, MODEL_VERSION_DISMISS_D0, THRESH_DISMISS_D0,
    MODEL_FILE_DISMISS_WILLPAY, MODEL_VERSION_DISMISS_WILLPAY, THRESH_DISMISS_WILLPAY_FILTER,
    DISMISS_DECISIONS_LOG_TABLE,
)
from features.feature_engineering import (
    D0_DISMISS_FEATURE_COLS, cap_outlier_seconds,
    ONBOARDING_DURATION_CAP_SEC, TIME_ON_PERMISSION_CAP_SEC, TIME_ON_PERMISSION_SENTINEL,
)

log = logging.getLogger(__name__)

_lock = threading.Lock()
_state = {
    "model": None,
    "threshold": THRESH_DISMISS_D0,
    "model_version": MODEL_VERSION_DISMISS_D0,
    "label": "is_lost",
    # Which side of the threshold means "show the button" — read from the
    # artifact, never hardcoded here, so retraining on a different label
    # (will_pay_7d vs is_lost — see training/train_d0_dismiss_river_model.py)
    # can't silently desync serving logic from what was actually trained.
    "show_if_score_gte_threshold": True,
    "mtime": None,
}

# Second model — purchase-intent filter. Absent by default (None model) so
# a deploy without this artifact degrades to is_lost-only, not a crash.
_willpay_lock = threading.Lock()
_willpay_state = {
    "model": None,
    "filter_threshold": THRESH_DISMISS_WILLPAY_FILTER,
    "model_version": MODEL_VERSION_DISMISS_WILLPAY,
    "mtime": None,
}


def _ch_client() -> Client:
    return Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)


def load() -> bool:
    """Load (or reload) the pickled is_lost (primary) River artifact.
    Returns True on success. Safe to call at startup even if the artifact
    doesn't exist yet (first deploy, before the cold-start backfill has
    run) — falls back to show_dismiss_button=False for every request until
    an artifact appears."""
    if not os.path.exists(MODEL_FILE_DISMISS_D0):
        log.warning(f"Dismiss model artifact not found at {MODEL_FILE_DISMISS_D0} — "
                     f"serving safe default (show_dismiss_button=False) until it exists.")
        return False
    try:
        artifact = joblib.load(MODEL_FILE_DISMISS_D0)
        with _lock:
            _state["model"] = artifact["model"]
            _state["threshold"] = float(artifact.get("threshold", THRESH_DISMISS_D0))
            _state["model_version"] = artifact.get("model_version", MODEL_VERSION_DISMISS_D0)
            _state["label"] = artifact.get("label", "is_lost")
            _state["show_if_score_gte_threshold"] = bool(
                artifact.get("show_if_score_gte_threshold", True)
            )
            _state["mtime"] = os.path.getmtime(MODEL_FILE_DISMISS_D0)
        log.info(f"Dismiss model loaded — version={_state['model_version']} "
                 f"label={_state['label']} threshold={_state['threshold']:.4f} "
                 f"show_if_score_gte_threshold={_state['show_if_score_gte_threshold']}")
        return True
    except Exception as e:
        log.error(f"Failed to load dismiss model artifact: {e}")
        return False


def load_willpay() -> bool:
    """Load (or reload) the will_pay_7d FILTER artifact. Returns True on
    success. Missing file is NOT an error — the filter is an optional
    add-on on top of the is_lost primary decision (see module docstring);
    absent model just means no suppression is applied."""
    if not os.path.exists(MODEL_FILE_DISMISS_WILLPAY):
        log.info(f"will_pay_7d filter artifact not found at {MODEL_FILE_DISMISS_WILLPAY} — "
                 f"running is_lost-only (no purchase-intent suppression) until it exists.")
        return False
    try:
        artifact = joblib.load(MODEL_FILE_DISMISS_WILLPAY)
        with _willpay_lock:
            _willpay_state["model"] = artifact["model"]
            _willpay_state["filter_threshold"] = float(
                artifact.get("filter_threshold", THRESH_DISMISS_WILLPAY_FILTER)
            )
            _willpay_state["model_version"] = artifact.get("model_version", MODEL_VERSION_DISMISS_WILLPAY)
            _willpay_state["mtime"] = os.path.getmtime(MODEL_FILE_DISMISS_WILLPAY)
        log.info(f"will_pay_7d filter model loaded — version={_willpay_state['model_version']} "
                 f"filter_threshold={_willpay_state['filter_threshold']:.4f}")
        return True
    except Exception as e:
        log.error(f"Failed to load will_pay_7d filter artifact: {e}")
        return False


def reload_if_stale() -> bool:
    """Background-poll fallback: reload either artifact if its mtime
    changed since last load (resilience if the DAG's explicit reload HTTP
    call fails). Returns True if anything was reloaded."""
    reloaded = False
    if os.path.exists(MODEL_FILE_DISMISS_D0):
        current_mtime = os.path.getmtime(MODEL_FILE_DISMISS_D0)
        if _state["mtime"] is None or current_mtime != _state["mtime"]:
            reloaded = load() or reloaded
    if os.path.exists(MODEL_FILE_DISMISS_WILLPAY):
        current_mtime = os.path.getmtime(MODEL_FILE_DISMISS_WILLPAY)
        if _willpay_state["mtime"] is None or current_mtime != _willpay_state["mtime"]:
            reloaded = load_willpay() or reloaded
    return reloaded


def is_loaded() -> bool:
    return _state["model"] is not None


def is_willpay_loaded() -> bool:
    return _willpay_state["model"] is not None


def apply_outlier_caps(features: dict) -> dict:
    """Cap the same 2 numeric columns' extreme tail the same way
    training/build_d0_dismiss_dataset.py does (see feature_engineering.py's
    ONBOARDING_DURATION_CAP_SEC/TIME_ON_PERMISSION_CAP_SEC comment for the
    benchmark) — client-reported raw values can carry the same rare extreme
    durations the training data had. Callers must use the RETURNED dict for
    both predict() and log_decision() so the score computed and the value
    logged (and later re-learned from) always match what was trained on."""
    capped = dict(features)
    if "onboarding_duration_sec" in capped:
        capped["onboarding_duration_sec"] = cap_outlier_seconds(
            capped["onboarding_duration_sec"], ONBOARDING_DURATION_CAP_SEC
        )
    if "time_on_permission_sec" in capped:
        capped["time_on_permission_sec"] = cap_outlier_seconds(
            capped["time_on_permission_sec"], TIME_ON_PERMISSION_CAP_SEC,
            sentinel=TIME_ON_PERMISSION_SENTINEL,
        )
    return capped


def predict(features: dict) -> tuple:
    """
    features: dict with exactly the keys in D0_DISMISS_FEATURE_COLS (client-
    reported — see PaywallDecisionService.swift's fetchDismissButtonDecision).

    Returns (show_dismiss_button: bool, is_lost_score: float,
    will_pay_score: float | None). will_pay_score is None if the filter
    model isn't loaded (degrades to is_lost-only, no suppression).

    If the primary model isn't loaded, returns the safe default
    (False, 0.0, None) — matches the iOS client's own fail-safe default, so
    an un-warmed server behaves the same as a client that couldn't reach
    the server at all.
    """
    model = _state["model"]
    if model is None:
        return False, 0.0, None

    x = {col: features[col] for col in D0_DISMISS_FEATURE_COLS}
    proba = model.predict_proba_one(x)
    is_lost_score = float(proba.get(True, 0.0))
    if _state["show_if_score_gte_threshold"]:
        # is_lost model: high score = high risk of loss -> show the escape hatch.
        is_lost_candidate = is_lost_score >= _state["threshold"]
    else:
        # will_pay_7d-as-primary (legacy path, not the current deployment):
        # high score = likely payer -> hide the escape hatch.
        is_lost_candidate = is_lost_score < _state["threshold"]

    willpay_model = _willpay_state["model"]
    will_pay_score = None
    show_dismiss_button = is_lost_candidate
    if willpay_model is not None and is_lost_candidate:
        # Only bother scoring the filter when it could actually change the
        # outcome (candidate already True) — saves a predict call otherwise.
        will_pay_score = float(willpay_model.predict_proba_one(x).get(True, 0.0))
        willpay_excluded = will_pay_score >= _willpay_state["filter_threshold"]
        show_dismiss_button = is_lost_candidate and not willpay_excluded

    return show_dismiss_button, is_lost_score, will_pay_score


def model_version() -> str:
    return _state["model_version"]


def willpay_model_version() -> str:
    return _willpay_state["model_version"]


def threshold() -> float:
    return _state["threshold"]


def willpay_filter_threshold() -> float:
    return _willpay_state["filter_threshold"]


def label() -> str:
    return _state["label"]


def log_decision(user_id: str, features: dict, is_lost_score: float,
                  will_pay_score, show_dismiss_button: bool, experiment_group: str) -> None:
    """Insert one row into DISMISS_DECISIONS_LOG_TABLE. Best-effort — a
    logging failure must never break the decision response itself.
    will_pay_score may be None (filter not loaded / not evaluated because
    is_lost already said no) — logged as ClickHouse NULL."""
    try:
        now = datetime.datetime.now()
        row = {
            "decision_date": now.date(),
            "decision_ts": now,
            "user_pseudo_id": user_id,
            **{col: features[col] for col in D0_DISMISS_FEATURE_COLS},
            "score": is_lost_score,
            "will_pay_score": will_pay_score,
            "show_dismiss_button": int(show_dismiss_button),
            "threshold_used": _state["threshold"],
            "model_version": _state["model_version"],
            "experiment_group": experiment_group,
        }
        client = _ch_client()
        client.execute(
            f"INSERT INTO {DISMISS_DECISIONS_LOG_TABLE} "
            f"({', '.join(row.keys())}) VALUES",
            [row],
        )
    except Exception as e:
        log.error(f"Failed to log dismiss-button decision for {user_id}: {e}")
