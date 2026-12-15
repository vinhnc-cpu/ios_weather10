"""
Confirmed schema from DB exploration 2026-07-07.
All names verified via DESCRIBE + SELECT DISTINCT queries before writing.
"""

import os

# ── Database connection ────────────────────────────────────────────────────────
CH_HOST     = os.environ.get("CH_HOST", "localhost")
CH_PORT     = 9000
CH_USER     = os.environ.get("CH_USER", "default")
CH_PASSWORD = os.environ.get("CH_PASSWORD", "")
CH_DATABASE = "ios_weather10"

# ── Source tables (confirmed via SHOW TABLES + row counts) ─────────────────────
SOURCE_TABLE      = "ios_weather10.ios_weather10_ga4_staging_flat"   # 15.31M rows
USER_DEVICE_GEO   = "ios_weather10.ios_weather10_user_device_geo"    # 400.9K rows

# ── Key events (confirmed via 1B query — event_name SELECT DISTINCT) ───────────
INSTALL_EVENT = "first_open"       # 26,706/26,718 events on install day → definitive
SESSION_EVENT = "session_start"    # 605K events, 76K users last 60d

# Event → feature mapping (source_event, coverage_pct_last_30d)
CONFIRMED_EVENTS = {
    "session_start":                   97.80,   # sessions in window
    "open_app_from_ev":                97.34,   # how user opened app (location column)
    "time_open_app_ev":                91.96,   # time spent since open
    "att_status":                      91.12,   # ATT permission status
    "load_ad_ev":                      75.99,   # ad load attempts
    "screen_view_ev":                  74.88,   # screen views (has ep_screen_name)
    "app_exit":                        63.62,   # app exit events
    "app_update":                      61.44,   # app version updates
    "click_btn_ev":                    44.46,   # button clicks (detailed)
    "os_update":                       29.29,   # OS version updates
    "first_open":                      23.52,   # install signal
    "onboarding_step":                 23.06,   # onboarding funnel (higher in churners)
    "iap_ev":                          21.12,   # IAP attempt (result 0=fail, 1=success)
    "total_sub_no_trial_btn_click":    18.36,   # paywall click (no trial)
    "weekly_sub_no_trial_btn_click":   17.96,   # paywall click weekly
    "paid_ad_impression":              15.55,   # paid ad shown
    "show_ad_ev":                      14.91,   # ad shown (skip — captured by load_ad_ev)
    "total_sub_trial_btn_click":       10.94,   # paywall click (trial)
    "show_rate_dialog_ev":             10.92,   # rate app dialog shown
    "weekly_sub7days_trial_btn_click": 10.44,   # paywall click weekly trial
    "user_open_app_in_day_n":           6.03,   # nth open on install day
}

EXCLUDED_EVENTS = {
    "screen_open_ev":     "coverage 2.59% < 5%",
    "purchase":           "coverage 1.14% < 5%",
    "buy_sub_from_dialog":"coverage 0.62% < 5%",
    "change_lang_ev":     "coverage 0.01% < 5%",
    "show_ad_ev":         "redundant with load_ad_ev, lower coverage",
}

# ── open_app_from_ev_location confirmed values ─────────────────────────────────
# Confirmed: SELECT DISTINCT open_app_from_ev_location FROM source WHERE event_name='open_app_from_ev'
OPEN_APP_LOCATIONS = ["app_icon", "noti_ongoing", "noti_tomorrow", "noti_daily", "widget", "other"]

# ── ep_screen_name confirmed values (from screen_view_ev) ──────────────────────
# Top screens (coverage > 1%): SummaryVC, weather_condition, HourlyVC, DailyVC,
# UVIndexVC, MoonPhaseVC, AqiVC, HourlyTempVC, IntroduceMainVC, PermissionVC,
# unit_settings, subs
CORE_SCREENS = [
    "SummaryVC", "weather_condition", "HourlyVC", "DailyVC",
    "UVIndexVC", "MoonPhaseVC", "AqiVC", "HourlyTempVC",
    "HourlyVC2", "IntroduceMainVC", "PermissionVC", "unit_settings", "subs",
]

# ── Inactive threshold ─────────────────────────────────────────────────────────
# Chosen from gap distribution: only 2.19% of all inter-session gaps reach 7+ days.
# Weather app = daily-use product. 7 days without opening = strong churn signal.
INACTIVE_THRESHOLD = 7   # days

# ── Feature windows ────────────────────────────────────────────────────────────
FEATURE_WINDOW_DAYS   = 14   # days before D0 used to compute features
FEATURE_WINDOW_LONG   = 30   # longer window for trend comparison

# ── Training split ─────────────────────────────────────────────────────────────
# Walk-forward: train on earlier snapshots, test on most recent
TEST_WINDOW_DAYS      = 14   # last 14 days of snapshots = test set
VAL_WINDOW_DAYS       = 7    # last 7 days of train = val for early stopping
MIN_OBS_DAYS          = INACTIVE_THRESHOLD + FEATURE_WINDOW_DAYS  # 21d min since install

# ── Model output tables ────────────────────────────────────────────────────────
MART_FEATURE_TABLE   = "ios_weather10.ios_weather10_user_inactive_features"
MART_TRAINING_TABLE  = "ios_weather10.ios_weather10_inactive_training_dataset"
MART_PREDICT_TABLE   = "ios_weather10.ios_weather10_user_inactive_prediction"
MART_SHAP_TABLE      = "ios_weather10.ios_weather10_user_inactive_shap"

# ── Risk tiers (based on inactive_score) ──────────────────────────────────────
# Calibrated for verified-install model (base rate ~49% inactive at day 7).
RISK_TIERS = {
    "safe":     (0.00, 0.20),   # very likely to return
    "watch":    (0.20, 0.40),   # below-average churn risk
    "at_risk":  (0.40, 0.60),   # around average — monitor
    "critical": (0.60, 1.00),   # high churn risk — intervene
}

# ── Model artifacts ────────────────────────────────────────────────────────────
MODEL_DIR   = "models"
PLOTS_DIR   = "plots"
MODEL_FILE  = "models/lgbm_inactive_7d.pkl"
MLFLOW_EXP  = "ios_weather10_inactive_prediction"
