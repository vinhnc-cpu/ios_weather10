"""
Purchase prediction — confirmed schema (2026-07-07).
All names verified via DB queries before writing.
"""

import os

# ── Database ───────────────────────────────────────────────────────────────────
CH_HOST     = os.environ.get("CH_HOST", "localhost")
CH_PORT     = 9000
CH_USER     = os.environ.get("CH_USER", "default")
CH_PASSWORD = os.environ.get("CH_PASSWORD", "")
CH_DATABASE = "ios_weather10"

# ── Source ─────────────────────────────────────────────────────────────────────
SOURCE_TABLE    = "ios_weather10.ios_weather10_ga4_staging_flat"

# ── Label events (corrected 2026-08-04, REVISED 2026-09-07) ───────────────────
# total_sub_verifyOK_notrial1stpurchased fires for BOTH trial and no-trial
# (misleading name) — 2026-09-07: dropped entirely per explicit instruction
# after spot-checking real will_pay_7d=1 users and finding several where
# this event fired within days of an rc_trial_start (the AND-NOT-trial
# window check technically still excludes same-window overlaps, but the
# field is unreliable enough — real revenue events sometimes missing
# alongside it — that it's simpler and safer to never count it at all).
# rc_trial_start is trial-ONLY and must NOT be included in the purchase label.
# True purchase = `purchase` (GA4 revenue event only) AND NOT rc_trial_start
# True trial    = rc_trial_start
# Now identical in value to PURCHASE_ONLY_EVENTS below (purchase_real_7d's
# event list) — kept as separate constants since the two labels still differ
# in trial-window handling (label_will_pay_7d excludes same-window trial
# overlap; label_purchase_real does not), not because the underlying event
# list is expected to diverge again.
PURCHASE_EVENTS        = ["purchase"]
TRIAL_EVENTS           = ["rc_trial_start"]
PURCHASE_WINDOW        = 7          # predict purchase in next 7 days

# purchase_real_7d (2026-09-05): a 3rd, standalone D0 model — "real purchase"
# label using ONLY the `purchase` event, explicitly excluding
# total_sub_verifyOK_notrial1stpurchased (per user's instruction — despite
# its name, that event fires for BOTH trial and no-trial conversions, see
# comment above) and rc_trial_start (trial start is not itself paid revenue).
# Window swept 3/5/7/10/14/21 days on the real 2026-04-16..08-14 cohort:
# 3d/5d had too few positives to train (<0.03% base rate); 7-21d all
# trainable (AUC 0.69-0.77) but test-tail n_pos was only 18-22 across all
# windows, so the AUC spread between windows is mostly noise — kept 7d for
# consistency with PURCHASE_WINDOW/will_pay_7d rather than chasing an
# unreliable point-estimate winner. NOT wired into the dismiss-button
# decision (api/dismiss_model.py) — standalone/exploratory per user's choice.
PURCHASE_ONLY_EVENTS     = ["purchase"]
PURCHASE_REAL_WINDOW     = 7

# ── Cohort filter ──────────────────────────────────────────────────────────────
# Exclude already-premium users (target = potential converters)
# up_subscription_status confirmed values:
#   free/none (45,702 users), free/expired (1,786), premium/active (606), trial/active (353)
EXCLUDE_STATUS         = ["premium"]   # exclude up_subscription_status containing 'premium'

# ── Install event ──────────────────────────────────────────────────────────────
INSTALL_EVENT          = "first_open"
SESSION_EVENT          = "session_start"

# ── ep_iap_ev_where confirmed values + success rates ──────────────────────────
# (confirmed via SELECT ep_iap_ev_where, success_rate FROM iap_ev 2026-07-07)
IAP_WHERE_VALUES = {
    "introduction":                    2.2,   # most traffic, low CVR
    "open_app":                        0.5,
    "home_premiumBanner":              0.7,
    "30day_tab":                       0.2,
    "home_pro_icon":                   0.8,
    "home_favorite_aqi":               0.3,
    "home_30dayTrend":                 1.3,
    "home_favorite_moonphase":         0.5,
    "manageLocation_unlock_addLocation": 0.6,
    "radar_unlock_rainSnow":           1.1,
    "radar_unlock_wind":               0.0,
    "dailyDetail_chart_unlock_30dayTrend": 1.3,
    "topbar_crown":                   36.7,   # ← highest intent (36.7% success rate!)
    "hourlyDetail_pro_icon":           0.0,
}

HIGH_INTENT_WHERE = ["topbar_crown"]   # success rate > 10%
MED_INTENT_WHERE  = [                  # 1-10%
    "introduction", "home_30dayTrend", "radar_unlock_rainSnow",
    "dailyDetail_chart_unlock_30dayTrend",
]

# ── up_subscription_status confirmed values ───────────────────────────────────
SUBSCRIPTION_STATUS_VALUES = ["none", "expired", "active"]
# up_user_tier confirmed values: free, premium, trial
USER_TIER_VALUES = ["free", "premium", "trial"]

# ── ep_att_value confirmed values ─────────────────────────────────────────────
# authorized (23,700), denied (23,607), restricted (1,051), notDetermined (57)
ATT_VALUES = ["authorized", "denied", "restricted", "notDetermined"]

# ── ep_presented_offering_id confirmed values ─────────────────────────────────
# premium_offering (503 users), other variants < 25 users
MAIN_OFFERING = "premium_offering"

# ── Feature windows ────────────────────────────────────────────────────────────
FEATURE_WINDOW_DAYS  = 14    # primary window
FEATURE_WINDOW_LONG  = 30    # lifetime / long-term window
MIN_OBS_DAYS         = PURCHASE_WINDOW + FEATURE_WINDOW_DAYS  # 21d min since install

# ── Training split ─────────────────────────────────────────────────────────────
TEST_WINDOW_DAYS  = 14
VAL_WINDOW_DAYS   = 7

# ── Cohort filters ─────────────────────────────────────────────────────────────
MIN_OBS_DAYS_D0  = 0    # D0 model: install-day users (days_since_install = 0)
MIN_OBS_DAYS_D7  = 7    # D7+ model: users with at least 1 week of history
MIN_OBS_DAYS_D21 = 21   # D21+ model: users with 3 weeks of history
MIN_OBS_DAYS     = MIN_OBS_DAYS_D7    # legacy alias — default to d7

# ── Output tables ──────────────────────────────────────────────────────────────
MART_FEATURE_TABLE  = "ios_weather10.ios_weather10_user_purchase_features_v2"
MART_PREDICT_TABLE  = "ios_weather10.ios_weather10_user_purchase_prediction"
MART_SHAP_TABLE     = "ios_weather10.ios_weather10_user_purchase_shap"

# ── Risk tiers ─────────────────────────────────────────────────────────────────
RISK_TIERS = {
    "cold":      (0.00, 0.05),
    "warm":      (0.05, 0.15),
    "hot":       (0.15, 0.40),
    "very_hot":  (0.40, 1.00),
}

# ── Model artifacts ────────────────────────────────────────────────────────────
MODEL_FILE      = "models/lgbm_purchase_7d.pkl"   # legacy alias → d21
MODEL_FILE_ALL  = "models/lgbm_all.pkl"           # unified model (days_since_install >= 0)
MODEL_FILE_D0   = "models/lgbm_d0.pkl"            # new-install model (days_since_install = 0)
MODEL_FILE_D1_6     = "models/lgbm_d1_6.pkl"      # early returners (days_since_install 1-6, CVR peak)
MODEL_FILE_TRIAL_D0 = "models/lgbm_trial_d0.pkl" # D0 trial model (rc_trial_start, label inclusive D0)
MODEL_FILE_D7   = "models/lgbm_d7.pkl"            # main model (days_since_install >= 7)
MODEL_FILE_D21  = "models/lgbm_d21.pkl"           # legacy (days_since_install >= 21)
MODEL_VERSION   = "lgbm_purchase_7d_v1"
MODEL_VERSION_D0  = "lgbm_d0_v1"
MODEL_VERSION_D7  = "lgbm_d7_v1"
MODEL_VERSION_D21 = "lgbm_d21_v1"
PLOTS_DIR     = "plots"
MLFLOW_EXP    = "ios_weather10_purchase_prediction"

# ── D0 Dismiss-Button model (River, online) ───────────────────────────────────
# Decision moment: ob_done (onboarding_step ep_step_name='settings'
# ep_completed='1'), strictly before the paywall's first show. See
# features/feature_engineering.py's D0_DISMISS_FEATURE_COLS for the feature
# contract and training/build_d0_dismiss_dataset.py for how it's derived.
MODEL_FILE_DISMISS_D0    = "models/river_d0_dismiss.pkl"
MODEL_VERSION_DISMISS_D0 = "river_d0_dismiss_v1"
THRESH_DISMISS_D0        = 0.08   # placeholder — set for real from the backfill PR curve
                                   # (training/train_d0_dismiss_river_model.py). show_dismiss_button
                                   # = score < THRESH_DISMISS_D0 (inverted vs. THRESH_VIRGIN/THRESH_LAPSED).

# Added 2026-09-04: SECOND model, will_pay_7d, used as a purchase-intent
# FILTER on top of the is_lost primary decision above — NOT a standalone
# decision. Rationale: is_lost alone can't distinguish "will leave AND never
# planned to pay" (safe to show the escape hatch, costs nothing) from "will
# leave BUT was actually going to pay if pressured further" (showing the
# button here sacrifices a real sale for no retention benefit, since they'd
# have stayed anyway under the hard paywall). Combined rule (api/dismiss_model.py):
#   show_dismiss_button = is_lost_score >= THRESH_DISMISS_D0
#                         AND will_pay_score < THRESH_DISMISS_WILLPAY_FILTER
# will_pay_7d is a weak model standalone (PR-AUC 0.0104 at 0.73% base rate,
# verified 2026-09-04) — NOT reliable enough to gate on its own, but usable
# as a tail-percentile exclusion filter (only the clearest highest-intent
# users get excluded from the button).
MODEL_FILE_DISMISS_WILLPAY    = "models/river_d0_dismiss_willpay.pkl"
MODEL_VERSION_DISMISS_WILLPAY = "river_d0_dismiss_willpay_v1"
THRESH_DISMISS_WILLPAY_FILTER = 0.5   # placeholder — set for real from the backfill percentile

# Added 2026-09-05: THIRD model, purchase_real_7d — standalone, NOT wired
# into the dismiss-button decision. Predicts actual paid `purchase` events
# only (see PURCHASE_ONLY_EVENTS above). Same feature set/pipeline as
# is_lost/will_pay_7d, same percentile-tail threshold style as will_pay_7d
# (PR-AUC is similarly low despite decent AUC — event is very rare).
MODEL_FILE_DISMISS_PURCHASE_REAL    = "models/river_d0_purchase_real.pkl"
MODEL_VERSION_DISMISS_PURCHASE_REAL = "river_d0_purchase_real_v1"

DISMISS_DECISIONS_LOG_TABLE = "ios_weather10.ios_weather10_dismiss_button_decisions_log"
DISMISS_LABEL_DELAY_DAYS    = PURCHASE_WINDOW + 1   # 8 — will_pay_7d label delay

# is_lost ("potential buyer at risk of loss") — the TRUE label is UNBOUNDED
# ("does the user ever reach SummaryVC" — see features/labeling.py
# label_is_lost, window_days=None used for backfill training). This
# constant is a PRACTICAL cutoff for the live delayed-label feedback loop
# only (dag_ios_weather10_purchase_daily.py's learn_dismiss_button_model
# task must eventually give up waiting and learn_one() with whatever it
# knows) — it is not a redefinition of "lost." Verified 2026-09-03 on real
# D0 cohort with 110+ days of headroom (n=20,974): of users who
# EVENTUALLY reach SummaryVC, 91.3% do so within 30d, but 90d is needed to
# capture 99.2% (only 0.8% pass later than that) — 30d (an earlier
# version's choice, verified against a faster-resolving signal —
# any-return via session_start — not SummaryVC specifically) materially
# undercounted eventual passers as "lost." All-time (unbounded) SummaryVC
# reach for the D0 cohort is ~50.2%, matching the original Onboarding
# funnel report's "Dùng được app" figure.
CHURN_WINDOW_DAYS           = 90
DISMISS_LOST_LABEL_DELAY_DAYS = CHURN_WINDOW_DAYS + 1   # 31 — is_lost label delay
