"""
Derived features for purchase prediction.
Input:  DataFrame from feature mart.
Output: same DataFrame with additional columns (no DB reads).
"""
import numpy as np
import pandas as pd


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ── Lifecycle ──────────────────────────────────────────────────────────────
    df["log_days_since_install"] = np.log1p(df["days_since_install"])

    # ── Session trend ─────────────────────────────────────────────────────────
    df["sessions_7d_14d_ratio"] = df["sessions_7d"] / df["sessions_14d"].clip(lower=1)

    # ── Paywall engagement ────────────────────────────────────────────────────
    # sub2_views_* = SubscribeOpVC2 views (real paywall), not subs mgmt screen
    df["paywall_per_session"]        = df["sub2_views_14d"] / df["sessions_14d"].clip(lower=1)
    df["paywall_views_7d_14d_ratio"] = df["sub2_views_7d"]  / df["sub2_views_14d"].clip(lower=1)
    df["paywall_views_per_day"]      = df["sub2_views_lifetime"] / df["days_since_install"].clip(lower=1)

    # How quickly user hit paywall (sub2_first_view_dsi: -1=never, 0=install day)
    df["paywall_first_view_speed"] = np.where(
        df["sub2_first_view_dsi"] >= 0,
        1.0 / (df["sub2_first_view_dsi"] + 1),
        0.0,
    )

    # ── Pro feature affinity ──────────────────────────────────────────────────
    # Pro content views per session — how much user wants premium content
    df["pro_views_per_session"] = df["pro_feature_views_14d"] / df["sessions_14d"].clip(lower=1)

    # Pro acceleration: recent vs 14d (increasing urgency)
    df["pro_feature_7d_14d_ratio"] = df["pro_feature_views_7d"] / df["pro_feature_views_14d"].clip(lower=1)

    # ── Subscription button behavior ──────────────────────────────────────────
    # Sub button clicks per session — active subscription interest
    df["sub_btn_per_session"] = df["all_sub_btn_14d"] / df["sessions_14d"].clip(lower=1)

    # Trial preference: user prefers trial offer vs direct purchase
    df["trial_preference"] = np.where(
        df["all_sub_btn_14d"] > 0,
        df["trial_sub_btn_14d"] / df["all_sub_btn_14d"],
        0.0,
    )

    # Yearly preference: willing to commit long-term (higher LTV signal)
    df["yearly_preference"] = np.where(
        df["all_sub_btn_14d"] > 0,
        df["yearly_sub_btn_14d"] / df["all_sub_btn_14d"],
        0.0,
    )

    # ── IAP funnel quality ────────────────────────────────────────────────────
    # High-intent IAP rate: topbar_crown attempts / total attempts
    # topbar_crown has 36.7% success rate — confirmed from DB
    df["high_intent_iap_rate"] = np.where(
        df["iap_total_attempts_14d"] > 0,
        df["iap_from_topbar_crown_14d"] / df["iap_total_attempts_14d"],
        0.0,
    )

    # Has any high-intent trigger (binary flag)
    df["has_high_intent_trigger"] = (
        (df["iap_from_topbar_crown_14d"] > 0) | (df["topbar_crown_btn_14d"] > 0)
    ).astype("int8")

    # Feature unlock attempts (user bumped into paywall from locked content)
    df["feature_unlock_attempts"] = df["iap_from_feature_unlock_14d"] + df["pro_unlock_btn_14d"]

    # ── Composite funnel depth score ──────────────────────────────────────────
    # Weighted score: higher-intent actions weighted more
    # topbar_crown×10 > paywall_buy_btn×5 > iap_attempts×3 > paywall_views×1 > sub_events×1
    df["paywall_funnel_depth"] = (
        df["iap_from_topbar_crown_14d"] * 10
        + df["topbar_crown_btn_14d"] * 8
        + df["paywall_buy_btn_14d"] * 5
        + df["dialog_buy_total_14d"] * 5
        + df["iap_total_attempts_14d"] * 3
        + df["all_sub_btn_14d"] * 2
        + df["sub2_views_14d"] * 1
    )

    # IAP failure rate — trying but failing = strong intent signal
    df["iap_failure_rate"] = np.where(
        df["iap_total_attempts_14d"] > 0,
        df["iap_failed_14d"] / df["iap_total_attempts_14d"],
        0.0,
    )

    # ── Screen time ratios ────────────────────────────────────────────────────
    _tt = df["total_screen_time_14d"]  if "total_screen_time_14d"  in df.columns else pd.Series(0, index=df.index)
    _dt = df["detail_screen_time_14d"] if "detail_screen_time_14d" in df.columns else pd.Series(0, index=df.index)
    # ratio of time on detail/pro screens vs total — high = user explores deeper content
    df["detail_screen_time_ratio"] = _dt / _tt.clip(lower=1)
    # avg_session_sec_14d from ep_duration_sec used directly as session depth

    # ── Ad exposure (show_ad_ev = ad actually shown, replaces load_ad_14d proxy) ─
    _sv = df["screen_views_14d"] if "screen_views_14d" in df.columns else 0
    df["screens_per_session"]   = _sv / df["sessions_14d"].clip(lower=1)
    _sa = df["show_ad_14d"] if "show_ad_14d" in df.columns else df["paid_ad_14d"]
    df["ad_exposure_intensity"] = _sa / df["sessions_14d"].clip(lower=1)

    # User who sees many ads but still hasn't paid = un-converted engaged user
    df["high_exposure_nonbuyer"] = (
        (_sa >= 10) & (df["iap_total_attempts_14d"] == 0)
    ).astype("int8")


    # ── Rate dialog sentiment ─────────────────────────────────────────────────
    total_rate = df["rate_yes_14d"] + df["rate_no_14d"]
    df["rate_sentiment"] = np.where(
        total_rate > 0,
        df["rate_yes_14d"] / total_rate,
        0.0,
    )

    # ── Notification engagement ───────────────────────────────────────────────
    df["noti_open_rate"] = df["open_noti_14d"] / df["open_total_14d"].clip(lower=1)

    # ── Re-purchase candidate score ───────────────────────────────────────────
    # Expired subscribers who are active = highest re-purchase probability
    df["repurchase_candidate"] = (
        df["is_expired_subscriber"]
        | df["has_rc_cancellation"]
        | df["has_rc_expiration"]
        | df["has_purchased_before"]
    ).astype("int8")

    # ── Geo & device ──────────────────────────────────────────────────────────
    df["ios_major_version"]       = df["os_version"].apply(_ios_major_version)
    df["device_generation"]       = df["device_model"].apply(_device_generation)
    df["is_pro_model"]            = df["device_model"].isin(_PRO_MODEL_IDENTIFIERS).astype("int8")
    df["is_high_end_device"]      = (df["device_generation"] >= 14).astype("int8")
    # Purchase propensity by market — confirmed high-income countries
    df["is_high_purchase_market"] = df["country"].isin(_HIGH_PURCHASE_MARKETS).astype("int8")
    df["is_western_market"]       = df["continent"].isin(
        {"Americas", "Europe", "Oceania"}).astype("int8")
    df["is_english_language"]     = df["language"].str.startswith(
        "en", na=False).astype("int8")

    return df



# ── Geo helpers ────────────────────────────────────────────────────────────────

_HIGH_PURCHASE_MARKETS = {
    "United States", "United Kingdom", "Germany", "France", "Japan",
    "Canada", "Australia", "South Korea", "Singapore", "Norway", "Sweden",
    "Denmark", "Netherlands", "Switzerland", "Austria", "Belgium",
    "New Zealand", "Ireland", "Finland", "Italy", "Spain",
}

# ── market_tier (2026-09-04): 3-tier income classification for the D0
# dismiss-button pipeline (training/build_d0_dismiss_dataset.py), replacing
# the binary is_high_purchase_market above there — supplied directly by the
# user (not derived/verified against purchase data), 115 countries total,
# everything else falls to "unknown". Keyed by GA4's full country name
# (geo.country) here, matching api/geo_from_ip.py's ISO-code version used
# for LIVE serving (same 3 lists, different key — country name here since
# that's what ga4_raw.geo.country gives during training).
_MARKET_TIER_HIGH_COUNTRIES = {
    "United States", "Canada", "United Kingdom", "Ireland", "Germany",
    "France", "Netherlands", "Belgium", "Luxembourg", "Austria",
    "Switzerland", "Denmark", "Sweden", "Norway", "Finland", "Iceland",
    "Italy", "Spain", "Portugal", "Greece", "Estonia", "Latvia",
    "Lithuania", "Slovenia", "Slovakia", "Cyprus", "Malta", "Australia",
    "New Zealand", "Japan", "South Korea", "Singapore", "Hong Kong",
    "Taiwan", "Macau", "Israel", "United Arab Emirates", "Saudi Arabia",
    "Qatar", "Kuwait", "Bahrain", "Oman",
}
_MARKET_TIER_MEDIUM_COUNTRIES = {
    "Brazil", "Mexico", "Argentina", "Chile", "Colombia", "Peru", "Uruguay",
    "Costa Rica", "Panama", "Dominican Republic", "Ecuador", "China",
    "Malaysia", "Thailand", "Türkiye", "Turkey", "Russia", "Belarus",
    "Kazakhstan", "Poland", "Czechia", "Czech Republic", "Hungary",
    "Romania", "Bulgaria", "Croatia", "Serbia", "Montenegro",
    "North Macedonia", "Bosnia & Herzegovina", "Bosnia and Herzegovina",
    "Albania", "South Africa", "Mauritius",
}
_MARKET_TIER_LOW_COUNTRIES = {
    "Vietnam", "India", "Indonesia", "Philippines", "Cambodia", "Laos",
    "Myanmar (Burma)", "Myanmar", "Pakistan", "Bangladesh", "Sri Lanka",
    "Nepal", "Bhutan", "Maldives", "Egypt", "Morocco", "Tunisia", "Algeria",
    "Jordan", "Iraq", "Lebanon", "Ukraine", "Moldova", "Georgia", "Armenia",
    "Azerbaijan", "Uzbekistan", "Kyrgyzstan", "Tajikistan", "Turkmenistan",
    "Mongolia", "Bolivia", "Paraguay", "Guatemala", "Honduras",
    "El Salvador", "Nicaragua", "Venezuela", "Nigeria", "Kenya", "Ghana",
    "Tanzania", "Uganda",
}


def _market_tier_from_country(country: str) -> str:
    if country in _MARKET_TIER_HIGH_COUNTRIES:
        return "high"
    if country in _MARKET_TIER_MEDIUM_COUNTRIES:
        return "medium"
    if country in _MARKET_TIER_LOW_COUNTRIES:
        return "low"
    return "unknown"

# Public Apple hardware-identifier -> marketing-name mapping, Pro/Pro Max/
# Plus/Max variants only (base and mini models excluded, matching the old
# "Pro|Plus|Max" string-match intent). NOT exhaustive — covers the
# identifiers actually observed in ios_weather10_ga4_raw.device.
# mobile_os_hardware_model (verified 2026-09-03); an unrecognized identifier
# defaults to is_pro_model=0 rather than guessing.
_PRO_MODEL_IDENTIFIERS = {
    "iPhone11,4", "iPhone11,6",               # XS Max
    "iPhone12,3", "iPhone12,5",               # 11 Pro / 11 Pro Max
    "iPhone13,3", "iPhone13,4",               # 12 Pro / 12 Pro Max
    "iPhone14,2", "iPhone14,3",               # 13 Pro / 13 Pro Max
    "iPhone14,8", "iPhone15,2", "iPhone15,3", # 14 Plus / 14 Pro / 14 Pro Max
    "iPhone15,5", "iPhone16,1", "iPhone16,2", # 15 Plus / 15 Pro / 15 Pro Max
    "iPhone17,1", "iPhone17,2", "iPhone17,4", # 16 Pro / 16 Pro Max / 16 Plus
}


def _ios_major_version(s: str) -> int:
    try:
        return int(str(s).replace("iOS ", "").split(".")[0])
    except Exception:
        return 0


def _device_generation(s: str) -> int:
    """s is Apple's internal identifier 'iPhone<major>,<minor>' (e.g.
    'iPhone12,1'), NOT the 'iPhone 12' marketing name with a space that the
    previous regex expected — verified 2026-09-03 against real
    mobile_os_hardware_model values, where the old regex matched zero rows
    (device_generation was silently constant 0 for every user). <major>
    increases monotonically with device recency, so it doubles as a
    recency proxy rather than the literal marketing generation number."""
    import re
    m = re.search(r"iPhone(\d+),", str(s) if s else "")
    return int(m.group(1)) if m else 0


# ── Feature column lists ───────────────────────────────────────────────────────

BASE_FEATURE_COLS = [
    # lifecycle
    "days_since_install",
    "days_since_last_session",  # 2026-08-06: gap kể từ session gần nhất — bắt tín hiệu dormant/reactivation
    "is_expired_subscriber",
    "is_trial_active",
    "att_authorized",
    "has_purchased_before",
    "has_trialed_before",
    "has_rc_cancellation",
    "has_rc_expiration",
    "has_rc_trial_start",
    # engagement
    "sessions_14d",
    "sessions_7d",
    "active_days_14d",
    "open_total_14d",
    "open_noti_14d",
    "screen_views_14d",
    # pro content views
    "pro_feature_views_14d",
    "pro_feature_views_7d",
    "daily_30day_views_14d",
    "radar_views_14d",
    # paywall exposure (sub2 = SubscribeOpVC2 = real paywall screen)
    "sub2_views_d0",
    "sub2_views_7d",
    "sub2_views_14d",
    "sub2_views_lifetime",
    "sub2_first_view_dsi",
    "dlg_shows_since_install",
    # iap by trigger location
    "iap_from_topbar_crown_14d",   # 36.7% success rate — strongest signal
    "iap_from_introduction_14d",
    "iap_from_home_premium_14d",
    "iap_from_radar_14d",
    "iap_from_feature_unlock_14d",
    "iap_total_attempts_14d",
    "iap_failed_14d",
    "iap_trial_attempts_14d",
    # sub button events
    "all_sub_btn_14d",
    "trial_sub_btn_14d",
    "notrial_sub_btn_14d",
    "yearly_sub_btn_14d",
    "weekly_sub_notrial_btn_14d",
    "weekly_sub_trial_btn_14d",
    # click_btn_ev paywall
    "paywall_buy_btn_14d",
    "paywall_trial_btn_14d",
    "paywall_restore_btn_14d",
    "topbar_crown_btn_14d",        # crown icon click — high intent
    "pro_unlock_btn_14d",
    # dialog
    "dialog_buy_topbar_14d",
    "dialog_buy_total_14d",
    # offering
    "saw_main_offering_14d",
    "saw_trial_offering_14d",
    # ads
    "paid_ad_14d",
    "show_ad_14d",
    # app exit
    "app_exit_14d",
    # screen time (seconds, from ep_duration on screen_view_ev)
    # confirmed screens 2026-08-04: SummaryVC/HourlyVC/DailyVC/UVIndexVC/MoonPhaseVC/AqiVC = core
    "total_screen_time_14d",
    "core_screen_time_14d",
    "detail_screen_time_14d",
    "radar_screen_time_14d",
    # session duration (seconds, from ep_duration_sec on session_start)
    "avg_session_sec_14d",
    "max_session_sec_14d",
    # sentiment
    "rate_yes_14d",
    "rate_no_14d",
    "rate_dialog_shown_14d",
    # per-screen view counts — màn hình cụ thể bị lock
    "screen_hourly_pro_14d",   # hourlyDetail_pro_icon: user cố xem hourly bị lock
    "screen_daily_crown_14d",  # dailyDetail_crown: user cố xem daily bị lock
    "screen_settings_14d",     # settings visits: power user signal
    # per-screen time (seconds) — thời gian nhìn màn hình bị block
    "hourly_pro_time_14d",
    "daily_crown_time_14d",
    # button clicks — yearly vs weekly intent
    "btn_yearly_trial_14d",
    "btn_yearly_buy_14d",
    "btn_weekly_buy_14d",
    # session-level features — co-occurrence trong cùng session
    "sessions_hit_pro_screen",   # số session có pro screen
    "pro_to_paywall_sessions",   # số session có pro screen + purchase intent
    "pro_bounce_rate",           # tỷ lệ session thấy pro nhưng không action
    # lifetime purchase history
    "has_direct_purchase_ever",
    "has_trial_purchase_ever",
    "has_rc_billing_issue",
    # acquisition attribution (af_attribution_received; 2026-07-17+; 0/unknown for older)
    "is_organic",
]

DERIVED_FEATURE_COLS = [
    # geo derived
    "ios_major_version",
    "device_generation",
    "is_pro_model",
    "is_high_end_device",
    "is_high_purchase_market",   # US/UK/EU/JP → highest purchase probability
    "is_western_market",
    "is_english_language",
    # behavioral derived
    "log_days_since_install",
    "sessions_7d_14d_ratio",
    "paywall_per_session",
    "paywall_views_7d_14d_ratio",
    "paywall_views_per_day",
    "paywall_first_view_speed",
    "pro_views_per_session",
    "pro_feature_7d_14d_ratio",
    "sub_btn_per_session",
    "trial_preference",
    "yearly_preference",
    "high_intent_iap_rate",
    "has_high_intent_trigger",
    "feature_unlock_attempts",
    "paywall_funnel_depth",
    "rate_sentiment",
    "noti_open_rate",
    "repurchase_candidate",
    "iap_failure_rate",
    # ad exposure (show_ad_ev replaces load_ad_14d proxy)
    "screens_per_session",
    "ad_exposure_intensity",
    "high_exposure_nonbuyer",
    # screen time derived
    "detail_screen_time_ratio",
]

CATEGORICAL_COLS = [
    "subscription_status",   # none | expired | active
    "user_tier",             # free | trial | premium
    "continent",             # Asia | Americas | Europe | Africa | Oceania
    "acq_media_source",      # organic|google|moloco|apple_search|tiktok|paid_other|unknown
]

ALL_FEATURE_COLS = BASE_FEATURE_COLS + DERIVED_FEATURE_COLS + CATEGORICAL_COLS

# ── D0 model feature set (install-day users, no behavioral history) ────────────
# Only features available on the day of install: geo, device, ATT, paywall D0, attribution.
# Behavioral window features (sessions_14d, paywall_views_14d, …) are all 0 on D0.
D0_BASE_FEATURE_COLS = [
    "sub2_views_d0",          # paywall (SubscribeOpVC2) views on install day
    "dlg_shows_since_install", # dialog shown count (can fire on D0)
    "att_authorized",          # ATT permission granted
    "has_purchased_before",    # previously paid (re-installs)
    "has_trialed_before",      # previously trialed (re-installs)
    "is_organic",              # from af_attribution_received (2026-07-17+)
]

D0_DERIVED_FEATURE_COLS = [
    "ios_major_version",
    "device_generation",
    "is_pro_model",
    "is_high_end_device",
    "is_high_purchase_market",
    "is_western_market",
    "is_english_language",
]

D0_CATEGORICAL_COLS = [
    "acq_media_source",   # organic|google|moloco|apple_search|tiktok|paid_other|unknown
    "continent",
    # Thử thêm "country" (219 giá trị) + "acq_campaign" (29 giá trị) ngày 2026-08-05:
    # test AUC 0.640→0.606, recall 66%→4.88% — overfit rõ (chỉ ~300 positive/D0 train).
    # Đã revert. Muốn thử lại cần bucket country thô hơn (region tier) thay vì raw 219 giá trị.
]

D0_ALL_FEATURE_COLS = D0_BASE_FEATURE_COLS + D0_DERIVED_FEATURE_COLS + D0_CATEGORICAL_COLS


# Real subs-screen button names (verified 2026-09-15 via ep_click_btn_ev_name
# on click_btn_ev, last 90 days — the only ones prefixed "subs_btn_", i.e.
# semantically tied to the paywall itself). Per-button count columns
# (2026-09-15 explicit request: "trial 5 lần riêng, purchase 3 lần riêng",
# not just a combined total). Defined here (ahead of D0_DISMISS_NUMERIC_COLS
# below, which references SUBS_BUTTON_NAMES for the SQL's button whitelist)
# rather than down by SUBS_ELAPSED_SEC_CHECKPOINTS where it originally lived.
SUBS_BUTTON_NAMES = [
    "subs_btn_buy_weekly", "subs_btn_buy_weekly_trial",
    "subs_btn_buy_yearly", "subs_btn_buy_yearly_trial", "subs_btn_restore",
]
SUBS_BUTTON_COUNT_COLS = [f"n_clicks_{name[len('subs_btn_'):]}" for name in SUBS_BUTTON_NAMES]


# ── D0 Dismiss-Button feature contract (2026-09-03) ──────────────────────────
# Purpose-built for the live "show dismiss button" decision — computed as-of
# ob_done (onboarding_step ep_step_name='settings' ep_completed='1'), strictly
# BEFORE the paywall's first show. Intentionally NOT built from D0_ALL_FEATURE_COLS
# above: excludes sub2_views_d0/dlg_shows_since_install (paywall-dialog-exposure
# signals, only accumulate AFTER the paywall has shown at least once — see
# build_feature_mart.py's "paywall dialog exposure" comment on dlg_shows_since_install
# — always 0 at this decision moment). Adds onboarding-flow behavioral signals
# discovered by querying ga4_staging_flat directly for what actually happens
# between first_open and ob_done (see training/build_d0_dismiss_dataset.py).
D0_DISMISS_NUMERIC_COLS = [
    # has_intro_step/has_permission_step/n_onboarding_steps_seen/
    # n_session_start_events/has_app_exit REMOVED 2026-09-03: verified
    # near-zero single-feature AUC (0.499-0.500) against is_lost on the real
    # training set — 99%+ of users share the same value for each (everyone
    # passes through the same onboarding steps in one session before
    # reaching ob_done by construction), so they carried no signal. Not a
    # data bug, just a structurally uninformative decision point.
    "onboarding_duration_sec", "n_user_engagement_events",
    # Added 2026-09-03: sum(engagement_time) before ob_done — verified real
    # signal (AUC 0.5464 vs is_lost), a continuous complement to the
    # event-count-based n_user_engagement_events.
    "total_engagement_ms",
    # Added 2026-09-04: time_on_permission_sec (ob_done_ts minus the first
    # onboarding_step row with ep_step_name='permission') — verified real
    # signal (AUC 0.5393) and only moderately correlated with
    # onboarding_duration_sec (r=0.573, not redundant). The equivalent
    # time_on_intro_sec (permission_ts minus intro_ts) was tried and
    # rejected: AUC 0.5064 (near-dead) AND r=0.820 with
    # onboarding_duration_sec (redundant) — same failure pattern as the 5
    # features already removed above/below.
    "time_on_permission_sec",
    # attribution_resolved/is_organic REMOVED 2026-09-03: verified 100%
    # redundant with acq_media_source (correlation ratio eta=1.000 both
    # ways) — attribution_resolved=0 exactly iff acq_media_source=='unknown',
    # is_organic=1 exactly iff acq_media_source=='organic'. A OneHotEncoder
    # on acq_media_source already captures both distinctions; keeping these
    # added zero information, just noise/extra weights.
    # has_purchased_before/has_trialed_before REMOVED 2026-09-03: their
    # source fields (ep_user_purchase_already/ep_user_trial_already) only
    # ever populate on the buy_sub_from_dialog event, which fires AFTER the
    # paywall has already shown — i.e. strictly after ob_done. Confirmed
    # architecturally dead at this decision moment (0.0 for effectively
    # every row), not a fixable SQL/data bug.
    "ios_major_version", "device_generation", "is_pro_model", "is_high_end_device",
    # is_western_market REMOVED 2026-09-03: 100% redundant with continent
    # (eta=1.000 — deterministic subset {Americas,Europe,Oceania}); the
    # OneHotEncoder on continent already captures this distinction.
    # is_high_purchase_market REPLACED 2026-09-04 by the categorical
    # market_tier below (high/medium/low/unknown, 115-country list supplied
    # directly by the user) — richer than the old binary 21-country flag.
    # is_english_language REPLACED 2026-09-04 by the real `language` locale
    # below (100% redundant with it, Cramer's V=1.000 — is_english_language
    # was just a coarser bucketing of the same field).
    # Added 2026-09-03: any in-app button click before ob_done (click_btn_ev).
    # Verified real coverage is sparse — only 1.19% of the D0 cohort (264/
    # 22,142) clicks anything before ob_done, dominated by the app-rating
    # dialog (IntroduceMain_rate_btn) — so expect limited signal in
    # practice, kept per explicit request rather than because it's proven
    # informative.
    # n_button_clicks/time_to_first_click_sec REMOVED 2026-09-03: verified
    # ~perfectly rank-correlated with has_clicked_any_button/
    # last_clicked_button (Spearman rho=1.000, eta=1.000) — given the
    # extreme rarity of any click before ob_done, "clicked once" is
    # effectively the only case that occurs, so these added no information
    # has_clicked_any_button/last_clicked_button didn't already carry.
    "has_clicked_any_button",
    # Added 2026-09-16: subs-screen button clicks in the first 10s after the
    # user's first-ever entry into 'subs' — explicit request to supplement
    # the ORIGINAL D0 cohort/labels (is_lost/will_pay_7d unchanged) with
    # click COUNT + click TIMING only, NOT raw screen dwell-time (elapsed_sec
    # was deliberately excluded, same reasoning as
    # train_subs_dismiss_river_model.py's 2026-09-16 change). Shifts what
    # this extra behavior can capture to "10s after subs entry" — after the
    # paywall has already shown once, unlike every other feature in this
    # list (all knowable strictly before ob_done). Users who never reach
    # subs, or reach it but click nothing in the first 10s, get 0/sentinel
    # defaults (see build_d0_dismiss_dataset.py SUBS_ENTRY_10S_CLICKS_SQL).
    #
    # 2026-09-16 (same day, 2nd change): briefly split into a per-button-name
    # count (SUBS_BUTTON_COUNT_10S_COLS), then REVERTED same day (3rd change)
    # back to the single combined n_subs_btn_clicks_10s — a real head-to-head
    # on the same held-out test tail (2,564 rows, 1,500 true is_lost=1) found
    # the two variants statistically indistinguishable on the metric that
    # matters (users correctly shown the button: 1,025/1,500=68.3% combined
    # vs. 1,019/1,500=67.9% per-button — 6-user difference, noise-level), so
    # the simpler single-feature form is kept rather than the extra
    # dimensionality (2 of the 5 button categories, the yearly ones, are
    # clicked by <0.15% of users in the first 10s — too sparse to reliably
    # separate on their own).
    "n_subs_btn_clicks_10s", "time_to_first_subs_click_10s_sec", "sec_since_last_subs_click_10s",
]

D0_DISMISS_CATEGORICAL_COLS = [
    "att_status",         # authorized|denied|restricted|notDetermined|not_resolved
    "acq_media_source",   # organic|google|moloco|apple_search|tiktok|paid_other|unknown
    # continent REPLACED 2026-09-04 by geo.sub_continent (23 values, e.g.
    # "Southeast Asia") — verified Cramer's V(sub_continent, continent)=1.000,
    # i.e. continent is a strict coarsening of sub_continent (deterministic
    # many-to-one), so sub_continent carries strictly MORE information at
    # 100% coverage, not a redundant duplicate.
    "sub_continent",
    # Added 2026-09-04: market_tier (high/medium/low/unknown) — replaces the
    # binary is_high_purchase_market above, 115-country 3-tier classification
    # supplied directly by the user (see _market_tier_from_country() /
    # api/geo_from_ip.py's ISO-code twin for live serving).
    "market_tier",
    "last_clicked_button",  # most recent ep_click_btn_ev_name before ob_done, or "none"
    # Added 2026-09-03: up_allow_permission (noti_location|location|noti|none)
    # — verified 71.05% of the D0 cohort already resolved by ob_done, far
    # richer than the removed has_permission_step flag (which only meant
    # "saw the permission screen", not "actually granted anything").
    "permission_status",
    # Added 2026-09-04: real device.language locale (e.g. "vi-vn"), replacing
    # the coarser is_english_language boolean above. Verified real signal
    # (eta=0.291 vs is_lost — e.g. it/de/ja/zh markets ~67-71% is_lost vs
    # vi/en/fr/th ~46-49%). Deliberately kept as the FULL locale (717 distinct
    # values in the training cohort) rather than collapsed to a ~76-value
    # primary-language code, per explicit choice — despite higher sparse/
    # overfit risk from many low-count categories, and despite substantial
    # (not total) overlap with continent (Cramer's V=0.79) and
    # is_high_purchase_market (eta=0.85).
    "language",
]
D0_DISMISS_FEATURE_COLS = D0_DISMISS_NUMERIC_COLS + D0_DISMISS_CATEGORICAL_COLS


# ── purchase_real_7d-ONLY extra features (2026-09-05) ──────────────────────
# Post-ob_done "app usage in days 1-3" — ONLY usable by the standalone
# purchase_real_7d model (training/train_d0_dismiss_river_model.py --label
# purchase_real_7d), since that model doesn't gate any live D0 decision and
# can look at what happens AFTER the decision moment. is_lost/will_pay_7d
# MUST stay on D0_DISMISS_FEATURE_COLS only (their decision fires at
# ob_done, before any of this data exists).
#
# Pure engagement signals only (sessions/screens/engagement-time/app-opens/
# ads/exits) — deliberately EXCLUDES anything from the purchase/IAP/
# subscription-button funnel (iap_ev, *_btn_click, purchase itself), since
# those would trivially encode the label rather than predict it (the
# feature window (day1-3) intentionally overlaps the label window
# (day1-7) — a "day-3 checkpoint predicts day-7 outcome" framing, not
# leakage, as long as the features themselves aren't purchase-funnel
# events). Verified 2026-09-05 on the real cohort: adding these to the D0
# feature set raised test-tail AUC 0.7573->0.8511, PR-AUC 0.0138->0.0315 —
# every individual feature carries real univariate signal (0.57-0.70 AUC),
# strongest is total_engagement_ms_d3 (0.70).
D0_PURCHASE_REAL_USAGE_NUMERIC_COLS = [
    "n_sessions_d3", "n_screen_views_d3", "n_user_engagement_events_d3",
    "total_engagement_ms_d3", "n_app_opens_d3", "n_ad_impressions_d3", "n_app_exit_d3",
]
D0_PURCHASE_REAL_NUMERIC_COLS = D0_DISMISS_NUMERIC_COLS + D0_PURCHASE_REAL_USAGE_NUMERIC_COLS
D0_PURCHASE_REAL_FEATURE_COLS = D0_PURCHASE_REAL_NUMERIC_COLS + D0_DISMISS_CATEGORICAL_COLS


# ── Outlier cap for D0 dismiss numeric features (2026-09-04) ──────────────────
# A small tail of D0 users (0.36%/0.16% respectively) have extreme
# onboarding_duration_sec/time_on_permission_sec values (up to ~20h/~18h —
# app backgrounded mid-onboarding), which inflate River's online
# StandardScaler mean/std and compress the resolution of the 99% of
# normal-range users. Benchmarked no-cap vs. cap-at-1h vs. cap-at-each-
# column's-own-99th-percentile vs. log1p on the real 39,318-row dataset
# (identical train/test split, target_recall=80%): cap-at-p99 was the only
# variant with a real, positive, no-downside effect — test accuracy
# 57.05%->57.34%, precision 54.95%->55.17%, recall unchanged (80.02%, same
# TP=1954), 14 fewer false positives. log1p made things slightly worse.
# Values below are the p99 measured on that dataset. Applied identically at
# training-data-build time (training/build_d0_dismiss_dataset.py) and live
# serving time (api/dismiss_model.py) via cap_outlier_seconds() so
# train/serve never diverge.
ONBOARDING_DURATION_CAP_SEC = 234.0
TIME_ON_PERMISSION_CAP_SEC = 101.5

# time_on_permission_sec uses -1.0 as a deliberate sentinel ("user never
# saw the permission onboarding step") — NOT noise. Must be preserved as-is,
# not floored/capped, or it collapses into "resolved instantly" (0s), losing
# real information (verified: exactly 21/39,318 rows, all exactly -1.0).
TIME_ON_PERMISSION_SENTINEL = -1.0


def cap_outlier_seconds(value, cap: float, sentinel: float = None) -> float:
    """Floor negative timestamp-diff noise to 0 and cap the extreme tail at
    `cap`, preserving `sentinel` (if given) untouched."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if sentinel is not None and v == sentinel:
        return v
    if v < 0:
        return 0.0
    return cap if v > cap else v


# ── subs-screen dwell-time / dismiss-v2 models (2026-09-14) ────────────────
# Shared checkpoint list — SINGLE SOURCE OF TRUTH for all 3 subs-screen
# models (train_subs_dwell_model.py, train_subs_dismiss_river_model.py, and
# the two build_subs_*_dataset.py scripts). elapsed_sec is trained as a
# CATEGORICAL feature (one-hot per checkpoint, not numeric) — verified on
# the dwell-time model that its relationship to the outcome is non-monotonic
# (a mechanical ceiling effect from the visit-duration outlier cap), so a
# single linear coefficient can't represent it but one-hot per bucket can.
SUBS_ELAPSED_SEC_CHECKPOINTS = [0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 300, 600, 900, 1200, 1500]

# SUBS_BUTTON_NAMES/SUBS_BUTTON_COUNT_COLS/SUBS_BUTTON_COUNT_10S_COLS moved
# up before D0_DISMISS_NUMERIC_COLS (2026-09-16) — see that section.


# Sentinel for the 2026-09-16 subs-first-10s-click features (D0 dismiss
# dataset) — same -1.0 convention as TIME_ON_PERMISSION_SENTINEL: "never
# reached subs" or "reached subs but no click in the first 10s", not noise.
SUBS_CLICK_10S_SENTINEL = -1.0


def normalize_elapsed_sec(raw_elapsed_sec) -> int:
    """Snap a live, continuous elapsed-seconds value (e.g. 23, from
    now() - subs_screen_entered_at) DOWN to the nearest trained checkpoint
    (e.g. 20) — required because elapsed_sec is a CATEGORICAL / one-hot
    feature: an exact, never-seen value would silently contribute 0 (same
    failure mode as an unseen `language`), losing this model's single
    strongest feature. Floors rather than rounds-to-nearest: only use time
    we're SURE has elapsed, never project slightly into the future. Values
    beyond the largest checkpoint (1500s) fall back to 1500 — reliability
    degrades there since training data thins out fast at high elapsed
    (81 samples at 1500s vs 16,802 at 0s on the 2026-09-14 90-day pull)."""
    try:
        raw = float(raw_elapsed_sec)
    except (TypeError, ValueError):
        return SUBS_ELAPSED_SEC_CHECKPOINTS[0]
    below_or_equal = [c for c in SUBS_ELAPSED_SEC_CHECKPOINTS if c <= raw]
    return below_or_equal[-1] if below_or_equal else SUBS_ELAPSED_SEC_CHECKPOINTS[0]
