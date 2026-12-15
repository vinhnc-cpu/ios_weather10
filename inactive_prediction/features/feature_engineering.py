"""
Derived features computed from confirmed base feature mart columns.
Input:  DataFrame with base feature columns from ios_weather10_user_inactive_features.
Output: same DataFrame with derived columns appended (no new DB reads).
"""
import numpy as np
import pandas as pd


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ── Session frequency ─────────────────────────────────────────────────────
    # Intensity of use on days the user does open the app
    df["sessions_per_active_day"] = df["sessions_14d"] / df["active_days_14d"].clip(lower=1)

    # Downward trend: sessions_7d < sessions_14d/2 means declining usage
    df["sessions_7d_14d_ratio"] = df["sessions_7d"] / df["sessions_14d"].clip(lower=1)
    df["active_days_7d_14d_ratio"] = df["active_days_7d"] / df["active_days_14d"].clip(lower=1)

    # ── Ad depth ──────────────────────────────────────────────────────────────
    df["paid_ad_per_session"] = df["paid_ad_14d"] / df["sessions_14d"].clip(lower=1)

    # ── App open source ───────────────────────────────────────────────────────
    # Notification opens = user set up noti and responds → habitual user
    df["noti_open_rate"] = df["open_noti_14d"] / df["open_total_14d"].clip(lower=1)
    # Widget opens = home-screen habit formation
    df["widget_open_rate"] = df["open_widget_14d"] / df["open_total_14d"].clip(lower=1)

    # ── Screen diversity & depth ───────────────────────────────────────────────
    df["screen_diversity"] = df["distinct_screens_14d"] / df["screen_views_14d"].clip(lower=1)

    # Weather depth: how deep beyond main screens the user goes
    # (hourly + daily + extra details) / main screen views
    df["weather_depth_score"] = (
        df["hourly_detail_views_14d"] + df["daily_detail_views_14d"] + df["extra_weather_views_14d"]
    ) / df["weather_main_views_14d"].clip(lower=1)

    # Pro content as share of all screen views (premium feature usage proxy)
    df["pro_content_rate"] = df["pro_feature_views_14d"] / df["screen_views_14d"].clip(lower=1)

    # ── Paywall / subscription funnel ────────────────────────────────────────
    # Combined paywall pressure per session
    # (high rate WITHOUT iap_success = friction = churn risk)
    total_paywall_clicks = df["paywall_buy_btn_14d"] + df["sub_event_clicks_14d"]
    df["paywall_click_per_session"] = total_paywall_clicks / df["sessions_14d"].clip(lower=1)

    # Trial-to-buy ratio within paywall clicks
    df["trial_ratio"] = df["paywall_trial_btn_14d"] / df["paywall_buy_btn_14d"].clip(lower=1)

    # IAP conversion (0 when no attempts)
    df["iap_conversion_rate"] = np.where(
        df["iap_attempts_14d"] > 0,
        df["iap_success_14d"] / df["iap_attempts_14d"],
        0.0,
    )

    # ── Rate dialog sentiment ─────────────────────────────────────────────────
    # rate_yes / total rate responses — positive sentiment = retained user
    total_rate = df["rate_yes_clicks_14d"] + df["rate_no_clicks_14d"] + df["rate_later_clicks_14d"]
    df["rate_sentiment"] = np.where(
        total_rate > 0,
        df["rate_yes_clicks_14d"] / total_rate,
        np.nan,
    )
    df["rate_sentiment"] = df["rate_sentiment"].fillna(0.0)

    # ── Exploration engagement ────────────────────────────────────────────────
    # Total exploration clicks (daily item + hourly item + hourly detail + uvindex + radar)
    df["exploration_clicks_14d"] = (
        df["daily_item_clicks_14d"]
        + df["hourly_item_clicks_14d"]
        + df["hourly_detail_clicks_14d"]
        + df["uvindex_detail_clicks_14d"]
        + df["radar_overlay_clicks_14d"]
    )
    df["exploration_per_session"] = df["exploration_clicks_14d"] / df["sessions_14d"].clip(lower=1)

    # ── Settings personalization ──────────────────────────────────────────────
    # Settings interaction = user has customized the app = more committed = less likely to churn
    df["settings_engagement_14d"] = (
        df["settings_ok_clicks_14d"]
        + df["settings_change_clicks_14d"]
        + df["settings_views_14d"]
    )

    # ── Location management ───────────────────────────────────────────────────
    # Adding locations = expanding use case = committed user
    df["location_management_14d"] = (
        df["add_location_clicks_14d"]
        + df["delete_location_clicks_14d"]
        + df["location_edit_views_14d"]
    )

    # ── User lifecycle ─────────────────────────────────────────────────────────
    # Log scale for days_since_install (new users 0-7 churn more than tenured users 30-90+)
    df["log_days_since_install"] = np.log1p(df["days_since_install"])

    # New user flag: installed ≤7 days ago AND went through onboarding
    df["is_new_user"] = (
        (df["days_since_install"] <= 7) & (df["onboarding_steps_14d"] > 0)
    ).astype("int8")

    # ── Notification engagement ───────────────────────────────────────────────
    # User who toggled notifications = actively managed settings = engaged
    df["has_noti_engagement"] = (df["noti_toggle_clicks_14d"] > 0).astype("int8")

    # ── Geo & device ──────────────────────────────────────────────────────────
    df["ios_major_version"]    = df["os_version"].apply(_ios_major_version)
    df["device_generation"]    = df["device_model"].apply(_device_generation)
    df["is_pro_model"]         = df["device_model"].str.contains(
        r"Pro|Plus|Max", case=False, na=False).astype("int8")
    df["is_high_end_device"]   = (df["device_generation"] >= 13).astype("int8")
    df["is_western_market"]    = df["continent"].isin(
        {"Americas", "Europe", "Oceania"}).astype("int8")
    df["is_english_language"]  = df["language"].str.startswith(
        "en", na=False).astype("int8")

    return df


# ── Geo helpers ────────────────────────────────────────────────────────────────

def _ios_major_version(s: str) -> int:
    try:
        return int(str(s).replace("iOS ", "").split(".")[0])
    except Exception:
        return 0


def _device_generation(s: str) -> int:
    import re
    m = re.search(r"iPhone\s+(\d+)", str(s) if s else "")
    return int(m.group(1)) if m else 0


# ── Feature column lists for model input ──────────────────────────────────────

BASE_FEATURE_COLS = [
    # session activity
    "sessions_14d",
    "sessions_7d",
    "active_days_14d",
    "active_days_7d",
    # app open source
    "open_total_14d",
    "open_app_icon_14d",
    "open_noti_14d",
    "open_widget_14d",
    # screen — total
    "screen_views_14d",
    "distinct_screens_14d",
    # screen — grouped by category
    "weather_main_views_14d",
    "hourly_detail_views_14d",
    "daily_detail_views_14d",
    "extra_weather_views_14d",
    "pro_feature_views_14d",
    "paywall_views_14d",
    "onboarding_views_14d",
    "settings_views_14d",
    "location_edit_views_14d",
    # buttons — paywall
    "paywall_buy_btn_14d",
    "paywall_trial_btn_14d",
    "paywall_restore_btn_14d",
    # buttons — weather exploration
    "daily_item_clicks_14d",
    "daily_detail_clicks_14d",
    "hourly_item_clicks_14d",
    "hourly_detail_clicks_14d",
    "uvindex_detail_clicks_14d",
    "radar_overlay_clicks_14d",
    "daily_show_more_clicks_14d",
    # buttons — location
    "add_location_clicks_14d",
    "delete_location_clicks_14d",
    # buttons — settings
    "settings_ok_clicks_14d",
    "settings_change_clicks_14d",
    # buttons — rate dialog
    "rate_yes_clicks_14d",
    "rate_no_clicks_14d",
    "rate_later_clicks_14d",
    # buttons — navigation
    "left_menu_clicks_14d",
    "noti_toggle_clicks_14d",
    # ads
    "paid_ad_14d",
    # subscription intent events
    "sub_event_clicks_14d",
    # IAP
    "iap_attempts_14d",
    "iap_success_14d",
    # engagement signals
    "rate_dialog_shown_14d",
    "onboarding_steps_14d",
    "buy_sub_from_dialog_14d",
    # user context
    "days_since_install",
    "has_notification_perm",
]

DERIVED_FEATURE_COLS = [
    # geo derived
    "ios_major_version",
    "device_generation",
    "is_pro_model",
    "is_high_end_device",
    "is_western_market",
    "is_english_language",
    # behavioral derived
    "sessions_per_active_day",
    "sessions_7d_14d_ratio",
    "active_days_7d_14d_ratio",
    "paid_ad_per_session",
    "noti_open_rate",
    "widget_open_rate",
    "screen_diversity",
    "weather_depth_score",
    "pro_content_rate",
    "paywall_click_per_session",
    "trial_ratio",
    "iap_conversion_rate",
    "rate_sentiment",
    "exploration_clicks_14d",
    "exploration_per_session",
    "settings_engagement_14d",
    "location_management_14d",
    "log_days_since_install",
    "is_new_user",
    "has_noti_engagement",
]

CATEGORICAL_COLS = [
    "subscription_status",   # up_subscription_status — confirmed column
    "continent",             # Asia | Americas | Europe | Africa | Oceania
]

ALL_FEATURE_COLS = BASE_FEATURE_COLS + DERIVED_FEATURE_COLS + CATEGORICAL_COLS
