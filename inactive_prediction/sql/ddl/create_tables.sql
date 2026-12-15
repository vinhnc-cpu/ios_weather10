-- DDL for inactive prediction mart tables
-- All tables use ReplacingMergeTree for idempotent daily inserts
-- ORDER BY (snapshot_date, user_pseudo_id) on all tables
-- Button/screen values confirmed via SELECT DISTINCT queries 2026-07-07

-- ─────────────────────────────────────────────────────────────────────────────
-- 1. Feature mart: 1 row = 1 user × 1 snapshot_date (D0)
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ios_weather10.ios_weather10_user_inactive_features
(
    snapshot_date               Date    COMMENT 'D0 observation date',
    user_pseudo_id              String  COMMENT 'Firebase user ID',

    -- ── Install ───────────────────────────────────────────────────────────────
    install_date                Date    COMMENT 'min(first_open event_date)',
    days_since_install          Int32   COMMENT 'snapshot_date - install_date',

    -- ── Session activity  (source: session_start) ─────────────────────────────
    sessions_14d                Int32   COMMENT 'count(session_start) D0-14 to D0-1',
    sessions_7d                 Int32   COMMENT 'count(session_start) D0-7 to D0-1',
    active_days_14d             Int32   COMMENT 'distinct event_dates with session_start last 14d',
    active_days_7d              Int32   COMMENT 'distinct event_dates with session_start last 7d',

    -- ── App open source  (source: open_app_from_ev.open_app_from_ev_location)
    -- confirmed values: app_icon(77.7%) noti_ongoing(13.2%) other(4.1%) widget(2.6%) noti_tomorrow(1.6%) noti_daily(0.7%)
    open_total_14d              Int32   COMMENT 'count(open_app_from_ev) last 14d',
    open_app_icon_14d           Int32   COMMENT 'location=app_icon last 14d',
    open_noti_14d               Int32   COMMENT 'location IN (noti_ongoing, noti_tomorrow, noti_daily) last 14d',
    open_widget_14d             Int32   COMMENT 'location=widget last 14d',

    -- ── Screen views — top-level groups (source: screen_view_ev.ep_screen_name) ─
    -- confirmed screen names via SELECT DISTINCT ep_screen_name WHERE event_name=screen_view_ev
    screen_views_14d            Int32   COMMENT 'total screen_view_ev last 14d',
    distinct_screens_14d        Int32   COMMENT 'uniq(ep_screen_name) last 14d',

    -- core weather screens (32K users each = near-universal)
    weather_main_views_14d      Int32   COMMENT 'SummaryVC | weather_condition | HourlyVC | DailyVC',
    -- hourly deep-dive screens (5K users = pro/engaged segment)
    hourly_detail_views_14d     Int32   COMMENT 'HourlyTempVC | HourlyVC2 | HourlyRainPrecipitationVC | OneHourDetailVC | HourlyChartVC',
    -- daily deep-dive screens (996-2467 users = highly engaged)
    daily_detail_views_14d      Int32   COMMENT 'DailyRainPrecipitationVC | RainSnowDetailVC | Daily30DayVC | DetailItem30DayChartVC | DailyVC2 | ThirtyDaysCalendarVC',
    -- extra weather info screens (UV, AQI, moon, sunrise)
    extra_weather_views_14d     Int32   COMMENT 'UVIndexVC | UVIndexDetailVC | MoonPhaseVC | AqiVC | SunriseSunsetDetailVC | AqiRankingVC',
    -- pro/premium-gated content (paywalled screens)
    pro_feature_views_14d       Int32   COMMENT 'hourlyDetail_pro_icon | dailyDetail_crown',
    -- paywall screen
    paywall_views_14d           Int32   COMMENT 'ep_screen_name=subs',
    -- onboarding screens (higher count = recent install or re-onboarded)
    onboarding_views_14d        Int32   COMMENT 'IntroduceMainVC | IntroduceVC | PermissionVC',
    -- settings screens (personalization = retention signal)
    settings_views_14d          Int32   COMMENT 'unit_settings | icon_setting | notification | notification_time | widget_setting | customize',
    -- location management
    location_edit_views_14d     Int32   COMMENT 'edit_location screen views',

    -- ── Button clicks — paywall funnel  (source: click_btn_ev) ──────────────
    -- confirmed via SELECT click_screen_name, click_button_name
    paywall_buy_btn_14d         Int32   COMMENT 'click_screen_name LIKE %subs_btn_buy% (all purchase attempts)',
    paywall_trial_btn_14d       Int32   COMMENT 'click_screen_name IN (subs_btn_buy_weekly, subs_btn_buy_yearly) = trial taps',
    paywall_restore_btn_14d     Int32   COMMENT 'click_screen_name=subs_btn AND click_button_name=restore',

    -- ── Button clicks — weather exploration ───────────────────────────────────
    daily_item_clicks_14d       Int32   COMMENT 'screen=weather_btn_daily btn=item (28K events = main daily list tap)',
    daily_detail_clicks_14d     Int32   COMMENT 'screen=weather_btn_daily btn=detail (2.3K events)',
    hourly_item_clicks_14d      Int32   COMMENT 'screen=weather_btn_hourly btn=item (6.6K events)',
    hourly_detail_clicks_14d    Int32   COMMENT 'screen=weather_btn_hourly btn=detail (4.7K events)',
    uvindex_detail_clicks_14d   Int32   COMMENT 'screen=weather_btn_uvIndex btn=detail (1.9K events)',
    radar_overlay_clicks_14d    Int32   COMMENT 'screen=radar_crown_full_radar_btn_overlay (rain/wind/clouds/rh/pressure/temp)',
    daily_show_more_clicks_14d  Int32   COMMENT 'screen=daily_detail_btn_show btn=more (expand detail)',

    -- ── Button clicks — location management ──────────────────────────────────
    add_location_clicks_14d     Int32   COMMENT 'screen=edit_location_btn_add btn=location (5K events)',
    delete_location_clicks_14d  Int32   COMMENT 'screen=edit_location_btn_delete btn=item|all',

    -- ── Button clicks — settings ──────────────────────────────────────────────
    settings_ok_clicks_14d      Int32   COMMENT 'screen=unit_settings_btn btn=ok (10.8K events = save settings)',
    settings_change_clicks_14d  Int32   COMMENT 'screen=unit_settings_btn_change_* (temp/wind/pressure/precip unit changes)',

    -- ── Button clicks — rate dialog ───────────────────────────────────────────
    rate_yes_clicks_14d         Int32   COMMENT 'click_button_name=rate (agreed to rate) across all screens',
    rate_no_clicks_14d          Int32   COMMENT 'click_button_name=thanks (declined: *_rate_btn_no → thanks)',
    rate_later_clicks_14d       Int32   COMMENT 'click_button_name=later (deferred rating)',

    -- ── Button clicks — navigation & menu ────────────────────────────────────
    left_menu_clicks_14d        Int32   COMMENT 'click_screen_name LIKE left_menu_btn% (menu interactions)',
    noti_toggle_clicks_14d      Int32   COMMENT 'screen=notification_btn_change_noti btn=on|off (notification toggle)',

    -- ── Ad behavior  (source: paid_ad_impression 15.5%) ────────────────────
    paid_ad_14d                 Int32   COMMENT 'count(paid_ad_impression) last 14d',

    -- ── Subscription intent events (standalone event names, not clicks) ───────
    -- source: total_sub_no_trial_btn_click, weekly_sub_no_trial_btn_click,
    --         total_sub_trial_btn_click, weekly_sub7days_trial_btn_click
    sub_event_clicks_14d        Int32   COMMENT 'sum of 4 standalone sub-click event names last 14d',

    -- ── IAP funnel  (source: iap_ev.ep_iap_ev_result — 0=fail, 1=success) ───
    iap_attempts_14d            Int32   COMMENT 'count(iap_ev) last 14d',
    iap_success_14d             Int32   COMMENT 'countIf(iap_ev, ep_iap_ev_result=1) last 14d',

    -- ── Rate dialog event  (source: show_rate_dialog_ev) ─────────────────────
    rate_dialog_shown_14d       Int32   COMMENT 'count(show_rate_dialog_ev) last 14d',

    -- ── Onboarding events  (source: onboarding_step) ──────────────────────────
    onboarding_steps_14d        Int32   COMMENT 'count(onboarding_step) last 14d — higher in new-user churners',

    -- ── Buy from dialog  (source: buy_sub_from_dialog) ───────────────────────
    buy_sub_from_dialog_14d     Int32   COMMENT 'buy_sub_from_dialog events last 14d (subscription intent from soft dialog)',

    -- ── User properties on D0 ─────────────────────────────────────────────────
    subscription_status         LowCardinality(String) COMMENT 'up_subscription_status on D0',
    has_notification_perm       UInt8   COMMENT '1 if up_allow_notification IN (true,1,yes) on D0',

    -- ── Geo & device  (source: ios_weather10_user_device_geo, latest per user) ──
    -- confirmed values 2026-07-07: 76,209 unique users, Apr 16 - Jun 30
    country                     LowCardinality(String) COMMENT 'latest country per user (top: Vietnam 17.6%, US 13.3%, Thailand 6.7%)',
    continent                   LowCardinality(String) COMMENT 'latest continent: Asia(53.8%) | Americas(21.5%) | Europe(18.7%) | Africa(5.0%) | Oceania(1.0%)',
    language                    LowCardinality(String) COMMENT 'latest device language (e.g. vi-vn, en-us, th-th)',
    os_version                  LowCardinality(String) COMMENT 'latest iOS version (e.g. iOS 26.5, iOS 18.7.8)',
    device_model                String  COMMENT 'latest device model (e.g. iPhone 14 Pro Max)',

    inserted_at                 DateTime DEFAULT now()
)
ENGINE = ReplacingMergeTree(inserted_at)
ORDER BY (snapshot_date, user_pseudo_id)
SETTINGS index_granularity = 8192;


-- ─────────────────────────────────────────────────────────────────────────────
-- 2. Training dataset: features + derived features + label
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ios_weather10.ios_weather10_inactive_training_dataset
(
    snapshot_date               Date,
    user_pseudo_id              String,
    install_date                Date,

    -- base features (mirrors feature mart)
    days_since_install          Int32,
    sessions_14d                Int32,
    sessions_7d                 Int32,
    active_days_14d             Int32,
    active_days_7d              Int32,
    open_total_14d              Int32,
    open_app_icon_14d           Int32,
    open_noti_14d               Int32,
    open_widget_14d             Int32,
    screen_views_14d            Int32,
    distinct_screens_14d        Int32,
    weather_main_views_14d      Int32,
    hourly_detail_views_14d     Int32,
    daily_detail_views_14d      Int32,
    extra_weather_views_14d     Int32,
    pro_feature_views_14d       Int32,
    paywall_views_14d           Int32,
    onboarding_views_14d        Int32,
    settings_views_14d          Int32,
    location_edit_views_14d     Int32,
    paywall_buy_btn_14d         Int32,
    paywall_trial_btn_14d       Int32,
    paywall_restore_btn_14d     Int32,
    daily_item_clicks_14d       Int32,
    daily_detail_clicks_14d     Int32,
    hourly_item_clicks_14d      Int32,
    hourly_detail_clicks_14d    Int32,
    uvindex_detail_clicks_14d   Int32,
    radar_overlay_clicks_14d    Int32,
    daily_show_more_clicks_14d  Int32,
    add_location_clicks_14d     Int32,
    delete_location_clicks_14d  Int32,
    settings_ok_clicks_14d      Int32,
    settings_change_clicks_14d  Int32,
    rate_yes_clicks_14d         Int32,
    rate_no_clicks_14d          Int32,
    rate_later_clicks_14d       Int32,
    left_menu_clicks_14d        Int32,
    noti_toggle_clicks_14d      Int32,
    paid_ad_14d                 Int32,
    sub_event_clicks_14d        Int32,
    iap_attempts_14d            Int32,
    iap_success_14d             Int32,
    rate_dialog_shown_14d       Int32,
    onboarding_steps_14d        Int32,
    buy_sub_from_dialog_14d     Int32,
    subscription_status         LowCardinality(String),
    has_notification_perm       UInt8,

    -- derived features (computed in feature_engineering.py)
    sessions_per_active_day     Float32  COMMENT 'sessions_14d / active_days_14d',
    noti_open_rate              Float32  COMMENT 'open_noti_14d / open_total_14d',
    widget_open_rate            Float32  COMMENT 'open_widget_14d / open_total_14d',
    screen_diversity            Float32  COMMENT 'distinct_screens_14d / screen_views_14d',
    sessions_7d_14d_ratio       Float32  COMMENT 'sessions_7d / sessions_14d — downward trend = churn signal',
    active_days_7d_14d_ratio    Float32  COMMENT 'active_days_7d / active_days_14d',
    log_days_since_install      Float32  COMMENT 'log1p(days_since_install)',
    is_new_user                 Int8     COMMENT '1 if days_since_install<=7 AND onboarding_steps>0',
    paid_ad_per_session         Float32  COMMENT 'paid_ad_14d / sessions_14d',
    iap_conversion_rate         Float32  COMMENT 'iap_success_14d / iap_attempts_14d',
    paywall_click_per_session   Float32  COMMENT '(paywall_buy_btn_14d+sub_event_clicks_14d) / sessions_14d',
    weather_depth_score         Float32  COMMENT 'hourly_detail+daily_detail+extra_weather views / weather_main_views',
    pro_content_rate            Float32  COMMENT 'pro_feature_views_14d / screen_views_14d',
    rate_sentiment              Float32  COMMENT 'rate_yes / (rate_yes+rate_no+rate_later) — positive sentiment ratio',
    exploration_clicks_14d      Int32    COMMENT 'daily_item+hourly_item+hourly_detail+uvindex_detail+radar_overlay',
    settings_engagement_14d     Int32    COMMENT 'settings_ok+settings_change+settings_views',
    location_management_14d     Int32    COMMENT 'add_location+delete_location+location_edit_views',

    -- label
    inactive_7d                 UInt8    COMMENT '1 if no session_start in next 7d after D0',

    inserted_at                 DateTime DEFAULT now()
)
ENGINE = ReplacingMergeTree(inserted_at)
ORDER BY (snapshot_date, user_pseudo_id)
SETTINGS index_granularity = 8192;


-- ─────────────────────────────────────────────────────────────────────────────
-- 3. Daily prediction output
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ios_weather10.ios_weather10_user_inactive_prediction
(
    prediction_date             Date,
    user_pseudo_id              String,
    install_date                Date,
    days_since_install          Int32,
    inactive_score              Float32  COMMENT 'P(inactive in next 7d), 0-1',
    risk_tier                   LowCardinality(String) COMMENT 'safe/watch/at_risk/critical',
    recommended_action          String   COMMENT 'derived from top SHAP feature per user',
    model_version               String,
    inserted_at                 DateTime DEFAULT now()
)
ENGINE = ReplacingMergeTree(inserted_at)
ORDER BY (prediction_date, user_pseudo_id)
SETTINGS index_granularity = 8192;


-- ─────────────────────────────────────────────────────────────────────────────
-- 4. Per-user SHAP top-3 features
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ios_weather10.ios_weather10_user_inactive_shap
(
    prediction_date             Date,
    user_pseudo_id              String,
    rank                        UInt8    COMMENT '1=most influential',
    feature_name                String,
    feature_value               Float32,
    shap_value                  Float32  COMMENT 'positive = increases inactive risk',
    inserted_at                 DateTime DEFAULT now()
)
ENGINE = ReplacingMergeTree(inserted_at)
ORDER BY (prediction_date, user_pseudo_id, rank)
SETTINGS index_granularity = 8192;
