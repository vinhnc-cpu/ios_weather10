-- Purchase prediction mart tables
-- Confirmed column names and values via DB queries 2026-07-07

-- ─────────────────────────────────────────────────────────────────────────────
-- 1. Feature mart
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ios_weather10.ios_weather10_user_purchase_features_v2
(
    snapshot_date                   Date    COMMENT 'D0 observation date',
    user_pseudo_id                  String,

    -- ── Install & lifecycle ──────────────────────────────────────────────────
    install_date                    Date    COMMENT 'first_open event date',
    days_since_install              Int32,
    days_since_last_session         Int32   COMMENT 'gap kể từ session_start gần nhất (0 nếu active hôm nay) — 2026-08-06, để chấm điểm cả user dormant/mở app không liền mạch',
    -- up_subscription_status confirmed: none | expired | active (with up_user_tier free/trial/premium)
    subscription_status             LowCardinality(String) COMMENT 'up_subscription_status on D0',
    user_tier                       LowCardinality(String) COMMENT 'up_user_tier: free|trial|premium',
    is_expired_subscriber           UInt8   COMMENT '1 if subscription_status=expired — re-purchase candidate',
    is_trial_active                 UInt8   COMMENT '1 if user_tier=trial AND subscription_status=active',
    -- ep_att_value confirmed: authorized | denied | restricted | notDetermined
    att_authorized                  UInt8   COMMENT '1 if ep_att_value=authorized on D0',
    -- ep_user_purchase_already confirmed: 0 | 1
    has_purchased_before            UInt8   COMMENT 'ep_user_purchase_already=1 on D0',
    -- ep_user_trial_already confirmed: 0 | 1
    has_trialed_before              UInt8   COMMENT 'ep_user_trial_already=1 on D0',

    -- ── Session & engagement (source: session_start, open_app_from_ev) ───────
    sessions_14d                    Int32   COMMENT 'session_start last 14d',
    sessions_7d                     Int32   COMMENT 'session_start last 7d',
    active_days_14d                 Int32   COMMENT 'distinct active dates last 14d',
    open_total_14d                  Int32   COMMENT 'open_app_from_ev last 14d',
    open_noti_14d                   Int32   COMMENT 'opens from notifications last 14d',
    screen_views_14d                Int32   COMMENT 'total screen_view_ev last 14d (ad exposure proxy)',

    -- ── Pro feature engagement (source: screen_view_ev.ep_screen_name) ───────
    -- hourlyDetail_pro_icon | dailyDetail_crown — paywalled content views
    pro_feature_views_14d           Int32   COMMENT 'hourlyDetail_pro_icon + dailyDetail_crown views',
    pro_feature_views_7d            Int32   COMMENT 'same last 7d',
    -- 30-day content (premium feature)
    daily_30day_views_14d           Int32   COMMENT 'Daily30DayVC | DetailItem30DayChartVC | ThirtyDaysCalendarVC views',
    -- Radar (premium layers)
    radar_views_14d                 Int32   COMMENT 'radar-related screen views last 14d',

    -- ── SubscribeOpVC2 views (source: ios_weather10_ga4_raw, event_name='screen_view') ──
    -- query: event_name='screen_view' AND firebase_screen_class param='SubscribeOpVC2'
    -- đây là paywall thật (GA4 auto-collected), khác với screen_view_ev.ep_screen_name=subs
    -- (subs = subscription management screen sau khi mua, không phải paywall)
    sub2_views_d0                   Int32   COMMENT 'SubscribeOpVC2 views on D0 (install day) — cold-start signal',
    sub2_views_7d                   Int32   COMMENT 'SubscribeOpVC2 views last 7d',
    sub2_views_14d                  Int32   COMMENT 'SubscribeOpVC2 views last 14d',
    sub2_views_lifetime             Int32   COMMENT 'SubscribeOpVC2 views all time',
    sub2_first_view_dsi             Int32   COMMENT 'days_since_install khi lần đầu thấy paywall (-1 nếu chưa thấy)',

    -- ── Paywall dialog exposure (source: ep_nums_dlg_show_since_install) ─────
    -- confirmed: Int64, distribution 1-30+ shows
    dlg_shows_since_install         Int32   COMMENT 'max(ep_nums_dlg_show_since_install) on D0',

    -- ── IAP attempts — tổng hợp (source: iap_ev) ───────────────────────────────
    -- ep_iap_ev_result: 0=thất bại/dismiss, 1=thành công
    -- ep_iap_is_trial: 1=trial, 0=direct  ← nguồn đáng tin về purchase type
    -- ep_iap_ev_where: nơi trigger paywall
    -- ep_ipa_package_name: offering hiển thị, format sub_{trial7d|trial3d|notrial}_{week|year|month}_{price}
    iap_total_attempts_14d          Int32   COMMENT 'tổng iap_ev last 14d (any result, any where)',
    iap_failed_14d                  Int32   COMMENT 'ep_iap_ev_result=0 last 14d (intent không thành công)',
    iap_success_14d                 Int32   COMMENT 'ep_iap_ev_result=1 last 14d (tổng thành công)',
    iap_success_trial_14d           Int32   COMMENT 'result=1 AND ep_iap_is_trial=1 — trial thực sự bắt đầu',
    iap_success_direct_14d          Int32   COMMENT 'result=1 AND ep_iap_is_trial=0 — mua thẳng thành công',

    -- ── IAP attempts by trigger location (source: ep_iap_ev_where) ──────────
    -- confirmed values + success rates (2026-07-07):
    -- topbar_crown 36.7% | introduction 2.2% | home_30dayTrend 1.3% | radar_unlock_rainSnow 1.1%
    iap_from_topbar_crown_14d       Int32   COMMENT 'iap_ev WHERE ep_iap_ev_where=topbar_crown (36.7% CVR!)',
    iap_from_introduction_14d       Int32   COMMENT 'iap_ev WHERE ep_iap_ev_where=introduction',
    iap_from_home_premium_14d       Int32   COMMENT 'iap_ev WHERE ep_iap_ev_where IN (home_premiumBanner, home_pro_icon, home_30dayTrend)',
    iap_from_radar_14d              Int32   COMMENT 'iap_ev WHERE ep_iap_ev_where LIKE radar_%',
    iap_from_feature_unlock_14d     Int32   COMMENT 'iap_ev WHERE ep_iap_ev_where LIKE %unlock%',
    iap_trial_attempts_14d          Int32   COMMENT 'iap_ev WHERE ep_iap_is_trial=1 last 14d (all results)',

    -- ── IAP success by where (source: iap_ev result=1, ep_iap_ev_where) ─────
    -- top 3 where chiếm đại đa số success: introduction > open_app > topbar_crown
    iap_success_intro_14d           Int32   COMMENT 'result=1 AND where=introduction last 14d',
    iap_success_topbar_14d          Int32   COMMENT 'result=1 AND where=topbar_crown last 14d',
    iap_success_openapp_14d         Int32   COMMENT 'result=1 AND where=open_app last 14d',

    -- ── IAP success by package (source: iap_ev result=1, ep_ipa_package_name) ─
    -- package_name reflects offering shown — may differ from ep_iap_is_trial in edge cases
    -- trial7d_week: dominant (VN ฿399, TH ฿399, EU €9.95...) | year variants tách riêng
    iap_success_trial7d_week_14d    Int32   COMMENT 'result=1, package LIKE sub_trial7d_week% (weekly 7d trial offering)',
    iap_success_trial7d_year_14d    Int32   COMMENT 'result=1, package LIKE sub_trial7d_year% (yearly 7d trial offering)',
    iap_success_notrial_week_14d    Int32   COMMENT 'result=1, package LIKE sub_notrial_week% (direct weekly no-trial)',
    iap_success_notrial_year_14d    Int32   COMMENT 'result=1, package LIKE sub_notrial_year% (direct yearly no-trial)',

    -- ── Confirmed purchases (source: purchase event, Apple-confirmed) ──────────
    -- ep_revenue / ep_subscription NULL cho tất cả rows — phân loại qua product_id
    -- trial = product_id LIKE '%7day%'; direct = không có '%7day%'
    -- weekly: %.weekly.% | yearly: %.yearly.% | monthly: %.monthly.%
    purchase_14d                    Int32   COMMENT 'purchase event count last 14d (Apple-confirmed)',
    purchase_direct_14d             Int32   COMMENT 'purchase, no 7day in product_id (mua thẳng, được charge ngay)',
    purchase_trial_14d              Int32   COMMENT 'purchase, product LIKE %7day% (bắt đầu trial)',
    purchase_weekly_14d             Int32   COMMENT 'purchase, weekly product last 14d',
    purchase_yearly_14d             Int32   COMMENT 'purchase, yearly product last 14d',
    has_direct_purchase_ever        UInt8   COMMENT '1 if any confirmed direct purchase event ever (no trial)',
    has_trial_purchase_ever         UInt8   COMMENT '1 if any confirmed trial purchase event ever',

    -- ── Subscription button clicks (standalone event names) ──────────────────
    -- confirmed events + coverage last 30d:
    weekly_sub_notrial_btn_14d      Int32   COMMENT 'weekly_sub_no_trial_btn_click (18.0%)',
    weekly_sub_trial_btn_14d        Int32   COMMENT 'weekly_sub7days_trial_btn_click (10.4%)',
    yearly_sub_btn_14d              Int32   COMMENT 'yearly_sub3999_no_trial + yearly_sub3999_trial (0.9%)',
    -- derived counts
    all_sub_btn_14d                 Int32   COMMENT 'sum of all subscription button click events',
    trial_sub_btn_14d               Int32   COMMENT 'trial-type sub buttons only',
    notrial_sub_btn_14d             Int32   COMMENT 'no-trial sub buttons only',

    -- ── Paywall click_btn_ev (from click_btn_ev.click_screen_name) ───────────
    -- confirmed: subs_btn_buy (weekly/yearly/monthly) + subs_btn_buy_weekly trial + subs_btn_buy_yearly trial
    paywall_buy_btn_14d             Int32   COMMENT 'click_screen_name LIKE %subs_btn_buy% last 14d',
    paywall_trial_btn_14d           Int32   COMMENT 'subs_btn_buy_weekly/yearly + btn=trial last 14d',
    paywall_restore_btn_14d         Int32   COMMENT 'subs_btn + btn=restore last 14d',
    topbar_crown_btn_14d            Int32   COMMENT 'click_screen_name=topbar_crown (crown icon tap — 36.7% IAP CVR)',
    -- pro feature unlock buttons from screens
    pro_unlock_btn_14d              Int32   COMMENT 'click_screen_name LIKE %unlock% or %crown% (pro feature unlock attempts)',

    -- ── Buy dialog (source: buy_sub_from_dialog.ep_buy_sub_from_dialog_ev_where) ─
    -- confirmed where values: introduction (285), topbar_crown (15), open_app (21)
    dialog_buy_topbar_14d           Int32   COMMENT 'buy_sub_from_dialog WHERE where=topbar_crown',
    dialog_buy_total_14d            Int32   COMMENT 'buy_sub_from_dialog total (any where)',

    -- ── Offering shown (source: ep_presented_offering_id) ────────────────────
    -- confirmed: premium_offering (503 users main), small variants
    saw_main_offering_14d           UInt8   COMMENT '1 if saw premium_offering last 14d',
    saw_trial_offering_14d          UInt8   COMMENT '1 if saw any trial-type offering last 14d',

    -- ── Revenue history (existing subscribers / renewals) ────────────────────
    has_rc_cancellation             UInt8   COMMENT '1 if rc_cancellation event ever — churned sub',
    has_rc_expiration               UInt8   COMMENT '1 if rc_expiration event ever',
    has_rc_trial_start              UInt8   COMMENT '1 if rc_trial_start ever — started trial before',
    has_rc_billing_issue            UInt8   COMMENT '1 if rc_billing_issue event ever',

    -- ── Ad behavior (proxy for free-tier patience) ────────────────────────────
    paid_ad_14d                     Int32   COMMENT 'paid_ad_impression last 14d',
    show_ad_14d                     Int32   COMMENT 'show_ad_ev last 14d (ad shown to user)',

    -- ── App exit (frustration / session abandonment signal) ──────────────────
    app_exit_14d                    Int32   COMMENT 'app_exit_ev last 14d',

    -- ── Screen time in seconds (ep_duration on screen_view_ev) ─────────────
    -- confirmed top screens 2026-08-04 from DB: SummaryVC/HourlyVC/DailyVC/UVIndexVC/MoonPhaseVC/AqiVC
    total_screen_time_14d           Int32   COMMENT 'sum(ep_duration) all screen_view_ev last 14d (seconds)',
    core_screen_time_14d            Int32   COMMENT 'SummaryVC+weather_condition+HourlyVC+DailyVC+UVIndexVC+MoonPhaseVC+AqiVC (seconds)',
    detail_screen_time_14d          Int32   COMMENT 'HourlyTempVC+HourlyVC2+HourlyRainVC+pro+30day screens (seconds)',
    radar_screen_time_14d           Int32   COMMENT 'ep_duration on radar screens (seconds)',

    -- ── Session duration (ep_duration_sec on session_start) ─────────────────
    avg_session_sec_14d             Int32   COMMENT 'avg session duration in seconds last 14d',
    max_session_sec_14d             Int32   COMMENT 'longest session duration in seconds last 14d',

    -- ── Rate dialog response (sentiment) ──────────────────────────────────────
    rate_yes_14d                    Int32   COMMENT 'click_button_name=rate last 14d',
    rate_no_14d                     Int32   COMMENT 'click_button_name=thanks last 14d',
    rate_dialog_shown_14d           Int32   COMMENT 'show_rate_dialog_ev last 14d',

    -- ── Per-screen view counts (source: screen_view_ev.ep_screen_name) ──────────
    screen_hourly_pro_14d           Int32   DEFAULT 0 COMMENT 'hourlyDetail_pro_icon views — user hits hourly paywall',
    screen_daily_crown_14d          Int32   DEFAULT 0 COMMENT 'dailyDetail_crown views — user hits daily paywall',
    screen_settings_14d             Int32   DEFAULT 0 COMMENT 'settings-area screen visits — power user signal',

    -- ── Per-screen time on locked screens (seconds) ───────────────────────────
    hourly_pro_time_14d             Int32   DEFAULT 0 COMMENT 'ep_duration on hourlyDetail_pro_icon (seconds)',
    daily_crown_time_14d            Int32   DEFAULT 0 COMMENT 'ep_duration on dailyDetail_crown (seconds)',

    -- ── Buy-button clicks (source: click_btn_ev, by plan × intent) ───────────
    btn_yearly_trial_14d            Int32   DEFAULT 0 COMMENT 'subs_btn_buy_yearly + click_button_name=trial',
    btn_yearly_buy_14d              Int32   DEFAULT 0 COMMENT 'subs_btn_buy_yearly + click_button_name=buy',
    btn_weekly_buy_14d              Int32   DEFAULT 0 COMMENT 'subs_btn_buy_weekly + click_button_name=buy',

    -- ── Session-level co-occurrence features (source: unique_session_id) ──────
    sessions_hit_pro_screen         Int32   DEFAULT 0 COMMENT 'sessions where user viewed hourlyDetail_pro or dailyDetail_crown',
    pro_to_paywall_sessions         Int32   DEFAULT 0 COMMENT 'sessions with pro screen AND purchase intent in same session',
    pro_bounce_rate                 Float32 DEFAULT 0 COMMENT 'fraction of pro-screen sessions with no purchase intent',

    -- ── Acquisition attribution (af_attribution_received; coverage 2026-07-17+) ──
    -- traffic_source in ga4_raw has <0.1% fill — not usable as fallback
    has_attribution                 UInt8   COMMENT '1 if af_attribution_received fired on install day',
    is_organic                      UInt8   COMMENT '1 if ep_af_status=organic',
    acq_media_source                LowCardinality(String) COMMENT 'organic|google|moloco|apple_search|tiktok|paid_other|unknown',
    acq_campaign                    String  COMMENT 'ep_campaign name (empty for organic/unknown)',

    -- ── Geo & device  (source: ios_weather10_user_device_geo, latest per user) ──
    -- confirmed values 2026-07-07: 76,209 unique users, Apr 16 - Jun 30
    country                         LowCardinality(String) COMMENT 'latest country (top: Vietnam 17.6%, US 13.3%, Thailand 6.7%)',
    continent                       LowCardinality(String) COMMENT 'latest continent: Asia(53.8%) | Americas(21.5%) | Europe(18.7%)',
    language                        LowCardinality(String) COMMENT 'latest device language (e.g. en-us, vi-vn)',
    os_version                      LowCardinality(String) COMMENT 'latest iOS version (e.g. iOS 26.5, iOS 18.7.8)',
    device_model                    String  COMMENT 'latest device hardware model (e.g. iPhone14,5) — from device_hardware_model, more precise than marketing name',

    inserted_at                     DateTime DEFAULT now()
)
ENGINE = ReplacingMergeTree(inserted_at)
ORDER BY (snapshot_date, user_pseudo_id)
SETTINGS index_granularity = 8192;


-- ─────────────────────────────────────────────────────────────────────────────
-- 2. Training dataset with derived features + label
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ios_weather10.ios_weather10_user_purchase_training
(
    snapshot_date                   Date,
    user_pseudo_id                  String,
    install_date                    Date,

    -- all base features
    days_since_install              Int32,
    subscription_status             LowCardinality(String),
    user_tier                       LowCardinality(String),
    is_expired_subscriber           UInt8,
    is_trial_active                 UInt8,
    att_authorized                  UInt8,
    has_purchased_before            UInt8,
    has_trialed_before              UInt8,
    sessions_14d                    Int32,
    sessions_7d                     Int32,
    active_days_14d                 Int32,
    open_total_14d                  Int32,
    open_noti_14d                   Int32,
    screen_views_14d                Int32,
    pro_feature_views_14d           Int32,
    pro_feature_views_7d            Int32,
    daily_30day_views_14d           Int32,
    radar_views_14d                 Int32,
    sub2_views_d0                   Int32,
    sub2_views_7d                   Int32,
    sub2_views_14d                  Int32,
    sub2_views_lifetime             Int32,
    sub2_first_view_dsi             Int32,
    dlg_shows_since_install         Int32,
    iap_total_attempts_14d          Int32,
    iap_failed_14d                  Int32,
    iap_success_14d                 Int32,
    iap_success_trial_14d           Int32,
    iap_success_direct_14d          Int32,
    iap_from_topbar_crown_14d       Int32,
    iap_from_introduction_14d       Int32,
    iap_from_home_premium_14d       Int32,
    iap_from_radar_14d              Int32,
    iap_from_feature_unlock_14d     Int32,
    iap_trial_attempts_14d          Int32,
    iap_success_intro_14d           Int32,
    iap_success_topbar_14d          Int32,
    iap_success_openapp_14d         Int32,
    iap_success_trial7d_week_14d    Int32,
    iap_success_trial7d_year_14d    Int32,
    iap_success_notrial_week_14d    Int32,
    iap_success_notrial_year_14d    Int32,
    purchase_14d                    Int32,
    purchase_direct_14d             Int32,
    purchase_trial_14d              Int32,
    purchase_weekly_14d             Int32,
    purchase_yearly_14d             Int32,
    has_direct_purchase_ever        UInt8,
    has_trial_purchase_ever         UInt8,
    weekly_sub_notrial_btn_14d      Int32,
    weekly_sub_trial_btn_14d        Int32,
    yearly_sub_btn_14d              Int32,
    all_sub_btn_14d                 Int32,
    trial_sub_btn_14d               Int32,
    notrial_sub_btn_14d             Int32,
    paywall_buy_btn_14d             Int32,
    paywall_trial_btn_14d           Int32,
    paywall_restore_btn_14d         Int32,
    topbar_crown_btn_14d            Int32,
    pro_unlock_btn_14d              Int32,
    dialog_buy_topbar_14d           Int32,
    dialog_buy_total_14d            Int32,
    saw_main_offering_14d           UInt8,
    saw_trial_offering_14d          UInt8,
    has_rc_cancellation             UInt8,
    has_rc_expiration               UInt8,
    has_rc_trial_start              UInt8,
    has_rc_billing_issue            UInt8,
    paid_ad_14d                     Int32,
    show_ad_14d                     Int32,
    app_exit_14d                    Int32,
    total_screen_time_14d           Int32,
    core_screen_time_14d            Int32,
    detail_screen_time_14d          Int32,
    radar_screen_time_14d           Int32,
    avg_session_sec_14d             Int32,
    max_session_sec_14d             Int32,
    rate_yes_14d                    Int32,
    rate_no_14d                     Int32,
    rate_dialog_shown_14d           Int32,
    screen_hourly_pro_14d           Int32,
    screen_daily_crown_14d          Int32,
    screen_settings_14d             Int32,
    hourly_pro_time_14d             Int32,
    daily_crown_time_14d            Int32,
    btn_yearly_trial_14d            Int32,
    btn_yearly_buy_14d              Int32,
    btn_weekly_buy_14d              Int32,
    sessions_hit_pro_screen         Int32,
    pro_to_paywall_sessions         Int32,
    pro_bounce_rate                 Float32,
    has_attribution                 UInt8,
    is_organic                      UInt8,
    acq_media_source                LowCardinality(String),
    acq_campaign                    String,

    -- geo & device derived
    ios_major_version               Int32    COMMENT 'iOS major version number',
    device_generation               Int32    COMMENT 'iPhone generation number (0 if not iPhone)',
    is_pro_model                    UInt8    COMMENT '1 if Pro/Plus/Max device',
    is_high_end_device              UInt8    COMMENT '1 if device_generation >= 13',
    is_high_purchase_market         UInt8    COMMENT '1 if US/UK/EU/JP/AU/SG high-income market',
    is_western_market               UInt8    COMMENT '1 if Americas/Europe/Oceania',
    is_english_language             UInt8    COMMENT '1 if device language starts with en',

    -- behavioral derived
    log_days_since_install          Float32  COMMENT 'log1p(days_since_install)',
    sessions_7d_14d_ratio           Float32  COMMENT 'trend: sessions_7d/sessions_14d',
    paywall_per_session             Float32  COMMENT 'sub2_views_14d / sessions_14d',
    paywall_views_7d_14d_ratio      Float32  COMMENT 'trend: sub2_views_7d/sub2_views_14d',
    paywall_views_per_day           Float32  COMMENT 'sub2_views_lifetime / days_since_install',
    paywall_first_view_speed        Float32  COMMENT '1/(sub2_first_view_dsi+1), 0 if never saw paywall',
    pro_views_per_session           Float32  COMMENT 'pro_feature_views_14d / sessions_14d',
    pro_feature_7d_14d_ratio        Float32  COMMENT 'pro_feature_views_7d / pro_feature_views_14d',
    sub_btn_per_session             Float32  COMMENT 'all_sub_btn_14d / sessions_14d',
    trial_preference                Float32  COMMENT 'trial_sub_btn_14d / all_sub_btn_14d',
    yearly_preference               Float32  COMMENT 'yearly_sub_btn_14d / all_sub_btn_14d',
    high_intent_iap_rate            Float32  COMMENT 'iap_from_topbar_crown / iap_total_attempts',
    has_high_intent_trigger         UInt8    COMMENT '1 if topbar_crown iap or btn > 0',
    feature_unlock_attempts         Int32    COMMENT 'iap_from_feature_unlock + pro_unlock_btn',
    paywall_funnel_depth            Float32  COMMENT 'weighted: topbar*10+crown*8+buybtn*5+iap*3+subbtn*2+views*1',
    iap_failure_rate                Float32  COMMENT 'iap_failed_14d / iap_total_attempts_14d',
    rate_sentiment                  Float32  COMMENT 'rate_yes / (rate_yes+rate_no)',
    noti_open_rate                  Float32  COMMENT 'open_noti_14d / open_total_14d',
    repurchase_candidate            UInt8    COMMENT '1 if expired/cancelled/expired/purchased_before',

    -- ad exposure derived
    screens_per_session             Float32  COMMENT 'screen_views_14d / sessions_14d',
    ad_exposure_intensity           Float32  COMMENT 'show_ad_14d / sessions_14d',
    high_exposure_nonbuyer          UInt8    COMMENT '1 if show_ad>=10 AND iap_total_attempts=0',

    -- screen time derived
    detail_screen_time_ratio        Float32  COMMENT 'detail_screen_time_14d / total_screen_time_14d',

    -- label
    will_pay_7d                     UInt8    COMMENT '1 if RC purchase event in next 7d',

    inserted_at                     DateTime DEFAULT now()
)
ENGINE = ReplacingMergeTree(inserted_at)
ORDER BY (snapshot_date, user_pseudo_id)
SETTINGS index_granularity = 8192;


-- ─────────────────────────────────────────────────────────────────────────────
-- Migration: ADD COLUMN cho bảng features_v2 đã tồn tại (2026-08-04)
-- Chạy một lần trên server khi bảng đã tạo trước đó
-- ─────────────────────────────────────────────────────────────────────────────
ALTER TABLE ios_weather10.ios_weather10_user_purchase_features_v2
    ADD COLUMN IF NOT EXISTS show_ad_14d            Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS app_exit_14d           Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS total_screen_time_14d  Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS core_screen_time_14d   Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS detail_screen_time_14d Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS radar_screen_time_14d  Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS avg_session_sec_14d    Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS max_session_sec_14d    Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS has_attribution        UInt8   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS is_organic             UInt8   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS acq_media_source       LowCardinality(String) DEFAULT 'unknown',
    ADD COLUMN IF NOT EXISTS acq_campaign           String  DEFAULT '';


-- ─────────────────────────────────────────────────────────────────────────────
-- Migration: ADD COLUMN per-screen + session features (2026-08-05)
-- Chạy một lần; backfill bằng cách re-run build_feature_mart.py cho date range cũ
-- ─────────────────────────────────────────────────────────────────────────────
ALTER TABLE ios_weather10.ios_weather10_user_purchase_features_v2
    ADD COLUMN IF NOT EXISTS screen_hourly_pro_14d  Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS screen_daily_crown_14d Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS screen_settings_14d    Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS hourly_pro_time_14d    Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS daily_crown_time_14d   Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS btn_yearly_trial_14d   Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS btn_yearly_buy_14d     Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS btn_weekly_buy_14d     Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS sessions_hit_pro_screen  Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS pro_to_paywall_sessions  Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS pro_bounce_rate          Float32 DEFAULT 0;

ALTER TABLE ios_weather10.ios_weather10_user_purchase_training
    ADD COLUMN IF NOT EXISTS screen_hourly_pro_14d  Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS screen_daily_crown_14d Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS screen_settings_14d    Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS hourly_pro_time_14d    Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS daily_crown_time_14d   Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS btn_yearly_trial_14d   Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS btn_yearly_buy_14d     Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS btn_weekly_buy_14d     Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS sessions_hit_pro_screen  Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS pro_to_paywall_sessions  Int32   DEFAULT 0,
    ADD COLUMN IF NOT EXISTS pro_bounce_rate          Float32 DEFAULT 0;


-- ─────────────────────────────────────────────────────────────────────────────
-- 3. Daily prediction output
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ios_weather10.ios_weather10_user_purchase_prediction
(
    prediction_date                 Date,
    user_pseudo_id                  String,
    install_date                    Date,
    days_since_install              Int32,
    subscription_status             LowCardinality(String),
    user_tier                       LowCardinality(String),
    purchase_score                  Float32  COMMENT 'P(purchase in next 7d), 0-1',
    risk_tier                       LowCardinality(String) COMMENT 'cold/warm/hot/very_hot',
    top_intent_signal               String   COMMENT 'primary purchase driver from SHAP',
    recommended_action              String   COMMENT 'action derived from top SHAP feature',
    model_version                   String,
    inserted_at                     DateTime DEFAULT now()
)
ENGINE = ReplacingMergeTree(inserted_at)
ORDER BY (prediction_date, user_pseudo_id)
SETTINGS index_granularity = 8192;


-- ─────────────────────────────────────────────────────────────────────────────
-- 4. Per-user SHAP top-3
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ios_weather10.ios_weather10_user_purchase_shap
(
    prediction_date                 Date,
    user_pseudo_id                  String,
    rank                            UInt8    COMMENT '1=most influential',
    feature_name                    String,
    feature_value                   Float32,
    shap_value                      Float32  COMMENT 'positive = increases purchase probability',
    inserted_at                     DateTime DEFAULT now()
)
ENGINE = ReplacingMergeTree(inserted_at)
ORDER BY (prediction_date, user_pseudo_id, rank)
SETTINGS index_granularity = 8192;


-- ─────────────────────────────────────────────────────────────────────────────
-- 5. D0 dismiss-button decisions log (River model, added 2026-09-03)
--
-- Every /v1/dismiss-button-decision call (both experiment arms) writes one row
-- here — feeds two consumers:
--   (a) the delayed-label learner task (dag_ios_weather10_purchase_daily.py):
--       finds rows >= DISMISS_LABEL_DELAY_DAYS old with learned=0, resolves
--       will_pay_7d, calls learn_one() on the persisted River model, then
--       re-inserts the row with learned=1/label/learned_at set.
--   (b) later lift measurement (analysis/measure_lift.py-style), comparing
--       model vs. holdout experiment_group outcomes.
--
-- Logs the EXACT feature vector the client reported at decision time (not a
-- server-reconstructed one) — this pipeline has already been bitten once by
-- train/serve skew (D0 scoring bug, 2026-08-05); avoid a repeat by learning
-- on precisely what was scored. Insert-only (ReplacingMergeTree), matching
-- the no-UPDATE convention already used for every other table above — the
-- learner task "updates" a row by re-inserting it with learned=1.
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ios_weather10.ios_weather10_dismiss_button_decisions_log
(
    decision_date            Date     COMMENT 'calendar date of the decision — label-window anchor',
    decision_ts               DateTime COMMENT 'exact time of the decision request',
    user_pseudo_id             String,

    -- ── Feature vector exactly as reported by the client (see
    -- features/feature_engineering.py D0_DISMISS_FEATURE_COLS — current as
    -- of 2026-09-04, after removing 5 columns verified 100% redundant with
    -- others below via correlation analysis, and 5 columns verified
    -- near-zero-signal at this decision point; see feature_engineering.py's
    -- comments for the full history). The live production table carries
    -- extra legacy columns from that history (has_intro_step,
    -- has_permission_step, n_onboarding_steps_seen, n_session_start_events,
    -- has_app_exit, attribution_resolved, is_organic, has_purchased_before,
    -- has_trialed_before, is_western_market) added via ALTER TABLE, kept
    -- rather than dropped to avoid destroying historical rows — this
    -- CREATE TABLE only matches the CURRENT feature set for a fresh
    -- environment. ─────────────────────────────────────────────────────────
    onboarding_duration_sec   Float32,
    n_user_engagement_events  Int32,
    total_engagement_ms       Float32  COMMENT 'sum(engagement_time) before ob_done',
    time_on_permission_sec    Float32  COMMENT 'ob_done_ts minus first onboarding_step ep_step_name=permission',
    ios_major_version         Int32,
    device_generation         Int32,
    is_pro_model              UInt8,
    is_high_end_device        UInt8,
    has_clicked_any_button    UInt8,
    att_status                LowCardinality(String) COMMENT 'authorized|denied|restricted|notDetermined|not_resolved',
    acq_media_source          LowCardinality(String) COMMENT 'organic|google|moloco|apple_search|tiktok|paid_other|unknown',
    sub_continent             LowCardinality(String) COMMENT 'geo.sub_continent, e.g. Southeast Asia — replaces continent (strict refinement, Cramer V=1.000)',
    market_tier               LowCardinality(String) COMMENT 'high|medium|low|unknown, 115-country 3-tier income classification — replaces is_high_purchase_market',
    last_clicked_button       LowCardinality(String) COMMENT 'most recent ep_click_btn_ev_name before ob_done, or none',
    permission_status         LowCardinality(String) COMMENT 'up_allow_permission: noti_location|location|noti|none',
    language                  LowCardinality(String) COMMENT 'device.language locale, e.g. vi-vn — replaces is_english_language',

    -- ── Decision output ──────────────────────────────────────────────────
    score                     Float32  COMMENT 'is_lost model predict_proba_one(True) — primary decision score',
    will_pay_score            Nullable(Float32) COMMENT 'will_pay_7d filter model score — NULL if filter model not loaded or not evaluated (is_lost already said no)',
    show_dismiss_button       UInt8,
    threshold_used            Float32,
    model_version             String,
    experiment_group          LowCardinality(String) COMMENT 'model|holdout — analysis.experiment.experiment_group()',

    -- ── Delayed-label feedback loop bookkeeping ──────────────────────────
    learned                   UInt8    DEFAULT 0 COMMENT 'idempotency flag for the is_lost learner task (91d delay)',
    learned_willpay           UInt8    DEFAULT 0 COMMENT 'idempotency flag for the will_pay_7d filter learner task (8d delay) — separate from learned above since the two models resolve at different speeds',
    label                     Nullable(UInt8) COMMENT 'resolved will_pay_7d, filled in by the learner task',
    learned_at                Nullable(DateTime),

    inserted_at               DateTime DEFAULT now()
)
ENGINE = ReplacingMergeTree(inserted_at)
ORDER BY (decision_date, user_pseudo_id)
SETTINGS index_granularity = 8192;
