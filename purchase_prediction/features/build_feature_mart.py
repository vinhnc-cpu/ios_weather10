"""
Build purchase prediction feature mart: 1 row = 1 user × 1 snapshot_date (D0).

Cohort: non-premium active users (up_user_tier != 'premium' OR subscription_status != 'active').
Includes expired subscribers as re-purchase candidates.

All column names and values confirmed via DB queries 2026-07-07:
  - ep_iap_ev_where values + success rates
  - ep_iap_ev_result type: String (cast with toString())
  - ep_iap_is_trial values: '0' | '1' (String)
  - ep_ipa_package_name format: sub_{trial7d|trial3d|notrial}_{week|year|month}_{price}
  - ep_product_id: Apple product ID for purchase event classification
  - ep_presented_offering_id main value: 'premium_offering'
  - ep_nums_dlg_show_since_install type: Int64
  - up_subscription_status: none | expired | active
  - up_user_tier: free | trial | premium
  - ep_att_value: authorized | denied | restricted | notDetermined
  - subs screen (ep_screen_name='subs') = subscription MANAGEMENT screen (post-purchase)
  - SubscribeOpVC2 (ga4_raw firebase_screen_class) = real paywall (83.7% of users)

Usage:
  python build_feature_mart.py --date 2026-07-06
  python build_feature_mart.py --date-range 2026-05-25 2026-06-28
"""
import argparse
from datetime import date, timedelta
import sys, os
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import (
    CH_HOST, CH_PORT, CH_USER, CH_PASSWORD,
    SOURCE_TABLE, MART_FEATURE_TABLE,
    FEATURE_WINDOW_DAYS,
)


def get_client():
    return Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD,
                  settings={"use_client_time_zone": True})


FEATURE_SQL = """
INSERT INTO {mart_table} (
    snapshot_date, user_pseudo_id, install_date, days_since_install, days_since_last_session,
    subscription_status, user_tier, is_expired_subscriber, is_trial_active,
    att_authorized, has_purchased_before, has_trialed_before,
    sessions_14d, sessions_7d, active_days_14d, open_total_14d, open_noti_14d,
    screen_views_14d,
    pro_feature_views_14d, pro_feature_views_7d, daily_30day_views_14d, radar_views_14d,
    sub2_views_d0, sub2_views_7d, sub2_views_14d, sub2_views_lifetime, sub2_first_view_dsi,
    dlg_shows_since_install,
    iap_total_attempts_14d, iap_failed_14d, iap_success_14d, iap_success_trial_14d, iap_success_direct_14d,
    iap_from_topbar_crown_14d, iap_from_introduction_14d, iap_from_home_premium_14d,
    iap_from_radar_14d, iap_from_feature_unlock_14d, iap_trial_attempts_14d,
    iap_success_intro_14d, iap_success_topbar_14d, iap_success_openapp_14d,
    iap_success_trial7d_week_14d, iap_success_trial7d_year_14d,
    iap_success_notrial_week_14d, iap_success_notrial_year_14d,
    purchase_14d, purchase_direct_14d, purchase_trial_14d, purchase_weekly_14d, purchase_yearly_14d,
    has_direct_purchase_ever, has_trial_purchase_ever,
    weekly_sub_notrial_btn_14d, weekly_sub_trial_btn_14d, yearly_sub_btn_14d,
    all_sub_btn_14d, trial_sub_btn_14d, notrial_sub_btn_14d,
    paywall_buy_btn_14d, paywall_trial_btn_14d, paywall_restore_btn_14d,
    topbar_crown_btn_14d, pro_unlock_btn_14d,
    dialog_buy_topbar_14d, dialog_buy_total_14d,
    saw_main_offering_14d, saw_trial_offering_14d,
    has_rc_cancellation, has_rc_expiration, has_rc_trial_start, has_rc_billing_issue,
    paid_ad_14d, show_ad_14d, app_exit_14d,
    total_screen_time_14d, core_screen_time_14d, detail_screen_time_14d, radar_screen_time_14d,
    avg_session_sec_14d, max_session_sec_14d,
    rate_yes_14d, rate_no_14d, rate_dialog_shown_14d,
    screen_hourly_pro_14d, screen_daily_crown_14d, screen_settings_14d,
    hourly_pro_time_14d, daily_crown_time_14d,
    btn_yearly_trial_14d, btn_yearly_buy_14d, btn_weekly_buy_14d,
    sessions_hit_pro_screen, pro_to_paywall_sessions, pro_bounce_rate,
    has_attribution, is_organic, acq_media_source, acq_campaign,
    country, continent, language, os_version, device_model, inserted_at
)
WITH
-- Install dates: first_open if present, else earliest known event
install_dates AS (
    SELECT
        user_pseudo_id,
        if(minIf(event_date, event_name = 'first_open') > toDate('1970-01-01'),
           minIf(event_date, event_name = 'first_open'),
           min(event_date)) AS install_date
    FROM {source}
    GROUP BY user_pseudo_id
),
-- Cohort: non-premium user active trong 90 ngày gần nhất (không bắt buộc có session
-- ĐÚNG snapshot_date nữa — 2026-08-06, để user dormant/mở app không liền mạch vẫn được
-- chấm điểm mỗi ngày, sẵn sàng show paywall phù hợp ngay khi họ mở lại app).
-- last_session_date dùng để tính days_since_last_session bên dưới.
active_d0 AS (
    SELECT
        user_pseudo_id,
        max(event_date) AS last_session_date
    FROM {source}
    WHERE event_name = 'session_start'
      AND event_date BETWEEN toDate('{snapshot_date}') - 90 AND toDate('{snapshot_date}')
    GROUP BY user_pseudo_id
),
-- User properties: giá trị MỚI NHẤT ĐÃ BIẾT tính đến snapshot_date (lookback, không
-- yêu cầu có event đúng ngày snapshot — quan trọng cho user dormant không có event
-- hôm nay, nếu không sẽ bị coalesce sai thành 'free'/'none' dù thực ra đã từng sub).
user_props AS (
    SELECT
        user_pseudo_id,
        argMax(up_subscription_status, event_timestamp) AS subscription_status,
        argMax(up_user_tier, event_timestamp)           AS user_tier,
        argMax(ep_att_value, event_timestamp)           AS att_value,
        argMax(ep_user_purchase_already, event_timestamp) AS purchase_already,
        argMax(ep_user_trial_already, event_timestamp)    AS trial_already,
        toInt32(max(ep_nums_dlg_show_since_install))    AS dlg_shows
    FROM {source}
    WHERE event_date <= toDate('{snapshot_date}')
      AND user_pseudo_id IN (SELECT user_pseudo_id FROM active_d0)
    GROUP BY user_pseudo_id
),
-- Exclude confirmed active premium users (they already paid)
non_premium AS (
    SELECT user_pseudo_id
    FROM active_d0
    WHERE user_pseudo_id NOT IN (
        SELECT user_pseudo_id FROM user_props
        WHERE user_tier = 'premium' AND subscription_status = 'active'
    )
),
-- Feature window: [D0-14, D0-1]
window_events AS (
    SELECT
        user_pseudo_id,
        unique_session_id,
        event_name,
        event_date,
        open_app_from_ev_location,
        ep_screen_name,
        click_screen_name,
        click_button_name,
        ep_iap_ev_where,
        ep_iap_ev_result,
        ep_iap_is_trial,
        ep_ipa_package_name,
        ep_presented_offering_id,
        ep_product_id,
        ep_buy_sub_from_dialog_ev_where,
        ep_duration,
        ep_duration_sec
    FROM {source}
    WHERE event_date BETWEEN toDate('{snapshot_date}') - {window}
                         AND toDate('{snapshot_date}') - 1
      AND user_pseudo_id IN (SELECT user_pseudo_id FROM non_premium)
),
-- Geo & device: latest known value per user, đọc trực tiếp từ bảng raw
-- (không qua bảng trung gian ios_weather10_user_device_geo nữa — bỏ bước insert riêng)
geo AS (
    SELECT
        user_pseudo_id,
        argMax(geo.country, event_timestamp)                     AS country,
        argMax(geo.continent, event_timestamp)                   AS continent,
        argMax(device.language, event_timestamp)                 AS language,
        argMax(device.operating_system_version, event_timestamp) AS os_version,
        argMax(device.mobile_os_hardware_model, event_timestamp) AS device_model
    FROM ios_weather10.ios_weather10_ga4_raw
    WHERE event_date <= toDate('{snapshot_date}')
      AND user_pseudo_id IN (SELECT user_pseudo_id FROM non_premium)
    GROUP BY user_pseudo_id
),
-- Lifetime events for subs_mgmt views, RC events, and purchase history
lifetime_events AS (
    SELECT
        user_pseudo_id,
        event_name,
        ep_screen_name,
        ep_product_id
    FROM {source}
    WHERE user_pseudo_id IN (SELECT user_pseudo_id FROM non_premium)
      AND event_date <= toDate('{snapshot_date}') - 1
),
-- SubscribeOpVC2 views from ga4_raw (real paywall, 83.7% of users see it)
-- separate from subs screen (subscription management, only 12.1% = converted users)
sub2_raw AS (
    SELECT
        r.user_pseudo_id,
        r.event_date
    FROM ios_weather10.ios_weather10_ga4_raw r
    WHERE r.event_name = 'screen_view'
      AND arrayFirst(x -> x.key = 'firebase_screen_class', r.event_params).value.string_value = 'SubscribeOpVC2'
      AND r.user_pseudo_id IN (SELECT user_pseudo_id FROM non_premium)
      AND r.event_date <= toDate('{snapshot_date}')
),
sub2_agg AS (
    SELECT
        s.user_pseudo_id,
        countIf(s.event_date = i.install_date)                                  AS sub2_views_d0,
        countIf(s.event_date >= toDate('{snapshot_date}') - 7
                AND s.event_date < toDate('{snapshot_date}'))                   AS sub2_views_7d,
        countIf(s.event_date >= toDate('{snapshot_date}') - {window}
                AND s.event_date < toDate('{snapshot_date}'))                   AS sub2_views_14d,
        count()                                                                  AS sub2_views_lifetime,
        toInt32(min(dateDiff('day', i.install_date, s.event_date)))             AS sub2_first_view_dsi
    FROM sub2_raw s
    JOIN install_dates i ON s.user_pseudo_id = i.user_pseudo_id
    GROUP BY s.user_pseudo_id
),
-- Aggregate window features
agg AS (
    SELECT
        user_pseudo_id,

        -- ── SESSION & ENGAGEMENT ─────────────────────────────────────────────
        countIf(event_name = 'session_start') AS sessions_14d,
        countIf(event_name = 'session_start'
                AND event_date >= toDate('{snapshot_date}') - 7) AS sessions_7d,
        uniqExactIf(event_date, event_name = 'session_start') AS active_days_14d,
        countIf(event_name = 'open_app_from_ev') AS open_total_14d,
        countIf(event_name = 'open_app_from_ev'
                AND open_app_from_ev_location IN ('noti_ongoing','noti_tomorrow','noti_daily')
        ) AS open_noti_14d,
        countIf(event_name = 'screen_view_ev') AS screen_views_14d,

        -- ── PRO FEATURE SCREEN VIEWS ─────────────────────────────────────────
        countIf(event_name = 'screen_view_ev'
                AND ep_screen_name IN ('hourlyDetail_pro_icon', 'dailyDetail_crown')
        ) AS pro_feature_views_14d,
        countIf(event_name = 'screen_view_ev'
                AND ep_screen_name IN ('hourlyDetail_pro_icon', 'dailyDetail_crown')
                AND event_date >= toDate('{snapshot_date}') - 7
        ) AS pro_feature_views_7d,
        countIf(event_name = 'screen_view_ev'
                AND ep_screen_name IN ('Daily30DayVC','DetailItem30DayChartVC','ThirtyDaysCalendarVC','DayVC2')
        ) AS daily_30day_views_14d,
        countIf(event_name = 'screen_view_ev'
                AND (ep_screen_name LIKE '%adar%' OR ep_screen_name LIKE '%radar%')
        ) AS radar_views_14d,

        -- ── IAP ATTEMPTS — tổng hợp ──────────────────────────────────────────
        countIf(event_name = 'iap_ev') AS iap_total_attempts_14d,
        countIf(event_name = 'iap_ev'
                AND toString(ep_iap_ev_result) = '0') AS iap_failed_14d,
        countIf(event_name = 'iap_ev'
                AND toString(ep_iap_ev_result) = '1') AS iap_success_14d,
        countIf(event_name = 'iap_ev'
                AND toString(ep_iap_ev_result) = '1'
                AND ep_iap_is_trial = '1') AS iap_success_trial_14d,
        countIf(event_name = 'iap_ev'
                AND toString(ep_iap_ev_result) = '1'
                AND ep_iap_is_trial = '0') AS iap_success_direct_14d,

        -- ── IAP ATTEMPTS BY TRIGGER LOCATION ─────────────────────────────────
        countIf(event_name = 'iap_ev'
                AND ep_iap_ev_where = 'topbar_crown'
        ) AS iap_from_topbar_crown_14d,
        countIf(event_name = 'iap_ev'
                AND ep_iap_ev_where = 'introduction'
        ) AS iap_from_introduction_14d,
        countIf(event_name = 'iap_ev'
                AND ep_iap_ev_where IN ('home_premiumBanner','home_pro_icon','home_30dayTrend',
                                        'home_favorite_aqi','home_favorite_moonphase',
                                        'home_unlock_aqi','home_unlock_moonphase',
                                        'home_detail_moonphase','home_detail_aqi')
        ) AS iap_from_home_premium_14d,
        countIf(event_name = 'iap_ev'
                AND ep_iap_ev_where LIKE 'radar_%'
        ) AS iap_from_radar_14d,
        countIf(event_name = 'iap_ev'
                AND ep_iap_ev_where LIKE '%unlock%'
        ) AS iap_from_feature_unlock_14d,
        countIf(event_name = 'iap_ev'
                AND ep_iap_is_trial = '1') AS iap_trial_attempts_14d,

        -- ── IAP SUCCESS BY WHERE ──────────────────────────────────────────────
        countIf(event_name = 'iap_ev'
                AND toString(ep_iap_ev_result) = '1'
                AND ep_iap_ev_where = 'introduction') AS iap_success_intro_14d,
        countIf(event_name = 'iap_ev'
                AND toString(ep_iap_ev_result) = '1'
                AND ep_iap_ev_where = 'topbar_crown') AS iap_success_topbar_14d,
        countIf(event_name = 'iap_ev'
                AND toString(ep_iap_ev_result) = '1'
                AND ep_iap_ev_where = 'open_app') AS iap_success_openapp_14d,

        -- ── IAP SUCCESS BY PACKAGE ────────────────────────────────────────────
        -- ep_ipa_package_name format: sub_{{trial7d|trial3d|notrial}}_{{week|year|month}}_{{price}}
        countIf(event_name = 'iap_ev'
                AND toString(ep_iap_ev_result) = '1'
                AND ep_ipa_package_name LIKE 'sub_trial7d_week%') AS iap_success_trial7d_week_14d,
        countIf(event_name = 'iap_ev'
                AND toString(ep_iap_ev_result) = '1'
                AND ep_ipa_package_name LIKE 'sub_trial7d_year%') AS iap_success_trial7d_year_14d,
        countIf(event_name = 'iap_ev'
                AND toString(ep_iap_ev_result) = '1'
                AND ep_ipa_package_name LIKE 'sub_notrial_week%') AS iap_success_notrial_week_14d,
        countIf(event_name = 'iap_ev'
                AND toString(ep_iap_ev_result) = '1'
                AND ep_ipa_package_name LIKE 'sub_notrial_year%') AS iap_success_notrial_year_14d,

        -- ── PURCHASE EVENTS (Apple-confirmed) ────────────────────────────────
        -- ep_revenue / ep_subscription NULL — classify by ep_product_id
        -- trial: product_id LIKE '%7day%'; weekly: LIKE '%.weekly.%'; yearly: LIKE '%.yearly.%'
        countIf(event_name = 'purchase') AS purchase_14d,
        countIf(event_name = 'purchase'
                AND ep_product_id NOT LIKE '%7day%') AS purchase_direct_14d,
        countIf(event_name = 'purchase'
                AND ep_product_id LIKE '%7day%') AS purchase_trial_14d,
        countIf(event_name = 'purchase'
                AND ep_product_id LIKE '%.weekly.%') AS purchase_weekly_14d,
        countIf(event_name = 'purchase'
                AND ep_product_id LIKE '%.yearly.%') AS purchase_yearly_14d,

        -- ── SUBSCRIPTION BUTTON CLICK EVENTS ─────────────────────────────────
        countIf(event_name = 'weekly_sub_no_trial_btn_click')   AS weekly_sub_notrial_btn_14d,
        countIf(event_name = 'weekly_sub7days_trial_btn_click') AS weekly_sub_trial_btn_14d,
        countIf(event_name IN ('yearly_sub3999_no_trial_btn_click',
                               'yearly_sub3999_trial_btn_click')) AS yearly_sub_btn_14d,
        countIf(event_name IN ('total_sub_no_trial_btn_click','weekly_sub_no_trial_btn_click',
                               'total_sub_trial_btn_click','weekly_sub7days_trial_btn_click',
                               'yearly_sub3999_no_trial_btn_click','yearly_sub3999_trial_btn_click')
        ) AS all_sub_btn_14d,
        countIf(event_name IN ('total_sub_trial_btn_click','weekly_sub7days_trial_btn_click',
                               'yearly_sub3999_trial_btn_click')
        ) AS trial_sub_btn_14d,
        countIf(event_name IN ('total_sub_no_trial_btn_click','weekly_sub_no_trial_btn_click',
                               'yearly_sub3999_no_trial_btn_click')
        ) AS notrial_sub_btn_14d,

        -- ── CLICK_BTN_EV — PAYWALL BUTTONS ───────────────────────────────────
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name LIKE '%subs_btn_buy%'
        ) AS paywall_buy_btn_14d,
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name IN ('subs_btn_buy_weekly','subs_btn_buy_yearly')
                AND click_button_name = 'trial'
        ) AS paywall_trial_btn_14d,
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name = 'subs_btn'
                AND click_button_name = 'restore'
        ) AS paywall_restore_btn_14d,
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name LIKE '%topbar_crown%'
        ) AS topbar_crown_btn_14d,
        countIf(event_name = 'click_btn_ev'
                AND (click_screen_name LIKE '%crown%'
                  OR click_screen_name LIKE '%unlock%'
                  OR click_screen_name LIKE '%pro_icon%')
        ) AS pro_unlock_btn_14d,

        -- ── BUY FROM DIALOG ───────────────────────────────────────────────────
        countIf(event_name = 'buy_sub_from_dialog'
                AND ep_buy_sub_from_dialog_ev_where = 'topbar_crown'
        ) AS dialog_buy_topbar_14d,
        countIf(event_name = 'buy_sub_from_dialog') AS dialog_buy_total_14d,

        -- ── OFFERING SHOWN ────────────────────────────────────────────────────
        toUInt8(maxIf(1, ep_presented_offering_id = 'premium_offering') = 1) AS saw_main_offering_14d,
        toUInt8(maxIf(1, ep_presented_offering_id LIKE '%trial%'
                         OR ep_presented_offering_id LIKE '%notify%') = 1) AS saw_trial_offering_14d,

        -- ── AD BEHAVIOR ──────────────────────────────────────────────────────
        countIf(event_name = 'paid_ad_impression') AS paid_ad_14d,
        countIf(event_name = 'show_ad_ev') AS show_ad_14d,

        -- ── APP EXIT ─────────────────────────────────────────────────────────
        countIf(event_name = 'app_exit_ev') AS app_exit_14d,

        -- ── SCREEN TIME (ep_duration = seconds on this screen) ──────────────────
        -- confirmed top screens 2026-08-04: SummaryVC/weather_condition/HourlyVC/DailyVC/
        --   UVIndexVC/MoonPhaseVC/AqiVC each ~200k views (main scrollable cards, avg ~117s)
        --   HourlyTempVC/HourlyVC2/HourlyRainPrecipitationVC = detail drill-downs (avg 15-59s)
        toUInt32(sumIf(ep_duration,
                       event_name = 'screen_view_ev'))                           AS total_screen_time_14d,
        toUInt32(sumIf(ep_duration,
                       event_name = 'screen_view_ev'
                       AND ep_screen_name IN (
                           'SummaryVC', 'weather_condition',
                           'HourlyVC',  'DailyVC',
                           'UVIndexVC', 'MoonPhaseVC', 'AqiVC'
                       )))                                                        AS core_screen_time_14d,
        toUInt32(sumIf(ep_duration,
                       event_name = 'screen_view_ev'
                       AND ep_screen_name IN (
                           'HourlyTempVC', 'HourlyVC2', 'HourlyRainPrecipitationVC',
                           'hourlyDetail_pro_icon', 'dailyDetail_crown',
                           'Daily30DayVC', 'DetailItem30DayChartVC',
                           'ThirtyDaysCalendarVC', 'DayVC2'
                       )))                                                        AS detail_screen_time_14d,
        toUInt32(sumIf(ep_duration,
                       event_name = 'screen_view_ev'
                       AND (ep_screen_name LIKE '%adar%'
                            OR ep_screen_name LIKE '%radar%')))                  AS radar_screen_time_14d,

        -- ── SESSION DURATION (ep_duration_sec = total seconds of the session) ──
        toUInt32(avgIf(ep_duration_sec,
                       event_name = 'session_start'
                       AND ep_duration_sec > 0))                                  AS avg_session_sec_14d,
        toUInt32(maxIf(ep_duration_sec,
                       event_name = 'session_start'))                             AS max_session_sec_14d,

        -- ── RATE DIALOG SENTIMENT ─────────────────────────────────────────────
        countIf(event_name = 'click_btn_ev' AND click_button_name = 'rate') AS rate_yes_14d,
        countIf(event_name = 'click_btn_ev' AND click_button_name = 'thanks') AS rate_no_14d,
        countIf(event_name = 'show_rate_dialog_ev') AS rate_dialog_shown_14d,

        -- ── PER-SCREEN VIEW COUNTS ────────────────────────────────────────────
        -- Pro-gated screens: user đang cố xem nội dung bị lock
        countIf(event_name = 'screen_view_ev'
                AND ep_screen_name = 'hourlyDetail_pro_icon'
        ) AS screen_hourly_pro_14d,
        countIf(event_name = 'screen_view_ev'
                AND ep_screen_name = 'dailyDetail_crown'
        ) AS screen_daily_crown_14d,
        -- Settings screens: power user signal
        countIf(event_name = 'screen_view_ev'
                AND ep_screen_name IN ('notification','unit_settings','icon_setting',
                                       'widget_setting','customize')
        ) AS screen_settings_14d,

        -- ── PER-SCREEN TIME (seconds từ ep_duration) ─────────────────────────
        -- Thời gian nhìn màn hình bị block: cao = frustrated hoặc genuinely interested
        toUInt32(sumIf(ep_duration,
                       event_name = 'screen_view_ev'
                       AND ep_screen_name = 'hourlyDetail_pro_icon')) AS hourly_pro_time_14d,
        toUInt32(sumIf(ep_duration,
                       event_name = 'screen_view_ev'
                       AND ep_screen_name = 'dailyDetail_crown'))     AS daily_crown_time_14d,

        -- ── BUTTON CLICKS — YEARLY vs WEEKLY INTENT ──────────────────────────
        -- Tách yearly/weekly để model phân biệt LTV intent
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name LIKE '%subs_btn_buy_yearly%'
                AND click_button_name = 'trial'
        ) AS btn_yearly_trial_14d,
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name LIKE '%subs_btn_buy_yearly%'
                AND click_button_name = 'buy'
        ) AS btn_yearly_buy_14d,
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name LIKE '%subs_btn_buy_weekly%'
                AND click_button_name = 'buy'
        ) AS btn_weekly_buy_14d

    FROM window_events
    GROUP BY user_pseudo_id
),
-- ── SESSION-LEVEL AGGREGATION ─────────────────────────────────────────────────
-- Dùng unique_session_id để detect co-occurrence trong cùng session
-- Bỏ qua rows NULL session_id (~1.7% events không có session info)
session_level AS (
    SELECT
        user_pseudo_id,
        unique_session_id,
        -- Flag: session này có màn hình pro bị lock không?
        maxIf(1, event_name = 'screen_view_ev'
                 AND ep_screen_name IN ('hourlyDetail_pro_icon','dailyDetail_crown')
        ) AS had_pro_screen,
        -- Flag: session này có purchase intent không?
        -- (iap_ev hoặc sub button clicks hoặc paywall button clicks)
        maxIf(1,
            event_name IN (
                'iap_ev',
                'total_sub_no_trial_btn_click','weekly_sub_no_trial_btn_click',
                'total_sub_trial_btn_click','weekly_sub7days_trial_btn_click',
                'yearly_sub3999_no_trial_btn_click','yearly_sub3999_trial_btn_click'
            ) OR (event_name = 'click_btn_ev'
                  AND (click_screen_name LIKE '%subs_btn_buy%'
                    OR click_screen_name LIKE '%topbar_crown%'))
        ) AS had_purchase_intent
    FROM window_events
    WHERE unique_session_id IS NOT NULL
    GROUP BY user_pseudo_id, unique_session_id
),
session_agg AS (
    SELECT
        user_pseudo_id,
        -- Số session có ít nhất 1 pro screen bị lock
        countIf(had_pro_screen = 1)                                    AS sessions_hit_pro_screen,
        -- Số session có cả pro screen VÀ purchase intent (funnel completion)
        countIf(had_pro_screen = 1 AND had_purchase_intent = 1)        AS pro_to_paywall_sessions,
        -- Tỷ lệ session thấy pro screen nhưng không có action gì (bounce)
        if(countIf(had_pro_screen = 1) > 0,
           round(toFloat32(countIf(had_pro_screen = 1 AND had_purchase_intent = 0))
                 / countIf(had_pro_screen = 1), 4),
           toFloat32(0))                                               AS pro_bounce_rate
    FROM session_level
    GROUP BY user_pseudo_id
),
-- Acquisition attribution: af_attribution_received fires once at install (not on session day)
-- Coverage: 2026-07-17+ (AF SDK integrated from that date)
-- No date restriction — user installs on any past date; we look across all history.
-- Users without AF event get is_organic=0, acq_media_source='unknown' (via coalesce below).
attr AS (
    SELECT
        user_pseudo_id,
        toUInt8(1)                                                                AS has_attribution,
        toUInt8(maxIf(1, ep_af_status = 'organic'))                              AS is_organic,
        argMax(multiIf(
            ep_af_status    = 'organic',             'organic',
            ep_media_source = 'googleadwords_int',   'google',
            ep_media_source = 'moloco_int',          'moloco',
            ep_media_source = 'Apple Search Ads',    'apple_search',
            ep_media_source = 'tiktokglobal_int',    'tiktok',
            ep_media_source != '' AND ep_media_source != 'NA', ep_media_source,
            'paid_other'
        ), event_timestamp)                                                       AS acq_media_source,
        argMax(if(ep_campaign != '' AND ep_campaign != 'NA', ep_campaign, ''),
               event_timestamp)                                                   AS acq_campaign
    FROM {source}
    WHERE event_name = 'af_attribution_received'
      AND user_pseudo_id IN (SELECT user_pseudo_id FROM non_premium)
    GROUP BY user_pseudo_id
),
-- Lifetime aggregates: subs_mgmt screen, RC events, purchase history
lifetime_agg AS (
    SELECT
        user_pseudo_id,
        toUInt8(countIf(event_name = 'rc_cancellation') > 0) AS has_rc_cancellation,
        toUInt8(countIf(event_name = 'rc_expiration') > 0)   AS has_rc_expiration,
        toUInt8(countIf(event_name = 'rc_trial_start') > 0)  AS has_rc_trial_start,
        toUInt8(countIf(event_name = 'rc_billing_issue') > 0) AS has_rc_billing_issue,
        toUInt8(countIf(event_name = 'purchase'
                        AND ep_product_id NOT LIKE '%7day%') > 0) AS has_direct_purchase_ever,
        toUInt8(countIf(event_name = 'purchase'
                        AND ep_product_id LIKE '%7day%') > 0) AS has_trial_purchase_ever
    FROM lifetime_events
    GROUP BY user_pseudo_id
)
SELECT
    toDate('{snapshot_date}')                                       AS snapshot_date,
    d.user_pseudo_id,
    if(i.install_date > toDate('1970-01-01'), i.install_date,
       toDate('{snapshot_date}'))                                   AS install_date,
    toInt32(dateDiff('day',
        if(i.install_date > toDate('1970-01-01'), i.install_date, toDate('{snapshot_date}')),
        toDate('{snapshot_date}')
    ))                                                              AS days_since_install,
    toInt32(dateDiff('day', ad0.last_session_date, toDate('{snapshot_date}'))) AS days_since_last_session,
    coalesce(p.subscription_status, 'none')                         AS subscription_status,
    coalesce(p.user_tier, 'free')                                   AS user_tier,
    if(p.subscription_status = 'expired', 1, 0)                    AS is_expired_subscriber,
    if(p.user_tier = 'trial' AND p.subscription_status = 'active', 1, 0) AS is_trial_active,
    if(p.att_value = 'authorized', 1, 0)                            AS att_authorized,
    if(toString(p.purchase_already) = '1', 1, 0)                    AS has_purchased_before,
    if(toString(p.trial_already) = '1', 1, 0)                       AS has_trialed_before,

    -- session & engagement
    coalesce(a.sessions_14d, 0)                 AS sessions_14d,
    coalesce(a.sessions_7d, 0)                  AS sessions_7d,
    coalesce(a.active_days_14d, 0)              AS active_days_14d,
    coalesce(a.open_total_14d, 0)               AS open_total_14d,
    coalesce(a.open_noti_14d, 0)                AS open_noti_14d,
    coalesce(a.screen_views_14d, 0)             AS screen_views_14d,

    -- pro feature views
    coalesce(a.pro_feature_views_14d, 0)        AS pro_feature_views_14d,
    coalesce(a.pro_feature_views_7d, 0)         AS pro_feature_views_7d,
    coalesce(a.daily_30day_views_14d, 0)        AS daily_30day_views_14d,
    coalesce(a.radar_views_14d, 0)              AS radar_views_14d,

    -- SubscribeOpVC2 paywall views (from ga4_raw)
    coalesce(s2.sub2_views_d0, 0)               AS sub2_views_d0,
    coalesce(s2.sub2_views_7d, 0)               AS sub2_views_7d,
    coalesce(s2.sub2_views_14d, 0)              AS sub2_views_14d,
    coalesce(s2.sub2_views_lifetime, 0)         AS sub2_views_lifetime,
    coalesce(s2.sub2_first_view_dsi, -1)        AS sub2_first_view_dsi,

    -- paywall dialog exposure
    coalesce(p.dlg_shows, 0)                    AS dlg_shows_since_install,

    -- iap attempts
    coalesce(a.iap_total_attempts_14d, 0)       AS iap_total_attempts_14d,
    coalesce(a.iap_failed_14d, 0)               AS iap_failed_14d,
    coalesce(a.iap_success_14d, 0)              AS iap_success_14d,
    coalesce(a.iap_success_trial_14d, 0)        AS iap_success_trial_14d,
    coalesce(a.iap_success_direct_14d, 0)       AS iap_success_direct_14d,

    -- iap by trigger location
    coalesce(a.iap_from_topbar_crown_14d, 0)    AS iap_from_topbar_crown_14d,
    coalesce(a.iap_from_introduction_14d, 0)    AS iap_from_introduction_14d,
    coalesce(a.iap_from_home_premium_14d, 0)    AS iap_from_home_premium_14d,
    coalesce(a.iap_from_radar_14d, 0)           AS iap_from_radar_14d,
    coalesce(a.iap_from_feature_unlock_14d, 0)  AS iap_from_feature_unlock_14d,
    coalesce(a.iap_trial_attempts_14d, 0)       AS iap_trial_attempts_14d,

    -- iap success by where
    coalesce(a.iap_success_intro_14d, 0)        AS iap_success_intro_14d,
    coalesce(a.iap_success_topbar_14d, 0)       AS iap_success_topbar_14d,
    coalesce(a.iap_success_openapp_14d, 0)      AS iap_success_openapp_14d,

    -- iap success by package
    coalesce(a.iap_success_trial7d_week_14d, 0) AS iap_success_trial7d_week_14d,
    coalesce(a.iap_success_trial7d_year_14d, 0) AS iap_success_trial7d_year_14d,
    coalesce(a.iap_success_notrial_week_14d, 0) AS iap_success_notrial_week_14d,
    coalesce(a.iap_success_notrial_year_14d, 0) AS iap_success_notrial_year_14d,

    -- purchase events (Apple-confirmed)
    coalesce(a.purchase_14d, 0)                 AS purchase_14d,
    coalesce(a.purchase_direct_14d, 0)          AS purchase_direct_14d,
    coalesce(a.purchase_trial_14d, 0)           AS purchase_trial_14d,
    coalesce(a.purchase_weekly_14d, 0)          AS purchase_weekly_14d,
    coalesce(a.purchase_yearly_14d, 0)          AS purchase_yearly_14d,
    coalesce(l.has_direct_purchase_ever, 0)     AS has_direct_purchase_ever,
    coalesce(l.has_trial_purchase_ever, 0)      AS has_trial_purchase_ever,

    -- subscription button clicks
    coalesce(a.weekly_sub_notrial_btn_14d, 0)   AS weekly_sub_notrial_btn_14d,
    coalesce(a.weekly_sub_trial_btn_14d, 0)     AS weekly_sub_trial_btn_14d,
    coalesce(a.yearly_sub_btn_14d, 0)           AS yearly_sub_btn_14d,
    coalesce(a.all_sub_btn_14d, 0)              AS all_sub_btn_14d,
    coalesce(a.trial_sub_btn_14d, 0)            AS trial_sub_btn_14d,
    coalesce(a.notrial_sub_btn_14d, 0)          AS notrial_sub_btn_14d,

    -- paywall buttons (click_btn_ev)
    coalesce(a.paywall_buy_btn_14d, 0)          AS paywall_buy_btn_14d,
    coalesce(a.paywall_trial_btn_14d, 0)        AS paywall_trial_btn_14d,
    coalesce(a.paywall_restore_btn_14d, 0)      AS paywall_restore_btn_14d,
    coalesce(a.topbar_crown_btn_14d, 0)         AS topbar_crown_btn_14d,
    coalesce(a.pro_unlock_btn_14d, 0)           AS pro_unlock_btn_14d,

    -- buy dialog
    coalesce(a.dialog_buy_topbar_14d, 0)        AS dialog_buy_topbar_14d,
    coalesce(a.dialog_buy_total_14d, 0)         AS dialog_buy_total_14d,

    -- offering shown
    coalesce(a.saw_main_offering_14d, 0)        AS saw_main_offering_14d,
    coalesce(a.saw_trial_offering_14d, 0)       AS saw_trial_offering_14d,

    -- RC events (lifetime)
    coalesce(l.has_rc_cancellation, 0)          AS has_rc_cancellation,
    coalesce(l.has_rc_expiration, 0)            AS has_rc_expiration,
    coalesce(l.has_rc_trial_start, 0)           AS has_rc_trial_start,
    coalesce(l.has_rc_billing_issue, 0)         AS has_rc_billing_issue,

    -- ad behavior
    coalesce(a.paid_ad_14d, 0)                  AS paid_ad_14d,
    coalesce(a.show_ad_14d, 0)                  AS show_ad_14d,

    -- app exit
    coalesce(a.app_exit_14d, 0)                 AS app_exit_14d,

    -- screen time (seconds, from ep_duration per screen_view_ev)
    coalesce(a.total_screen_time_14d, 0)        AS total_screen_time_14d,
    coalesce(a.core_screen_time_14d, 0)         AS core_screen_time_14d,
    coalesce(a.detail_screen_time_14d, 0)       AS detail_screen_time_14d,
    coalesce(a.radar_screen_time_14d, 0)        AS radar_screen_time_14d,

    -- session duration (seconds, from ep_duration_sec on session_start)
    coalesce(a.avg_session_sec_14d, 0)          AS avg_session_sec_14d,
    coalesce(a.max_session_sec_14d, 0)          AS max_session_sec_14d,

    -- rate dialog
    coalesce(a.rate_yes_14d, 0)                 AS rate_yes_14d,
    coalesce(a.rate_no_14d, 0)                  AS rate_no_14d,
    coalesce(a.rate_dialog_shown_14d, 0)        AS rate_dialog_shown_14d,

    -- per-screen view counts
    coalesce(a.screen_hourly_pro_14d, 0)        AS screen_hourly_pro_14d,
    coalesce(a.screen_daily_crown_14d, 0)       AS screen_daily_crown_14d,
    coalesce(a.screen_settings_14d, 0)          AS screen_settings_14d,

    -- per-screen time (seconds)
    coalesce(a.hourly_pro_time_14d, 0)          AS hourly_pro_time_14d,
    coalesce(a.daily_crown_time_14d, 0)         AS daily_crown_time_14d,

    -- button clicks — yearly vs weekly intent
    coalesce(a.btn_yearly_trial_14d, 0)         AS btn_yearly_trial_14d,
    coalesce(a.btn_yearly_buy_14d, 0)           AS btn_yearly_buy_14d,
    coalesce(a.btn_weekly_buy_14d, 0)           AS btn_weekly_buy_14d,

    -- session-level features
    coalesce(sa.sessions_hit_pro_screen, 0)     AS sessions_hit_pro_screen,
    coalesce(sa.pro_to_paywall_sessions, 0)     AS pro_to_paywall_sessions,
    coalesce(sa.pro_bounce_rate, toFloat32(0))  AS pro_bounce_rate,

    -- acquisition attribution (af_attribution_received; coverage 2026-07-17+)
    coalesce(at.has_attribution, 0)                                    AS has_attribution,
    coalesce(at.is_organic, 0)                                         AS is_organic,
    if(at.acq_media_source != '', at.acq_media_source, 'unknown')      AS acq_media_source,
    coalesce(at.acq_campaign, '')                                       AS acq_campaign,

    -- geo & device
    coalesce(g.country, '')      AS country,
    coalesce(g.continent, '')    AS continent,
    coalesce(g.language, '')     AS language,
    coalesce(g.os_version, '')   AS os_version,
    coalesce(g.device_model, '') AS device_model,
    now()                        AS inserted_at

FROM non_premium d
LEFT JOIN active_d0      ad0 ON d.user_pseudo_id = ad0.user_pseudo_id
LEFT JOIN install_dates  i  ON d.user_pseudo_id = i.user_pseudo_id
LEFT JOIN agg            a  ON d.user_pseudo_id = a.user_pseudo_id
LEFT JOIN session_agg    sa ON d.user_pseudo_id = sa.user_pseudo_id
LEFT JOIN lifetime_agg   l  ON d.user_pseudo_id = l.user_pseudo_id
LEFT JOIN user_props     p  ON d.user_pseudo_id = p.user_pseudo_id
LEFT JOIN geo            g  ON d.user_pseudo_id = g.user_pseudo_id
LEFT JOIN sub2_agg       s2 ON d.user_pseudo_id = s2.user_pseudo_id
LEFT JOIN attr           at ON d.user_pseudo_id = at.user_pseudo_id
"""


def build_for_date(client: Client, snapshot_date: date):
    sql = FEATURE_SQL.format(
        mart_table=MART_FEATURE_TABLE,
        source=SOURCE_TABLE,
        snapshot_date=snapshot_date.isoformat(),
        window=FEATURE_WINDOW_DAYS,
    )
    client.execute(sql)
    count = client.execute(
        f"SELECT count() FROM {MART_FEATURE_TABLE} FINAL WHERE snapshot_date = toDate('{snapshot_date}')"
    )[0][0]
    print(f"[{snapshot_date}] inserted {count:,} rows")


def main():
    parser = argparse.ArgumentParser()
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--date", help="YYYY-MM-DD")
    grp.add_argument("--date-range", nargs=2, metavar=("START", "END"))
    args = parser.parse_args()

    client = get_client()
    if args.date:
        dates = [date.fromisoformat(args.date)]
    else:
        start = date.fromisoformat(args.date_range[0])
        end   = date.fromisoformat(args.date_range[1])
        dates = [start + timedelta(days=i) for i in range((end - start).days + 1)]

    for d in dates:
        build_for_date(client, d)


if __name__ == "__main__":
    main()
