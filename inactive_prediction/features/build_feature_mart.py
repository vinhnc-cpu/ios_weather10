"""
Build feature mart: 1 row = 1 user × 1 snapshot_date (D0).

All event names, column names, button values, and screen names confirmed from DB:
  - event names: SELECT DISTINCT event_name (2026-07-07)
  - click_button_name: SELECT DISTINCT click_button_name WHERE event_name='click_btn_ev'
  - click_screen_name: SELECT click_screen_name, click_button_name GROUP BY ...
  - ep_screen_name: SELECT DISTINCT ep_screen_name WHERE event_name='screen_view_ev'
  - open_app_from_ev_location: SELECT DISTINCT open_app_from_ev_location
  - ep_iap_ev_result: {0=fail, 1=success}

Usage:
  python build_feature_mart.py --date 2026-07-06
  python build_feature_mart.py --date-range 2026-05-25 2026-06-28
"""
import argparse
from datetime import date, timedelta
import sys
import os
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import (
    CH_HOST, CH_PORT, CH_USER, CH_PASSWORD,
    SOURCE_TABLE, MART_FEATURE_TABLE,
    FEATURE_WINDOW_DAYS,
)


def get_client():
    return Client(
        host=CH_HOST, port=CH_PORT,
        user=CH_USER, password=CH_PASSWORD,
        settings={"use_client_time_zone": True},
    )


FEATURE_SQL = """
INSERT INTO {mart_table}
WITH
-- Install dates via first_open only — no fallback.
-- Users without first_open in staging (installed before Apr 15) are excluded downstream.
install_dates AS (
    SELECT
        user_pseudo_id,
        minIf(event_date, event_name = 'first_open') AS install_date
    FROM {source}
    GROUP BY user_pseudo_id
    HAVING install_date > toDate('1970-01-01')
),
-- Population: users with a session on D0 AND a verified install date (first_open in staging).
-- Excludes users who installed before our data window (no first_open available).
active_d0 AS (
    SELECT DISTINCT s.user_pseudo_id
    FROM {source} s
    INNER JOIN install_dates i ON s.user_pseudo_id = i.user_pseudo_id
    WHERE s.event_name = 'session_start'
      AND s.event_date = toDate('{snapshot_date}')
),
-- 14-day feature window: [D0-14, D0-1] — excludes D0 to prevent label leakage.
window_events AS (
    SELECT
        user_pseudo_id,
        event_name,
        event_date,
        open_app_from_ev_location,
        ep_screen_name,
        click_screen_name,
        click_button_name,
        ep_iap_ev_result
    FROM {source}
    WHERE event_date BETWEEN toDate('{snapshot_date}') - {window}
                         AND toDate('{snapshot_date}') - 1
      AND user_pseudo_id IN (SELECT user_pseudo_id FROM active_d0)
),
-- Aggregate all features per user
agg AS (
    SELECT
        user_pseudo_id,

        -- ── SESSION ACTIVITY ─────────────────────────────────────────────────
        -- source: session_start, coverage 97.8%
        countIf(event_name = 'session_start') AS sessions_14d,
        countIf(event_name = 'session_start'
                AND event_date >= toDate('{snapshot_date}') - 7) AS sessions_7d,
        uniqExact(if(event_name = 'session_start', event_date, NULL)) AS active_days_14d,
        uniqExact(if(event_name = 'session_start'
                     AND event_date >= toDate('{snapshot_date}') - 7,
                     event_date, NULL)) AS active_days_7d,

        -- ── APP OPEN SOURCE ──────────────────────────────────────────────────
        -- source: open_app_from_ev.open_app_from_ev_location, coverage 97.3%
        -- confirmed values: app_icon, noti_ongoing, noti_tomorrow, noti_daily, widget, other
        countIf(event_name = 'open_app_from_ev') AS open_total_14d,
        countIf(event_name = 'open_app_from_ev'
                AND open_app_from_ev_location = 'app_icon') AS open_app_icon_14d,
        countIf(event_name = 'open_app_from_ev'
                AND open_app_from_ev_location IN ('noti_ongoing', 'noti_tomorrow', 'noti_daily')) AS open_noti_14d,
        countIf(event_name = 'open_app_from_ev'
                AND open_app_from_ev_location = 'widget') AS open_widget_14d,

        -- ── SCREEN VIEWS — TOTAL ─────────────────────────────────────────────
        -- source: screen_view_ev, coverage 74.9%
        countIf(event_name = 'screen_view_ev') AS screen_views_14d,
        uniqExact(if(event_name = 'screen_view_ev', ep_screen_name, NULL)) AS distinct_screens_14d,

        -- ── SCREEN VIEWS — GROUPED BY CONTENT CATEGORY ───────────────────────
        -- Core weather screens (32K users each ≈ 98% of actives)
        countIf(event_name = 'screen_view_ev'
                AND ep_screen_name IN ('SummaryVC', 'weather_condition', 'HourlyVC', 'DailyVC')
        ) AS weather_main_views_14d,

        -- Hourly deep-dive (5K users = engaged segment)
        countIf(event_name = 'screen_view_ev'
                AND ep_screen_name IN ('HourlyTempVC', 'HourlyVC2', 'HourlyRainPrecipitationVC',
                                       'OneHourDetailVC', 'HourlyChartVC')
        ) AS hourly_detail_views_14d,

        -- Daily deep-dive (996-2467 users = highly engaged)
        countIf(event_name = 'screen_view_ev'
                AND ep_screen_name IN ('DailyRainPrecipitationVC', 'RainSnowDetailVC',
                                       'Daily30DayVC', 'DetailItem30DayChartVC',
                                       'DailyVC2', 'ThirtyDaysCalendarVC')
        ) AS daily_detail_views_14d,

        -- Extra weather info (UV, AQI, moon, sunrise)
        countIf(event_name = 'screen_view_ev'
                AND ep_screen_name IN ('UVIndexVC', 'UVIndexDetailVC', 'MoonPhaseVC',
                                       'AqiVC', 'SunriseSunsetDetailVC', 'AqiRankingVC',
                                       'MoonPhaseCalendarVC', 'InfoMoonPhaseVC',
                                       'HourlyAQIVC', 'DailyAQIVC', 'AQIInfoVC')
        ) AS extra_weather_views_14d,

        -- Pro/premium-gated content (paywalled features)
        countIf(event_name = 'screen_view_ev'
                AND ep_screen_name IN ('hourlyDetail_pro_icon', 'dailyDetail_crown')
        ) AS pro_feature_views_14d,

        -- Paywall screen
        countIf(event_name = 'screen_view_ev'
                AND ep_screen_name = 'subs'
        ) AS paywall_views_14d,

        -- Onboarding screens (higher in new-user churners)
        countIf(event_name = 'screen_view_ev'
                AND ep_screen_name IN ('IntroduceMainVC', 'IntroduceVC', 'PermissionVC')
        ) AS onboarding_views_14d,

        -- Settings screens (personalization = retention signal)
        countIf(event_name = 'screen_view_ev'
                AND ep_screen_name IN ('unit_settings', 'icon_setting', 'notification',
                                       'notification_time', 'widget_setting', 'customize')
        ) AS settings_views_14d,

        -- Location management screen
        countIf(event_name = 'screen_view_ev'
                AND ep_screen_name = 'edit_location'
        ) AS location_edit_views_14d,

        -- ── BUTTON CLICKS — PAYWALL FUNNEL ───────────────────────────────────
        -- All subscription buy attempts (any screen with subs_btn_buy)
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name LIKE '%subs_btn_buy%'
        ) AS paywall_buy_btn_14d,

        -- Trial taps specifically (subs_btn_buy_weekly trial | subs_btn_buy_yearly trial)
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name IN ('subs_btn_buy_weekly', 'subs_btn_buy_yearly')
                AND click_button_name = 'trial'
        ) AS paywall_trial_btn_14d,

        -- Restore purchase button
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name = 'subs_btn'
                AND click_button_name = 'restore'
        ) AS paywall_restore_btn_14d,

        -- ── BUTTON CLICKS — WEATHER CONTENT EXPLORATION ──────────────────────
        -- Daily forecast list items (28K events — primary engagement action)
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name = 'weather_btn_daily'
                AND click_button_name = 'item'
        ) AS daily_item_clicks_14d,

        -- Daily detail expansion (2.3K events)
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name = 'weather_btn_daily'
                AND click_button_name = 'detail'
        ) AS daily_detail_clicks_14d,

        -- Hourly forecast list items (6.6K events)
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name = 'weather_btn_hourly'
                AND click_button_name = 'item'
        ) AS hourly_item_clicks_14d,

        -- Hourly detail expansion (4.7K events)
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name = 'weather_btn_hourly'
                AND click_button_name = 'detail'
        ) AS hourly_detail_clicks_14d,

        -- UV index detail (1.9K events)
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name = 'weather_btn_uvIndex'
                AND click_button_name = 'detail'
        ) AS uvindex_detail_clicks_14d,

        -- Radar overlay toggles (rain/wind/clouds/rh/pressure/temp layers)
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name = 'radar_crown_full_radar_btn_overlay'
        ) AS radar_overlay_clicks_14d,

        -- "Show more" in daily detail (curiosity signal)
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name = 'daily_detail_btn_show'
                AND click_button_name = 'more'
        ) AS daily_show_more_clicks_14d,

        -- ── BUTTON CLICKS — LOCATION MANAGEMENT ──────────────────────────────
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name = 'edit_location_btn_add'
                AND click_button_name = 'location'
        ) AS add_location_clicks_14d,

        countIf(event_name = 'click_btn_ev'
                AND click_screen_name LIKE 'edit_location_btn_delete%'
        ) AS delete_location_clicks_14d,

        -- ── BUTTON CLICKS — SETTINGS ─────────────────────────────────────────
        -- Save settings (10.8K events — completes a settings change session)
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name = 'unit_settings_btn'
                AND click_button_name = 'ok'
        ) AS settings_ok_clicks_14d,

        -- Unit preference changes (temp/wind/pressure/precipitation/aqi)
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name LIKE 'unit_settings_btn_change_%'
        ) AS settings_change_clicks_14d,

        -- ── BUTTON CLICKS — RATE DIALOG ──────────────────────────────────────
        -- Agreed to rate (positive sentiment signal)
        countIf(event_name = 'click_btn_ev'
                AND click_button_name = 'rate'
        ) AS rate_yes_clicks_14d,

        -- Declined to rate (click_button_name='thanks' comes from *_rate_btn_no screens)
        countIf(event_name = 'click_btn_ev'
                AND click_button_name = 'thanks'
        ) AS rate_no_clicks_14d,

        -- Deferred rating
        countIf(event_name = 'click_btn_ev'
                AND click_button_name = 'later'
        ) AS rate_later_clicks_14d,

        -- ── BUTTON CLICKS — NAVIGATION & MENU ────────────────────────────────
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name LIKE 'left_menu_btn%'
        ) AS left_menu_clicks_14d,

        -- Notification toggle (notification_btn_change_noti → on|off)
        countIf(event_name = 'click_btn_ev'
                AND click_screen_name LIKE 'notification_btn_change_noti%'
        ) AS noti_toggle_clicks_14d,

        -- ── AD BEHAVIOR ──────────────────────────────────────────────────────
        -- paid_ad_impression coverage 15.5%, signal: retained 1.17 vs inactive 0.25
        countIf(event_name = 'paid_ad_impression') AS paid_ad_14d,

        -- ── SUBSCRIPTION INTENT EVENTS (standalone event names) ───────────────
        -- These are separate events from the click_btn_ev button clicks above
        countIf(event_name IN (
            'total_sub_no_trial_btn_click', 'weekly_sub_no_trial_btn_click',
            'total_sub_trial_btn_click', 'weekly_sub7days_trial_btn_click'
        )) AS sub_event_clicks_14d,

        -- ── IAP FUNNEL ───────────────────────────────────────────────────────
        -- ep_iap_ev_result: 0=fail (22786 events), 1=success (381 events)
        countIf(event_name = 'iap_ev') AS iap_attempts_14d,
        countIf(event_name = 'iap_ev' AND toString(ep_iap_ev_result) = '1') AS iap_success_14d,

        -- ── SHOW RATE DIALOG EVENT ────────────────────────────────────────────
        countIf(event_name = 'show_rate_dialog_ev') AS rate_dialog_shown_14d,

        -- ── ONBOARDING EVENTS ─────────────────────────────────────────────────
        -- Higher count in inactive users = new-user churn signal
        countIf(event_name = 'onboarding_step') AS onboarding_steps_14d,

        -- ── BUY FROM DIALOG ───────────────────────────────────────────────────
        -- User tapped buy on a soft dialog (introduction, open_app, topbar_crown, feature gates)
        -- Distinct from iap_ev: this fires when user taps the dialog buy button, before IAP flow
        countIf(event_name = 'buy_sub_from_dialog') AS buy_sub_from_dialog_14d

    FROM window_events
    GROUP BY user_pseudo_id
),
-- User properties on D0 (most recent value per user)
user_props AS (
    SELECT
        user_pseudo_id,
        argMax(up_subscription_status, event_timestamp) AS subscription_status,
        argMax(up_allow_notification, event_timestamp)  AS allow_notification
    FROM {source}
    WHERE event_date = toDate('{snapshot_date}')
      AND user_pseudo_id IN (SELECT user_pseudo_id FROM active_d0)
    GROUP BY user_pseudo_id
),
-- Geo & device: latest row per user from ios_weather10_user_device_geo
-- argMax because table has 1 row per user per day
geo AS (
    SELECT
        user_pseudo_id,
        argMax(country, event_date)    AS country,
        argMax(continent, event_date)  AS continent,
        argMax(language, event_date)   AS language,
        argMax(os_version, event_date) AS os_version,
        argMax(device_model, event_date) AS device_model
    FROM ios_weather10.ios_weather10_user_device_geo
    WHERE event_date <= toDate('{snapshot_date}')
      AND user_pseudo_id IN (SELECT user_pseudo_id FROM active_d0)
    GROUP BY user_pseudo_id
)
SELECT
    toDate('{snapshot_date}')                                       AS snapshot_date,
    d.user_pseudo_id,
    if(i.install_date > toDate('1970-01-01'), i.install_date, toDate('{snapshot_date}')) AS install_date,
    toInt32(dateDiff('day',
        if(i.install_date > toDate('1970-01-01'), i.install_date, toDate('{snapshot_date}')),
        toDate('{snapshot_date}')
    ))                                                              AS days_since_install,
    coalesce(a.sessions_14d, 0)             AS sessions_14d,
    coalesce(a.sessions_7d, 0)              AS sessions_7d,
    coalesce(a.active_days_14d, 0)          AS active_days_14d,
    coalesce(a.active_days_7d, 0)           AS active_days_7d,
    coalesce(a.open_total_14d, 0)           AS open_total_14d,
    coalesce(a.open_app_icon_14d, 0)        AS open_app_icon_14d,
    coalesce(a.open_noti_14d, 0)            AS open_noti_14d,
    coalesce(a.open_widget_14d, 0)          AS open_widget_14d,
    coalesce(a.screen_views_14d, 0)         AS screen_views_14d,
    coalesce(a.distinct_screens_14d, 0)     AS distinct_screens_14d,
    coalesce(a.weather_main_views_14d, 0)   AS weather_main_views_14d,
    coalesce(a.hourly_detail_views_14d, 0)  AS hourly_detail_views_14d,
    coalesce(a.daily_detail_views_14d, 0)   AS daily_detail_views_14d,
    coalesce(a.extra_weather_views_14d, 0)  AS extra_weather_views_14d,
    coalesce(a.pro_feature_views_14d, 0)    AS pro_feature_views_14d,
    coalesce(a.paywall_views_14d, 0)        AS paywall_views_14d,
    coalesce(a.onboarding_views_14d, 0)     AS onboarding_views_14d,
    coalesce(a.settings_views_14d, 0)       AS settings_views_14d,
    coalesce(a.location_edit_views_14d, 0)  AS location_edit_views_14d,
    coalesce(a.paywall_buy_btn_14d, 0)      AS paywall_buy_btn_14d,
    coalesce(a.paywall_trial_btn_14d, 0)    AS paywall_trial_btn_14d,
    coalesce(a.paywall_restore_btn_14d, 0)  AS paywall_restore_btn_14d,
    coalesce(a.daily_item_clicks_14d, 0)    AS daily_item_clicks_14d,
    coalesce(a.daily_detail_clicks_14d, 0)  AS daily_detail_clicks_14d,
    coalesce(a.hourly_item_clicks_14d, 0)   AS hourly_item_clicks_14d,
    coalesce(a.hourly_detail_clicks_14d, 0) AS hourly_detail_clicks_14d,
    coalesce(a.uvindex_detail_clicks_14d, 0) AS uvindex_detail_clicks_14d,
    coalesce(a.radar_overlay_clicks_14d, 0) AS radar_overlay_clicks_14d,
    coalesce(a.daily_show_more_clicks_14d, 0) AS daily_show_more_clicks_14d,
    coalesce(a.add_location_clicks_14d, 0)  AS add_location_clicks_14d,
    coalesce(a.delete_location_clicks_14d, 0) AS delete_location_clicks_14d,
    coalesce(a.settings_ok_clicks_14d, 0)   AS settings_ok_clicks_14d,
    coalesce(a.settings_change_clicks_14d, 0) AS settings_change_clicks_14d,
    coalesce(a.rate_yes_clicks_14d, 0)      AS rate_yes_clicks_14d,
    coalesce(a.rate_no_clicks_14d, 0)       AS rate_no_clicks_14d,
    coalesce(a.rate_later_clicks_14d, 0)    AS rate_later_clicks_14d,
    coalesce(a.left_menu_clicks_14d, 0)     AS left_menu_clicks_14d,
    coalesce(a.noti_toggle_clicks_14d, 0)   AS noti_toggle_clicks_14d,
    coalesce(a.paid_ad_14d, 0)              AS paid_ad_14d,
    coalesce(a.sub_event_clicks_14d, 0)     AS sub_event_clicks_14d,
    coalesce(a.iap_attempts_14d, 0)         AS iap_attempts_14d,
    coalesce(a.iap_success_14d, 0)          AS iap_success_14d,
    coalesce(a.rate_dialog_shown_14d, 0)    AS rate_dialog_shown_14d,
    coalesce(a.onboarding_steps_14d, 0)     AS onboarding_steps_14d,
    coalesce(a.buy_sub_from_dialog_14d, 0)  AS buy_sub_from_dialog_14d,
    coalesce(p.subscription_status, '')     AS subscription_status,
    if(p.allow_notification = 'noti', 1, 0) AS has_notification_perm,
    -- ── Geo & device ────────────────────────────────────────────────────────
    coalesce(g.country, '')      AS country,
    coalesce(g.continent, '')    AS continent,
    coalesce(g.language, '')     AS language,
    coalesce(g.os_version, '')   AS os_version,
    coalesce(g.device_model, '') AS device_model,
    now()                        AS inserted_at
FROM active_d0 d
LEFT JOIN install_dates  i ON d.user_pseudo_id = i.user_pseudo_id
LEFT JOIN agg            a ON d.user_pseudo_id = a.user_pseudo_id
LEFT JOIN user_props     p ON d.user_pseudo_id = p.user_pseudo_id
LEFT JOIN geo            g ON d.user_pseudo_id = g.user_pseudo_id
"""


def build_for_date(client: Client, snapshot_date: date):
    # Delete stale rows for this date before inserting fresh data.
    # mutations_sync=1 waits for the DELETE to finish before proceeding.
    client.execute(
        f"ALTER TABLE {MART_FEATURE_TABLE} DELETE WHERE snapshot_date = toDate('{snapshot_date}')",
        settings={"mutations_sync": 1},
    )
    sql = FEATURE_SQL.format(
        mart_table=MART_FEATURE_TABLE,
        source=SOURCE_TABLE,
        snapshot_date=snapshot_date.isoformat(),
        window=FEATURE_WINDOW_DAYS,
    )
    client.execute(sql)
    count = client.execute(
        f"SELECT count() FROM {MART_FEATURE_TABLE} WHERE snapshot_date = toDate('{snapshot_date}')"
    )[0][0]
    print(f"[{snapshot_date}] inserted {count:,} rows")


def main():
    parser = argparse.ArgumentParser()
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--date", help="single snapshot date YYYY-MM-DD")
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
