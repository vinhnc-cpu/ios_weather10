# CONFIRMED SCHEMA
_Last updated: 2026-07-07 (DB exploration session)_

## Source Tables

| Table | Rows | Role |
|---|---|---|
| `ios_weather10.ios_weather10_ga4_staging_flat` | 15.31M | **SOURCE_TABLE** — all events |
| `ios_weather10.ios_weather10_user_device_geo` | 400.9K | User device/geo reference |

## Key Events

| Variable | Value | Verified by |
|---|---|---|
| `INSTALL_EVENT` | `first_open` | 26,706/26,718 events on day-0 per user |
| `SESSION_EVENT` | `session_start` | 605K events, 76K users (last 60d) |

## Inactive Threshold

**INACTIVE_THRESHOLD = 7 days**

**Rationale:** Session gap distribution (90-day window):
- 1-day gap: 48.45% of all gaps
- 2-day gap: 15.64%
- 7-day gap: **2.19%** — tail begins here
- 14-day gap: 0.62%

Weather apps are daily-use products. A 7-day gap occurs in only 2.19% of normal re-open patterns; beyond this, the user is almost certainly no longer habitually using the app. Confirmed by behavior analysis: retained users average 7.38 sessions/14d vs 1.86 for users who later go inactive.

## CONFIRMED_FEATURES

_Coverage = % of active users (last 30d) who have the event. Signal = difference in inactive rate between has/hasn't._

| Feature | Source Event/Column | Coverage | Inactive Signal |
|---|---|---|---|
| `sessions_14d` | `session_start` | 97.8% | **Strong**: 7.38 vs 1.86 (4x) |
| `sessions_7d` | `session_start` | 97.8% | Trend indicator |
| `active_days_14d` | `session_start` | 97.8% | Distinct days active |
| `active_days_7d` | `session_start` | 97.8% | Trend indicator |
| `open_total_14d` | `open_app_from_ev` | 97.3% | **Strong**: 10.25 vs 2.79 (3.7x) |
| `open_noti_14d` | `open_app_from_ev` + `open_app_from_ev_location IN (noti_*)` | 97.3% | Notification engagement |
| `open_widget_14d` | `open_app_from_ev` + `open_app_from_ev_location = widget` | 97.3% | Widget habitual use |
| `open_app_icon_14d` | `open_app_from_ev` + `open_app_from_ev_location = app_icon` | 97.3% | Direct opens |
| `load_ad_14d` | `load_ad_ev` | 76.0% | **Strong**: 29.99 vs 7.53 (4x) |
| `screen_views_14d` | `screen_view_ev` | 74.9% | Engagement volume |
| `distinct_screens_14d` | `screen_view_ev` + `ep_screen_name` | 74.9% | Moderate: 6.01 vs 4.75 |
| `paywall_screen_views_14d` | `screen_view_ev WHERE ep_screen_name = 'subs'` | 74.9% | Paywall interest |
| `paid_ad_14d` | `paid_ad_impression` | 15.5% | **Strong**: 1.17 vs 0.25 (5x) |
| `btn_clicks_14d` | `click_btn_ev` | 44.5% | Interaction depth |
| `sub_btn_clicks_14d` | 4 sub button events (see below) | 10–18% | Counterintuitive: higher in inactive — paywall friction |
| `iap_attempts_14d` | `iap_ev` | 21.1% | Failed purchase = churn risk |
| `iap_success_14d` | `iap_ev WHERE ep_iap_ev_result = 1` | ~1.4% | Purchase success |
| `rate_dialog_14d` | `show_rate_dialog_ev` | 10.9% | Engagement proxy |
| `onboarding_steps_14d` | `onboarding_step` | 23.1% | Higher in inactive = new-user churn |
| `days_since_install` | `first_open` | ~100% | Fundamental: new users churn more |
| `has_notification_perm` | `up_allow_notification` (user property) | ~91% | Notification permission |
| `subscription_status` | `up_subscription_status` (user property) | available | Subscriber flag |

**Sub button events (4 events combined):**
- `total_sub_no_trial_btn_click` (coverage 18.4%)
- `weekly_sub_no_trial_btn_click` (coverage 18.0%)
- `total_sub_trial_btn_click` (coverage 10.9%)
- `weekly_sub7days_trial_btn_click` (coverage 10.4%)

**ep_screen_name confirmed values** (screen_view_ev):  
`SummaryVC`, `weather_condition`, `HourlyVC`, `DailyVC`, `UVIndexVC`, `MoonPhaseVC`, `AqiVC`, `HourlyTempVC`, `HourlyVC2`, `IntroduceMainVC`, `PermissionVC`, `unit_settings`, `subs`

**open_app_from_ev_location confirmed values:**  
`app_icon` (77.7%), `noti_ongoing` (13.2%), `other` (4.1%), `widget` (2.6%), `noti_tomorrow` (1.6%), `noti_daily` (0.7%)

**ep_iap_ev_result confirmed values:**  
`0` = fail/cancelled (22,786 events), `1` = success (381 events)

## EXCLUDED_FEATURES

| Feature | Reason |
|---|---|
| `screen_open_ev` | Coverage 2.59% < 5% |
| `purchase` | Coverage 1.14% < 5% |
| `buy_sub_from_dialog` | Coverage 0.62% < 5% |
| `change_lang_ev` | Coverage 0.01% < 5% |
| `show_ad_ev` | Coverage 14.9% — redundant with `load_ad_ev` (76%), which has stronger signal and broader coverage |
| `user_open_app_in_day_n` | Coverage 6.03% — marginal, captured indirectly by `sessions_7d` |

## Assumptions & Caveats

1. **No app_remove event** — Firebase on iOS cannot track uninstall. Churn is inferred from last active date (INACTIVE_THRESHOLD = 7 days with no session_start).

2. **Short data window** — Dataset starts 2026-05-11. Only ~57 days of history. Return-rate cohort analysis shows near-100% return for all users active in May-June because the app is growing and most users remain active. Threshold chosen from gap distribution instead.

3. **install_date proxy** — `first_open` used as install date (26,706/26,718 = 99.96% match on day-0). For 0.04% of users without `first_open`, `min(event_date)` used as fallback.

4. **Feature window excludes D0** — Features computed from D0-14 to D0-1 only. D0 itself is excluded to prevent label leakage (label = sessions in D0+1 to D0+7).

5. **ep_click_button_ev_name contains Swift Optional bug** — Some values formatted as `notification_time_btn_done_{slot}_Optional("HH:mm")`. Not used as feature to avoid this noise.

6. **Class imbalance** — Estimated inactive rate ~57% (19,943 inactive / 34,919 with label in observed window). LightGBM `scale_pos_weight` auto-computed as class ratio.

## Pipeline Files

```
inactive_prediction/
├── configs/settings.py              — all constants, confirmed events, thresholds
├── features/
│   ├── build_feature_mart.py        — INSERT INTO feature mart (per snapshot_date)
│   ├── feature_engineering.py       — derived ratio features from base cols
│   └── build_training_dataset.py    — label join + walk-forward split
├── training/train_model.py          — LightGBM + Optuna + MLflow + SHAP
├── prediction/predict.py            — daily scoring + SHAP-driven action
└── sql/ddl/create_tables.sql        — ReplacingMergeTree DDL for all mart tables
```
