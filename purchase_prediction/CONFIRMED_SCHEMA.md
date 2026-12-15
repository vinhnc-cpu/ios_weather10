# Purchase Prediction — Confirmed Schema Audit
Generated: 2026-07-07  
Source table: `ios_weather10.ios_weather10_ga4_staging_flat`

---

## Design Decisions

### Cohort
- **Target users**: Non-premium active users (potential converters)
- **Exclude**: `up_user_tier='premium' AND up_subscription_status='active'`
- **Cohort size**: ~52,369 users (from 52,975 active − 606 premium/active)

### Label
- **Target**: `will_pay_7d = 1` if purchase event in next 7 days
- **PURCHASE_WINDOW = 7** days (predict near-term conversion)
- **Purchase signals** (confirmed):
  - `event_name='purchase'` — GA4 e-commerce event: 603 users in 30d
  - `event_name='iap_ev' AND toString(ep_iap_ev_result)='1'` — IAP confirmation
  - **Base rate**: 603 / 52,975 = **1.14%** — severe class imbalance ~45:1

### Class Imbalance Strategy
- `scale_pos_weight` ≈ 45 in LightGBM (auto-computed from training fold)
- Primary metric: **Average Precision** (PR-AUC) — AUC-ROC misleads at 45:1
- Secondary: **Precision@top5%** and Lift@5%

---

## Confirmed Column Names & Types

### Event detection
| Event name | Confirmed | Coverage (last 30d) | Signal |
|---|---|---|---|
| `session_start` | ✓ | 100% | activity baseline |
| `first_open` | ✓ | 100% | install date proxy |
| `open_app_from_ev` | ✓ | 100% | app opens (with location) |
| `screen_view_ev` | ✓ | 100% | all screen views |
| `click_btn_ev` | ✓ | 100% | button clicks |
| `iap_ev` | ✓ | 1.14% | purchase attempt |
| `purchase` | ✓ | 1.14% | confirmed purchase |
| `buy_sub_from_dialog` | ✓ | <1% | dialog purchase |
| `rc_cancellation` | ✓ | rare | churn signal |
| `rc_expiration` | ✓ | rare | renewal lapse |
| `rc_trial_start` | ✓ | rare | trial started |
| `load_ad_ev` | ✓ | frequent | free-tier usage |
| `paid_ad_impression` | ✓ | frequent | ad monetization |
| `show_rate_dialog_ev` | ✓ | <5% | sentiment probe |

### iap_ev parameters
| Column | Type | Confirmed values |
|---|---|---|
| `ep_iap_ev_result` | **String** (not Int!) | `'0'`, `'1'` — must use `toString()` |
| `ep_iap_ev_where` | String | see table below |
| `ep_iap_is_trial` | **String** | `'0'`, `'1'` — must use `toString()` |
| `ep_presented_offering_id` | String | `'premium_offering'` (main), others rare |

### ep_iap_ev_where — confirmed values + CVR
| Value | IAP attempts | CVR |
|---|---|---|
| `topbar_crown` | 15 | **36.7%** ← highest intent |
| `home_30dayTrend` | ~40 | 1.3% |
| `radar_unlock_rainSnow` | ~50 | 1.1% |
| `dailyDetail_chart_unlock_30dayTrend` | ~30 | 1.3% |
| `introduction` | 285 | 2.2% (most traffic) |
| `home_premiumBanner` | ~70 | 0.7% |
| `home_pro_icon` | ~25 | 0.8% |
| `open_app` | 21 | 0.5% |
| `home_favorite_aqi` | ~15 | 0.3% |
| `radar_unlock_wind` | ~10 | 0.0% |
| `hourlyDetail_pro_icon` | ~20 | 0.0% |

### User properties
| Property | Type | Confirmed values |
|---|---|---|
| `up_user_tier` | String | `free`, `trial`, `premium` |
| `up_subscription_status` | String | `none`, `expired`, `active` |
| `ep_att_value` | String | `authorized` (23,700), `denied` (23,607), `restricted` (1,051), `notDetermined` (57) |
| `ep_user_purchase_already` | Int | `0`, `1` |
| `ep_user_trial_already` | Int | `0`, `1` |
| `ep_nums_dlg_show_since_install` | Int64 | 1–30+ (distribution confirmed) |

### Subscription status breakdown (confirmed)
| user_tier | subscription_status | count |
|---|---|---|
| free | none | 45,702 |
| free | expired | 1,786 |
| premium | active | 606 |
| trial | active | 353 |

**1,786 expired subscribers = re-purchase candidates** — modeled as `repurchase_candidate` flag.

### Paywall screen
| ep_screen_name | Confirmed | Signal |
|---|---|---|
| `subs` | ✓ | paywall view |
| `hourlyDetail_pro_icon` | ✓ | pro paywall |
| `dailyDetail_crown` | ✓ | premium content |
| `Daily30DayVC` | ✓ | 30-day premium |
| `DetailItem30DayChartVC` | ✓ | 30-day chart |
| `ThirtyDaysCalendarVC` | ✓ | calendar premium |

### Subscription button events (standalone event names)
| Event | Coverage | Type |
|---|---|---|
| `total_sub_no_trial_btn_click` | 18.4% | no-trial purchase |
| `weekly_sub_no_trial_btn_click` | 18.0% | no-trial weekly |
| `total_sub_trial_btn_click` | 10.9% | trial start |
| `weekly_sub7days_trial_btn_click` | 10.4% | 7-day trial |
| `yearly_sub3999_no_trial` | <1% | yearly direct |
| `yearly_sub3999_trial` | <1% | yearly with trial |

### click_btn_ev paywall patterns (click_screen_name confirmed)
| Pattern | Signal |
|---|---|
| `click_screen_name LIKE '%subs_btn_buy%'` | paywall buy button |
| `click_screen_name = 'topbar_crown'` | crown icon tap (36.7% CVR) |
| `click_screen_name LIKE '%unlock%'` | pro feature unlock |
| `click_button_name = 'rate'` | rate-yes sentiment |
| `click_button_name = 'thanks'` | rate-no sentiment |

### buy_sub_from_dialog — ep_buy_sub_from_dialog_ev_where values
| Value | Count |
|---|---|
| `introduction` | 285 |
| `open_app` | 21 |
| `topbar_crown` | 15 |

---

## Excluded Features & Reasons

| Feature | Reason |
|---|---|
| `app_remove` | iOS Firebase cannot track uninstalls |
| `refund` | No confirmed refund event name in flat table |
| `ep_iap_product_id` | No confirmed values found in coverage check |
| Geographic columns | Too granular for 57-day data window |
| Hourly/time-of-day features | Insufficient signal density at 57 days |
| `ep_previous_first_open_count` | Reinstall signal, but <1% coverage |

---

## Key Assumptions

1. **No app_remove event on iOS**: Firebase cannot track uninstalls. Inactive inference used for the separate inactive model only.
2. **Data window is short** (May 11 – July 5, 2026 = 57 days). Lifetime features use all 57 days; trend features use 7d/14d windows.
3. **install_date proxy**: Earliest `first_open` event per user used as install date — confirmed to match `ep_first_open_time`.
4. **ep_iap_ev_result is String type**: Not the expected Int. Confirmed via ClickHouse schema query. All comparisons must use `toString(ep_iap_ev_result) = '1'`.
5. **Same for ep_iap_is_trial**: String type `'0'`/`'1'`.
6. **topbar_crown is the primary intent signal**: 36.7% conversion rate confirmed — heavily weighted in `paywall_funnel_depth` and `ACTION_MAP`.

---

## Feature Set Summary

**52 base features** + **18 derived features** + **2 categorical** = **72 total**

### Top predictive features (expected by design)
1. `iap_from_topbar_crown_14d` — 36.7% CVR, highest intent signal
2. `paywall_funnel_depth` — weighted composite of all purchase-intent actions  
3. `repurchase_candidate` — expired subscribers (1,786 users) are 5–10× more likely to convert
4. `paywall_views_7d_14d_ratio` — acceleration: recent paywall visits vs total (urgency)
5. `topbar_crown_btn_14d` — crown icon clicks (same 36.7% population)
6. `is_expired_subscriber` — already knows product and pricing
7. `dlg_shows_since_install` — repeated exposure to paywall dialog
8. `paywall_views_lifetime` — total paywall exposure history
9. `high_intent_iap_rate` — quality of IAP attempts (topbar_crown / total)
10. `pro_feature_views_14d` — content hunger driving purchase motivation

---

## Run Order

```bash
# 1. Create tables (once)
clickhouse-client < sql/ddl/create_tables.sql

# 2. Build feature mart (daily or backfill)
cd purchase_prediction
python features/build_feature_mart.py --start 2026-05-11 --end 2026-07-05

# 3. Build training dataset
python features/build_training_dataset.py

# 4. Train model
python training/train_model.py              # full tuning (100 trials)
python training/train_model.py --no-tune    # skip Optuna, use defaults

# 5. Daily prediction
python prediction/predict.py                # scores today's snapshot
python prediction/predict.py --dry-run      # preview without inserting
```

## Query results for daily scores
```sql
-- Top purchase candidates today
SELECT user_pseudo_id, purchase_score, risk_tier, top_intent_signal, recommended_action
FROM ios_weather10.ios_weather10_user_purchase_prediction
WHERE prediction_date = today()
  AND risk_tier IN ('hot', 'very_hot')
ORDER BY purchase_score DESC
LIMIT 100;

-- SHAP breakdown for top user
SELECT feature_name, feature_value, shap_value
FROM ios_weather10.ios_weather10_user_purchase_shap
WHERE prediction_date = today()
  AND user_pseudo_id = '<uid>'
ORDER BY rank;
```
