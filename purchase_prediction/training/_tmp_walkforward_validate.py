import sys, time
sys.path.insert(0, '.')
import pandas as pd
from river import evaluate, metrics
from training.train_d0_dismiss_river_model import build_model, _row_to_x, _to_stream, find_threshold, percentile_filter_threshold

_MARKET_TIER_HIGH = {'US','CA','GB','IE','DE','FR','NL','BE','LU','AT','CH','DK','SE','NO','FI','IS',
    'IT','ES','PT','GR','EE','LV','LT','SI','SK','CY','MT','AU','NZ','JP','KR','SG','HK','TW','MO','IL',
    'AE','SA','QA','KW','BH','OM'}
_MARKET_TIER_MEDIUM = {'BR','MX','AR','CL','CO','PE','UY','CR','PA','DO','EC','CN','MY','TH','TR','RU',
    'BY','KZ','PL','CZ','HU','RO','BG','HR','RS','ME','MK','BA','AL','ZA','MU'}
_MARKET_TIER_LOW = {'VN','IN','ID','PH','KH','LA','MM','PK','BD','LK','NP','BT','MV','EG','MA','TN',
    'DZ','JO','IQ','LB','UA','MD','GE','AM','AZ','UZ','KG','TJ','TM','MN','BO','PY','GT','HN','SV','NI',
    'VE','NG','KE','GH','TZ','UG'}

def tier_from_locale(lang):
    if not isinstance(lang, str) or '-' not in lang:
        return 'unknown'
    cc = lang.rsplit('-', 1)[-1].upper()
    if cc in _MARKET_TIER_HIGH:
        return 'high'
    if cc in _MARKET_TIER_MEDIUM:
        return 'medium'
    if cc in _MARKET_TIER_LOW:
        return 'low'
    return 'unknown'

SUBCONT_TO_CONTINENT = {
    'Southeast Asia': 'Asia', 'Southern Asia': 'Asia', 'Eastern Asia': 'Asia', 'Western Asia': 'Asia', 'Central Asia': 'Asia',
    'Southern Europe': 'Europe', 'Western Europe': 'Europe', 'Eastern Europe': 'Europe', 'Northern Europe': 'Europe',
    'South America': 'Americas', 'Northern America': 'Americas', 'Central America': 'Americas', 'Caribbean': 'Americas',
    'Western Africa': 'Africa', 'Northern Africa': 'Africa', 'Southern Africa': 'Africa', 'Eastern Africa': 'Africa', 'Middle Africa': 'Africa',
    'Australasia': 'Oceania', 'Micronesian Region': 'Oceania', 'Melanesia': 'Oceania', 'Polynesia': 'Oceania',
}

def continent_from_subcont(sc):
    return SUBCONT_TO_CONTINENT.get(sc, 'unknown')

FIXED_CHECKPOINT = 6
df = pd.read_parquet('data/subs_dismiss_1s_dataset.parquet')
df = df[df['elapsed_sec'] == FIXED_CHECKPOINT].reset_index(drop=True)
df['language_tier'] = df['language'].map(tier_from_locale)
df['continent_bucket'] = df['sub_continent'].map(continent_from_subcont)
CAP = df['total_engagement_ms'].quantile(0.99)
df['total_engagement_ms_capped'] = df['total_engagement_ms'].clip(upper=CAP)
df['entry_date'] = pd.to_datetime(df['entry_ts'], unit='us').dt.floor('D')

NUMERIC_LOST = ['onboarding_duration_sec', 'n_user_engagement_events', 'total_engagement_ms_capped', 'time_on_permission_sec',
    'ios_major_version', 'device_generation', 'is_pro_model', 'is_high_end_device', 'has_clicked_any_button',
    'n_subs_btn_clicks_so_far', 'time_to_first_subs_click_sec', 'sec_since_last_subs_click',
    'n_clicks_buy_weekly', 'n_clicks_buy_weekly_trial', 'n_clicks_buy_yearly', 'n_clicks_buy_yearly_trial', 'n_clicks_restore']
CATEGORICAL_LOST = ['att_status', 'permission_status', 'last_clicked_button', 'last_subs_btn_clicked', 'language_tier', 'continent_bucket']

NUMERIC_PAY = ['onboarding_duration_sec', 'n_user_engagement_events', 'time_on_permission_sec',
    'device_generation', 'is_pro_model', 'is_high_end_device', 'has_clicked_any_button', 'n_subs_btn_clicks_10s']
CATEGORICAL_PAY = ['att_status', 'permission_status', 'continent_bucket']

FOLDS = [
    ('Fold C', pd.Timestamp('2026-07-24'), pd.Timestamp('2026-08-07')),
    ('Fold B', pd.Timestamp('2026-08-07'), pd.Timestamp('2026-08-21')),
    ('Fold A', pd.Timestamp('2026-08-21'), pd.Timestamp('2026-09-04')),
]

for name, train_end, test_end in FOLDS:
    t0 = time.time()
    train_df = df[df['entry_date'] <= train_end].reset_index(drop=True)
    test_df = df[(df['entry_date'] > train_end) & (df['entry_date'] <= test_end)].reset_index(drop=True)
    if len(train_df) < 500 or len(test_df) < 50:
        print(name, 'khong du du lieu, bo qua', len(train_df), len(test_df))
        continue

    feat_lost = NUMERIC_LOST + CATEGORICAL_LOST
    model_lost = build_model(False, NUMERIC_LOST, CATEGORICAL_LOST)
    evaluate.progressive_val_score(dataset=_to_stream(train_df, 'is_lost', feat_lost), model=model_lost, metric=metrics.ROCAUC())
    y_lost_test = test_df['is_lost'].astype(int).tolist()
    scores_lost = [model_lost.predict_proba_one(_row_to_x(row, feat_lost)).get(True, 0.0) for _, row in test_df.iterrows()]
    thresh_lost, _ = find_threshold(y_lost_test, scores_lost, target_recall=0.80)

    feat_pay = NUMERIC_PAY + CATEGORICAL_PAY
    model_pay = build_model(True, NUMERIC_PAY, CATEGORICAL_PAY)
    evaluate.progressive_val_score(dataset=_to_stream(train_df, 'will_pay_7d', feat_pay), model=model_pay, metric=metrics.ROCAUC())
    train_scores_pay = [model_pay.predict_proba_one(_row_to_x(row, feat_pay)).get(True, 0.0) for _, row in train_df.iterrows()]
    thresh_pay = percentile_filter_threshold(train_scores_pay, 15.0)
    scores_pay = [model_pay.predict_proba_one(_row_to_x(row, feat_pay)).get(True, 0.0) for _, row in test_df.iterrows()]

    tp = fp = fn = tn = 0
    for yt, sl, sp in zip(y_lost_test, scores_lost, scores_pay):
        show = (sl >= thresh_lost) and (sp < thresh_pay)
        if show:
            if yt == 1:
                tp += 1
            else:
                fp += 1
        else:
            if yt == 1:
                fn += 1
            else:
                tn += 1
    n_total = len(y_lost_test)
    n_true_lost = sum(y_lost_test)
    n_show = tp + fp
    recall = tp / n_true_lost * 100 if n_true_lost else float('nan')
    prec = tp / n_show * 100 if n_show else float('nan')
    print(name, 'train_den', train_end.date(), 'test', train_end.date(), '->', test_end.date())
    print('  Train=', len(train_df), ' Test=', n_total, ' is_lost_pct=', round(n_true_lost / n_total * 100, 1))
    print('  TP=', tp, 'FP=', fp, 'FN=', fn, 'TN=', tn, ' Recall=', round(recall, 1), ' Precision=', round(prec, 1),
          ' Mat_tren_tong=', round(fn / n_total * 100, 1), ' thoigian=', round(time.time() - t0), 's')
