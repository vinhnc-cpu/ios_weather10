"""
Đo incremental lift của ML model sau experiment.

So sánh conversion rate giữa:
  model group   (90%) — nhận ML paywall
  holdout group (10%) — không nhận ML paywall (rule-based như cũ)

Chạy sau khi experiment chạy ≥ 30 ngày:
  python analysis/measure_lift.py
"""
import os, sys
import datetime
import pandas as pd
from scipy import stats
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import CH_HOST, CH_PORT, CH_USER, CH_PASSWORD, SOURCE_TABLE, MART_PREDICT_TABLE
from analysis.experiment import experiment_group, EXPERIMENT_START_DATE

PURCHASE_WINDOW = 7   # ngày

ANALYSIS_SQL = """
SELECT
    p.user_pseudo_id,
    p.prediction_date,
    p.purchase_score,
    p.segment,
    p.risk_tier,
    p.days_since_install,
    if(pay.user_pseudo_id != '', 1, 0) AS converted
FROM {pred_table} AS p FINAL
ANY LEFT JOIN (
    SELECT DISTINCT user_pseudo_id, event_date
    FROM {source}
    WHERE event_name IN ('total_sub_verifyOK_notrial1stpurchased', 'rc_trial_start', 'purchase')
) AS pay
    ON p.user_pseudo_id = pay.user_pseudo_id
   AND pay.event_date > p.prediction_date
   AND pay.event_date <= p.prediction_date + {window}
WHERE p.prediction_date >= toDate('{start_date}')
  AND p.purchase_score >= 0.15
"""


def run():
    client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)

    print(f"Experiment start: {EXPERIMENT_START_DATE}")
    print(f"Fetching scored users since {EXPERIMENT_START_DATE} …")

    sql = ANALYSIS_SQL.format(
        pred_table=MART_PREDICT_TABLE,
        source=SOURCE_TABLE,
        window=PURCHASE_WINDOW,
        start_date=EXPERIMENT_START_DATE.isoformat(),
    )
    rows, cols = client.execute(sql, with_column_types=True)
    df = pd.DataFrame(rows, columns=[c[0] for c in cols])

    # Assign experiment group từ user_id hash
    df["experiment_group"] = df["user_pseudo_id"].apply(experiment_group)

    print(f"\nTotal scored users: {df['user_pseudo_id'].nunique():,}")
    print(f"Date range: {df['prediction_date'].min()} → {df['prediction_date'].max()}")

    # ── Overall result ─────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("OVERALL — ALL SCORED USERS (score ≥ 0.15)")
    print("="*60)
    _print_comparison(df)

    # ── By segment ─────────────────────────────────────────────────────────────
    for seg in ["virgin", "lapsed"]:
        seg_df = df[df["segment"] == seg]
        if len(seg_df) == 0:
            continue
        print(f"\n{'='*60}")
        print(f"SEGMENT: {seg.upper()}")
        print("="*60)
        _print_comparison(seg_df)

    # ── By risk tier ───────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("BY RISK TIER")
    print("="*60)
    for tier in ["very_hot", "hot", "warm"]:
        tier_df = df[df["risk_tier"] == tier]
        if len(tier_df) < 20:
            continue
        print(f"\n  [{tier}]")
        _print_comparison(tier_df, indent="    ")


def _print_comparison(df: pd.DataFrame, indent: str = "  "):
    grp = df.groupby("experiment_group").agg(
        users=("user_pseudo_id", "nunique"),
        conversions=("converted", "sum"),
    ).reset_index()
    grp["cvr"] = grp["conversions"] / grp["users"]

    for _, row in grp.iterrows():
        print(f"{indent}{row['experiment_group']:10s}: "
              f"{row['users']:6,} users  "
              f"{int(row['conversions']):4} conversions  "
              f"CVR={row['cvr']*100:.3f}%")

    if len(grp) < 2:
        print(f"{indent}(chưa đủ 2 groups để so sánh)")
        return

    model_row   = grp[grp["experiment_group"] == "model"].iloc[0]
    holdout_row = grp[grp["experiment_group"] == "holdout"].iloc[0]

    cvr_model   = model_row["cvr"]
    cvr_holdout = holdout_row["cvr"]
    lift        = (cvr_model - cvr_holdout) / max(cvr_holdout, 1e-9) * 100
    abs_lift    = (cvr_model - cvr_holdout) * 100

    print(f"{indent}─────────────────────────────────────────────")
    print(f"{indent}Incremental lift  : {lift:+.1f}%  ({abs_lift:+.3f}pp)")

    # Statistical significance — z-test cho 2 proportions
    n1, x1 = int(model_row["users"]),   int(model_row["conversions"])
    n2, x2 = int(holdout_row["users"]), int(holdout_row["conversions"])
    if n1 > 0 and n2 > 0:
        p1, p2 = x1/n1, x2/n2
        p_pool = (x1+x2)/(n1+n2)
        if p_pool > 0 and p_pool < 1:
            se = (p_pool*(1-p_pool)*(1/n1+1/n2))**0.5
            z  = (p1-p2)/se if se > 0 else 0
            p_val = 2*(1 - stats.norm.cdf(abs(z)))
            sig   = "✅ significant" if p_val < 0.05 else "⚠️  not significant"
            print(f"{indent}p-value           : {p_val:.4f}  {sig}")
            print(f"{indent}95% CI lift       : [{(lift-1.96*se/max(cvr_holdout,1e-9)*100):.1f}%, "
                  f"{(lift+1.96*se/max(cvr_holdout,1e-9)*100):.1f}%]")

        # Estimate incremental revenue (users × incremental CVR × avg revenue)
        avg_sub_revenue = 50   # USD — thay bằng số thực
        incr_users_per_day = (p1 - p2) * n1 / max(df["prediction_date"].nunique(), 1)
        incr_revenue_per_day = incr_users_per_day * avg_sub_revenue
        print(f"{indent}Est. incr. revenue: +${incr_revenue_per_day:.1f}/day  "
              f"(assuming ${avg_sub_revenue} avg subscription)")


if __name__ == "__main__":
    run()
