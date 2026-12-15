"""
Daily export: identify users to auto-show paywall and write to a delivery store.

Segments:
  virgin  — never purchased/trialed/subscribed (score >= THRESH_VIRGIN)
  lapsed  — expired subscriber / has purchased before (score >= THRESH_LAPSED)

Output options (--output):
  json     — write targets_{date}.json for manual import / inspection
  firestore — push to Firestore (requires firebase-admin + service account)
  print    — dry-run, stdout only

Usage:
  python prediction/export_paywall_targets.py [--date YYYY-MM-DD] [--output json|firestore|print]
"""
import argparse, datetime, json, os, sys
import pandas as pd
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import (
    CH_HOST, CH_PORT, CH_USER, CH_PASSWORD,
    MART_PREDICT_TABLE, MART_FEATURE_TABLE,
)
from analysis.experiment import experiment_group, EXPERIMENT_START_DATE

# ── Thresholds per segment ────────────────────────────────────────────────────
# Virgin (never trialed/subbed):  ~4.3 users/day at 0.15, precision 27%
# Lapsed (expired/has purchased): ~8.0 users/day at 0.30, precision 55%
#
# Precision reference (test set, 97 days):
#   Virgin : 0.50→52%  0.30→39%  0.15→27%  0.05→12%
#   Lapsed : 0.70→72%  0.50→65%  0.30→55%  0.15→44%
THRESH_VIRGIN  = 0.15   # ~4 users/day  — precision 27% (vs base 0.025%)
THRESH_LAPSED  = 0.30   # ~8 users/day  — precision 55% (vs base 2.23%)

# ── Map model score → existing paywall_name trong app ─────────────────────────
#
# Virgin users (chưa bao giờ trial/sub):
#   score ≥ 0.50 → SubOfferPushRepeat   (LTO 50% — intent cao, cần push mạnh)
#   score 0.30–0.50 → SubAutoShow       (standard auto paywall, trigger sớm hơn rule N=5)
#   score 0.15–0.30 → SubFeatureBannerPremium  (banner nhẹ, không interrupt)
#
# Lapsed users (expired / has purchased before):
#   score ≥ 0.70 → SubOfferBottomBannerPremium  (welcome back + offer 50%)
#   score 0.30–0.70 → SubOfferExpiredUserDay8    (standard win-back offer)
#   (score < 0.30 không target — dưới THRESH_LAPSED)
#
# trigger_source = "ml_model" để phân biệt với rule-based khi phân tích analytics
def paywall_name(score: float, is_lapsed: bool) -> str:
    if is_lapsed:
        if score >= 0.70:
            return "SubOfferBottomBannerPremium"   # welcome back + 50% off
        else:
            return "SubOfferExpiredUserDay8"        # standard expired user offer
    else:
        if score >= 0.50:
            return "SubOfferPushRepeat"             # LTO 50% — high intent virgin
        elif score >= 0.30:
            return "SubAutoShow"                    # standard paywall, trigger sớm
        else:
            return "SubFeatureBannerPremium"        # passive banner only

# Giữ paywall_type để backward compat với API response cũ
def paywall_type(score: float, is_lapsed: bool) -> str:
    return paywall_name(score, is_lapsed)

FETCH_SQL = """
SELECT
    p.user_pseudo_id,
    p.install_date,
    p.days_since_install,
    p.subscription_status,
    p.purchase_score,
    p.risk_tier,
    p.top_intent_signal,
    p.recommended_action,
    f.has_purchased_before,
    f.has_trialed_before,
    f.is_expired_subscriber,
    f.is_trial_active,
    f.country,
    f.continent
FROM {pred_table} AS p FINAL
ANY LEFT JOIN (
    SELECT
        user_pseudo_id,
        has_purchased_before,
        has_trialed_before,
        is_expired_subscriber,
        is_trial_active,
        country,
        continent
    FROM {feat_table} FINAL
    WHERE snapshot_date = toDate('{date}')
) AS f ON p.user_pseudo_id = f.user_pseudo_id
WHERE p.prediction_date = toDate('{date}')
"""


def fetch_predictions(client: Client, date_str: str) -> pd.DataFrame:
    sql = FETCH_SQL.format(
        pred_table=MART_PREDICT_TABLE,
        feat_table=MART_FEATURE_TABLE,
        date=date_str,
    )
    rows, cols = client.execute(sql, with_column_types=True)
    col_names = [c[0] for c in cols]
    return pd.DataFrame(rows, columns=col_names)


def build_targets(df: pd.DataFrame) -> pd.DataFrame:
    # Classify segment
    is_virgin = (
        (df["has_purchased_before"] == 0) &
        (df["has_trialed_before"]   == 0) &
        (df["is_expired_subscriber"] == 0) &
        (df["is_trial_active"]       == 0)
    )
    is_lapsed = (
        (df["has_purchased_before"] == 1) |
        (df["is_expired_subscriber"] == 1)
    )

    # Apply thresholds per segment
    show_virgin = is_virgin & (df["purchase_score"] >= THRESH_VIRGIN)
    show_lapsed = is_lapsed & (df["purchase_score"] >= THRESH_LAPSED)
    targets = df[show_virgin | show_lapsed].copy()

    targets["segment"] = "lapsed"
    targets.loc[show_virgin[show_virgin].index, "segment"] = "virgin"

    targets["paywall_name"]       = targets.apply(
        lambda r: paywall_name(r["purchase_score"], r["segment"] == "lapsed"),
        axis=1,
    )
    targets["paywall_type"]       = targets["paywall_name"]   # backward compat
    targets["trigger_source"]     = "ml_model"
    targets["experiment_group"]   = targets["user_pseudo_id"].apply(experiment_group)

    # Holdout users: giữ record (để analysis) nhưng đánh dấu show_paywall=false
    # → iOS app sẽ không show ML paywall cho họ → dùng làm control group
    targets["show_paywall_flag"] = targets["experiment_group"].apply(
        lambda g: True if g == "model" else False
    )

    out_cols = [
        "user_pseudo_id", "segment", "purchase_score", "risk_tier",
        "paywall_name", "trigger_source", "experiment_group", "show_paywall_flag",
        "top_intent_signal", "recommended_action", "days_since_install",
    ]
    for col in ["country", "continent"]:
        if col in targets.columns:
            out_cols.append(col)
    return targets[out_cols]


def export_json(targets: pd.DataFrame, date_str: str):
    os.makedirs("data/paywall_exports", exist_ok=True)
    out_path = f"data/paywall_exports/targets_{date_str}.json"
    records = targets.to_dict(orient="records")
    with open(out_path, "w") as f:
        json.dump({"date": date_str, "count": len(records), "users": records}, f, indent=2)
    print(f"  Saved: {out_path}")
    return out_path


def export_firestore(targets: pd.DataFrame, date_str: str):
    """Push to Firestore. Requires:
       pip install firebase-admin
       GOOGLE_APPLICATION_CREDENTIALS env var pointing to service account JSON
    """
    try:
        import firebase_admin
        from firebase_admin import credentials, firestore as fs
    except ImportError:
        print("  ERROR: pip install firebase-admin")
        return

    cred_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if not cred_path:
        print("  ERROR: GOOGLE_APPLICATION_CREDENTIALS not set")
        return

    if not firebase_admin._apps:
        cred = credentials.Certificate(cred_path)
        firebase_admin.initialize_app(cred)

    db = fs.client()
    expires = (datetime.date.fromisoformat(date_str) + datetime.timedelta(days=1)).isoformat()

    batch = db.batch()
    batch_size = 0
    total = 0

    for _, row in targets.iterrows():
        doc_ref = db.collection("purchase_predictions").document(row["user_pseudo_id"])
        batch.set(doc_ref, {
            "show_paywall":       True,
            "paywall_type":       row["paywall_type"],
            "segment":            row["segment"],
            "score":              float(row["purchase_score"]),
            "risk_tier":          row["risk_tier"],
            "recommended_action": row["recommended_action"],
            "top_intent_signal":  row["top_intent_signal"],
            "prediction_date":    date_str,
            "expires":            expires,
        })
        batch_size += 1
        total += 1

        if batch_size >= 400:
            batch.commit()
            batch = db.batch()
            batch_size = 0
            print(f"  Committed {total} docs …")

    if batch_size:
        batch.commit()
    print(f"  Firestore: {total} users updated (expires {expires})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date",   default=None)
    parser.add_argument("--output", choices=["print", "json", "firestore"], default="print")
    args = parser.parse_args()

    run_date = args.date or datetime.date.today().isoformat()
    print(f"Paywall targets — prediction_date={run_date}")

    client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)
    df = fetch_predictions(client, run_date)

    if df.empty:
        print(f"  No predictions for {run_date} — run predict.py first.")
        return

    print(f"  Loaded {len(df):,} predictions")
    targets = build_targets(df)
    print(f"  Targets: {len(targets):,} users to show paywall")

    # Breakdown
    if len(targets):
        for seg in ["virgin", "lapsed"]:
            seg_df = targets[targets["segment"] == seg]
            if len(seg_df) == 0:
                continue
            print(f"\n  [{seg}] {len(seg_df)} users")
            for pt, cnt in seg_df["paywall_name"].value_counts().items():
                print(f"    {pt:30s}: {cnt}")

    if args.output == "json":
        export_json(targets, run_date)
    elif args.output == "firestore":
        export_firestore(targets, run_date)
    else:
        if len(targets):
            print("\n  Sample targets:")
            print(targets.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
