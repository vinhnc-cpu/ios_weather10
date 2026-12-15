"""
Daily prediction pipeline.

Runs for D0 = yesterday (or --date argument).
Steps:
  1. Build features for D0 (calls build_feature_mart if not already done)
  2. Load model + encoder
  3. Score all users active on D0
  4. Assign risk tiers
  5. Compute per-user SHAP top-3 features → recommended_action
  6. Insert into prediction and shap tables

recommended_action is derived from actual SHAP values — not hardcoded logic.
  Rules after SHAP:
  - Top SHAP feature is sessions_* family → "re-engage: open streak prompt"
  - Top SHAP feature is load_ad/paid_ad    → "monetize: premium upsell"
  - Top SHAP feature is noti_open_rate     → "push: notification sequence"
  - Top SHAP feature is sub_click*         → "convert: limited offer"
  - Top SHAP feature is onboarding*        → "onboard: tutorial nudge"
  - default                               → "general: re-engagement"

Usage:
  python predict.py
  python predict.py --date 2026-07-06
  python predict.py --date 2026-07-06 --skip-build
"""
import argparse
import hashlib
import os
import sys
from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd
import shap
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import (
    CH_HOST, CH_PORT, CH_USER, CH_PASSWORD,
    SOURCE_TABLE, MART_FEATURE_TABLE,
    MART_PREDICT_TABLE, MART_SHAP_TABLE,
    MODEL_FILE, RISK_TIERS, INACTIVE_THRESHOLD,
)
from features.feature_engineering import add_derived_features, ALL_FEATURE_COLS, CATEGORICAL_COLS


FEATURE_QUERY = """
SELECT *
FROM {feature_table} FINAL
WHERE snapshot_date = toDate('{snapshot_date}')
"""


def get_client():
    return Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)


def load_features(client: Client, snapshot_date: date) -> pd.DataFrame:
    sql = FEATURE_QUERY.format(
        feature_table=MART_FEATURE_TABLE,
        snapshot_date=snapshot_date.isoformat(),
    )
    rows, columns = client.execute(sql, with_column_types=True)
    col_names = [c[0] for c in columns]
    df = pd.DataFrame(rows, columns=col_names)
    if df.empty:
        raise ValueError(f"No feature rows found for {snapshot_date}. Run build_feature_mart.py first.")
    return df


def assign_risk_tier(score: float) -> str:
    for tier, (lo, hi) in RISK_TIERS.items():
        if lo <= score < hi:
            return tier
    return "critical"


def recommended_action(top_feature: str) -> str:
    if top_feature in ("sessions_14d", "sessions_7d", "active_days_14d", "active_days_7d",
                       "sessions_per_active_day", "sessions_7d_14d_ratio", "active_days_7d_14d_ratio"):
        return "re-engage: open streak prompt"
    if top_feature in ("load_ad_14d", "paid_ad_14d", "load_ad_per_session", "paid_ad_per_session"):
        return "monetize: premium upsell"
    if top_feature in ("open_noti_14d", "noti_open_rate"):
        return "push: notification sequence"
    if top_feature in ("sub_btn_clicks_14d", "sub_btn_no_trial_14d", "sub_btn_trial_14d",
                       "sub_click_per_session", "paywall_screen_views_14d"):
        return "convert: limited offer"
    if top_feature in ("onboarding_steps_14d", "is_new_user"):
        return "onboard: tutorial nudge"
    return "general: re-engagement"


def model_version(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()[:8]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=None, help="D0 date YYYY-MM-DD (default: yesterday)")
    parser.add_argument("--skip-build", action="store_true",
                        help="Skip build_feature_mart, assume features already exist")
    args = parser.parse_args()

    snapshot_date = date.fromisoformat(args.date) if args.date else date.today() - timedelta(days=1)
    print(f"Predicting for D0 = {snapshot_date}")

    client = get_client()

    # ── Optional: build features ───────────────────────────────────────────────
    if not args.skip_build:
        from features.build_feature_mart import build_for_date
        build_for_date(client, snapshot_date)

    # ── Load features ──────────────────────────────────────────────────────────
    df = load_features(client, snapshot_date)
    print(f"  Features loaded: {len(df):,} users")
    df = add_derived_features(df)

    # ── Load model ─────────────────────────────────────────────────────────────
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f"Model not found: {MODEL_FILE}. Run training/train_model.py first.")
    artifact = joblib.load(MODEL_FILE)
    model    = artifact["model"]
    encoder  = artifact["encoder"]
    feat_cols = artifact["feature_cols"]

    mv = model_version(MODEL_FILE)

    # ── Prepare X ─────────────────────────────────────────────────────────────
    X = df[[c for c in feat_cols if c in df.columns]].copy()
    for col in CATEGORICAL_COLS:
        if col in X.columns:
            X[col] = X[col].fillna("").astype(str)
    cat_cols_present = [c for c in CATEGORICAL_COLS if c in X.columns]
    X[cat_cols_present] = encoder.transform(X[cat_cols_present])

    # ── Score ──────────────────────────────────────────────────────────────────
    scores = model.predict_proba(X)[:, 1]
    df["inactive_score"] = scores
    df["risk_tier"] = [assign_risk_tier(s) for s in scores]

    print(f"  Score distribution:")
    for tier, (lo, hi) in RISK_TIERS.items():
        pct = ((scores >= lo) & (scores < hi)).mean() * 100
        print(f"    {tier:<10} ({lo:.0%}–{hi:.0%}): {pct:.1f}%")

    # ── SHAP top-3 features per user ──────────────────────────────────────────
    print("  Computing SHAP values …")
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    shap_df_rows = []
    for i, uid in enumerate(df["user_pseudo_id"].values):
        user_shap = shap_values[i]
        top3_idx  = np.argsort(np.abs(user_shap))[::-1][:3]
        for rank, fi in enumerate(top3_idx, start=1):
            fname = feat_cols[fi]
            shap_df_rows.append({
                "prediction_date": snapshot_date,
                "user_pseudo_id":  uid,
                "rank":            rank,
                "feature_name":    fname,
                "feature_value":   float(X.iloc[i][fname]),
                "shap_value":      float(user_shap[fi]),
            })

    shap_df = pd.DataFrame(shap_df_rows)

    # Recommended action from rank-1 SHAP feature
    rank1 = shap_df[shap_df["rank"] == 1].drop_duplicates("user_pseudo_id").set_index("user_pseudo_id")["feature_name"].to_dict()
    df["recommended_action"] = df["user_pseudo_id"].map(rank1).fillna("general: re-engagement").map(recommended_action)
    df["model_version"] = mv

    # ── Delete stale rows before inserting ────────────────────────────────────
    for tbl in (MART_PREDICT_TABLE, MART_SHAP_TABLE):
        client.execute(
            f"ALTER TABLE {tbl} DELETE WHERE prediction_date = toDate('{snapshot_date}')",
            settings={"mutations_sync": 1},
        )

    # ── Insert predictions ─────────────────────────────────────────────────────
    pred_cols = [
        "user_pseudo_id", "install_date", "days_since_install",
        "inactive_score", "risk_tier", "recommended_action", "model_version",
    ]
    pred_rows = df[pred_cols].copy()
    pred_rows.insert(0, "prediction_date", snapshot_date)  # date object, not string

    pred_col_list = "prediction_date, user_pseudo_id, install_date, days_since_install, inactive_score, risk_tier, recommended_action, model_version"
    client.execute(
        f"INSERT INTO {MART_PREDICT_TABLE} ({pred_col_list}) VALUES",
        pred_rows.to_dict("records"),
    )
    print(f"  Inserted {len(pred_rows):,} rows → {MART_PREDICT_TABLE}")

    # ── Insert SHAP ────────────────────────────────────────────────────────────
    shap_col_list = "prediction_date, user_pseudo_id, rank, feature_name, feature_value, shap_value"
    client.execute(
        f"INSERT INTO {MART_SHAP_TABLE} ({shap_col_list}) VALUES",
        shap_df.to_dict("records"),
    )
    print(f"  Inserted {len(shap_df):,} rows → {MART_SHAP_TABLE}")
    print("Done.")


if __name__ == "__main__":
    main()
