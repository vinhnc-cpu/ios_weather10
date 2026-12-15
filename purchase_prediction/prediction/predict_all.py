"""
Combined scoring: purchase + trial + churn + decision engine.

Loads all available models, scores today's feature mart, computes
frustration_score and a rule-based decision, writes to
ios_weather10.ios_weather10_user_all_scores.

Usage:
  python prediction/predict_all.py [--date YYYY-MM-DD]
  python prediction/predict_all.py --dry-run
"""
import argparse, datetime, os, sys
import numpy as np
import pandas as pd
import joblib
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import (
    CH_HOST, CH_PORT, CH_USER, CH_PASSWORD,
    MART_FEATURE_TABLE, RISK_TIERS,
    MODEL_FILE_D0, MODEL_FILE_D1_6, MODEL_FILE_D7, MODEL_FILE_TRIAL_D0,
)

# Routing by DSI:
#   D0        → d0 model   (cohort='d0', trained only on D0 rows w/ D0-only feature set —
#               NOT lgbm_all, which was trained on the mixed-DSI population and was found
#               to output a near-constant ~1.0 for D0 users — see incident 2026-08-05)
#   D1-D6     → d1_6 model (CVR peak 0.37-0.49%, early behavioral features)
#   D7+       → d7 model   (full behavioral features, PR-AUC=0.49, P=79%)
DSI_D1_MIN = 1
DSI_D1_MAX = 6
from features.feature_engineering import (
    add_derived_features,
    ALL_FEATURE_COLS, CATEGORICAL_COLS,
)
from prediction.export_paywall_targets import (
    paywall_name as get_paywall_name,
    THRESH_VIRGIN, THRESH_LAPSED,
)
from analysis.experiment import experiment_group

MODEL_FILE_TRIAL = "models/lgbm_trial_7d.pkl"
MODEL_FILE_CHURN = "models/lgbm_churn_30d.pkl"

OUTPUT_TABLE = "ios_weather10.ios_weather10_user_all_scores"

CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS {OUTPUT_TABLE}
(
    prediction_date   Date,
    user_pseudo_id    String,
    purchase_score    Float32,
    trial_score       Float32,
    churn_score       Float32,
    frustration_score Float32,
    show_paywall      UInt8,
    paywall_name      String,
    experiment_group  String,
    segment           String,
    risk_tier         String,
    decision          String,
    inserted_at       DateTime
) ENGINE = ReplacingMergeTree(inserted_at)
ORDER BY (prediction_date, user_pseudo_id)
"""

FETCH_SQL = """
SELECT *
FROM {table} FINAL
WHERE snapshot_date = toDate('{date}')
"""


# ── Load helpers ───────────────────────────────────────────────────────────────

def load_artifact(path: str):
    if os.path.exists(path):
        return joblib.load(path)
    print(f"  WARNING: model not found — {path}  (scores will be 0.0)")
    return None


# ── Scoring ────────────────────────────────────────────────────────────────────

def score_model(df: pd.DataFrame, artifact: dict) -> np.ndarray:
    """Score all users with a single model artifact. Returns float array."""
    if artifact is None:
        return np.zeros(len(df), dtype=np.float32)

    model     = artifact["model"]
    encoder   = artifact["encoder"]
    feat_cols = [c for c in artifact["feature_cols"] if c in df.columns]

    X = df[feat_cols].copy()
    # Use encoder's own fitted feature names (handles D0 vs full categorical sets)
    if encoder is not None and hasattr(encoder, "feature_names_in_"):
        cat_present = [c for c in encoder.feature_names_in_ if c in X.columns]
    else:
        cat_present = [c for c in CATEGORICAL_COLS if c in X.columns]
    for c in cat_present:
        X[c] = X[c].fillna("").astype(str)
    if encoder is not None and cat_present:
        X[cat_present] = encoder.transform(X[cat_present])

    return model.predict_proba(X)[:, 1].astype(np.float32)


# ── Segment helpers ────────────────────────────────────────────────────────────

def assign_risk_tier(score: float) -> str:
    for tier, (lo, hi) in RISK_TIERS.items():
        if lo <= score < hi:
            return tier
    return "very_hot"


def assign_segment(has_purchased_before, has_trialed_before,
                   is_expired_subscriber, is_trial_active) -> str:
    if has_purchased_before or is_expired_subscriber:
        return "lapsed"
    if not has_trialed_before and not is_trial_active:
        return "virgin"
    return "other"


# ── Decision engine ────────────────────────────────────────────────────────────

def make_decision(purchase_score: float, trial_score: float,
                  churn_score: float, frustration_score: float,
                  is_lapsed: bool,
                  thresh_virgin: float, thresh_lapsed: float):
    """Return (decision_str, show_paywall_bool)."""
    # Hard gates — protect frustrated / at-risk-of-leaving users
    if frustration_score > 0.6:
        return "delay_24h", False
    if churn_score > 0.7 and purchase_score < 0.15:
        return "recovery_flow", False

    thresh = thresh_lapsed if is_lapsed else thresh_virgin
    if purchase_score < thresh:
        return "continue_free", False

    # Show paywall — select type
    if trial_score > 0.4 and not is_lapsed:
        return "show_trial", True
    return "show_standard", True


# ── Frustration score ──────────────────────────────────────────────────────────

def compute_frustration(df: pd.DataFrame) -> pd.Series:
    """
    Composite frustration score in [0, 1].
    High score → user is saturated with paywalls / showing churn signals.
    """
    dlg_norm  = (df["dlg_shows_since_install"] / 10).clip(0, 1)
    neg_sent  = 1 - df["rate_sentiment"]           # already in [0,1] from add_derived_features
    pay_norm  = (df["sub2_views_14d"] / 5).clip(0, 1)

    return (
        0.3 * df["churn_score"]
        + 0.3 * dlg_norm
        + 0.2 * neg_sent
        + 0.2 * pay_norm
    ).clip(0, 1)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date",    default=None, help="Snapshot date YYYY-MM-DD (default: today)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_date = args.date or datetime.date.today().isoformat()
    print(f"predict_all — snapshot_date={run_date}")

    client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)

    # ── Ensure output table exists ─────────────────────────────────────────────
    client.execute(CREATE_TABLE_SQL)

    # ── Fetch features ─────────────────────────────────────────────────────────
    sql = FETCH_SQL.format(table=MART_FEATURE_TABLE, date=run_date)
    rows, cols = client.execute(sql, with_column_types=True)
    col_names = [c[0] for c in cols]
    df = pd.DataFrame(rows, columns=col_names)

    if df.empty:
        print(f"No feature rows for {run_date} — run build_feature_mart.py first.")
        return

    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["install_date"]  = pd.to_datetime(df["install_date"])
    print(f"  Loaded {len(df):,} users")

    # ── Derived features ───────────────────────────────────────────────────────
    df = add_derived_features(df)

    # ── Load models ────────────────────────────────────────────────────────────
    artifact_purchase_d7   = load_artifact(MODEL_FILE_D7)
    artifact_purchase_d1_6 = load_artifact(MODEL_FILE_D1_6)
    artifact_purchase_d0   = load_artifact(MODEL_FILE_D0)
    artifact_trial_d0      = load_artifact(MODEL_FILE_TRIAL_D0)   # D0 trial (inclusive label)
    artifact_trial         = load_artifact(MODEL_FILE_TRIAL)       # D7 trial (legacy, not viable)
    artifact_churn         = load_artifact(MODEL_FILE_CHURN)

    # ── Score purchase — routed by DSI ─────────────────────────────────────────
    dsi = df["days_since_install"]
    mask_d0   = dsi < DSI_D1_MIN
    mask_d1_6 = (dsi >= DSI_D1_MIN) & (dsi <= DSI_D1_MAX)
    mask_d7   = dsi > DSI_D1_MAX

    purchase_scores = np.zeros(len(df), dtype=np.float32)
    if mask_d7.any():
        purchase_scores[mask_d7.values]   = score_model(df[mask_d7],   artifact_purchase_d7)
    if mask_d1_6.any():
        purchase_scores[mask_d1_6.values] = score_model(df[mask_d1_6], artifact_purchase_d1_6)
    if mask_d0.any():
        purchase_scores[mask_d0.values]   = score_model(df[mask_d0],   artifact_purchase_d0)
    df["purchase_score"] = purchase_scores

    # Trial: D0 users → D0 trial model (inclusive label, captures 95.9% of trials)
    #        D1+     → legacy trial model (not viable, scores will be ~0)
    trial_scores = np.zeros(len(df), dtype=np.float32)
    if mask_d0.any():
        trial_scores[mask_d0.values] = score_model(df[mask_d0], artifact_trial_d0)
    if (~mask_d0).any():
        trial_scores[~mask_d0.values] = score_model(df[~mask_d0], artifact_trial)
    df["trial_score"] = trial_scores
    df["churn_score"] = score_model(df, artifact_churn)

    print(f"  Scored: D0={mask_d0.sum():,} (all)  D1-6={mask_d1_6.sum():,} (d1_6)  D7+={mask_d7.sum():,} (d7)")
    print(f"  purchase_score: mean={df['purchase_score'].mean():.4f}  "
          f"max={df['purchase_score'].max():.4f}")
    print(f"  trial_score:    mean={df['trial_score'].mean():.4f}  "
          f"max={df['trial_score'].max():.4f}")
    print(f"  churn_score:    mean={df['churn_score'].mean():.4f}  "
          f"max={df['churn_score'].max():.4f}")

    # ── Frustration score ──────────────────────────────────────────────────────
    df["frustration_score"] = compute_frustration(df)

    # ── Segment & risk tier ────────────────────────────────────────────────────
    df["segment"] = [
        assign_segment(
            bool(r.has_purchased_before),
            bool(r.has_trialed_before),
            bool(r.is_expired_subscriber),
            bool(r.is_trial_active),
        )
        for r in df.itertuples()
    ]
    df["risk_tier"] = [assign_risk_tier(s) for s in df["purchase_score"]]

    # ── Decision engine ────────────────────────────────────────────────────────
    decisions = [
        make_decision(
            r.purchase_score, r.trial_score, r.churn_score, r.frustration_score,
            is_lapsed=(r.segment == "lapsed"),
            thresh_virgin=THRESH_VIRGIN,
            thresh_lapsed=THRESH_LAPSED,
        )
        for r in df.itertuples()
    ]
    df["decision"]     = [d[0] for d in decisions]
    df["show_paywall"] = [int(d[1]) for d in decisions]

    # ── Paywall name (existing function) ───────────────────────────────────────
    df["paywall_name"] = [
        get_paywall_name(r.purchase_score, r.segment == "lapsed")
        for r in df.itertuples()
    ]

    # ── Experiment group ───────────────────────────────────────────────────────
    df["experiment_group"] = df["user_pseudo_id"].apply(experiment_group)

    # ── Summary ───────────────────────────────────────────────────────────────
    show_count = df["show_paywall"].sum()
    print(f"\n  Decision summary:")
    for dec, cnt in df["decision"].value_counts().items():
        print(f"    {dec:20s}: {cnt:,}")
    print(f"  show_paywall=True : {show_count:,} ({show_count/len(df)*100:.1f}%)")
    print(f"  frustration > 0.6 : {(df['frustration_score'] > 0.6).sum():,}")
    print(f"  Segments:")
    for seg, cnt in df["segment"].value_counts().items():
        print(f"    {seg:10s}: {cnt:,}")

    if args.dry_run:
        print("\nDRY RUN — no inserts.")
        top10 = df.nlargest(10, "purchase_score")[[
            "user_pseudo_id", "purchase_score", "trial_score", "churn_score",
            "frustration_score", "decision", "segment",
        ]]
        print(top10.to_string(index=False))
        return

    # ── Insert ─────────────────────────────────────────────────────────────────
    pred_date  = datetime.date.fromisoformat(run_date)
    inserted_at = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)

    insert_rows = [
        (
            pred_date,
            str(r.user_pseudo_id),
            float(r.purchase_score),
            float(r.trial_score),
            float(r.churn_score),
            float(r.frustration_score),
            int(r.show_paywall),
            str(r.paywall_name),
            str(r.experiment_group),
            str(r.segment),
            str(r.risk_tier),
            str(r.decision),
            inserted_at,
        )
        for r in df.itertuples()
    ]

    print(f"\n  Inserting {len(insert_rows):,} rows into {OUTPUT_TABLE} …")
    client.execute(
        f"INSERT INTO {OUTPUT_TABLE} "
        "(prediction_date, user_pseudo_id, purchase_score, trial_score, churn_score, "
        " frustration_score, show_paywall, paywall_name, experiment_group, segment, "
        " risk_tier, decision, inserted_at) VALUES",
        insert_rows,
    )
    print("Done.")


if __name__ == "__main__":
    main()
