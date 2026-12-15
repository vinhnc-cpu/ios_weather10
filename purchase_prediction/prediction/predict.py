"""
Daily purchase prediction scoring.

For each non-premium active user observed today:
  1. Pull today's feature mart snapshot
  2. Apply derived features
  3. Score with trained LightGBM model
  4. Compute per-user SHAP top-3
  5. Map top SHAP feature → recommended_action
  6. Insert to ios_weather10_user_purchase_prediction and _shap

Usage:
  python predict.py [--date YYYY-MM-DD]  # defaults to today
  python predict.py --dry-run             # score but don't insert
"""
import argparse, os, sys, datetime
import numpy as np
import pandas as pd
import joblib
import shap
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import (
    CH_HOST, CH_PORT, CH_USER, CH_PASSWORD,
    MART_FEATURE_TABLE, MART_PREDICT_TABLE, MART_SHAP_TABLE,
    RISK_TIERS, PURCHASE_WINDOW,
    MODEL_FILE_D0, MODEL_FILE_D7,
    MODEL_VERSION_D0, MODEL_VERSION_D7,
)
from features.feature_engineering import (
    add_derived_features,
    ALL_FEATURE_COLS, CATEGORICAL_COLS,
    D0_ALL_FEATURE_COLS, D0_CATEGORICAL_COLS,
)


# ── SHAP → action mapping ──────────────────────────────────────────────────────
# Each entry: (substr_in_feature_name, action_string)
# Ordered by priority — first match wins
ACTION_MAP = [
    # Highest-intent signals (36.7% conversion rate confirmed)
    ("iap_from_topbar_crown",   "offer: premium trial popup after crown tap"),
    ("topbar_crown_btn",        "offer: premium trial popup after crown tap"),
    # Re-purchase candidates — already familiar with pricing
    ("is_expired_subscriber",   "re-engage: win-back offer (30% off renewal)"),
    ("repurchase_candidate",    "re-engage: win-back offer (30% off renewal)"),
    ("has_rc_cancellation",     "re-engage: win-back offer (30% off renewal)"),
    ("has_purchased_before",    "re-engage: loyalty upgrade offer"),
    # Active trial — convert before expiry
    ("is_trial_active",         "convert: upgrade trial CTA before expiry"),
    # Paywall funnel behavior
    ("paywall_funnel_depth",    "nudge: limited-time discount on paywall"),
    ("paywall_buy_btn",         "nudge: reduce friction on purchase button"),
    ("dialog_buy",              "nudge: reduce friction on purchase button"),
    ("iap_total_attempts",      "nudge: reduce friction on purchase button"),
    # Paywall views — browsing but not buying
    ("paywall_views_7d_14d",    "nudge: urgent — paywall visit frequency increasing"),
    ("paywall_per_session",     "nudge: limited-time discount on paywall"),
    ("paywall_views_lifetime",  "nudge: limited-time discount on paywall"),
    ("paywall_views",           "nudge: limited-time discount on paywall"),
    # Pro content affinity
    ("pro_feature_views",       "soft-sell: show pro content teaser"),
    ("pro_views_per_session",   "soft-sell: show pro content teaser"),
    ("pro_unlock_btn",          "soft-sell: show pro content teaser"),
    ("daily_30day_views",       "soft-sell: highlight 30-day forecast feature"),
    ("radar_views",             "soft-sell: highlight radar premium layers"),
    # Subscription button interest
    ("trial_preference",        "offer: premium trial (user prefers trial)"),
    ("yearly_preference",       "offer: yearly plan — user showed yearly interest"),
    ("all_sub_btn",             "nudge: subscription options reminder"),
    ("trial_sub_btn",           "offer: premium trial"),
    ("sub_btn_per_session",     "nudge: subscription options reminder"),
    # High intent rate
    ("high_intent_iap_rate",    "offer: premium trial popup after crown tap"),
    ("feature_unlock_attempts", "soft-sell: show premium unlock benefits"),
    ("saw_main_offering",       "nudge: re-show premium_offering with urgency"),
    # Dialog shows
    ("dlg_shows",               "reduce: paywall dialog fatigue — personalize offer"),
    # Engagement signals
    ("active_days",             "nurture: highly engaged — surface upgrade in-context"),
    ("sessions_7d_14d_ratio",   "nurture: re-engaging user — show upgrade prompt"),
    ("noti_open_rate",          "push: send upgrade push notification"),
    ("open_noti",               "push: send upgrade push notification"),
    # Sentiment
    ("rate_sentiment",          "nurture: satisfied user — gentle upgrade nudge"),
    # Ad behavior (free user patience)
    ("load_ad",                 "offer: ad-free premium upgrade prompt"),
    ("paid_ad",                 "offer: ad-free premium upgrade prompt"),
    # ATT / ATT signal
    ("att_authorized",          "offer: personalized offer via push"),
    # Default
]
DEFAULT_ACTION = "nurture: highlight premium value in next app open"


def recommended_action(top_feature: str) -> str:
    f = top_feature.lower()
    for substr, action in ACTION_MAP:
        if substr in f:
            return action
    return DEFAULT_ACTION


# ── Risk tier ─────────────────────────────────────────────────────────────────

def assign_risk_tier(score: float) -> str:
    for tier, (lo, hi) in RISK_TIERS.items():
        if lo <= score < hi:
            return tier
    return "very_hot"


# ── Data fetch ─────────────────────────────────────────────────────────────────

FETCH_SQL = """
SELECT *
FROM {table} FINAL
WHERE snapshot_date = toDate('{date}')
"""


def fetch_features(client: Client, date_str: str) -> pd.DataFrame:
    sql = FETCH_SQL.format(table=MART_FEATURE_TABLE, date=date_str)
    rows, cols = client.execute(sql, with_column_types=True)
    col_names = [c[0] for c in cols]
    df = pd.DataFrame(rows, columns=col_names)
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["install_date"]  = pd.to_datetime(df["install_date"])
    return df


# ── Scoring ────────────────────────────────────────────────────────────────────

def _score_segment(df: pd.DataFrame, artifact: dict, cat_cols: list):
    model     = artifact["model"]
    encoder   = artifact["encoder"]
    feat_cols = artifact["feature_cols"]
    threshold = artifact.get("threshold", 0.5)

    X = df[[c for c in feat_cols if c in df.columns]].copy()
    cat_present = [c for c in cat_cols if c in X.columns]
    for c in cat_present:
        X[c] = X[c].fillna("").astype(str)
    if encoder and cat_present:
        X[cat_present] = encoder.transform(X[cat_present])

    scores = model.predict_proba(X)[:, 1]
    return scores, X, feat_cols, threshold


def score(df: pd.DataFrame, artifact_d0: dict, artifact_d7: dict):
    """Route users to D0 or D7 model based on days_since_install.

    D0 model: days_since_install = 0    (new installs — geo/device/ATT only)
    D7 model: days_since_install >= 1   (behavioral history; trained on DSI >= 7)
    D1-D6   : use D7 model as approximation (features partially populated)
    """
    scores    = np.zeros(len(df))
    threshold = np.zeros(len(df))

    mask_d0 = df["days_since_install"] == 0   # install-day → D0 model
    mask_d7 = df["days_since_install"] >= 1   # everyone else → D7 model

    result_X = pd.DataFrame(index=df.index)

    if mask_d0.any() and artifact_d0 is not None:
        sc, X0, fc, thr = _score_segment(df[mask_d0], artifact_d0, D0_CATEGORICAL_COLS)
        scores[mask_d0.values]    = sc
        threshold[mask_d0.values] = thr
        result_X = pd.concat([result_X, X0])

    if mask_d7.any() and artifact_d7 is not None:
        sc, X7, fc, thr = _score_segment(df[mask_d7], artifact_d7, CATEGORICAL_COLS)
        scores[mask_d7.values]    = sc
        threshold[mask_d7.values] = thr
        result_X = pd.concat([result_X, X7])

    # D7 model covers most users; use its threshold as default
    thr_default = artifact_d7.get("threshold", 0.5) if artifact_d7 else 0.5
    return scores, result_X, thr_default


def compute_shap_top3(model, X: pd.DataFrame, user_ids: list, scores: np.ndarray) -> pd.DataFrame:
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]

    rows = []
    for i, uid in enumerate(user_ids):
        abs_sv = np.abs(sv[i])
        top3   = np.argsort(abs_sv)[::-1][:3]
        for rank, idx in enumerate(top3, start=1):
            rows.append({
                "user_pseudo_id": uid,
                "rank":           rank,
                "feature_name":   X.columns[idx],
                "feature_value":  float(X.iloc[i, idx]),
                "shap_value":     float(sv[i, idx]),
            })
    return pd.DataFrame(rows)


# ── Insert helpers ─────────────────────────────────────────────────────────────

def insert_predictions(client: Client, pred_rows: list):
    client.execute(
        f"INSERT INTO {MART_PREDICT_TABLE} "
        "(prediction_date, user_pseudo_id, install_date, days_since_install, "
        " subscription_status, user_tier, purchase_score, risk_tier, "
        " top_intent_signal, recommended_action, model_version) VALUES",
        pred_rows,
    )


def insert_shap(client: Client, shap_rows: list):
    client.execute(
        f"INSERT INTO {MART_SHAP_TABLE} "
        "(prediction_date, user_pseudo_id, rank, feature_name, feature_value, shap_value) VALUES",
        shap_rows,
    )


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date",    default=None, help="Snapshot date YYYY-MM-DD (default: today)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_date = args.date or datetime.date.today().isoformat()
    print(f"Purchase prediction — snapshot_date={run_date}")

    client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)

    # 1. Fetch features
    df = fetch_features(client, run_date)
    if df.empty:
        print(f"No feature rows for {run_date} — run build_feature_mart.py first.")
        return
    print(f"  Scoring {len(df):,} users")

    # 2. Add derived features
    df = add_derived_features(df)

    # 3. Load models (gracefully handle missing files)
    artifact_d0 = joblib.load(MODEL_FILE_D0) if os.path.exists(MODEL_FILE_D0) else None
    artifact_d7 = joblib.load(MODEL_FILE_D7) if os.path.exists(MODEL_FILE_D7) else None
    if artifact_d0 is None:
        print("  WARNING: D0 model not found — install-day users will score 0")
    if artifact_d7 is None:
        print("  WARNING: D7 model not found — returning users will score 0")

    # 4. Score — route by days_since_install
    scores, X, threshold = score(df, artifact_d0, artifact_d7)
    df["purchase_score"] = scores
    df["risk_tier"] = [assign_risk_tier(s) for s in scores]

    n_d0 = (df["days_since_install"] == 0).sum()
    n_d7 = (df["days_since_install"] >= 7).sum()
    n_predicted = (scores >= threshold).sum()
    print(f"  D0 users={n_d0:,}  D7+ users={n_d7:,}")
    print(f"  Threshold={threshold:.4f}  predicted buyers={n_predicted:,} "
          f"({n_predicted/len(df)*100:.1f}%)")

    tier_counts = df["risk_tier"].value_counts()
    print("  Risk tier distribution:")
    for tier in ["very_hot", "hot", "warm", "cold"]:
        n = tier_counts.get(tier, 0)
        pct = n / len(df) * 100
        print(f"    {tier:10s}: {n:5,}  ({pct:.1f}%)")

    # 5. SHAP on top-1000 by score — use whichever model scored each user
    top_n = min(1000, len(df))
    top_idx = np.argsort(scores)[::-1][:top_n]
    top_df  = df.iloc[top_idx].reset_index(drop=True)
    uid_top = top_df["user_pseudo_id"].tolist()
    sc_top  = scores[top_idx]

    # Re-prepare top users through their respective models for SHAP
    mask_d0_top = top_df["days_since_install"] == 0
    mask_d7_top = top_df["days_since_install"] >= 1

    shap_parts = []
    if mask_d0_top.any() and artifact_d0 is not None:
        _, X0, _, _ = _score_segment(top_df[mask_d0_top], artifact_d0, D0_CATEGORICAL_COLS)
        uid0 = top_df[mask_d0_top]["user_pseudo_id"].tolist()
        shap_parts.append(compute_shap_top3(artifact_d0["model"], X0, uid0, sc_top[mask_d0_top.values]))
    if mask_d7_top.any() and artifact_d7 is not None:
        _, X7, _, _ = _score_segment(top_df[mask_d7_top], artifact_d7, CATEGORICAL_COLS)
        uid7 = top_df[mask_d7_top]["user_pseudo_id"].tolist()
        shap_parts.append(compute_shap_top3(artifact_d7["model"], X7, uid7, sc_top[mask_d7_top.values]))

    print(f"  Computing SHAP for top {top_n} users …")
    shap_df = pd.concat(shap_parts, ignore_index=True) if shap_parts else pd.DataFrame()

    # Map top SHAP feature → action for each user
    top1_shap = shap_df[shap_df["rank"] == 1].set_index("user_pseudo_id")

    def get_action(uid):
        if uid in top1_shap.index:
            return recommended_action(top1_shap.loc[uid, "feature_name"])
        return DEFAULT_ACTION

    def get_top_signal(uid):
        if uid in top1_shap.index:
            return top1_shap.loc[uid, "feature_name"]
        return ""

    if args.dry_run:
        print("\nDRY RUN — no inserts.")
        hot_users = df[df["risk_tier"].isin(["hot", "very_hot"])]
        print(f"  Hot+Very-hot users: {len(hot_users):,}")
        print(f"  Top-10 by score:")
        top10 = df.nlargest(10, "purchase_score")[
            ["user_pseudo_id", "purchase_score", "risk_tier",
             "days_since_install", "subscription_status", "paywall_funnel_depth"]
        ]
        print(top10.to_string(index=False))
        return

    # 6. Build insert rows
    pred_date = datetime.date.fromisoformat(run_date)

    pred_rows = [
        (
            pred_date,
            row.user_pseudo_id,
            row.install_date.date() if hasattr(row.install_date, "date") else row.install_date,
            int(row.days_since_install),
            str(row.subscription_status),
            str(row.user_tier),
            float(row.purchase_score),
            str(row.risk_tier),
            get_top_signal(row.user_pseudo_id),
            get_action(row.user_pseudo_id),
            MODEL_VERSION_D0 if row.days_since_install == 0 else MODEL_VERSION_D7,
        )
        for row in df.itertuples()
    ]

    shap_rows = [
        (
            pred_date,
            r.user_pseudo_id,
            int(r.rank),
            r.feature_name,
            float(r.feature_value),
            float(r.shap_value),
        )
        for r in shap_df.itertuples()
    ]

    print(f"  Inserting {len(pred_rows):,} prediction rows …")
    insert_predictions(client, pred_rows)

    print(f"  Inserting {len(shap_rows):,} SHAP rows (top {top_n} users × 3) …")
    insert_shap(client, shap_rows)

    print("Done.")


if __name__ == "__main__":
    main()
