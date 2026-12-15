"""
D0 Trial Prediction Model.

Predict which install-day users will start a trial (rc_trial_start) within 7 days.

Key difference from purchase label:
  - Label window is INCLUSIVE of D0: event_date >= snapshot_date (not strictly after)
  - This captures 95.9% of trial events that happen on install day itself

Population : days_since_install = 0
Label      : rc_trial_start fires in [snapshot_date, snapshot_date + 7]
Features   : D0 feature set (geo, device, ATT, acq, sub2_views_d0, offering)
Model      : LightGBM with Optuna tuning
Output     : models/lgbm_trial_d0.pkl

Usage:
  python training/train_d0_trial_model.py
  python training/train_d0_trial_model.py --no-tune
  python training/train_d0_trial_model.py --n-trials 50
"""
import argparse, bisect, datetime, os, sys, warnings
from collections import defaultdict
import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
import optuna
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score,
    precision_recall_curve,
)
from sklearn.preprocessing import OrdinalEncoder
from clickhouse_driver import Client

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import (
    CH_HOST, CH_PORT, CH_USER, CH_PASSWORD,
    SOURCE_TABLE, MART_FEATURE_TABLE,
    PURCHASE_WINDOW, TEST_WINDOW_DAYS, VAL_WINDOW_DAYS,
)
from features.feature_engineering import D0_ALL_FEATURE_COLS, D0_CATEGORICAL_COLS

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL_FILE = "models/lgbm_trial_d0.pkl"

# ── SQLs ───────────────────────────────────────────────────────────────────────

FEATURE_SQL = """
SELECT *
FROM {feature_table} FINAL
WHERE days_since_install = 0
  AND snapshot_date <= today() - {window}
"""

# Trial label: INCLUSIVE of D0 (event_date >= snapshot_date)
# This captures trials that fire on install day itself (95.9% of all trials)
TRIAL_EV_SQL = """
SELECT user_pseudo_id, event_date
FROM {source}
WHERE event_name = 'rc_trial_start'
  AND event_date >= toDate('{min_date}')
  AND event_date <= toDate('{max_date}')
"""

DEFAULT_PARAMS = {
    "num_leaves": 63,
    "learning_rate": 0.05,
    "n_estimators": 500,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "min_child_weight": 0.1,
}

# ── Label helpers ──────────────────────────────────────────────────────────────

def _build_idx(rows):
    idx = defaultdict(list)
    for uid, d in rows:
        idx[uid].append(d)
    for uid in idx:
        idx[uid].sort()
    return idx


def _in_window(idx, uid, w0, w1):
    dates = idx.get(uid)
    if not dates:
        return False
    i = bisect.bisect_left(dates, w0)
    return i < len(dates) and dates[i] <= w1


def fetch_labeled(client):
    rows, cols = client.execute(
        FEATURE_SQL.format(
            feature_table=MART_FEATURE_TABLE,
            window=PURCHASE_WINDOW,
        ),
        with_column_types=True,
    )
    df = pd.DataFrame(rows, columns=[c[0] for c in cols])
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["install_date"]  = pd.to_datetime(df["install_date"])

    if df.empty:
        return df

    # Date range for trial event lookup — inclusive of D0
    min_ev = df["snapshot_date"].min().date().isoformat()
    max_ev = (df["snapshot_date"].max().date() + datetime.timedelta(days=PURCHASE_WINDOW)).isoformat()

    tr_rows = client.execute(
        TRIAL_EV_SQL.format(source=SOURCE_TABLE, min_date=min_ev, max_date=max_ev)
    )

    tr_idx  = _build_idx(tr_rows)
    window  = datetime.timedelta(days=PURCHASE_WINDOW)

    labels = []
    for uid, snap in zip(df["user_pseudo_id"], df["snapshot_date"]):
        snap_d = snap.date() if hasattr(snap, "date") else snap
        w0 = snap_d                      # inclusive — captures D0 trials
        w1 = snap_d + window
        labels.append(1 if _in_window(tr_idx, uid, w0, w1) else 0)

    df["will_trial_7d"] = labels
    df = df.drop_duplicates(subset=["user_pseudo_id", "snapshot_date"])
    return df


def temporal_split(df):
    max_date = df["snapshot_date"].max()
    test_cut = max_date - pd.Timedelta(days=TEST_WINDOW_DAYS)
    val_cut  = test_cut - pd.Timedelta(days=VAL_WINDOW_DAYS)

    test       = df[df["snapshot_date"] >  test_cut]
    train_full = df[df["snapshot_date"] <= test_cut]
    val        = train_full[train_full["snapshot_date"] >  val_cut]
    train      = train_full[train_full["snapshot_date"] <= val_cut]

    for name, split in [("train", train), ("val", val), ("test", test)]:
        rate = split["will_trial_7d"].mean()
        print(f"  {name:5s}: {split['snapshot_date'].min().date()} → "
              f"{split['snapshot_date'].max().date()}  "
              f"n={len(split):,}  trial_rate={rate:.4f} ({rate*100:.2f}%)")
    return train, val, test


def prep_xy(df, encoder=None, fit=False):
    feat_cols = [c for c in D0_ALL_FEATURE_COLS if c in df.columns]
    X = df[feat_cols].copy()
    y = df["will_trial_7d"].values.astype(np.int8)

    cat = [c for c in D0_CATEGORICAL_COLS if c in X.columns]
    for c in cat:
        X[c] = X[c].fillna("").astype(str)
    if fit:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X[cat] = encoder.fit_transform(X[cat])
    elif encoder is not None and cat:
        X[cat] = encoder.transform(X[cat])

    return X, y, feat_cols, encoder


def find_threshold(y_true, y_score, min_recall=0.20):
    prec, rec, thr = precision_recall_curve(y_true, y_score)
    prec, rec = prec[:-1], rec[:-1]
    mask = rec >= min_recall
    if mask.any():
        best = int(prec[mask].argmax())
        best = np.where(mask)[0][int(prec[mask].argmax())]
        return float(thr[best])
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    return float(thr[f1.argmax()])


def walk_forward_cv(df_full, params, n_folds=3):
    df_full = df_full.sort_values("snapshot_date").reset_index(drop=True)
    dates = np.sort(df_full["snapshot_date"].unique())
    fold_size = len(dates) // (n_folds + 1)
    aps = []
    for fold in range(n_folds):
        tr_dates  = dates[:fold_size * (fold + 1)]
        val_dates = dates[fold_size * (fold + 1): fold_size * (fold + 2)]
        fold_tr  = df_full[df_full["snapshot_date"].isin(tr_dates)]
        fold_val = df_full[df_full["snapshot_date"].isin(val_dates)]
        Xtr, ytr, _, enc = prep_xy(fold_tr, fit=True)
        Xv,  yv,  _, _   = prep_xy(fold_val, encoder=enc)
        pos_w = max((ytr == 0).sum() / max((ytr == 1).sum(), 1), 1)
        m = lgb.LGBMClassifier(**params, scale_pos_weight=pos_w, random_state=42, n_jobs=-1)
        m.fit(Xtr, ytr, eval_set=[(Xv, yv)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
        ap = average_precision_score(yv, m.predict_proba(Xv)[:,1])
        aps.append(ap)
        print(f"  fold {fold+1}/{n_folds}: AP={ap:.4f}  (trials in val: {yv.sum():,}/{len(yv):,})")
    return np.mean(aps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-tune",  action="store_true")
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--skip-fetch", action="store_true")
    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)
    os.makedirs("data",   exist_ok=True)

    if args.skip_fetch:
        print("Loading from data/ …")
        train = pd.read_parquet("data/train_trial_d0.parquet")
        val   = pd.read_parquet("data/val_trial_d0.parquet")
        test  = pd.read_parquet("data/test_trial_d0.parquet")
    else:
        client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)
        print("Fetching D0 trial labeled data …")
        df = fetch_labeled(client)
        print(f"  Raw rows  : {len(df):,}")
        print(f"  Trials    : {df['will_trial_7d'].sum():,}  ({df['will_trial_7d'].mean()*100:.2f}%)")
        print(f"  Imbalance : ~{(1-df['will_trial_7d'].mean())/max(df['will_trial_7d'].mean(),1e-9):.0f}:1")
        print("\nTemporal split:")
        train, val, test = temporal_split(df)
        train.to_parquet("data/train_trial_d0.parquet", index=False)
        val.to_parquet("data/val_trial_d0.parquet",     index=False)
        test.to_parquet("data/test_trial_d0.parquet",   index=False)

    train_val = pd.concat([train, val], ignore_index=True)

    if args.no_tune:
        best_params = DEFAULT_PARAMS
    else:
        print(f"\nOptuna ({args.n_trials} trials) …")
        def objective(trial):
            params = {
                "num_leaves":        trial.suggest_int("num_leaves", 31, 127),
                "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "n_estimators":      trial.suggest_int("n_estimators", 300, 1000),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_alpha":         trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                "reg_lambda":        trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                "min_child_weight":  trial.suggest_float("min_child_weight", 1e-3, 10.0, log=True),
            }
            return walk_forward_cv(train_val, params)
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=args.n_trials, show_progress_bar=True)
        best_params = study.best_params
        print(f"Best CV AP: {study.best_value:.4f}")

    # Final model
    Xtr, ytr, feat_cols, enc = prep_xy(train_val, fit=True)
    Xval, yval, _, _ = prep_xy(val, encoder=enc)
    Xte,  yte,  _, _ = prep_xy(test, encoder=enc)

    pos_w = max((ytr == 0).sum() / max((ytr == 1).sum(), 1), 1)
    print(f"\nscale_pos_weight = {pos_w:.1f}")

    model = lgb.LGBMClassifier(**best_params, scale_pos_weight=pos_w, random_state=42, n_jobs=-1)
    model.fit(Xtr, ytr, eval_set=[(Xval, yval)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)])

    val_scores  = model.predict_proba(Xval)[:,1]
    test_scores = model.predict_proba(Xte)[:,1]

    # Threshold: precision_at_recall20 (capture more trials)
    best_thr = find_threshold(yval, val_scores, min_recall=0.20)
    print(f"\nThreshold (recall>=20%) → {best_thr:.4f}")

    # Check percentile distribution on test
    base = yte.mean()
    print(f"\nTest score distribution (base={base:.4f}):")
    for pct in [0.5, 1, 2, 5, 10]:
        thr = np.percentile(test_scores, 100-pct)
        mask = test_scores >= thr
        n = mask.sum()
        p = yte[mask].mean() if n else 0
        r = yte[mask].sum()/yte.sum() if yte.sum() else 0
        print(f"  top {pct:4.1f}%  thr={thr:.4f}  shown={n:5}  P={p:.3f}  R={r:.3f}  exp={n*p:.1f}")

    auc = roc_auc_score(yte, test_scores)
    ap  = average_precision_score(yte, test_scores)
    pred = (test_scores >= best_thr).astype(int)
    p_thr = precision_score(yte, pred, zero_division=0)
    r_thr = recall_score(yte, pred, zero_division=0)

    print(f"\nTest metrics:")
    print(f"  ROC-AUC       : {auc:.4f}")
    print(f"  PR-AUC        : {ap:.4f}  (baseline={base:.4f})")
    print(f"  Threshold {best_thr:.4f}: P={p_thr:.3f}  R={r_thr:.3f}  shown={pred.sum()}")

    artifact = {
        "model":        model,
        "encoder":      enc,
        "feature_cols": feat_cols,
        "threshold":    best_thr,
        "label":        "will_trial_7d",
        "cohort":       "d0_trial",
    }
    joblib.dump(artifact, MODEL_FILE)
    print(f"\nModel saved: {MODEL_FILE}")


if __name__ == "__main__":
    main()
