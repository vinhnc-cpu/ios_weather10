"""
M5 — Churn Risk Model: P(no session in next 30d).

Label: will_churn_30d = 1 if user has NO session_start event in the 30 days
       following snapshot_date. Expect ~20-30% positive rate (less imbalanced
       than purchase model; scale_pos_weight auto-computed per class ratio).

Usage:
  python training/train_churn_model.py [--no-tune]
  python training/train_churn_model.py [--no-tune] [--skip-fetch]
"""
import argparse, os, sys, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
import shap
import mlflow
import mlflow.lightgbm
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
    TEST_WINDOW_DAYS, VAL_WINDOW_DAYS,
    PLOTS_DIR, MLFLOW_EXP,
)
from features.feature_engineering import (
    ALL_FEATURE_COLS, CATEGORICAL_COLS,
    add_derived_features,
)

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL_FILE   = "models/lgbm_churn_30d.pkl"
CHURN_WINDOW = 30
LABEL_COL    = "will_churn_30d"

# ClickHouse bug: SELECT f.* with ANY LEFT JOIN produces invalid chunk sizes.
# Fix: two separate queries + Python-side label computation.
FEATURE_SQL = """
SELECT *
FROM {feature_table} FINAL
WHERE days_since_install >= 0
  AND snapshot_date <= today() - {window}
"""

SESSION_SQL = """
SELECT user_pseudo_id, event_date
FROM {source}
WHERE event_name = 'session_start'
  AND event_date >= (
      SELECT min(snapshot_date)
      FROM {feature_table} FINAL
      WHERE days_since_install >= 0
        AND snapshot_date <= today() - {window}
  )
"""

DEFAULT_PARAMS = {
    "num_leaves":        63,
    "learning_rate":     0.05,
    "n_estimators":      500,
    "min_child_samples": 30,
    "subsample":         0.8,
    "colsample_bytree":  0.8,
    "reg_alpha":         0.5,
    "reg_lambda":        2.0,
    "min_child_weight":  0.1,
}


# ── Data ───────────────────────────────────────────────────────────────────────

def fetch_labeled(client: Client) -> pd.DataFrame:
    import bisect

    # Step 1: features
    rows, columns = client.execute(
        FEATURE_SQL.format(feature_table=MART_FEATURE_TABLE, window=CHURN_WINDOW),
        with_column_types=True,
    )
    col_names = [c[0] for c in columns]
    df = pd.DataFrame(rows, columns=col_names)
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["install_date"]  = pd.to_datetime(df["install_date"])
    print(f"  Features loaded: {len(df):,} rows")

    # Step 2: sessions (only dates we need)
    sess_rows, _ = client.execute(
        SESSION_SQL.format(feature_table=MART_FEATURE_TABLE, source=SOURCE_TABLE, window=CHURN_WINDOW),
        with_column_types=True,
    )
    df_sess = pd.DataFrame(sess_rows, columns=["user_pseudo_id", "event_date"])
    df_sess["event_date"] = pd.to_datetime(df_sess["event_date"])
    print(f"  Session events loaded: {len(df_sess):,} rows")

    # Step 3: label — for each (user, snapshot_date), any session in (snap, snap+30]?
    # Build sorted session-date list per user for O(log k) lookup
    sess_dict = (
        df_sess.groupby("user_pseudo_id")["event_date"]
        .apply(lambda x: sorted(x.tolist()))
        .to_dict()
    )
    window_delta = pd.Timedelta(days=CHURN_WINDOW)

    def _churn_label(user_id, snap):
        sessions = sess_dict.get(user_id)
        if not sessions:
            return 1
        idx = bisect.bisect_right(sessions, snap)
        if idx < len(sessions) and sessions[idx] <= snap + window_delta:
            return 0   # has session in window → retained
        return 1       # no session in window → churned

    df["will_churn_30d"] = [
        _churn_label(uid, snap)
        for uid, snap in zip(df["user_pseudo_id"], df["snapshot_date"])
    ]

    # Dedup: prefer will_churn_30d=0 (retained user wins on same key)
    df = df.sort_values(LABEL_COL, ascending=True).drop_duplicates(
        subset=["user_pseudo_id", "snapshot_date"], keep="first"
    )
    return df


def temporal_split(df: pd.DataFrame):
    max_date = df["snapshot_date"].max()
    test_cut = max_date - pd.Timedelta(days=TEST_WINDOW_DAYS)
    val_cut  = test_cut - pd.Timedelta(days=VAL_WINDOW_DAYS)

    test       = df[df["snapshot_date"] >  test_cut]
    train_full = df[df["snapshot_date"] <= test_cut]
    val        = train_full[train_full["snapshot_date"] >  val_cut]
    train      = train_full[train_full["snapshot_date"] <= val_cut]

    for name, split in [("train", train), ("val", val), ("test", test)]:
        rate = split[LABEL_COL].mean()
        print(f"  {name:5s}: {split['snapshot_date'].min().date()} → "
              f"{split['snapshot_date'].max().date()}  "
              f"n={len(split):,}  churn_rate={rate:.4f} ({rate*100:.2f}%)")
    return train, val, test


def load_splits():
    return (
        pd.read_parquet("data/train_churn.parquet"),
        pd.read_parquet("data/val_churn.parquet"),
        pd.read_parquet("data/test_churn.parquet"),
    )


def prep_xy(df: pd.DataFrame, encoder=None, fit: bool = False):
    feat_cols = [c for c in ALL_FEATURE_COLS if c in df.columns]
    X = df[feat_cols].copy()
    y = df[LABEL_COL].values.astype(np.int8)

    cat_present = [c for c in CATEGORICAL_COLS if c in X.columns]
    for c in cat_present:
        X[c] = X[c].fillna("").astype(str)

    if fit:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X[cat_present] = encoder.fit_transform(X[cat_present])
    elif encoder is not None:
        X[cat_present] = encoder.transform(X[cat_present])

    return X, y, encoder


# ── Metrics ────────────────────────────────────────────────────────────────────

def find_best_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    prec, rec, thresholds = precision_recall_curve(y_true, y_score)
    prec = prec[:-1]
    rec  = rec[:-1]
    f1   = 2 * prec * rec / (prec + rec + 1e-9)
    return float(thresholds[f1.argmax()])


def eval_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict:
    pred = (y_score >= threshold).astype(int)
    return {
        "threshold": threshold,
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall":    recall_score(y_true, pred, zero_division=0),
        "f1":        f1_score(y_true, pred, zero_division=0),
    }


def precision_at_top_k(y_true, y_score, k_pct=0.05):
    n = max(1, int(len(y_score) * k_pct))
    top_idx = np.argsort(y_score)[::-1][:n]
    mask = np.zeros(len(y_true), dtype=int)
    mask[top_idx] = 1
    return precision_score(y_true, mask, zero_division=0)


def lift_at_top_k(y_true, y_score, k_pct=0.05):
    base = y_true.mean()
    return precision_at_top_k(y_true, y_score, k_pct) / base if base > 0 else 0.0


# ── CV ─────────────────────────────────────────────────────────────────────────

def walk_forward_cv(df_full: pd.DataFrame, params: dict, n_folds: int = 3):
    df_full   = df_full.sort_values("snapshot_date").reset_index(drop=True)
    dates     = np.sort(df_full["snapshot_date"].unique())
    fold_size = len(dates) // (n_folds + 1)
    aps = []

    for fold in range(n_folds):
        train_dates = dates[:fold_size * (fold + 1)]
        val_dates   = dates[fold_size * (fold + 1): fold_size * (fold + 2)]
        fold_train  = df_full[df_full["snapshot_date"].isin(train_dates)]
        fold_val    = df_full[df_full["snapshot_date"].isin(val_dates)]

        Xtr, ytr, enc = prep_xy(fold_train, fit=True)
        Xv,  yv,  _   = prep_xy(fold_val,   encoder=enc)

        # Churn is less imbalanced; scale_pos_weight still helps at low churn rates
        pos_weight = max((ytr == 0).sum() / max((ytr == 1).sum(), 1), 1)
        model = lgb.LGBMClassifier(
            **params, scale_pos_weight=pos_weight, random_state=42, n_jobs=-1,
        )
        model.fit(
            Xtr, ytr,
            eval_set=[(Xv, yv)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
        )
        ap = average_precision_score(yv, model.predict_proba(Xv)[:, 1])
        aps.append(ap)
        print(f"  fold {fold+1}/{n_folds}: AP={ap:.4f}  "
              f"(churners in val: {yv.sum():,}/{len(yv):,}  "
              f"churn_rate={yv.mean()*100:.1f}%)")

    return np.mean(aps), np.std(aps)


# ── Optuna ─────────────────────────────────────────────────────────────────────

def make_objective(df: pd.DataFrame):
    def objective(trial):
        params = {
            "num_leaves":        trial.suggest_int("num_leaves", 31, 127),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "n_estimators":      trial.suggest_int("n_estimators", 300, 1000),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "min_child_weight":  trial.suggest_float("min_child_weight", 1e-3, 10.0, log=True),
        }
        ap, _ = walk_forward_cv(df, params)
        return ap
    return objective


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-tune",    action="store_true",
                        help="Skip Optuna, use DEFAULT_PARAMS")
    parser.add_argument("--n-trials",   type=int, default=100)
    parser.add_argument("--skip-fetch", action="store_true",
                        help="Load from data/train_churn.parquet (skip CH fetch)")
    args = parser.parse_args()

    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)
    os.makedirs("data", exist_ok=True)

    # ── Fetch + split ──────────────────────────────────────────────────────────
    if not args.skip_fetch:
        client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)
        print("Fetching churn labeled data …")
        df = fetch_labeled(client)
        df = add_derived_features(df)
        imbalance = (1 - df[LABEL_COL].mean()) / max(df[LABEL_COL].mean(), 1e-9)
        print(f"  Rows: {len(df):,}  churn_rate={df[LABEL_COL].mean()*100:.2f}%  "
              f"imbalance ~{imbalance:.1f}:1")
        print("Temporal split:")
        train, val, test = temporal_split(df)
        train.to_parquet("data/train_churn.parquet", index=False)
        val.to_parquet("data/val_churn.parquet",     index=False)
        test.to_parquet("data/test_churn.parquet",   index=False)
        print("Saved: data/train_churn.parquet, data/val_churn.parquet, data/test_churn.parquet")
    else:
        print("Loading from data/ …")
        train, val, test = load_splits()

    train_val = pd.concat([train, val], ignore_index=True)
    base_rate = train[LABEL_COL].mean()
    imb = (1 - base_rate) / max(base_rate, 1e-9)
    print(f"\nTrain churn rate: {base_rate:.4f}  imbalance ~{imb:.1f}:1")

    mlflow.set_experiment(MLFLOW_EXP)

    with mlflow.start_run(run_name="churn_30d"):

        mlflow.log_params({"no_tune": args.no_tune, "window": CHURN_WINDOW})

        # ── Hyperparameter tuning ──────────────────────────────────────────────
        if args.no_tune:
            best_params = DEFAULT_PARAMS
        else:
            print(f"\nOptuna ({args.n_trials} trials, metric=AP) …")
            study = optuna.create_study(direction="maximize")
            study.optimize(
                make_objective(train_val),
                n_trials=args.n_trials,
                show_progress_bar=True,
            )
            best_params = study.best_params
            print(f"Best CV AP: {study.best_value:.4f}")
            mlflow.log_metric("cv_ap_best", study.best_value)
            mlflow.log_params(best_params)

        # ── Final model on train+val ───────────────────────────────────────────
        Xtr,  ytr,  enc = prep_xy(train_val, fit=True)
        Xval, yval, _   = prep_xy(val,  encoder=enc)
        Xte,  yte,  _   = prep_xy(test, encoder=enc)

        pos_weight = max((ytr == 0).sum() / max((ytr == 1).sum(), 1), 1)
        print(f"scale_pos_weight = {pos_weight:.2f}  "
              f"(churn_rate={ytr.mean()*100:.1f}%)")

        model = lgb.LGBMClassifier(
            **best_params, scale_pos_weight=pos_weight, random_state=42, n_jobs=-1,
        )
        model.fit(
            Xtr, ytr,
            eval_set=[(Xval, yval)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)],
        )

        # ── Threshold tuning (F1 on val) ───────────────────────────────────────
        val_scores = model.predict_proba(Xval)[:, 1]
        best_thr   = find_best_threshold(yval, val_scores)
        val_m      = eval_at_threshold(yval, val_scores, best_thr)
        print(f"\nThreshold (F1-tuned on val) → {best_thr:.4f}")
        print(f"  Val: P={val_m['precision']:.3f}  R={val_m['recall']:.3f}  "
              f"F1={val_m['f1']:.3f}")

        # ── Test metrics — report both PR-AUC and ROC-AUC ─────────────────────
        test_scores = model.predict_proba(Xte)[:, 1]
        auc  = roc_auc_score(yte, test_scores)
        ap   = average_precision_score(yte, test_scores)
        p5   = precision_at_top_k(yte, test_scores, 0.05)
        lift = lift_at_top_k(yte, test_scores, 0.05)
        thr_m = eval_at_threshold(yte, test_scores, best_thr)

        print(f"\nTest metrics:")
        print(f"  ROC-AUC       : {auc:.4f}")
        print(f"  PR-AUC        : {ap:.4f}  (baseline={yte.mean():.4f})")
        print(f"  Precision@5%  : {p5:.4f}")
        print(f"  Lift@5%       : {lift:.2f}x")
        print(f"  Threshold     : {best_thr:.4f}  P={thr_m['precision']:.3f}  "
              f"R={thr_m['recall']:.3f}  F1={thr_m['f1']:.3f}")

        mlflow.log_metrics({
            "test_roc_auc":   auc,
            "test_ap":        ap,
            "test_p5":        p5,
            "test_lift5":     lift,
            "best_threshold": best_thr,
            "test_precision": thr_m["precision"],
            "test_recall":    thr_m["recall"],
            "test_f1":        thr_m["f1"],
        })

        # ── Plots ──────────────────────────────────────────────────────────────
        feat_names = Xtr.columns.tolist()

        prec_c, rec_c, thr_c = precision_recall_curve(yte, test_scores)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(rec_c, prec_c, color="#2a78d6", lw=2, label=f"AP={ap:.3f}")
        ax.axhline(yte.mean(), color="#898781", lw=1, ls="--",
                   label=f"baseline={yte.mean():.3f}")
        idx_thr = min(np.searchsorted(thr_c, best_thr), len(prec_c) - 2)
        ax.scatter([rec_c[idx_thr]], [prec_c[idx_thr]], color="#e05c38", zorder=5, s=80,
                   label=f"threshold={best_thr:.3f}")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title("PR Curve — will_churn_30d"); ax.legend()
        fig.tight_layout()
        pr_path = f"{PLOTS_DIR}/pr_curve_churn_30d.png"
        fig.savefig(pr_path, dpi=120); plt.close(fig)
        mlflow.log_artifact(pr_path)

        imp = (pd.Series(model.feature_importances_, index=feat_names)
               .sort_values(ascending=True).tail(25))
        fig, ax = plt.subplots(figsize=(8, 9))
        imp.plot.barh(ax=ax, color="#2a78d6")
        ax.set_title("Top-25 Feature Importance — will_churn_30d")
        fig.tight_layout()
        fi_path = f"{PLOTS_DIR}/feature_importance_churn_30d.png"
        fig.savefig(fi_path, dpi=120); plt.close(fig)
        mlflow.log_artifact(fi_path)

        # ── SHAP ───────────────────────────────────────────────────────────────
        print("Computing SHAP …")
        shap_idx = np.random.choice(len(Xte), min(2000, len(Xte)), replace=False)
        Xs  = Xte.iloc[shap_idx]
        exp = shap.TreeExplainer(model)
        sv  = exp.shap_values(Xs)
        if isinstance(sv, list):
            sv = sv[1]
        fig, _ = plt.subplots(figsize=(8, 9))
        shap.summary_plot(sv, Xs, show=False, plot_size=None)
        plt.tight_layout()
        shap_path = f"{PLOTS_DIR}/shap_churn_30d.png"
        plt.savefig(shap_path, dpi=120); plt.close()
        mlflow.log_artifact(shap_path)

        # ── Save artifact ──────────────────────────────────────────────────────
        artifact = {
            "model":        model,
            "encoder":      enc,
            "feature_cols": feat_names,
            "threshold":    best_thr,
            "label":        LABEL_COL,
            "window":       CHURN_WINDOW,
        }
        joblib.dump(artifact, MODEL_FILE)
        mlflow.log_artifact(MODEL_FILE)
        print(f"\nModel saved: {MODEL_FILE}  (threshold={best_thr:.4f})")


if __name__ == "__main__":
    main()
