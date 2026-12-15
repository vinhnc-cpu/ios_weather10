"""
Train inactive prediction model.

- LightGBM binary classifier: target = inactive_7d
- Walk-forward 3-fold CV (temporal split by snapshot_date)
- Optuna 100 trials hyperparameter tuning
- MLflow logging: AUC-ROC, Precision@top10%, feature importance, SHAP values
- Output: models/lgbm_inactive_7d.pkl

Usage:
  python train_model.py
  python train_model.py --no-tune   # skip Optuna, use default params
  python train_model.py --cv-only   # CV + report, no final model
"""
import argparse
import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
import shap
import mlflow
import mlflow.lightgbm
import optuna
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score
from sklearn.preprocessing import OrdinalEncoder

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import MODEL_FILE, PLOTS_DIR, MLFLOW_EXP, INACTIVE_THRESHOLD
from features.feature_engineering import ALL_FEATURE_COLS, CATEGORICAL_COLS

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ── Data loading ───────────────────────────────────────────────────────────────

def load_splits():
    train = pd.read_parquet("data/train.parquet")
    val   = pd.read_parquet("data/val.parquet")
    test  = pd.read_parquet("data/test.parquet")
    return train, val, test


def prep_xy(df: pd.DataFrame, encoder=None, fit=False):
    feat_cols = [c for c in ALL_FEATURE_COLS if c in df.columns]
    X = df[feat_cols].copy()
    y = df["inactive_7d"].values.astype(np.int8)

    for col in CATEGORICAL_COLS:
        if col in X.columns:
            X[col] = X[col].fillna("").astype(str)

    if fit:
        cat_cols_present = [c for c in CATEGORICAL_COLS if c in X.columns]
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X[cat_cols_present] = encoder.fit_transform(X[cat_cols_present])
    elif encoder is not None:
        cat_cols_present = [c for c in CATEGORICAL_COLS if c in X.columns]
        X[cat_cols_present] = encoder.transform(X[cat_cols_present])

    return X, y, encoder


# ── Walk-forward CV ────────────────────────────────────────────────────────────

def walk_forward_cv(df_full: pd.DataFrame, params: dict, n_folds: int = 3):
    df_full = df_full.sort_values("snapshot_date").reset_index(drop=True)
    dates = sorted(df_full["snapshot_date"].unique())
    fold_size = len(dates) // (n_folds + 1)

    aucs = []
    for fold in range(n_folds):
        train_end_idx = fold_size * (fold + 1)
        val_start_idx = train_end_idx
        val_end_idx   = val_start_idx + fold_size

        train_dates = dates[:train_end_idx]
        val_dates   = dates[val_start_idx:val_end_idx]

        fold_train = df_full[df_full["snapshot_date"].isin(train_dates)]
        fold_val   = df_full[df_full["snapshot_date"].isin(val_dates)]

        Xtr, ytr, enc = prep_xy(fold_train, fit=True)
        Xv, yv, _     = prep_xy(fold_val, encoder=enc)

        pos_weight = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
        model = lgb.LGBMClassifier(
            **params,
            scale_pos_weight=pos_weight,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(
            Xtr, ytr,
            eval_set=[(Xv, yv)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
        )
        pred = model.predict_proba(Xv)[:, 1]
        auc = roc_auc_score(yv, pred)
        aucs.append(auc)
        print(f"  fold {fold+1}/{n_folds}: AUC={auc:.4f}")

    return np.mean(aucs), np.std(aucs)


# ── Optuna objective ───────────────────────────────────────────────────────────

def make_objective(df_train_val: pd.DataFrame):
    def objective(trial):
        params = {
            "num_leaves":       trial.suggest_int("num_leaves", 31, 127),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "n_estimators":     trial.suggest_int("n_estimators", 200, 1000),
            "min_child_samples":trial.suggest_int("min_child_samples", 20, 200),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        auc, _ = walk_forward_cv(df_train_val, params, n_folds=3)
        return auc
    return objective


DEFAULT_PARAMS = {
    "num_leaves": 63,
    "learning_rate": 0.05,
    "n_estimators": 500,
    "min_child_samples": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
}


# ── Evaluation helpers ─────────────────────────────────────────────────────────

def precision_at_top_k(y_true, y_score, k_pct=0.10):
    n = max(1, int(len(y_score) * k_pct))
    top_idx = np.argsort(y_score)[::-1][:n]
    return precision_score(y_true, np.isin(np.arange(len(y_true)), top_idx).astype(int))


def plot_feature_importance(model, feature_names, path):
    imp = pd.Series(model.feature_importances_, index=feature_names)
    imp = imp.sort_values(ascending=True).tail(25)
    fig, ax = plt.subplots(figsize=(8, 9))
    imp.plot.barh(ax=ax, color="#2a78d6")
    ax.set_xlabel("Importance (gain)")
    ax.set_title(f"Top-25 Feature Importance — inactive_{INACTIVE_THRESHOLD}d model")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_shap_summary(shap_values, X_sample, path):
    fig, ax = plt.subplots(figsize=(8, 9))
    shap.summary_plot(shap_values, X_sample, show=False, plot_size=None)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-tune",  action="store_true")
    parser.add_argument("--cv-only",  action="store_true")
    parser.add_argument("--n-trials", type=int, default=100)
    args = parser.parse_args()

    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)

    train, val, test = load_splits()
    train_val = pd.concat([train, val], ignore_index=True)

    mlflow.set_experiment(MLFLOW_EXP)

    with mlflow.start_run(run_name=f"inactive_{INACTIVE_THRESHOLD}d"):

        # ── Hyperparameter tuning ──────────────────────────────────────────────
        if args.no_tune:
            best_params = DEFAULT_PARAMS
            print("Skipping Optuna — using default params")
        else:
            print(f"Running Optuna ({args.n_trials} trials) …")
            study = optuna.create_study(direction="maximize")
            study.optimize(make_objective(train_val), n_trials=args.n_trials, show_progress_bar=True)
            best_params = study.best_params
            print(f"Best CV AUC: {study.best_value:.4f}")
            mlflow.log_metric("cv_auc_best", study.best_value)
            mlflow.log_params(best_params)

        if args.cv_only:
            print("CV only — exiting")
            return

        # ── Final model on train+val, evaluate on test ─────────────────────────
        Xtr, ytr, enc = prep_xy(train_val, fit=True)
        Xte, yte, _   = prep_xy(test, encoder=enc)

        # val subset for early stopping
        val_size = max(1, int(0.15 * len(Xtr)))
        Xes, yes = Xtr.iloc[-val_size:], ytr[-val_size:]
        Xtr_s, ytr_s = Xtr.iloc[:-val_size], ytr[:-val_size]

        pos_weight = (ytr_s == 0).sum() / max((ytr_s == 1).sum(), 1)
        print(f"Class weight: {pos_weight:.2f}x")

        model = lgb.LGBMClassifier(
            **best_params,
            scale_pos_weight=pos_weight,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(
            Xtr_s, ytr_s,
            eval_set=[(Xes, yes)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)],
        )

        pred_prob = model.predict_proba(Xte)[:, 1]
        auc     = roc_auc_score(yte, pred_prob)
        ap      = average_precision_score(yte, pred_prob)
        p10     = precision_at_top_k(yte, pred_prob, 0.10)

        print(f"\nTest metrics:")
        print(f"  AUC-ROC          : {auc:.4f}")
        print(f"  Avg Precision    : {ap:.4f}")
        print(f"  Precision@top10% : {p10:.4f}")

        mlflow.log_metrics({"test_auc": auc, "test_ap": ap, "test_p10": p10})

        # ── Feature importance plot ────────────────────────────────────────────
        feat_names = Xtr.columns.tolist()
        fi_path = f"{PLOTS_DIR}/feature_importance_inactive_{INACTIVE_THRESHOLD}d.png"
        plot_feature_importance(model, feat_names, fi_path)
        mlflow.log_artifact(fi_path)

        # ── SHAP values ────────────────────────────────────────────────────────
        print("Computing SHAP values …")
        sample_idx = np.random.choice(len(Xte), min(2000, len(Xte)), replace=False)
        X_sample = Xte.iloc[sample_idx]
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # positive class

        shap_path = f"{PLOTS_DIR}/shap_summary_inactive_{INACTIVE_THRESHOLD}d.png"
        plot_shap_summary(shap_values, X_sample, shap_path)
        mlflow.log_artifact(shap_path)

        # ── Save model + encoder ───────────────────────────────────────────────
        artifact = {"model": model, "encoder": enc, "feature_cols": feat_names}
        joblib.dump(artifact, MODEL_FILE)
        mlflow.log_artifact(MODEL_FILE)
        print(f"Model saved: {MODEL_FILE}")


if __name__ == "__main__":
    main()
