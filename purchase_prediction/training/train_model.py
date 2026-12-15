"""
Train purchase prediction model.

Cohorts (--cohort):
  all — all users from D0 (unified model, days_since_install >= 0)
  d0  — install-day users only; features = geo/device/ATT/sub2_d0/attribution
  d7  — returning users (days_since_install >= 7); full behavioral features
  d21 — returning users (days_since_install >= 21); full behavioral features

Imbalance strategy:
  1. scale_pos_weight  — always on, auto-computed per fold
  2. RandomUnderSampler (--undersample, ratio 1:10) — optional, applied inside CV
  3. Threshold tuning  — always on, tuned on val set (maximize F1)

Primary metric: Average Precision (PR-AUC)
Secondary    : Precision@top5%, Lift@5%, F1 at tuned threshold

Usage:
  python train_model.py --cohort d0                        # D0 model, full tuning
  python train_model.py --cohort d21                       # D21+ model, full tuning
  python train_model.py --cohort d0  --no-tune             # skip Optuna
  python train_model.py --cohort d21 --undersample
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

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import (
    MODEL_FILE_ALL, MODEL_FILE_D0, MODEL_FILE_D1_6, MODEL_FILE_D7, MODEL_FILE_D21,
    PLOTS_DIR, MLFLOW_EXP, PURCHASE_WINDOW,
)
from features.feature_engineering import (
    ALL_FEATURE_COLS, CATEGORICAL_COLS,
    D0_ALL_FEATURE_COLS, D0_CATEGORICAL_COLS,
)

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

DEFAULT_UNDERSAMPLE_RATIO = 0.15  # minority:majority = 1:6.7 (from 1:45); tighter ratio = more recall


# ── Data ───────────────────────────────────────────────────────────────────────

def load_splits(cohort: str):
    s = cohort
    return (
        pd.read_parquet(f"data/train_{s}.parquet"),
        pd.read_parquet(f"data/val_{s}.parquet"),
        pd.read_parquet(f"data/test_{s}.parquet"),
    )


def get_feature_cols(cohort: str):
    if cohort == "d0":
        return D0_ALL_FEATURE_COLS, D0_CATEGORICAL_COLS
    # all / d1_6 / d7 / d21: full feature set
    # d1_6 users have 1-6 days of behavioral features; LightGBM learns which are informative
    return ALL_FEATURE_COLS, CATEGORICAL_COLS


def prep_xy(df: pd.DataFrame, cohort: str, encoder=None, fit=False):
    all_cols, cat_cols = get_feature_cols(cohort)
    feat_cols = [c for c in all_cols if c in df.columns]
    X = df[feat_cols].copy()
    y = df["will_pay_7d"].values.astype(np.int8)

    cat_present = [c for c in cat_cols if c in X.columns]
    for c in cat_present:
        X[c] = X[c].fillna("").astype(str)

    if fit:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X[cat_present] = encoder.fit_transform(X[cat_present])
    elif encoder is not None:
        X[cat_present] = encoder.transform(X[cat_present])

    return X, y, encoder


def apply_undersample(X: pd.DataFrame, y: np.ndarray, ratio: float):
    """RandomUnderSampler on training fold only. Keeps minority intact."""
    try:
        from imblearn.under_sampling import RandomUnderSampler
    except ImportError:
        raise ImportError("pip install imbalanced-learn")

    rus = RandomUnderSampler(sampling_strategy=ratio, random_state=42)
    X_res, y_res = rus.fit_resample(X, y)
    return pd.DataFrame(X_res, columns=X.columns), np.array(y_res)


# ── Threshold tuning ───────────────────────────────────────────────────────────

def find_best_threshold(y_true: np.ndarray, y_score: np.ndarray,
                        metric: str = "f1") -> float:
    """
    Find optimal decision threshold on a validation set.

    metric options:
      'f1'                    — maximize F1 (balanced precision/recall)
      'precision_at_recall20' — maximize precision subject to recall >= 20%
      'precision_at_recall10' — maximize precision subject to recall >= 10%
    """
    prec, rec, thresholds = precision_recall_curve(y_true, y_score)
    # precision_recall_curve appends a sentinel at the end — align lengths
    prec = prec[:-1]
    rec  = rec[:-1]

    if metric == "f1":
        f1 = 2 * prec * rec / (prec + rec + 1e-9)
        best_idx = int(f1.argmax())

    elif metric.startswith("precision_at_recall"):
        min_recall = float(metric.split("recall")[-1]) / 100.0
        mask = rec >= min_recall
        if mask.any():
            best_idx = int(prec[mask].argmax())
            # map back to original index
            best_idx = np.where(mask)[0][int(prec[mask].argmax())]
        else:
            f1 = 2 * prec * rec / (prec + rec + 1e-9)
            best_idx = int(f1.argmax())

    else:
        raise ValueError(f"Unknown threshold metric: {metric}")

    return float(thresholds[best_idx])


def eval_at_threshold(y_true: np.ndarray, y_score: np.ndarray,
                      threshold: float) -> dict:
    pred = (y_score >= threshold).astype(int)
    return {
        "threshold": threshold,
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall":    recall_score(y_true, pred, zero_division=0),
        "f1":        f1_score(y_true, pred, zero_division=0),
    }


# ── CV ─────────────────────────────────────────────────────────────────────────

def walk_forward_cv(df_full: pd.DataFrame, params: dict, cohort: str,
                    n_folds: int = 3,
                    use_undersample: bool = False,
                    undersample_ratio: float = DEFAULT_UNDERSAMPLE_RATIO):
    df_full = df_full.sort_values("snapshot_date").reset_index(drop=True)
    dates = np.sort(df_full["snapshot_date"].unique())
    fold_size = len(dates) // (n_folds + 1)
    aps = []

    for fold in range(n_folds):
        train_dates = dates[:fold_size * (fold + 1)]
        val_dates   = dates[fold_size * (fold + 1): fold_size * (fold + 2)]

        fold_train = df_full[df_full["snapshot_date"].isin(train_dates)]
        fold_val   = df_full[df_full["snapshot_date"].isin(val_dates)]

        Xtr, ytr, enc = prep_xy(fold_train, cohort, fit=True)
        Xv,  yv,  _   = prep_xy(fold_val, cohort, encoder=enc)

        if use_undersample and (ytr == 1).sum() > 0:
            Xtr, ytr = apply_undersample(Xtr, ytr, undersample_ratio)

        pos_weight = max((ytr == 0).sum() / max((ytr == 1).sum(), 1), 1)
        model = lgb.LGBMClassifier(
            **params,
            scale_pos_weight=pos_weight,
            random_state=42, n_jobs=-1,
        )
        model.fit(
            Xtr, ytr,
            eval_set=[(Xv, yv)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
        )
        pred = model.predict_proba(Xv)[:, 1]
        ap = average_precision_score(yv, pred)
        aps.append(ap)
        print(f"  fold {fold+1}/{n_folds}: AP={ap:.4f}  "
              f"(purchasers in val: {yv.sum():,}/{len(yv):,})")

    return np.mean(aps), np.std(aps)


# ── Optuna ─────────────────────────────────────────────────────────────────────

def make_objective(df: pd.DataFrame, cohort: str, use_undersample: bool,
                   undersample_ratio: float):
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
        ap, _ = walk_forward_cv(df, params, cohort=cohort, n_folds=3,
                                use_undersample=use_undersample,
                                undersample_ratio=undersample_ratio)
        return ap
    return objective


DEFAULT_PARAMS = {
    "num_leaves": 63,
    "learning_rate": 0.05,
    "n_estimators": 500,
    "min_child_samples": 30,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "min_child_weight": 0.1,
}


# ── Metrics ────────────────────────────────────────────────────────────────────

def precision_at_top_k(y_true, y_score, k_pct=0.05):
    n = max(1, int(len(y_score) * k_pct))
    top_idx = np.argsort(y_score)[::-1][:n]
    mask = np.zeros(len(y_true), dtype=int)
    mask[top_idx] = 1
    return precision_score(y_true, mask, zero_division=0)


def lift_at_top_k(y_true, y_score, k_pct=0.05):
    base = y_true.mean()
    p_at_k = precision_at_top_k(y_true, y_score, k_pct)
    return p_at_k / base if base > 0 else 0.0


def plot_pr_curve(y_true, y_score, threshold, path):
    from sklearn.metrics import precision_recall_curve
    prec, rec, thr = precision_recall_curve(y_true, y_score)
    ap   = average_precision_score(y_true, y_score)
    base = y_true.mean()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(rec, prec, color="#2a78d6", lw=2, label=f"AP={ap:.3f}")
    ax.axhline(base, color="#898781", lw=1, ls="--", label=f"baseline={base:.3f}")

    # Mark the chosen threshold on the curve
    if threshold is not None:
        idx = np.searchsorted(thr, threshold)
        idx = min(idx, len(prec) - 2)
        ax.scatter([rec[idx]], [prec[idx]], color="#e05c38", zorder=5, s=80,
                   label=f"threshold={threshold:.3f}\nP={prec[idx]:.3f} R={rec[idx]:.3f}")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"PR Curve — will_pay_{PURCHASE_WINDOW}d")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["all", "d0", "d1_6", "d7", "d21"], required=True,
                        help="all=D0+; d0=install-day; d1_6=early returners D1-6; d7=7d+; d21=21d+")
    parser.add_argument("--no-tune",      action="store_true",
                        help="Skip Optuna, use DEFAULT_PARAMS")
    parser.add_argument("--cv-only",      action="store_true",
                        help="Run CV and exit, no final model")
    parser.add_argument("--n-trials",     type=int, default=100)
    parser.add_argument("--undersample",  action="store_true",
                        help="Apply RandomUnderSampler (ratio 1:10) inside CV")
    parser.add_argument("--undersample-ratio", type=float,
                        default=DEFAULT_UNDERSAMPLE_RATIO,
                        help="sampling_strategy for RandomUnderSampler (default 0.1 = 1:10)")
    parser.add_argument("--threshold-metric", default="f1",
                        choices=["f1", "precision_at_recall20", "precision_at_recall10"],
                        help="Metric to maximize when choosing decision threshold")
    args = parser.parse_args()

    model_file = {
        "all":  MODEL_FILE_ALL,
        "d0":   MODEL_FILE_D0,
        "d1_6": MODEL_FILE_D1_6,
        "d7":   MODEL_FILE_D7,
        "d21":  MODEL_FILE_D21,
    }[args.cohort]
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(model_file), exist_ok=True)

    train, val, test = load_splits(args.cohort)
    train_val = pd.concat([train, val], ignore_index=True)
    base_rate = train["will_pay_7d"].mean()
    print(f"Cohort              : {args.cohort}")
    print(f"Train rows          : {len(train):,}  val={len(val):,}  test={len(test):,}")
    print(f"Train purchase rate : {base_rate:.4f}  imbalance ~{(1-base_rate)/max(base_rate,1e-9):.0f}:1")
    print(f"Undersample         : {args.undersample} (ratio={args.undersample_ratio})")
    print(f"Threshold metric    : {args.threshold_metric}")

    mlflow.set_experiment(MLFLOW_EXP)

    with mlflow.start_run(run_name=f"purchase_{PURCHASE_WINDOW}d_{args.cohort}"):

        mlflow.log_params({
            "cohort":             args.cohort,
            "undersample":        args.undersample,
            "undersample_ratio":  args.undersample_ratio,
            "threshold_metric":   args.threshold_metric,
        })

        # ── Hyperparameter tuning ──────────────────────────────────────────────
        if args.no_tune:
            best_params = DEFAULT_PARAMS
        else:
            print(f"\nOptuna ({args.n_trials} trials, metric=AP) …")
            study = optuna.create_study(direction="maximize")
            study.optimize(
                make_objective(train_val, args.cohort, args.undersample, args.undersample_ratio),
                n_trials=args.n_trials,
                show_progress_bar=True,
            )
            best_params = study.best_params
            print(f"Best CV AP: {study.best_value:.4f}")
            mlflow.log_metric("cv_ap_best", study.best_value)
            mlflow.log_params(best_params)

        if args.cv_only:
            return

        # ── Final model on train+val ───────────────────────────────────────────
        Xtr, ytr, enc = prep_xy(train_val, args.cohort, fit=True)
        Xval, yval, _ = prep_xy(val, args.cohort, encoder=enc)
        Xte,  yte,  _ = prep_xy(test, args.cohort, encoder=enc)

        Xtr_fit, ytr_fit = Xtr, ytr
        if args.undersample and (ytr_fit == 1).sum() > 0:
            Xtr_fit, ytr_fit = apply_undersample(Xtr_fit, ytr_fit, args.undersample_ratio)
            # Shuffle to avoid positives clustering at one end of the array
            perm = np.random.RandomState(42).permutation(len(Xtr_fit))
            Xtr_fit = Xtr_fit.iloc[perm].reset_index(drop=True)
            ytr_fit = ytr_fit[perm]
            print(f"After undersampling: {len(Xtr_fit):,} rows  "
                  f"({(ytr_fit==1).sum():,} positive)")

        pos_weight = max((ytr_fit == 0).sum() / max((ytr_fit == 1).sum(), 1), 1)
        print(f"scale_pos_weight = {pos_weight:.1f}")

        model = lgb.LGBMClassifier(
            **best_params,
            scale_pos_weight=pos_weight,
            random_state=42, n_jobs=-1,
        )
        # Use val set for early stopping (avoids carving positives out of small undersampled train)
        model.fit(
            Xtr_fit, ytr_fit,
            eval_set=[(Xval, yval)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)],
        )

        # ── Threshold tuning on val set ────────────────────────────────────────
        val_scores = model.predict_proba(Xval)[:, 1]
        best_thr = find_best_threshold(yval, val_scores, metric=args.threshold_metric)
        print(f"\nThreshold tuning ({args.threshold_metric}) on val set → {best_thr:.4f}")

        val_m = eval_at_threshold(yval, val_scores, best_thr)
        print(f"  Val  : P={val_m['precision']:.3f}  R={val_m['recall']:.3f}  F1={val_m['f1']:.3f}")

        # ── Test metrics ───────────────────────────────────────────────────────
        test_scores = model.predict_proba(Xte)[:, 1]
        auc  = roc_auc_score(yte, test_scores)
        ap   = average_precision_score(yte, test_scores)
        p5   = precision_at_top_k(yte, test_scores, 0.05)
        lift = lift_at_top_k(yte, test_scores, 0.05)
        thr_m = eval_at_threshold(yte, test_scores, best_thr)

        print(f"\nTest metrics:")
        print(f"  AUC-ROC           : {auc:.4f}")
        print(f"  Avg Precision     : {ap:.4f}   (baseline={yte.mean():.4f})")
        print(f"  Precision@top5%   : {p5:.4f}")
        print(f"  Lift@top5%        : {lift:.2f}x")
        print(f"  --- at threshold {best_thr:.4f} ---")
        print(f"  Precision         : {thr_m['precision']:.4f}")
        print(f"  Recall            : {thr_m['recall']:.4f}")
        print(f"  F1                : {thr_m['f1']:.4f}")

        mlflow.log_metrics({
            "test_auc":       auc,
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

        tag = f"{PURCHASE_WINDOW}d_{args.cohort}"
        pr_path = f"{PLOTS_DIR}/pr_curve_{tag}.png"
        plot_pr_curve(yte, test_scores, best_thr, pr_path)
        mlflow.log_artifact(pr_path)

        imp = (pd.Series(model.feature_importances_, index=feat_names)
               .sort_values(ascending=True).tail(25))
        fig, ax = plt.subplots(figsize=(8, 9))
        imp.plot.barh(ax=ax, color="#2a78d6")
        ax.set_title(f"Top-25 Feature Importance — will_pay_{tag}")
        fig.tight_layout()
        fi_path = f"{PLOTS_DIR}/feature_importance_{tag}.png"
        fig.savefig(fi_path, dpi=120)
        plt.close(fig)
        mlflow.log_artifact(fi_path)

        # ── SHAP ───────────────────────────────────────────────────────────────
        print("Computing SHAP …")
        idx = np.random.choice(len(Xte), min(2000, len(Xte)), replace=False)
        Xs  = Xte.iloc[idx]
        exp = shap.TreeExplainer(model)
        sv  = exp.shap_values(Xs)
        if isinstance(sv, list):
            sv = sv[1]

        fig, _ = plt.subplots(figsize=(8, 9))
        shap.summary_plot(sv, Xs, show=False, plot_size=None)
        plt.tight_layout()
        shap_path = f"{PLOTS_DIR}/shap_{tag}.png"
        plt.savefig(shap_path, dpi=120)
        plt.close()
        mlflow.log_artifact(shap_path)

        # ── Save artifact (model + encoder + threshold + feature list) ─────────
        artifact = {
            "model":        model,
            "encoder":      enc,
            "feature_cols": feat_names,
            "threshold":    best_thr,
            "threshold_metric": args.threshold_metric,
            "cohort":       args.cohort,
        }
        joblib.dump(artifact, model_file)
        mlflow.log_artifact(model_file)
        print(f"\nModel saved: {model_file}  (threshold={best_thr:.4f})")


if __name__ == "__main__":
    main()
