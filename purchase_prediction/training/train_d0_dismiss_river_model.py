"""
Cold-start training for the D0 "dismiss paywall button" River models.

TWO separate models, TWO separate artifact files, TWO separate roles
(2026-09-04 redesign — see plan doc for the full rationale):

  is_lost (--label is_lost, default) — PRIMARY decision model. "Potential
    buyer at risk of loss" churn-proxy (no return activity after the hard
    D0 paywall — see features/labeling.py). show_dismiss_button candidate
    when score is HIGH (score >= threshold). Saved to MODEL_FILE_DISMISS_D0.

  will_pay_7d (--label will_pay_7d) — purchase-intent FILTER model, NOT a
    standalone decision. is_lost alone can't distinguish "will leave AND
    never planned to pay" (safe to show the escape hatch) from "will leave
    BUT was actually going to pay if pressured further" (showing the
    button here sacrifices a real sale). This model's score is used at
    serving time (api/dismiss_model.py) to SUPPRESS the button for the
    clearest highest-purchase-intent tail, on top of the is_lost decision
    above — combined rule: show = (is_lost_score >= is_lost_threshold) AND
    (will_pay_score < filter_threshold). Weak standalone (PR-AUC 0.0104 at
    a 0.73% base rate, verified 2026-09-04) — NOT reliable enough to gate
    on its own, hence used only as an exclusion filter, not a symmetric
    decision. Saved to MODEL_FILE_DISMISS_WILLPAY. Threshold picked as a
    score PERCENTILE (--filter-exclude-pct, default 15% — exclude the top
    15% highest will_pay scores from the button).
    2026-09-07: briefly tried switching to find_threshold() (target_recall
    0.90) after a real dollar-outcome backtest (join user_pseudo_id ->
    device.vendor_id -> AppsFlyer idfv for actual ad revenue, vs real
    `purchase` event revenue) found 1 real 7-day purchaser is worth ~$16
    vs a retained free user's ~$0.0005 (7d-scaled) — protecting sales
    dominates almost regardless of false-positive rate, so a recall target
    looked more economically sound on paper. Deployed, verified live
    (82.5% correct-hide rate on a fresh 327-user cohort, up from ~58-59%),
    then explicitly REVERTED same day back to the percentile cut per
    request — the code path for target_recall still exists
    (THRESHOLD_METHOD / DEFAULT_TARGET_RECALL below) if reconsidered later,
    just not the active default. features/labeling.py's label_will_pay_7d()
    itself is shared with the separate LightGBM pipeline
    (features/build_training_dataset.py).

  purchase_real_7d (--label purchase_real_7d) — THIRD, standalone model
    (2026-09-05), NOT wired into the dismiss-button decision. Predicts the
    raw `purchase` event only (see features/labeling.py label_purchase_real()
    for why total_sub_verifyOK_notrial1stpurchased/rc_trial_start are
    excluded). Uses D0_PURCHASE_REAL_NUMERIC_COLS — the D0 feature set PLUS
    post-ob_done day1-3 app-usage features, since this model doesn't gate
    any live decision and can look past the decision moment (verified real:
    test AUC 0.7573->0.8511 after adding those). Stayed on the
    percentile-tail threshold (--filter-exclude-pct) — the dollar-backtest
    rationale that moved will_pay_7d to target_recall is specific to that
    model's live button-suppression role, which this standalone model
    doesn't have. Saved to MODEL_FILE_DISMISS_PURCHASE_REAL.

One-time (but re-runnable — this is the reset button if a live incremental
model ever drifts badly or a bad artifact gets deployed) backfill: replay
historical D0 rows chronologically through a River online model via
progressive validation, freeze it, evaluate honestly against a held-out
test tail, pick an operating threshold, and save the artifact that
api/dismiss_model.py loads at serving time.

Usage:
  python train_d0_dismiss_river_model.py --label is_lost [--input data/d0_dismiss_dataset.parquet]
  python train_d0_dismiss_river_model.py --label will_pay_7d [--target-recall 0.90]
  python train_d0_dismiss_river_model.py --label purchase_real_7d [--filter-exclude-pct 15]
"""
import argparse, datetime, os, sys

import joblib
import pandas as pd
from river import compose, preprocessing, linear_model, optim, imblearn, evaluate, metrics

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import (
    TEST_WINDOW_DAYS, MLFLOW_EXP,
    MODEL_FILE_DISMISS_D0, MODEL_VERSION_DISMISS_D0,
    MODEL_FILE_DISMISS_WILLPAY, MODEL_VERSION_DISMISS_WILLPAY,
    MODEL_FILE_DISMISS_PURCHASE_REAL, MODEL_VERSION_DISMISS_PURCHASE_REAL,
)
from features.feature_engineering import (
    D0_DISMISS_NUMERIC_COLS, D0_DISMISS_CATEGORICAL_COLS, D0_DISMISS_FEATURE_COLS,
    D0_PURCHASE_REAL_NUMERIC_COLS, D0_PURCHASE_REAL_FEATURE_COLS,
)


def build_model(use_undersample: bool, numeric_cols=D0_DISMISS_NUMERIC_COLS,
                categorical_cols=D0_DISMISS_CATEGORICAL_COLS):
    """
    use_undersample: only apply RandomUnderSampler when the label is
    genuinely imbalanced (e.g. will_pay_7d at ~0.7%) — benchmarked
    2026-09-04 on the real is_lost dataset (~50% base rate) and found
    RandomUnderSampler actively HURTS there (test-tail AUC 0.6121 with vs.
    0.6161 without, same lr/l2) since it distorts an already-near-balanced
    stream for no benefit. Also benchmarked HoeffdingTreeClassifier/
    ARFClassifier (nonlinear) on this feature set — both scored worse
    (0.55-0.60) than the linear model, confirming LogisticRegression is
    still the right choice, just tuned: l2 lowered 0.001->0.0001 (best
    train-PV-AUC among a small grid), lr unchanged at 0.01.

    numeric_cols/categorical_cols: override for purchase_real_7d, which uses
    D0_PURCHASE_REAL_NUMERIC_COLS (D0 features + day1-3 usage features) —
    see feature_engineering.py's comment. Defaults keep is_lost/will_pay_7d
    unchanged.
    """
    num_pipe = compose.Select(*numeric_cols) | preprocessing.StandardScaler()
    cat_pipe = compose.Select(*categorical_cols) | preprocessing.OneHotEncoder()
    base = (num_pipe + cat_pipe) | linear_model.LogisticRegression(
        optimizer=optim.SGD(lr=0.01), l2=0.0001,
    )
    if not use_undersample:
        return base
    return imblearn.RandomUnderSampler(
        classifier=base, desired_dist={False: 0.7, True: 0.3}, seed=42,
    )


def _row_to_x(row: pd.Series, feature_cols=D0_DISMISS_FEATURE_COLS) -> dict:
    return {col: row[col] for col in feature_cols}


def _to_stream(df: pd.DataFrame, label_col: str, feature_cols=D0_DISMISS_FEATURE_COLS):
    for _, row in df.iterrows():
        yield _row_to_x(row, feature_cols), bool(row[label_col])


def find_threshold(y_true, y_score, target_recall=0.92):
    """
    Pick the score cut such that the bucket {score >= thresh} catches
    >= target_recall of the true positives. Label-agnostic — what "being in
    that bucket" MEANS (hide the button for will_pay_7d, show it for
    is_lost) is decided by the caller / the artifact's show_if_score_gte_threshold
    flag, not by this function.
    """
    pairs = sorted(zip(y_score, y_true), reverse=True)  # highest score first
    n_pos = sum(y_true)
    if n_pos == 0:
        return 0.5, 0.0
    caught = 0
    for i, (score, y) in enumerate(pairs):
        if y:
            caught += 1
        recall = caught / n_pos
        if recall >= target_recall:
            return score, recall
    return pairs[-1][0], caught / n_pos  # fallback: need every row to hit target


def youden_threshold(y_true, y_score):
    """Score cut maximizing TPR-FPR (Youden's J) — the point of best class
    separation the model actually offers, independent of any externally
    chosen recall target. Printed for comparison only; NOT used as the
    deployed threshold (find_threshold's recall-target contract is what
    api/dismiss_model.py's decision rule is documented against), but it
    tells us how close/far the recall-target choice is from the model's own
    best operating point — useful to sanity-check a degenerate split."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    j = tpr - fpr
    i = j.argmax()
    return float(thresholds[i]), float(tpr[i]), float(fpr[i])


def percentile_filter_threshold(y_score, exclude_pct: float):
    """Score cut for the will_pay_7d FILTER role: the value above which the
    top exclude_pct% of scores fall — those users get EXCLUDED from the
    dismiss-button (treated as high enough purchase-intent that showing an
    escape hatch risks a real sale). Not a recall/precision target — this
    model is too weak standalone for that; a simple tail cut is honest
    about what it's actually doing (flagging the clearest top tail, not
    precisely ranking everyone)."""
    import numpy as np
    return float(np.percentile(y_score, 100 - exclude_pct))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", choices=["is_lost", "will_pay_7d", "purchase_real_7d"], default="is_lost",
                         help="is_lost = primary decision model (default). will_pay_7d = "
                              "purchase-intent FILTER model, saved separately, does not "
                              "overwrite the is_lost artifact. purchase_real_7d = THIRD, "
                              "standalone model (2026-09-05) predicting the raw `purchase` "
                              "event only (excludes total_sub_verifyOK_notrial1stpurchased/"
                              "rc_trial_start — see features/labeling.py label_purchase_real()) "
                              "— NOT wired into the dismiss-button decision.")
    parser.add_argument("--input", default="data/d0_dismiss_dataset.parquet")
    parser.add_argument("--target-recall", type=float, default=None,
                         help="[is_lost, will_pay_7d] Min share of true positives that must "
                              "land in the score>=threshold bucket. Defaults per label if "
                              "omitted — see DEFAULT_TARGET_RECALL. is_lost history: 0.92 "
                              "default until 2026-09-03 (forced 90.7%% of ALL users into the "
                              "bucket at a ~47%% base rate — degenerate). Lowered to 0.75 same "
                              "day, raised to 0.80 2026-09-04 (75%%->80%% costs ~0 accuracy "
                              "while catching 122 more true positives — near-free recall gain). "
                              "will_pay_7d switched from percentile-tail to target_recall=0.90 "
                              "2026-09-07 after a real dollar-outcome backtest: 1 real 7-day "
                              "purchaser is worth ~$16 vs a retained free user's ~$0.0005 "
                              "(7d-scaled AppsFlyer ad revenue, real per-user join via "
                              "device.vendor_id<->idfv) — protecting sales dominates the "
                              "economics almost regardless of false-positive rate, and 90%% "
                              "recall was the point where marginal $ gain flattens before the "
                              "button's remaining candidate pool gets too small to matter "
                              "(share_excluded 78%% at 90%% vs 87%% at 100%%, for +$14 more).")
    parser.add_argument("--filter-exclude-pct", type=float, default=15.0,
                         help="[purchase_real_7d only] Percentile-tail cut: the top N%% "
                              "highest scores, reported as the operating point (standalone "
                              "model, not wired to the button) — recall/PR-AUC targets don't "
                              "make sense at this base rate. Default 15%%.")
    args = parser.parse_args()

    label_col = args.label
    THRESHOLD_METHOD = {
        "is_lost": "target_recall",
        "will_pay_7d": "percentile",
        "purchase_real_7d": "percentile",
    }
    DEFAULT_TARGET_RECALL = {"is_lost": 0.80, "will_pay_7d": 0.90}
    threshold_method = THRESHOLD_METHOD[label_col]
    is_filter_model = label_col in ("will_pay_7d", "purchase_real_7d")
    ARTIFACT_BY_LABEL = {
        "is_lost":          (MODEL_FILE_DISMISS_D0, MODEL_VERSION_DISMISS_D0, "primary_decision"),
        "will_pay_7d":      (MODEL_FILE_DISMISS_WILLPAY, MODEL_VERSION_DISMISS_WILLPAY, "purchase_intent_filter"),
        "purchase_real_7d": (MODEL_FILE_DISMISS_PURCHASE_REAL, MODEL_VERSION_DISMISS_PURCHASE_REAL, "standalone_purchase_real"),
    }
    model_file, model_version, model_role = ARTIFACT_BY_LABEL[label_col]

    # purchase_real_7d ONLY: adds post-ob_done day1-3 usage features on top
    # of the shared D0 feature set — see feature_engineering.py's
    # D0_PURCHASE_REAL_NUMERIC_COLS comment (verified real: test AUC
    # 0.7573->0.8511). is_lost/will_pay_7d keep the original D0-only set.
    if label_col == "purchase_real_7d":
        numeric_cols, categorical_cols = D0_PURCHASE_REAL_NUMERIC_COLS, D0_DISMISS_CATEGORICAL_COLS
        feature_cols = D0_PURCHASE_REAL_FEATURE_COLS
    else:
        numeric_cols, categorical_cols = D0_DISMISS_NUMERIC_COLS, D0_DISMISS_CATEGORICAL_COLS
        feature_cols = D0_DISMISS_FEATURE_COLS

    df = pd.read_parquet(args.input)
    df = df.sort_values("install_date").reset_index(drop=True)
    print(f"Loaded {len(df):,} rows  [{df['install_date'].min().date()} .. "
          f"{df['install_date'].max().date()}]  label={label_col}  "
          f"base_rate={df[label_col].mean()*100:.2f}%")

    test_cut = df["install_date"].max() - pd.Timedelta(days=TEST_WINDOW_DAYS)
    train_df = df[df["install_date"] <= test_cut].reset_index(drop=True)
    test_df  = df[df["install_date"] >  test_cut].reset_index(drop=True)
    print(f"  Train: {len(train_df):,} rows through {test_cut.date()}")
    print(f"  Test tail: {len(test_df):,} rows after {test_cut.date()}")

    base_rate = df[label_col].mean()
    use_undersample = not (0.35 <= base_rate <= 0.65)
    print(f"  use_undersample={use_undersample} (base_rate={base_rate*100:.2f}%, "
          f"only applied outside the ~35-65% balanced range — see build_model() docstring)")
    model = build_model(use_undersample, numeric_cols, categorical_cols)

    print("\nProgressive-validation replay over train …")
    pv_metric = metrics.ROCAUC()
    evaluate.progressive_val_score(
        dataset=_to_stream(train_df, label_col, feature_cols), model=model, metric=pv_metric, print_every=2000,
    )
    print(f"  Final progressive-validation ROC-AUC (train): {pv_metric.get():.4f}")

    print("\nFrozen-snapshot eval on held-out test tail (predict-only, no further learning) …")
    scores = [model.predict_proba_one(_row_to_x(row, feature_cols)).get(True, 0.0) for _, row in test_df.iterrows()]
    from sklearn.metrics import roc_auc_score, average_precision_score
    y_true = test_df[label_col].astype(int).tolist()
    auc = roc_auc_score(y_true, scores) if sum(y_true) not in (0, len(y_true)) else float("nan")
    pr_auc = average_precision_score(y_true, scores)
    print(f"  Test-tail ROC-AUC: {auc:.4f}   PR-AUC: {pr_auc:.4f}  "
          f"(base rate {sum(y_true)/len(y_true)*100:.2f}%)")

    os.makedirs("models", exist_ok=True)

    base_artifact = {
        "model": model,
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "label": label_col,
        "role": model_role,
        "cohort": "d0_dismiss",
        "model_version": model_version,
        "trained_through_date": str(df["install_date"].max().date()),
        "n_learned": len(train_df),
        "test_auc": float(auc) if auc == auc else None,
        "test_pr_auc": float(pr_auc),
    }

    if threshold_method == "percentile":
        thresh = percentile_filter_threshold(scores, args.filter_exclude_pct)
        share_excluded = sum(1 for s in scores if s >= thresh) / len(scores)
        print(f"  Filter threshold (exclude top {args.filter_exclude_pct:.0f}%): {thresh:.4f}  "
              f"share_excluded_from_button={share_excluded*100:.1f}%")
        artifact = {
            **base_artifact,
            "filter_threshold": float(thresh),
            "filter_exclude_pct": args.filter_exclude_pct,
        }
        joblib.dump(artifact, model_file)
        print(f"\nSaved FILTER artifact -> {model_file}")
        print(f"  label={label_col}  filter_threshold={thresh:.4f}  model_version={model_version}")
    else:  # target_recall — is_lost (primary) and will_pay_7d (filter, since 2026-09-07)
        target_recall = args.target_recall if args.target_recall is not None else DEFAULT_TARGET_RECALL[label_col]
        thresh, recall = find_threshold(y_true, scores, target_recall=target_recall)
        above = pd.Series(scores) >= thresh
        print(f"  Threshold candidate (target_recall={target_recall*100:.0f}%): {thresh:.4f}  "
              f"positive-recall-above-threshold={recall*100:.1f}%  "
              f"share_above_threshold={above.mean()*100:.1f}%  "
              f"share_below_threshold={(~above).mean()*100:.1f}%")
        yj_thresh, yj_tpr, yj_fpr = youden_threshold(y_true, scores)
        yj_above = pd.Series(scores) >= yj_thresh
        print(f"  (for comparison, NOT deployed) Youden's-J best-separation threshold: "
              f"{yj_thresh:.4f}  tpr={yj_tpr*100:.1f}%  fpr={yj_fpr*100:.1f}%  "
              f"share_above_threshold={yj_above.mean()*100:.1f}%")

        if not (auc == auc) or auc <= 0.5:  # NaN-safe check
            print("\n*** GO/NO-GO GATE FAILED: test-tail AUC is NaN or <= 0.5 — "
                  "do NOT deploy this artifact. Investigate data/features first. ***")

        if label_col == "is_lost":
            artifact = {**base_artifact, "threshold": float(thresh), "show_if_score_gte_threshold": True}
            joblib.dump(artifact, model_file)
            print(f"\nSaved PRIMARY artifact -> {model_file}")
            print(f"  label={label_col}  threshold={thresh:.4f}  model_version={model_version}")
        else:  # will_pay_7d — still a FILTER role, just thresholded by target_recall now
            artifact = {**base_artifact, "filter_threshold": float(thresh), "filter_target_recall": target_recall}
            joblib.dump(artifact, model_file)
            print(f"\nSaved FILTER artifact -> {model_file}")
            print(f"  label={label_col}  filter_threshold={thresh:.4f}  model_version={model_version}")

    try:
        import mlflow
        mlflow.set_experiment(MLFLOW_EXP)
        with mlflow.start_run(run_name=f"d0_dismiss_backfill_{label_col}"):
            mlflow.log_param("label", label_col)
            mlflow.log_param("n_train", len(train_df))
            mlflow.log_param("n_test", len(test_df))
            mlflow.log_param("threshold", thresh)
            mlflow.log_metric("test_roc_auc", auc if auc == auc else 0.0)
            mlflow.log_metric("test_pr_auc", pr_auc)
            mlflow.log_metric("base_rate", df[label_col].mean())
    except Exception as e:
        print(f"  (MLflow logging skipped: {e})")


if __name__ == "__main__":
    main()
