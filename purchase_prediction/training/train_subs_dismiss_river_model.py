"""
Cold-start training for the "subs-dismiss v2" River models — same is_lost /
will_pay_7d targets as train_d0_dismiss_river_model.py, but decided WHILE
the user is on the subs paywall screen (elapsed_sec + button clicks so far
added to the static 16-feature D0 profile), not once at ob_done. See
build_subs_dismiss_dataset.py's docstring for the cohort/feature design.

Reuses build_model()/find_threshold()/youden_threshold()/
percentile_filter_threshold() from train_d0_dismiss_river_model.py
unchanged — only the feature set (18 cols vs 16) and dataset differ, same
pipeline shape and threshold logic.

elapsed_sec is CATEGORICAL, not numeric (same fix as
train_subs_dwell_model.py): verified on the dwell-time model that its
relationship to the outcome is non-monotonic (mechanical ceiling effect
from the visit-duration outlier cap), so one-hot per checkpoint fits better
than forcing a single linear coefficient.

Usage:
  python train_subs_dismiss_river_model.py --label is_lost
  python train_subs_dismiss_river_model.py --label will_pay_7d [--target-recall 0.90]
"""
import argparse, os, sys

import joblib
import numpy as np
import pandas as pd
from river import evaluate, metrics

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from features.feature_engineering import (
    D0_DISMISS_NUMERIC_COLS, D0_DISMISS_CATEGORICAL_COLS, SUBS_BUTTON_COUNT_COLS,
)
from training.train_d0_dismiss_river_model import (
    build_model, _row_to_x, _to_stream, find_threshold, youden_threshold, percentile_filter_threshold,
)

# 2026-09-15: added click TIMING + per-button-name counts — see
# train_subs_dwell_model.py's identical comment for the rationale.
#
# 2026-09-16: dropped elapsed_sec from FEATURE_COLS per explicit instruction
# — do not feed raw screen dwell-time to the model, only click TIMING
# (time_to_first_subs_click_sec / sec_since_last_subs_click) and click
# COUNTS (n_subs_btn_clicks_so_far / SUBS_BUTTON_COUNT_COLS). elapsed_sec
# remains in the dataset itself (still needed by
# build_subs_dismiss_dataset.py's checkpoint-expansion mechanism to know
# which timestamp offset a row represents), it is just no longer part of
# what the model is trained/scored on.
#
# 2026-09-17 fix: D0_DISMISS_NUMERIC_COLS (shared with the unrelated
# train_d0_dismiss_river_model.py) picked up its OWN 3 subs-10s-click
# columns (n_subs_btn_clicks_10s/time_to_first_subs_click_10s_sec/
# sec_since_last_subs_click_10s) on 2026-09-16 — those don't exist in THIS
# script's dataset (build_subs_dismiss_dataset.py uses different column
# names: n_subs_btn_clicks_so_far/time_to_first_subs_click_sec/
# sec_since_last_subs_click, added below). Strip the D0-only 3 before
# reusing the shared base list, or _row_to_x KeyErrors on a column this
# dataset never had.
_D0_ONLY_SUBS_CLICK_COLS = {
    "n_subs_btn_clicks_10s", "time_to_first_subs_click_10s_sec", "sec_since_last_subs_click_10s",
}
NUMERIC_COLS = [c for c in D0_DISMISS_NUMERIC_COLS if c not in _D0_ONLY_SUBS_CLICK_COLS] + [
    "n_subs_btn_clicks_so_far", "time_to_first_subs_click_sec", "sec_since_last_subs_click",
] + SUBS_BUTTON_COUNT_COLS
CATEGORICAL_COLS = D0_DISMISS_CATEGORICAL_COLS + ["last_subs_btn_clicked"]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS

TEST_WINDOW_DAYS = 14
MODEL_FILE_BY_LABEL = {
    "is_lost": "models/river_subs_dismiss_islost.pkl",
    "will_pay_7d": "models/river_subs_dismiss_willpay.pkl",
}
MODEL_VERSION = "subs_dismiss_v1_2026-09-14"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", choices=["is_lost", "will_pay_7d"], default="is_lost")
    parser.add_argument("--input", default="data/subs_dismiss_dataset.parquet")
    parser.add_argument("--target-recall", type=float, default=None)
    parser.add_argument("--filter-exclude-pct", type=float, default=15.0)
    args = parser.parse_args()

    label_col = args.label
    threshold_method = "target_recall" if label_col == "is_lost" else "percentile"
    default_target_recall = {"is_lost": 0.80, "will_pay_7d": 0.90}

    df = pd.read_parquet(args.input)
    df["entry_date"] = pd.to_datetime(df["entry_ts"], unit="us").dt.floor("D")
    df = df.sort_values("entry_date").reset_index(drop=True)
    base_rate = df[label_col].mean()
    print(f"Loaded {len(df):,} rows  [{df['entry_date'].min().date()} .. "
          f"{df['entry_date'].max().date()}]  label={label_col}  base_rate={base_rate*100:.2f}%")

    test_cut = df["entry_date"].max() - pd.Timedelta(days=TEST_WINDOW_DAYS)
    train_df = df[df["entry_date"] <= test_cut].reset_index(drop=True)
    test_df = df[df["entry_date"] > test_cut].reset_index(drop=True)
    print(f"  Train: {len(train_df):,} rows through {test_cut.date()}")
    print(f"  Test tail: {len(test_df):,} rows after {test_cut.date()}")
    if train_df.empty or test_df.empty:
        print("  Empty train or test split - widen --input date range.")
        return

    use_undersample = not (0.35 <= base_rate <= 0.65)
    print(f"  use_undersample={use_undersample} (base_rate={base_rate*100:.2f}%)")
    model = build_model(use_undersample, NUMERIC_COLS, CATEGORICAL_COLS)

    print("\nProgressive-validation replay over train ...")
    pv_metric = metrics.ROCAUC()
    evaluate.progressive_val_score(
        dataset=_to_stream(train_df, label_col, FEATURE_COLS), model=model, metric=pv_metric, print_every=10000,
    )
    print(f"  Final progressive-validation ROC-AUC (train): {pv_metric.get():.4f}")

    print("\nFrozen-snapshot eval on held-out test tail (predict-only, no further learning) ...")
    scores = [model.predict_proba_one(_row_to_x(row, FEATURE_COLS)).get(True, 0.0) for _, row in test_df.iterrows()]
    from sklearn.metrics import roc_auc_score, average_precision_score
    y_true = test_df[label_col].astype(int).tolist()
    auc = roc_auc_score(y_true, scores) if sum(y_true) not in (0, len(y_true)) else float("nan")
    pr_auc = average_precision_score(y_true, scores)
    print(f"  Test-tail ROC-AUC: {auc:.4f}   PR-AUC: {pr_auc:.4f}  "
          f"(base rate {sum(y_true)/len(y_true)*100:.2f}%)")

    os.makedirs("models", exist_ok=True)
    model_file = MODEL_FILE_BY_LABEL[label_col]
    base_artifact = {
        "model": model,
        "feature_cols": FEATURE_COLS,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "label": label_col,
        "cohort": "subs_dismiss_first_visit",
        "model_version": MODEL_VERSION,
        "trained_through_date": str(df["entry_date"].max().date()),
        "n_train": len(train_df),
        "test_auc": float(auc) if auc == auc else None,
        "test_pr_auc": float(pr_auc),
    }

    if threshold_method == "percentile":
        thresh = percentile_filter_threshold(scores, args.filter_exclude_pct)
        share_excluded = sum(1 for s in scores if s >= thresh) / len(scores)
        print(f"  Filter threshold (exclude top {args.filter_exclude_pct:.0f}%): {thresh:.4f}  "
              f"share_excluded={share_excluded*100:.1f}%")
        artifact = {**base_artifact, "filter_threshold": float(thresh)}
    else:
        target_recall = args.target_recall if args.target_recall is not None else default_target_recall[label_col]
        thresh, recall = find_threshold(y_true, scores, target_recall=target_recall)
        above = pd.Series(scores) >= thresh
        print(f"  Threshold (target_recall={target_recall*100:.0f}%): {thresh:.4f}  "
              f"recall_above_threshold={recall*100:.1f}%  share_above={above.mean()*100:.1f}%")
        yj_thresh, yj_tpr, yj_fpr = youden_threshold(y_true, scores)
        print(f"  (for comparison, NOT deployed) Youden's-J: {yj_thresh:.4f}  "
              f"tpr={yj_tpr*100:.1f}%  fpr={yj_fpr*100:.1f}%")
        if not (auc == auc) or auc <= 0.5:
            print("\n*** GO/NO-GO GATE FAILED: test-tail AUC is NaN or <= 0.5 — do NOT deploy. ***")
        artifact = {**base_artifact, "threshold": float(thresh), "show_if_score_gte_threshold": True}

    joblib.dump(artifact, model_file)
    print(f"\nSaved -> {model_file}  model_version={MODEL_VERSION}")
    return artifact


if __name__ == "__main__":
    main()
