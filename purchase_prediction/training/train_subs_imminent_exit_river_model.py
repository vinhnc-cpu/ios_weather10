"""
Cold-start training for "will this user app_exit in the NEXT 1 SECOND"
(imminent_exit_2s) — see build_subs_imminent_exit_dataset.py for the full
cohort/label rationale. Reuses build_model()/find_threshold()/
youden_threshold() from train_d0_dismiss_river_model.py unchanged.

elapsed_sec is CATEGORICAL (one-hot per second, 0..29) — same rationale as
every other subs-screen model in this codebase (train_subs_dwell_model.py,
train_subs_dismiss_river_model.py): its relationship to the outcome is not
expected to be linear/monotonic, so one-hot per second lets the model learn
each second's own hazard rate independently.

Usage:
  python train_subs_imminent_exit_river_model.py [--target-recall 0.80]
"""
import argparse, os, sys

import joblib
import pandas as pd
from river import evaluate, metrics

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from features.feature_engineering import D0_DISMISS_NUMERIC_COLS, D0_DISMISS_CATEGORICAL_COLS, SUBS_BUTTON_COUNT_COLS
from training.train_d0_dismiss_river_model import (
    build_model, _row_to_x, _to_stream, find_threshold, youden_threshold,
)

# D0_DISMISS_NUMERIC_COLS carries its OWN 3 subs-10s-click columns (see
# train_subs_dismiss_river_model.py's 2026-09-17 fix comment for why these
# must be stripped before reuse — this dataset doesn't have those columns).
_D0_ONLY_SUBS_CLICK_COLS = {
    "n_subs_btn_clicks_10s", "time_to_first_subs_click_10s_sec", "sec_since_last_subs_click_10s",
}
NUMERIC_COLS = [c for c in D0_DISMISS_NUMERIC_COLS if c not in _D0_ONLY_SUBS_CLICK_COLS] + [
    "n_subs_btn_clicks_so_far", "time_to_first_subs_click_sec", "sec_since_last_subs_click",
] + SUBS_BUTTON_COUNT_COLS
CATEGORICAL_COLS = D0_DISMISS_CATEGORICAL_COLS + ["last_subs_btn_clicked", "elapsed_sec"]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS

TEST_WINDOW_DAYS = 14
LABEL_COL = "imminent_exit_2s"
MODEL_FILE = "models/river_subs_imminent_exit.pkl"
MODEL_VERSION = "subs_imminent_exit_2s_v1_2026-09-18"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/subs_imminent_exit_dataset.parquet")
    parser.add_argument("--target-recall", type=float, default=0.80)
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    df["entry_date"] = pd.to_datetime(df["entry_ts"], unit="us").dt.floor("D")
    df = df.sort_values("entry_date").reset_index(drop=True)
    base_rate = df[LABEL_COL].mean()
    print(f"Loaded {len(df):,} rows  [{df['entry_date'].min().date()} .. "
          f"{df['entry_date'].max().date()}]  label={LABEL_COL}  base_rate={base_rate*100:.3f}%")

    test_cut = df["entry_date"].max() - pd.Timedelta(days=TEST_WINDOW_DAYS)
    train_df = df[df["entry_date"] <= test_cut].reset_index(drop=True)
    test_df = df[df["entry_date"] > test_cut].reset_index(drop=True)
    print(f"  Train: {len(train_df):,} rows through {test_cut.date()}")
    print(f"  Test tail: {len(test_df):,} rows after {test_cut.date()}")
    if train_df.empty or test_df.empty:
        print("  Empty train or test split - widen --input date range.")
        return

    use_undersample = not (0.35 <= base_rate <= 0.65)
    print(f"  use_undersample={use_undersample} (base_rate={base_rate*100:.3f}%)")
    model = build_model(use_undersample, NUMERIC_COLS, CATEGORICAL_COLS)

    print("\nProgressive-validation replay over train ...")
    pv_metric = metrics.ROCAUC()
    evaluate.progressive_val_score(
        dataset=_to_stream(train_df, LABEL_COL, FEATURE_COLS), model=model, metric=pv_metric, print_every=10000,
    )
    print(f"  Final progressive-validation ROC-AUC (train): {pv_metric.get():.4f}")

    print("\nFrozen-snapshot eval on held-out test tail (predict-only, no further learning) ...")
    scores = [model.predict_proba_one(_row_to_x(row, FEATURE_COLS)).get(True, 0.0) for _, row in test_df.iterrows()]
    from sklearn.metrics import roc_auc_score, average_precision_score
    y_true = test_df[LABEL_COL].astype(int).tolist()
    auc = roc_auc_score(y_true, scores) if sum(y_true) not in (0, len(y_true)) else float("nan")
    pr_auc = average_precision_score(y_true, scores)
    print(f"  Test-tail ROC-AUC: {auc:.4f}   PR-AUC: {pr_auc:.4f}  "
          f"(base rate {sum(y_true)/len(y_true)*100:.3f}%)")

    thresh, recall = find_threshold(y_true, scores, target_recall=args.target_recall)
    above = pd.Series(scores) >= thresh
    print(f"  Threshold (target_recall={args.target_recall*100:.0f}%): {thresh:.4f}  "
          f"recall_above_threshold={recall*100:.1f}%  share_above={above.mean()*100:.1f}%")
    yj_thresh, yj_tpr, yj_fpr = youden_threshold(y_true, scores)
    print(f"  (for comparison, NOT deployed) Youden's-J: {yj_thresh:.4f}  tpr={yj_tpr*100:.1f}%  fpr={yj_fpr*100:.1f}%")

    os.makedirs("models", exist_ok=True)
    artifact = {
        "model": model,
        "feature_cols": FEATURE_COLS,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "label": LABEL_COL,
        "cohort": "subs_imminent_exit_2s",
        "model_version": MODEL_VERSION,
        "trained_through_date": str(df["entry_date"].max().date()),
        "n_train": len(train_df),
        "threshold": float(thresh),
        "test_auc": float(auc) if auc == auc else None,
        "test_pr_auc": float(pr_auc),
    }
    joblib.dump(artifact, MODEL_FILE)
    print(f"\nSaved -> {MODEL_FILE}  model_version={MODEL_VERSION}")
    return artifact


if __name__ == "__main__":
    main()
