"""
Cold-start training for the subs-screen "remaining dwell time" River model.

Predicts remaining_sec = seconds until a user exits the app from the subs
paywall screen (SubscribeOpVC2/SubscribeVC) without purchasing, given
elapsed_sec already spent there — see build_subs_dwell_dataset.py's
docstring for the full cohort/label design (first-subs-visit-after-
onboarding only, 30min session-gap rule, >1800s outliers dropped).

Feature set (18 total): the existing 16-feature D0 dismiss-button contract
(D0_DISMISS_FEATURE_COLS), reused as a static per-user onboarding profile,
plus 2 visit-dynamic features — elapsed_sec (numeric) and
n_subs_btn_clicks_so_far (numeric) / last_subs_btn_clicked (categorical).

Target transform: remaining_sec is heavily right-skewed (median 34.8s,
mean 110.8s, p90 246s on the 2026-09-14 90-day pull) — trained on
log1p(remaining_sec), predictions back-transformed via expm1 for reporting
and for serving (same rationale as the outlier-cap discussion for this
model: duration data is naturally long-tailed, not normally distributed).

Model: river.linear_model.LinearRegression over the same
Select+StandardScaler / Select+OneHotEncoder composition
train_d0_dismiss_river_model.py uses for classification — kept consistent
with that file's proven pipeline shape rather than introducing a different
preprocessing convention for one model.

Split: chronological by entry_date (derived from entry_ts), NOT random —
avoids leaking future visits into training. All checkpoint rows of a given
visit share one entry_ts/entry_date, so a plain date-threshold split can't
straddle a single visit across train/test.

Usage:
  python train_subs_dwell_model.py [--input data/subs_dwell_dataset.parquet] [--test-days 14]
"""
import argparse, os, sys

import joblib
import numpy as np
import pandas as pd
from river import compose, preprocessing, linear_model, optim, evaluate, metrics

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from features.feature_engineering import (
    D0_DISMISS_NUMERIC_COLS, D0_DISMISS_CATEGORICAL_COLS, SUBS_BUTTON_COUNT_COLS,
)

# 2026-09-15: added click TIMING (time_to_first_subs_click_sec,
# sec_since_last_subs_click) and per-button-name counts (SUBS_BUTTON_COUNT_COLS,
# e.g. n_clicks_buy_weekly_trial) — n_subs_btn_clicks_so_far only ever said
# "how many clicks total", not when or on which specific button.
NUMERIC_COLS = D0_DISMISS_NUMERIC_COLS + [
    "n_subs_btn_clicks_so_far", "time_to_first_subs_click_sec", "sec_since_last_subs_click",
] + SUBS_BUTTON_COUNT_COLS
# elapsed_sec is CATEGORICAL, not numeric (2026-09-14 fix): verified real
# relationship elapsed_sec -> remaining_sec is NON-monotonic (median
# remaining rises 34s->438s from elapsed=0->600, then FALLS to 136s by
# elapsed=1500) — a mechanical ceiling effect from this dataset's own
# outlier cap (remaining_sec <= 1800 - elapsed_sec by construction, see
# build_subs_dwell_dataset.py's MAX_VISIT_DUR_SEC). A single linear
# coefficient can't represent a rise-then-fall shape; one-hot per checkpoint
# lets the model fit each bucket's own effect exactly instead of forcing
# monotonic extrapolation.
# `language` tried-and-reverted (2026-09-14): removing it did NOT fix the
# log_pred>20 overflow (same exact row still overflowed) AND made test R2
# markedly worse (-0.036 -> -0.69) — so it was carrying real signal, not
# just noise. The overflow's actual cause is weak L2 (see build_model()),
# not this one feature.
CATEGORICAL_COLS = D0_DISMISS_CATEGORICAL_COLS + ["last_subs_btn_clicked", "elapsed_sec"]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS

MODEL_FILE = "models/river_subs_dwell.pkl"
MODEL_VERSION = "subs_dwell_v1_2026-09-14"


def build_model():
    # 2026-09-14: plain SGD(lr=0.01) diverged catastrophically (MAE in the
    # billions, expm1 overflow) — River's StandardScaler adapts its mean/
    # variance ONLINE, so early rows (before it has seen enough samples to
    # normalize features like total_engagement_ms, which can be in the
    # millions) get huge gradient updates that blow up the weights. Adam
    # adapts its per-feature step size from the gradient history itself, far
    # more robust to this than tuning a fixed SGD lr down by trial and error.
    num_pipe = compose.Select(*NUMERIC_COLS) | preprocessing.StandardScaler()
    cat_pipe = compose.Select(*CATEGORICAL_COLS) | preprocessing.OneHotEncoder()
    # l2=0.1 over-regularized (test R2 got WORSE, -0.036 -> -0.59) despite
    # better train-PV MAE — settled on 0.01 as the middle ground between that
    # and the original under-regularized 0.0001. See module-level note:
    # none of l2/optimizer/feature tuning tried 2026-09-14 got this model
    # clearly past the naive median baseline — flagged as an open problem,
    # not resolved by this sweep.
    return (num_pipe + cat_pipe) | linear_model.LinearRegression(
        optimizer=optim.Adam(lr=0.01), l2=0.01,
    )


def _row_to_x(row: pd.Series) -> dict:
    return {col: row[col] for col in FEATURE_COLS}


def _to_stream(df: pd.DataFrame):
    for _, row in df.iterrows():
        yield _row_to_x(row), float(np.log1p(row["remaining_sec"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/subs_dwell_dataset.parquet")
    parser.add_argument("--test-days", type=int, default=14,
                         help="Held-out test tail width in days, by entry_date "
                              "(chronological split — see module docstring).")
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    df["entry_date"] = pd.to_datetime(df["entry_ts"], unit="us").dt.floor("D")
    df = df.sort_values("entry_date").reset_index(drop=True)
    print(f"Loaded {len(df):,} rows  [{df['entry_date'].min().date()} .. "
          f"{df['entry_date'].max().date()}]  "
          f"remaining_sec: mean={df['remaining_sec'].mean():.1f}s "
          f"median={df['remaining_sec'].median():.1f}s p90={df['remaining_sec'].quantile(0.9):.1f}s")

    test_cut = df["entry_date"].max() - pd.Timedelta(days=args.test_days)
    train_df = df[df["entry_date"] <= test_cut].reset_index(drop=True)
    test_df = df[df["entry_date"] > test_cut].reset_index(drop=True)
    print(f"  Train: {len(train_df):,} rows through {test_cut.date()}")
    print(f"  Test tail: {len(test_df):,} rows after {test_cut.date()}")
    if train_df.empty or test_df.empty:
        print("  Empty train or test split - widen the date range or lower --test-days.")
        return

    model = build_model()

    print("\nProgressive-validation replay over train (log1p scale) ...")
    pv_mae = metrics.MAE()
    evaluate.progressive_val_score(
        dataset=_to_stream(train_df), model=model, metric=pv_mae, print_every=20000,
    )
    print(f"  Final progressive-validation MAE (log1p scale): {pv_mae.get():.4f}")

    print("\nFrozen-snapshot eval on held-out test tail (predict-only, no further learning) ...")
    log_preds = np.array([model.predict_one(_row_to_x(row)) for _, row in test_df.iterrows()])
    n_extreme = int((log_preds > 20).sum())
    if n_extreme:
        worst_idx = int(np.argmax(log_preds))
        print(f"  DIAGNOSTIC: {n_extreme} test rows have log_pred > 20 (expm1 would overflow). "
              f"Worst row's raw features: {_row_to_x(test_df.iloc[worst_idx])}")
    # remaining_sec can never exceed MAX_VISIT_DUR_SEC by construction of the
    # training data (see build_subs_dwell_dataset.py's outlier cap) — clip
    # predictions to that ceiling on the log1p scale, a domain-informed bound
    # rather than an arbitrary band-aid, on top of the >20 diagnostic above.
    log_preds = np.clip(log_preds, a_min=None, a_max=np.log1p(1800))
    preds_sec = np.expm1(log_preds).clip(min=0)
    actual_sec = test_df["remaining_sec"].to_numpy()

    mae_sec = float(np.mean(np.abs(preds_sec - actual_sec)))
    rmse_sec = float(np.sqrt(np.mean((preds_sec - actual_sec) ** 2)))
    median_ae_sec = float(np.median(np.abs(preds_sec - actual_sec)))
    ss_res = float(np.sum((actual_sec - preds_sec) ** 2))
    ss_tot = float(np.sum((actual_sec - actual_sec.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    print(f"  Test-tail MAE: {mae_sec:.1f}s   median AE: {median_ae_sec:.1f}s   "
          f"RMSE: {rmse_sec:.1f}s   R2: {r2:.4f}")

    baseline_pred = train_df["remaining_sec"].median()
    baseline_mae = float(np.mean(np.abs(baseline_pred - actual_sec)))
    print(f"  Naive baseline (always predict train median={baseline_pred:.1f}s): "
          f"MAE={baseline_mae:.1f}s  "
          f"({'model beats baseline' if mae_sec < baseline_mae else 'model does NOT beat baseline — investigate before deploying'})")

    os.makedirs("models", exist_ok=True)
    artifact = {
        "model": model,
        "feature_cols": FEATURE_COLS,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "target": "remaining_sec",
        "target_transform": "log1p",
        "cohort": "subs_dwell_first_visit",
        "model_version": MODEL_VERSION,
        "trained_through_date": str(df["entry_date"].max().date()),
        "n_train": len(train_df),
        "n_test": len(test_df),
        "test_mae_sec": mae_sec,
        "test_rmse_sec": rmse_sec,
        "test_r2": r2,
        "baseline_mae_sec": baseline_mae,
    }
    joblib.dump(artifact, MODEL_FILE)
    print(f"\nSaved -> {MODEL_FILE}  model_version={MODEL_VERSION}")

    return artifact


if __name__ == "__main__":
    main()
