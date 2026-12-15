"""
Export the trained River D0 dismiss-button models (river_d0_dismiss.pkl /
river_d0_dismiss_willpay.pkl) to a small, self-contained JSON each app
can bundle and score ENTIRELY ON-DEVICE, no network call.

Why this is safe/exact: both models are a
compose.Select | StandardScaler  +  compose.Select | OneHotEncoder
                                  |  LogisticRegression
pipeline (river_d0_dismiss_willpay.pkl additionally wrapped in
imblearn.RandomUnderSampler at TRAIN time only — RandomUnderSampler does
NOT alter inference, m.classifier is the identical Pipeline; unwrapped here).
Verified directly against River 0.22.0 source (2026-09-16):

  LogisticRegression.predict_proba_one(x):
      p = sigmoid(weights @ x + intercept)          # river/linear_model/base.py, log_reg.py
  StandardScaler.transform_one(x):
      scaled[i] = safe_div(x[i] - means[i], vars[i] ** 0.5)   # 0.0 if vars[i] == 0
  OneHotEncoder.transform_one(x):
      {"{col}_{value}": 1, ...all other known "{col}_{other_value}": 0...}

Because every OTHER known category contributes exactly 0 to the weights-dot
product (0 * weight = 0), scoring a single row never needs the encoder's
full known-category list — only weights.get(f"{col}_{value}", 0.0) for the
value actually present (0.0 if that exact value was never seen in training,
same as River's own behavior for an unseen category). So the ENTIRE model
reduces to: weights dict + intercept + per-numeric-feature (mean, var) +
threshold — no River/scikit runtime needed on the client at all.

On-device scoring formula (implement identically in Swift):
    z = intercept
    for feat in numeric_cols:
        std = sqrt(scaler_vars[feat])
        scaled = (raw[feat] - scaler_means[feat]) / std if std != 0 else 0.0
        z += weights.get(feat, 0.0) * scaled
    for col in categorical_cols:
        z += weights.get(f"{col}_{raw[col]}", 0.0)   # 0.0 if key absent
    score = 1.0 / (1.0 + exp(-z))
    # is_lost:      show_dismiss_button = score >= threshold
    # will_pay_7d:  exclude_from_button = score >= filter_threshold

Usage:
  python export_d0_dismiss_model_ios.py
    -> writes models/river_d0_dismiss_ios.json
       models/river_d0_dismiss_willpay_ios.json
"""
import json
import os

import joblib


def _unwrap_classifier(model):
    """RandomUnderSampler (only wraps will_pay_7d, base_rate outside
    35-65%) only resamples what LEARNS — at inference time
    predict_proba_one delegates straight to .classifier, so unwrapping is
    exact, not an approximation."""
    if type(model).__name__ == "RandomUnderSampler":
        return model.classifier
    return model


def _find_scaler_and_ohe(pipeline):
    """Pipeline = TransformerUnion(num_pipe, cat_pipe) | LogisticRegression.
    Identify num_pipe/cat_pipe by CONTENT (StandardScaler vs OneHotEncoder),
    not by dict insertion order — river.compose.Pipeline exposes .steps as
    an ordered dict, TransformerUnion.transformers likewise; matching by
    type is robust to either ordering."""
    steps = list(pipeline.steps.values())
    tu, lr = steps[0], steps[1]
    scaler = None
    for sub_pipe in tu.transformers.values():
        sub_steps = list(sub_pipe.steps.values())
        for s in sub_steps:
            if type(s).__name__ == "StandardScaler":
                scaler = s
    if scaler is None:
        raise ValueError("Could not locate StandardScaler in pipeline — export logic out of date.")
    return scaler, lr


def export_one(artifact_path: str, out_path: str):
    artifact = joblib.load(artifact_path)
    model = _unwrap_classifier(artifact["model"])
    scaler, lr = _find_scaler_and_ohe(model)

    weights = {k: float(v) for k, v in dict(lr.weights).items()}
    intercept = float(lr.intercept)
    scaler_means = {k: float(v) for k, v in dict(scaler.means).items()}
    scaler_vars = {k: float(v) for k, v in dict(scaler.vars).items()}

    out = {
        "model_version": artifact.get("model_version"),
        "label": artifact.get("label"),
        "role": artifact.get("role"),
        "numeric_cols": list(artifact["numeric_cols"]),
        "categorical_cols": list(artifact["categorical_cols"]),
        "intercept": intercept,
        "weights": weights,
        "scaler_means": scaler_means,
        "scaler_vars": scaler_vars,
    }
    if "threshold" in artifact:
        out["threshold"] = float(artifact["threshold"])
        out["decision_rule"] = "show_dismiss_button = score >= threshold"
    if "filter_threshold" in artifact:
        out["filter_threshold"] = float(artifact["filter_threshold"])
        out["decision_rule"] = "exclude_from_button = score >= filter_threshold"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, sort_keys=True)

    n_missing_numeric = sum(1 for c in out["numeric_cols"] if c not in scaler_means)
    print(f"  {artifact_path} -> {out_path}")
    print(f"    label={out['label']}  numeric_cols={len(out['numeric_cols'])} "
          f"categorical_cols={len(out['categorical_cols'])}  weights={len(weights)}  "
          f"missing_scaler_stats={n_missing_numeric}")


def main():
    export_one("models/river_d0_dismiss.pkl", "models/river_d0_dismiss_ios.json")
    export_one("models/river_d0_dismiss_willpay.pkl", "models/river_d0_dismiss_willpay_ios.json")


if __name__ == "__main__":
    main()
