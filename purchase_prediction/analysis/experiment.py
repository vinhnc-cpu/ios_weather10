"""
Holdout experiment helpers.

Group assignment: hash(user_pseudo_id) % 100 < HOLDOUT_PCT → "holdout"
  - Deterministic: same user always same group
  - No DB needed: compute on the fly anywhere

Usage:
  from analysis.experiment import experiment_group, EXPERIMENT_START_DATE
"""
import hashlib
import datetime

HOLDOUT_PCT          = 10       # 10% users không nhận ML paywall → control group
EXPERIMENT_START_DATE = datetime.date(2026, 8, 5)   # ngày bắt đầu experiment


def experiment_group(user_pseudo_id: str) -> str:
    """Return 'holdout' hoặc 'model' cho user này."""
    h = int(hashlib.md5(user_pseudo_id.encode()).hexdigest(), 16)
    return "holdout" if (h % 100) < HOLDOUT_PCT else "model"


def is_holdout(user_pseudo_id: str) -> bool:
    return experiment_group(user_pseudo_id) == "holdout"
