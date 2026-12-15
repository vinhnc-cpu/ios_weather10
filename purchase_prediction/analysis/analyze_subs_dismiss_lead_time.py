"""
Trả lời 2 câu hỏi cho model "subs dismiss v2" (is_lost + will_pay_7d,
train_subs_dismiss_river_model.py):

  1. Lead-time: lúc model quyết định show dismiss button (điểm vượt
     ngưỡng lần đầu) còn cách bao xa so với lúc user THỰC SỰ rời màn
     subs (exit_ts thật, từ cohort SQL)? Nếu lead-time gần 0, đúng như lo
     ngại — model chỉ "chín" đúng lúc user đã đi mất, không còn cửa sổ
     hành động.
  2. Accuracy theo elapsed_sec: AUC/PR-AUC đổi thế nào qua từng mốc
     checkpoint (0s..1500s) — chấm sớm (lead-time dài hơn) đánh đổi bao
     nhiêu accuracy so với chấm muộn.

Vì is_lost/will_pay_7d là model ONLINE đã đóng băng (frozen .pkl, không
học tiếp khi chạy) nên toàn bộ câu trả lời nằm sẵn trong dữ liệu lịch sử
đã có — không cần deploy thật để biết.

Yêu cầu chạy TRƯỚC (không tự train ở đây):
  python training/build_subs_dismiss_dataset.py --days 90
  python training/train_subs_dismiss_river_model.py --label is_lost
  python training/train_subs_dismiss_river_model.py --label will_pay_7d

Usage:
  python analysis/analyze_subs_dismiss_lead_time.py
"""
import os, sys

import joblib
import pandas as pd
from clickhouse_driver import Client
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs.settings import CH_HOST, CH_PASSWORD, CH_PORT, CH_USER
from training.build_subs_dismiss_dataset import fetch_cohort
from training.train_d0_dismiss_river_model import _row_to_x
from training.train_subs_dismiss_river_model import FEATURE_COLS, MODEL_FILE_BY_LABEL, TEST_WINDOW_DAYS

DATASET_FILE = "data/subs_dismiss_dataset.parquet"


def load_models():
    is_lost_art = joblib.load(MODEL_FILE_BY_LABEL["is_lost"])
    will_pay_art = joblib.load(MODEL_FILE_BY_LABEL["will_pay_7d"])
    if "threshold" not in is_lost_art:
        raise ValueError(f"{MODEL_FILE_BY_LABEL['is_lost']} không có 'threshold' — train lại với --label is_lost")
    if "filter_threshold" not in will_pay_art:
        raise ValueError(f"{MODEL_FILE_BY_LABEL['will_pay_7d']} không có 'filter_threshold' — train lại với --label will_pay_7d")
    return is_lost_art, will_pay_art


def score_dataset(df: pd.DataFrame, is_lost_art: dict, will_pay_art: dict) -> pd.DataFrame:
    """Chấm lại TOÀN BỘ checkpoint (không chỉ 1 mốc cố định) bằng đúng 2
    model đã train, để mô phỏng "loop qua mọi elapsed_sec đã quan sát"."""
    is_lost_model, will_pay_model = is_lost_art["model"], will_pay_art["model"]
    is_lost_scores, will_pay_scores = [], []
    for _, row in df.iterrows():
        x = _row_to_x(row, FEATURE_COLS)
        is_lost_scores.append(is_lost_model.predict_proba_one(x).get(True, 0.0))
        will_pay_scores.append(will_pay_model.predict_proba_one(x).get(True, 0.0))
    out = df.copy()
    out["is_lost_score"] = is_lost_scores
    out["will_pay_score"] = will_pay_scores
    out["decision"] = (out["is_lost_score"] >= is_lost_art["threshold"]) & \
                       (out["will_pay_score"] < will_pay_art["filter_threshold"])
    return out


def lead_time_analysis(scored: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    fired = (
        scored[scored["decision"]]
        .sort_values("elapsed_sec")
        .groupby(["user_pseudo_id", "entry_ts"], as_index=False)
        .first()[["user_pseudo_id", "entry_ts", "elapsed_sec", "is_lost_score", "will_pay_score"]]
        .rename(columns={"elapsed_sec": "fire_elapsed_sec"})
    )
    merged = fired.merge(
        cohort[["user_pseudo_id", "entry_ts", "total_dur_sec"]],
        on=["user_pseudo_id", "entry_ts"], how="left",
    )
    merged["lead_time_sec"] = merged["total_dur_sec"] - merged["fire_elapsed_sec"]

    n_visits = scored[["user_pseudo_id", "entry_ts"]].drop_duplicates().shape[0]
    n_fired = len(merged)
    print("\n=== 1. LEAD-TIME: điểm vượt ngưỡng lần đầu cách lúc rời thật bao xa? ===")
    print(f"Visit trong test-tail: {n_visits:,}  |  Visit có ít nhất 1 checkpoint quyết định show: "
          f"{n_fired:,} ({n_fired / n_visits * 100:.1f}%)")
    if n_fired:
        print("\nPhân phối lead_time_sec (dương = còn kịp, càng gần 0 càng sát lúc rời thật):")
        print(merged["lead_time_sec"].describe(percentiles=[.1, .25, .5, .75, .9]).to_string())
        no_margin = (merged["lead_time_sec"] <= 5).mean() * 100
        print(f"\n% visit mà lúc quyết định show CÁCH lúc rời thật <= 5s (gần như không còn cửa sổ hành động): "
              f"{no_margin:.1f}%")
    return merged


def accuracy_by_checkpoint(scored: pd.DataFrame, label_col: str, score_col: str) -> pd.DataFrame:
    """AUC/PR-AUC theo từng mốc elapsed_sec, cộng thêm độ lợi so với mốc
    sớm nhất (elapsed_sec=0, tức lúc vừa vào màn subs — chưa có hành vi
    click nào) — đây là baseline "0 thông tin thêm ngoài 16 feature D0
    tĩnh", vì ở elapsed=0, n_subs_btn_clicks_so_far/last_subs_btn_clicked/
    time_to_first_subs_click_sec/sec_since_last_subs_click đều ở giá trị
    mặc định giống hệt nhau cho mọi user."""
    rows = []
    for elapsed, g in scored.groupby("elapsed_sec"):
        y = g[label_col].astype(int)
        s = g[score_col]
        auc = roc_auc_score(y, s) if y.nunique() > 1 else float("nan")
        pr_auc = average_precision_score(y, s) if y.sum() else float("nan")
        rows.append((elapsed, len(g), y.mean(), auc, pr_auc))
    out = pd.DataFrame(rows, columns=["elapsed_sec", "n_rows", "base_rate", "auc", "pr_auc"])
    baseline_auc = out.loc[out["elapsed_sec"] == 0, "auc"]
    baseline_auc = baseline_auc.iloc[0] if len(baseline_auc) else float("nan")
    out["auc_gain_vs_elapsed0"] = out["auc"] - baseline_auc
    print(f"\n=== 2. ACCURACY theo elapsed_sec (label={label_col}) ===")
    print(out.to_string(index=False))
    return out


def full_info_ceiling(scored: pd.DataFrame, label_col: str, score_col: str) -> None:
    """Độ lợi thông tin TỐI ĐA: lấy checkpoint CUỐI CÙNG mỗi visit từng có
    (tức toàn bộ hành vi click user đã tạo ra trên màn subs trước khi rời
    — không phải 1 mốc cố định, mỗi visit dài ngắn khác nhau), so AUC/PR-AUC
    với mốc elapsed=0 (baseline, coi như chưa biết gì về hành vi trên màn
    subs). Đây là trần lý thuyết — không dùng được trong thực tế vì phải
    ĐỢI user rời mới biết "cuối cùng" là checkpoint nào, chỉ để đo xem còn
    bao nhiêu dư địa cải thiện nếu có được toàn bộ dữ liệu."""
    baseline = scored[scored["elapsed_sec"] == 0]
    full_data = (
        scored.sort_values("elapsed_sec")
        .groupby(["user_pseudo_id", "entry_ts"], as_index=False)
        .last()
    )

    def _auc_pr(g):
        y = g[label_col].astype(int)
        s = g[score_col]
        auc = roc_auc_score(y, s) if y.nunique() > 1 else float("nan")
        pr = average_precision_score(y, s) if y.sum() else float("nan")
        return auc, pr

    base_auc, base_pr = _auc_pr(baseline)
    full_auc, full_pr = _auc_pr(full_data)
    print(f"\n=== 3. TRẦN LÝ THUYẾT — độ lợi khi có TOÀN BỘ dữ liệu visit (label={label_col}) ===")
    print(f"  elapsed=0 (chưa biết gì về hành vi subs):        AUC={base_auc:.4f}  PR-AUC={base_pr:.4f}  (n={len(baseline):,})")
    print(f"  checkpoint cuối mỗi visit (toàn bộ dữ liệu đã có): AUC={full_auc:.4f}  PR-AUC={full_pr:.4f}  (n={len(full_data):,})")
    print(f"  Độ lợi thông tin tối đa: ΔAUC={full_auc - base_auc:+.4f}  ΔPR-AUC={full_pr - base_pr:+.4f}")
    print("  (đây là trần — chờ đến mốc bất kỳ giữa 2 đầu này chỉ đạt được 1 phần của độ lợi trên,"
          " xem bảng mục 2 để biết đạt bao nhiêu % ở từng mốc thực tế có thể trigger)")


def main():
    if not os.path.exists(DATASET_FILE):
        print(f"Thiếu {DATASET_FILE} — chạy training/build_subs_dismiss_dataset.py trước.")
        return

    df = pd.read_parquet(DATASET_FILE)
    df["entry_date"] = pd.to_datetime(df["entry_ts"], unit="us").dt.floor("D")
    test_cut = df["entry_date"].max() - pd.Timedelta(days=TEST_WINDOW_DAYS)
    test_df = df[df["entry_date"] > test_cut].reset_index(drop=True)
    n_visits = test_df[["user_pseudo_id", "entry_ts"]].drop_duplicates().shape[0]
    print(f"Test-tail: {len(test_df):,} dòng checkpoint từ {n_visits:,} visit "
          f"(sau {test_cut.date()}) — cùng split logic với train_subs_dismiss_river_model.py")

    is_lost_art, will_pay_art = load_models()
    scored = score_dataset(test_df, is_lost_art, will_pay_art)

    client = Client(host=CH_HOST, port=CH_PORT, user=CH_USER, password=CH_PASSWORD)
    min_date, max_date = test_cut.date().isoformat(), df["entry_date"].max().date().isoformat()
    cohort = fetch_cohort(client, min_date, max_date)

    lead_time_analysis(scored, cohort)
    accuracy_by_checkpoint(scored, "is_lost", "is_lost_score")
    accuracy_by_checkpoint(scored, "will_pay_7d", "will_pay_score")
    full_info_ceiling(scored, "is_lost", "is_lost_score")
    full_info_ceiling(scored, "will_pay_7d", "will_pay_score")


if __name__ == "__main__":
    main()
