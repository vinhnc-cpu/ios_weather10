# iOS Weather10 — Purchase Prediction & D0 Dismiss-Button System

Cập nhật lần cuối: 2026-09-04. Tài liệu này ghi lại toàn bộ hệ thống ML dự
đoán mua hàng / churn cho app iOS Weather10, tập trung vào hệ thống mới nhất
— **D0 Dismiss-Button Decision Service** (River online learning) — và tham
chiếu ngắn tới pipeline LightGBM cũ hơn đang chạy song song.

---

## 1. Tổng quan hệ thống

Có **2 hệ thống ML độc lập, chạy song song, không dùng chung code**:

| | Paywall chính (LightGBM, cũ) | D0 Dismiss-Button (River, mới) |
|---|---|---|
| Mục đích | Quyết định có hiện paywall + loại paywall nào | Quyết định có hiện **nút tắt** trên paywall D0 hay không |
| Model | LightGBM, train batch | `river.linear_model.LogisticRegression`, học online |
| Label | Purchase trong 7 ngày | `is_lost` — user có bao giờ chạm màn `SummaryVC` không |
| Serving | Cache RAM, nạp từ bảng đã tính trước | Tính real-time mỗi request (`predict_proba_one`) |
| Tự động hoá | **cron job** (`/home/toh/purchase_prediction/run_daily.sh`), KHÔNG qua Airflow | **Airflow DAG** `ios_weather10_purchase_daily` |
| Code sống ở | `/home/toh/purchase_prediction/` (server) | `/home/toh/airflow/dags/ios_weather10_purchase/` (server) |

⚠️ **Rất quan trọng**: 2 đường dẫn code trên server là **2 bản copy tách biệt,
đã lệch nhau** (khác cả nội dung `predict_all.py`, khác mtime). Sửa code ở 1
nơi **không** tự động áp dụng cho nơi khác. Toàn bộ công việc mô tả trong tài
liệu này chỉ động vào `/home/toh/airflow/dags/ios_weather10_purchase/`.

---

## 2. Kiến trúc hệ thống D0 Dismiss-Button

```
App (Swift, lúc ob_done — ngay TRƯỚC khi hiện paywall D0 lần đầu)
  │  tự tính 14 feature cục bộ (device, timestamp, OS permission APIs...)
  │  KHÔNG cần gửi: sub_continent, market_tier (server tự suy ra từ IP)
  ▼
PaywallDecisionService.swift : fetchDismissButtonDecision(features:)
  │  GET https://<domain>/v1/dismiss-button-decision?...  (timeout 3.0s, an toàn mặc định = ẩn nút)
  │  Header: X-Api-Key, (Cloudflare tự thêm) CF-IPCountry
  ▼
Cloudflare Tunnel  →  nginx? (không, tunnel trỏ trực tiếp)  →  uvicorn (host, port 8000)
  ▼
api/main.py  →  GET /v1/dismiss-button-decision
  │  đọc header CF-IPCountry → api/geo_from_ip.resolve_geo() → sub_continent, market_tier
  │  gộp 16 feature → dismiss_model.predict(features)
  ▼
api/dismiss_model.py : predict()  —  HAI MODEL, HAI VAI TRÒ (2026-09-04):
  │  1) is_lost (PRIMARY): model_lost.predict_proba_one(x) → is_lost_score
  │     is_lost_score >= threshold_lost  →  is_lost_candidate = True
  │  2) will_pay_7d (FILTER, chỉ chấm nếu bước 1 = True — tiết kiệm compute):
  │     model_pay.predict_proba_one(x) → will_pay_score
  │     will_pay_score >= filter_threshold  →  bị loại trừ (có dấu hiệu mua thật,
  │       không mạo hiểm mất sale) — dù is_lost_candidate=True vẫn bị chặn
  │  show_dismiss_button = is_lost_candidate AND NOT willpay_excluded
  │  (nếu chưa deploy model filter → tự động fallback về chỉ dùng is_lost)
  ▼
Trả JSON {show_dismiss_button, score, will_pay_score, threshold_used,
          willpay_filter_threshold, model_version, experiment_group}
  │  đồng thời: log_decision() ghi 1 dòng vào ClickHouse (best-effort, không chặn response)
  ▼
App: nếu show_dismiss_button=true VÀ response về kịp timeout → thêm nút tắt vào paywall đã render sẵn

────────────────────────────────────────────────────────────────────────────
VÒNG LẶP HỌC LẠI (tách biệt hoàn toàn khỏi luồng serving trên) — HAI PASS ĐỘC LẬP:

Airflow DAG "ios_weather10_purchase_daily", task learn_dismiss_button_model
  (chạy 12:00 UTC hàng ngày, gọi _learn_one_dismiss_model() 2 lần)

  Pass 1 — is_lost (delay 91 ngày, cột learned):
  │  query decision ≥91 ngày tuổi, learned=0
  │  tính nhãn is_lost THẬT (user đó có bao giờ chạm SummaryVC không)
  │  model.learn_one(x, label) → ghi đè models/river_d0_dismiss.pkl
  │  đánh dấu learned=1

  Pass 2 — will_pay_7d (delay 8 ngày, cột learned_willpay riêng — 2 model
  hội tụ nhãn ở tốc độ khác nhau nên KHÔNG thể dùng chung 1 cờ):
  │  query decision ≥8 ngày tuổi, learned_willpay=0
  │  tính nhãn will_pay_7d THẬT (user có mua/trial trong 7 ngày không)
  │  model.learn_one(x, label) → ghi đè models/river_d0_dismiss_willpay.pkl
  │  đánh dấu learned_willpay=1
  ▼
  POST http://172.18.0.1:8000/v1/dismiss-model/reload  (nạp lại CẢ 2 artifact)
  (fallback: API tự poll mtime file mỗi 5 phút nếu gọi HTTP thất bại)
```

---

## 3. Cấu trúc thư mục (chỉ phần liên quan D0 Dismiss-Button)

```
purchase_prediction/
├── configs/settings.py              # hằng số chung: CH_HOST, MODEL_FILE_DISMISS_D0, ...
├── features/
│   ├── feature_engineering.py       # D0_DISMISS_FEATURE_COLS, D0_DISMISS_NUMERIC_COLS,
│   │                                 # D0_DISMISS_CATEGORICAL_COLS, _market_tier_from_country(),
│   │                                 # _device_generation(), _PRO_MODEL_IDENTIFIERS, ...
│   └── labeling.py                  # label_is_lost(), label_will_pay_7d() (dùng chung LightGBM pipeline)
├── training/
│   ├── build_d0_dismiss_dataset.py  # Query ClickHouse → data/d0_dismiss_dataset.parquet
│   └── train_d0_dismiss_river_model.py  # Train → models/river_d0_dismiss.pkl
├── api/
│   ├── main.py                      # FastAPI app — /v1/dismiss-button-decision + /v1/paywall-decision (cũ)
│   ├── dismiss_model.py             # load/predict/reload/log_decision cho model D0
│   ├── geo_from_ip.py               # ISO country code → sub_continent, market_tier (từ header CF-IPCountry)
│   └── PaywallDecisionService.swift # Client iOS (KHÔNG deploy server — tham chiếu cho dev app)
├── dag_ios_weather10_purchase_daily.py  # Airflow DAG — 4 task, xem mục 6
├── sql/ddl/create_tables.sql         # DDL bảng ios_weather10_dismiss_button_decisions_log
├── postman/dismiss_button_decision.postman_collection.json
├── models/river_d0_dismiss.pkl        # Artifact model is_lost PRIMARY (KHÔNG commit git)
└── models/river_d0_dismiss_willpay.pkl # Artifact model will_pay_7d FILTER (KHÔNG commit git)
```

---

## 4. Label & Feature

### Label: `is_lost`
`is_lost = 1` nếu user **KHÔNG BAO GIỜ** (không giới hạn thời gian) chạm màn
`SummaryVC` sau khi hoàn thành onboarding — tức chưa từng "qua được" paywall
cứng D0. Base rate thực tế ~49-51%. Tính bởi `features/labeling.py:label_is_lost()`.

Lưu ý: `SummaryVC` là màn dùng chung (không riêng cho luồng sau paywall), nên
label KHÔNG neo theo thời điểm `ob_done` — chỉ kiểm tra sự xuất hiện, không
so sánh thời gian trước/sau.

### 16 feature (`D0_DISMISS_FEATURE_COLS` = 14 client-sent + 2 server-resolved)

| Feature | Nguồn | Ghi chú |
|---|---|---|
| `onboarding_duration_sec` | Client | `ob_done_ts - install_ts` |
| `n_user_engagement_events` | Client | Đếm `user_engagement` trước ob_done |
| `total_engagement_ms` | Client | Tổng `engagement_time` trước ob_done |
| `time_on_permission_sec` | Client | `ob_done_ts - permission_step_ts` |
| `ios_major_version` | Client | `UIDevice.systemVersion` |
| `device_generation` | Client | Parse từ `iPhoneX,Y` (`sysctlbyname("hw.machine")`) |
| `is_pro_model` | Client | So khớp identifier với danh sách Pro/Max |
| `is_high_end_device` | Client | `device_generation >= 14` |
| `has_clicked_any_button` | Client | Có click nào trong onboarding không |
| `att_status` | Client | `ATTrackingManager.trackingAuthorizationStatus` |
| `acq_media_source` | Client | Từ SDK attribution (AppsFlyer) |
| `last_clicked_button` | Client | Tên nút cuối bấm, hoặc `"none"` |
| `permission_status` | Client | Ghép trạng thái quyền noti+location |
| `language` | Client | `Locale.current.identifier`, format `vi-vn` |
| **`sub_continent`** | **Server** | Từ header `CF-IPCountry` → `api/geo_from_ip.py` (UN M49 geoscheme) |
| **`market_tier`** | **Server** | Từ header `CF-IPCountry` → `high`/`medium`/`low`/`unknown` (115 nước, phân loại theo yêu cầu nghiệp vụ) |

`sub_continent`/`market_tier` **không** do app gửi — server tự tính từ IP
request (qua Cloudflare) vì đây là field geo-IP-resolved mà app không có API
cục bộ tương đương đáng tin cậy.

**10 feature đã thử và loại bỏ** (near-dead hoặc trùng lặp 100%, xem comment
trong `feature_engineering.py` để biết chi tiết từng cái): `has_intro_step`,
`has_permission_step`, `n_onboarding_steps_seen`, `n_session_start_events`,
`has_app_exit`, `attribution_resolved`, `is_organic`, `has_purchased_before`,
`has_trialed_before`, `is_western_market`, `n_button_clicks`,
`time_to_first_click_sec`, `continent` (thay bằng `sub_continent`),
`is_english_language` (thay bằng `language`), `is_high_purchase_market`
(thay bằng `market_tier`), `is_limited_ad_tracking` (thử, không cải thiện AUC).

---

## 5. Model — 2 model riêng biệt, 2 vai trò (2026-09-04)

### 5.1. `is_lost` — PRIMARY decision model (`models/river_d0_dismiss.pkl`)

- **Kiến trúc**: `river.linear_model.LogisticRegression`, optimizer `SGD(lr=0.01)`, `l2=0.0001`.
  Pipeline: `Select(numeric) | StandardScaler` + `Select(categorical) | OneHotEncoder` → `LogisticRegression`.
- **KHÔNG dùng `RandomUnderSampler`** (base rate ~50%, undersample benchmark cho thấy làm hại AUC).
  `build_model(use_undersample)` tự quyết theo base rate thực tế (chỉ bật ngoài khoảng 35-65%).
- **Đã benchmark 10 kiến trúc khác** (Perceptron, PAClassifier, ALMAClassifier, GaussianNB, KNN,
  BaggingClassifier, SRPClassifier, HoeffdingTree/Adaptive, EFDT, AdaBoost) — **tất cả tệ hơn**
  LogisticRegression (nhiều còn AUC < 0.5). Không đổi kiến trúc.
- **Cohort hiện tại** (2026-09-04, mở rộng từ 90→**120 ngày**): D0 users với `install_date` trong
  `[2026-04-16 .. 2026-08-14]`, buffer 21 ngày tính từ "hôm nay" để label `is_lost` đủ thời gian
  chín — 52,426 rows (`--days 120 --buffer-days 21`).
- **Kết quả hiện tại**: Test-tail ROC-AUC ≈ **0.6255**, threshold ≈ **0.329** (`target_recall=80%`),
  accuracy **57.13%**, precision **55.01%**, split ~73%/27%. Đây là mức yếu-vừa — chỉ dùng như
  tín hiệu bổ sung, không phải quyết định đáng tin cậy một mình.
- **Lịch sử benchmark cohort length**: trước khi có outlier-cap, sweep 45/90/120 ngày từng thấy
  120 ngày "bão hoà" ở cùng AUC như 90 ngày (không lợi thêm) trong khi attribution coverage giảm.
  Sau khi thêm outlier-cap (xem dưới), re-test 90 vs 120 ngày TRÊN CÙNG test-tail 4,866 dòng
  (2026-08-01→08-14) cho kết quả khác: 120 ngày thắng ở MỌI chỉ số — AUC 0.6208→0.6255, accuracy
  57.05%→57.13%, precision 54.95%→55.01%, ít 4 false-positive hơn (đổi lại: attribution resolved
  by ob_done giảm 11.9%→8.9%, vì `af_attribution_received` chỉ có data từ 2026-07-17). Nhỏ nhưng
  nhất quán ở mọi metric → đã đổi default cohort sang 120 ngày.
- **Đã thử và loại**: 6 feature tương tác (ratio/cross) — không cải thiện thêm. Kết luận: đang gần
  trần thực tế với feature set + kiến trúc hiện có.
- **Outlier cap** (2026-09-04): `onboarding_duration_sec`/`time_on_permission_sec` có đuôi cực đoan
  thật (tới ~20h/~18h — app bị background giữa lúc onboarding), làm méo mean/std online của
  `StandardScaler`. Benchmark 5 phương án (no-cap / floor-only / cap 1h / cap percentile-99 riêng
  từng cột / log1p) trên đúng train/test split — **cap ở percentile-99 của từng cột thắng**:
  accuracy 57.05%→57.34%, precision 54.95%→55.17%, recall giữ nguyên 80.02% (không mất TP nào),
  14 false-positive ít hơn. `log1p` làm tệ hơn — không dùng. Giá trị cap cố định:
  `ONBOARDING_DURATION_CAP_SEC=234.0`, `TIME_ON_PERMISSION_CAP_SEC=101.5`
  (`features/feature_engineering.py:cap_outlier_seconds()`). `time_on_permission_sec=-1.0` là
  **cờ chủ ý** ("chưa từng thấy bước permission"), không phải nhiễu — được giữ nguyên, không cap.
  Áp dụng **giống nhau** ở cả 2 nơi để tránh train/serve skew: lúc build dataset
  (`training/build_d0_dismiss_dataset.py`) và lúc serving live
  (`api/main.py` gọi `dismiss_model.apply_outlier_caps()` MỘT LẦN trước khi gọi cả `predict()` và
  `log_decision()` — đảm bảo giá trị được log lại để học delayed-label sau này khớp với giá trị
  đã được dùng để tính score).

### 5.2. `will_pay_7d` — purchase-intent FILTER model (`models/river_d0_dismiss_willpay.pkl`)

- **KHÔNG phải quyết định độc lập** — chỉ dùng để **loại trừ** khỏi nhóm nhận nút tắt những
  user có dấu hiệu mua thật, ngay cả khi `is_lost` nói "candidate". Lý do: `is_lost` một mình
  không phân biệt được "sẽ rời bỏ vì không định mua" (cho vào app free = không mất gì) với
  "sẽ rời bỏ nhưng thực ra định mua nếu bị ép thêm" (hiện nút ở đây = mất 1 sale thật).
- **Threshold hiện tại: percentile đuôi phân phối** — loại top **15%** user có `will_pay_score`
  cao nhất (`--filter-exclude-pct`, threshold **0.3772**, hàm `percentile_filter_threshold()`).
- **2026-09-07: sửa label — bỏ hẳn `total_sub_verifyOK_notrial1stpurchased` khỏi `PURCHASE_EVENTS`**
  (trước đó `will_pay_7d` tính = `total_sub_verifyOK_notrial1stpurchased OR purchase`, giờ chỉ
  còn `purchase`). Lý do: dò tay 24 user thật có `will_pay_7d=1`, phát hiện nhiều ca event này
  bắn ra chỉ vài ngày sau `rc_trial_start` — tên field gây hiểu lầm (không thực sự nghĩa là
  "không trial" như tên gọi), không đáng tin. Áp dụng cho CẢ pipeline LightGBM
  (`features/build_training_dataset.py`) vì dùng chung `features/labeling.py`. Kết quả đo được:
  base rate 0.77%→0.48% (251 user), **test AUC 0.6427→0.7417** — cải thiện lớn, xác nhận event
  cũ đúng là nhiễu.
- **2026-09-07 (cùng ngày, mục riêng): đã thử đổi threshold sang target_recall=90%** (0.1727,
  loại 77.9% candidate) sau khi tính giá trị kinh tế qua join theo từng user (`user_pseudo_id` →
  `device.vendor_id` → AppsFlyer `idfv`): 1 user mua thật (90 ngày) ~$53.54 vs 1 user free
  ~$0.0052 — tỷ lệ ~10,300 lần. Verify thật trên 327 user (82.5% đúng, từ ~58-59%). Sau đó
  **đã hoàn tác về lại percentile-15%** theo yêu cầu cùng ngày — code cho target_recall vẫn còn
  (`THRESHOLD_METHOD`/`DEFAULT_TARGET_RECALL`), không phải mặc định đang chạy.
- **Yếu đứng một mình**: base rate 0.48% (đã giảm sau khi sửa label), test-tail PR-AUC ~0.0141 —
  KHÔNG đủ tin cậy để làm quyết định chính, nhưng ROC-AUC 0.74 đủ tốt để phân biệt phần đuôi
  có ý nghĩa. Verify out-of-time thật trên 3,272 user mới (cài 10-20/8, ngoài tập train): AUC
  0.6930, recall 37.5% (9/24 user mua thật bắt đúng) tại threshold cũ 0.3662 — nhất quán với số
  đo lúc train, xác nhận model tổng quát hoá tốt, không overfit.
- **Combined rule** (`api/dismiss_model.py:predict()`):
  ```python
  show_dismiss_button = is_lost_candidate AND NOT (will_pay_score >= filter_threshold)
  ```
  Nếu file `models/river_d0_dismiss_willpay.pkl` chưa tồn tại → tự động fallback về hành vi
  chỉ dùng `is_lost` (không suppress), không crash.

### 5.3. `purchase_real_7d` — model THỨ 3, ĐỘC LẬP (`models/river_d0_purchase_real.pkl`, 2026-09-05)

- **KHÔNG gắn vào quyết định nút dismiss** — chỉ để dự báo/quan sát riêng ai thực sự MUA
  (không tính trial), theo yêu cầu độc lập của user.
- **Label khác `will_pay_7d`**: chỉ dùng event `purchase` thô, loại bỏ hoàn toàn
  `total_sub_verifyOK_notrial1stpurchased` (tên gây hiểu lầm — event này bắn cho CẢ trial lẫn
  không-trial, xem comment `PURCHASE_EVENTS` trong `configs/settings.py`) và `rc_trial_start`.
  Định nghĩa tại `features/labeling.py:label_purchase_real()`.
- **Window = 7 ngày** (`PURCHASE_REAL_WINDOW`) — đã sweep thật 3/5/7/10/14/21 ngày: 3-5 ngày quá
  ít positive để train (base rate ~0.02%); 7-21 ngày đều train được (test AUC 0.69-0.77) nhưng
  test-tail chỉ có 18-22 positive ở mọi window → chênh lệch AUC giữa các window phần lớn là
  nhiễu thống kê, không đủ để chọn "window tốt nhất" một cách tin cậy — giữ 7 ngày cho nhất
  quán với `will_pay_7d`/`PURCHASE_WINDOW`.
- **Feature set MỞ RỘNG so với 2 model kia** (`D0_PURCHASE_REAL_NUMERIC_COLS`,
  2026-09-05): vì model này không gate quyết định sống nào, có thể dùng dữ liệu SAU thời điểm
  `ob_done` — thêm 7 feature "hành vi dùng app ngày 1-3 sau install" (`n_sessions_d3`,
  `n_screen_views_d3`, `n_user_engagement_events_d3`, `total_engagement_ms_d3`,
  `n_app_opens_d3`, `n_ad_impressions_d3`, `n_app_exit_d3`) — CHỈ tín hiệu engagement thuần,
  cố tình loại bỏ mọi event thuộc funnel mua/IAP/nút subscribe (để tránh feature tự lộ đáp án).
  Verify thật: thêm nhóm feature này nâng test AUC từ 0.76 → **0.86** (PR-AUC 0.014→0.036) —
  cải thiện LỚN nhất trong toàn bộ session, feature mạnh nhất là `total_engagement_ms_d3`
  (AUC riêng lẻ 0.70). `is_lost`/`will_pay_7d` KHÔNG dùng được nhóm feature này vì quyết định
  của 2 model đó phải chốt ngay lúc `ob_done`, trước khi dữ liệu ngày 1-3 tồn tại.
- **Kết quả thật hiện tại** (cohort 120 ngày, 52,811 rows): base rate 0.48%, test-tail
  ROC-AUC **0.8608**, PR-AUC **0.0361**. Threshold percentile-tail (loại top 15%) = 0.3313.
- Cùng pipeline (`LogisticRegression` + `RandomUnderSampler` vì base rate thấp) như 2 model
  kia — train qua `training/train_d0_dismiss_river_model.py --label purchase_real_7d`. Không
  có task DAG học delayed-label riêng cho model này (chưa cần vì không phục vụ quyết định sống).

---

## 6. Airflow DAG — `ios_weather10_purchase_daily`

File: `dag_ios_weather10_purchase_daily.py`. Schedule: `0 12 * * *` (12:00 UTC / 19:00 VN).
`start_date=2026-08-04`, `catchup=False`, `max_active_runs=1`.

4 task, chạy tuần tự trừ `learn_dismiss_button_model` (độc lập):
1. `build_feature_mart` — build feature mart cho pipeline LightGBM
2. `predict_all` — chạy model LightGBM, ghi bảng dự đoán
3. `learn_dismiss_button_model` — **task của hệ thống D0 Dismiss-Button**, chạy 2 pass độc lập
  (is_lost + will_pay_7d filter, xem mục 2 và 5.2)
4. `reload_paywall_api_cache` — gọi `/v1/cache/reload` cho paywall chính

**Trạng thái (2026-09-04)**: DAG đã **unpaused**, chạy khỏe mạnh. Trước đó DAG
này bị pause từ đầu, chưa từng tự động chạy 1 lần nào — xem mục 9 (sự cố & khắc phục).

### Yêu cầu môi trường Airflow — QUAN TRỌNG

Container `airflow_airflow-worker_1` và `airflow_airflow-scheduler_1` (Docker,
`docker-compose.yaml` tại `/home/toh/airflow/`) cần có package `river` để task
`learn_dismiss_button_model` chạy được (unpickle model River). Đã thêm vào
`_PIP_ADDITIONAL_REQUIREMENTS` trong docker-compose.yaml (áp dụng khi container
được **tạo mới**, không tự áp dụng cho container đang chạy).

⚠️ **Cảnh báo khi cài package mới vào các container này**: `pip install river`
từng vô tình kéo `numpy` lên 2.x, làm hỏng `pyarrow`/`shapely` (2 package DAG
khác đang dùng). Nếu cần cài thêm gì vào các container Airflow này, LUÔN kiểm
tra lại `numpy`/`scipy`/`pandas` version và test import `pyarrow`, `shapely`
sau khi cài — pin lại `numpy<2`, `scipy==1.17.1` nếu bị đẩy lên phiên bản mới.

---

## 7. Cài đặt từ đầu (fresh setup)

### 7.1. Python environment
```bash
cd /home/toh/airflow/dags/ios_weather10_purchase
python3 -m venv /home/toh/venv          # nếu chưa có
source /home/toh/venv/bin/activate
pip install -r requirements.txt          # gồm river>=0.21,<0.23, fastapi, uvicorn
```

### 7.2. ClickHouse — tạo bảng
```bash
clickhouse-client --host <CH_HOST> --user <CH_USER> --password <CH_PASSWORD> \
  --queries-file sql/ddl/create_tables.sql
```
Nếu bảng `ios_weather10_dismiss_button_decisions_log` đã tồn tại nhưng thiếu cột (do
feature list đổi qua nhiều lần), dùng `ALTER TABLE ... ADD COLUMN IF NOT EXISTS ...`
— xem lịch sử ALTER trong mục 9, hoặc so khớp `DESCRIBE TABLE` với DDL trong file này.

### 7.3. Cấu hình
Thông tin kết nối ClickHouse đọc từ biến môi trường `CH_HOST`, `CH_USER`, `CH_PASSWORD` (xem `.env.example`); không ghi mật khẩu vào code. Các hằng số khác (`MODEL_FILE_DISMISS_D0`, ...) sửa trong `configs/settings.py`.
Set biến môi trường `PAYWALL_API_KEY` (không hardcode "test-key" cho production thật).

### 7.4. Airflow
Copy toàn bộ thư mục `purchase_prediction/` + `dag_ios_weather10_purchase_daily.py`
vào `/opt/airflow/dags/` (mount tương ứng `/home/toh/airflow/dags/` trên host).
Thêm `river` vào `_PIP_ADDITIONAL_REQUIREMENTS` trong `docker-compose.yaml`,
`docker-compose up -d` (hoặc cài trực tiếp `pip install river` vào container
đang chạy nếu `docker-compose up -d` gặp lỗi tương thích — xem mục 9).
`airflow dags unpause ios_weather10_purchase_daily`.

---

## 8. Cách chạy (vận hành thường ngày)

### Build dataset + train model (chạy tay, không tự động)
```bash
cd /home/toh/airflow/dags/ios_weather10_purchase
python3 training/build_d0_dismiss_dataset.py --days 90 --buffer-days 21 --output parquet
python3 training/train_d0_dismiss_river_model.py --label is_lost
python3 training/train_d0_dismiss_river_model.py --label will_pay_7d --filter-exclude-pct 15
# 2 artifact riêng — models/river_d0_dismiss.pkl (primary) và
# models/river_d0_dismiss_willpay.pkl (filter) — CHƯA tác động API đang chạy
```
⚠️ Không quên `--buffer-days 21` — mặc định là 91 (dành cho is_lost hội tụ), nhưng kéo cohort
quá xa mốc 2026-07-17 (khi `af_attribution_received` mới có dữ liệu), làm hỏng chất lượng
`acq_media_source`/attribution. 21 ngày là điểm cân bằng đã verify (label is_lost mất ~2-4%
độ chính xác nhưng đổi lại attribution coverage tốt hơn nhiều).

### Deploy model mới vào API đang chạy (không cần restart nếu không đổi contract)
```bash
curl -X POST -H "X-Api-Key: <key>" http://<host>:8000/v1/dismiss-model/reload
```

### Khởi động API lần đầu / restart (khi đổi code contract — feature list, param mới)
```bash
cd /home/toh/airflow/dags/ios_weather10_purchase
PAYWALL_API_KEY=<key> setsid nohup /home/toh/venv/bin/python3 /home/toh/venv/bin/uvicorn \
  api.main:app --host 0.0.0.0 --port 8000 --log-level warning \
  </dev/null >> /tmp/paywall_api.log 2>&1 & disown
```
⚠️ Restart process sẽ **xoá cache RAM của paywall chính** (`_cache` trong `main.py`,
không liên quan D0 model) — sau restart PHẢI gọi lại:
```bash
curl -X POST -H "X-Api-Key: <key>" "http://<host>:8000/v1/cache/reload?date=<ngày_gần_nhất_có_data>"
```

### Public URL để test từ ngoài LAN (Cloudflare Quick Tunnel — TẠM, không production)
```bash
cloudflared tunnel --protocol http2 --url http://localhost:8000
# URL ngẫu nhiên, đổi mỗi lần restart — không dùng cho app thật
```

---

## 9. Sự cố đã gặp & cách khắc phục (đọc trước khi lặp lại thao tác tương tự)

1. **Bug `_device_generation()`**: regex kỳ vọng `"iPhone 12"` nhưng dữ liệu thật là
   `"iPhone12,1"` (không dấu cách) — khiến `device_generation`/`is_pro_model`/`is_high_end_device`
   luôn = 0. Đã fix bằng regex đúng + bảng tra `_PRO_MODEL_IDENTIFIERS`.
2. **ClickHouse LEFT JOIN không trả NULL thật** — hàng không khớp được điền giá trị default
   của kiểu dữ liệu (vd `1970-01-01` cho Date), KHÔNG phải NULL. Luôn gate theo 1 cột đã
   `coalesce` (vd `n_button_clicks > 0`), không dùng `IS NOT NULL` trên cột join trực tiếp.
3. **Quên đồng bộ DDL khi đổi feature list** → insert log fail âm thầm nhiều giờ (API vẫn
   trả 200 OK bình thường, chỉ mất dòng log). Từ sau: LUÔN `ALTER TABLE ADD COLUMN` bảng
   `dismiss_button_decisions_log` TRƯỚC khi deploy code dùng feature mới.
4. **Process restart qua SSH im lặng fail**: dùng `nohup ... &` thường không detach đúng
   qua SSH — PHẢI dùng `setsid nohup ... </dev/null >> log 2>&1 & disown`.
5. **DAG bị pause từ đầu, chưa từng chạy** — unpause phát hiện thêm: container Airflow thiếu
   `river` → cài vào SAI cách làm hỏng `pyarrow`/`shapely` do numpy bị kéo lên 2.x → phải hạ
   lại `numpy<2`, `scipy==1.17.1`. Xem mục 6 để tránh lặp lại.
6. **RandomUnderSampler** (thiết kế ban đầu cho `will_pay_7d` mất cân bằng 0.7%) **làm hại**
   AUC khi dùng cho `is_lost` (đã cân bằng tự nhiên ~50%) — đã sửa `build_model()` tự quyết
   theo base rate thực tế.
7. **`POST /v1/dismiss-model/reload` chỉ nạp lại artifact model (`.pkl`), KHÔNG nạp lại code
   Python** — sau khi deploy thay đổi trong `api/main.py`/`api/dismiss_model.py` (vd thêm
   `apply_outlier_caps()` 2026-09-04), gọi `/reload` xong vẫn chạy code CŨ vì uvicorn không
   dùng `--reload`. Verify thật: smoke test sau khi chỉ gọi `/reload` cho thấy log vẫn lưu giá
   trị thô (999999) chứ không phải giá trị đã cap — phải **kill + relaunch tiến trình uvicorn**
   (xem lệnh `setsid nohup ...` mục 8) để code mới có hiệu lực, rồi mới verify lại đúng.
   Bài học: mọi lần sửa code trong `api/` (khác với chỉ retrain model) PHẢI restart process,
   `/reload` không đủ.

---

## 10. Còn thiếu để gắn vào app thật & publish (checklist cuối, 2026-09-04)

Sắp theo thứ tự nên làm trước — mỗi mục là 1 việc thật, chưa làm, cần quyết định
trước khi user thật chạm vào tính năng này.

### 10.1. Bắt buộc trước khi CÓ THỂ chạy được (blocker)

- [ ] **App Swift thật tính 14 feature + gọi API + hiện nút** — đây là việc lớn nhất còn
  thiếu. `PaywallDecisionService.swift` trong repo này chỉ là networking layer (gọi API,
  parse response), CHƯA tích hợp vào luồng onboarding thật của app, và 14 giá trị feature
  (xem mục 4) chưa có chỗ nào trong app thật tự tính. Cần dev app: (a) thêm biến/counter cục
  bộ để tính các giá trị tích luỹ (`onboarding_duration_sec`, `n_user_engagement_events`,
  `total_engagement_ms`, `time_on_permission_sec`, `has_clicked_any_button`,
  `last_clicked_button`), (b) gọi `fetchDismissButtonDecision` đúng lúc `ob_done`, (c) thêm
  UI nút tắt vào màn paywall D0 (mặc định ẩn, chỉ hiện nếu response về kịp timeout).
- [ ] **Đồng bộ 2 bảng tra cứu app-side với server**: `_PRO_MODEL_IDENTIFIERS` (mã thiết bị
  Pro/Max) và `market_tier`/`_HIGH_PURCHASE_MARKETS` — app tính SAI 2 bảng này = train/serve
  skew âm thầm, model nhận input sai mà không ai biết. Đề xuất: xuất 2 bảng này ra JSON,
  đưa thẳng cho dev app copy — tránh gõ tay lệch.
- [ ] **Domain thật + named Cloudflare Tunnel** — hiện dùng Quick Tunnel (`cloudflared tunnel
  --url`), URL ngẫu nhiên đổi mỗi lần restart, không có uptime guarantee — KHÔNG dùng được
  cho app thật. Cần: mua/dùng domain có sẵn → thêm vào Cloudflare → `cloudflared tunnel route
  dns my-server <domain>` (named tunnel "my-server" đã có sẵn credentials trên server, chỉ
  chưa gắn domain).

### 10.2. Nên làm trước khi có traffic thật đáng kể

- [ ] **A/B holdout gating thật** — hiện `experiment_group` trong response chỉ là NHÃN LOG,
  KHÔNG chặn quyết định cho nhóm holdout (10%). Nghĩa là: **không thể đo lift thật** bằng
  cách so sánh model vs holdout, vì cả 2 nhóm đang nhận cùng 1 xử lý. Cần sửa
  `dismiss_button_decision()` trong `api/main.py`: nếu `experiment_group=="holdout"` →
  ép `show_dismiss_button=False` bất kể model nói gì (mô phỏng đúng hành vi cũ, paywall
  cứng, làm baseline so sánh).
- [ ] **API key thật** — hiện hardcode `"test-key"` ở nhiều nơi (`PAYWALL_API_KEY` env var,
  DAG file). Đổi thành chuỗi ngẫu nhiên đủ dài, set qua biến môi trường, không commit git.
- [ ] **systemd service** cho `uvicorn` + `cloudflared` — hiện chạy tay qua `nohup`, không tự
  khởi động lại khi crash/reboot server. Mẫu unit file có sẵn ở mục 8 phần lịch sử hội thoại
  (chưa viết vào file — cần tạo `/etc/systemd/system/dismiss-api.service` khi làm).

### 10.3. Nên có nhưng không chặn go-live

- [ ] Rate limiting (Cloudflare WAF rules — cần named tunnel/domain trước mới cấu hình được)
- [ ] Monitoring/alert khi API chết (cron `curl /v1/health` mỗi 5 phút + webhook cảnh báo)
- [ ] Theo dõi model `will_pay_7d` filter riêng — đây là model MỚI (2026-09-04), độ chính xác
  còn yếu (precision 1.23%, xem mục 5.2) — nên review lại sau khi có dữ liệu production thật
  vài tuần, không chỉ dựa vào backfill lịch sử.

### Không phải blocker, chỉ là quan sát

Model hiện tại (`is_lost` AUC≈0.62, `will_pay_7d` AUC≈0.64) là tín hiệu **yếu-vừa** — xem mục
5 và phần đánh giá confusion-matrix trong lịch sử hội thoại. KHÔNG kỳ vọng model "biết trước"
chính xác ai sẽ rời bỏ — chỉ nên coi là 1 tín hiệu bổ sung nhẹ, đã cải thiện đáng kể so với
baseline (57% vs 50% accuracy) nhưng còn xa mức tin cậy cao. Set kỳ vọng đúng với stakeholder
trước khi go-live.

---

## 11. Testing

Postman collection: `postman/dismiss_button_decision.postman_collection.json`.
Import vào Postman, sửa biến `baseUrl`/`apiKey` trong tab Variables. Có sẵn ví dụ dùng header
`CF-IPCountry` để test `sub_continent`/`market_tier` theo từng quốc gia cụ thể.
