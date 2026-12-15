# Yêu cầu: dự báo dismiss-button ngay trên app (không qua server)

## Bối cảnh — vì sao cần việc này

Hiện tại app chỉ có 1 nhiệm vụ liên quan tới tracking: khi 1 sự kiện xảy ra (mở màn hình, bấm nút...) thì gọi hàm log của Firebase SDK, gửi lên server, xong — **không lưu, không tính toán gì thêm trên máy**.

Việc mới cần làm: khi user vào màn hình subs (paywall) và ở lại đúng **10 giây**, app phải **tự tính toán** (không gọi server) xem có nên hiện thêm 1 nút "đóng paywall" (dismiss button) hay không, dựa trên 1 công thức đã học sẵn.

Vì phải tính ngay trên máy, cần thêm 1 bước hoàn toàn mới: **trong lúc user đang ở các màn hình (từ lúc mở app tới lúc vào màn subs), app phải tự ghi nhớ 1 số thông tin vào bộ nhớ tạm (không cần gửi server, không cần lưu ổ đĩa)**, để tới đúng giây thứ 10, có đủ dữ liệu tính công thức.

---

## Việc cần làm — 3 phần

### Phần 1: Ghi nhớ thông tin trong lúc user dùng app (mới, chưa có)

Cần 1 object lưu trạng thái tạm thời (tồn tại trong bộ nhớ, mất khi tắt app, không cần persist), gọi là `PredictionSessionState`, chứa các trường sau. Với MỖI trường, cột "Lấy từ đâu" chỉ ra sự kiện nào **đã có sẵn log Firebase** — nghĩa là ngay tại chỗ code đang gọi `log()`, chỉ cần thêm 1-2 dòng ghi vào `PredictionSessionState`, không cần code mới để bắt sự kiện.

**Nhóm A — tính 1 lần lúc onboarding xong (giữ nguyên suốt phiên dùng app):**

| Trường | Kiểu | Lấy từ đâu (đã có log) |
|---|---|---|
| `onboardingDurationSec` | Double | Thời điểm hoàn tất onboarding − thời điểm mở app lần đầu |
| `nUserEngagementEvents` | Int | Đếm số lần app đã log sự kiện "user_engagement" trong lúc onboarding |
| `totalEngagementMs` | Double | Cộng dồn thời gian engagement (app đã tính khi log "user_engagement") trong lúc onboarding |
| `timeOnPermissionSec` | Double | Thời điểm hoàn tất onboarding − thời điểm màn hình xin quyền (permission) xuất hiện |
| `iosMajorVersion` | Int | `UIDevice.current.systemVersion`, lấy số trước dấu chấm đầu |
| `deviceGeneration` | Int | Tra bảng từ `utsname().machine` (model máy) |
| `isProModel` | Bool | Model máy có nằm trong danh sách "Pro" không |
| `isHighEndDevice` | Bool | `deviceGeneration >= 14` |
| `hasClickedAnyButton` | Bool | Có bấm bất kỳ nút nào trong lúc onboarding không (app đã log `click_btn_ev`) |
| `attStatus` | String | Kết quả `ATTrackingManager` (authorized/denied/restricted/notDetermined) |
| `acqMediaSource` | String | Callback conversion-data của AppsFlyer SDK |
| `subContinent` | String | Server trả về lúc resolve geo (đã có sẵn cơ chế) |
| `marketTier` | String | Tra bảng theo country (đã có bảng `_market_tier_from_country` phía server, cần copy sang Swift) |
| `permissionStatus` | String | Kết quả cấp quyền location/notification (`noti_location`/`location`/`noti`/`none`) |
| `language` | String | `Locale.current.identifier` |
| `lastClickedButton` | String | Tên nút cuối cùng được bấm trong lúc onboarding (mặc định `"none"`) |

**Nhóm B — reset về 0/rỗng mỗi khi user MỞ màn hình subs (không giữ qua lần mở khác):**

| Trường | Kiểu | Cập nhật khi nào |
|---|---|---|
| `subsEntryTimestamp` | Date | Ghi lại **ngay lúc** màn subs xuất hiện |
| `nSubsBtnClicksSoFar` | Int | +1 mỗi khi user bấm 1 trong 5 nút: buy_weekly, buy_weekly_trial, buy_yearly, buy_yearly_trial, restore |
| `lastSubsBtnClicked` | String | Cập nhật thành tên nút mỗi khi bấm (mặc định `"none"`) |
| `timeToFirstSubsClickSec` | Double | Ghi 1 LẦN DUY NHẤT khi bấm nút ĐẦU TIÊN trên màn subs (mặc định `-1` nếu chưa bấm) |
| `secSinceLastSubsClick` | Double | = thời điểm hiện tại − thời điểm bấm nút gần nhất (mặc định `-1` nếu chưa bấm) |
| `nClicksBuyWeekly` / `nClicksBuyWeeklyTrial` / `nClicksBuyYearly` / `nClicksBuyYearlyTrial` / `nClicksRestore` | Int | +1 riêng cho từng loại nút tương ứng |

### Phần 2: Trigger tính điểm đúng lúc 10 giây

Ngay khi màn subs xuất hiện (lúc `subsEntryTimestamp` được ghi), đặt 1 `Timer` (hoặc `DispatchQueue.asyncAfter`) chạy sau đúng 10 giây:

```swift
DispatchQueue.main.asyncAfter(deadline: .now() + 10) { [weak self] in
    guard let self, self.isStillOnSubsScreen else { return }  // user đã rời màn hình thì bỏ qua
    let decision = self.evaluateDismissDecision()
    if decision.showDismissButton {
        self.showDismissButton()
    }
}
```

Nếu user rời màn subs TRƯỚC khi timer chạy đủ 10 giây → hủy timer, không tính gì cả (đúng thiết kế đã chốt: user rời sớm không được đánh giá).

### Phần 3: Công thức tính điểm (đã có sẵn, chỉ cần implement đúng)

Model là công thức tuyến tính + sigmoid (không cần thư viện ML nào), cần 2 file JSON export sẵn từ server (`is_lost` và `will_pay_7d`, mỗi file gồm `intercept`, `weights`, `numeric_means`, `numeric_vars`, `threshold`). Công thức tính 1 model:

```swift
func predictScore(x: [String: Any], model: ExportedModel) -> Double {
    var z = model.intercept
    for col in model.numericCols {
        let raw = x[col] as! Double
        let scaled = (raw - (model.numericMeans[col] ?? 0)) / sqrt(model.numericVars[col] ?? 1)
        z += (model.weights[col] ?? 0) * scaled
    }
    for col in model.categoricalCols {
        let value = "\(x[col]!)"
        z += model.weights["\(col)_\(value)"] ?? 0
    }
    return 1 / (1 + exp(-z))
}
```

Quyết định cuối cùng:
```swift
let scoreLost = predictScore(x: features, model: isLostModel)
let scorePay  = predictScore(x: features, model: willPayModel)
let showDismissButton = (scoreLost >= isLostModel.threshold) && (scorePay < willPayModel.filterThreshold)
```

Trong đó `features` là dict gộp từ `PredictionSessionState` (cả nhóm A và B), cộng thêm `elapsedSec = 10` (cố định, đúng thiết kế) và `nSubsBtnClicksSoFar` v.v. tại đúng thời điểm timer chạy.

---

## Việc CẦN làm ở phía server/ML (không phải app) trước khi giao việc trên

Hiện file export JSON (`is_lost`/`will_pay_7d`) **chưa được tạo** — cần 1 script Python chạy 1 lần, xuất `intercept`/`weights`/`numeric_means`/`numeric_vars`/`threshold` từ 2 file `.pkl` đã train (`models/river_subs_dismiss_islost.pkl`, `models/river_subs_dismiss_willpay.pkl`) ra 2 file JSON, rồi bàn giao 2 file này + tài liệu này cho developer app. Mình có thể viết script export này ngay nếu cần.
