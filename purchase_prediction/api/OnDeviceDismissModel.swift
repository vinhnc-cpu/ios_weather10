// OnDeviceDismissModel.swift
// Chạy model D0 dismiss-button (is_lost / will_pay_7d) TRỰC TIẾP trên máy,
// không cần gọi API — thay cho PaywallDecisionService.fetchDismissButtonDecision
// (network-based, xem file đó để so sánh 2 cách tiếp cận).
//
// Công thức đã verify KHỚP 100% (diff=0.0 trên 20 sample thật) với
// river.linear_model.LogisticRegression.predict_proba_one() phía server
// (River 0.22.0, xem training/export_d0_dismiss_model_ios.py):
//     z = intercept
//       + Σ weights[feat] * (raw[feat] - scaler_means[feat]) / sqrt(scaler_vars[feat])   (numeric)
//       + Σ weights["{col}_{value}"]                                                      (categorical, 0 nếu chưa từng gặp)
//     score = sigmoid(z)
//
// QUAN TRỌNG — thay đổi thời điểm quyết định:
// Model gốc (16 feature tĩnh) quyết định NGAY tại ob_done, TRƯỚC khi paywall
// hiện lần đầu. Sau khi bổ sung n_subs_btn_clicks_10s/time_to_first_subs_click_10s_sec/
// sec_since_last_subs_click_10s (2026-09-16), model CẦN dữ liệu 10 GIÂY SAU
// KHI user đã vào màn 'subs' — nghĩa là quyết định giờ chỉ có thể đưa ra ở
// mốc t=10s sau khi paywall đã hiện, KHÔNG còn ở ob_done nữa. Paywall vẫn
// phải render ngay ở trạng thái an toàn mặc định (không nút), nút dismiss
// chỉ được thêm vào SAU mốc 10s nếu model quyết định show.
//
// CẢNH BÁO — market_tier/sub_continent: 2 feature này server tính từ
// Cloudflare CF-IPCountry (geo-IP thật), KHÔNG phải Locale.current.region
// (chỉ là cài đặt máy/carrier, có thể lệch hoàn toàn IP thật — xem
// PaywallDecisionService.swift dòng comment cũ). Chạy on-device KHÔNG có
// nguồn geo-IP tương đương đáng tin cậy — dùng Locale.current.region ở đây
// là XẤP XỈ, độ chính xác sẽ THẤP HƠN bản server. Nếu cần độ chính xác geo
// như cũ, cân nhắc gọi 1 API rất nhẹ chỉ để lấy market_tier/sub_continent
// (không phải toàn bộ quyết định), cache lại, rồi chấm điểm on-device với
// giá trị đó.

import Foundation

// MARK: - Model spec (khớp field-for-field với export_d0_dismiss_model_ios.py)

struct DismissModelSpec: Decodable {
    let modelVersion: String?
    let label: String
    let role: String?
    let numericCols: [String]
    let categoricalCols: [String]
    let intercept: Double
    let weights: [String: Double]
    let scalerMeans: [String: Double]
    let scalerVars: [String: Double]
    let threshold: Double?
    let filterThreshold: Double?

    enum CodingKeys: String, CodingKey {
        case modelVersion = "model_version"
        case label, role
        case numericCols = "numeric_cols"
        case categoricalCols = "categorical_cols"
        case intercept, weights
        case scalerMeans = "scaler_means"
        case scalerVars = "scaler_vars"
        case threshold
        case filterThreshold = "filter_threshold"
    }

    /// score = sigmoid(intercept + Σ numeric*weight + Σ one-hot weight).
    /// `features`: 1 giá trị Double cho mỗi numericCols, 1 giá trị String
    /// cho mỗi categoricalCols — thiếu key nào coi như 0.0 / "" (an toàn,
    /// không crash, khớp hành vi safe_div/weights.get(...) phía River).
    func score(numeric: [String: Double], categorical: [String: String]) -> Double {
        var z = intercept
        for feat in numericCols {
            let raw = numeric[feat] ?? 0.0
            let mean = scalerMeans[feat] ?? 0.0
            let variance = scalerVars[feat] ?? 0.0
            let std = variance.squareRoot()
            let scaled = std != 0 ? (raw - mean) / std : 0.0
            z += (weights[feat] ?? 0.0) * scaled
        }
        for col in categoricalCols {
            let value = categorical[col] ?? ""
            z += weights["\(col)_\(value)"] ?? 0.0
        }
        return 1.0 / (1.0 + exp(-z))
    }
}

// MARK: - Loading bundled spec JSON

enum DismissModelLoader {
    /// `resourceName` không có phần mở rộng, ví dụ "river_d0_dismiss_ios"
    /// — thêm 2 file .json (từ models/river_d0_dismiss_ios.json và
    /// models/river_d0_dismiss_willpay_ios.json) vào app bundle.
    static func load(resourceName: String) -> DismissModelSpec? {
        guard let url = Bundle.main.url(forResource: resourceName, withExtension: "json"),
              let data = try? Data(contentsOf: url)
        else { return nil }
        return try? JSONDecoder().decode(DismissModelSpec.self, from: data)
    }
}

// MARK: - Theo dõi click nút trong 10s đầu ở màn subs (feature mới)

/// Gọi `enteredSubsScreen()` đúng lúc màn 'subs' hiện lần đầu, gọi
/// `buttonClicked(_:)` mỗi khi user bấm 1 trong 5 nút subs, rồi đọc
/// `featuresAt10s()` khi timer 10 giây kết thúc — sentinel -1.0 khi
/// chưa từng có click, khớp NO_CLICK_SENTINEL phía Python
/// (build_d0_dismiss_dataset.py / SUBS_CLICK_10S_SENTINEL).
///
/// 2026-09-16: thử đếm RIÊNG từng nút rồi REVERT lại tổng gộp trong ngày —
/// đo thực tế trên tập test (2,564 user, 1,500 true is_lost=1) cho kết quả
/// gần như giống hệt (1,025/1,500=68.3% tổng gộp vs 1,019/1,500=67.9% riêng
/// từng nút — lệch 6 user, trong khoảng nhiễu), và 2 trong 5 nút (mua năm)
/// quá hiếm (<0.15% user bấm trong 10s đầu) để tách riêng có ý nghĩa. Giữ
/// bản đơn giản hơn: 1 tổng gộp.
final class SubsFirst10sClickTracker {
    static let subsButtonNames = [
        "subs_btn_buy_weekly", "subs_btn_buy_weekly_trial",
        "subs_btn_buy_yearly", "subs_btn_buy_yearly_trial", "subs_btn_restore",
    ]

    private var entryTime: Date?
    private var clickTimestamps: [Date] = []

    func enteredSubsScreen(at time: Date = Date()) {
        entryTime = time
        clickTimestamps.removeAll()
    }

    /// `buttonName` nên là 1 trong `subsButtonNames` — các nút khác bị bỏ
    /// qua (khớp whitelist phía server, tránh nhiễu từ nút không liên quan).
    func buttonClicked(_ buttonName: String, at time: Date = Date()) {
        guard Self.subsButtonNames.contains(buttonName) else { return }
        guard let entryTime, time.timeIntervalSince(entryTime) <= 10.0 else { return }
        clickTimestamps.append(time)
    }

    /// Gọi ĐÚNG 10.0s sau `enteredSubsScreen` (dùng Timer/DispatchQueue
    /// asyncAfter, không sớm hơn — nếu gọi sớm hơn, "sec_since_last" sẽ
    /// tính sai vì mốc 10s chưa thực sự trôi qua).
    func featuresAt10s() -> (nClicks: Double, timeToFirst: Double, secSinceLast: Double) {
        guard let entryTime, let first = clickTimestamps.first, let last = clickTimestamps.last else {
            return (0.0, -1.0, -1.0)
        }
        let timeToFirst = first.timeIntervalSince(entryTime)
        let secSinceLast = 10.0 - last.timeIntervalSince(entryTime)
        return (Double(clickTimestamps.count), timeToFirst, secSinceLast)
    }
}

// MARK: - Quyết định on-device (thay cho fetchDismissButtonDecision qua mạng)

final class OnDeviceDismissModel {
    static let shared = OnDeviceDismissModel()

    private let isLostSpec: DismissModelSpec?
    private let willPaySpec: DismissModelSpec?

    private init() {
        isLostSpec = DismissModelLoader.load(resourceName: "river_d0_dismiss_ios")
        willPaySpec = DismissModelLoader.load(resourceName: "river_d0_dismiss_willpay_ios")
    }

    /// `numericFeatures`/`categoricalFeatures`: TOÀN BỘ 19 feature (12 numeric
    /// + 7 categorical, xem DismissModelSpec.numericCols/categoricalCols) —
    /// 16 giá trị tĩnh app đã tự tính ở ob_done (giữ nguyên như
    /// fetchDismissButtonDecision cũ, xem comment ở đó) CỘNG 3 giá trị mới
    /// (n_subs_btn_clicks_10s/time_to_first_subs_click_10s_sec/
    /// sec_since_last_subs_click_10s) từ SubsFirst10sClickTracker.featuresAt10s(),
    /// gọi đúng lúc t=10s sau khi vào màn subs — KHÔNG phải ở ob_done nữa.
    ///
    /// Quy tắc quyết định (giống server, xem train_d0_dismiss_river_model.py):
    ///   show = (is_lost_score >= is_lost.threshold)
    ///          AND (will_pay_score < will_pay.filter_threshold)
    /// An toàn khi thiếu spec (model chưa load được) -> false (không hiện nút),
    /// giống DismissButtonDecision.hidden phía network cũ.
    func decide(
        numericFeatures: [String: Double],
        categoricalFeatures: [String: String]
    ) -> (showDismissButton: Bool, isLostScore: Double, willPayScore: Double) {
        guard let isLostSpec, let threshold = isLostSpec.threshold,
              let willPaySpec, let filterThreshold = willPaySpec.filterThreshold
        else {
            return (false, 0.0, 0.0)
        }
        let isLostScore = isLostSpec.score(numeric: numericFeatures, categorical: categoricalFeatures)
        let willPayScore = willPaySpec.score(numeric: numericFeatures, categorical: categoricalFeatures)
        let show = (isLostScore >= threshold) && (willPayScore < filterThreshold)
        return (show, isLostScore, willPayScore)
    }
}
