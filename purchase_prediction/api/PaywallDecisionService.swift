// PaywallDecisionService.swift
// Gọi vào đầu mỗi session để lấy paywall decision từ ML model.
// Cache local 6 giờ → tránh gọi API mỗi session_start.
// Fallback im lặng: nếu API fail → existing rule-based logic vẫn chạy bình thường.
//
// Setup:
//   1. Thêm file này vào project
//   2. Gọi PaywallDecisionService.shared.fetch(userId:) trong SceneDelegate.sceneDidBecomeActive
//   3. Gọi PaywallDecisionService.shared.currentDecision ở các trigger point

import Foundation
import FirebaseAnalytics   // để lấy user_pseudo_id

// MARK: - Model

struct PaywallDecision: Codable {
    let showPaywall: Bool
    let paywallName: String        // "SubOfferPushRepeat", "SubAutoShow", ... hoặc "none"
    let triggerSource: String      // "ml_model"
    let experimentGroup: String    // "model" | "holdout" — dùng để phân tích A/B
    let segment: String            // "virgin" | "lapsed" | "cold"
    let score: Double
    let riskTier: String           // "very_hot" | "hot" | "warm" | "cold"
    let recommendedAction: String
    let topIntentSignal: String
    let daysSinceInstall: Int

    enum CodingKeys: String, CodingKey {
        case showPaywall       = "show_paywall"
        case paywallName       = "paywall_name"
        case triggerSource     = "trigger_source"
        case experimentGroup   = "experiment_group"
        case segment, score
        case riskTier          = "risk_tier"
        case recommendedAction = "recommended_action"
        case topIntentSignal   = "top_intent_signal"
        case daysSinceInstall  = "days_since_install"
    }

    static let noShow = PaywallDecision(
        showPaywall: false, paywallName: "none", triggerSource: "ml_model",
        experimentGroup: "unknown", segment: "cold", score: 0, riskTier: "cold",
        recommendedAction: "", topIntentSignal: "", daysSinceInstall: -1
    )
}

// MARK: - D0 Dismiss-Button Model

/// Live decision (River, online model) for whether to show a dismiss/close
/// button on the D0 onboarding paywall. Called fresh right at ob_done
/// (before the paywall's first show) — NOT the 6h-cached PaywallDecision
/// above; a brand-new install has no prior cached value anyway, and the two
/// decisions answer genuinely different questions at genuinely different
/// moments. See PaywallDecisionService.fetchDismissButtonDecision below.
struct DismissButtonDecision: Codable {
    let showDismissButton: Bool
    let score: Double
    let thresholdUsed: Double
    let modelVersion: String
    let decisionSource: String
    let experimentGroup: String

    enum CodingKeys: String, CodingKey {
        case showDismissButton = "show_dismiss_button"
        case score
        case thresholdUsed    = "threshold_used"
        case modelVersion     = "model_version"
        case decisionSource   = "decision_source"
        case experimentGroup  = "experiment_group"
    }

    /// Safe default on ANY failure (timeout, decode error, network error,
    /// non-200 response). Deliberately NOT "do nothing" like PaywallDecision
    /// .noShow above — the caller needs a concrete boolean either way, and
    /// showDismissButton=false (no escape hatch) is the safe choice: losing a
    /// potential payer costs more than one extra frustrated low-potential user.
    static let hidden = DismissButtonDecision(
        showDismissButton: false, score: 0, thresholdUsed: 0,
        modelVersion: "unknown", decisionSource: "fallback", experimentGroup: "unknown"
    )
}

// MARK: - Service

final class PaywallDecisionService {

    static let shared = PaywallDecisionService()
    private init() {}

    // Đổi thành domain thật khi có SSL
    private let baseURL = "http://14.231.175.208/paywall"
    private let cacheTTL: TimeInterval = 6 * 3600   // 6 giờ

    private let cacheKey     = "ml_paywall_decision"
    private let cacheDateKey = "ml_paywall_decision_date"

    // Decision hiện tại — đọc từ các trigger point
    private(set) var currentDecision: PaywallDecision = .noShow
    private(set) var isFetched = false

    // MARK: - Public

    /// Gọi ở sceneDidBecomeActive. Async, không block UI.
    func fetch(userId: String? = nil) {
        let uid = userId ?? firebaseUserId()
        guard !uid.isEmpty else { return }

        // 1. Dùng cache nếu còn hạn
        if let cached = loadCache(), !isCacheExpired() {
            currentDecision = cached
            isFetched = true
            return
        }

        // 2. Gọi API async
        guard let url = URL(string: "\(baseURL)/v1/paywall-decision?user_id=\(uid)") else { return }
        var request = URLRequest(url: url, timeoutInterval: 3)
        request.httpMethod = "GET"

        URLSession.shared.dataTask(with: request) { [weak self] data, _, error in
            guard let self, let data, error == nil else { return }
            guard let decision = try? JSONDecoder().decode(PaywallDecision.self, from: data) else { return }

            DispatchQueue.main.async {
                self.currentDecision = decision
                self.isFetched = true
                self.saveCache(decision)

                // Log experiment_group vào Firebase Analytics
                // → dùng để phân tích conversion rate model vs holdout sau 30 ngày
                Analytics.logEvent("ml_paywall_assigned", parameters: [
                    "experiment_group": decision.experimentGroup,  // "model" | "holdout"
                    "segment":          decision.segment,
                    "risk_tier":        decision.riskTier,
                    "paywall_name":     decision.paywallName,
                    "score_band":       Self.scoreBand(decision.score),
                ])

                if decision.showPaywall {
                    NotificationCenter.default.post(
                        name: .paywallDecisionReady,
                        object: decision
                    )
                }
            }
        }.resume()
    }

    /// Gọi ngay tại thời điểm ob_done (ngay trước khi hiện D0 paywall lần đầu).
    /// KHÔNG cache — mỗi lần onboarding chỉ có 1 quyết định, dùng dữ liệu tại
    /// đúng thời điểm đó. Không block UI: render paywall ở trạng thái mặc định
    /// an toàn (không có nút tắt) trước, chỉ thêm nút nếu completion trả về
    /// showDismissButton == true trong lúc timeout.
    ///
    /// - Parameter features: 14 giá trị theo đúng D0_DISMISS_FEATURE_COLS
    ///   (features/feature_engineering.py phía server) TRỪ sub_continent và
    ///   market_tier — 2 giá trị này KHÔNG do app gửi nữa (2026-09-04):
    ///   server tự tính từ header CF-IPCountry (Cloudflare edge geo-IP), vì
    ///   đây là field geo-IP-resolved ở phía backend GA4, app không có API
    ///   cục bộ tương đương đáng tin cậy (Locale.current.region là cài đặt
    ///   máy/carrier, KHÔNG phải geo-IP, có thể lệch hoàn toàn với IP thật —
    ///   xem api/geo_from_ip.py). market_tier thay thế is_high_purchase_market
    ///   cũ (binary 21 nước) bằng phân loại 3 tier high/medium/low/unknown
    ///   (115 nước). App chỉ cần tự tính:
    ///   onboarding_duration_sec, n_user_engagement_events,
    ///   total_engagement_ms, time_on_permission_sec, ios_major_version,
    ///   device_generation, is_pro_model, is_high_end_device,
    ///   has_clicked_any_button, att_status, acq_media_source,
    ///   last_clicked_button, permission_status, language (device locale
    ///   thực thụ, vd "vi-vn").
    ///   (attribution_resolved/is_organic/is_western_market/n_button_clicks/
    ///   time_to_first_click_sec/continent/is_english_language đã bỏ trước đó
    ///   — trùng lặp hoàn toàn với các giá trị còn lại, xem
    ///   feature_engineering.py.) Giá trị phải khớp CHÍNH XÁC với cách
    ///   feature_engineering.py tính (xem "Open verification item" trong
    ///   plan) — lệch sẽ gây train/serve skew.
    func fetchDismissButtonDecision(
        userId: String? = nil,
        features: [String: String],
        completion: @escaping (DismissButtonDecision) -> Void
    ) {
        let uid = userId ?? firebaseUserId()
        guard !uid.isEmpty else { completion(.hidden); return }

        var comps = URLComponents(string: "\(baseURL)/v1/dismiss-button-decision")
        comps?.queryItems = [URLQueryItem(name: "user_id", value: uid)]
            + features.map { URLQueryItem(name: $0.key, value: $0.value) }
        guard let url = comps?.url else { completion(.hidden); return }

        // Tăng từ 1.5s lên 3.0s (2026-09-04) — đo thật qua Cloudflare Quick
        // Tunnel (đường app sẽ dùng cho tới khi có domain/named tunnel thật):
        // 10 request lấy 0.55s-2.52s, 3/10 request VƯỢT 1.5s cũ (bị timeout
        // oan dù server xử lý xong bình thường, rơi về .hidden sai). Model
        // inference bản thân chỉ ~0.33ms — toàn bộ độ trễ là network/tunnel,
        // không phải do model chậm. 3.0s (khớp timeout của fetch() ở trên)
        // đủ margin so với mẫu tệ nhất đã đo (2.52s), vẫn không chặn UI vì
        // paywall render ngay, nút chỉ thêm vào nếu completion về kịp.
        var request = URLRequest(url: url, timeoutInterval: 3.0)
        request.httpMethod = "GET"

        URLSession.shared.dataTask(with: request) { data, _, error in
            guard let data, error == nil,
                  let decision = try? JSONDecoder().decode(DismissButtonDecision.self, from: data)
            else {
                DispatchQueue.main.async { completion(.hidden) }
                return
            }
            DispatchQueue.main.async {
                completion(decision)
                NotificationCenter.default.post(name: .dismissButtonDecisionReady, object: decision)
            }
        }.resume()
    }

    /// Xoá cache — gọi sau khi user mua thành công
    func clearCache() {
        UserDefaults.standard.removeObject(forKey: cacheKey)
        UserDefaults.standard.removeObject(forKey: cacheDateKey)
        currentDecision = .noShow
        isFetched = false
    }

    // MARK: - Helpers

    private func firebaseUserId() -> String {
        // Firebase Analytics appInstanceID = user_pseudo_id trong GA4/BigQuery
        Analytics.appInstanceID() ?? ""
    }

    private func loadCache() -> PaywallDecision? {
        guard let data = UserDefaults.standard.data(forKey: cacheKey) else { return nil }
        return try? JSONDecoder().decode(PaywallDecision.self, from: data)
    }

    private func saveCache(_ decision: PaywallDecision) {
        if let data = try? JSONEncoder().encode(decision) {
            UserDefaults.standard.set(data, forKey: cacheKey)
            UserDefaults.standard.set(Date(), forKey: cacheDateKey)
        }
    }

    private func isCacheExpired() -> Bool {
        guard let saved = UserDefaults.standard.object(forKey: cacheDateKey) as? Date else { return true }
        return Date().timeIntervalSince(saved) > cacheTTL
    }

    // Bin score thành band để log analytics (tránh PII dạng số chính xác)
    private static func scoreBand(_ score: Double) -> String {
        switch score {
        case 0..<0.15: return "cold"
        case 0.15..<0.30: return "warm"
        case 0.30..<0.50: return "hot"
        default:          return "very_hot"
        }
    }
}

extension Notification.Name {
    static let paywallDecisionReady = Notification.Name("paywallDecisionReady")
    static let dismissButtonDecisionReady = Notification.Name("dismissButtonDecisionReady")
}
