import AuthenticationServices
import CryptoKit
import Foundation
import Network
import Security
#if os(iOS)
import UIKit
#elseif os(macOS)
import AppKit
#endif

// MARK: - Pure Helpers (Unit-Testable Without UI/Network)

enum GmailOAuthHelper {
    static let readonlyScope = "https://www.googleapis.com/auth/gmail.readonly"
    static let authEndpoint = "https://accounts.google.com/o/oauth2/v2/auth"
    static let tokenEndpoint = "https://oauth2.googleapis.com/token"
    static let revokeEndpoint = "https://oauth2.googleapis.com/revoke"

    struct PKCEPair: Sendable, Equatable {
        let codeVerifier: String
        let codeChallenge: String
    }

    /// Generates an RFC 7636 PKCE verifier (43–128 URL-safe chars) and its S256 challenge.
    static func generatePKCE() -> PKCEPair {
        var bytes = [UInt8](repeating: 0, count: 32)
        _ = SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes)
        let verifier = base64URLEncode(Data(bytes))
        return PKCEPair(codeVerifier: verifier, codeChallenge: s256Challenge(for: verifier))
    }

    static func s256Challenge(for verifier: String) -> String {
        let digest = SHA256.hash(data: Data(verifier.utf8))
        return base64URLEncode(Data(digest))
    }

    static func generateState() -> String {
        var bytes = [UInt8](repeating: 0, count: 16)
        _ = SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes)
        return base64URLEncode(Data(bytes))
    }

    static func base64URLEncode(_ data: Data) -> String {
        data.base64EncodedString()
            .replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
    }

    static func base64URLDecode(_ input: String) -> Data? {
        var s = input
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "-", with: "+")
            .replacingOccurrences(of: "_", with: "/")
        let rem = s.count % 4
        if rem != 0 {
            s += String(repeating: "=", count: 4 - rem)
        }
        return Data(base64Encoded: s, options: [.ignoreUnknownCharacters])
    }

    /// Derives Google's reversed-client-ID custom URL scheme for an iOS OAuth Client ID.
    /// Example: `12345-abc.apps.googleusercontent.com` -> `com.googleusercontent.apps.12345-abc`
    static func reversedClientScheme(for clientId: String) -> String? {
        let trimmed = clientId.trimmingCharacters(in: .whitespacesAndNewlines)
        let suffix = ".apps.googleusercontent.com"
        guard trimmed.hasSuffix(suffix) else { return nil }
        let prefix = String(trimmed.dropLast(suffix.count))
        guard !prefix.isEmpty,
              prefix.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-") }) else {
            return nil
        }
        return "com.googleusercontent.apps.\(prefix)"
    }

    static func iOSRedirectURI(for clientId: String) -> String? {
        guard let scheme = reversedClientScheme(for: clientId) else { return nil }
        return "\(scheme):/oauth2redirect"
    }

    static func buildAuthorizationURL(
        clientId: String,
        redirectURI: String,
        codeChallenge: String,
        state: String,
        scope: String = readonlyScope
    ) -> URL? {
        var comps = URLComponents(string: authEndpoint)
        comps?.queryItems = [
            URLQueryItem(name: "client_id", value: clientId),
            URLQueryItem(name: "redirect_uri", value: redirectURI),
            URLQueryItem(name: "response_type", value: "code"),
            URLQueryItem(name: "scope", value: scope),
            URLQueryItem(name: "code_challenge", value: codeChallenge),
            URLQueryItem(name: "code_challenge_method", value: "S256"),
            URLQueryItem(name: "state", value: state),
            URLQueryItem(name: "access_type", value: "offline"),
            URLQueryItem(name: "prompt", value: "consent"),
        ]
        return comps?.url
    }

    /// Extracts a Gmail hex message/thread ID from links like
    /// `https://mail.google.com/mail/u/0/#inbox/1a2819a16cb330a1`, `#all/...`, or `anemll-gmail://open/<id>`.
    static func extractGmailMessageId(from url: URL) -> String? {
        if url.scheme?.lowercased() == "anemll-gmail" {
            let comps = url.pathComponents.filter { $0 != "/" }
            if let last = comps.last, isLikelyGmailHexId(last) { return last }
            if let host = url.host, isLikelyGmailHexId(host) { return host }
            return nil
        }
        guard let host = url.host?.lowercased(), host == "mail.google.com" else { return nil }
        if let frag = url.fragment, !frag.isEmpty {
            let parts = frag.split(separator: "/").map(String.init)
            if let last = parts.last, isLikelyGmailHexId(last) {
                return last
            }
        }
        if let comps = URLComponents(url: url, resolvingAgainstBaseURL: false),
           let th = comps.queryItems?.first(where: { $0.name == "th" || $0.name == "message_id" })?.value,
           isLikelyGmailHexId(th) {
            return th
        }
        return nil
    }

    private static func isLikelyGmailHexId(_ s: String) -> Bool {
        guard s.count >= 10 && s.count <= 32 else { return false }
        return s.allSatisfy { $0.isASCII && ($0.isHexDigit) }
    }

    static func formURLEncodedBody(_ params: [(String, String)]) -> Data {
        var allowed = CharacterSet.alphanumerics
        allowed.insert(charactersIn: "-._~")
        let encoded = params.map { k, v in
            let ek = k.addingPercentEncoding(withAllowedCharacters: allowed) ?? k
            let ev = v.addingPercentEncoding(withAllowedCharacters: allowed) ?? v
            return "\(ek)=\(ev)"
        }.joined(separator: "&")
        return Data(encoded.utf8)
    }

    /// Parses `code` and validates `state` from the OAuth callback URL.
    static func extractAuthorizationCode(from callbackURL: URL, expectedState: String) throws -> String {
        guard let comps = URLComponents(url: callbackURL, resolvingAgainstBaseURL: false) else {
            throw GmailConnectorError.invalidCallback("Malformed callback URL.")
        }
        let items = comps.queryItems ?? []
        if let err = items.first(where: { $0.name == "error" })?.value, !err.isEmpty {
            let desc = items.first(where: { $0.name == "error_description" })?.value ?? ""
            throw GmailConnectorError.oauthDenied(desc.isEmpty ? err : "\(err): \(desc)")
        }
        let gotState = items.first(where: { $0.name == "state" })?.value ?? ""
        guard gotState == expectedState else {
            throw GmailConnectorError.invalidCallback("OAuth state mismatch (CSRF check failed).")
        }
        guard let code = items.first(where: { $0.name == "code" })?.value, !code.isEmpty else {
            throw GmailConnectorError.invalidCallback("Callback URL did not contain an authorization code.")
        }
        return code
    }
}

// MARK: - Gmail Data Models & MIME Parser

struct GmailTokenBundle: Codable, Sendable, Equatable {
    var accessToken: String
    var refreshToken: String
    var expiresAt: Date
    var email: String
    var clientId: String
    var clientSecret: String
    var scope: String
}

struct GmailProfile: Sendable, Equatable {
    let emailAddress: String
    let messagesTotal: Int
    let threadsTotal: Int
}

struct GmailMessageSummary: Sendable, Equatable {
    let id: String
    let threadId: String
    let from: String
    let to: String
    let subject: String
    let date: String
    let snippet: String
    let labelIds: [String]
    let rfcMessageId: String

    var isUnread: Bool { labelIds.contains("UNREAD") }
    var webURL: String { "https://mail.google.com/mail/u/0/#all/\(id)" }
    var appleMailURL: URL? {
        let trimmed = rfcMessageId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let wrapped = trimmed.hasPrefix("<") ? trimmed : "<\(trimmed)>"
        guard let encoded = wrapped.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) else { return nil }
        return URL(string: "message://\(encoded)")
    }
}

struct GmailFullMessage: Sendable, Equatable, Identifiable {
    var id: String { summary.id }
    let summary: GmailMessageSummary
    let body: String
    let htmlBody: String?
    let links: [AgentSourceLink]
}

enum GmailConnectorError: LocalizedError, Equatable {
    case missingClientId
    case invalidClientId(String)
    case notConnected
    case oauthCancelled
    case oauthDenied(String)
    case invalidCallback(String)
    case tokenExchangeFailed(String)
    case apiError(Int, String)
    case networkError(String)

    var errorDescription: String? {
        switch self {
        case .missingClientId:
            return "Enter a Google OAuth Client ID first (Settings → Gmail Connector)."
        case .invalidClientId(let msg):
            return msg
        case .notConnected:
            return "Gmail is not connected. Open Settings → Connectors → Gmail to sign in with Google."
        case .oauthCancelled:
            return "Google sign-in was cancelled."
        case .oauthDenied(let msg):
            return "Google authorization failed: \(msg)"
        case .invalidCallback(let msg):
            return "Invalid OAuth callback: \(msg)"
        case .tokenExchangeFailed(let msg):
            return "Token exchange failed: \(msg)"
        case .apiError(let code, let msg):
            return "Gmail API error (\(code)): \(msg)"
        case .networkError(let msg):
            return "Network error: \(msg)"
        }
    }
}

enum GmailMessageParser {
    static func parseSummary(from json: [String: Any]) -> GmailMessageSummary? {
        guard let id = json["id"] as? String, !id.isEmpty else { return nil }
        let threadId = (json["threadId"] as? String) ?? id
        let snippet = decodeHTMLEntities((json["snippet"] as? String) ?? "")
            .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let labelIds = (json["labelIds"] as? [String]) ?? []
        let payload = json["payload"] as? [String: Any]
        let headers = parseHeaders(payload?["headers"] as? [[String: Any]])
        return GmailMessageSummary(
            id: id,
            threadId: threadId,
            from: headers["from"] ?? "(unknown sender)",
            to: headers["to"] ?? "",
            subject: headers["subject"] ?? "(no subject)",
            date: headers["date"] ?? "",
            snippet: snippet,
            labelIds: labelIds,
            rfcMessageId: headers["message-id"] ?? ""
        )
    }

    static func parseFullMessage(from json: [String: Any], maxBodyChars: Int = 3600) -> GmailFullMessage? {
        guard let summary = parseSummary(from: json) else { return nil }
        let payload = json["payload"] as? [String: Any] ?? [:]
        var plainParts: [String] = []
        var htmlParts: [String] = []
        collectBodies(payload, plain: &plainParts, html: &htmlParts)

        let joinedPlain = plainParts.joined(separator: "\n\n")
        let joinedHTML = htmlParts.joined(separator: "\n\n")
        let rawBody: String
        if !plainParts.isEmpty {
            rawBody = joinedPlain
        } else if !htmlParts.isEmpty {
            rawBody = htmlToPlainText(joinedHTML)
        } else {
            rawBody = summary.snippet
        }
        let extractedLinks = extractCleanLinks(html: joinedHTML, plain: joinedPlain)
        let cleaned = normalizeBodyWhitespace(rawBody)
        let clipped: String
        if cleaned.count > maxBodyChars {
            clipped = String(cleaned.prefix(maxBodyChars)) + "\n… [truncated, \(cleaned.count) chars total]"
        } else {
            clipped = cleaned
        }
        return GmailFullMessage(
            summary: summary,
            body: clipped,
            htmlBody: htmlParts.isEmpty ? nil : joinedHTML,
            links: extractedLinks
        )
    }

    private static func parseHeaders(_ raw: [[String: Any]]?) -> [String: String] {
        var out: [String: String] = [:]
        guard let raw else { return out }
        for h in raw {
            if let name = h["name"] as? String, let val = h["value"] as? String {
                out[name.lowercased()] = val.trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        return out
    }

    private static func collectBodies(_ part: [String: Any], plain: inout [String], html: inout [String]) {
        let mime = ((part["mimeType"] as? String) ?? "").lowercased()
        let filename = ((part["filename"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        // Skip attachments
        if !filename.isEmpty && !mime.hasPrefix("multipart/") {
            return
        }
        if let body = part["body"] as? [String: Any],
           let dataB64 = body["data"] as? String,
           !dataB64.isEmpty,
           let decoded = GmailOAuthHelper.base64URLDecode(dataB64),
           let str = String(data: decoded, encoding: .utf8) ?? String(data: decoded, encoding: .isoLatin1) {
            let trimmed = str.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                if mime == "text/plain" {
                    plain.append(trimmed)
                } else if mime == "text/html" {
                    html.append(trimmed)
                } else if mime.isEmpty && plain.isEmpty && html.isEmpty {
                    plain.append(trimmed)
                }
            }
        }
        if let subparts = part["parts"] as? [[String: Any]] {
            for sub in subparts {
                collectBodies(sub, plain: &plain, html: &html)
            }
        }
    }

    static func extractCleanLinks(html: String, plain: String, maxLinks: Int = 8) -> [AgentSourceLink] {
        var out: [AgentSourceLink] = []
        var seen = Set<String>()
        func consider(title: String, rawURL: String) {
            guard out.count < maxLinks else { return }
            let url = decodeHTMLEntities(rawURL)
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .trimmingCharacters(in: CharacterSet(charactersIn: ".,;)>]\"'"))
            guard url.hasPrefix("https://"), url.count <= 240 else { return }
            let lower = url.lowercased()
            let skipWords = [
                "unsubscribe", "optout", "opt-out", "preferences", "manage-subscriptions",
                "privacy", "terms-of-service", "pixel", "open-track", "click.email",
                ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", "fonts.googleapis.com",
                "schemas.org", "w3.org", "apple.com/legal"
            ]
            if skipWords.contains(where: { lower.contains($0) }) { return }
            guard seen.insert(lower).inserted else { return }
            let cleanTitle = decodeHTMLEntities(title)
                .replacingOccurrences(of: #"(?s)<[^>]+>"#, with: " ", options: .regularExpression)
                .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let finalTitle = cleanTitle.isEmpty ? (URL(string: url)?.host ?? "Link") : String(cleanTitle.prefix(80))
            out.append(AgentSourceLink(title: finalTitle, url: url))
        }

        if !html.isEmpty,
           let re = try? NSRegularExpression(pattern: #"(?is)<a\b[^>]*href\s*=\s*["'](https://[^"']+)["'][^>]*>(.*?)</a>"#, options: []) {
            let ns = html as NSString
            for m in re.matches(in: html, range: NSRange(location: 0, length: ns.length)) {
                consider(title: ns.substring(with: m.range(at: 2)), rawURL: ns.substring(with: m.range(at: 1)))
                if out.count >= maxLinks { break }
            }
        }
        if out.count < maxLinks && !plain.isEmpty,
           let re = try? NSRegularExpression(pattern: #"https://[^\s<>"']+"#, options: []) {
            let ns = plain as NSString
            for m in re.matches(in: plain, range: NSRange(location: 0, length: ns.length)) {
                consider(title: "", rawURL: ns.substring(with: m.range))
                if out.count >= maxLinks { break }
            }
        }
        return out
    }

    static func htmlToPlainText(_ html: String) -> String {
        var s = html
        s = s.replacingOccurrences(of: #"(?is)<(script|style|head|noscript)[^>]*>.*?</\1>"#, with: " ", options: .regularExpression)
        // Preserve clean non-tracking <a href="https://...">label</a> URLs in plain text
        if let re = try? NSRegularExpression(pattern: #"(?is)<a\b[^>]*href\s*=\s*["'](https://[^"']+)["'][^>]*>(.*?)</a>"#, options: []) {
            let ns = s as NSString
            let matches = re.matches(in: s, range: NSRange(location: 0, length: ns.length))
            var mutable = s
            for m in matches.reversed() {
                let href = decodeHTMLEntities(ns.substring(with: m.range(at: 1))).trimmingCharacters(in: .whitespacesAndNewlines)
                let label = decodeHTMLEntities(ns.substring(with: m.range(at: 2)))
                    .replacingOccurrences(of: #"(?s)<[^>]+>"#, with: " ", options: .regularExpression)
                    .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                let lower = href.lowercased()
                let isNoise = href.count > 220 || lower.contains("unsubscribe") || lower.contains("optout") || lower.contains("pixel")
                let repl: String
                if isNoise || label.isEmpty {
                    repl = label
                } else if label.hasPrefix("http") {
                    repl = href
                } else {
                    repl = "\(label) (\(href))"
                }
                mutable = (mutable as NSString).replacingCharacters(in: m.range, with: repl)
            }
            s = mutable
        }
        s = s.replacingOccurrences(of: #"(?i)<br\s*/?>"#, with: "\n", options: .regularExpression)
        s = s.replacingOccurrences(of: #"(?i)</(p|div|li|tr|h[1-6]|blockquote)>"#, with: "\n", options: .regularExpression)
        s = s.replacingOccurrences(of: #"(?s)<[^>]+>"#, with: " ", options: .regularExpression)
        s = decodeHTMLEntities(s)
        return normalizeBodyWhitespace(s)
    }

    static func decodeHTMLEntities(_ s: String) -> String {
        var out = s
        let table: [(String, String)] = [
            ("&nbsp;", " "), ("&#160;", " "),
            ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"),
            ("&quot;", "\""), ("&#39;", "'"), ("&apos;", "'"),
            ("&mdash;", "—"), ("&ndash;", "–"), ("&hellip;", "…"),
        ]
        for (entity, repl) in table {
            out = out.replacingOccurrences(of: entity, with: repl)
        }
        // Numeric decimal entities &#1234;
        if let re = try? NSRegularExpression(pattern: #"&#(\d+);"#, options: []) {
            let ns = out as NSString
            let matches = re.matches(in: out, range: NSRange(location: 0, length: ns.length))
            for m in matches.reversed() {
                if let code = UInt32(ns.substring(with: m.range(at: 1))),
                   let scalar = UnicodeScalar(code) {
                    out = (out as NSString).replacingCharacters(in: m.range, with: String(scalar))
                }
            }
        }
        return out
    }

    static func normalizeBodyWhitespace(_ s: String) -> String {
        let lines = s
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
            .components(separatedBy: "\n")
            .map { $0.replacingOccurrences(of: #"[ \t]+"#, with: " ", options: .regularExpression).trimmingCharacters(in: .whitespaces) }
        var out: [String] = []
        var blankRun = 0
        for line in lines {
            if line.isEmpty {
                blankRun += 1
                if blankRun <= 1 && !out.isEmpty { out.append("") }
            } else {
                blankRun = 0
                out.append(line)
            }
        }
        return out.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

// MARK: - Keychain Store (On-Device Only)

private enum GmailKeychainStore {
    private static let service = "com.anemll.forge.gmail"
    private static let tokenAccount = "oauth_token_bundle_v1"

    static func save(_ bundle: GmailTokenBundle) {
        guard let data = try? JSONEncoder().encode(bundle) else { return }
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: tokenAccount,
        ]
        SecItemDelete(query as CFDictionary)
        var add = query
        add[kSecValueData as String] = data
        add[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        SecItemAdd(add as CFDictionary, nil)
    }

    static func load() -> GmailTokenBundle? {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: tokenAccount,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne,
        ]
        var item: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &item)
        guard status == errSecSuccess, let data = item as? Data else { return nil }
        return try? JSONDecoder().decode(GmailTokenBundle.self, from: data)
    }

    static func delete() {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: tokenAccount,
        ]
        SecItemDelete(query as CFDictionary)
    }
}

// MARK: - ASWebAuthenticationSession Context Provider

@MainActor
private final class WebAuthAnchorProvider: NSObject, ASWebAuthenticationPresentationContextProviding {
    private let anchor: ASPresentationAnchor

    init(anchor: ASPresentationAnchor) {
        self.anchor = anchor
        super.init()
    }

    static func resolveCurrentAnchor() -> ASPresentationAnchor? {
        #if os(iOS)
        let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
        if let keyWin = scenes.flatMap({ $0.windows }).first(where: { $0.isKeyWindow }) {
            return keyWin
        }
        if let firstWin = scenes.flatMap({ $0.windows }).first {
            return firstWin
        }
        if let scene = scenes.first {
            return UIWindow(windowScene: scene)
        }
        return nil
        #elseif os(macOS)
        return NSApplication.shared.keyWindow ?? NSApplication.shared.windows.first
        #endif
    }

    func presentationAnchor(for session: ASWebAuthenticationSession) -> ASPresentationAnchor {
        anchor
    }
}

// MARK: - Optional macOS Loopback Callback Server (for Desktop OAuth Client IDs)

#if os(macOS)
private final class LoopbackOAuthReceiver: @unchecked Sendable {
    private var listener: NWListener?
    private let queue = DispatchQueue(label: "com.anemll.forge.gmail.loopback")
    private var resumed = false
    private var continuation: CheckedContinuation<URL, Error>?

    private var startResumed = false

    func start() async throws -> UInt16 {
        let params = NWParameters.tcp
        params.requiredLocalEndpoint = NWEndpoint.hostPort(host: .ipv4(.loopback), port: .any)
        let listener = try NWListener(using: params)
        self.listener = listener

        return try await withCheckedThrowingContinuation { cont in
            listener.stateUpdateHandler = { [weak self] state in
                guard let self else { return }
                switch state {
                case .ready:
                    if !self.startResumed, let port = listener.port?.rawValue, port > 0 {
                        self.startResumed = true
                        cont.resume(returning: port)
                    }
                case .failed(let err):
                    if !self.startResumed {
                        self.startResumed = true
                        cont.resume(throwing: err)
                    }
                default:
                    break
                }
            }
            listener.newConnectionHandler = { [weak self] conn in
                self?.handleConnection(conn)
            }
            listener.start(queue: queue)
        }
    }

    func waitForCallback(timeoutSeconds: Double = 180) async throws -> URL {
        try await withCheckedThrowingContinuation { cont in
            queue.async {
                self.continuation = cont
                self.queue.asyncAfter(deadline: .now() + timeoutSeconds) {
                    if !self.resumed {
                        self.resumed = true
                        self.listener?.cancel()
                        self.continuation?.resume(throwing: GmailConnectorError.oauthCancelled)
                        self.continuation = nil
                    }
                }
            }
        }
    }

    func stop() {
        queue.async {
            self.listener?.cancel()
            self.listener = nil
            if !self.resumed {
                self.resumed = true
                self.continuation?.resume(throwing: GmailConnectorError.oauthCancelled)
                self.continuation = nil
            }
        }
    }

    private func handleConnection(_ conn: NWConnection) {
        conn.start(queue: queue)
        conn.receive(minimumIncompleteLength: 1, maximumLength: 8192) { [weak self] data, _, _, _ in
            guard let self else { conn.cancel(); return }
            let raw = data.flatMap { String(data: $0, encoding: .utf8) } ?? ""
            let firstLine = raw.components(separatedBy: "\r\n").first ?? ""
            let parts = firstLine.split(separator: " ")
            let path = parts.count >= 2 ? String(parts[1]) : "/"
            let html = """
            <!doctype html><html><body style="font-family:-apple-system,sans-serif;text-align:center;padding:48px;background:#111;color:#eee;">
            <h2>Anemll Forge — Gmail Connected</h2>
            <p>You can close this tab and return to Anemll Forge.</p>
            </body></html>
            """
            let resp = "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: \(html.utf8.count)\r\nConnection: close\r\n\r\n\(html)"
            conn.send(content: Data(resp.utf8), completion: .contentProcessed { _ in
                conn.cancel()
            })

            if let port = self.listener?.port?.rawValue,
               let url = URL(string: "http://127.0.0.1:\(port)\(path)"),
               !self.resumed {
                self.resumed = true
                self.listener?.cancel()
                self.continuation?.resume(returning: url)
                self.continuation = nil
            }
        }
    }
}
#endif

// MARK: - Single-Flight Token Manager Actor

private actor GmailTokenActor {
    private var bundle: GmailTokenBundle?
    private var activeRefreshTask: Task<String, Error>?

    init() {
        self.bundle = GmailKeychainStore.load()
    }

    func currentBundle() -> GmailTokenBundle? {
        bundle
    }

    func setBundle(_ newBundle: GmailTokenBundle?) {
        bundle = newBundle
        if let newBundle {
            GmailKeychainStore.save(newBundle)
        } else {
            GmailKeychainStore.delete()
        }
    }

    func validAccessToken(forceRefresh: Bool = false) async throws -> String {
        guard let cur = bundle else { throw GmailConnectorError.notConnected }
        if !forceRefresh && cur.expiresAt > Date().addingTimeInterval(90) {
            return cur.accessToken
        }
        if let existing = activeRefreshTask {
            return try await existing.value
        }
        guard !cur.refreshToken.isEmpty else {
            throw GmailConnectorError.tokenExchangeFailed("Refresh token missing. Please sign in to Gmail again.")
        }
        let task = Task<String, Error> {
            try await self.performRefresh(using: cur)
        }
        activeRefreshTask = task
        defer { activeRefreshTask = nil }
        return try await task.value
    }

    private func performRefresh(using cur: GmailTokenBundle) async throws -> String {
        guard let url = URL(string: GmailOAuthHelper.tokenEndpoint) else {
            throw GmailConnectorError.tokenExchangeFailed("Invalid token endpoint.")
        }
        var params: [(String, String)] = [
            ("client_id", cur.clientId),
            ("refresh_token", cur.refreshToken),
            ("grant_type", "refresh_token"),
        ]
        if !cur.clientSecret.isEmpty {
            params.append(("client_secret", cur.clientSecret))
        }
        var req = URLRequest(url: url, timeoutInterval: 15)
        req.httpMethod = "POST"
        req.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        req.httpBody = GmailOAuthHelper.formURLEncodedBody(params)

        let (data, resp) = try await URLSession.shared.data(for: req)
        guard let http = resp as? HTTPURLResponse else {
            throw GmailConnectorError.networkError("No HTTP response during token refresh.")
        }
        let json = (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        guard http.statusCode == 200, let access = json["access_token"] as? String, !access.isEmpty else {
            let err = (json["error_description"] as? String) ?? (json["error"] as? String) ?? "HTTP \(http.statusCode)"
            if err.contains("invalid_grant") {
                setBundle(nil)
                throw GmailConnectorError.tokenExchangeFailed("Google session expired (invalid_grant). Please tap Sign In with Google again.")
            }
            throw GmailConnectorError.tokenExchangeFailed(err)
        }
        let expiresIn = (json["expires_in"] as? Double) ?? Double((json["expires_in"] as? Int) ?? 3600)
        var updated = cur
        updated.accessToken = access
        updated.expiresAt = Date().addingTimeInterval(max(60, expiresIn))
        if let newRefresh = json["refresh_token"] as? String, !newRefresh.isEmpty {
            updated.refreshToken = newRefresh
        }
        setBundle(updated)
        return access
    }
}

// MARK: - Main Gmail Connector Service

@MainActor
final class GmailConnector: ObservableObject {
    static let shared = GmailConnector()

    /// Registered by the UI layer to open a specific email directly in Forge's native Email Reader sheet.
    static var onOpenEmail: ((GmailFullMessage) -> Void)? = nil

    private static let clientIdPrefKey = "q4_gmail_oauth_client_id"
    private static let clientSecretPrefKey = "q4_gmail_oauth_client_secret"
    nonisolated private static let gmailAPIBase = "https://gmail.googleapis.com/gmail/v1/users/me"

    @Published var clientId: String
    @Published var clientSecret: String
    let hasBundledClientId: Bool
    @Published private(set) var isConnected: Bool = false
    @Published private(set) var connectedEmail: String = ""
    @Published private(set) var isAuthorizing: Bool = false
    @Published var statusMessage: String = ""
    @Published var lastError: String? = nil

    private let tokenActor = GmailTokenActor()
    private var anchorProvider: WebAuthAnchorProvider?
    private var activeWebAuthSession: ASWebAuthenticationSession?

    private init() {
        let rawInfoClientId = (Bundle.main.object(forInfoDictionaryKey: "GMAIL_OAUTH_CLIENT_ID") as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let infoClientId = rawInfoClientId.hasSuffix(".apps.googleusercontent.com") ? rawInfoClientId : ""
        self.hasBundledClientId = !infoClientId.isEmpty
        let savedClientId = (UserDefaults.standard.string(forKey: Self.clientIdPrefKey) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let savedSecret = (UserDefaults.standard.string(forKey: Self.clientSecretPrefKey) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        self.clientId = savedClientId.isEmpty ? infoClientId : savedClientId
        self.clientSecret = savedSecret

        if let existing = GmailKeychainStore.load() {
            self.isConnected = !existing.accessToken.isEmpty || !existing.refreshToken.isEmpty
            self.connectedEmail = existing.email
            if self.clientId.isEmpty && !existing.clientId.isEmpty {
                self.clientId = existing.clientId
            }
            if !existing.email.isEmpty {
                self.statusMessage = "Connected (read-only)"
            }
        }
    }

    func saveClientConfig(clientId: String, clientSecret: String = "") {
        let trimmedId = clientId.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedSecret = clientSecret.trimmingCharacters(in: .whitespacesAndNewlines)
        self.clientId = trimmedId
        self.clientSecret = trimmedSecret
        UserDefaults.standard.set(trimmedId, forKey: Self.clientIdPrefKey)
        UserDefaults.standard.set(trimmedSecret, forKey: Self.clientSecretPrefKey)
    }

    /// Starts native OAuth 2.0 + PKCE (`gmail.readonly`) directly on-device with zero external server.
    func authorize() async {
        let cid = clientId.trimmingCharacters(in: .whitespacesAndNewlines)
        let csec = clientSecret.trimmingCharacters(in: .whitespacesAndNewlines)
        saveClientConfig(clientId: cid, clientSecret: csec)

        guard !cid.isEmpty else {
            lastError = GmailConnectorError.missingClientId.localizedDescription
            return
        }
        guard cid.hasSuffix(".apps.googleusercontent.com") else {
            lastError = GmailConnectorError.invalidClientId("Client ID must end with .apps.googleusercontent.com").localizedDescription
            return
        }

        isAuthorizing = true
        lastError = nil
        statusMessage = "Opening Google sign-in..."
        defer {
            isAuthorizing = false
            activeWebAuthSession = nil
            anchorProvider = nil
        }

        do {
            let pkce = GmailOAuthHelper.generatePKCE()
            let state = GmailOAuthHelper.generateState()
            let code: String
            let redirectURI: String

            #if os(macOS)
            if !csec.isEmpty {
                // Desktop OAuth Client ID flow using ephemeral localhost loopback
                let receiver = LoopbackOAuthReceiver()
                let port = try await receiver.start()
                redirectURI = "http://127.0.0.1:\(port)/oauth2redirect"
                guard let authURL = GmailOAuthHelper.buildAuthorizationURL(
                    clientId: cid,
                    redirectURI: redirectURI,
                    codeChallenge: pkce.codeChallenge,
                    state: state
                ) else {
                    receiver.stop()
                    throw GmailConnectorError.invalidClientId("Failed to build Google authorization URL.")
                }
                statusMessage = "Waiting for Google sign-in in browser..."
                NSWorkspace.shared.open(authURL)
                let callbackURL = try await receiver.waitForCallback(timeoutSeconds: 180)
                code = try GmailOAuthHelper.extractAuthorizationCode(from: callbackURL, expectedState: state)
            } else {
                // iOS OAuth Client ID flow via ASWebAuthenticationSession (zero client secret!)
                guard let scheme = GmailOAuthHelper.reversedClientScheme(for: cid),
                      let uri = GmailOAuthHelper.iOSRedirectURI(for: cid),
                      let authURL = GmailOAuthHelper.buildAuthorizationURL(
                        clientId: cid,
                        redirectURI: uri,
                        codeChallenge: pkce.codeChallenge,
                        state: state
                      ) else {
                    throw GmailConnectorError.invalidClientId("Invalid Google OAuth Client ID format.")
                }
                redirectURI = uri
                let callbackURL = try await runWebAuthSession(url: authURL, callbackScheme: scheme)
                code = try GmailOAuthHelper.extractAuthorizationCode(from: callbackURL, expectedState: state)
            }
            #else
            guard let scheme = GmailOAuthHelper.reversedClientScheme(for: cid),
                  let uri = GmailOAuthHelper.iOSRedirectURI(for: cid),
                  let authURL = GmailOAuthHelper.buildAuthorizationURL(
                    clientId: cid,
                    redirectURI: uri,
                    codeChallenge: pkce.codeChallenge,
                    state: state
                  ) else {
                throw GmailConnectorError.invalidClientId("Invalid Google iOS OAuth Client ID format.")
            }
            redirectURI = uri
            let callbackURL = try await runWebAuthSession(url: authURL, callbackScheme: scheme)
            code = try GmailOAuthHelper.extractAuthorizationCode(from: callbackURL, expectedState: state)
            #endif

            statusMessage = "Exchanging authorization code..."
            let bundle = try await exchangeCodeForTokens(
                code: code,
                clientId: cid,
                clientSecret: csec,
                redirectURI: redirectURI,
                codeVerifier: pkce.codeVerifier
            )
            await tokenActor.setBundle(bundle)

            statusMessage = "Verifying Gmail profile..."
            let profile = try await fetchProfile()
            var finalBundle = bundle
            finalBundle.email = profile.emailAddress
            await tokenActor.setBundle(finalBundle)

            isConnected = true
            connectedEmail = profile.emailAddress
            statusMessage = "Connected · \(profile.messagesTotal) messages"
            lastError = nil
        } catch let err as GmailConnectorError {
            lastError = err.localizedDescription
            statusMessage = isConnected ? "Connected (read-only)" : ""
        } catch {
            lastError = error.localizedDescription
            statusMessage = isConnected ? "Connected (read-only)" : ""
        }
    }

    private func runWebAuthSession(url: URL, callbackScheme: String) async throws -> URL {
        guard let anchor = WebAuthAnchorProvider.resolveCurrentAnchor() else {
            throw GmailConnectorError.oauthDenied("No active window available to present Google sign-in.")
        }
        let provider = WebAuthAnchorProvider(anchor: anchor)
        self.anchorProvider = provider
        return try await withCheckedThrowingContinuation { cont in
            let session = ASWebAuthenticationSession(
                url: url,
                callbackURLScheme: callbackScheme
            ) { callbackURL, error in
                if let error = error as? ASWebAuthenticationSessionError, error.code == .canceledLogin {
                    cont.resume(throwing: GmailConnectorError.oauthCancelled)
                    return
                }
                if let error {
                    cont.resume(throwing: GmailConnectorError.oauthDenied(error.localizedDescription))
                    return
                }
                guard let callbackURL else {
                    cont.resume(throwing: GmailConnectorError.invalidCallback("Empty callback URL."))
                    return
                }
                cont.resume(returning: callbackURL)
            }
            session.presentationContextProvider = provider
            session.prefersEphemeralWebBrowserSession = false
            self.activeWebAuthSession = session
            if !session.start() {
                cont.resume(throwing: GmailConnectorError.oauthDenied("Unable to start Apple Web Authentication session."))
            }
        }
    }

    private func exchangeCodeForTokens(
        code: String,
        clientId: String,
        clientSecret: String,
        redirectURI: String,
        codeVerifier: String
    ) async throws -> GmailTokenBundle {
        guard let url = URL(string: GmailOAuthHelper.tokenEndpoint) else {
            throw GmailConnectorError.tokenExchangeFailed("Invalid token URL.")
        }
        var params: [(String, String)] = [
            ("code", code),
            ("client_id", clientId),
            ("redirect_uri", redirectURI),
            ("code_verifier", codeVerifier),
            ("grant_type", "authorization_code"),
        ]
        if !clientSecret.isEmpty {
            params.append(("client_secret", clientSecret))
        }
        var req = URLRequest(url: url, timeoutInterval: 15)
        req.httpMethod = "POST"
        req.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        req.httpBody = GmailOAuthHelper.formURLEncodedBody(params)

        let (data, resp) = try await URLSession.shared.data(for: req)
        guard let http = resp as? HTTPURLResponse else {
            throw GmailConnectorError.networkError("No HTTP response during token exchange.")
        }
        let json = (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        guard http.statusCode == 200,
              let accessToken = json["access_token"] as? String,
              !accessToken.isEmpty else {
            let err = (json["error_description"] as? String) ?? (json["error"] as? String) ?? "HTTP \(http.statusCode)"
            throw GmailConnectorError.tokenExchangeFailed(err)
        }
        let refreshToken = (json["refresh_token"] as? String) ?? ""
        let expiresIn = (json["expires_in"] as? Double) ?? Double((json["expires_in"] as? Int) ?? 3600)
        let scope = (json["scope"] as? String) ?? GmailOAuthHelper.readonlyScope
        return GmailTokenBundle(
            accessToken: accessToken,
            refreshToken: refreshToken,
            expiresAt: Date().addingTimeInterval(max(60, expiresIn)),
            email: "",
            clientId: clientId,
            clientSecret: clientSecret,
            scope: scope
        )
    }

    func disconnect() async {
        let existing = await tokenActor.currentBundle()
        await tokenActor.setBundle(nil)
        isConnected = false
        connectedEmail = ""
        statusMessage = "Disconnected"
        lastError = nil

        if let token = existing?.refreshToken.isEmpty == false ? existing?.refreshToken : existing?.accessToken,
           !token.isEmpty,
           let url = URL(string: GmailOAuthHelper.revokeEndpoint) {
            var req = URLRequest(url: url, timeoutInterval: 8)
            req.httpMethod = "POST"
            req.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
            req.httpBody = GmailOAuthHelper.formURLEncodedBody([("token", token)])
            _ = try? await URLSession.shared.data(for: req)
        }
    }

    func testConnection() async {
        lastError = nil
        statusMessage = "Testing Gmail connection..."
        do {
            let profile = try await fetchProfile()
            let unread = try await listMessages(query: nil, maxResults: 5, unreadOnly: true)
            connectedEmail = profile.emailAddress
            isConnected = true
            statusMessage = "OK · \(unread.count)\(unread.count == 5 ? "+" : "") unread · \(profile.messagesTotal) total"
        } catch {
            lastError = error.localizedDescription
            statusMessage = "Connection check failed"
        }
    }

    // MARK: - Authenticated Gmail REST API Calls

    nonisolated private func authorizedJSON(path: String, queryItems: [URLQueryItem] = []) async throws -> [String: Any] {
        var comps = URLComponents(string: "\(Self.gmailAPIBase)\(path)")
        if !queryItems.isEmpty {
            comps?.queryItems = queryItems
        }
        guard let url = comps?.url else {
            throw GmailConnectorError.apiError(0, "Invalid Gmail API URL.")
        }

        for attempt in 0..<2 {
            let token = try await tokenActor.validAccessToken(forceRefresh: attempt == 1)
            var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 15)
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
            req.setValue("application/json", forHTTPHeaderField: "Accept")

            let (data, resp) = try await URLSession.shared.data(for: req)
            guard let http = resp as? HTTPURLResponse else {
                throw GmailConnectorError.networkError("No HTTP response from Gmail API.")
            }
            if http.statusCode == 401 && attempt == 0 {
                continue
            }
            let json = (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
            guard http.statusCode == 200 else {
                let errObj = json["error"] as? [String: Any]
                let msg = (errObj?["message"] as? String) ?? "HTTP \(http.statusCode)"
                if http.statusCode == 401 {
                    await MainActor.run {
                        self.isConnected = false
                        self.lastError = "Gmail authorization expired. Sign in again in Settings."
                    }
                }
                throw GmailConnectorError.apiError(http.statusCode, msg)
            }
            return json
        }
        throw GmailConnectorError.apiError(401, "Unauthorized after token refresh.")
    }

    nonisolated func fetchProfile() async throws -> GmailProfile {
        let json = try await authorizedJSON(path: "/profile")
        let email = (json["emailAddress"] as? String) ?? ""
        let msgs = (json["messagesTotal"] as? Int) ?? 0
        let threads = (json["threadsTotal"] as? Int) ?? 0
        return GmailProfile(emailAddress: email, messagesTotal: msgs, threadsTotal: threads)
    }

    nonisolated func listMessages(
        query: String?,
        maxResults: Int = 8,
        unreadOnly: Bool = false,
        labelIds: [String] = []
    ) async throws -> [GmailMessageSummary] {
        let clampedMax = max(1, min(20, maxResults))
        var qItems: [URLQueryItem] = [
            URLQueryItem(name: "maxResults", value: String(clampedMax)),
        ]
        var effectiveQuery = (query ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if unreadOnly && !effectiveQuery.lowercased().contains("is:unread") {
            effectiveQuery = effectiveQuery.isEmpty ? "is:unread" : "is:unread \(effectiveQuery)"
        }
        if !effectiveQuery.isEmpty {
            qItems.append(URLQueryItem(name: "q", value: effectiveQuery))
        }
        for label in labelIds where !label.isEmpty {
            qItems.append(URLQueryItem(name: "labelIds", value: label))
        }

        let listJSON = try await authorizedJSON(path: "/messages", queryItems: qItems)
        let rawMsgs = (listJSON["messages"] as? [[String: Any]]) ?? []
        let ids = rawMsgs.compactMap { $0["id"] as? String }.prefix(clampedMax)
        if ids.isEmpty { return [] }

        let orderedIds = Array(ids)
        let summariesById = try await withThrowingTaskGroup(of: (String, GmailMessageSummary?).self) { group in
            for id in orderedIds {
                group.addTask {
                    let msgJSON = try await self.authorizedJSON(
                        path: "/messages/\(id)",
                        queryItems: [
                            URLQueryItem(name: "format", value: "metadata"),
                            URLQueryItem(name: "metadataHeaders", value: "From"),
                            URLQueryItem(name: "metadataHeaders", value: "To"),
                            URLQueryItem(name: "metadataHeaders", value: "Subject"),
                            URLQueryItem(name: "metadataHeaders", value: "Date"),
                            URLQueryItem(name: "metadataHeaders", value: "Message-ID"),
                        ]
                    )
                    return (id, GmailMessageParser.parseSummary(from: msgJSON))
                }
            }
            var map: [String: GmailMessageSummary] = [:]
            for try await (id, summary) in group {
                if let summary { map[id] = summary }
            }
            return map
        }

        return orderedIds.compactMap { summariesById[$0] }
    }

    nonisolated func readMessage(id: String, maxBodyChars: Int = 3600) async throws -> GmailFullMessage {
        let cleanId = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanId.isEmpty else {
            throw GmailConnectorError.apiError(400, "Missing message_id.")
        }
        let json = try await authorizedJSON(
            path: "/messages/\(cleanId)",
            queryItems: [URLQueryItem(name: "format", value: "full")]
        )
        guard let full = GmailMessageParser.parseFullMessage(from: json, maxBodyChars: maxBodyChars) else {
            throw GmailConnectorError.apiError(500, "Failed to parse Gmail message \(cleanId).")
        }
        return full
    }

    nonisolated func readThread(id: String, maxBodyChars: Int = 4600) async throws -> [GmailFullMessage] {
        let cleanId = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanId.isEmpty else {
            throw GmailConnectorError.apiError(400, "Missing thread_id.")
        }
        let json = try await authorizedJSON(
            path: "/threads/\(cleanId)",
            queryItems: [URLQueryItem(name: "format", value: "full")]
        )
        let rawMsgs = (json["messages"] as? [[String: Any]]) ?? []
        let perMsgBudget = max(600, maxBodyChars / max(1, min(rawMsgs.count, 6)))
        return rawMsgs.suffix(6).compactMap { GmailMessageParser.parseFullMessage(from: $0, maxBodyChars: perMsgBudget) }
    }

    // MARK: - Agent Tool Execution

    nonisolated func executeToolCall(_ args: [String: String]) async -> (output: String, ok: Bool, links: [AgentSourceLink]) {
        let connected = await MainActor.run { self.isConnected }
        guard connected else {
            return (GmailConnectorError.notConnected.localizedDescription, false, [])
        }
        let action = (args["action"] ?? "latest").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let query = (args["query"] ?? args["q"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let msgId = (args["message_id"] ?? args["id"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let threadId = (args["thread_id"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let maxRes = Int(args["max_results"] ?? args["limit"] ?? "") ?? (action == "unread" ? 10 : 8)

        do {
            switch action {
            case "profile":
                let p = try await fetchProfile()
                return ("Gmail Profile: \(p.emailAddress) | Total messages: \(p.messagesTotal) | Total threads: \(p.threadsTotal) (read-only)", true, [])

            case "latest", "recent", "inbox":
                let msgs = try await listMessages(query: query.isEmpty ? nil : query, maxResults: maxRes, unreadOnly: false, labelIds: query.isEmpty ? ["INBOX"] : [])
                return formatMessageList(msgs, header: query.isEmpty ? "Latest inbox emails" : "Latest emails matching \"\(query)\"")

            case "unread":
                let msgs = try await listMessages(query: query.isEmpty ? nil : query, maxResults: maxRes, unreadOnly: true, labelIds: query.isEmpty ? ["INBOX"] : [])
                return formatMessageList(msgs, header: query.isEmpty ? "Unread inbox emails" : "Unread emails matching \"\(query)\"")

            case "search":
                guard !query.isEmpty else {
                    return ("Error: gmail(action='search') requires a 'query' parameter (e.g. 'from:apple newer_than:7d' or 'invoice').", false, [])
                }
                let msgs = try await listMessages(query: query, maxResults: maxRes, unreadOnly: false)
                return formatMessageList(msgs, header: "Gmail search results for \"\(query)\"")

            case "read", "get", "message":
                guard !msgId.isEmpty else {
                    return ("Error: gmail(action='read') requires 'message_id' (from latest/unread/search).", false, [])
                }
                let full = try await readMessage(id: msgId, maxBodyChars: 3400)
                let s = full.summary
                let unreadTag = s.isUnread ? " [UNREAD]" : ""
                let linksBlock: String
                if full.links.isEmpty {
                    linksBlock = ""
                } else {
                    let rendered = full.links.map { "- \($0.title): \($0.url)" }.joined(separator: "\n")
                    linksBlock = "\n\nLinks in email:\n\(rendered)"
                }
                let out = """
                Email\(unreadTag)
                ID: \(s.id) | Thread: \(s.threadId)
                From: \(s.from)
                To: \(s.to)
                Date: \(s.date)
                Subject: \(s.subject)
                Gmail URL: \(s.webURL)

                \(full.body)\(linksBlock)
                """
                var allLinks = [AgentSourceLink(title: "Open in Gmail: \(s.subject)", url: s.webURL)]
                allLinks.append(contentsOf: full.links)
                return (out, true, allLinks)

            case "thread":
                let tid = threadId.isEmpty ? msgId : threadId
                guard !tid.isEmpty else {
                    return ("Error: gmail(action='thread') requires 'thread_id' (or 'message_id').", false, [])
                }
                let msgs = try await readThread(id: tid, maxBodyChars: 4200)
                guard !msgs.isEmpty else {
                    return ("Thread \(tid) has no messages.", true, [])
                }
                var lines: [String] = ["Gmail Thread \(tid) (\(msgs.count) message\(msgs.count == 1 ? "" : "s")):"]
                var links: [AgentSourceLink] = []
                for (i, m) in msgs.enumerated() {
                    lines.append("--- Message \(i + 1) [id=\(m.summary.id)] ---\nFrom: \(m.summary.from)\nDate: \(m.summary.date)\nSubject: \(m.summary.subject)\n\(m.body)")
                }
                if let first = msgs.first {
                    links.append(AgentSourceLink(title: first.summary.subject, url: first.summary.webURL))
                }
                return (String(lines.joined(separator: "\n\n").prefix(5200)), true, links)

            case "open", "view", "show":
                guard !msgId.isEmpty else {
                    return ("Error: gmail(action='open') requires 'message_id' (from latest/unread/search).", false, [])
                }
                let full = try await readMessage(id: msgId, maxBodyChars: 4800)
                let opened = await MainActor.run { () -> Bool in
                    guard let handler = Self.onOpenEmail else { return false }
                    handler(full)
                    return true
                }
                let s = full.summary
                let linksBlock = full.links.isEmpty ? "" : ("\nLinks in email:\n" + full.links.map { "- \($0.title): \($0.url)" }.joined(separator: "\n"))
                var allLinks = [AgentSourceLink(title: "Open Email: \(s.subject)", url: s.webURL)]
                allLinks.append(contentsOf: full.links)
                let status = opened ? "Opened email on screen in Anemll Forge Email Reader." : "Fetched email (UI reader unavailable in headless mode)."
                return ("\(status)\nFrom: \(s.from)\nDate: \(s.date)\nSubject: \(s.subject)\(linksBlock)", true, allLinks)

            default:
                return ("Unknown gmail action '\(action)'. Use one of: latest, unread, search, read, thread, open, profile.", false, [])
            }
        } catch {
            return ("Gmail error: \(error.localizedDescription)", false, [])
        }
    }

    nonisolated private func formatMessageList(_ msgs: [GmailMessageSummary], header: String) -> (String, Bool, [AgentSourceLink]) {
        guard !msgs.isEmpty else {
            return ("\(header): 0 messages found.", true, [])
        }
        var lines: [String] = ["\(header) (\(msgs.count)):"]
        var links: [AgentSourceLink] = []
        for (idx, m) in msgs.enumerated() {
            let flag = m.isUnread ? "[UNREAD] " : ""
            let snip = m.snippet.count > 180 ? String(m.snippet.prefix(180)) + "…" : m.snippet
            lines.append("""
            \(idx + 1). \(flag)\(m.subject)
               id: \(m.id) | thread_id: \(m.threadId)
               From: \(m.from) | Date: \(m.date)
               Snippet: \(snip)
               URL: \(m.webURL)
            """)
            links.append(AgentSourceLink(title: m.subject, url: m.webURL))
        }
        return (String(lines.joined(separator: "\n").prefix(4800)), true, links)
    }
}
