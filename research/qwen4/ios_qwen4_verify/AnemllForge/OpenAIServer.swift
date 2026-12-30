import Darwin
import Foundation
import Network
import SwiftUI
import os
#if os(iOS)
import UIKit
#endif

// MARK: - Local OpenAI-Compatible HTTP/1.1 + SSE Server (for `pi` and OpenAI clients)

struct ServerRequestLogEntry: Identifiable, Sendable {
    let id = UUID()
    let timestamp: Date
    let method: String
    let path: String
    let statusCode: Int
    let summary: String
}

/// Thread-safe cancellation flag for an in-flight HTTP/SSE request.
final class ServerCancelToken: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false

    func cancel() {
        lock.lock()
        cancelled = true
        lock.unlock()
    }

    var isCancelled: Bool {
        lock.lock()
        let v = cancelled
        lock.unlock()
        return v
    }
}

/// Simple FIFO async gate so only one inference runs on the GPU/ANE engine at a time,
/// while `/health` and `/v1/models` respond immediately.
actor AsyncSerialGate {
    private var locked = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func acquire() async {
        if !locked {
            locked = true
            return
        }
        await withCheckedContinuation { cont in
            waiters.append(cont)
        }
    }

    func release() {
        if !waiters.isEmpty {
            let next = waiters.removeFirst()
            next.resume()
        } else {
            locked = false
        }
    }
}

/// Pure helpers for Qwen4 ChatML formatting, tool-call extraction, network address discovery, and `pi` snippets.
enum OpenAIServerHelpers {
    private static let labelLock = NSLock()
    private static var cachedDeviceLabel: String?

    static func configureDeviceLabel(_ candidate: String) {
        var clean = candidate.trimmingCharacters(in: .whitespacesAndNewlines)
        if clean.lowercased().hasSuffix(".local") {
            clean = String(clean.dropLast(6))
        }
        let lower = clean.lowercased()
        guard !clean.isEmpty, lower != "localhost", lower != "iphone", lower != "ipad" else { return }
        labelLock.lock()
        cachedDeviceLabel = clean
        labelLock.unlock()
    }

    /// Clean human-readable device name without `.local` (e.g., `m6`, `m4p`, `M4_ipad`, `AlexDuo`).
    static var deviceLabel: String {
        labelLock.lock()
        let cached = cachedDeviceLabel
        labelLock.unlock()
        if let cached, !cached.isEmpty { return cached }
        var raw = ProcessInfo.processInfo.hostName.trimmingCharacters(in: .whitespacesAndNewlines)
        if raw.lowercased().hasSuffix(".local") {
            raw = String(raw.dropLast(6))
        }
        if !raw.isEmpty && raw.lowercased() != "localhost" {
            return raw
        }
        let chip = HardwareProfile.current().displayName
            .replacingOccurrences(of: "Apple ", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        #if os(iOS)
        return chip.isEmpty ? "iOS" : chip
        #else
        return chip.isEmpty ? "Mac" : chip
        #endif
    }

    /// URL/config-safe lowercase slug of `deviceLabel` (e.g., `m6`, `m4p`, `m4-ipad`, `alexduo`).
    static var deviceSlug: String {
        let lower = deviceLabel.lowercased()
        let mapped = lower.map { ch -> Character in
            (ch.isASCII && (ch.isLetter || ch.isNumber || ch == "_" || ch == "-")) ? ch : "-"
        }
        let collapsed = String(mapped)
            .replacingOccurrences(of: "--", with: "-")
            .trimmingCharacters(in: CharacterSet(charactersIn: "-_"))
        return collapsed.isEmpty ? "forge" : collapsed
    }

    static var modelId: String {
        if let custom = ProcessInfo.processInfo.environment["ANEMLL_MODEL_ID"], !custom.isEmpty { return custom }
        return "qwen4-35b-a3b-\(deviceSlug)"
    }
    static var providerId: String { "anemll-\(deviceSlug)" }

    static func primaryLanIPv4() -> String? {
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let first = ifaddr else { return nil }
        defer { freeifaddrs(ifaddr) }

        var preferred: String?
        var fallback: String?

        var ptr: UnsafeMutablePointer<ifaddrs>? = first
        while let cur = ptr {
            defer { ptr = cur.pointee.ifa_next }
            let flags = Int32(cur.pointee.ifa_flags)
            guard (flags & IFF_UP) != 0,
                  (flags & IFF_RUNNING) != 0,
                  (flags & IFF_LOOPBACK) == 0,
                  let addr = cur.pointee.ifa_addr,
                  addr.pointee.sa_family == UInt8(AF_INET) else {
                continue
            }
            var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            let rc = getnameinfo(
                addr,
                socklen_t(addr.pointee.sa_len),
                &host,
                socklen_t(host.count),
                nil,
                0,
                NI_NUMERICHOST
            )
            guard rc == 0 else { continue }
            let ip = String(cString: host)
            if ip.hasPrefix("169.254.") || ip == "0.0.0.0" { continue }
            let name = String(cString: cur.pointee.ifa_name)
            if name == "en0" {
                preferred = ip
                break
            } else if name.hasPrefix("en") && preferred == nil {
                preferred = ip
            } else if fallback == nil {
                fallback = ip
            }
        }
        return preferred ?? fallback
    }

    static func extractTextContent(_ raw: Any?) -> String {
        if let s = raw as? String { return s }
        if let arr = raw as? [[String: Any]] {
            var parts: [String] = []
            for item in arr {
                if let type = item["type"] as? String {
                    if type == "text", let text = item["text"] as? String {
                        parts.append(text)
                    } else if type == "image_url" || type == "input_image" {
                        parts.append(Qwen4HybridSession.imagePlaceholder)
                    }
                }
            }
            return parts.joined()
        }
        return ""
    }

    /// OpenAI `prediction` field (predicted outputs): bare string, `{"type":"content","content":...}`
    /// with string or text-part array content, or a bare content-part array. Returns "" if absent/unknown.
    static func extractPrediction(_ raw: Any?) -> String {
        if let s = raw as? String { return s }
        if let d = raw as? [String: Any] {
            if let type = (d["type"] as? String)?.lowercased(), type != "content" { return "" }
            return extractTextContent(d["content"])
        }
        if let arr = raw as? [[String: Any]] { return extractTextContent(arr) }
        return ""
    }

    /// Extracts base64 `data:image/...;base64,...` image payloads across OpenAI messages in order.
    static func extractImages(from messages: [[String: Any]]) -> [Data] {
        var images: [Data] = []
        for m in messages {
            guard let arr = m["content"] as? [[String: Any]] else { continue }
            for item in arr {
                guard let type = item["type"] as? String,
                      (type == "image_url" || type == "input_image") else { continue }
                let urlStr: String?
                if let obj = item["image_url"] as? [String: Any] {
                    urlStr = obj["url"] as? String
                } else if let s = item["image_url"] as? String {
                    urlStr = s
                } else {
                    urlStr = item["url"] as? String
                }
                guard let urlStr, urlStr.hasPrefix("data:"),
                      let commaIdx = urlStr.firstIndex(of: ",") else { continue }
                let b64 = String(urlStr[urlStr.index(after: commaIdx)...])
                if let data = Data(base64Encoded: b64, options: .ignoreUnknownCharacters), !data.isEmpty {
                    images.append(data)
                }
            }
        }
        return images
    }

    static func compactJSON(_ obj: Any) -> String {
        guard JSONSerialization.isValidJSONObject(obj),
              let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]),
              let s = String(data: data, encoding: .utf8) else {
            return "{}"
        }
        return s
    }

    /// Detects repeated identical tool-call cycles across trailing assistant turns since the last real user message.
    /// Catches period-1 (`A,A,A`), period-2 (`A,B,A,B`), and period-3 (`A,B,C,A,B,C`) greedy tool loops.
    static func detectRepeatedToolCallLoop(in messages: [[String: Any]]) -> (detected: Bool, period: Int, extraCycles: Int) {
        var sigs: [String] = []
        for m in messages {
            let role = (m["role"] as? String) ?? "user"
            if role == "user" {
                sigs.removeAll(keepingCapacity: true)
            } else if role == "assistant", let toolCalls = m["tool_calls"] as? [[String: Any]], !toolCalls.isEmpty {
                var parts: [String] = []
                parts.reserveCapacity(toolCalls.count)
                for tc in toolCalls {
                    let fn = (tc["function"] as? [String: Any]) ?? [:]
                    let name = (fn["name"] as? String) ?? ""
                    let rawArgs = fn["arguments"]
                    let normArgs: String
                    if let s = rawArgs as? String {
                        if let d = s.data(using: .utf8), let obj = try? JSONSerialization.jsonObject(with: d) {
                            normArgs = compactJSON(obj)
                        } else {
                            normArgs = s.trimmingCharacters(in: .whitespacesAndNewlines)
                        }
                    } else if let rawArgs {
                        normArgs = compactJSON(rawArgs)
                    } else {
                        normArgs = "{}"
                    }
                    parts.append("\(name):\(normArgs)")
                }
                sigs.append(parts.joined(separator: "|"))
            }
        }
        let n = sigs.count
        guard n >= 3 else { return (false, 0, 0) }
        for period in 1...3 {
            let minNeeded = (period == 1) ? 3 : (period * 2)
            guard n >= minNeeded else { continue }
            var matched = 0
            var idx = n - 1
            while idx - period >= 0 && sigs[idx] == sigs[idx - period] {
                matched += 1
                idx -= 1
            }
            let totalTurnsInCycle = matched + period
            if totalTurnsInCycle >= minNeeded {
                let extra = max(0, (totalTurnsInCycle - minNeeded) / period)
                return (true, period, extra)
            }
        }
        return (false, 0, 0)
    }

    /// Context-adaptive deterministic token cap for any single `role: "tool"` message.
    /// Depends ONLY on `maxCtx` (never on current conversation length) so middle-truncated
    /// tool results stay byte-identical across turns and preserve 100% KV-cache prefix reuse.
    static func perToolTokenCap(maxCtx: Int) -> Int {
        max(4096, min(24576, maxCtx / 3))
    }

    /// Deterministically middle-truncates an oversized tool output using its actual BPE density
    /// (`chars / actualTokens`), preserving head (45%) and tail (45%) with a clear notice.
    static func middleTruncateToolText(
        _ text: String,
        maxTokens: Int,
        actualTokens: Int,
        maxCtx: Int
    ) -> String {
        guard actualTokens > maxTokens, maxTokens >= 512 else { return text }
        let totalChars = text.count
        let charsPerTok = Double(totalChars) / Double(max(1, actualTokens))
        let usableToks = max(256, maxTokens - 64)
        let targetChars = max(512, Int(Double(usableToks) * charsPerTok))
        guard totalChars > targetChars else { return text }
        let headChars = max(256, (targetChars * 45) / 100)
        let tailChars = max(256, (targetChars * 45) / 100)
        guard headChars + tailChars < totalChars else { return text }
        let omittedChars = totalChars - headChars - tailChars
        let omittedToks = max(0, actualTokens - maxTokens)
        let ctxK = max(1, maxCtx / 1024)
        let marker = "\n\n[... Anemll Forge Server: truncated \(omittedChars) chars (~\(omittedToks) tokens) from oversized tool output to preserve \(ctxK)K context headroom ...]\n\n"
        return String(text.prefix(headChars)) + marker + String(text.suffix(tailChars))
    }

    static let toolLoopNotice = "\n\n[SYSTEM NOTICE: Loop detected — you have already repeated the exact same tool call(s) multiple times with unchanged results. Do NOT repeat those commands again. Use a different approach or proceed directly to completing the user's request now.]"

    struct ParsedToolCall: Sendable {
        let id: String
        let name: String
        let argumentsJSON: String

        func openAIDict(index: Int? = nil) -> [String: Any] {
            var d: [String: Any] = [
                "id": id,
                "type": "function",
                "function": [
                    "name": name,
                    "arguments": argumentsJSON,
                ],
            ]
            if let index { d["index"] = index }
            return d
        }
    }

    /// Detects Pi's context-compaction summary prompt so thinking is automatically disabled (matches main branch).
    static func isSummaryRequest(_ messages: [[String: Any]]) -> Bool {
        guard let first = messages.first else { return false }
        let role = (first["role"] as? String) ?? ""
        guard role == "system" || role == "developer" else { return false }
        let text = extractTextContent(first["content"]).trimmingCharacters(in: .whitespacesAndNewlines)
        return text.hasPrefix("You are a context summarization assistant")
    }

    /// Computes reasoning token budget from `reasoning_effort` / `thinking_budget` (matches main branch policy).
    static func thinkingBudget(enabled: Bool, effort: String?, explicitBudget: Int?, maxTokens: Int) -> Int {
        guard enabled else { return 0 }
        // Cap thinking at <= 50% of maxTokens (and always reserve >= 4096 tokens when maxTokens > 4096)
        // so high-reasoning coding turns never starve the final HTML/code response.
        let cap = max(256, min(maxTokens / 2, maxTokens - 4096))
        if let explicitBudget {
            return explicitBudget <= 0 ? 0 : min(explicitBudget, cap)
        }
        let raw: Int
        switch (effort ?? "medium").lowercased() {
        case "minimal", "low": raw = 2048
        case "medium":         raw = 6144
        default:               raw = 12288
        }
        return min(raw, cap)
    }

    /// Extracts the template's XML tool calls into OpenAI `tool_calls` (same parser as the streamed path).
    static func parseToolCalls(from text: String, tools: [OrderedJSON]? = nil) -> (cleanedText: String, calls: [ParsedToolCall]) {
        var stream = Qwen4ToolCallStream(tools: tools)
        _ = stream.push(text)
        _ = stream.finish()
        return (stream.content, stream.calls.map { ParsedToolCall(id: $0.id, name: $0.name, argumentsJSON: $0.arguments) })
    }

    static func piProviderJSON(baseURL: String, maxCtx: Int, maxOut: Int) -> String {
        let label = deviceLabel
        let hasVision = ModelWeightsManager.hasVisionAdapter()
        let inputModalities = hasVision ? ["text", "image"] : ["text"]
        let obj: [String: Any] = [
            "name": "Anemll Forge (\(label))",
            "baseUrl": baseURL,
            "api": "openai-completions",
            "apiKey": "local",
            "compat": [
                "supportsStore": false,
                "supportsDeveloperRole": false,
                "supportsReasoningEffort": false,
                "supportsUsageInStreaming": true,
                "maxTokensField": "max_tokens",
                "supportsStrictMode": false,
            ],
            "models": [
                [
                    "id": modelId,
                    "name": "Qwen4-35B-A3B (\(label), \(maxCtx / 1024)K\(hasVision ? ", Vision" : ""))",
                    "reasoning": true,
                    "input": inputModalities,
                    "contextWindow": maxCtx,
                    "maxTokens": max(maxCtx >= 49152 ? 16384 : (maxCtx >= 32768 ? 12288 : 8192), maxOut),
                    "cost": ["input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0],
                    "compat": [
                        "thinkingFormat": "chat-template",
                        "thinkingTokenBudgetField": "thinking_budget",
                        "chatTemplateKwargs": [
                            "enable_thinking": ["$var": "thinking.enabled"],
                            "reasoning_effort": ["$var": "thinking.effort", "omitWhenOff": true],
                            "preserve_thinking": true,
                        ],
                    ],
                ],
            ],
        ]
        guard let data = try? JSONSerialization.data(withJSONObject: [providerId: obj], options: [.prettyPrinted, .sortedKeys]),
              let str = String(data: data, encoding: .utf8) else {
            return "{}"
        }
        return str
    }

    /// One-line shell command that registers/updates `anemll-<device>` in `~/.pi/agent/models.json`
    /// (plus a safe compaction `modelOverrides` entry in `~/.pi/agent/settings.json`) and launches `pi`.
    /// Uses `chr(36)+'var'` (never raw `$var` inside double quotes) so zsh/bash/fish never expand `$var` to `""`.
    static func piQuickConnectCommand(baseURL: String, maxCtx: Int, maxOut: Int) -> String {
        let effMaxOut = max(maxCtx >= 49152 ? 16384 : (maxCtx >= 32768 ? 12288 : 8192), maxOut)
        let label = deviceLabel.replacingOccurrences(of: "'", with: "")
        let resTok = maxCtx >= 65536 ? 16384 : (maxCtx >= 32768 ? 8192 : 4096)
        let keepTok = maxCtx >= 65536 ? 8192 : (maxCtx >= 32768 ? 4096 : 2048)
        let hasVision = ModelWeightsManager.hasVisionAdapter()
        let pyInput = hasVision ? "['text', 'image']" : "['text']"
        let visNameSuffix = hasVision ? ", Vision" : ""
        let py = """
        import json, pathlib; hd = pathlib.Path.home() / '.pi/agent'; hd.mkdir(parents=True, exist_ok=True); p = hd / 'models.json'; d = json.loads(p.read_text()) if p.exists() else {}; v = chr(36) + 'var'; prov = d.setdefault('providers', {}); prov['\(providerId)'] = {'name': 'Anemll Forge (\(label))', 'baseUrl': '\(baseURL)', 'api': 'openai-completions', 'apiKey': 'local', 'compat': {'supportsStore': False, 'supportsDeveloperRole': False, 'supportsReasoningEffort': False, 'supportsUsageInStreaming': True, 'maxTokensField': 'max_tokens', 'supportsStrictMode': False}, 'models': [{'id': '\(modelId)', 'name': 'Qwen4-35B-A3B (\(label), \(maxCtx / 1024)K\(visNameSuffix))', 'reasoning': True, 'input': \(pyInput), 'contextWindow': \(maxCtx), 'maxTokens': \(effMaxOut), 'cost': {'input': 0, 'output': 0, 'cacheRead': 0, 'cacheWrite': 0}, 'compat': {'thinkingFormat': 'chat-template', 'thinkingTokenBudgetField': 'thinking_budget', 'chatTemplateKwargs': {'enable_thinking': {v: 'thinking.enabled'}, 'reasoning_effort': {v: 'thinking.effort', 'omitWhenOff': True}, 'preserve_thinking': True}}}]}; p.write_text(json.dumps(d, indent=2) + '\\n'); sp = hd / 'settings.json'; sd = json.loads(sp.read_text()) if sp.exists() else {}; sd.setdefault('compaction', {}).setdefault('modelOverrides', {})['\(providerId)/\(modelId)'] = {'reserveTokens': \(resTok), 'keepRecentTokens': \(keepTok)}; sp.write_text(json.dumps(sd, indent=2) + '\\n'); print('Updated', p, 'and', sp)
        """
        return "python3 -c \"\(py)\" && pi --provider \(providerId) --model \(modelId)"
    }

    static func piLaunchOnlyCommand() -> String {
        "pi --provider \(providerId) --model \(modelId)"
    }

    static func curlQuickTestCommand(baseURL: String) -> String {
        "curl -s \(baseURL)/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"\(modelId)\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello in one sentence.\"}],\"max_tokens\":64}'"
    }
}

// MARK: - HTTP Request Framing

private struct RawHTTPRequest: Sendable {
    let method: String
    let path: String
    let headers: [String: String]
    let body: Data
}

private enum HTTPFrameResult {
    case incomplete
    case complete(RawHTTPRequest)
    case invalid(String)
}

private func parseHTTPRequestFrame(_ buffer: Data) -> HTTPFrameResult {
    let sep = Data([0x0D, 0x0A, 0x0D, 0x0A]) // \r\n\r\n
    guard let range = buffer.range(of: sep) else {
        if buffer.count > 65_536 { return .invalid("Header too large") }
        return .incomplete
    }
    let headerData = buffer[..<range.lowerBound]
    guard let headerStr = String(data: headerData, encoding: .utf8) else {
        return .invalid("Malformed header encoding")
    }
    let lines = headerStr.components(separatedBy: "\r\n")
    guard let reqLine = lines.first else { return .invalid("Empty request line") }
    let parts = reqLine.split(separator: " ", omittingEmptySubsequences: true)
    guard parts.count >= 2 else { return .invalid("Invalid request line") }
    let method = String(parts[0]).uppercased()
    let rawTarget = String(parts[1])
    let path = rawTarget.split(separator: "?", maxSplits: 1).first.map(String.init) ?? rawTarget

    var headers: [String: String] = [:]
    for line in lines.dropFirst() {
        guard let colon = line.firstIndex(of: ":") else { continue }
        let k = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
        let v = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        headers[k] = v
    }

    let bodyStart = range.upperBound
    let bodySlice = buffer[bodyStart...]

    if let te = headers["transfer-encoding"]?.lowercased(), te.contains("chunked") {
        // Decode HTTP/1.1 chunked body
        var decoded = Data()
        var idx = bodySlice.startIndex
        let crlf = Data([0x0D, 0x0A])
        while true {
            guard let lineEnd = bodySlice[idx...].range(of: crlf) else { return .incomplete }
            guard let sizeStr = String(data: bodySlice[idx..<lineEnd.lowerBound], encoding: .ascii)?
                .split(separator: ";").first?
                .trimmingCharacters(in: .whitespaces),
                  let chunkSize = Int(sizeStr, radix: 16), chunkSize >= 0 else {
                return .invalid("Invalid chunked size")
            }
            let dataStart = lineEnd.upperBound
            if chunkSize == 0 {
                // Need trailing CRLF after 0\r\n
                if bodySlice.distance(from: dataStart, to: bodySlice.endIndex) < 2 { return .incomplete }
                return .complete(RawHTTPRequest(method: method, path: path, headers: headers, body: decoded))
            }
            if bodySlice.distance(from: dataStart, to: bodySlice.endIndex) < chunkSize + 2 {
                return .incomplete
            }
            let dataEnd = bodySlice.index(dataStart, offsetBy: chunkSize)
            decoded.append(bodySlice[dataStart..<dataEnd])
            idx = bodySlice.index(dataEnd, offsetBy: 2)
        }
    }

    let contentLength = Int(headers["content-length"] ?? "0") ?? 0
    if contentLength < 0 || contentLength > 64 * 1024 * 1024 {
        return .invalid("Invalid Content-Length")
    }
    if bodySlice.count < contentLength {
        return .incomplete
    }
    let body = Data(bodySlice.prefix(contentLength))
    return .complete(RawHTTPRequest(method: method, path: path, headers: headers, body: body))
}

// MARK: - Streaming <think> & <tool_call> Classifier (Live Incremental Tool-Call Argument Streaming)

private struct StreamedToolCallDelta: Sendable {
    let index: Int
    let id: String?
    let name: String?
    let argumentsDelta: String

    func openAIDict() -> [String: Any] {
        var fn: [String: Any] = ["arguments": argumentsDelta]
        if let name { fn["name"] = name }
        var d: [String: Any] = ["index": index, "function": fn]
        if let id {
            d["id"] = id
            d["type"] = "function"
        }
        return d
    }
}

private final class StreamingOutputSplitter: @unchecked Sendable {
    private let lock = NSLock()
    private var inThink: Bool
    private let bufferToolCalls: Bool
    private var toolStream: Qwen4ToolCallStream
    private var pending = ""
    private var plainContent = ""
    private var reasoningAccum = ""

    init(startsInThink: Bool, bufferToolCalls: Bool, tools: [OrderedJSON]? = nil) {
        self.inThink = startsInThink
        self.bufferToolCalls = bufferToolCalls
        self.toolStream = Qwen4ToolCallStream(tools: tools)
    }

    var accumulatedContent: String {
        lock.lock()
        defer { lock.unlock() }
        return bufferToolCalls ? toolStream.content : plainContent
    }

    var accumulatedReasoning: String {
        lock.lock()
        defer { lock.unlock() }
        return reasoningAccum
    }

    var parsedToolCalls: [OpenAIServerHelpers.ParsedToolCall] {
        lock.lock()
        defer { lock.unlock() }
        return toolStream.completeCalls.map { .init(id: $0.id, name: $0.name, argumentsJSON: $0.arguments) }
    }

    var streamedToolCallCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return toolStream.calls.count
    }

    /// Generation stopped inside a tool call: report `length`, so that clients do not run it.
    var toolCallCutOff: Bool {
        lock.lock()
        defer { lock.unlock() }
        return toolStream.cutOff
    }

    func push(_ text: String) -> (reasoning: String, content: String, toolDeltas: [StreamedToolCallDelta]) {
        lock.lock()
        defer { lock.unlock() }
        pending += text
        var outReasoning = ""
        if inThink {
            if let closeRange = pending.range(of: "</think>") {
                outReasoning = String(pending[..<closeRange.lowerBound])
                pending = String(pending[closeRange.upperBound...])
                inThink = false
            } else {
                let hold = Self.partialSuffixMatch(pending, tag: "</think>")
                let cut = pending.index(pending.endIndex, offsetBy: -hold)
                outReasoning = String(pending[..<cut])
                pending = String(pending[cut...])
            }
        }
        reasoningAccum += outReasoning
        guard !inThink else { return (outReasoning, "", []) }
        let chunk = pending
        pending = ""
        guard bufferToolCalls else {
            plainContent += chunk
            return (outReasoning, chunk, [])
        }
        let out = toolStream.push(chunk)
        return (outReasoning, out.content, out.deltas.map(Self.delta))
    }

    func finish(truncated: Bool) -> (reasoning: String, content: String, toolDeltas: [StreamedToolCallDelta]) {
        lock.lock()
        defer { lock.unlock() }
        let tail = pending
        pending = ""
        if inThink {
            reasoningAccum += tail
            return (tail, "", [])
        }
        guard bufferToolCalls else {
            plainContent += tail
            return ("", tail, [])
        }
        let first = toolStream.push(tail)
        let last = toolStream.finish(truncated: truncated)
        return ("", first.content + last.content, (first.deltas + last.deltas).map(Self.delta))
    }

    private static func delta(_ d: Qwen4ToolDelta) -> StreamedToolCallDelta {
        StreamedToolCallDelta(index: d.index, id: d.id, name: d.name, argumentsDelta: d.argumentsDelta)
    }

    private static func partialSuffixMatch(_ text: String, tag: String) -> Int {
        let maxCheck = min(text.count, tag.count - 1)
        guard maxCheck > 0 else { return 0 }
        for len in stride(from: maxCheck, through: 1, by: -1) {
            if text.hasSuffix(String(tag.prefix(len))) {
                return len
            }
        }
        return 0
    }
}

// MARK: - Anemll Local OpenAI Server Controller

@MainActor
final class AnemllServerController: ObservableObject {
    @Published var isServerMode: Bool = UserDefaults.standard.bool(forKey: "q4_server_mode_enabled")
    @Published var isListening: Bool = false
    @Published var port: Int = {
        let saved = UserDefaults.standard.integer(forKey: "q4_server_port")
        return (1024...65535).contains(saved) ? saved : 8081
    }()
    @Published var allowLanAccess: Bool = {
        if UserDefaults.standard.object(forKey: "q4_server_lan_v2") != nil {
            return UserDefaults.standard.bool(forKey: "q4_server_lan_v2")
        }
        return true // Default ON across macOS, iPadOS, and iOS; retained across relaunches
    }()
    @Published var preventSleep: Bool = {
        if UserDefaults.standard.object(forKey: "q4_server_prevent_sleep") != nil {
            return UserDefaults.standard.bool(forKey: "q4_server_prevent_sleep")
        }
        return true // Default ON in Server Mode; retained across relaunches
    }()
    @Published var samplingEnabled: Bool = SamplingParams.isEnabled   // default OFF: every request is greedy
    private var ignoredTemperature: Double?
    @Published var statusLine: String = "Server stopped"
    @Published var lastError: String? = nil
    @Published var lanIPv4: String? = OpenAIServerHelpers.primaryLanIPv4()
    @Published var activeRequests: Int = 0
    @Published var totalRequests: Int = 0
    @Published var lastPrefillTps: Double = 0
    @Published var lastDecodeTps: Double = 0
    @Published var isPrefilling: Bool = false
    @Published var prefillDoneTokens: Int = 0
    @Published var prefillTotalTokens: Int = 0
    @Published var prefillChunkIndex: Int = 0
    @Published var prefillTotalChunks: Int = 0
    @Published var liveDecodeTokens: Int = 0
    @Published var activeActivityLine: String = ""
    @Published var recentLogs: [ServerRequestLogEntry] = []

    private struct HealthState: Sendable {
        var position: Int = 0
        var prefillStartedAt: CFAbsoluteTime = 0
        var decodeStartedAt: CFAbsoluteTime = 0
        var lastPrefillTokens: Int = 0
        var lastPrefillSeconds: Double = 0
        var lastPrefillTps: Double = 0
        var lastPrefillCached: Int = 0
        var hasPrefillStats: Bool = false
        var prefillLiveActive: Bool = false
        var prefillLiveDone: Int = 0
        var prefillLiveTotal: Int = 0
        var prefillLiveChunk: Int = 0
        var prefillLiveTotalChunks: Int = 0
        var prefillLiveTps: Double = 0
        var lastDecodeTokens: Int = 0
        var lastDecodeSeconds: Double = 0
        var lastDecodeTps: Double = 0
        var lastDecodeCycles: Int = 0
        var lastDecodeTokPerCall: Double = 0
        var lastDecodeSlruHitPct: Double = 0
        var lastDecodeFinishReason: String = ""
        var lastDecodeProfile: Qwen4HybridSession.DecodeCycleProfile? = nil
        var hasDecodeStats: Bool = false
        var decodeLiveActive: Bool = false
        var decodeLiveTokens: Int = 0
        var decodeLiveSeconds: Double = 0
        var decodeLiveTps: Double = 0
    }

    private let healthState = OSAllocatedUnfairLock(initialState: HealthState())

    private var listener: NWListener?
    private var idleTpsClearTask: Task<Void, Never>?
    private let listenerQueue = DispatchQueue(label: "com.anemll.forge.server", qos: .userInitiated)
    private let inferenceGate = AsyncSerialGate()
    private var activeConnections: [ObjectIdentifier: NWConnection] = [:]
    private weak var boundViewModel: HybridChatViewModel?
    private var inferenceActivityToken: NSObjectProtocol?
    #if os(macOS)
    private var activityToken: NSObjectProtocol?
    #endif

    var localhostBaseURL: String {
        "http://127.0.0.1:\(port)/v1"
    }

    var lanBaseURL: String? {
        guard let ip = lanIPv4, !ip.isEmpty else { return nil }
        return "http://\(ip):\(port)/v1"
    }

    var primaryConnectBaseURL: String {
        #if os(macOS)
        return allowLanAccess ? (lanBaseURL ?? localhostBaseURL) : localhostBaseURL
        #else
        return lanBaseURL ?? localhostBaseURL
        #endif
    }

    func bind(viewModel: HybridChatViewModel) {
        boundViewModel = viewModel
        #if os(iOS)
        OpenAIServerHelpers.configureDeviceLabel(UIDevice.current.name)
        #else
        OpenAIServerHelpers.configureDeviceLabel(ProcessInfo.processInfo.hostName)
        #endif
    }

    func refreshNetworkInfo() {
        lanIPv4 = OpenAIServerHelpers.primaryLanIPv4()
    }

    func enterServerMode(viewModel: HybridChatViewModel) {
        boundViewModel = viewModel
        isServerMode = true
        UserDefaults.standard.set(true, forKey: "q4_server_mode_enabled")
        refreshNetworkInfo()
        if !viewModel.isLoaded && !viewModel.isLoading && ModelWeightsManager.hasAllRequiredWeights() {
            viewModel.boot()
        }
        if !isListening {
            start()
        }
    }

    func exitServerMode() {
        stop()
        isServerMode = false
        UserDefaults.standard.set(false, forKey: "q4_server_mode_enabled")
    }

    func setSampling(_ enabled: Bool) {
        UserDefaults.standard.set(enabled, forKey: SamplingParams.enabledKey)
        samplingEnabled = SamplingParams.isEnabled   // a launch argument or environment variable still wins: show what applies
        ignoredTemperature = nil
    }

    /// Agents send the same temperature with every request: log it when it changes, not every time.
    private func noteIgnoredTemperature(_ t: Double) {
        guard ignoredTemperature != t else { return }
        ignoredTemperature = t
        appendLog(method: "INFO", path: "/v1/chat/completions", status: 200,
                  summary: "Client asked for temperature \(t): ignored, sampling is off (Server Mode > Follow Client Temperature)")
    }

    func setPreventSleep(_ enabled: Bool) {
        preventSleep = enabled
        UserDefaults.standard.set(enabled, forKey: "q4_server_prevent_sleep")
        applySleepAssertion(active: listener != nil)
    }

    private func applySleepAssertion(active: Bool) {
        let keepAwake = active && preventSleep
        PlatformApp.setIdleTimerDisabled(keepAwake)
        #if os(macOS)
        if let tok = activityToken {
            ProcessInfo.processInfo.endActivity(tok)
            activityToken = nil
        }
        if active {
            let opts: ProcessInfo.ActivityOptions = keepAwake
                ? [.idleSystemSleepDisabled, .idleDisplaySleepDisabled, .latencyCritical]
                : [.userInitiatedAllowingIdleSystemSleep, .latencyCritical]
            activityToken = ProcessInfo.processInfo.beginActivity(
                options: opts,
                reason: keepAwake
                    ? "Anemll Forge Server Mode (Prevent Sleep)"
                    : "Anemll Forge Local OpenAI Server"
            )
        }
        #endif
    }

    func updateConfig(port newPort: Int, allowLan: Bool) {
        let clamped = max(1024, min(65535, newPort))
        let changed = (clamped != port) || (allowLan != allowLanAccess)
        port = clamped
        allowLanAccess = allowLan
        UserDefaults.standard.set(clamped, forKey: "q4_server_port")
        UserDefaults.standard.set(allowLan, forKey: "q4_server_lan_v2")
        refreshNetworkInfo()
        if changed && isListening {
            stop()
            start()
        }
    }

    func start() {
        stop()
        lastError = nil
        refreshNetworkInfo()

        guard let nwPort = NWEndpoint.Port(rawValue: UInt16(port)) else {
            lastError = "Invalid port \(port)"
            statusLine = "Invalid port"
            return
        }

        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        if !allowLanAccess {
            params.requiredLocalEndpoint = NWEndpoint.hostPort(host: .ipv4(.loopback), port: nwPort)
        }

        do {
            let newListener: NWListener
            if allowLanAccess {
                newListener = try NWListener(using: params, on: nwPort)
                // Advertising Bonjour triggers the iOS/iPadOS Local Network permission dialog cleanly
                // and allows clients to discover the server on LAN.
                #if os(iOS)
                let hostTag = UIDevice.current.name
                #else
                let hostTag = ProcessInfo.processInfo.hostName.replacingOccurrences(of: ".local", with: "")
                #endif
                newListener.service = NWListener.Service(
                    name: "Anemll Forge (\(hostTag))",
                    type: "_anemll-forge._tcp"
                )
            } else {
                newListener = try NWListener(using: params)
            }

            newListener.stateUpdateHandler = { [weak self] state in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    switch state {
                    case .ready:
                        self.isListening = true
                        self.lastError = nil
                        self.refreshNetworkInfo()
                        let bindDesc = self.allowLanAccess ? "0.0.0.0:\(self.port) (LAN)" : "127.0.0.1:\(self.port) (Localhost)"
                        self.statusLine = "Listening on \(bindDesc)"
                        self.appendLog(method: "SYS", path: "/server", status: 200, summary: "Started on \(bindDesc)")
                    case .waiting(let err):
                        self.isListening = false
                        self.lastError = "Network waiting: \(err.localizedDescription)"
                        self.statusLine = "Waiting for network permission..."
                    case .failed(let err):
                        self.isListening = false
                        self.lastError = "Listener failed: \(err.localizedDescription)"
                        self.statusLine = "Server failed"
                        self.appendLog(method: "ERR", path: "/server", status: 500, summary: err.localizedDescription)
                    case .cancelled:
                        self.isListening = false
                        self.statusLine = "Server stopped"
                    default:
                        break
                    }
                }
            }

            newListener.newConnectionHandler = { [weak self] conn in
                Task { @MainActor [weak self] in
                    self?.handleNewConnection(conn)
                }
            }

            newListener.start(queue: listenerQueue)
            listener = newListener
            statusLine = "Starting on port \(port)..."
            applySleepAssertion(active: true)
        } catch {
            lastError = "Could not bind port \(port): \(error.localizedDescription)"
            statusLine = "Bind failed"
        }
    }

    func stop() {
        listener?.cancel()
        listener = nil
        for (_, conn) in activeConnections {
            conn.cancel()
        }
        activeConnections.removeAll()
        isListening = false
        statusLine = "Server stopped"
        if let tok = inferenceActivityToken {
            ProcessInfo.processInfo.endActivity(tok)
            inferenceActivityToken = nil
        }
        applySleepAssertion(active: false)
    }

    private func appendLog(method: String, path: String, status: Int, summary: String) {
        recentLogs.insert(
            ServerRequestLogEntry(timestamp: Date(), method: method, path: path, statusCode: status, summary: summary),
            at: 0
        )
        if recentLogs.count > 40 {
            recentLogs.removeLast(recentLogs.count - 40)
        }
    }

    private func beginServerRequest() {
        idleTpsClearTask?.cancel()
        idleTpsClearTask = nil
        let now = CFAbsoluteTimeGetCurrent()
        healthState.withLock { st in
            st.prefillStartedAt = now
            st.decodeStartedAt = 0
            st.prefillLiveActive = true
            st.prefillLiveDone = 0
            st.prefillLiveTotal = 0
            st.prefillLiveChunk = 0
            st.prefillLiveTotalChunks = 0
            st.prefillLiveTps = 0
            st.decodeLiveActive = false
            st.decodeLiveTokens = 0
            st.decodeLiveSeconds = 0
            st.decodeLiveTps = 0
        }
        activeRequests += 1
        totalRequests += 1
        if inferenceActivityToken == nil {
            inferenceActivityToken = ProcessInfo.processInfo.beginActivity(
                options: [.userInitiated, .latencyCritical],
                reason: "Anemll Forge Server Inference"
            )
        }
        isPrefilling = true
        prefillDoneTokens = 0
        prefillTotalTokens = 0
        prefillChunkIndex = 0
        prefillTotalChunks = 0
        liveDecodeTokens = 0
        activeActivityLine = "Preparing request..."
        boundViewModel?.isGenerating = true
        boundViewModel?.isPrefilling = true
        boundViewModel?.prefillDoneTokens = 0
        boundViewModel?.prefillTotalTokens = 0
        boundViewModel?.prefillChunkIndex = 0
        boundViewModel?.prefillTotalChunks = 0
        boundViewModel?.statusText = "Server: preparing request..."
    }

    private func updatePrefillProgress(_ p: PrefillProgress, liveCtx: Int) {
        healthState.withLock { st in
            st.position = liveCtx
            st.prefillLiveActive = true
            st.prefillLiveDone = p.doneTokens
            st.prefillLiveTotal = p.totalTokens
            st.prefillLiveChunk = p.chunkIndex
            st.prefillLiveTotalChunks = p.totalChunks
            st.prefillLiveTps = p.tps
        }
        isPrefilling = true
        prefillDoneTokens = p.doneTokens
        prefillTotalTokens = p.totalTokens
        prefillChunkIndex = p.chunkIndex
        prefillTotalChunks = p.totalChunks
        if p.tps > 0 {
            lastPrefillTps = p.tps
            boundViewModel?.prefillTps = p.tps
        }
        boundViewModel?.isPrefilling = true
        boundViewModel?.prefillDoneTokens = p.doneTokens
        boundViewModel?.prefillTotalTokens = p.totalTokens
        boundViewModel?.prefillChunkIndex = p.chunkIndex
        boundViewModel?.prefillTotalChunks = p.totalChunks
        boundViewModel?.currentCtxPos = liveCtx
        boundViewModel?.aneCalls = p.aneCalls
        boundViewModel?.ramGB = hybridPhysFootprintMBPublic() / 1000.0
        boundViewModel?.thermal = hybridThermalStrPublic()

        let chunkTag = p.totalChunks > 1 ? " · chunk \(p.chunkIndex)/\(p.totalChunks)" : ""
        let line: String
        if p.tps > 0 {
            line = String(format: "Prefilling %d / %d tok (%.0f t/s)%@...", p.doneTokens, p.totalTokens, p.tps, chunkTag)
        } else {
            line = "Prefilling \(p.doneTokens) / \(p.totalTokens) tok\(chunkTag)..."
        }
        activeActivityLine = line
        boundViewModel?.statusText = line
    }

    private func finishPrefill(prefilledTokens: Int, reusedTokens: Int, preSec: Double, preTps: Double, ctxUsed: Int) {
        let now = CFAbsoluteTimeGetCurrent()
        healthState.withLock { st in
            st.position = ctxUsed
            st.prefillLiveActive = false
            st.hasPrefillStats = true
            st.lastPrefillTokens = prefilledTokens
            st.lastPrefillSeconds = preSec
            st.lastPrefillTps = preTps
            st.lastPrefillCached = reusedTokens
            st.decodeStartedAt = now
            st.decodeLiveActive = true
            st.decodeLiveTokens = 0
            st.decodeLiveSeconds = 0
            st.decodeLiveTps = 0
        }
        isPrefilling = false
        prefillDoneTokens = prefilledTokens
        prefillTotalTokens = prefilledTokens
        lastPrefillTps = preTps
        boundViewModel?.isPrefilling = false
        boundViewModel?.prefillDoneTokens = prefilledTokens
        boundViewModel?.prefillTotalTokens = prefilledTokens
        boundViewModel?.coreAiRecompileNotice = nil
        boundViewModel?.prefillTps = preTps
        boundViewModel?.currentCtxPos = ctxUsed
        if let sess = boundViewModel?.activeSession {
            boundViewModel?.aneCalls = sess.liveAneCallsLock.withLock { $0 }
            boundViewModel?.aneShExpActive = sess.liveShExpStateLock.withLock { $0.active }
        }
        boundViewModel?.ramGB = hybridPhysFootprintMBPublic() / 1000.0
        boundViewModel?.thermal = hybridThermalStrPublic()
        let line = String(format: "Generating · Prefill %d tok @ %.0f t/s", prefilledTokens, preTps)
        activeActivityLine = line
        boundViewModel?.statusText = line
    }

    private func updateDecodeProgress(decTps: Double, ctxUsed: Int, hitPct: Double, tokPerCyc: Double, genCount: Int) {
        let now = CFAbsoluteTimeGetCurrent()
        healthState.withLock { st in
            st.position = ctxUsed
            st.prefillLiveActive = false
            st.decodeLiveActive = true
            st.decodeLiveTokens = genCount
            st.decodeLiveSeconds = st.decodeStartedAt > 0 ? max(0, now - st.decodeStartedAt) : 0
            st.decodeLiveTps = decTps
        }
        isPrefilling = false
        lastDecodeTps = decTps
        liveDecodeTokens = genCount
        boundViewModel?.isPrefilling = false
        boundViewModel?.decodeTps = decTps
        boundViewModel?.currentCtxPos = ctxUsed
        boundViewModel?.slruHitPct = hitPct
        boundViewModel?.mtpTokPerCyc = tokPerCyc
        var shTag = ""
        if let sess = boundViewModel?.activeSession {
            boundViewModel?.aneCalls = sess.liveAneCallsLock.withLock { $0 }
            let shState = sess.liveShExpStateLock.withLock { $0 }
            boundViewModel?.aneShExpActive = shState.active
            if shState.mode != "off" {
                shTag = shState.active ? " · ANE 40L" : " · GPU burst"
            }
        }
        boundViewModel?.ramGB = hybridPhysFootprintMBPublic() / 1000.0
        boundViewModel?.thermal = hybridThermalStrPublic()
        let line = String(format: "Generating · %.1f t/s · %d tok%@", decTps, genCount, shTag)
        activeActivityLine = line
        boundViewModel?.statusText = line
    }

    private func recordTurnCompletion(_ res: Qwen4HybridSession.ServerTurnResult, finishReason: String) {
        healthState.withLock { st in
            st.position = res.ctxUsed
            st.prefillLiveActive = false
            st.decodeLiveActive = false
            st.hasPrefillStats = true
            st.lastPrefillTokens = res.prefilledTokens
            st.lastPrefillSeconds = res.prefillSeconds
            st.lastPrefillTps = res.prefillTps
            st.lastPrefillCached = res.reusedTokens
            st.hasDecodeStats = true
            st.lastDecodeTokens = res.completionTokens
            st.lastDecodeSeconds = res.decodeSeconds
            st.lastDecodeTps = res.decodeTps
            st.lastDecodeCycles = res.decodeCycles
            st.lastDecodeTokPerCall = res.mtpTokPerCyc
            st.lastDecodeSlruHitPct = res.slruHitPct
            st.lastDecodeFinishReason = finishReason
            st.lastDecodeProfile = res.cycleProfile
        }
    }

    private func endServerRequest() {
        healthState.withLock { st in
            st.prefillLiveActive = false
            st.decodeLiveActive = false
        }
        activeRequests = max(0, activeRequests - 1)
        isPrefilling = false
        if activeRequests == 0 {
            if let tok = inferenceActivityToken {
                ProcessInfo.processInfo.endActivity(tok)
                inferenceActivityToken = nil
            }
            activeActivityLine = ""
            boundViewModel?.isGenerating = false
            boundViewModel?.isPrefilling = false
            boundViewModel?.coreAiRecompileNotice = nil
            if let sess = boundViewModel?.activeSession {
                boundViewModel?.aneCalls = sess.liveAneCallsLock.withLock { $0 }
                boundViewModel?.aneShExpActive = sess.liveShExpStateLock.withLock { $0.active }
            }
            boundViewModel?.ramGB = hybridPhysFootprintMBPublic() / 1000.0
            boundViewModel?.thermal = hybridThermalStrPublic()
            if isListening {
                boundViewModel?.statusText = "Server listening on :\(port) · \(OpenAIServerHelpers.deviceLabel)"
            }
            // Clear stale decode/prefill TPS tiles after 6s of inactivity so idle server clearly shows 0.0.
            idleTpsClearTask?.cancel()
            idleTpsClearTask = Task { @MainActor [weak self] in
                try? await Task.sleep(nanoseconds: 6_000_000_000)
                guard let self, !Task.isCancelled, self.activeRequests == 0 else { return }
                self.lastDecodeTps = 0
                self.lastPrefillTps = 0
                self.boundViewModel?.decodeTps = 0
                self.boundViewModel?.prefillTps = 0
            }
        }
    }

    private func handleNewConnection(_ conn: NWConnection) {
        let key = ObjectIdentifier(conn)
        activeConnections[key] = conn
        let cancelToken = ServerCancelToken()

        conn.stateUpdateHandler = { [weak self] state in
            switch state {
            case .failed, .cancelled:
                cancelToken.cancel()
                Task { @MainActor [weak self] in
                    self?.activeConnections.removeValue(forKey: key)
                }
            default:
                break
            }
        }
        conn.start(queue: listenerQueue)
        receiveHTTPRequest(on: conn, buffer: Data(), cancelToken: cancelToken)
    }

    private nonisolated func receiveHTTPRequest(on conn: NWConnection, buffer: Data, cancelToken: ServerCancelToken) {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { [weak self] data, _, isComplete, error in
            guard let self else {
                conn.cancel()
                return
            }
            if let error {
                _ = error
                cancelToken.cancel()
                conn.cancel()
                return
            }
            var acc = buffer
            if let data, !data.isEmpty {
                acc.append(data)
            }
            switch parseHTTPRequestFrame(acc) {
            case .incomplete:
                if isComplete {
                    conn.cancel()
                } else {
                    self.receiveHTTPRequest(on: conn, buffer: acc, cancelToken: cancelToken)
                }
            case .invalid(let msg):
                self.sendJSON(conn: conn, status: 400, statusText: "Bad Request", obj: ["error": ["message": msg, "type": "invalid_request_error"]])
            case .complete(let req):
                Task(priority: .high) {
                    await self.dispatchHTTPRequest(req, conn: conn, cancelToken: cancelToken)
                }
            }
        }
    }

    private nonisolated func sendRaw(_ conn: NWConnection, data: Data, closeAfter: Bool = false) async {
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            conn.send(content: data, completion: .contentProcessed { _ in
                if closeAfter { conn.cancel() }
                cont.resume()
            })
        }
    }

    private nonisolated func sendJSON(conn: NWConnection, status: Int, statusText: String, obj: [String: Any]) {
        let body = (try? JSONSerialization.data(withJSONObject: obj, options: [])) ?? Data("{}".utf8)
        let header = "HTTP/1.1 \(status) \(statusText)\r\n"
            + "Content-Type: application/json; charset=utf-8\r\n"
            + "Content-Length: \(body.count)\r\n"
            + "Access-Control-Allow-Origin: *\r\n"
            + "Access-Control-Allow-Headers: *\r\n"
            + "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            + "Connection: close\r\n\r\n"
        var packet = Data(header.utf8)
        packet.append(body)
        conn.send(content: packet, completion: .contentProcessed { _ in
            conn.cancel()
        })
    }

    private nonisolated func dispatchHTTPRequest(_ req: RawHTTPRequest, conn: NWConnection, cancelToken: ServerCancelToken) async {
        if req.method == "OPTIONS" {
            let resp = "HTTP/1.1 204 No Content\r\n"
                + "Access-Control-Allow-Origin: *\r\n"
                + "Access-Control-Allow-Headers: *\r\n"
                + "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                + "Content-Length: 0\r\n"
                + "Connection: close\r\n\r\n"
            await sendRaw(conn, data: Data(resp.utf8), closeAfter: true)
            return
        }

        let snapshot = await MainActor.run { () -> (session: Qwen4HybridSession?, maxCtx: Int, defaultThink: Bool, isLoading: Bool, busy: Bool) in
            let vm = self.boundViewModel
            let defaultThink = (vm?.thinkingLevel ?? .off) != .off
            return (vm?.activeSession, vm?.maxContextTokens ?? 16384, defaultThink, vm?.isLoading ?? false, self.activeRequests > 0)
        }

        let normPath = req.path.count > 1 && req.path.hasSuffix("/") ? String(req.path.dropLast()) : req.path

        if req.method == "GET" && (normPath == "/health" || normPath == "/v1/health" || normPath == "/") {
            let hw = HardwareProfile.current()
            let statusStr = snapshot.session != nil ? "ok" : (snapshot.isLoading ? "loading" : "unloaded")
            let hs = healthState.withLock { $0 }
            let livePos = hs.position > 0 ? hs.position : (await MainActor.run { self.boundViewModel?.currentCtxPos ?? 0 })
            let prefillObj: Any = hs.hasPrefillStats ? [
                "tokens": hs.lastPrefillTokens,
                "seconds": (hs.lastPrefillSeconds * 1000).rounded() / 1000,
                "tokens_per_second": (hs.lastPrefillTps * 100).rounded() / 100,
                "cached_tokens": hs.lastPrefillCached,
            ] : NSNull()
            let prefillLiveObj: Any = hs.prefillLiveActive ? [
                "active": true,
                "done_tokens": hs.prefillLiveDone,
                "total_tokens": hs.prefillLiveTotal,
                "chunk": hs.prefillLiveChunk,
                "total_chunks": hs.prefillLiveTotalChunks,
                "seconds": hs.prefillStartedAt > 0 ? ((CFAbsoluteTimeGetCurrent() - hs.prefillStartedAt) * 1000).rounded() / 1000 : 0.0,
                "tokens_per_second": (hs.prefillLiveTps * 100).rounded() / 100,
            ] : NSNull()
            var decodeDict: [String: Any] = [
                "tokens": hs.lastDecodeTokens,
                "seconds": (hs.lastDecodeSeconds * 1000).rounded() / 1000,
                "tokens_per_second": (hs.lastDecodeTps * 100).rounded() / 100,
                "cycles": hs.lastDecodeCycles,
                "tokens_per_call": (hs.lastDecodeTokPerCall * 100).rounded() / 100,
                "slru_hit_percent": (hs.lastDecodeSlruHitPct * 10).rounded() / 10,
                "finish_reason": hs.lastDecodeFinishReason,
            ]
            if let prof = hs.lastDecodeProfile {
                decodeDict["ms_per_cycle"] = prof.jsonDict()
            }
            let decodeObj: Any = hs.hasDecodeStats ? decodeDict : NSNull()
            var decodeLiveDict: [String: Any] = [
                "active": true,
                "tokens": hs.decodeLiveTokens,
                "seconds": (hs.decodeLiveSeconds * 1000).rounded() / 1000,
                "tokens_per_second": (hs.decodeLiveTps * 100).rounded() / 100,
            ]
            if let liveProf = snapshot.session?.liveDecodeProfileLock.withLock({ $0 }) {
                decodeLiveDict["recent_ms_per_cycle"] = liveProf.jsonDict()
            }
            let decodeLiveObj: Any = hs.decodeLiveActive ? decodeLiveDict : NSNull()
            let appVersion = (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "0.2.6"
            let kvFmtStr: String
            let slruInfo: (filled: Int, active: Int, total: Int)
            let memInfo: (expertsMiB: Double, denseMiB: Double, allResident: Bool, mmapDirect: Bool)
            if let sess = snapshot.session {
                kvFmtStr = sess.kvCacheFormat.rawValue
                slruInfo = await sess.getSlruFillInfo()
                memInfo = await sess.getModelMemInfo()
            } else {
                kvFmtStr = "fp16"
                slruInfo = (0, 0, 0)
                memInfo = (0, 0, false, false)
            }
            let compMem = hybridCompressedMemMBPublic()
            let ramGB = (hybridPhysFootprintMBPublic() / 1000.0 * 100.0).rounded() / 100.0
            let availMB = hybridAvailMemMBPublic().rounded()
            let wiredPct = (q4h_m4_system_wired_frac() * 1000.0).rounded() / 10.0
            let thermalStr = hybridThermalStrPublic()
            let spinUsEnv = getenv("Q4H_SPIN_US").flatMap { Int(String(cString: $0)) } ?? -1
            let paceMsEnv = getenv("Q4H_DECODE_PACE_MS").flatMap { Int(String(cString: $0)) } ?? 0
            let shState = snapshot.session?.liveShExpStateLock.withLock { $0 } ?? (active: false, mode: "off", switches: 0, budgetSec: 0.0, allowedBurstSec: 0.0, zone: "static")
            let shReason = snapshot.session?.liveShExpReasonLock.withLock { $0 } ?? "init"
            let aneShExpActive = shState.active
            let liveBackendSummary: String = {
                let base = hw.shortProfileSummary
                if snapshot.session == nil { return base }
                let targetSh: String
                if shState.mode != "off" {
                    targetSh = aneShExpActive ? "Adaptive ShExp (ANE 40L)" : "Adaptive ShExp (GPU)"
                } else {
                    targetSh = aneShExpActive ? "40L ANE ShExp" : "GPU ShExp"
                }
                return base
                    .replacingOccurrences(of: "Adaptive GPU→ANE 40L ShExp", with: targetSh)
                    .replacingOccurrences(of: "40L ANE ShExp", with: targetSh)
                    .replacingOccurrences(of: "GPU ShExp", with: targetSh)
            }()
            sendJSON(conn: conn, status: 200, statusText: "OK", obj: [
                "status": statusStr,
                "model": OpenAIServerHelpers.modelId,
                "model_release": "qwen4-35b-a3b-v\(appVersion)",
                "backend": liveBackendSummary,
                "spin_us": spinUsEnv,
                "pace_ms": paceMsEnv,
                "ane_shexp": aneShExpActive,
                "adaptive_shexp": shState.mode,
                "shexp_zone": shState.zone,
                "shexp_reason": shReason,
                "shexp_switches": shState.switches,
                "gpu_budget_sec": (shState.budgetSec * 10.0).rounded() / 10.0,
                "allowed_burst_sec": (shState.allowedBurstSec * 10.0).rounded() / 10.0,
                "context": snapshot.maxCtx,
                "ctx": snapshot.maxCtx,
                "active_context_entry": snapshot.maxCtx,
                "position": livePos,
                "busy": snapshot.busy,
                "kv_cache_dtype": kvFmtStr,
                "kv_cache_formats": ["fp16", "k8", "kv8"],
                "soc_generation": hw.archRaw,
                "soc_class": hw.family.rawValue,
                "ane_bonded_compile_mode": Int(hw.aneBondedMode) ?? 2,
                "ram_gb": ramGB,
                "avail_mb": availMB,
                "compressed_mb": compMem.nowMB >= 0 ? compMem.nowMB.rounded() : NSNull(),
                "wired_pct": wiredPct,
                "thermal": thermalStr,
                "slru_slots": [
                    "filled": slruInfo.filled,
                    "active": slruInfo.active,
                    "total": slruInfo.total,
                ],
                "all_experts_resident": memInfo.allResident,
                "mmap_direct_experts": memInfo.mmapDirect,
                "experts_mib": (memInfo.expertsMiB * 10.0).rounded() / 10.0,
                "dense_mib": (memInfo.denseMiB * 10.0).rounded() / 10.0,
                "prefill": prefillObj,
                "prefill_live": prefillLiveObj,
                "decode": decodeObj,
                "decode_live": decodeLiveObj,
            ])
            await MainActor.run {
                self.appendLog(method: "GET", path: normPath, status: 200, summary: "status=\(statusStr) pos=\(livePos)/\(snapshot.maxCtx)")
            }
            return
        }

        if req.method == "GET" && (normPath == "/v1/models" || normPath == "/models") {
            let hasVision = ModelWeightsManager.hasVisionAdapter()
            sendJSON(conn: conn, status: 200, statusText: "OK", obj: [
                "object": "list",
                "data": [[
                    "id": OpenAIServerHelpers.modelId,
                    "object": "model",
                    "owned_by": "anemll-forge",
                    "max_model_len": snapshot.maxCtx,
                    "context_window": snapshot.maxCtx,
                    "vision": hasVision,
                    "input": hasVision ? ["text", "image"] : ["text"],
                ]],
            ])
            await MainActor.run {
                self.appendLog(method: "GET", path: normPath, status: 200, summary: OpenAIServerHelpers.modelId)
            }
            return
        }

        if req.method == "POST" && (normPath == "/v1/chat/completions" || normPath == "/chat/completions") {
            guard let sess = snapshot.session else {
                let msg = snapshot.isLoading ? "Model is still loading — retry in a few seconds." : "Model is not loaded yet."
                sendJSON(conn: conn, status: 503, statusText: "Service Unavailable", obj: [
                    "error": ["message": msg, "type": "server_error"],
                ])
                await MainActor.run {
                    self.appendLog(method: "POST", path: req.path, status: 503, summary: msg)
                }
                return
            }

            guard let json = try? JSONSerialization.jsonObject(with: req.body) as? [String: Any] else {
                sendJSON(conn: conn, status: 400, statusText: "Bad Request", obj: [
                    "error": ["message": "Invalid JSON request body", "type": "invalid_request_error"],
                ])
                return
            }

            let messages = (json["messages"] as? [[String: Any]]) ?? []
            let toolChoiceStr = (json["tool_choice"] as? String)?.lowercased()
            let tools: [[String: Any]]? = (toolChoiceStr == "none") ? nil : (json["tools"] as? [[String: Any]])
            let maxTokens = (json["max_completion_tokens"] as? Int)
                ?? (json["max_tokens"] as? Int)
                ?? 4096
            let samplingOn = SamplingParams.isEnabled
            let sampling = SamplingParams.from(request: json, enabled: samplingOn)
            if sampling.temperature > 0 {
                print("[sampling] temperature=\(sampling.temperature) top_p=\(sampling.topP) top_k=\(sampling.topK) seed=\(sampling.seed)")
            } else if !samplingOn, let t = SamplingParams.requestedTemperature(json) {
                await MainActor.run { self.noteIgnoredTemperature(t) }
            }
            let stream = (json["stream"] as? Bool) ?? false
            let includeUsage = ((json["stream_options"] as? [String: Any])?["include_usage"] as? Bool) ?? false
            let stopSeqs: [String] = {
                if let arr = json["stop"] as? [String] { return arr }
                if let s = json["stop"] as? String { return [s] }
                return []
            }()
            // Burst speculative edit: client-supplied predicted assistant output. Greedy only (temperature 0);
            // opt-in via Q4H_BURST_EDIT=1. Non-greedy requests ignore `prediction` (behaves as before).
            let predictionText = OpenAIServerHelpers.extractPrediction(json["prediction"])
            let burstGateOn: Bool = {
                guard let e = ProcessInfo.processInfo.environment["Q4H_BURST_EDIT"]?.lowercased() else { return false }
                return e == "1" || e == "on" || e == "true"
            }()
            var predictionTokens: [Int32] = []
            if burstGateOn && sampling.temperature <= 0 && !predictionText.isEmpty {
                predictionTokens = await sess.tokenize(predictionText)
            }

            let ctk = json["chat_template_kwargs"] as? [String: Any]
            let effortStr = (json["reasoning_effort"] as? String) ?? (ctk?["reasoning_effort"] as? String)
            let explicitThinkBudget = (json["thinking_budget"] as? Int) ?? (ctk?["thinking_budget"] as? Int)
            let preserveThinking = (ctk?["preserve_thinking"] as? Bool) ?? (json["preserve_thinking"] as? Bool) ?? true
            let rawEnableThinking: Bool = {
                if let et = ctk?["enable_thinking"] as? Bool {
                    return et
                }
                if let etStr = ctk?["enable_thinking"] as? String {
                    let l = etStr.lowercased()
                    return l == "true" || l == "1" || l == "yes"
                }
                if let re = effortStr {
                    let lower = re.lowercased()
                    return !(lower == "none" || lower == "off" || lower == "false")
                }
                if let reBool = json["reasoning_effort"] as? Bool {
                    return reBool
                }
                if let b = explicitThinkBudget, b > 0 {
                    return true
                }
                // Default off unless client explicitly requests thinking (matches pi --thinking off & main branch)
                return false
            }()
            if let etDict = ctk?["enable_thinking"] as? [String: Any], (etDict[""] as? String) == "thinking.enabled" {
                await MainActor.run {
                    self.appendLog(method: "WARN", path: normPath, status: 200,
                                   summary: "Client sent corrupted enable_thinking dict ({\"\":\"thinking.enabled\"}) — re-run Pi Copy Setup + Launch to fix $var")
                }
            }
            // The template renders tools and arguments in the client's key order, which JSONSerialization loses.
            let ordered = OrderedJSON.parse(bytes: [UInt8](req.body))
            let orderedMessages = ordered?["messages"]?.arrayValue ?? []
            let orderedTools = Qwen4Template.tools(in: ordered)
            guard orderedMessages.count == messages.count else {
                sendJSON(conn: conn, status: 400, statusText: "Bad Request", obj: [
                    "error": ["message": "request body must be plain UTF-8 JSON", "type": "invalid_request_error"],
                ])
                return
            }
            // Pi compaction / summary request auto-disables thinking (matches main branch `is_summary_request`).
            let isSummary = OpenAIServerHelpers.isSummaryRequest(messages)
            let toolLoop = OpenAIServerHelpers.detectRepeatedToolCallLoop(in: messages)
            var enableThinking = rawEnableThinking && !isSummary
            var thinkBudget = OpenAIServerHelpers.thinkingBudget(
                enabled: enableThinking,
                effort: effortStr,
                explicitBudget: explicitThinkBudget,
                maxTokens: maxTokens
            )
            // If an agentic tool-call loop persists even after a loop notice while thinking is off,
            // briefly give the model a capped reasoning scratchpad so it can break out of the greedy cycle.
            if toolLoop.detected && toolLoop.extraCycles >= 1 && !enableThinking && !isSummary {
                enableThinking = true
                thinkBudget = min(1024, max(256, maxTokens / 4))
            }
            if toolLoop.detected {
                await MainActor.run {
                    self.appendLog(method: "WARN", path: normPath, status: 200,
                                   summary: "Cross-turn tool loop detected (period=\(toolLoop.period), extra=\(toolLoop.extraCycles)) — injected loop-breaker notice")
                }
            }

            let reqId = "chatcmpl-" + UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12).lowercased()
            let created = Int(Date().timeIntervalSince1970)
            let hasTools = !(tools?.isEmpty ?? true)

            await inferenceGate.acquire()
            defer { Task { await self.inferenceGate.release() } }

            // Tier 1: Adaptive deterministic per-tool-message BPE token cap (scales with maxCtx:
            // 16K->5.4K, 32K->10.9K, 48K->16.4K, 64K->21.8K, 96K/128K->24K). Catches dense
            // Base64/binary/minified dumps by real BPE token count while leaving normal prose/code
            // untouched and preserving 100% deterministic KV-cache prefix reuse across turns.
            var workMessages = messages
            let toolCap = OpenAIServerHelpers.perToolTokenCap(maxCtx: snapshot.maxCtx)
            var tier1Notes: [String] = []
            if !isSummary {
                for i in workMessages.indices {
                    guard (workMessages[i]["role"] as? String) == "tool" else { continue }
                    let txt = OpenAIServerHelpers.extractTextContent(workMessages[i]["content"])
                    guard txt.utf8.count > toolCap else { continue }
                    let tokCount = await sess.countTokens(txt)
                    if tokCount > toolCap {
                        workMessages[i]["content"] = OpenAIServerHelpers.middleTruncateToolText(
                            txt, maxTokens: toolCap, actualTokens: tokCount, maxCtx: snapshot.maxCtx
                        )
                        tier1Notes.append("#\(i):\(tokCount)->\(toolCap)t")
                    }
                }
            }
            if !tier1Notes.isEmpty {
                let noteStr = tier1Notes.joined(separator: ", ")
                await MainActor.run {
                    self.appendLog(method: "WARN", path: normPath, status: 200,
                                   summary: "Adaptive tool cap (\(snapshot.maxCtx / 1024)K ctx): trimmed \(noteStr)")
                }
            }

            let reqImages = OpenAIServerHelpers.extractImages(from: workMessages)
            let templateEffort = Qwen4Template.effort(enabled: enableThinking, requested: effortStr)
            var contentOverrides: [Int: String] = [:]
            for i in workMessages.indices where (workMessages[i]["role"] as? String) == "tool" {
                if let t = workMessages[i]["content"] as? String, t != (messages[i]["content"] as? String) {
                    contentOverrides[i] = t
                }
            }
            func renderPrompt() -> String {
                Qwen4Template.render(
                    messages: orderedMessages,
                    tools: orderedTools,
                    effort: templateEffort,
                    preserveThinking: preserveThinking,
                    contentOverrides: contentOverrides,
                    toolNotice: toolLoop.detected ? OpenAIServerHelpers.toolLoopNotice : nil
                )
            }
            var prompt = renderPrompt()

            // Pre-check context overflow before sending HTTP 200 / SSE headers so `pi` can auto-compact cleanly!
            var promptTokCount = await sess.countTokens(prompt) + reqImages.count * 256
            let maxAllowedPrompt = max(1, snapshot.maxCtx - 32)

            // Tier 2: Emergency post-compaction deadlock guard — normal multi-turn history (>8 msgs)
            // still returns 400 so `pi` runs semantic auto-compaction, but if <=8 messages STILL
            // overflow due to large tool output(s), trim the largest tool message(s) to fit.
            if promptTokCount > maxAllowedPrompt && !isSummary && workMessages.count <= 8 {
                let origToks = promptTokCount
                var toolCandidates: [(idx: Int, text: String, toks: Int)] = []
                for i in workMessages.indices {
                    guard (workMessages[i]["role"] as? String) == "tool" else { continue }
                    let txt = OpenAIServerHelpers.extractTextContent(workMessages[i]["content"])
                    guard txt.utf8.count > 1024 else { continue }
                    let tc = await sess.countTokens(txt)
                    if tc > 1024 {
                        toolCandidates.append((idx: i, text: txt, toks: tc))
                    }
                }
                if !toolCandidates.isEmpty {
                    toolCandidates.sort { $0.toks > $1.toks }
                    let targetPrompt = max(1024, snapshot.maxCtx - 1024)
                    var excess = promptTokCount - targetPrompt
                    var didTrim = false
                    for cand in toolCandidates where excess > 0 {
                        let minKeep = 1024
                        let reducible = max(0, cand.toks - minKeep)
                        guard reducible > 0 else { continue }
                        let newLimit = max(minKeep, cand.toks - min(reducible, excess))
                        workMessages[cand.idx]["content"] = OpenAIServerHelpers.middleTruncateToolText(
                            cand.text, maxTokens: newLimit, actualTokens: cand.toks, maxCtx: snapshot.maxCtx
                        )
                        contentOverrides[cand.idx] = workMessages[cand.idx]["content"] as? String
                        excess -= (cand.toks - newLimit)
                        didTrim = true
                    }
                    if didTrim {
                        prompt = renderPrompt()
                        promptTokCount = await sess.countTokens(prompt)
                        let trimmedToks = promptTokCount
                        await MainActor.run {
                            self.appendLog(method: "WARN", path: normPath, status: 200,
                                           summary: "Post-compaction overflow guard trimmed tool output: \(origToks) → \(trimmedToks) tok")
                        }
                    }
                }
            }

            if promptTokCount > maxAllowedPrompt {
                let msg = "prompt is \(promptTokCount) tokens; context is \(snapshot.maxCtx)"
                sendJSON(conn: conn, status: 400, statusText: "Bad Request", obj: [
                    "error": ["message": msg, "type": "invalid_request_error", "code": "context_length_exceeded"],
                ])
                await MainActor.run {
                    self.appendLog(method: "POST", path: normPath, status: 400, summary: msg)
                }
                return
            }

            // Compaction summaries fail in Pi if they hit `finish_reason: "length"` under a low global `reserveTokens`
            // (e.g. `reserveTokens=1024` -> `max_tokens=819`). Give summary requests a safe minimum floor when context allows.
            let effMaxTokens: Int = {
                guard isSummary, maxTokens < 4096 else { return maxTokens }
                let availHeadroom = max(maxTokens, snapshot.maxCtx - promptTokCount - 256)
                return min(4096, availHeadroom)
            }()

            await MainActor.run {
                self.beginServerRequest()
            }
            defer {
                Task { @MainActor in
                    self.endServerRequest()
                }
            }

            if !stream {
                do {
                    let splitter = StreamingOutputSplitter(startsInThink: enableThinking, bufferToolCalls: hasTools, tools: orderedTools)
                    let lastDecUi = OSAllocatedUnfairLock(initialState: CFAbsoluteTime(0))
                    let res = try await sess.generateServerTurn(
                        promptText: prompt,
                        images: reqImages,
                        maxNewTokens: effMaxTokens,
                        stopSequences: stopSeqs,
                        enableMtp: true,
                        thinkingBudget: thinkBudget,
                        snapshotTrimSuffix: Qwen4Template.generationPrompt(effort: templateEffort),
                        sampling: sampling,
                        predictionTokens: predictionTokens,
                        shouldStop: { cancelToken.isCancelled },
                        onPrefillProgress: { progress, liveCtx in
                            Task { @MainActor in
                                self.updatePrefillProgress(progress, liveCtx: liveCtx)
                            }
                        },
                        onPrefillDone: { _, prefilledToks, reusedToks, preSec, preTps, ctxUsed in
                            Task { @MainActor in
                                self.finishPrefill(prefilledTokens: prefilledToks, reusedTokens: reusedToks, preSec: preSec, preTps: preTps, ctxUsed: ctxUsed)
                            }
                        },
                        onChunk: { chunk, decTps, ctxUsed, hitPct, tokPerCyc, genCount in
                            _ = splitter.push(chunk)
                            if decTps > 0 {
                                let now = CFAbsoluteTimeGetCurrent()
                                let shouldUi = lastDecUi.withLock { last -> Bool in
                                    if (now - last) < 0.5 { return false }
                                    last = now
                                    return true
                                }
                                if shouldUi {
                                    Task { @MainActor in
                                        self.updateDecodeProgress(decTps: decTps, ctxUsed: ctxUsed, hitPct: hitPct, tokPerCyc: tokPerCyc, genCount: genCount)
                                    }
                                }
                            }
                        }
                    )
                    _ = splitter.finish(truncated: !res.hitEog)
                    let reasoningAcc = splitter.accumulatedReasoning.trimmingCharacters(in: .whitespacesAndNewlines)
                    let rawContent = splitter.accumulatedContent
                    let cleaned = rawContent
                    let toolCalls = splitter.parsedToolCalls

                    var msgDict: [String: Any] = ["role": "assistant"]
                    if !cleaned.isEmpty || toolCalls.isEmpty {
                        msgDict["content"] = cleaned
                    } else {
                        msgDict["content"] = NSNull()
                    }
                    if !reasoningAcc.isEmpty {
                        msgDict["reasoning_content"] = reasoningAcc
                    }
                    if !toolCalls.isEmpty {
                        msgDict["tool_calls"] = toolCalls.map { $0.openAIDict() }
                    }
                    let finishReason = splitter.toolCallCutOff ? "length" : !toolCalls.isEmpty ? "tool_calls" : (res.hitEog || res.stoppedBySeq ? "stop" : "length")
                    let choiceDict: [String: Any] = [
                        "index": 0,
                        "message": msgDict,
                        "finish_reason": finishReason,
                    ]
                    let usageDict: [String: Any] = [
                        "prompt_tokens": res.promptTokens,
                        "completion_tokens": res.completionTokens,
                        "total_tokens": res.promptTokens + res.completionTokens,
                        "prompt_tokens_details": ["cached_tokens": res.reusedTokens],
                    ]
                    let timingsDict: [String: Any] = [
                        "prefilled_tokens": res.prefilledTokens,
                        "cached_tokens": res.reusedTokens,
                        "prompt_per_second": (res.prefillTps * 100).rounded() / 100,
                        "predicted_per_second": (res.decodeTps * 100).rounded() / 100,
                    ]
                    let respObj: [String: Any] = [
                        "id": reqId,
                        "object": "chat.completion",
                        "created": created,
                        "model": OpenAIServerHelpers.modelId,
                        "choices": [choiceDict],
                        "usage": usageDict,
                        "timings": timingsDict,
                    ]
                    sendJSON(conn: conn, status: 200, statusText: "OK", obj: respObj)
                    await MainActor.run {
                        self.recordTurnCompletion(res, finishReason: finishReason)
                        self.lastPrefillTps = res.prefillTps
                        self.lastDecodeTps = res.decodeTps
                        let tcNote = toolCalls.isEmpty ? "" : " · \(toolCalls.count) tool"
                        let loopNote = res.loopStoppedPeriod > 0 ? " · loop(\(res.loopStoppedPeriod))" : ""
                        self.appendLog(
                            method: "POST",
                            path: normPath,
                            status: 200,
                            summary: String(format: "in=%d(new %d @ %.0f t/s) out=%d @ %.1f t/s%@%@",
                                            res.promptTokens, res.prefilledTokens, res.prefillTps,
                                            res.completionTokens, res.decodeTps, tcNote, loopNote)
                        )
                    }
                } catch let ctxErr as Qwen4HybridSession.ServerContextLengthExceededError {
                    let msg = "prompt is \(ctxErr.promptTokens) tokens; context is \(ctxErr.contextLimit)"
                    sendJSON(conn: conn, status: 400, statusText: "Bad Request", obj: [
                        "error": ["message": msg, "type": "invalid_request_error", "code": "context_length_exceeded"],
                    ])
                    await MainActor.run {
                        self.appendLog(method: "POST", path: normPath, status: 400, summary: msg)
                    }
                } catch {
                    sendJSON(conn: conn, status: 500, statusText: "Internal Server Error", obj: [
                        "error": ["message": error.localizedDescription, "type": "server_error"],
                    ])
                    await MainActor.run {
                        self.appendLog(method: "POST", path: normPath, status: 500, summary: error.localizedDescription)
                    }
                }
                return
            }

            // Streaming SSE response (`stream: true`, OpenAI-compatible for `pi`!)
            let sseHeader = "HTTP/1.1 200 OK\r\n"
                + "Content-Type: text/event-stream; charset=utf-8\r\n"
                + "Cache-Control: no-cache\r\n"
                + "Access-Control-Allow-Origin: *\r\n"
                + "Connection: close\r\n\r\n"
            await sendRaw(conn, data: Data(sseHeader.utf8), closeAfter: false)

            @Sendable func makeSSEData(_ payload: [String: Any]) -> Data? {
                guard let jd = try? JSONSerialization.data(withJSONObject: payload, options: []),
                      let js = String(data: jd, encoding: .utf8) else { return nil }
                return Data("data: \(js)\n\n".utf8)
            }

            @Sendable func fireSSE(_ payload: [String: Any]) {
                guard !cancelToken.isCancelled, let d = makeSSEData(payload) else { return }
                conn.send(content: d, completion: .contentProcessed { _ in })
            }

            // Initial assistant role delta chunk (matches main branch `{"role": "assistant", "content": ""}`)
            fireSSE([
                "id": reqId, "object": "chat.completion.chunk", "created": created, "model": OpenAIServerHelpers.modelId,
                "choices": [["index": 0, "delta": ["role": "assistant", "content": ""], "finish_reason": NSNull()]],
            ])

            do {
                let splitter = StreamingOutputSplitter(startsInThink: enableThinking, bufferToolCalls: hasTools, tools: orderedTools)
                let lastDecUi = OSAllocatedUnfairLock(initialState: CFAbsoluteTime(0))
                let res = try await sess.generateServerTurn(
                    promptText: prompt,
                    images: reqImages,
                    maxNewTokens: effMaxTokens,
                    stopSequences: stopSeqs,
                    enableMtp: true,
                    thinkingBudget: thinkBudget,
                    snapshotTrimSuffix: Qwen4Template.generationPrompt(effort: templateEffort),
                    sampling: sampling,
                    predictionTokens: predictionTokens,
                    shouldStop: { cancelToken.isCancelled },
                    onPrefillProgress: { progress, liveCtx in
                        Task { @MainActor in
                            self.updatePrefillProgress(progress, liveCtx: liveCtx)
                        }
                    },
                    onPrefillDone: { _, prefilledToks, reusedToks, preSec, preTps, ctxUsed in
                        Task { @MainActor in
                            self.finishPrefill(prefilledTokens: prefilledToks, reusedTokens: reusedToks, preSec: preSec, preTps: preTps, ctxUsed: ctxUsed)
                        }
                    },
                    onChunk: { chunk, decTps, ctxUsed, hitPct, tokPerCyc, genCount in
                        let (r, c, tcDeltas) = splitter.push(chunk)
                        if !r.isEmpty {
                            fireSSE([
                                "id": reqId, "object": "chat.completion.chunk", "created": created, "model": OpenAIServerHelpers.modelId,
                                "choices": [["index": 0, "delta": ["reasoning_content": r], "finish_reason": NSNull()]],
                            ])
                        }
                        if !c.isEmpty {
                            fireSSE([
                                "id": reqId, "object": "chat.completion.chunk", "created": created, "model": OpenAIServerHelpers.modelId,
                                "choices": [["index": 0, "delta": ["content": c], "finish_reason": NSNull()]],
                            ])
                        }
                        for td in tcDeltas {
                            fireSSE([
                                "id": reqId, "object": "chat.completion.chunk", "created": created, "model": OpenAIServerHelpers.modelId,
                                "choices": [["index": 0, "delta": ["tool_calls": [td.openAIDict()]], "finish_reason": NSNull()]],
                            ])
                        }
                        if decTps > 0 {
                            let now = CFAbsoluteTimeGetCurrent()
                            let shouldUi = lastDecUi.withLock { last -> Bool in
                                if (now - last) < 0.5 { return false }
                                last = now
                                return true
                            }
                            if shouldUi {
                                Task { @MainActor in
                                    self.updateDecodeProgress(decTps: decTps, ctxUsed: ctxUsed, hitPct: hitPct, tokPerCyc: tokPerCyc, genCount: genCount)
                                }
                            }
                        }
                    }
                )
                let (tailR, tailC, tailTC) = splitter.finish(truncated: !res.hitEog)
                if !tailR.isEmpty {
                    fireSSE([
                        "id": reqId, "object": "chat.completion.chunk", "created": created, "model": OpenAIServerHelpers.modelId,
                        "choices": [["index": 0, "delta": ["reasoning_content": tailR], "finish_reason": NSNull()]],
                    ])
                }
                if !tailC.isEmpty {
                    fireSSE([
                        "id": reqId, "object": "chat.completion.chunk", "created": created, "model": OpenAIServerHelpers.modelId,
                        "choices": [["index": 0, "delta": ["content": tailC], "finish_reason": NSNull()]],
                    ])
                }
                for td in tailTC {
                    fireSSE([
                        "id": reqId, "object": "chat.completion.chunk", "created": created, "model": OpenAIServerHelpers.modelId,
                        "choices": [["index": 0, "delta": ["tool_calls": [td.openAIDict()]], "finish_reason": NSNull()]],
                    ])
                }

                let toolCallCount = splitter.streamedToolCallCount
                let finishReason = splitter.toolCallCutOff ? "length" : toolCallCount > 0 ? "tool_calls" : (res.hitEog || res.stoppedBySeq ? "stop" : "length")
                let usageDict: [String: Any] = [
                    "prompt_tokens": res.promptTokens,
                    "completion_tokens": res.completionTokens,
                    "total_tokens": res.promptTokens + res.completionTokens,
                    "prompt_tokens_details": ["cached_tokens": res.reusedTokens],
                ]
                var doneBuf = Data()
                if let finishChunk = makeSSEData([
                    "id": reqId, "object": "chat.completion.chunk", "created": created, "model": OpenAIServerHelpers.modelId,
                    "choices": [["index": 0, "delta": [String: Any](), "finish_reason": finishReason]],
                ]) {
                    doneBuf.append(finishChunk)
                }
                if includeUsage, let usageChunk = makeSSEData([
                    "id": reqId, "object": "chat.completion.chunk", "created": created, "model": OpenAIServerHelpers.modelId,
                    "choices": [[String: Any]](),
                    "usage": usageDict,
                ]) {
                    doneBuf.append(usageChunk)
                }
                doneBuf.append(Data("data: [DONE]\n\n".utf8))
                await sendRaw(conn, data: doneBuf, closeAfter: true)

                let finalToolCallCount = toolCallCount
                await MainActor.run {
                    self.recordTurnCompletion(res, finishReason: finishReason)
                    self.lastPrefillTps = res.prefillTps
                    self.lastDecodeTps = res.decodeTps
                    let tcNote = finalToolCallCount == 0 ? "" : " · \(finalToolCallCount) tool"
                    let loopNote = res.loopStoppedPeriod > 0 ? " · loop(\(res.loopStoppedPeriod))" : ""
                    self.appendLog(
                        method: "POST",
                        path: normPath,
                        status: 200,
                        summary: String(format: "SSE in=%d(new %d @ %.0f t/s) out=%d @ %.1f t/s%@%@",
                                        res.promptTokens, res.prefilledTokens, res.prefillTps,
                                        res.completionTokens, res.decodeTps, tcNote, loopNote)
                    )
                }
            } catch {
                await sendRaw(conn, data: Data("data: [DONE]\n\n".utf8), closeAfter: true)
                await MainActor.run {
                    self.appendLog(method: "POST", path: normPath, status: 500, summary: error.localizedDescription)
                }
            }
            return
        }

        sendJSON(conn: conn, status: 404, statusText: "Not Found", obj: [
            "error": ["message": "Endpoint \(req.method) \(req.path) not found", "type": "invalid_request_error"],
        ])
    }
}

/// Per-request sampling, off by default. temperature 0 = greedy.
struct SamplingParams: Sendable {
    static let enabledKey = "q4_server_sampling"

    var temperature: Float = 0
    var topP: Float = 1
    var topK: Int32 = 0
    var seed: UInt64 = 0

    /// The Server Mode switch, `-q4_server_sampling 1` (UserDefaults reads launch arguments), or Q4H_SERVER_SAMPLING=1.
    static var isEnabled: Bool {
        if let env = ProcessInfo.processInfo.environment["Q4H_SERVER_SAMPLING"] { return (env as NSString).boolValue }
        return UserDefaults.standard.bool(forKey: enabledKey)
    }

    /// The temperature a client asked for; nil when absent, 0 or not a number.
    static func requestedTemperature(_ json: [String: Any]) -> Double? {
        (json["temperature"] as? NSNumber).map(\.doubleValue).flatMap { $0 > 0 ? $0 : nil }
    }

    /// Greedy unless the switch is on and the request itself carries a temperature above 0.
    static func from(request json: [String: Any], enabled: Bool) -> SamplingParams {
        var p = SamplingParams()
        guard enabled, let t = requestedTemperature(json) else { return p }
        func number(_ name: String) -> Double? { (json[name] as? NSNumber)?.doubleValue }
        p.temperature = Float(min(t, 2))
        p.topP = Float(min(max(number("top_p") ?? 0.95, 0), 1))
        p.topK = Int32(min(max(number("top_k") ?? 20, 0), 256))
        p.seed = (json["seed"] as? NSNumber).map { UInt64(bitPattern: $0.int64Value) } ?? UInt64.random(in: .min ... .max)
        return p
    }
}
