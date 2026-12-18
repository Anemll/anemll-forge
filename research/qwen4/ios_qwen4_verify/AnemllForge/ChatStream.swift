import Foundation
import Observation
import os

struct Qwen4ToolCall: Identifiable, Equatable, Sendable, Codable {
    var id = UUID()
    let name: String
    let arguments: [String: String]

    var requiresUserConfirmation: Bool {
        if name == "ios" {
            let act = (arguments["action"] ?? "").lowercased()
            return act == "shortcut" || act == "open_url"
        }
        return false
    }

    var shortSummary: String {
        let sorted = arguments.keys.sorted().map { k -> String in
            let v = arguments[k] ?? ""
            let clipped = v.count > 48 ? String(v.prefix(48)) + "…" : v
            return "\(k)=\(clipped)"
        }.joined(separator: ", ")
        return sorted.isEmpty ? "\(name)()" : "\(name)(\(sorted))"
    }
}

enum AgentToolEventStatus: String, Equatable, Sendable, Codable {
    case running
    case awaitingApproval
    case done
    case denied
    case failed
}

struct AgentSourceLink: Identifiable, Equatable, Sendable, Codable {
    var id = UUID()
    let title: String
    let url: String

    var hostLabel: String {
        if let u = URL(string: url), let h = u.host {
            return h.hasPrefix("www.") ? String(h.dropFirst(4)) : h
        }
        return String(title.prefix(24))
    }
}

struct AgentToolEvent: Identifiable, Equatable, Sendable, Codable {
    var id = UUID()
    let call: Qwen4ToolCall
    var status: AgentToolEventStatus
    var outputPreview: String = ""
    var sourceLinks: [AgentSourceLink] = []
    var durationMs: Double = 0
}

@Observable
final class ChatMessage: Identifiable {
    let id: UUID
    let isUser: Bool
    var text: String
    var statsLine: String
    var expectsThinking: Bool
    var toolEvents: [AgentToolEvent]
    var attachedImages: [Data]

    init(
        id: UUID = UUID(),
        isUser: Bool,
        text: String,
        statsLine: String = "",
        expectsThinking: Bool = false,
        toolEvents: [AgentToolEvent] = [],
        attachedImages: [Data] = []
    ) {
        self.id = id
        self.isUser = isUser
        self.text = text
        self.statsLine = statsLine
        self.expectsThinking = expectsThinking
        self.toolEvents = toolEvents
        self.attachedImages = attachedImages
    }
}

struct PersistedChatMessage: Codable {
    let id: UUID
    let isUser: Bool
    let text: String
    let statsLine: String
    let expectsThinking: Bool
    let toolEvents: [AgentToolEvent]

    init(from msg: ChatMessage) {
        self.id = msg.id
        self.isUser = msg.isUser
        self.text = msg.text
        self.statsLine = msg.statsLine
        self.expectsThinking = msg.expectsThinking
        self.toolEvents = msg.toolEvents
    }

    func toChatMessage() -> ChatMessage {
        ChatMessage(
            id: id,
            isUser: isUser,
            text: text,
            statsLine: statsLine,
            expectsThinking: expectsThinking,
            toolEvents: toolEvents
        )
    }
}

// One producer (the engine) and one consumer (the display). Strings must
// arrive in order. Intermediate rate samples may be coalesced.
final class ChatReplyBuffer: Sendable {
    struct Metrics: Sendable {
        let tps: Double
        let hitPct: Double
        let tokensPerCycle: Double
        let calls: UInt64
        let aneMs: Double
    }
    private struct State: Sendable {
        var stopped = false
        var text = ""
        var metrics: Metrics?
    }
    private let state = OSAllocatedUnfairLock(initialState: State())

    var stopped: Bool { state.withLock { $0.stopped } }
    func stop() { state.withLock { $0.stopped = true } }

    func clearText() {
        state.withLock { $0.text = "" }
    }

    func append(_ piece: String, metrics: Metrics) {
        state.withLock {
            $0.text.append(piece)
            $0.metrics = metrics
        }
    }

    func take(publishMetrics: Bool) -> (text: String, metrics: Metrics?) {
        state.withLock { s in
            let result = (s.text, publishMetrics ? s.metrics : nil)
            s.text = ""
            if publishMetrics { s.metrics = nil }
            return result
        }
    }
}

/// Adaptive jitter-buffer character pacer for silky-smooth 60 Hz token reveal across both
/// fast A20 Pro (~75–95 ms/cycle) and slower/jittery A19 Pro (~110–300 ms/cycle) MTP5 bursts.
///
/// Key properties:
/// 1. Unbiased rate estimate (`emaBurstChars / emaInterval`) avoids the Jensen's-inequality
///    over-estimation of `E[count / interval]` that previously starved the buffer between bursts.
/// 2. Zero TTFT penalty: reveals immediately on burst #1, then snap-calibrates on burst #2.
/// 3. Smooth reservoir cushion (`~0.75 × emaBurstChars`) with quadratic ease-down to `0.22×`
///    below cushion so slower SSD-miss cycles glide continuously instead of freezing at 0 chars.
struct StreamTextPacer: Sendable {
    private(set) var burstCount: Int = 0
    private(set) var emaBurstChars: Double = 14.0
    private(set) var emaInterval: Double = 0.16
    private(set) var emaCharsPerSec: Double = 75.0
    private var lastBurstTime: Double? = nil
    private var budget: Double = 0.0

    mutating func noteBurst(charCount: Int, at now: Double) {
        guard charCount > 0 else { return }
        let count = Double(charCount)
        burstCount += 1
        if let prev = lastBurstTime {
            let interval = now - prev
            if interval >= 0.020 && interval <= 2.5 {
                if burstCount == 2 {
                    // Fast snap-calibration on the first real inter-burst measurement.
                    emaInterval = interval
                    emaBurstChars = max(4.0, 0.5 * emaBurstChars + 0.5 * count)
                } else {
                    emaInterval = 0.78 * emaInterval + 0.22 * interval
                    emaBurstChars = 0.78 * emaBurstChars + 0.22 * count
                }
                emaCharsPerSec = min(650.0, max(22.0, emaBurstChars / max(0.030, emaInterval)))
            }
        } else {
            emaBurstChars = max(6.0, count)
            // Kick-start TTFT immediately without dumping the entire first burst.
            budget = max(budget, min(2.0, count))
        }
        lastBurstTime = now
    }

    mutating func nextTakeCount(available: Int, dt: Double) -> Int {
        guard available > 0 else {
            budget = min(budget, 0.5)
            return 0
        }
        let clampedDt = min(0.06, max(0.0, dt))
        let cushion = max(6.0, emaBurstChars * 0.75)
        let fill = Double(available) / cushion
        let scale: Double
        if fill >= 1.0 {
            scale = min(2.6, 1.0 + 0.65 * (fill - 1.0))
        } else {
            scale = 0.22 + 0.78 * (fill * fill)
        }
        budget += emaCharsPerSec * scale * clampedDt
        let take = min(available, Int(budget))
        if take > 0 {
            budget -= Double(take)
        }
        return take
    }
}
