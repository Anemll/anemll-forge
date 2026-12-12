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

    init(
        id: UUID = UUID(),
        isUser: Bool,
        text: String,
        statsLine: String = "",
        expectsThinking: Bool = false,
        toolEvents: [AgentToolEvent] = []
    ) {
        self.id = id
        self.isUser = isUser
        self.text = text
        self.statsLine = statsLine
        self.expectsThinking = expectsThinking
        self.toolEvents = toolEvents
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
