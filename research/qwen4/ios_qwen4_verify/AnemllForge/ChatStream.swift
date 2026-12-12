import Foundation
import Observation
import os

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
