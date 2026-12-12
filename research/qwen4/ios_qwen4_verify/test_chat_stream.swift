// xcrun swiftc -swift-version 6 -O AnemllForge/ChatStream.swift test_chat_stream.swift -o /tmp/test_chat_stream && /tmp/test_chat_stream
import Foundation
import Observation
import os

@main
struct ChatStreamTests {
    static func sample(_ n: Int) -> ChatReplyBuffer.Metrics {
        .init(tps: Double(n), hitPct: 90, tokensPerCycle: 4, calls: UInt64(n), aneMs: 2)
    }

    static func main() async {
        let message = ChatMessage(isUser: false, text: "")
        let changed = OSAllocatedUnfairLock(initialState: false)
        withObservationTracking {
            _ = message.text
        } onChange: {
            changed.withLock { $0 = true }
        }
        message.statsLine = "Done"
        precondition(!changed.withLock { $0 })
        message.text.append("A")
        precondition(changed.withLock { $0 })

        let first = ChatReplyBuffer()
        first.append("first", metrics: sample(1))
        first.append(" second", metrics: sample(2))
        let textOnly = first.take(publishMetrics: false)
        precondition(textOnly.text == "first second" && textOnly.metrics == nil)
        let retained = first.take(publishMetrics: true)
        precondition(retained.text.isEmpty && retained.metrics?.calls == 2)
        precondition(first.take(publishMetrics: true).metrics == nil)
        first.append(" last", metrics: sample(3))
        first.stop()
        precondition(first.stopped && first.take(publishMetrics: true).text == " last")

        let next = ChatReplyBuffer()
        precondition(!next.stopped)
        let pieces = (1...10_000).map { "🌳\($0)e\u{301}\n" }
        let producer = Task.detached {
            for (offset, piece) in pieces.enumerated() {
                next.append(piece, metrics: sample(offset + 1))
            }
            next.stop()
        }
        var actual = ""
        var last: UInt64 = 0
        while !next.stopped {
            let batch = next.take(publishMetrics: true)
            actual.append(batch.text)
            if let sample = batch.metrics {
                precondition(sample.calls > last)
                last = sample.calls
            }
            await Task.yield()
        }
        await producer.value
        let final = next.take(publishMetrics: true)
        actual.append(final.text)
        precondition(actual.utf8.elementsEqual(pieces.joined().utf8))
        precondition((final.metrics?.calls ?? last) == pieces.count)
        print("Chat stream tests passed")
    }
}
