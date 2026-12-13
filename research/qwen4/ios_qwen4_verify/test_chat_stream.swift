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

        // Verify StreamTextPacer smoothness across jittery A19 Pro cycles (120–280 ms)
        // and fast A20 Pro cycles (75–95 ms): zero TTFT delay, bounded lag, minimal starvation.
        func simulatePacer(intervals: [Double], burstChars: Int) -> (starvedTicks: Int, totalTicks: Int, maxBuffer: Int, ttftTake: Int) {
            var pacer = StreamTextPacer()
            let dt = 1.0 / 60.0
            var t = 0.0
            var nextBurstAt = 0.0
            var burstIdx = 0
            var buf = 0
            var starved = 0
            var ticksAfterWarmup = 0
            var maxBuf = 0
            var ttftTake = 0
            while burstIdx < intervals.count {
                if t >= nextBurstAt - 1e-9 {
                    buf += burstChars
                    pacer.noteBurst(charCount: burstChars, at: t)
                    nextBurstAt += intervals[burstIdx]
                    burstIdx += 1
                }
                let take = pacer.nextTakeCount(available: buf, dt: dt)
                if burstIdx == 1 && ttftTake == 0 { ttftTake = take }
                buf -= take
                if burstIdx >= 4 {
                    ticksAfterWarmup += 1
                    if buf == 0 { starved += 1 }
                    if buf > maxBuf { maxBuf = buf }
                }
                t += dt
            }
            return (starved, ticksAfterWarmup, maxBuf, ttftTake)
        }

        let a19Jitter = (0..<40).map { i -> Double in
            let pattern = [0.13, 0.24, 0.16, 0.29, 0.14, 0.19, 0.27, 0.15]
            return pattern[i % pattern.count]
        }
        let a19Res = simulatePacer(intervals: a19Jitter, burstChars: 15)
        precondition(a19Res.ttftTake >= 1, "A19 TTFT should emit immediately")
        precondition(Double(a19Res.starvedTicks) / Double(max(1, a19Res.totalTicks)) < 0.05,
                     "A19 pacer starved too often: \(a19Res.starvedTicks)/\(a19Res.totalTicks)")
        precondition(a19Res.maxBuffer <= 45, "A19 pacer lag too high: \(a19Res.maxBuffer)")

        let a20Fast = (0..<40).map { i -> Double in
            let pattern = [0.075, 0.088, 0.082, 0.095]
            return pattern[i % pattern.count]
        }
        let a20Res = simulatePacer(intervals: a20Fast, burstChars: 18)
        precondition(a20Res.ttftTake >= 1, "A20 TTFT should emit immediately")
        precondition(Double(a20Res.starvedTicks) / Double(max(1, a20Res.totalTicks)) < 0.05,
                     "A20 pacer starved too often: \(a20Res.starvedTicks)/\(a20Res.totalTicks)")
        precondition(a20Res.maxBuffer <= 55, "A20 pacer lag too high: \(a20Res.maxBuffer)")

        print("Chat stream tests passed (A19 starved=\(a19Res.starvedTicks)/\(a19Res.totalTicks) maxBuf=\(a19Res.maxBuffer), A20 starved=\(a20Res.starvedTicks)/\(a20Res.totalTicks) maxBuf=\(a20Res.maxBuffer))")
    }
}
