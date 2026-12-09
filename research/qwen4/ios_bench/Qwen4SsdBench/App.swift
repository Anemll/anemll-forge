import SwiftUI
import UIKit

@main
struct Qwen4SsdBenchApp: App {
    var body: some Scene {
        WindowGroup { BenchView() }
    }
}

struct BenchView: View {
    @State private var text = "Starting Qwen4-35B-A3B iOS A20 Pro Benchmark...\n"
    @State private var started = false

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                Text(text)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundColor(.green)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(8)
                    .id("bottom")
            }
            .background(Color.black)
            .onChange(of: text) { _, _ in
                proxy.scrollTo("bottom", anchor: .bottom)
            }
        }
        .task {
            guard !started else { return }
            started = true
            UIApplication.shared.isIdleTimerDisabled = true
            let autoExit = ProcessInfo.processInfo.arguments.contains("-autoexit")
            DispatchQueue.global(qos: .userInitiated).async {
                qwen4_run_ios_benchmark { line in
                    text += (line ?? "") + "\n"
                }
                if autoExit {
                    usleep(500_000)
                    exit(0)
                }
            }
        }
    }
}
