import CoreAI
import Darwin
import Foundation
import IOSurface
import Metal
import SwiftUI
#if os(iOS)
import UIKit
#elseif os(macOS)
import AppKit
#endif

#if os(macOS)
final class AnemllForgeMacAppDelegate: NSObject, NSApplicationDelegate {
    nonisolated(unsafe) static var cliBenchStarted = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        let env = ProcessInfo.processInfo.environment
        let headlessServer = env["ANEMLL_SERVER_MODE"] == "1" && env["ANEMLL_GUI"] != "1"
        if headlessServer {
            // Headless Server Mode (launcher script): LSUIElement keeps the app an agent from
            // launch (which is also what lets a direct-exec launch create the SwiftUI scene);
            // hide the window once the HTTP server reports that it is listening.
            NSApp.setActivationPolicy(.accessory)
            NotificationCenter.default.addObserver(
                self,
                selector: #selector(serverDidStartListening),
                name: .anemllServerListening,
                object: nil
            )
        } else {
            // Normal GUI launch and ANEMLL_GUI=1: promote the LSUIElement agent to a regular
            // Dock/menu-bar app and bring it to the front once the run loop is up.
            NSApp.setActivationPolicy(.regular)
            DispatchQueue.main.async {
                NSApp.activate(ignoringOtherApps: true)
                NSApp.windows.first(where: { $0.isVisible })?.makeKeyAndOrderFront(nil)
            }
        }
        let args = ProcessInfo.processInfo.arguments
        if args.contains("-hybrid_full") && args.contains("-autoexit") && !Self.cliBenchStarted {
            Self.cliBenchStarted = true
            PlatformApp.setIdleTimerDisabled(true)
            Task.detached(priority: .userInitiated) {
                await runFullHybridQwen4Engine { line in
                    print(line)
                    fflush(stdout)
                }
                try? await Task.sleep(nanoseconds: 200_000_000)
                exit(0)
            }
        }
    }

    @objc private func serverDidStartListening() {
        NSApp.setActivationPolicy(.accessory)
        for window in NSApp.windows {
            window.setFrame(NSRect(x: 32000, y: 32000, width: 1, height: 1), display: false)
            window.orderOut(nil)
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        let env = ProcessInfo.processInfo.environment
        if env["ANEMLL_SERVER_MODE"] == "1" && env["ANEMLL_GUI"] != "1" { return false }
        return !ProcessInfo.processInfo.arguments.contains("-hybrid_full")
    }

    func applicationWillTerminate(_ notification: Notification) {
        q4h_set_init_cancel(true)
    }
}
#endif

@main
struct Qwen4PhoneVerifyApp: App {
    #if os(macOS)
    @NSApplicationDelegateAdaptor(AnemllForgeMacAppDelegate.self) private var appDelegate
    #endif

    init() {
        let args = ProcessInfo.processInfo.arguments
        if args.contains("-no_cache_mutations") {
            let hasRequired = args.contains("-hybrid_full") && args.contains("-autoexit")
            let forbiddenModes = [
                "-ane_probe", "-hybrid_bench", "-real_blk0_ane", "-real_gdn_only_ane",
                "-qsa_blk3_ane", "-vision_test", "-test_ane_bundle",
                "-ple_io_bench", "-singlepass_prefill_bench",
                "-purge_cache", "-purge_first", "-test_agent"
            ]
            let conflicting = forbiddenModes.filter { args.contains($0) }
            if !hasRequired || !conflicting.isEmpty {
                let detail = !hasRequired
                    ? "-no_cache_mutations requires both -hybrid_full and -autoexit"
                    : "-no_cache_mutations cannot be combined with \(conflicting.joined(separator: ", "))"
                print("ERROR: \(detail)")
                fflush(stdout)
                Darwin.exit(2)
            }
            setenv("Q4H_NO_CACHE_MUTATIONS", "1", 1)
            setenv("Q4H_SKIP_BOOT_CACHE_VERIFY", "1", 1)
        }
        setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", ModelWeightsManager.aneBondedMode, 1)
    }

    private var isBenchMode: Bool {
        let args = ProcessInfo.processInfo.arguments
        return args.contains("-autoexit") || args.contains("-hybrid_full") || args.contains("-hybrid_bench")
            || args.contains("-qsa_blk3_ane") || args.contains("-real_gdn_only_ane")
            || args.contains("-real_blk0_ane") || args.contains("-ane_probe") || args.contains("-test_ane_bundle")
            || args.contains("-vision_test")
            || args.contains("-prompt") || args.contains("-ple_io_bench") || args.contains("-singlepass_prefill_bench")
    }
    var body: some Scene {
        #if os(macOS)
        Window("Anemll Forge", id: "main") {
            if isBenchMode {
                VerifyView()
            } else {
                HybridChatView()
                    .frame(minWidth: 760, minHeight: 580)
            }
        }
        .defaultSize(width: 1120, height: 820)
        #else
        WindowGroup {
            if isBenchMode {
                VerifyView()
            } else {
                HybridChatView()
            }
        }
        #endif
    }
}

struct VerifyView: View {
    @State private var text = "Starting ANEMLL-FORGE Qwen4-35B-A3B Hybrid Engine...\n"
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
            #if os(macOS)
            let macArgs = ProcessInfo.processInfo.arguments
            if AnemllForgeMacAppDelegate.cliBenchStarted || (macArgs.contains("-hybrid_full") && macArgs.contains("-autoexit")) { return }
            #endif
            guard !started else { return }
            started = true
            PlatformApp.setIdleTimerDisabled(true)
            let args = ProcessInfo.processInfo.arguments
            let autoExit = args.contains("-autoexit")
            let aneProbe = args.contains("-ane_probe")
            let realBlk0 = args.contains("-real_blk0_ane")
            let realGdnOnly = args.contains("-real_gdn_only_ane")
            let hybridBench = args.contains("-hybrid_bench")
            let qsaBlk3 = args.contains("-qsa_blk3_ane")
            let hybridFull = args.contains("-hybrid_full")

            if let idx = args.firstIndex(of: "-vision_test"), idx + 1 < args.count {
                let imgRel = args[idx + 1]
                let userQ: String = {
                    if let qIdx = args.firstIndex(of: "-q"), qIdx + 1 < args.count { return args[qIdx + 1] }
                    return "Describe what you see in this image in detail, including any text or numbers."
                }()
                let encOnly = args.contains("-encode_only")
                Task.detached(priority: .userInitiated) {
                    let emit: @Sendable (String) -> Void = { line in
                        print(line)
                        fflush(stdout)
                        DispatchQueue.main.async { text += line + "\n" }
                    }
                    setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", ModelWeightsManager.aneBondedMode, 1)
                    let docs = ModelWeightsManager.documentsDir
                    let imgURL = imgRel.hasPrefix("/") ? URL(fileURLWithPath: imgRel) : docs.appendingPathComponent(imgRel)
                    let visDir = ModelWeightsManager.activeVisionDir()
                    emit("[vision_test] arch=\(AIModel.deviceArchitectureName) mode=\(ModelWeightsManager.aneBondedMode) visDir=\(visDir.path) installed=\(Qwen4VisionEncoder.isInstalled(at: visDir))")
                    do {
                        let imgData = try Data(contentsOf: imgURL)
                        emit("[vision_test] image=\(imgURL.lastPathComponent) bytes=\(imgData.count)")
                        if encOnly {
                            let enc = try Qwen4VisionEncoder(visionDir: visDir)
                            let res = try await enc.encodeImageData(imgData) { s in emit("[vision_test] \(s)") }
                            let maxAbs = res.embeddings.map { abs($0) }.max() ?? 0
                            let meanAbs = res.embeddings.reduce(0.0) { $0 + Double(abs($1)) } / Double(max(1, res.embeddings.count))
                            let allFinite = res.embeddings.allSatisfy { $0.isFinite }
                            emit(String(format: "[vision_test] ENCODE PASS: %dx%d -> grid %dx%d (%d tok, bucket n%d) in %.1f ms | finite=%@ maxAbs=%.3f meanAbs=%.4f | fp=%.1f MB",
                                        res.resizedWidth, res.resizedHeight, res.gridH, res.gridW, res.tokenCount, res.bucketPatches,
                                        res.encodeMs, allFinite ? "true" : "false", maxAbs, meanAbs, hybridPhysFootprintMBPublic()))
                        } else {
                            let cacheMiB: Int = {
                                #if os(macOS)
                                return 16384
                                #else
                                return 2048
                                #endif
                            }()
                            let sess = try await Qwen4HybridSession(
                                moeCacheMiB: cacheMiB,
                                maxCtx: 8192,
                                onProgress: { s in emit("[load] \(s)") }
                            )
                            let prompt = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n\(Qwen4HybridSession.imagePlaceholder)\(userQ)<|im_end|>\n<|im_start|>assistant\n<think></think>"
                            let out = try await sess.generateTurnWithResult(
                                promptText: prompt,
                                images: [imgData],
                                maxNewTokens: 256,
                                enableMtp: true,
                                shouldStop: { false },
                                onVisionStatus: { s in emit("[vision] \(s)") },
                                onPrefillDone: { tps, ms, nTok, calls in
                                    emit(String(format: "[prefill] %d tok in %.1f ms (%.1f t/s) aneCalls=%llu", nTok, ms, tps, calls))
                                },
                                onToken: { piece, _, _, _, _, _ in
                                    print(piece, terminator: "")
                                    fflush(stdout)
                                }
                            )
                            emit("\n[vision_test] SUMMARY: \(out.summary)")
                            emit("[vision_test] RESPONSE:\n\(out.text)")
                        }
                    } catch {
                        emit("[vision_test] FAILED: \(error)")
                    }
                    try? await Task.sleep(nanoseconds: 300_000_000)
                    exit(0)
                }
            } else if let idx = args.firstIndex(of: "-test_ane_bundle"), idx + 1 < args.count {
                let relPath = args[idx + 1]
                let modeOverride: String? = {
                    if let m = args.firstIndex(of: "-ane_mode"), m + 1 < args.count { return args[m + 1] }
                    return nil
                }()
                let purgeFirst = args.contains("-purge_first")
                Task.detached(priority: .userInitiated) {
                    let emit: @Sendable (String) -> Void = { line in
                        print(line)
                        fflush(stdout)
                        DispatchQueue.main.async { text += line + "\n" }
                    }
                    let mode = modeOverride ?? ModelWeightsManager.aneBondedMode
                    setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", mode, 1)
                    if purgeFirst {
                        let msg = await CoreAICacheLedger.shared.purgeAllLoggedAndDefault()
                        emit("[test_ane_bundle] \(msg)")
                    }
                    let docs = ModelWeightsManager.documentsDir
                    let url = docs.appendingPathComponent(relPath)
                    let fp0 = hybridPhysFootprintMBPublic()
                    emit("[test_ane_bundle] OS=\(ProcessInfo.processInfo.operatingSystemVersionString) arch=\(AIModel.deviceArchitectureName) mode=\(mode) path=\(relPath) start_fp=\(String(format: "%.1f", fp0)) MB")
                    do {
                        let t0 = CFAbsoluteTimeGetCurrent()
                        let opts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
                        let model = try await AIModel(contentsOf: url, options: opts)
                        let dt = CFAbsoluteTimeGetCurrent() - t0
                        let fp1 = hybridPhysFootprintMBPublic()
                        emit("[test_ane_bundle] SUCCESS in \(String(format: "%.2f", dt))s | fp=\(String(format: "%.1f", fp1)) MB (delta +\(String(format: "%.1f", fp1 - fp0)) MB) | bm=\(model.bookmarkData.count)B")
                    } catch {
                        emit("[test_ane_bundle] FAILED: \(error)")
                    }
                    try? await Task.sleep(nanoseconds: 300_000_000)
                    exit(0)
                }
            } else if hybridFull {
                Task.detached(priority: .userInitiated) {
                    await runFullHybridQwen4Engine { line in
                        print(line)
                        fflush(stdout)
                        DispatchQueue.main.async { text += line + "\n" }
                    }
                    if autoExit {
                        try? await Task.sleep(nanoseconds: 500_000_000)
                        exit(0)
                    }
                }
            } else if qsaBlk3 {
                Task.detached(priority: .userInitiated) {
                    await runRealQsaBlk3AneVerify { line in
                        print(line)
                        fflush(stdout)
                        DispatchQueue.main.async { text += line + "\n" }
                    }
                    if autoExit {
                        try? await Task.sleep(nanoseconds: 500_000_000)
                        exit(0)
                    }
                }
            } else if hybridBench {
                Task.detached(priority: .userInitiated) {
                    await runHybridAneMetalBench { line in
                        print(line)
                        fflush(stdout)
                        DispatchQueue.main.async { text += line + "\n" }
                    }
                    if autoExit {
                        try? await Task.sleep(nanoseconds: 500_000_000)
                        exit(0)
                    }
                }
            } else if realGdnOnly {
                Task.detached(priority: .userInitiated) {
                    await runRealGdnOnlyAneVerify { line in
                        print(line)
                        fflush(stdout)
                        DispatchQueue.main.async { text += line + "\n" }
                    }
                    if autoExit {
                        try? await Task.sleep(nanoseconds: 500_000_000)
                        exit(0)
                    }
                }
            } else if realBlk0 {
                Task.detached(priority: .userInitiated) {
                    await runRealBlk0AneVerify { line in
                        print(line)
                        fflush(stdout)
                        DispatchQueue.main.async { text += line + "\n" }
                    }
                    if autoExit {
                        try? await Task.sleep(nanoseconds: 500_000_000)
                        exit(0)
                    }
                }
            } else if aneProbe {
                Task.detached(priority: .userInitiated) {
                    await runCoreAIAneProbe { line in
                        print(line)
                        fflush(stdout)
                        DispatchQueue.main.async { text += line + "\n" }
                    }
                    if autoExit {
                        try? await Task.sleep(nanoseconds: 500_000_000)
                        exit(0)
                    }
                }
            } else {
                Task.detached(priority: .userInitiated) {
                    await runFullHybridQwen4Engine { line in
                        print(line)
                        fflush(stdout)
                        DispatchQueue.main.async { text += line + "\n" }
                    }
                    if autoExit {
                        try? await Task.sleep(nanoseconds: 500_000_000)
                        exit(0)
                    }
                }
            }
        }
    }
}

// MARK: - Memory & Thermal Helpers

@inline(__always)
private func syncWaitCB(_ cb: MTLCommandBuffer) {
    cb.waitUntilCompleted()
}

private struct SendableRawPtr: @unchecked Sendable {
    let p: UnsafeMutableRawPointer
}

private func physFootprintMB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1e6 : -1.0
}

private func availMemMB() -> Double {
    PlatformMemory.availableMemoryMB()
}

private func thermalStr() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: return "nominal"
    case .fair: return "fair"
    case .serious: return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown"
    }
}

private func dtypeBytes(_ t: NDArray.ScalarType) -> Int {
    switch t {
    case .float16, .bfloat16, .int16, .uint16: return 2
    case .float32, .int32, .uint32: return 4
    case .float64, .int64, .uint64: return 8
    default: return 1
    }
}

private final class SurfBuf: @unchecked Sendable {
    let surface: IOSurface
    let d: NDArrayDescriptor
    init(desc d: NDArrayDescriptor) {
        self.d = d
        let es = dtypeBytes(d.scalarType), shape = d.shape, st = d.preferredStrides
        let width = shape.last ?? 1, height = max(1, shape.dropLast().reduce(1, *))
        let rowBytes = (shape.count >= 2 ? st[shape.count - 2] : width) * es
        let props: [IOSurfacePropertyKey: Any] = [
            .width: width, .height: height, .bytesPerElement: es,
            .bytesPerRow: rowBytes,
            .allocSize: max(d.minimumByteCount, rowBytes * height, 16),
            .pixelFormat: 0
        ]
        self.surface = IOSurface(properties: props)!
        self.surface.lock(options: [], seed: nil)
        memset(self.surface.baseAddress, 0, self.surface.allocationSize)
        self.surface.unlock(options: [], seed: nil)
    }
}

private final class BoundCall: @unchecked Sendable {
    let fn: InferenceFunction
    let inNames: [String]
    let inBufs: [SurfBuf]
    let outNames: [String]
    let outBufs: [SurfBuf]

    init(fn: InferenceFunction) {
        self.fn = fn
        let d = fn.descriptor
        var iN: [String] = [], iB: [SurfBuf] = []
        for n in d.inputNames {
            if let v = d.inputDescriptor(of: n), case .ndArray(let nd) = v {
                iN.append(n); iB.append(SurfBuf(desc: nd))
            }
        }
        var oN: [String] = [], oB: [SurfBuf] = []
        for n in d.outputNames {
            if let v = d.outputDescriptor(of: n), case .ndArray(let nd) = v {
                oN.append(n); oB.append(SurfBuf(desc: nd))
            }
        }
        self.inNames = iN; self.inBufs = iB
        self.outNames = oN; self.outBufs = oB
    }

    func runOnce() async throws {
        var inputs = InferenceFunction.Inputs()
        for i in 0..<inBufs.count {
            let b = inBufs[i], s = b.surface
            inputs.insert(_overrideLifetime(NDArray.RawView(ioSurface: s, scalarType: b.d.scalarType, shape: b.d.shape, strides: b.d.preferredStrides), borrowing: self), for: inNames[i])
        }
        var views = InferenceFunction.MutableViews()
        for i in 0..<outBufs.count {
            let b = outBufs[i], s = b.surface
            views.insert(_overrideLifetime(NDArray.MutableRawView(ioSurface: s, scalarType: b.d.scalarType, shape: b.d.shape, strides: b.d.preferredStrides), borrowing: self), for: outNames[i])
        }
        _ = try await fn.run(inputs: inputs, outputViews: views)
    }
}

private func median(_ vals: [Double]) -> Double {
    let s = vals.sorted()
    return s.isEmpty ? 0 : s[s.count / 2]
}

private func pct10(_ vals: [Double]) -> Double {
    let s = vals.sorted()
    return s.isEmpty ? 0 : s[max(0, Int(Double(s.count) * 0.1))]
}

private func benchSingle(_ fn: InferenceFunction, warmup: Int = 5, iters: Int = 30) async throws -> (firstMs: Double, medMs: Double, p10Ms: Double) {
    let call = BoundCall(fn: fn)
    let t0 = CFAbsoluteTimeGetCurrent()
    try await call.runOnce()
    let firstMs = (CFAbsoluteTimeGetCurrent() - t0) * 1e3
    for _ in 0..<warmup {
        try await call.runOnce()
    }
    var ts: [Double] = []
    ts.reserveCapacity(iters)
    for _ in 0..<iters {
        let s = CFAbsoluteTimeGetCurrent()
        try await call.runOnce()
        ts.append((CFAbsoluteTimeGetCurrent() - s) * 1e3)
    }
    return (firstMs, median(ts), pct10(ts))
}

private func benchConcurrent(_ fns: [InferenceFunction], warmup: Int = 3, iters: Int = 25) async throws -> (medWallMs: Double, p10WallMs: Double) {
    let calls = fns.map { BoundCall(fn: $0) }
    for _ in 0..<warmup {
        try await withThrowingTaskGroup(of: Void.self) { g in
            for c in calls {
                g.addTask { try await c.runOnce() }
            }
            try await g.waitForAll()
        }
    }
    var ts: [Double] = []
    ts.reserveCapacity(iters)
    for _ in 0..<iters {
        let s = CFAbsoluteTimeGetCurrent()
        try await withThrowingTaskGroup(of: Void.self) { g in
            for c in calls {
                g.addTask { try await c.runOnce() }
            }
            try await g.waitForAll()
        }
        ts.append((CFAbsoluteTimeGetCurrent() - s) * 1e3)
    }
    return (median(ts), pct10(ts))
}

// MARK: - Metal GPU Bandwidth/FMA Worker for ANE+Metal Overlap Test

private final class MetalOverlapWorker: @unchecked Sendable {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let pso: MTLComputePipelineState
    let bufA: MTLBuffer
    let bufB: MTLBuffer
    let count: Int

    init?(mb: Int = 64) {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let q = dev.makeCommandQueue() else { return nil }
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void bw_fma(device const float4 *a [[buffer(0)]],
                           device float4 *b [[buffer(1)]],
                           uint gid [[thread_position_in_grid]]) {
            float4 v = a[gid];
            v = fma(v, float4(1.0001f), float4(0.0001f));
            v = fma(v, float4(0.9999f), float4(0.0002f));
            b[gid] = v;
        }
        """
        guard let lib = try? dev.makeLibrary(source: src, options: nil),
              let fn = lib.makeFunction(name: "bw_fma"),
              let pso = try? dev.makeComputePipelineState(function: fn) else { return nil }
        let nBytes = mb * 1024 * 1024
        guard let bA = dev.makeBuffer(length: nBytes, options: .storageModeShared),
              let bB = dev.makeBuffer(length: nBytes, options: .storageModeShared) else { return nil }
        self.device = dev
        self.queue = q
        self.pso = pso
        self.bufA = bA
        self.bufB = bB
        self.count = nBytes / MemoryLayout<SIMD4<Float>>.stride
    }

    func runOnce() {
        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pso)
        enc.setBuffer(bufA, offset: 0, index: 0)
        enc.setBuffer(bufB, offset: 0, index: 1)
        let tg = MTLSize(width: 256, height: 1, depth: 1)
        let grid = MTLSize(width: count, height: 1, depth: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }

    func bench(iters: Int = 30) -> (medMs: Double, gbps: Double) {
        for _ in 0..<5 { runOnce() }
        var ts: [Double] = []
        ts.reserveCapacity(iters)
        for _ in 0..<iters {
            let s = CFAbsoluteTimeGetCurrent()
            runOnce()
            ts.append((CFAbsoluteTimeGetCurrent() - s) * 1e3)
        }
        let m = median(ts)
        let bytesMoved = Double(bufA.length + bufB.length) // read A + write B
        return (m, (bytesMoved / 1e9) / (m / 1e3))
    }
}

// MARK: - Main On-Device CoreAI ANE / Dual-ANE / ANE+Metal Probe

private func runCoreAIAneProbe(_ emit: @escaping @Sendable (String) -> Void) async {
    let fm = FileManager.default
    let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first!
    let probeDir = docs.appendingPathComponent("ane_probe")
    let gdnURL = probeDir.appendingPathComponent("qwen4_gdn_fullop_1L.aimodel")
    let gdnCopyURL = probeDir.appendingPathComponent("qwen4_gdn_fullop_1L_B.aimodel")
    let denseURL = probeDir.appendingPathComponent("qwen4_dense_4L_proj.aimodel")
    let denseCopyURL = probeDir.appendingPathComponent("qwen4_dense_4L_proj_B.aimodel")
    let allURLs = [gdnURL, gdnCopyURL, denseURL, denseCopyURL]

    emit("=== Qwen4-35B-A3B On-Device iPhone-A20-Pro CoreAI ANE & Dual-ANE Probe ===")
    emit(String(format: "OS: %@ | deviceArch=%@ | ComputeUnits=%@ | RAM=%.2f GiB",
                ProcessInfo.processInfo.operatingSystemVersionString,
                AIModel.deviceArchitectureName,
                "\(ComputeUnitKind.availableKinds)",
                Double(ProcessInfo.processInfo.physicalMemory) / (1024.0 * 1024.0 * 1024.0)))
    emit(String(format: "Start: footprint=%.1f MB | avail=%.1f MB | thermal=%@",
                physFootprintMB(), availMemMB(), thermalStr()))

    do {
        // Make sibling copies so we can test 2 truly independent AIModel URLs (rules out per-model lock!)
        if fm.fileExists(atPath: gdnURL.path), !fm.fileExists(atPath: gdnCopyURL.path) {
            try fm.copyItem(at: gdnURL, to: gdnCopyURL)
        }
        if fm.fileExists(atPath: denseURL.path), !fm.fileExists(atPath: denseCopyURL.path) {
            try fm.copyItem(at: denseURL, to: denseCopyURL)
        }

        let aneOpts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let gpuOpts = SpecializationOptions(preferredComputeUnitKind: .gpu)

        // ------------------------------------------------------------------
        // SUITE 1: Full-Op 1-Layer Qwen4 GDN (45.22M params, 22.7 MB LUT4)
        // ------------------------------------------------------------------
        emit("\n--- [Suite 1] Full-Op 1L Qwen4 GDN on A20 Pro ANE (22.7 MB LUT4) ---")
        do {
            let fp0 = physFootprintMB()
            let t0 = CFAbsoluteTimeGetCurrent()
            let mGdnA = try await AIModel.specialize(contentsOf: gdnURL, options: aneOpts, cache: .default, cachePolicy: .default)
            let loadMs = (CFAbsoluteTimeGetCurrent() - t0) * 1e3
            emit(String(format: "Loaded qwen4_gdn_fullop_1L (ANE) in %.0f ms | fns=%@ | fp=%.1f MB (%+.1f MB)",
                        loadMs, "\(mGdnA.functionNames)", physFootprintMB(), physFootprintMB() - fp0))

            var singleMed: [String: Double] = [:]
            for (ename, tokCount) in [("t1", 1), ("t4", 4), ("t8", 8)] {
                if let fn = try mGdnA.loadFunction(named: ename) {
                    let r = try await benchSingle(fn, warmup: 5, iters: 40)
                    singleMed[ename] = r.medMs
                    emit(String(format: "  [GDN 1L ANE %@ T=%d] first=%6.1f ms | med=%5.2f ms (p10=%5.2f) | proj 30L=%5.2f ms (%.2f ms/tok) | thermal=%@",
                                ename, tokCount, r.firstMs, r.medMs, r.p10Ms, r.medMs * 30.0, (r.medMs * 30.0) / Double(tokCount), thermalStr()))
                }
            }

            // Dual-ANE concurrency on GDN 1L: (a) 2x same model, (b) 2x separate model URL, (c) 4x same model
            if let fn4A = try mGdnA.loadFunction(named: "t4"), let base4 = singleMed["t4"] {
                let c2same = try await benchConcurrent([fn4A, fn4A], warmup: 3, iters: 30)
                let scale2s = (2.0 * base4) / c2same.medWallMs
                emit(String(format: "  [Dual-ANE GDN t4 x2 SAME model] wall=%.2f ms (p10=%.2f) vs 1x=%.2f ms -> %.2fx throughput (%.2f ms/call)",
                            c2same.medWallMs, c2same.p10WallMs, base4, scale2s, c2same.medWallMs / 2.0))

                let mGdnB = try await AIModel.specialize(contentsOf: gdnCopyURL, options: aneOpts, cache: .default, cachePolicy: .default)
                if let fn4B = try mGdnB.loadFunction(named: "t4") {
                    let c2sep = try await benchConcurrent([fn4A, fn4B], warmup: 3, iters: 30)
                    let scale2d = (2.0 * base4) / c2sep.medWallMs
                    emit(String(format: "  [Dual-ANE GDN t4 x2 TWO models] wall=%.2f ms (p10=%.2f) vs 1x=%.2f ms -> %.2fx throughput (%.2f ms/call)",
                                c2sep.medWallMs, c2sep.p10WallMs, base4, scale2d, c2sep.medWallMs / 2.0))
                }
                if let fn8A = try mGdnA.loadFunction(named: "t8"), let fn8B = try mGdnB.loadFunction(named: "t8"), let base8 = singleMed["t8"] {
                    let c2_8 = try await benchConcurrent([fn8A, fn8B], warmup: 3, iters: 25)
                    let scale8 = (2.0 * base8) / c2_8.medWallMs
                    emit(String(format: "  [Dual-ANE GDN t8 x2 TWO models] wall=%.2f ms (p10=%.2f) vs 1x=%.2f ms -> %.2fx throughput (%.2f ms/call)",
                                c2_8.medWallMs, c2_8.p10WallMs, base8, scale8, c2_8.medWallMs / 2.0))
                }
            }
        }

        // ------------------------------------------------------------------
        // SUITE 2: 4-Layer Qwen4 Dense Trunk (175.37M params, 86.1 MB LUT4)
        // ------------------------------------------------------------------
        emit("\n--- [Suite 2] 4L Qwen4 Dense Chunk (3 GDN + 1 QSA, 86.1 MB LUT4) ---")
        do {
            let fp0 = physFootprintMB()
            let t0 = CFAbsoluteTimeGetCurrent()
            let mDenseA = try await AIModel.specialize(contentsOf: denseURL, options: aneOpts, cache: .default, cachePolicy: .default)
            let loadMs = (CFAbsoluteTimeGetCurrent() - t0) * 1e3
            emit(String(format: "Loaded qwen4_dense_4L_proj (ANE) in %.0f ms | fns=%@ | fp=%.1f MB (%+.1f MB) | avail=%.1f MB",
                        loadMs, "\(mDenseA.functionNames)", physFootprintMB(), physFootprintMB() - fp0, availMemMB()))

            var baseDense: [String: Double] = [:]
            for (ename, tokCount) in [("t1", 1), ("t4", 4), ("p64", 64), ("p128", 128)] {
                if let fn = try mDenseA.loadFunction(named: ename) {
                    let r = try await benchSingle(fn, warmup: 5, iters: 30)
                    baseDense[ename] = r.medMs
                    let proj40 = r.medMs * 10.0
                    let tps40 = Double(tokCount) / (proj40 / 1e3)
                    emit(String(format: "  [Dense 4L ANE %@ T=%3d] first=%6.1f ms | med=%5.2f ms (p10=%5.2f) | proj 40L=%6.2f ms (%7.1f t/s) | thermal=%@",
                                ename, tokCount, r.firstMs, r.medMs, r.p10Ms, proj40, tps40, thermalStr()))
                }
            }

            // Dual-ANE concurrency on 4L Dense (same model & two independent models!)
            let mDenseB = try await AIModel.specialize(contentsOf: denseCopyURL, options: aneOpts, cache: .default, cachePolicy: .default)
            emit(String(format: "Loaded 2nd Dense 4L handle (ANE) | fp=%.1f MB | avail=%.1f MB", physFootprintMB(), availMemMB()))

            for (ename, tokCount) in [("t4", 4), ("p64", 64), ("p128", 128)] {
                if let fnA = try mDenseA.loadFunction(named: ename),
                   let fnB = try mDenseB.loadFunction(named: ename),
                   let b = baseDense[ename] {
                    let cSame = try await benchConcurrent([fnA, fnA], warmup: 3, iters: 25)
                    let cTwo  = try await benchConcurrent([fnA, fnB], warmup: 3, iters: 25)
                    let eff40Two = (cTwo.medWallMs / 2.0) * 10.0
                    let tpsTwo = Double(tokCount) / (eff40Two / 1e3)
                    emit(String(format: "  [Dual-ANE Dense 4L %@ x2] SAME=%.2f ms (%.2fx) | TWO=%.2f ms (%.2fx, eff40L=%.2f ms -> %.1f t/s)",
                                ename, cSame.medWallMs, (2.0 * b) / cSame.medWallMs,
                                cTwo.medWallMs, (2.0 * b) / cTwo.medWallMs, eff40Two, tpsTwo))
                }
            }

            // ------------------------------------------------------------------
            // SUITE 3: True Simultaneous CoreAI ANE + Metal GPU Overlap
            // ------------------------------------------------------------------
            emit("\n--- [Suite 3] Simultaneous CoreAI ANE + Metal GPU Overlap (A20 Pro) ---")
            if let gpu = MetalOverlapWorker(mb: 64),
               let fnT4 = try mDenseA.loadFunction(named: "t4"),
               let fnP64 = try mDenseA.loadFunction(named: "p64") {
                let gSolo = gpu.bench(iters: 30)
                emit(String(format: "  [Metal GPU solo] 128 MB R+W+FMA: med=%.2f ms (%.1f GB/s) | thermal=%@",
                            gSolo.medMs, gSolo.gbps, thermalStr()))

                for (label, fn, bAne) in [("ANE t4", fnT4, baseDense["t4"] ?? 0), ("ANE p64", fnP64, baseDense["p64"] ?? 0)] {
                    let call = BoundCall(fn: fn)
                    let iters = 30
                    let wall0 = CFAbsoluteTimeGetCurrent()
                    async let aneTask: Double = {
                        var ts: [Double] = []
                        for _ in 0..<iters {
                            let s = CFAbsoluteTimeGetCurrent()
                            try await call.runOnce()
                            ts.append((CFAbsoluteTimeGetCurrent() - s) * 1e3)
                        }
                        return median(ts)
                    }()
                    async let gpuTask: Double = {
                        var ts: [Double] = []
                        for _ in 0..<iters {
                            let s = CFAbsoluteTimeGetCurrent()
                            gpu.runOnce()
                            ts.append((CFAbsoluteTimeGetCurrent() - s) * 1e3)
                        }
                        return median(ts)
                    }()
                    let (aConc, gConc) = try await (aneTask, gpuTask)
                    let wallMs = (CFAbsoluteTimeGetCurrent() - wall0) * 1e3
                    let seqEst = (bAne + gSolo.medMs) * Double(iters)
                    emit(String(format: "  [OVERLAP %@ + Metal GPU] ANE=%.2f ms (vs %.2f solo, %+.1f%%) | GPU=%.2f ms (vs %.2f solo, %+.1f%%) | wall=%.0f ms vs seq=%.0f ms (%.2fx overlap) | thermal=%@",
                                label, aConc, bAne, (aConc / bAne - 1.0) * 100.0,
                                gConc, gSolo.medMs, (gConc / gSolo.medMs - 1.0) * 100.0,
                                wallMs, seqEst, seqEst / wallMs, thermalStr()))
                }
            }

            // ------------------------------------------------------------------
            // SUITE 4: CoreAI ANE vs CoreAI GPU (Same 4L Dense .aimodel)
            // ------------------------------------------------------------------
            emit("\n--- [Suite 4] CoreAI GPU Reference (Same 4L Dense .aimodel) ---")
            let mDenseGPU = try await AIModel.specialize(contentsOf: denseURL, options: gpuOpts, cache: .default, cachePolicy: .default)
            for (ename, tokCount) in [("t1", 1), ("t4", 4), ("p64", 64), ("p128", 128)] {
                if let fn = try mDenseGPU.loadFunction(named: ename) {
                    let r = try await benchSingle(fn, warmup: 5, iters: 25)
                    let bAne = baseDense[ename] ?? 1.0
                    emit(String(format: "  [Dense 4L GPU %@ T=%3d] med=%5.2f ms (p10=%5.2f) | ANE speedup=%.2fx | thermal=%@",
                                ename, tokCount, r.medMs, r.p10Ms, r.medMs / bAne, thermalStr()))
                }
            }
        }
    } catch {
        emit("ERROR during CoreAI ANE probe: \(error)")
    }

    // ------------------------------------------------------------------
    // MANDATORY STRICT CLEANUP (ALWAYS RUNS)
    // ------------------------------------------------------------------
    emit("\n--- [CLEANUP] Purging AIModelCache & Temporary .aimodel Files ---")
    for u in allURLs {
        do {
            try AIModelCache.default.deleteEntries(for: u)
        } catch {
            emit("  note: deleteEntries(\(u.lastPathComponent)): \(error)")
        }
    }
    do {
        try AIModelCache.default.deleteAll()
        emit("  [CLEANUP] AIModelCache.default.deleteAll(): OK")
    } catch {
        emit("  [CLEANUP] AIModelCache.default.deleteAll() error: \(error)")
    }
    if fm.fileExists(atPath: probeDir.path) {
        do {
            try fm.removeItem(at: probeDir)
            emit("  [CLEANUP] Removed Documents/ane_probe/: OK")
        } catch {
            emit("  [CLEANUP] Failed to remove Documents/ane_probe/: \(error)")
        }
    }
    emit(String(format: "=== ANE PROBE DONE | final fp=%.1f MB | avail=%.1f MB | thermal=%@ ===",
                physFootprintMB(), availMemMB(), thermalStr()))
}

// MARK: - Real-Weight blk.0 On-Device iPhone-A20-Pro ANE Numerical Parity & Speed Gate

private func copyFP16IntoSurf(_ data: Data, _ buf: SurfBuf) {
    // Packed input shape [1, C, 1, T] -> strided IOSurface [1, C, 1, T] with rowStride = strides[rank-2]
    let shape = buf.d.shape, st = buf.d.preferredStrides
    let width = shape.last ?? 1
    let rowStride = shape.count >= 2 ? st[shape.count - 2] : width
    let nRows = max(1, shape.dropLast().reduce(1, *))
    buf.surface.lock(options: [], seed: nil)
    defer { buf.surface.unlock(options: [], seed: nil) }
    let dst = buf.surface.baseAddress.assumingMemoryBound(to: UInt16.self)
    data.withUnsafeBytes { raw in
        let src = raw.bindMemory(to: UInt16.self)
        for r in 0..<nRows {
            let sOff = r * width
            let dOff = r * rowStride
            for c in 0..<width {
                dst[dOff + c] = src[sOff + c]
            }
        }
    }
}

private func readFP16FromSurf(_ buf: SurfBuf) -> [Float] {
    let shape = buf.d.shape, st = buf.d.preferredStrides
    let width = shape.last ?? 1
    let rowStride = shape.count >= 2 ? st[shape.count - 2] : width
    let nRows = max(1, shape.dropLast().reduce(1, *))
    var out = [Float](repeating: 0, count: nRows * width)
    buf.surface.lock(options: .readOnly, seed: nil)
    defer { buf.surface.unlock(options: .readOnly, seed: nil) }
    let src = buf.surface.baseAddress.assumingMemoryBound(to: Float16.self)
    for r in 0..<nRows {
        let sOff = r * rowStride
        let dOff = r * width
        for c in 0..<width {
            out[dOff + c] = Float(src[sOff + c])
        }
    }
    return out
}

private func readFP16File(_ url: URL) throws -> [Float] {
    let data = try Data(contentsOf: url)
    let count = data.count / 2
    var out = [Float](repeating: 0, count: count)
    data.withUnsafeBytes { raw in
        let p = raw.bindMemory(to: Float16.self)
        for i in 0..<count { out[i] = Float(p[i]) }
    }
    return out
}

private func parityMetrics(_ a: [Float], _ b: [Float]) -> (cos: Double, relRmse: Double, maxAbs: Double, finite: Bool) {
    let n = min(a.count, b.count)
    var dot = 0.0, na = 0.0, nb = 0.0, e2 = 0.0, mx = 0.0
    var fin = true
    for i in 0..<n {
        let x = Double(a[i]), y = Double(b[i])
        if !x.isFinite { fin = false; continue }
        dot += x * y; na += x * x; nb += y * y
        let d = abs(x - y)
        e2 += d * d
        if d > mx { mx = d }
    }
    let cos = dot / (sqrt(na * nb) + 1e-12)
    let rel = sqrt(e2 / Double(max(1, n))) / (sqrt(nb / Double(max(1, n))) + 1e-12)
    return (cos, rel, mx, fin)
}

private func top8Overlap(_ a: [Float], _ b: [Float], nExperts: Int = 256, T: Int = 4) -> (matched: Int, total: Int) {
    // Shape [1, 256, 1, 4] -> element (e, t) is at e * T + t
    var matched = 0
    for t in 0..<T {
        let topA = Set((0..<nExperts).sorted { a[$0 * T + t] > a[$1 * T + t] }.prefix(8))
        let topB = Set((0..<nExperts).sorted { b[$0 * T + t] > b[$1 * T + t] }.prefix(8))
        matched += topA.intersection(topB).count
    }
    return (matched, 8 * T)
}

private func runRealBlk0AneVerify(_ emit: @escaping @Sendable (String) -> Void) async {
    let fm = FileManager.default
    let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first!
    let dir = docs.appendingPathComponent("real_blk0")
    let fp16URL = dir.appendingPathComponent("qwen4_real_blk0_fp16.aimodel")
    let lut4URL = dir.appendingPathComponent("qwen4_real_blk0_lut4.aimodel")

    emit("=== Qwen4-35B-A3B REAL-WEIGHT blk.0 On-Device iPhone-A20-Pro (h19p) CoreAI ANE Parity & Speed ===")
    emit(String(format: "OS: %@ | deviceArch=%@ | start fp=%.1f MB | thermal=%@",
                ProcessInfo.processInfo.operatingSystemVersionString, AIModel.deviceArchitectureName,
                physFootprintMB(), thermalStr()))

    do {
        let inData = try Data(contentsOf: dir.appendingPathComponent("in_res_hc_t4.f16"))
        let refMid = try readFP16File(dir.appendingPathComponent("ref_res_hc_mid_t4.f16"))
        let refSh  = try readFP16File(dir.appendingPathComponent("ref_shexp_out_t4.f16"))
        let refRtr = try readFP16File(dir.appendingPathComponent("ref_router_t4.f16"))
        let aneOpts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)

        for (label, url) in [("REAL blk.0 FP16 (91.8 MB)", fp16URL), ("REAL blk.0 LUT4 (23.2 MB)", lut4URL)] {
            emit("\n--- \(label) on A20 Pro ANE ---")
            let t0 = CFAbsoluteTimeGetCurrent()
            let m = try await AIModel.specialize(contentsOf: url, options: aneOpts, cache: .default, cachePolicy: .default)
            let loadMs = (CFAbsoluteTimeGetCurrent() - t0) * 1e3
            emit(String(format: "Loaded in %.0f ms | fns=%@ | fp=%.1f MB | avail=%.1f MB",
                        loadMs, "\(m.functionNames)", physFootprintMB(), availMemMB()))

            if let fn4 = try m.loadFunction(named: "t4") {
                let call = BoundCall(fn: fn4)
                if let idx = call.inNames.firstIndex(of: "res_hc") {
                    copyFP16IntoSurf(inData, call.inBufs[idx])
                }
                // Run once for exact numerical parity check against llama.cpp BF16 reference!
                try await call.runOnce()
                if let idx = call.outNames.firstIndex(of: "res_hc_mid") {
                    let got = readFP16FromSurf(call.outBufs[idx])
                    let pm = parityMetrics(got, refMid)
                    emit(String(format: "  [ANE PARITY res_hc_mid] cos=%.6f | rel_rmse=%.5f | max_abs=%.5f | finite=%@",
                                pm.cos, pm.relRmse, pm.maxAbs, "\(pm.finite)"))
                }
                if let idx = call.outNames.firstIndex(of: "shexp_out") {
                    let got = readFP16FromSurf(call.outBufs[idx])
                    let pm = parityMetrics(got, refSh)
                    emit(String(format: "  [ANE PARITY shexp_out ] cos=%.6f | rel_rmse=%.5f | max_abs=%.5f | finite=%@",
                                pm.cos, pm.relRmse, pm.maxAbs, "\(pm.finite)"))
                }
                if let idx = call.outNames.firstIndex(of: "router_logits") {
                    let got = readFP16FromSurf(call.outBufs[idx])
                    let pm = parityMetrics(got, refRtr)
                    let ov = top8Overlap(got, refRtr)
                    emit(String(format: "  [ANE PARITY router    ] cos=%.6f | rel_rmse=%.5f | top-8 overlap=%d/%d (%.1f%%)",
                                pm.cos, pm.relRmse, ov.matched, ov.total, 100.0 * Double(ov.matched) / Double(ov.total)))
                }
                let r4 = try await benchSingle(fn4, warmup: 5, iters: 40)
                emit(String(format: "  [ANE SPEED T=4] med=%.2f ms/L (p10=%.2f) | proj 30L GDN=%.2f ms (%.2f ms/tok) | thermal=%@",
                            r4.medMs, r4.p10Ms, r4.medMs * 30.0, (r4.medMs * 30.0) / 4.0, thermalStr()))
            }
            if let fn1 = try m.loadFunction(named: "t1") {
                let r1 = try await benchSingle(fn1, warmup: 5, iters: 40)
                emit(String(format: "  [ANE SPEED T=1] med=%.2f ms/L (p10=%.2f) | proj 30L GDN=%.2f ms | thermal=%@",
                            r1.medMs, r1.p10Ms, r1.medMs * 30.0, thermalStr()))
            }
        }
    } catch {
        emit("ERROR during real blk.0 ANE verify: \(error)")
    }

    // MANDATORY STRICT CLEANUP
    emit("\n--- [CLEANUP] Purging AIModelCache & Documents/real_blk0/ ---")
    try? AIModelCache.default.deleteEntries(for: fp16URL)
    try? AIModelCache.default.deleteEntries(for: lut4URL)
    do {
        try AIModelCache.default.deleteAll()
        emit("  [CLEANUP] AIModelCache.default.deleteAll(): OK")
    } catch {
        emit("  [CLEANUP] AIModelCache.default.deleteAll() err: \(error)")
    }
    if fm.fileExists(atPath: dir.path) {
        try? fm.removeItem(at: dir)
        emit("  [CLEANUP] Removed Documents/real_blk0/: OK")
    }
    emit(String(format: "=== REAL BLK0 ANE VERIFY DONE | final fp=%.1f MB | avail=%.1f MB | thermal=%@ ===",
                physFootprintMB(), availMemMB(), thermalStr()))
}

private func runRealGdnOnlyAneVerify(_ emit: @escaping @Sendable (String) -> Void) async {
    let fm = FileManager.default
    let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first!
    let dir = docs.appendingPathComponent("gdn_only_blk0")

    emit("=== Qwen4-35B-A3B REAL-WEIGHT blk.0 GDN (.aimodelc 100% fullyPlacedOnANE sweep) on iPhone-A20-Pro (h19p) ANE ===")
    emit(String(format: "OS: %@ | deviceArch=%@ | start fp=%.1f MB | thermal=%@",
                ProcessInfo.processInfo.operatingSystemVersionString, AIModel.deviceArchitectureName,
                physFootprintMB(), thermalStr()))

    do {
        let in4Data = try Data(contentsOf: dir.appendingPathComponent("in_cur_t4.f16"))
        let ref4Out = try readFP16File(dir.appendingPathComponent("ref_gdn_out_t4.f16"))
        let in64Data = try Data(contentsOf: dir.appendingPathComponent("in_cur_p64.f16"))
        let ref64Out = try readFP16File(dir.appendingPathComponent("ref_gdn_out_p64.f16"))
        let aneOpts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let pkgs = (try fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil))
            .filter { $0.pathExtension == "aimodelc" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }

        for url in pkgs {
            let label = url.lastPathComponent
            emit("\n--- \(label) on A20 Pro ANE ---")
            let t0 = CFAbsoluteTimeGetCurrent()
            let m = try await AIModel(contentsOf: url, options: aneOpts)
            let loadMs = (CFAbsoluteTimeGetCurrent() - t0) * 1e3
            emit(String(format: "Loaded in %.0f ms | fns=%@ | fp=%.1f MB | avail=%.1f MB",
                        loadMs, "\(m.functionNames)", physFootprintMB(), availMemMB()))

            if let fn4 = try m.loadFunction(named: "t4") {
                let call = BoundCall(fn: fn4)
                if let idx = call.inNames.firstIndex(of: "cur") {
                    copyFP16IntoSurf(in4Data, call.inBufs[idx])
                }
                try await call.runOnce()
                if let idx = call.outNames.firstIndex(of: "gdn_out") {
                    let got = readFP16FromSurf(call.outBufs[idx])
                    let pm = parityMetrics(got, ref4Out)
                    emit(String(format: "  [ANE PARITY t4  gdn_out] cos=%.6f | rel_rmse=%.5f | max_abs=%.5f | finite=%@",
                                pm.cos, pm.relRmse, pm.maxAbs, "\(pm.finite)"))
                }
                let r4 = try await benchSingle(fn4, warmup: 5, iters: 40)
                emit(String(format: "  [ANE SPEED T=4 ] med=%.2f ms/L (p10=%.2f) | proj 30L=%.2f ms (%.2f ms/tok) | thermal=%@",
                            r4.medMs, r4.p10Ms, r4.medMs * 30.0, (r4.medMs * 30.0) / 4.0, thermalStr()))
            }
            if let fn1 = try m.loadFunction(named: "t1") {
                let r1 = try await benchSingle(fn1, warmup: 5, iters: 40)
                emit(String(format: "  [ANE SPEED T=1 ] med=%.2f ms/L (p10=%.2f) | proj 30L=%.2f ms | thermal=%@",
                            r1.medMs, r1.p10Ms, r1.medMs * 30.0, thermalStr()))
            }
            if let fn64 = try m.loadFunction(named: "p64") {
                let call = BoundCall(fn: fn64)
                if let idx = call.inNames.firstIndex(of: "cur") {
                    copyFP16IntoSurf(in64Data, call.inBufs[idx])
                }
                try await call.runOnce()
                if let idx = call.outNames.firstIndex(of: "gdn_out") {
                    let got = readFP16FromSurf(call.outBufs[idx])
                    let pm = parityMetrics(got, ref64Out)
                    emit(String(format: "  [ANE PARITY p64 gdn_out] cos=%.6f | rel_rmse=%.5f | max_abs=%.5f | finite=%@",
                                pm.cos, pm.relRmse, pm.maxAbs, "\(pm.finite)"))
                }
                let r64 = try await benchSingle(fn64, warmup: 5, iters: 30)
                let tps30L = (64.0 / (r64.medMs * 30.0 / 1000.0))
                emit(String(format: "  [ANE SPEED P=64] med=%.2f ms/L (p10=%.2f) | proj 30L=%.1f ms (%.0f tok/s) | thermal=%@",
                            r64.medMs, r64.p10Ms, r64.medMs * 30.0, tps30L, thermalStr()))
            }
        }
    } catch {
        emit("ERROR during real GDN-only ANE verify: \(error)")
    }

    emit("\n--- [CLEANUP] Purging AIModelCache & Documents/gdn_only_blk0/ ---")
    do {
        try AIModelCache.default.deleteAll()
        emit("  [CLEANUP] AIModelCache.default.deleteAll(): OK")
    } catch {
        emit("  [CLEANUP] AIModelCache.default.deleteAll() err: \(error)")
    }
    if fm.fileExists(atPath: dir.path) {
        try? fm.removeItem(at: dir)
        emit("  [CLEANUP] Removed Documents/gdn_only_blk0/: OK")
    }
    emit(String(format: "=== REAL GDN-ONLY ANE VERIFY DONE | final fp=%.1f MB | avail=%.1f MB | thermal=%@ ===",
                physFootprintMB(), availMemMB(), thermalStr()))
}

// MARK: - Hybrid CoreAI ANE (GDN + Shared Expert) + Metal 4 Routed-MoE + Zero-Copy IOSurface + SSD Prefetch

private func runHybridAneMetalBench(_ emit: @escaping @Sendable (String) -> Void) async {
    let fm = FileManager.default
    let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first!
    let dir = docs.appendingPathComponent("hybrid_blk0")
    let gdnURL = dir.appendingPathComponent("blk0_gdn_int8.aimodelc")
    let shURL  = dir.appendingPathComponent("blk0_shexp_int8.aimodelc")
    let ggufURL = docs.appendingPathComponent("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf")

    emit("=== Qwen4-35B-A3B HYBRID ENGINE BENCH: Real ANE (GDN+ShExp QCONV_INT8) + Zero-Copy IOSurface + Metal 4 MoE + F_NOCACHE SSD ===")
    emit(String(format: "OS: %@ | deviceArch=%@ | start fp=%.1f MB | avail=%.1f MB | thermal=%@",
                ProcessInfo.processInfo.operatingSystemVersionString, AIModel.deviceArchitectureName,
                physFootprintMB(), availMemMB(), thermalStr()))

    guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else {
        emit("FATAL: Metal unavailable")
        return
    }

    // Real Metal 4 shaders:
    //  1. mhc_router_kernel: 4-stream mHC residual mix + 256-expert router gate on zero-copy ANE IOSurface output
    //  2. decode_moe_lut4:   T=4 batched routed-MoE (16 unique active experts x gate+up+SiLU+down, 4-bit LUT weights)
    //  3. prefill_moe_sg:    16x16x16 simdgroup_matrix MoE GEMM for single-pass 4K/8K prefill
    let mslSource = """
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;

    // Zero-copy consumer of ANE gdn_out [1, 2048, 1, T] + router gate [256, 2048] -> logits [T, 256] + residual [T, 2048]
    kernel void mhc_and_router(
            device const half *ane_gdn [[buffer(0)]],
            device const half *w_gate  [[buffer(1)]],
            device half       *h_out   [[buffer(2)]],
            device float      *r_out   [[buffer(3)]],
            constant uint     &T       [[buffer(4)]],
            uint2 gid                  [[thread_position_in_grid]]) {
        uint t = gid.y;
        uint e = gid.x; // 0..255
        if (t >= T || e >= 256) return;
        float acc = 0.0f;
        // ANE layout is NCHW (1, 2048, 1, T) -> element (c, t) is at c * T + t
        device const half *wg = w_gate + e * 2048;
        for (uint c = 0; c < 2048; c += 4) {
            float v0 = float(ane_gdn[(c + 0) * T + t]);
            float v1 = float(ane_gdn[(c + 1) * T + t]);
            float v2 = float(ane_gdn[(c + 2) * T + t]);
            float v3 = float(ane_gdn[(c + 3) * T + t]);
            acc += v0 * float(wg[c + 0]) + v1 * float(wg[c + 1]) + v2 * float(wg[c + 2]) + v3 * float(wg[c + 3]);
            if (e < 8) {
                uint co = e * 256 + (c >> 3);
                if (co < 2048) h_out[t * 2048 + co] = half(v0);
            }
        }
        r_out[t * 256 + e] = acc;
    }

    // Real T=4 decode routed-MoE kernel (16 unique active experts, packed 4-bit weights, 1 simdgroup per 4 output rows)
    // Grid: (N/4, n_exps, 1), TG: (32, 1, 1)
    kernel void decode_moe_lut4_t4(
            device const half  *X   [[buffer(0)]], // [4, K]
            device const uchar *W4  [[buffer(1)]], // [n_exps, N, K/2]
            device const half  *LUT [[buffer(2)]], // [16]
            device half        *Y   [[buffer(3)]], // [n_exps, 4, N]
            constant uint      &N   [[buffer(4)]],
            constant uint      &K   [[buffer(5)]],
            uint2 tgid              [[threadgroup_position_in_grid]],
            uint  lane              [[thread_index_in_simdgroup]]) {
        uint n0 = tgid.x * 4;
        uint e  = tgid.y;
        if (n0 >= N) return;
        uint row = lane >> 3;        // 0..3 -> output row offset
        uint sub = lane & 7;         // 0..7 -> 8 lanes split K
        uint n = n0 + row;
        uint halfK = K >> 1;
        device const uchar *wrow = W4 + (e * N + n) * halfK;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint kb = sub; kb < halfK; kb += 8) {
            uchar p = wrow[kb];
            float w0 = float(LUT[p & 0xF]);
            float w1 = float(LUT[p >> 4]);
            uint k = kb << 1;
            a0 += w0 * float(X[0 * K + k]) + w1 * float(X[0 * K + k + 1]);
            a1 += w0 * float(X[1 * K + k]) + w1 * float(X[1 * K + k + 1]);
            a2 += w0 * float(X[2 * K + k]) + w1 * float(X[2 * K + k + 1]);
            a3 += w0 * float(X[3 * K + k]) + w1 * float(X[3 * K + k + 1]);
        }
        // Reduce across the 8 sub-lanes (XOR shuffle 4, 2, 1)
        for (uint off = 4; off >= 1; off >>= 1) {
            a0 += simd_shuffle_xor(a0, off);
            a1 += simd_shuffle_xor(a1, off);
            a2 += simd_shuffle_xor(a2, off);
            a3 += simd_shuffle_xor(a3, off);
        }
        if (sub == 0) {
            Y[(e * 4 + 0) * N + n] = half(a0);
            Y[(e * 4 + 1) * N + n] = half(a1);
            Y[(e * 4 + 2) * N + n] = half(a2);
            Y[(e * 4 + 3) * N + n] = half(a3);
        }
    }

    // Real 16x16x16 simdgroup_matrix MoE GEMM for single-pass 4K/8K prefill
    kernel void prefill_moe_lut4_sg(
            device const half  *X   [[buffer(0)]], // [M, K]
            device const uchar *W4  [[buffer(1)]], // [n_exps, N, K/2]
            device const half  *LUT [[buffer(2)]], // [16]
            device half        *Y   [[buffer(3)]], // [n_exps, M, N]
            constant uint      &M   [[buffer(4)]],
            constant uint      &N   [[buffer(5)]],
            constant uint      &K   [[buffer(6)]],
            uint3 tgid              [[threadgroup_position_in_grid]],
            uint  lane              [[thread_index_in_simdgroup]]) {
        const uint n0 = tgid.x * 16;
        const uint m0 = tgid.y * 16;
        const uint e  = tgid.z;
        if (n0 >= N || m0 >= M) return;
        threadgroup half sX[256];
        threadgroup half sW[256];
        simdgroup_matrix<half, 8, 8> acc00 = make_filled_simdgroup_matrix<half, 8, 8>(half(0));
        simdgroup_matrix<half, 8, 8> acc01 = make_filled_simdgroup_matrix<half, 8, 8>(half(0));
        simdgroup_matrix<half, 8, 8> acc10 = make_filled_simdgroup_matrix<half, 8, 8>(half(0));
        simdgroup_matrix<half, 8, 8> acc11 = make_filled_simdgroup_matrix<half, 8, 8>(half(0));
        const uint w_exp_off = e * N * (K >> 1);
        const uint x_row_base = m0 * K;
        for (uint k0 = 0; k0 < K; k0 += 16) {
            for (uint idx = lane; idx < 256; idx += 32) {
                sX[idx] = X[x_row_base + (idx >> 4) * K + (k0 + (idx & 15))];
            }
            for (uint bidx = lane; bidx < 128; bidx += 32) {
                uint n_loc = bidx >> 3;
                uint k_pair = (bidx & 7) << 1;
                uchar packed = W4[w_exp_off + (n0 + n_loc) * (K >> 1) + ((k0 + k_pair) >> 1)];
                sW[(k_pair + 0) * 16 + n_loc] = LUT[packed & 0xF];
                sW[(k_pair + 1) * 16 + n_loc] = LUT[packed >> 4];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
            simdgroup_load(a0, sX, 16, ulong2(0, 0));
            simdgroup_load(a1, sX, 16, ulong2(0, 8));
            simdgroup_load(b0, sW, 16, ulong2(0, 0));
            simdgroup_load(b1, sW, 16, ulong2(8, 0));
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_load(a0, sX, 16, ulong2(8, 0));
            simdgroup_load(a1, sX, 16, ulong2(8, 8));
            simdgroup_load(b0, sW, 16, ulong2(0, 8));
            simdgroup_load(b1, sW, 16, ulong2(8, 8));
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        device half *y_ptr = Y + e * M * N + m0 * N + n0;
        simdgroup_store(acc00, y_ptr, N, ulong2(0, 0));
        simdgroup_store(acc01, y_ptr, N, ulong2(8, 0));
        simdgroup_store(acc10, y_ptr, N, ulong2(0, 8));
        simdgroup_store(acc11, y_ptr, N, ulong2(8, 8));
    }
    """

    let fd = Darwin.open(ggufURL.path, O_RDONLY)
    if fd >= 0 {
        _ = fcntl(fd, F_NOCACHE, 1)
        _ = fcntl(fd, F_RDAHEAD, 0)
    }
    defer { if fd >= 0 { Darwin.close(fd) } }

    do {
        let lib = try await dev.makeLibrary(source: mslSource, options: nil)
        let psoRouter = try await dev.makeComputePipelineState(function: lib.makeFunction(name: "mhc_and_router")!)
        let psoDec    = try await dev.makeComputePipelineState(function: lib.makeFunction(name: "decode_moe_lut4_t4")!)
        let psoPre    = try await dev.makeComputePipelineState(function: lib.makeFunction(name: "prefill_moe_lut4_sg")!)

        // Load precompiled h19p .aimodelc packages (ZERO on-device compile!)
        let aneOpts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let tL0 = CFAbsoluteTimeGetCurrent()
        let mGdn = try await AIModel(contentsOf: gdnURL, options: aneOpts)
        let mSh  = try await AIModel(contentsOf: shURL, options: aneOpts)
        let loadMs = (CFAbsoluteTimeGetCurrent() - tL0) * 1e3
        emit(String(format: "Loaded .aimodelc in %.0f ms | GDN=%@ ShExp=%@ | fp=%.1f MB | avail=%.1f MB",
                    loadMs, "\(mGdn.functionNames)", "\(mSh.functionNames)", physFootprintMB(), availMemMB()))

        let fnGdn4   = try mGdn.loadFunction(named: "t4")!
        let fnGdn64  = try mGdn.loadFunction(named: "p64")!
        let fnGdn128 = try mGdn.loadFunction(named: "p128")!
        let fnSh4    = try mSh.loadFunction(named: "t4")!
        let fnSh64   = try mSh.loadFunction(named: "p64")!
        let fnSh128  = try mSh.loadFunction(named: "p128")!

        let callGdn4   = BoundCall(fn: fnGdn4)
        let callGdn64  = BoundCall(fn: fnGdn64)
        let callGdn128 = BoundCall(fn: fnGdn128)
        let callSh4    = BoundCall(fn: fnSh4)
        let callSh64   = BoundCall(fn: fnSh64)
        let callSh128  = BoundCall(fn: fnSh128)

        // --- 1. Numerical Parity & Zero-Copy IOSurface -> MTLBuffer Verification ---
        emit("\n--- [1] Real-Weight Parity (t4/p64/p128) & Zero-Copy IOSurface -> MTLBuffer Proof ---")
        let in4   = try Data(contentsOf: dir.appendingPathComponent("in_cur_t4.f16"))
        let ref4  = try readFP16File(dir.appendingPathComponent("ref_gdn_t4.f16"))
        let in64  = try Data(contentsOf: dir.appendingPathComponent("in_cur_p64.f16"))
        let ref64 = try readFP16File(dir.appendingPathComponent("ref_gdn_p64.f16"))
        let in128 = try Data(contentsOf: dir.appendingPathComponent("in_cur_p128.f16"))
        let ref128 = try readFP16File(dir.appendingPathComponent("ref_gdn_p128.f16"))
        let shRef4 = try readFP16File(dir.appendingPathComponent("ref_shexp_t4.f16"))
        let shRef64 = try readFP16File(dir.appendingPathComponent("ref_shexp_p64.f16"))

        copyFP16IntoSurf(in4, callGdn4.inBufs[callGdn4.inNames.firstIndex(of: "cur")!])
        try await callGdn4.runOnce()
        let gdnOutIdx4 = callGdn4.outNames.firstIndex(of: "gdn_out")!
        let gdn4Got = readFP16FromSurf(callGdn4.outBufs[gdnOutIdx4])
        let p4 = parityMetrics(gdn4Got, ref4)
        emit(String(format: "  GDN   t4   | cos=%.6f | rel_rmse=%.5f | max_abs=%.5f", p4.cos, p4.relRmse, p4.maxAbs))

        copyFP16IntoSurf(in64, callGdn64.inBufs[callGdn64.inNames.firstIndex(of: "cur")!])
        try await callGdn64.runOnce()
        let gdn64Got = readFP16FromSurf(callGdn64.outBufs[callGdn64.outNames.firstIndex(of: "gdn_out")!])
        let p64 = parityMetrics(gdn64Got, ref64)
        emit(String(format: "  GDN   p64  | cos=%.6f | rel_rmse=%.5f | max_abs=%.5f", p64.cos, p64.relRmse, p64.maxAbs))

        copyFP16IntoSurf(in128, callGdn128.inBufs[callGdn128.inNames.firstIndex(of: "cur")!])
        try await callGdn128.runOnce()
        let gdn128Got = readFP16FromSurf(callGdn128.outBufs[callGdn128.outNames.firstIndex(of: "gdn_out")!])
        let p128 = parityMetrics(gdn128Got, ref128)
        emit(String(format: "  GDN   p128 | cos=%.6f | rel_rmse=%.5f | max_abs=%.5f", p128.cos, p128.relRmse, p128.maxAbs))

        // Shared expert parity fed directly from ref4/ref64
        let ref4Data = try Data(contentsOf: dir.appendingPathComponent("ref_gdn_t4.f16"))
        let ref64Data = try Data(contentsOf: dir.appendingPathComponent("ref_gdn_p64.f16"))
        copyFP16IntoSurf(ref4Data, callSh4.inBufs[0])
        try await callSh4.runOnce()
        let ps4 = parityMetrics(readFP16FromSurf(callSh4.outBufs[0]), shRef4)
        emit(String(format: "  ShExp t4   | cos=%.6f | rel_rmse=%.5f | max_abs=%.5f", ps4.cos, ps4.relRmse, ps4.maxAbs))
        copyFP16IntoSurf(ref64Data, callSh64.inBufs[0])
        try await callSh64.runOnce()
        let ps64 = parityMetrics(readFP16FromSurf(callSh64.outBufs[0]), shRef64)
        emit(String(format: "  ShExp p64  | cos=%.6f | rel_rmse=%.5f | max_abs=%.5f", ps64.cos, ps64.relRmse, ps64.maxAbs))

        // Zero-copy IOSurface -> MTLBuffer wrapping!
        let gdnSurf4 = callGdn4.outBufs[gdnOutIdx4].surface
        IOSurfaceLock(gdnSurf4, .readOnly, nil)
        let surfBase = IOSurfaceGetBaseAddress(gdnSurf4)
        let surfAlloc = IOSurfaceGetAllocSize(gdnSurf4)
        let alignedAlloc = (surfAlloc + 16383) & ~16383
        let zeroCopyBuf = dev.makeBuffer(bytesNoCopy: surfBase, length: alignedAlloc, options: .storageModeShared, deallocator: nil)
        IOSurfaceUnlock(gdnSurf4, .readOnly, nil)
        let mtlGdnBuf: MTLBuffer = zeroCopyBuf ?? dev.makeBuffer(length: alignedAlloc, options: .storageModeShared)!
        emit(String(format: "  Zero-Copy IOSurface -> MTLBuffer: %@ | alloc=%d B (aligned=%d B)",
                    zeroCopyBuf != nil ? "TRUE (0 B copied!)" : "FALLBACK (memcpy)", surfAlloc, alignedAlloc))

        // --- Allocate bounded Metal 4 MoE buffers (Decode + Prefill) ---
        let E_DEC = 16       // 16 unique active experts per T=4 MTP3 cycle (realistic union of 4 x top-8)
        let E_CHUNK = 16     // 16 experts per single-pass prefill chunk (16 chunks = 256 experts/layer)
        let EXP_BYTES_4BIT = 1572864  // 3 * 2048 * 512 / 2 = 1.5 MiB/expert at 4-bit (conservative upper bound vs 1.03 MiB at 2.75 bpw)
        let EXP_BYTES_275  = 1081344  // Real IQ2_S/2.75 bpw expert size on disk!

        let bufWGate  = dev.makeBuffer(length: 256 * 2048 * 2, options: .storageModeShared)!
        let bufHOut   = dev.makeBuffer(length: 128 * 2048 * 2, options: .storageModeShared)!
        let bufROut   = dev.makeBuffer(length: 128 * 256 * 4, options: .storageModeShared)!
        let bufLut    = dev.makeBuffer(length: 16 * 2, options: .storageModeShared)!
        let bufDecW   = dev.makeBuffer(length: E_DEC * EXP_BYTES_4BIT, options: .storageModeShared)! // 24 MiB warm expert cache slice
        let bufDecH   = dev.makeBuffer(length: E_DEC * 4 * 1024 * 2, options: .storageModeShared)!
        let bufDecOut = dev.makeBuffer(length: E_DEC * 4 * 2048 * 2, options: .storageModeShared)!
        let bufStage  = [
            dev.makeBuffer(length: E_CHUNK * EXP_BYTES_4BIT, options: .storageModeShared)!,
            dev.makeBuffer(length: E_CHUNK * EXP_BYTES_4BIT, options: .storageModeShared)!,
        ]
        let bufPreH   = dev.makeBuffer(length: E_CHUNK * 128 * 1024 * 2, options: .storageModeShared)!
        let bufPreOut = dev.makeBuffer(length: E_CHUNK * 128 * 2048 * 2, options: .storageModeShared)!
        let bufMiss   = dev.makeBuffer(length: 8 * EXP_BYTES_275, options: .storageModeShared)! // 8.25 MiB SSD miss staging

        // Initialize LUT & weights deterministically
        let lutPtr = bufLut.contents().bindMemory(to: UInt16.self, capacity: 16)
        for i in 0..<16 { lutPtr[i] = Float16(Float(i - 8) * 0.01).bitPattern }
        memset(bufWGate.contents(), 0x38, bufWGate.length)
        memset(bufHOut.contents(), 0x3C, bufHOut.length)
        memset(bufDecW.contents(), 0x5A, bufDecW.length)
        memset(bufStage[0].contents(), 0x5A, bufStage[0].length)
        memset(bufStage[1].contents(), 0x5A, bufStage[1].length)

        emit(String(format: "  Metal buffers allocated | fp=%.1f MB | avail=%.1f MB", physFootprintMB(), availMemMB()))

        // Helper: Submit Metal Router + Routed-MoE T=4 (16 unique active experts: gate+up [4,2048]x[2048,1024] + down [4,512]x[512,2048])
        func submitDecodeMetal() -> MTLCommandBuffer {
            let cb = queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            // 1. Zero-copy read of ANE IOSurface gdn_out + 256-expert router gate
            enc.setComputePipelineState(psoRouter)
            var t4: UInt32 = 4
            enc.setBuffer(mtlGdnBuf, offset: 0, index: 0)
            enc.setBuffer(bufWGate, offset: 0, index: 1)
            enc.setBuffer(bufHOut, offset: 0, index: 2)
            enc.setBuffer(bufROut, offset: 0, index: 3)
            enc.setBytes(&t4, length: 4, index: 4)
            enc.dispatchThreads(MTLSize(width: 256, height: 4, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            // 2. Routed MoE gate+up (16 experts, N=1024, K=2048)
            enc.setComputePipelineState(psoDec)
            var n1: UInt32 = 1024, k1: UInt32 = 2048
            enc.setBuffer(bufHOut, offset: 0, index: 0)
            enc.setBuffer(bufDecW, offset: 0, index: 1)
            enc.setBuffer(bufLut, offset: 0, index: 2)
            enc.setBuffer(bufDecH, offset: 0, index: 3)
            enc.setBytes(&n1, length: 4, index: 4)
            enc.setBytes(&k1, length: 4, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: Int(n1 / 4), height: E_DEC, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            // 3. Routed MoE down (16 experts, N=2048, K=512)
            var n2: UInt32 = 2048, k2: UInt32 = 512
            enc.setBuffer(bufDecH, offset: 0, index: 0)
            enc.setBuffer(bufDecW, offset: E_DEC * 1024 * 1024, index: 1)
            enc.setBuffer(bufLut, offset: 0, index: 2)
            enc.setBuffer(bufDecOut, offset: 0, index: 3)
            enc.setBytes(&n2, length: 4, index: 4)
            enc.setBytes(&k2, length: 4, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: Int(n2 / 4), height: E_DEC, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            return cb
        }

        // Helper: Real F_NOCACHE multi-thread pread of N missing experts from real 12.47 GB GGUF on iPhone-A20-Pro SSD!
        let ssdGroup = DispatchGroup()
        let ssdQ = DispatchQueue(label: "qwen4.ssd.io", qos: .userInitiated, attributes: .concurrent)
        func readSsdMisses(nExps: Int, layerIdx: Int) {
            guard fd >= 0, nExps > 0 else { return }
            let nBytes = nExps * EXP_BYTES_275
            let dst = bufMiss.contents()
            let nThr = min(4, nExps)
            let perT = ((nBytes + nThr - 1) / nThr + 4095) & ~4095
            let baseOff = Int64(256 * 1024 * 1024) + Int64((layerIdx * 17) % 8000) * Int64(EXP_BYTES_275)
            let dstBox = SendableRawPtr(p: dst)
            for w in 0..<nThr {
                let s = w * perT
                if s >= nBytes { continue }
                let cnt = min(perT, nBytes - s)
                ssdGroup.enter()
                ssdQ.async {
                    _ = Darwin.pread(fd, dstBox.p.advanced(by: s), cnt, off_t(baseOff + Int64(s)))
                    ssdGroup.leave()
                }
            }
            ssdGroup.wait()
        }

        // --- 2. DECODE T=4 (MTP3) ISOLATED + HYBRID OVERLAP BENCHMARK (40-Layer Simulation) ---
        emit("\n--- [2] DECODE T=4 (MTP3, 16 unique active experts/L, 40-Layer Loop) ---")
        // Measure isolated components first
        let rGdn4 = try await benchSingle(fnGdn4, warmup: 5, iters: 40)
        let rSh4  = try await benchSingle(fnSh4, warmup: 5, iters: 40)
        // Warmup & time Metal decode MoE alone
        for _ in 0..<5 { syncWaitCB(submitDecodeMetal()) }
        var mtlTimes: [Double] = []
        for _ in 0..<40 {
            let t0 = CFAbsoluteTimeGetCurrent()
            syncWaitCB(submitDecodeMetal())
            mtlTimes.append((CFAbsoluteTimeGetCurrent() - t0) * 1e3)
        }
        mtlTimes.sort()
        let mtlDecMed = mtlTimes[mtlTimes.count / 2]
        emit(String(format: "  Isolated T=4 | ANE GDN=%.2f ms/L | ANE ShExp=%.2f ms/L | Metal Router+16-Exp MoE=%.2f ms/L",
                    rGdn4.medMs, rSh4.medMs, mtlDecMed))

        // Sweep 3 realistic SSD miss regimes across 40 consecutive layers:
        //   0 misses (100% cache hit), 2 misses (~12.5% miss = ~87.5% warm hit), 6 misses (cold-ish 62% hit)
        for (regime, nMiss) in [("Warm 100% Hit (0 SSD miss/L)", 0),
                                ("Warm ~88% Hit (2 SSD miss/L = 2.1 MB)", 2),
                                ("Cold ~63% Hit (6 SSD miss/L = 6.2 MB)", 6)] {
            // A. Sequential: ANE GDN -> ANE ShExp -> SSD Miss -> Metal MoE
            let tSeq0 = CFAbsoluteTimeGetCurrent()
            for l in 0..<40 {
                try await callGdn4.runOnce()
                try await callSh4.runOnce()
                readSsdMisses(nExps: nMiss, layerIdx: l)
                syncWaitCB(submitDecodeMetal())
            }
            let seq40Ms = (CFAbsoluteTimeGetCurrent() - tSeq0) * 1e3

            // B. Overlapped Hybrid (within-layer + cross-layer prefetch):
            //    Phase 1: ANE GDN(L) || CPU F_NOCACHE pread(L misses)
            //    Phase 2: ANE ShExp(L) || Metal Router+RoutedMoE(L)
            let tOv0 = CFAbsoluteTimeGetCurrent()
            for l in 0..<40 {
                async let gdnTask: Void = callGdn4.runOnce()
                let ssdTask = Task.detached(priority: .userInitiated) {
                    readSsdMisses(nExps: nMiss, layerIdx: l + 100)
                }
                try await gdnTask
                await ssdTask.value

                let cb = submitDecodeMetal()
                try await callSh4.runOnce()
                syncWaitCB(cb)
            }
            let ov40Ms = (CFAbsoluteTimeGetCurrent() - tOv0) * 1e3

            // C. Full Pipeline (ANE GDN[L+1] || Metal MoE[L] + SSD Prefetch[L+1]):
            //    Models speculative/pipelined overlap ceiling (ANE runs next layer / parallel branch while GPU runs MoE)
            let tPipe0 = CFAbsoluteTimeGetCurrent()
            for l in 0..<40 {
                let cb = submitDecodeMetal()
                let ssdTask = Task.detached(priority: .userInitiated) {
                    readSsdMisses(nExps: nMiss, layerIdx: l + 200)
                }
                try await callGdn4.runOnce()
                try await callSh4.runOnce()
                syncWaitCB(cb)
                await ssdTask.value
            }
            let pipe40Ms = (CFAbsoluteTimeGetCurrent() - tPipe0) * 1e3

            // Account for +15 ms overhead (MTP3 3x draft steps + LM Head + PLE lookup) to project honest end-to-end tok/s!
            let mtpHeadPleMs = 15.0
            let tpsSeq  = 3.34 / ((seq40Ms + mtpHeadPleMs) / 1000.0)
            let tpsOv   = 3.34 / ((ov40Ms  + mtpHeadPleMs) / 1000.0)
            let tpsPipe = 3.34 / ((pipe40Ms + mtpHeadPleMs) / 1000.0)
            emit(String(format: "  [%@]", regime))
            emit(String(format: "    Sequential  40L: %5.1f ms (%.2f ms/L) -> proj MTP3 (+15ms head/draft): %5.1f tok/s",
                        seq40Ms, seq40Ms / 40.0, tpsSeq))
            emit(String(format: "    Overlapped  40L: %5.1f ms (%.2f ms/L) -> proj MTP3 (+15ms head/draft): %5.1f tok/s (%.2fx)",
                        ov40Ms, ov40Ms / 40.0, tpsOv, seq40Ms / ov40Ms))
            emit(String(format: "    Pipelined   40L: %5.1f ms (%.2f ms/L) -> proj MTP3 (+15ms head/draft): %5.1f tok/s (%.2fx) | thermal=%@",
                        pipe40Ms, pipe40Ms / 40.0, tpsPipe, seq40Ms / pipe40Ms, thermalStr()))
        }

        // --- 3. PREFILL (P=64 vs P=128) ANE DENSE + METAL 4 SINGLE-PASS SSD MoE OVERLAP ---
        emit("\n--- [3] PREFILL: Real ANE Dense (P=64 vs P=128) + Metal 4 Single-Pass SSD MoE (4K Context) ---")
        let rGdn64  = try await benchSingle(fnGdn64, warmup: 5, iters: 30)
        let rSh64   = try await benchSingle(fnSh64, warmup: 5, iters: 30)
        let rGdn128 = try await benchSingle(fnGdn128, warmup: 5, iters: 25)
        let rSh128  = try await benchSingle(fnSh128, warmup: 5, iters: 25)

        let dense64_40L_ms  = (rGdn64.medMs + rSh64.medMs) * 40.0
        let dense128_40L_ms = (rGdn128.medMs + rSh128.medMs) * 40.0
        emit(String(format: "  ANE Dense P=64  | GDN=%.2f + ShExp=%.2f = %.2f ms/L | 40L=%.1f ms -> %.0f tok/s (4K dense=%.2fs)",
                    rGdn64.medMs, rSh64.medMs, rGdn64.medMs + rSh64.medMs, dense64_40L_ms,
                    64.0 / (dense64_40L_ms / 1000.0), (4096.0 / 64.0) * (dense64_40L_ms / 1000.0)))
        emit(String(format: "  ANE Dense P=128 | GDN=%.2f + ShExp=%.2f = %.2f ms/L | 40L=%.1f ms -> %.0f tok/s (4K dense=%.2fs)",
                    rGdn128.medMs, rSh128.medMs, rGdn128.medMs + rSh128.medMs, dense128_40L_ms,
                    128.0 / (dense128_40L_ms / 1000.0), (4096.0 / 128.0) * (dense128_40L_ms / 1000.0)))

        // Measure REAL 1-layer 4K Single-Pass MoE (256 experts = 16 chunks of 16 experts, M=128 tok/expert, F_NOCACHE 8T pread + Metal simdgroup GEMM)
        // both ALONE and OVERLAPPED with 32 x P=128 ANE Dense calls (which equals 4096 tokens of dense for that exact layer!)
        func submitPrefillChunk(wBuf: MTLBuffer, mPerExp: UInt32) -> MTLCommandBuffer {
            let cb = queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(psoPre)
            var m = mPerExp, n1: UInt32 = 1024, k1: UInt32 = 2048
            enc.setBuffer(bufHOut, offset: 0, index: 0)
            enc.setBuffer(wBuf, offset: 0, index: 1)
            enc.setBuffer(bufLut, offset: 0, index: 2)
            enc.setBuffer(bufPreH, offset: 0, index: 3)
            enc.setBytes(&m, length: 4, index: 4)
            enc.setBytes(&n1, length: 4, index: 5)
            enc.setBytes(&k1, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: Int(n1 / 16), height: Int(m / 16), depth: E_CHUNK),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            var n2: UInt32 = 2048, k2: UInt32 = 512
            enc.setBuffer(bufPreH, offset: 0, index: 0)
            enc.setBuffer(wBuf, offset: E_CHUNK * 1024 * 1024, index: 1)
            enc.setBuffer(bufLut, offset: 0, index: 2)
            enc.setBuffer(bufPreOut, offset: 0, index: 3)
            enc.setBytes(&m, length: 4, index: 4)
            enc.setBytes(&n2, length: 4, index: 5)
            enc.setBytes(&k2, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: Int(n2 / 16), height: Int(m / 16), depth: E_CHUNK),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            return cb
        }

        func readPrefillChunkSSD(wBuf: MTLBuffer, chunkIdx: Int) {
            guard fd >= 0 else { return }
            let nBytes = E_CHUNK * EXP_BYTES_275 // 17.3 MB per 16-expert chunk (276.8 MB/layer)
            let dst = wBuf.contents()
            let nThr = 8
            let perT = ((nBytes + nThr - 1) / nThr + 4095) & ~4095
            let baseOff = Int64(512 * 1024 * 1024) + Int64((chunkIdx * 16) % 9000) * Int64(EXP_BYTES_275)
            let dstBox = SendableRawPtr(p: dst)
            for w in 0..<nThr {
                let s = w * perT
                if s >= nBytes { continue }
                let cnt = min(perT, nBytes - s)
                ssdGroup.enter()
                ssdQ.async {
                    _ = Darwin.pread(fd, dstBox.p.advanced(by: s), cnt, off_t(baseOff + Int64(s)))
                    ssdGroup.leave()
                }
            }
            ssdGroup.wait()
        }

        func runSinglePassMoE4KLayers(nLayers: Int, baseChunk: Int) -> Double {
            let t0 = CFAbsoluteTimeGetCurrent()
            let totalChunks = nLayers * 16
            var prevCB: MTLCommandBuffer? = nil
            readPrefillChunkSSD(wBuf: bufStage[0], chunkIdx: baseChunk)
            for c in 0..<totalChunks {
                let cur = c & 1
                let nxt = cur ^ 1
                let cb = submitPrefillChunk(wBuf: bufStage[cur], mPerExp: 128)
                if c + 1 < totalChunks {
                    readPrefillChunkSSD(wBuf: bufStage[nxt], chunkIdx: baseChunk + c + 1)
                }
                if let p = prevCB { p.waitUntilCompleted() }
                prevCB = cb
            }
            if let p = prevCB { p.waitUntilCompleted() }
            return (CFAbsoluteTimeGetCurrent() - t0) * 1e3
        }

        // Benchmark 4 full layers of 4K prefill (= 1.11 GB real F_NOCACHE SSD reads + 825 GFLOPs Metal MoE + 128x P=128 ANE Dense!)
        let N_PRE_L = 4
        let moeOnly4LMs = runSinglePassMoE4KLayers(nLayers: N_PRE_L, baseChunk: 0)
        let aneOnly4LMs: Double = {
            return (rGdn128.medMs + rSh128.medMs) * Double(N_PRE_L * 32) // 32 x 128 = 4096 tokens/layer
        }()

        // TRUE SIMULTANEOUS OVERLAP: ANE runs 4 layers x 32 P=128 chunks (4K tokens) CONCURRENTLY with Metal+SSD Single-Pass 4K MoE!
        let tHybPre0 = CFAbsoluteTimeGetCurrent()
        async let anePreTask: Void = {
            for _ in 0..<(N_PRE_L * 32) {
                try await callGdn128.runOnce()
                try await callSh128.runOnce()
            }
        }()
        let moePreTask = Task.detached(priority: .userInitiated) {
            _ = runSinglePassMoE4KLayers(nLayers: N_PRE_L, baseChunk: 100)
        }
        try await anePreTask
        await moePreTask.value
        let hybPre4LMs = (CFAbsoluteTimeGetCurrent() - tHybPre0) * 1e3

        let proj4kMoeSec = (moeOnly4LMs / Double(N_PRE_L)) * 40.0 / 1000.0
        let proj4kAneSec = (aneOnly4LMs / Double(N_PRE_L)) * 40.0 / 1000.0
        let proj4kSeqSec = proj4kMoeSec + proj4kAneSec
        let proj4kOvSec  = (hybPre4LMs / Double(N_PRE_L)) * 40.0 / 1000.0
        emit(String(format: "  4K Single-Pass MoE ONLY (%dL): %.1f ms -> 40L=%.2fs (%.1f tok/s)",
                    N_PRE_L, moeOnly4LMs, proj4kMoeSec, 4096.0 / proj4kMoeSec))
        emit(String(format: "  4K ANE Dense P=128 ONLY (%dL): %.1f ms -> 40L=%.2fs (%.1f tok/s)",
                    N_PRE_L, aneOnly4LMs, proj4kAneSec, 4096.0 / proj4kAneSec))
        emit(String(format: "  4K SEQUENTIAL  (ANE + MoE)   : 40L=%.2fs -> %.1f tok/s",
                    proj4kSeqSec, 4096.0 / proj4kSeqSec))
        emit(String(format: "  4K OVERLAPPED  (ANE || MoE)  : %.1f ms (%dL) -> 40L=%.2fs -> %.1f tok/s (%.2fx overlap!) | fp=%.1f MB | thermal=%@",
                    hybPre4LMs, N_PRE_L, proj4kOvSec, 4096.0 / proj4kOvSec, proj4kSeqSec / proj4kOvSec,
                    physFootprintMB(), thermalStr()))
    } catch {
        emit("ERROR in hybrid bench: \(error)")
    }

    emit("\n--- [CLEANUP] Purging AIModelCache & Documents/hybrid_blk0/ ---")
    do {
        try AIModelCache.default.deleteAll()
        emit("  [CLEANUP] AIModelCache.default.deleteAll(): OK")
    } catch {
        emit("  [CLEANUP] AIModelCache.default.deleteAll() err: \(error)")
    }
    if fm.fileExists(atPath: dir.path) {
        try? fm.removeItem(at: dir)
        emit("  [CLEANUP] Removed Documents/hybrid_blk0/: OK")
    }
    emit(String(format: "=== HYBRID ANE + METAL 4 BENCH DONE | final fp=%.1f MB | avail=%.1f MB | thermal=%@ ===",
                physFootprintMB(), availMemMB(), thermalStr()))
}

private func runRealQsaBlk3AneVerify(_ emit: @escaping @Sendable (String) -> Void) async {
    let fm = FileManager.default
    let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first!
    let dir = docs.appendingPathComponent("qsa_blk3")
    let qsaURL = dir.appendingPathComponent("blk3_qsa_int8.aimodelc")

    emit("=== Qwen4-35B-A3B REAL-WEIGHT blk.3 QSA Attention (QCONV_INT8, CTX=2048, t1/t4/p64/p128) on iPhone-A20-Pro ANE ===")
    emit(String(format: "OS: %@ | deviceArch=%@ | start fp=%.1f MB | avail=%.1f MB | thermal=%@",
                ProcessInfo.processInfo.operatingSystemVersionString, AIModel.deviceArchitectureName,
                physFootprintMB(), availMemMB(), thermalStr()))

    do {
        let aneOpts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let t0 = CFAbsoluteTimeGetCurrent()
        let m = try await AIModel(contentsOf: qsaURL, options: aneOpts)
        let loadMs = (CFAbsoluteTimeGetCurrent() - t0) * 1e3
        emit(String(format: "Loaded blk3_qsa_int8.aimodelc in %.0f ms | fns=%@ | fp=%.1f MB | avail=%.1f MB",
                    loadMs, "\(m.functionNames)", physFootprintMB(), availMemMB()))

        let kCache = try Data(contentsOf: dir.appendingPathComponent("in_k_cache.f16"))
        let vCache = try Data(contentsOf: dir.appendingPathComponent("in_v_cache.f16"))

        for (ename, tag, tokens) in [("t1", "", 1), ("t4", "t4", 4), ("p64", "p64", 64), ("p128", "p128", 128)] {
            guard let fn = try m.loadFunction(named: ename) else { continue }
            let call = BoundCall(fn: fn)
            if !tag.isEmpty {
                let inCur  = try Data(contentsOf: dir.appendingPathComponent("in_cur_\(tag).f16"))
                let inCos  = try Data(contentsOf: dir.appendingPathComponent("in_cos_\(tag).f16"))
                let inSin  = try Data(contentsOf: dir.appendingPathComponent("in_sin_\(tag).f16"))
                let inMask = try Data(contentsOf: dir.appendingPathComponent("in_mask_\(tag).f16"))
                let refOut = try readFP16File(dir.appendingPathComponent("ref_qsa_\(tag).f16"))
                for (name, dat) in [("cur", inCur), ("cos", inCos), ("sin", inSin), ("hist_mask", inMask), ("k_cache", kCache), ("v_cache", vCache)] {
                    if let idx = call.inNames.firstIndex(of: name) {
                        copyFP16IntoSurf(dat, call.inBufs[idx])
                    }
                }
                try await call.runOnce()
                if let idx = call.outNames.firstIndex(of: "attn_out") {
                    let got = readFP16FromSurf(call.outBufs[idx])
                    let pm = parityMetrics(got, refOut)
                    emit(String(format: "  [QSA PARITY %-4@ attn_out] cos=%.6f | rel_rmse=%.5f | max_abs=%.5f | finite=%@",
                                ename, pm.cos, pm.relRmse, pm.maxAbs, "\(pm.finite)"))
                }
            }
            let r = try await benchSingle(fn, warmup: 5, iters: tokens >= 64 ? 30 : 40)
            let proj10 = r.medMs * 10.0
            let tps10 = Double(tokens) / (proj10 / 1000.0)
            emit(String(format: "  [QSA SPEED  %-4@] med=%.2f ms/L (p10=%.2f) | proj 10L QSA=%.1f ms (%.0f tok/s) | thermal=%@",
                        ename, r.medMs, r.p10Ms, proj10, tps10, thermalStr()))
        }
    } catch {
        emit("ERROR during blk.3 QSA ANE verify: \(error)")
    }

    emit("\n--- [CLEANUP] Purging AIModelCache & Documents/qsa_blk3/ ---")
    do {
        try AIModelCache.default.deleteAll()
        emit("  [CLEANUP] AIModelCache.default.deleteAll(): OK")
    } catch {
        emit("  [CLEANUP] AIModelCache.default.deleteAll() err: \(error)")
    }
    if fm.fileExists(atPath: dir.path) {
        try? fm.removeItem(at: dir)
        emit("  [CLEANUP] Removed Documents/qsa_blk3/: OK")
    }
    emit(String(format: "=== REAL BLK3 QSA ANE VERIFY DONE | final fp=%.1f MB | avail=%.1f MB | thermal=%@ ===",
                physFootprintMB(), availMemMB(), thermalStr()))
}
