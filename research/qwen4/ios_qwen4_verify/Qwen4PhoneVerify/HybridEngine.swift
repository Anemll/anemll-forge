import CoreAI
import Darwin
import Foundation
import IOSurface
import Metal

// MARK: - Standalone Zero-llama.cpp Hybrid CoreAI ANE (LUT4/LUT6 h19p, T=6 MTP5, p64) + Metal 4 MoE + F_NOCACHE SSD Engine
// 10x4L Trunk ANE chunks (LUT4) + Dec 7 MTP40 ANE chunk (LUT4) + 16-split LUT6 LM Head (w/ zero-RAM 77.6K draft_t1)
// + Zero-Rollback LayerGDNVerify6 (rec_all) + 5K Metal QSA Block-4 Sparse Attn + 3-way Overlapped MoE(HITs) || SSD || ANE ShExp!

func hybridPhysFootprintMBPublic() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1e6 : -1.0
}

func hybridAvailMemMBPublic() -> Double {
    Double(os_proc_available_memory()) / 1e6
}

func hybridThermalStrPublic() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal:  return "nominal"
    case .fair:     return "fair"
    case .serious:  return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown"
    }
}

private func hybridDtypeBytes(_ t: NDArray.ScalarType) -> Int {
    switch t {
    case .float16, .bfloat16, .int16, .uint16: return 2
    case .float32, .int32, .uint32: return 4
    case .float64, .int64, .uint64: return 8
    default: return 1
    }
}

private final class HybridSurf: @unchecked Sendable {
    let surface: IOSurface
    let d: NDArrayDescriptor
    let rowStrideElems: Int
    let elemBytes: Int

    init(desc d: NDArrayDescriptor) {
        self.d = d
        let es = hybridDtypeBytes(d.scalarType)
        self.elemBytes = es
        let shape = d.shape
        let st = d.preferredStrides
        let width = shape.last ?? 1
        let height = max(1, shape.dropLast().reduce(1, *))
        let rowElems = (shape.count >= 2 ? st[shape.count - 2] : width)
        self.rowStrideElems = rowElems
        let rowBytes = rowElems * es
        let stridedTotal = (!shape.isEmpty && !st.isEmpty) ? (shape[0] * st[0] * es) : 0
        let alloc = ((max(d.minimumByteCount, rowBytes * height, stridedTotal, 16) + 16383) & ~16383)
        let props: [IOSurfacePropertyKey: Any] = [
            .width: width,
            .height: height,
            .bytesPerElement: es,
            .bytesPerRow: rowBytes,
            .allocSize: alloc,
            .pixelFormat: 0,
        ]
        self.surface = IOSurface(properties: props)!
        self.surface.lock(options: [], seed: nil)
        memset(self.surface.baseAddress, 0, self.surface.allocationSize)
        self.surface.unlock(options: [], seed: nil)
    }

    func strideElems(_ dim: Int) -> Int {
        d.preferredStrides[dim]
    }

    func zero() {
        surface.lock(options: [], seed: nil)
        memset(self.surface.baseAddress, 0, self.surface.allocationSize)
        self.surface.unlock(options: [], seed: nil)
    }

    func withBaseAddress<R>(_ body: (UnsafeMutableRawPointer) throws -> R) rethrows -> R {
        surface.lock(options: [], seed: nil)
        defer { surface.unlock(options: [], seed: nil) }
        return try body(surface.baseAddress)
    }
}

private func runANEImpl(
    _ fn: InferenceFunction,
    inputs inPairs: [(String, HybridSurf)],
    outputs outPairs: [(String, HybridSurf)]
) async throws -> Double {
    let t0 = CFAbsoluteTimeGetCurrent()
    var inputs = InferenceFunction.Inputs()
    for (name, b) in inPairs {
        let s = b.surface
        inputs.insert(_overrideLifetime(NDArray.RawView(ioSurface: s, scalarType: b.d.scalarType, shape: b.d.shape, strides: b.d.preferredStrides), borrowing: inPairs), for: name)
    }
    var views = InferenceFunction.MutableViews()
    for (name, b) in outPairs {
        let s = b.surface
        views.insert(_overrideLifetime(NDArray.MutableRawView(ioSurface: s, scalarType: b.d.scalarType, shape: b.d.shape, strides: b.d.preferredStrides), borrowing: outPairs), for: name)
    }
    _ = try await fn.run(inputs: inputs, outputViews: views)
    return (CFAbsoluteTimeGetCurrent() - t0) * 1e3
}

private func descIn(_ fn: InferenceFunction, _ name: String) -> NDArrayDescriptor {
    guard let v = fn.descriptor.inputDescriptor(of: name), case .ndArray(let nd) = v else {
        fatalError("Missing input descriptor \(name)")
    }
    return nd
}

private func descOut(_ fn: InferenceFunction, _ name: String) -> NDArrayDescriptor {
    guard let v = fn.descriptor.outputDescriptor(of: name), case .ndArray(let nd) = v else {
        fatalError("Missing output descriptor \(name)")
    }
    return nd
}

private final class LayerSlot: @unchecked Sendable {
    let index: Int
    let isQSA: Bool
    let qsaSlot: Int // 0..9 for trunk QSA, 10 for MTP40, -1 for GDN
    let model: AIModel
    // GDN fns (t6 resident for decode; p128 loaded lazily ONLY during single-pass prefill -> saves ANE RAM!)
    let fnGdnT6: InferenceFunction?
    var fnGdnP128: InferenceFunction? = nil
    // QSA split fns (t1 ONLY on MTP blk.40; t6 resident; p128 lazy!)
    let fnQsaInT1: InferenceFunction?
    let fnQsaInT6: InferenceFunction?
    var fnQsaInP128: InferenceFunction? = nil
    let fnQsaOutT1: InferenceFunction?
    let fnQsaOutT6: InferenceFunction?
    var fnQsaOutP128: InferenceFunction? = nil
    // Shared Expert fns (t1 ONLY on MTP blk.40; t6 resident; p128 lazy!)
    let fnShT1: InferenceFunction?
    let fnShT6: InferenceFunction
    var fnShP128: InferenceFunction? = nil
    // GDN ping-pong states + zero-rollback T=6 state outputs
    var convState: [HybridSurf] = []
    var recState:  [HybridSurf] = []
    var convAll6:  HybridSurf? = nil
    var recAll6:   HybridSurf? = nil
    var stateCur:  Int = 0

    init(index: Int, isQSA: Bool, qsaSlot: Int, model: AIModel, isMtp: Bool = false) throws {
        self.index = index
        self.isQSA = isQSA
        self.qsaSlot = qsaSlot
        self.model = model
        let p = String(format: "L%02d", index)
        self.fnShT1 = isMtp ? (try model.loadFunction(named: "\(p)_sh_t1")!) : nil
        self.fnShT6 = try model.loadFunction(named: "\(p)_sh_t6")!
        if isQSA {
            self.fnGdnT6 = nil
            self.fnQsaInT1  = isMtp ? (try model.loadFunction(named: "\(p)_qsa_in_t1")!) : nil
            self.fnQsaInT6  = try model.loadFunction(named: "\(p)_qsa_in_t6")!
            self.fnQsaOutT1 = isMtp ? (try model.loadFunction(named: "\(p)_qsa_out_t1")!) : nil
            self.fnQsaOutT6 = try model.loadFunction(named: "\(p)_qsa_out_t6")!
        } else {
            self.fnQsaInT1 = nil; self.fnQsaInT6 = nil
            self.fnQsaOutT1 = nil; self.fnQsaOutT6 = nil
            let f6 = try model.loadFunction(named: "\(p)_t6")!
            self.fnGdnT6 = f6
            self.convState = [
                HybridSurf(desc: descIn(f6, "conv_state")),
                HybridSurf(desc: descIn(f6, "conv_state")),
            ]
            self.recState = [
                HybridSurf(desc: descIn(f6, "rec_state")),
                HybridSurf(desc: descIn(f6, "rec_state")),
            ]
            self.convAll6 = HybridSurf(desc: descOut(f6, "conv_all"))
            self.recAll6  = HybridSurf(desc: descOut(f6, "rec_all"))
        }
    }

    func loadP128() throws {
        let p = String(format: "L%02d", index)
        if fnShP128 == nil { fnShP128 = try model.loadFunction(named: "\(p)_sh_p128")! }
        if isQSA {
            if fnQsaInP128  == nil { fnQsaInP128  = try model.loadFunction(named: "\(p)_qsa_in_p128")! }
            if fnQsaOutP128 == nil { fnQsaOutP128 = try model.loadFunction(named: "\(p)_qsa_out_p128")! }
        } else {
            if fnGdnP128 == nil { fnGdnP128 = try model.loadFunction(named: "\(p)_p128")! }
        }
    }

    func releaseP128() {
        fnShP128 = nil
        fnGdnP128 = nil
        fnQsaInP128 = nil
        fnQsaOutP128 = nil
    }

    func resetState() {
        stateCur = 0
        for b in convState { b.zero() }
        for b in recState  { b.zero() }
    }
}

private final class BatchSurfs: @unchecked Sendable {
    let cur, out, sh: HybridSurf
    let cos, sin: HybridSurf
    let q, k, v, gate, idxQ, idxK, attnO: HybridSurf

    init(shFn: InferenceFunction, qsaInFn: InferenceFunction, qsaOutFn: InferenceFunction) {
        self.cur   = HybridSurf(desc: descIn(qsaInFn, "cur"))
        self.out   = HybridSurf(desc: descOut(qsaOutFn, "attn_out"))
        self.sh    = HybridSurf(desc: descOut(shFn, "sh_out"))
        self.cos   = HybridSurf(desc: descIn(qsaInFn, "cos"))
        self.sin   = HybridSurf(desc: descIn(qsaInFn, "sin"))
        self.q     = HybridSurf(desc: descOut(qsaInFn, "q"))
        self.k     = HybridSurf(desc: descOut(qsaInFn, "k"))
        self.v     = HybridSurf(desc: descOut(qsaInFn, "v"))
        self.gate  = HybridSurf(desc: descOut(qsaInFn, "gate"))
        self.idxQ  = HybridSurf(desc: descOut(qsaInFn, "idx_q"))
        self.idxK  = HybridSurf(desc: descOut(qsaInFn, "idx_k"))
        self.attnO = HybridSurf(desc: descIn(qsaOutFn, "attn_o"))
    }
}

// MARK: - Reusable Interactive & Benchmark Session

actor Qwen4HybridSession {
    static let expectedBundles = 12 // 10x4L LUT4 trunk + 1 LUT4 MTP40 + 1 LUT6 LMHead (shared 77.6K draft_t1)
    static let draftVocabSize = 77600

    private let eng: OpaquePointer
    private let chunkModels: [AIModel]
    private let mtpModel: AIModel
    private let headModel: AIModel
    private let layers: [LayerSlot]
    private let mtpLayer: LayerSlot
    private let gdnLayerIndices: [Int]
    private let fnHeadT1: InferenceFunction
    private let fnHeadT6: InferenceFunction
    private let fnHeadDraftT1: InferenceFunction

    private let s1: BatchSurfs
    private let s6: BatchSurfs
    private var s128: BatchSurfs? = nil
    private var s128Alt: BatchSurfs? = nil
    private let headIn1, logits1, headIn6, logits6, logitsDraft1: HybridSurf

    private let ctxLimit: Int
    private var pos: Int = 0
    var msAneGdn: Double = 0
    var msAneQsa: Double = 0
    var msAneSh: Double = 0
    var msAneHead: Double = 0
    var msQsaMetal: Double = 0
    var msArgmax: Double = 0
    var msMtpTotal: Double = 0
    var msMtpHead: Double = 0
    var msMtpCatchup: Double = 0
    var msRollback: Double = 0
    var mtpCycles: Int = 0
    var mtpAcceptedTotal: Int = 0
    var mtpDraftedTotal: Int = 0
    var mtpPosAcc: [Int] = [0, 0, 0, 0, 0]

    // Unfakeable live CoreAI ANE execution counters (incremented ONLY after InferenceFunction.run completes!)
    var aneCallsTotal: UInt64 = 0
    var aneActiveMsTotal: Double = 0
    var aneCallsSession: UInt64 = 0
    let aneDeviceArch: String
    let aneBundleCount: Int

    private func runANE(
        _ fn: InferenceFunction,
        inputs inPairs: [(String, HybridSurf)],
        outputs outPairs: [(String, HybridSurf)]
    ) async throws {
        let dtMs = try await runANEImpl(fn, inputs: inPairs, outputs: outPairs)
        aneCallsTotal += 1
        aneCallsSession += 1
        aneActiveMsTotal += dtMs
    }

    func getAneTelemetry() -> (calls: UInt64, sessionCalls: UInt64, ms: Double, bundles: Int, arch: String, ctxLimit: Int) {
        (aneCallsTotal, aneCallsSession, aneActiveMsTotal, aneBundleCount, aneDeviceArch, ctxLimit)
    }

    private static func loadBundlesAndVerify(
        aneDir: URL,
        onProgress: @escaping @Sendable (String) -> Void
    ) async throws -> ([AIModel], AIModel, AIModel, [LayerSlot], LayerSlot, InferenceFunction, InferenceFunction, InferenceFunction) {
        let t0 = CFAbsoluteTimeGetCurrent()
        let aneOpts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        var names = (0..<10).map { String(format: "chunk_%02d_%02d.aimodelc", $0 * 4, $0 * 4 + 3) }
        names.append("chunk_mtp40.aimodelc")
        names.append("lm_head_lut6.aimodelc")
        let arch = AIModel.deviceArchitectureName
        onProgress("Compiling / loading \(names.count) CoreAI ANE LUT4/LUT6 bundles (\(arch))...")

        var loaded = [AIModel?](repeating: nil, count: names.count)
        // Load in controlled parallel waves (4 at a time) so cold compile stays within iOS memory headroom!
        var done = 0
        for waveStart in stride(from: 0, to: names.count, by: 4) {
            let waveEnd = min(names.count, waveStart + 4)
            try await withThrowingTaskGroup(of: (Int, AIModel, URL, Double).self) { group in
                for i in waveStart..<waveEnd {
                    let n = names[i]
                    let u = aneDir.appendingPathComponent(n)
                    group.addTask {
                        let tb0 = CFAbsoluteTimeGetCurrent()
                        let m = try await AIModel(contentsOf: u, options: aneOpts)
                        return (i, m, u, CFAbsoluteTimeGetCurrent() - tb0)
                    }
                }
                for try await (i, m, u, bSec) in group {
                    loaded[i] = m
                    done += 1
                    await CoreAICacheLedger.shared.record(
                        bundleName: names[i],
                        modelURL: u,
                        bookmarkData: m.bookmarkData,
                        deviceArch: arch
                    )
                    let verb = bSec > 3.0 ? "Compiled" : "Loaded"
                    onProgress(String(format: "%@ ANE %d/%d: %@ (%.1fs) | fp=%.0f MB",
                                      verb, done, names.count,
                                      names[i].replacingOccurrences(of: ".aimodelc", with: ""),
                                      CFAbsoluteTimeGetCurrent() - t0, hybridPhysFootprintMBPublic()))
                }
            }
        }

        let chunks = (0..<10).map { loaded[$0]! }
        let mtpM   = loaded[10]!
        let headM  = loaded[11]!
        var ls: [LayerSlot] = []
        ls.reserveCapacity(40)
        var qSlot = 0
        for il in 0..<40 {
            let qsa = (il % 4 == 3)
            ls.append(try LayerSlot(index: il, isQSA: qsa, qsaSlot: qsa ? qSlot : -1, model: chunks[il / 4]))
            if qsa { qSlot += 1 }
        }
        let mtpL = try LayerSlot(index: 40, isQSA: true, qsaSlot: 10, model: mtpM, isMtp: true)
        let h1 = try headM.loadFunction(named: "lm_head_t1")!
        let h6 = try headM.loadFunction(named: "lm_head_t6")!
        let hd = try headM.loadFunction(named: "lm_head_draft_t1")!
        onProgress(String(format: "Loaded lean t6-only ANE functions (90 trunk + MTP + Head) | fp=%.0f MB | avail=%.0f MB",
                          hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic()))
        return (chunks, mtpM, headM, ls, mtpL, h1, h6, hd)
    }

    init(moeCacheMiB: Int = 3456, maxCtx: Int = 5120, onProgress: @escaping @Sendable (String) -> Void) async throws {
        let fm = FileManager.default
        let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first!
        let oldAneDir = docs.appendingPathComponent("ane_h19p_lut4")
        if fm.fileExists(atPath: oldAneDir.path) { try? fm.removeItem(at: oldAneDir) }
        let oldP128Dir = docs.appendingPathComponent("ane_h19p_p128")
        if fm.fileExists(atPath: oldP128Dir.path) { try? fm.removeItem(at: oldP128Dir) }
        let aneDir = docs.appendingPathComponent("ane_h19p_t6_p128")
        // Immediately purge any stale compiled CoreAI cache entries from older bundle directories!
        _ = await CoreAICacheLedger.shared.purgeStaleEntries(keepingSubdir: "ane_h19p_t6_p128")
        let ggufPath = docs.appendingPathComponent("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf").path
        let plePath  = docs.appendingPathComponent("Qwen4-35B-A3B-engram-IQ4_NL.gguf_file").path
        let mtpPath  = docs.appendingPathComponent("mtp-Qwen4-35B-A3B-Q4_K.gguf").path
        let smallBin = aneDir.appendingPathComponent("small_weights.bin").path
        let smallMan = aneDir.appendingPathComponent("small_weights_manifest.json").path

        if fm.fileExists(atPath: mtpPath) {
            setenv("Q4H_MTP_GGUF", mtpPath, 1)
        } else {
            unsetenv("Q4H_MTP_GGUF")
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        let chunks: [AIModel]
        let mtpM, headM: AIModel
        let ls: [LayerSlot]
        let mtpL: LayerSlot
        let h1, h6, hd: InferenceFunction
        do {
            (chunks, mtpM, headM, ls, mtpL, h1, h6, hd) = try await Self.loadBundlesAndVerify(aneDir: aneDir, onProgress: onProgress)
        } catch {
            onProgress("Rebuilding CoreAI ANE cache after OS/app change...")
            _ = await CoreAICacheLedger.shared.purgeAllLoggedAndDefault()
            (chunks, mtpM, headM, ls, mtpL, h1, h6, hd) = try await Self.loadBundlesAndVerify(aneDir: aneDir, onProgress: onProgress)
        }

        self.chunkModels = chunks
        self.mtpModel = mtpM
        self.headModel = headM
        self.layers = ls
        self.mtpLayer = mtpL
        self.gdnLayerIndices = ls.filter { !$0.isQSA }.map { $0.index }
        self.fnHeadT1 = h1
        self.fnHeadT6 = h6
        self.fnHeadDraftT1 = hd
        self.aneDeviceArch = AIModel.deviceArchitectureName
        self.aneBundleCount = Self.expectedBundles
        self.ctxLimit = maxCtx

        onProgress("Initializing Metal 4 SLRU (\(moeCacheMiB) MiB) + 5K QSA KV (Zero llama.cpp)...")
        guard let e = q4h_init(ggufPath, plePath, smallBin, smallMan, Int32(moeCacheMiB)) else {
            throw NSError(domain: "Qwen4Hybrid", code: 1, userInfo: [NSLocalizedDescriptionKey: "q4h_init failed"])
        }
        q4h_qsa_init(e, Int32(maxCtx))
        self.eng = e

        let qsa3 = ls[3]
        self.s1 = BatchSurfs(shFn: mtpL.fnShT1!, qsaInFn: mtpL.fnQsaInT1!, qsaOutFn: mtpL.fnQsaOutT1!)
        self.s6 = BatchSurfs(shFn: qsa3.fnShT6,  qsaInFn: qsa3.fnQsaInT6!, qsaOutFn: qsa3.fnQsaOutT6!)

        self.headIn1      = HybridSurf(desc: descIn(h1, "h"))
        self.logits1      = HybridSurf(desc: descOut(h1, "logits"))
        self.headIn6      = HybridSurf(desc: descIn(h6, "h"))
        self.logits6      = HybridSurf(desc: descOut(h6, "logits"))
        self.logitsDraft1 = HybridSurf(desc: descOut(hd, "logits"))

        onProgress(String(format: "Loaded 12/12 ANE LUT4/LUT6 + 5K QSA in %.2fs | fp=%.0f MB | avail=%.0f MB",
                          CFAbsoluteTimeGetCurrent() - t0, hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic()))
    }

    deinit {
        q4h_free(eng)
    }

    func resetConversation() {
        pos = 0
        q4h_reset(eng)
        q4h_qsa_reset(eng)
        for L in layers { L.resetState() }
        resetTimersAndStats()
    }

    func resetTimersAndStats() {
        q4h_reset_stats(eng)
        msAneGdn = 0; msAneQsa = 0; msAneSh = 0; msAneHead = 0; msQsaMetal = 0; msArgmax = 0
        msMtpTotal = 0; msMtpHead = 0; msMtpCatchup = 0; msRollback = 0
        mtpCycles = 0; mtpAcceptedTotal = 0; mtpDraftedTotal = 0; mtpPosAcc = [0, 0, 0, 0, 0]
        aneCallsTotal = 0; aneActiveMsTotal = 0
    }

    func getStats() -> q4h_stats_t {
        var st = q4h_stats_t()
        q4h_get_stats(eng, &st)
        return st
    }

    func getLayerCacheStats() -> (hits: [UInt64], misses: [UInt64], slots: [Int32]) {
        var h = [UInt64](repeating: 0, count: 41)
        var m = [UInt64](repeating: 0, count: 41)
        var s = [Int32](repeating: 0, count: 41)
        q4h_get_layer_cache_stats(eng, &h, &m, &s)
        return (h, m, s)
    }

    func tokenize(_ text: String) -> [Int32] {
        let cap = max(ctxLimit, 8192)
        var buf = [Int32](repeating: 0, count: cap)
        let n = Int(q4h_tokenize(eng, text, &buf, Int32(cap)))
        return Array(buf.prefix(max(0, n)))
    }

    func detokenize(_ tok: Int32) -> String {
        var piece = [CChar](repeating: 0, count: 64)
        _ = q4h_detokenize_token(eng, tok, &piece, 64)
        return String(cString: piece)
    }

    func isEog(_ tok: Int32) -> Bool {
        q4h_is_eog(eng, tok)
    }

    func top5Logits() -> [(Int, Float, String)] {
        var top5: [(Int, Float)] = Array(repeating: (-1, -Float.infinity), count: 5)
        logits1.withBaseAddress { lp in
            let p = lp.bindMemory(to: UInt16.self, capacity: 248320)
            for i in 0..<248320 {
                let v = Float(Float16(bitPattern: p[i]))
                if v > top5[4].1 {
                    var k = 4
                    while k > 0 && v > top5[k - 1].1 { top5[k] = top5[k - 1]; k -= 1 }
                    top5[k] = (i, v)
                }
            }
        }
        return top5.map { ($0.0, $0.1, detokenize(Int32($0.0))) }
    }

    private func batchSurfs(_ T: Int) -> BatchSurfs {
        if T <= 6 { return s6 }
        return s128!
    }

    private func loadP128Resources() throws {
        for L in layers { try L.loadP128() }
        try mtpLayer.loadP128()
        if s128 == nil {
            let qsa3 = layers[3]
            s128    = BatchSurfs(shFn: qsa3.fnShP128!, qsaInFn: qsa3.fnQsaInP128!, qsaOutFn: qsa3.fnQsaOutP128!)
            s128Alt = BatchSurfs(shFn: qsa3.fnShP128!, qsaInFn: qsa3.fnQsaInP128!, qsaOutFn: qsa3.fnQsaOutP128!)
        }
    }

    private func releaseP128Resources() {
        for L in layers { L.releaseP128() }
        mtpLayer.releaseP128()
        s128 = nil
        s128Alt = nil
    }

    // Run split QSA layer: ANE qsa_in -> Metal 5K QSA FlashAttention -> ANE qsa_out
    private func runQsaLayer(_ L: LayerSlot, T: Int, pos0: Int, b: BatchSurfs) async throws {
        let fnIn: InferenceFunction
        let fnOut: InferenceFunction
        if T == 1 && L.fnQsaInT1 != nil {
            fnIn = L.fnQsaInT1!; fnOut = L.fnQsaOutT1!
        } else if T <= 6 {
            fnIn = L.fnQsaInT6!; fnOut = L.fnQsaOutT6!
        } else {
            fnIn = L.fnQsaInP128!; fnOut = L.fnQsaOutP128!
        }

        let tA0 = CFAbsoluteTimeGetCurrent()
        try await runANE(
            fnIn,
            inputs: [("cur", b.cur), ("cos", b.cos), ("sin", b.sin)],
            outputs: [("q", b.q), ("k", b.k), ("v", b.v), ("gate", b.gate), ("idx_q", b.idxQ), ("idx_k", b.idxK)]
        )
        let tA1 = CFAbsoluteTimeGetCurrent()

        b.q.withBaseAddress { qp in
            b.k.withBaseAddress { kp in
                b.v.withBaseAddress { vp in
                    b.idxQ.withBaseAddress { iqp in
                        b.idxK.withBaseAddress { ikp in
                            b.attnO.withBaseAddress { op in
                                q4h_qsa_attend(
                                    eng, Int32(L.qsaSlot), Int32(pos0), Int32(T),
                                    qp,  Int32(b.q.strideElems(0)),    Int32(b.q.strideElems(1)),
                                    kp,  Int32(b.k.strideElems(0)),    Int32(b.k.strideElems(1)),
                                    vp,  Int32(b.v.strideElems(0)),    Int32(b.v.strideElems(1)),
                                    iqp, Int32(b.idxQ.strideElems(0)), Int32(b.idxQ.strideElems(1)),
                                    ikp, Int32(b.idxK.strideElems(0)),
                                    op,  Int32(b.attnO.strideElems(1))
                                )
                            }
                        }
                    }
                }
            }
        }
        let tM1 = CFAbsoluteTimeGetCurrent()

        try await runANE(
            fnOut,
            inputs: [("attn_o", b.attnO), ("gate", b.gate)],
            outputs: [("attn_out", b.out)]
        )
        let tA2 = CFAbsoluteTimeGetCurrent()
        msAneQsa += ((tA1 - tA0) + (tA2 - tM1)) * 1e3
        msQsaMetal += (tM1 - tA1) * 1e3
    }

    // Zero-rollback parallel commit of all 30 GDN layers from T=6 conv_all/rec_all (< 0.5 ms vs 19.0 ms replay!).
    private func commitGdnT6(nAcc: Int) {
        let t0 = CFAbsoluteTimeGetCurrent()
        let nGdn = gdnLayerIndices.count
        let sNext = layers[gdnLayerIndices[0]].stateCur ^ 1
        let L0 = layers[gdnLayerIndices[0]]
        let convDstS1 = Int32(L0.convState[0].strideElems(1))
        let convSrcS1 = Int32(L0.convAll6!.strideElems(1))
        let recSrcStride0 = L0.recAll6!.strideElems(0) * L0.recAll6!.elemBytes
        let recCopyBytes  = min(L0.recState[0].surface.allocationSize, recSrcStride0)

        var convDsts = [UnsafeMutableRawPointer?](repeating: nil, count: nGdn)
        var convSrcs = [UnsafeRawPointer?](repeating: nil, count: nGdn)
        var recDsts  = [UnsafeMutableRawPointer?](repeating: nil, count: nGdn)
        var recSrcs  = [UnsafeRawPointer?](repeating: nil, count: nGdn)

        for (i, il) in gdnLayerIndices.enumerated() {
            let L = layers[il]
            L.convState[sNext].surface.lock(options: [], seed: nil)
            L.convAll6!.surface.lock(options: .readOnly, seed: nil)
            L.recState[sNext].surface.lock(options: [], seed: nil)
            L.recAll6!.surface.lock(options: .readOnly, seed: nil)
            convDsts[i] = L.convState[sNext].surface.baseAddress
            convSrcs[i] = UnsafeRawPointer(L.convAll6!.surface.baseAddress)
            recDsts[i]  = L.recState[sNext].surface.baseAddress
            recSrcs[i]  = UnsafeRawPointer(L.recAll6!.surface.baseAddress)
        }
        q4h_commit_gdn_t4_states(
            Int32(nGdn), Int32(nAcc),
            &convDsts, &convSrcs, convDstS1, convSrcS1,
            &recDsts, &recSrcs, recCopyBytes, recSrcStride0
        )
        for il in gdnLayerIndices {
            let L = layers[il]
            L.convState[sNext].surface.unlock(options: [], seed: nil)
            L.convAll6!.surface.unlock(options: .readOnly, seed: nil)
            L.recState[sNext].surface.unlock(options: [], seed: nil)
            L.recAll6!.surface.unlock(options: .readOnly, seed: nil)
            L.stateCur = sNext
        }
        msRollback += (CFAbsoluteTimeGetCurrent() - t0) * 1e3
    }

    // Run Dec 7 MTP (blk.40) single step on ANE + Metal 4 (fused GPU CBs + zero-RAM 77.6K ANE draft head + logit margin!).
    private func runMtpStepT1(tok: Int32, mtpPos: Int, hSrc: Int32, trunkIdx: Int32, computeLogits: Bool) async throws -> (tok: Int32, margin: Float) {
        let t0 = CFAbsoluteTimeGetCurrent()
        s1.cos.withBaseAddress { cp in
            s1.sin.withBaseAddress { sp in
                q4h_fill_rope_fp16(Int32(mtpPos), 1, cp, sp)
            }
        }
        // Fused 1-CB mtp_eh_proj + blk.40 attn hc_mix (eliminates 1 blocking GPU wait per draft!)
        s1.cur.withBaseAddress { cp in
            q4h_mtp_prep_and_hc_mix(eng, tok, hSrc, trunkIdx, Int32(s1.cur.rowStrideElems), cp)
        }
        try await runQsaLayer(mtpLayer, T: 1, pos0: mtpPos, b: s1)
        s1.out.withBaseAddress { op in
            s1.cur.withBaseAddress { cp in
                q4h_post_attn_and_route(eng, 40, 1,
                                        Int32(s1.out.rowStrideElems), op,
                                        Int32(s1.cur.rowStrideElems), cp)
            }
        }
        // Persistent decode_moe_q + SINGLE-CB fused MoE + Combine + MTP Head (zero Task.detached, zero 2nd CB!)
        q4h_moe_start_fused(eng, 40, 1)
        try await runANE(mtpLayer.fnShT1!, inputs: [("h", s1.cur)], outputs: [("sh_out", s1.sh)])

        var draftTok: Int32 = -1
        var margin: Float = 0.0
        if computeLogits {
            let th0 = CFAbsoluteTimeGetCurrent()
            s1.sh.withBaseAddress { sp in
                headIn1.withBaseAddress { hp in
                    q4h_moe_finish_fused(
                        eng, 40, 1,
                        Int32(s1.sh.rowStrideElems), sp,
                        0, Int32(headIn1.rowStrideElems), hp,
                        2
                    )
                }
            }
            // Zero-RAM shared 77,600-vocab ANE draft LM head (3.2x faster than 248K; 100% lossless with full verify!)
            try await runANE(fnHeadDraftT1, inputs: [("h", headIn1)], outputs: [("logits", logitsDraft1)])
            let sD = Int32(logitsDraft1.rowStrideElems)
            (draftTok, margin) = logitsDraft1.withBaseAddress { lp -> (Int32, Float) in
                var best: Int32 = 0
                var m: Float = 0.0
                q4h_argmax_fp16_with_margin(lp, sD, Int32(Self.draftVocabSize), &best, &m)
                return (best, m)
            }
            msMtpHead += (CFAbsoluteTimeGetCurrent() - th0) * 1e3
        } else {
            s1.sh.withBaseAddress { sp in
                q4h_moe_finish_fused(eng, 40, 1, Int32(s1.sh.rowStrideElems), sp, 1, 0, nil, 3)
            }
            msMtpCatchup += (CFAbsoluteTimeGetCurrent() - t0) * 1e3
        }
        msMtpTotal += (CFAbsoluteTimeGetCurrent() - t0) * 1e3
        return (draftTok, margin)
    }

    // Ultra-fast KV-only batched MTP catchup on CoreAI ANE (fused prep+hc_mix + L40_qsa_in + KV-only append!).
    private func runMtpCatchupBatch(tokens: [Int32], mtpPos: Int, usePendingT0: Bool) async throws {
        let t0 = CFAbsoluteTimeGetCurrent()
        let T = tokens.count
        guard T > 0 else { return }
        let b: BatchSurfs
        let fnIn: InferenceFunction
        if T == 1 {
            b = s1; fnIn = mtpLayer.fnQsaInT1!
        } else if T <= 6 {
            b = s6; fnIn = mtpLayer.fnQsaInT6!
        } else {
            b = s128!; fnIn = mtpLayer.fnQsaInP128!
        }
        b.cos.withBaseAddress { cp in
            b.sin.withBaseAddress { sp in
                q4h_fill_rope_fp16(Int32(mtpPos), Int32(T), cp, sp)
            }
        }
        tokens.withUnsafeBufferPointer { tp in
            b.cur.withBaseAddress { cp in
                q4h_mtp_prep_batch_and_hc_mix(eng, tp.baseAddress!, Int32(T), usePendingT0, Int32(b.cur.rowStrideElems), cp)
            }
        }
        try await runANE(
            fnIn,
            inputs: [("cur", b.cur), ("cos", b.cos), ("sin", b.sin)],
            outputs: [("q", b.q), ("k", b.k), ("v", b.v), ("gate", b.gate), ("idx_q", b.idxQ), ("idx_k", b.idxK)]
        )
        b.k.withBaseAddress { kp in
            b.v.withBaseAddress { vp in
                b.idxK.withBaseAddress { ikp in
                    q4h_qsa_append_kv_only(
                        eng, Int32(mtpLayer.qsaSlot), Int32(mtpPos), Int32(T),
                        kp, Int32(b.k.strideElems(0)), Int32(b.k.strideElems(1)),
                        vp, Int32(b.v.strideElems(0)), Int32(b.v.strideElems(1)),
                        ikp, Int32(b.idxK.strideElems(0))
                    )
                }
            }
        }
        let dt = (CFAbsoluteTimeGetCurrent() - t0) * 1e3
        msMtpCatchup += dt
        msMtpTotal += dt
    }

    // Core 40L trunk forward for T in {1, 6, 64}.
    // For T=6: uses Zero-Rollback LayerGDNVerify6 (writes conv_all6/rec_all6; caller commits via commitGdnT6!).
    private func forwardTrunk(tokens: [Int32], computeLogits: Bool, allLogits: Bool, saveForMtp: Bool, snapshotSeq: Bool) async throws -> [Int32] {
        let T = tokens.count
        let b = batchSurfs(T)

        if snapshotSeq { q4h_snapshot_seq(eng) }

        tokens.withUnsafeBufferPointer { tp in
            q4h_embed_and_ple_gather(eng, tp.baseAddress!, Int32(T))
        }
        b.cos.withBaseAddress { cp in
            b.sin.withBaseAddress { sp in
                q4h_fill_rope_fp16(Int32(pos), Int32(T), cp, sp)
            }
        }

        for il in 0..<40 {
            let L = layers[il]
            if il == 0 || il == 1 {
                if il == 1 { q4h_apply_ple_blk1(eng, Int32(T)) }
                b.cur.withBaseAddress { cp in
                    q4h_hc_mix_to_ane(eng, Int32(il), false, Int32(T), Int32(b.cur.rowStrideElems), cp)
                }
            }

            if L.isQSA {
                try await runQsaLayer(L, T: T, pos0: pos, b: b)
            } else {
                let tAne0 = CFAbsoluteTimeGetCurrent()
                let sIn = L.stateCur
                try await runANE(
                    L.fnGdnT6!,
                    inputs: [("cur", b.cur), ("conv_state", L.convState[sIn]), ("rec_state", L.recState[sIn])],
                    outputs: [("gdn_out", b.out), ("conv_all", L.convAll6!), ("rec_all", L.recAll6!)]
                )
                // Caller commits exact prefix via commitGdnT6(nAcc:) in < 0.5 ms!
                msAneGdn += (CFAbsoluteTimeGetCurrent() - tAne0) * 1e3
            }

            b.out.withBaseAddress { op in
                b.cur.withBaseAddress { cp in
                    q4h_post_attn_and_route(eng, Int32(il), Int32(T),
                                            Int32(b.out.rowStrideElems), op,
                                            Int32(b.cur.rowStrideElems), cp)
                }
            }

            // TRUE 3-WAY OVERLAP + SINGLE-CB FUSED COMBINE+NEXT_HC (zero Task.detached, zero 2nd CB!):
            let fnSh = L.fnShT6
            q4h_moe_start_fused(eng, Int32(il), Int32(T))
            let tSh0 = CFAbsoluteTimeGetCurrent()
            try await runANE(fnSh, inputs: [("h", b.cur)], outputs: [("sh_out", b.sh)])
            msAneSh += (CFAbsoluteTimeGetCurrent() - tSh0) * 1e3

            if il >= 1 && il < 39 {
                b.sh.withBaseAddress { sp in
                    b.cur.withBaseAddress { cp in
                        q4h_moe_finish_fused(
                            eng, Int32(il), Int32(T),
                            Int32(b.sh.rowStrideElems), sp,
                            Int32(il + 1), Int32(b.cur.rowStrideElems), cp,
                            0
                        )
                    }
                }
            } else if il == 39 && computeLogits {
                let wantAll = (allLogits && T > 1)
                let hSurf = wantAll ? headIn6 : headIn1
                b.sh.withBaseAddress { sp in
                    hSurf.withBaseAddress { hp in
                        q4h_moe_finish_fused(
                            eng, Int32(il), Int32(T),
                            Int32(b.sh.rowStrideElems), sp,
                            wantAll ? 0 : 1, Int32(hSurf.rowStrideElems), hp,
                            1
                        )
                    }
                }
            } else {
                b.sh.withBaseAddress { sp in
                    q4h_moe_finish_fused(eng, Int32(il), Int32(T), Int32(b.sh.rowStrideElems), sp, 0, 0, nil, 3)
                }
            }
        }

        if saveForMtp { q4h_save_trunk_h(eng, Int32(T)) }
        pos += T
        if !computeLogits { return [] }

        if allLogits && T > 1 {
            let tH0 = CFAbsoluteTimeGetCurrent()
            try await runANE(fnHeadT6, inputs: [("h", headIn6)], outputs: [("logits", logits6)])
            msAneHead += (CFAbsoluteTimeGetCurrent() - tH0) * 1e3

            let rowStride = Int32(logits6.rowStrideElems)
            let ta0 = CFAbsoluteTimeGetCurrent()
            let res = logits6.withBaseAddress { lp -> [Int32] in
                var out = [Int32](repeating: 0, count: T)
                out.withUnsafeMutableBufferPointer { rb in
                    q4h_argmax_fp16(lp, Int32(T), rowStride, 248320, rb.baseAddress!)
                }
                return out
            }
            msArgmax += (CFAbsoluteTimeGetCurrent() - ta0) * 1e3
            return res
        } else {
            let tH0 = CFAbsoluteTimeGetCurrent()
            try await runANE(fnHeadT1, inputs: [("h", headIn1)], outputs: [("logits", logits1)])
            msAneHead += (CFAbsoluteTimeGetCurrent() - tH0) * 1e3

            let s1r = Int32(logits1.rowStrideElems)
            let ta0 = CFAbsoluteTimeGetCurrent()
            let tok = logits1.withBaseAddress { lp -> Int32 in
                var best: Int32 = 0
                q4h_argmax_fp16(lp, 1, s1r, 248320, &best)
                return best
            }
            msArgmax += (CFAbsoluteTimeGetCurrent() - ta0) * 1e3
            return [tok]
        }
    }

    // TRUE 3-WAY PARALLEL REVERSE-WAVEFRONT SINGLE-PASS PREFILL (ANY length N >= 192 — ZERO cold SLRU tail!):
    //   Exact reverse of anemll-forge V8 hybrid prefill, adapted for Qwen4-35B-A3B MoE:
    //   CoreAI ANE (Mixer + ShExp, p256+p64+t6+t1) || Metal 4 NAX GPU (mHC + Router + Routed MoE) || F_NOCACHE NVMe (10 GB ONCE)!
    private func prefillSinglePassAne(
        _ tokens: [Int32],
        enableMtp: Bool,
        computeLogits: Bool,
        shouldStop: (@Sendable () async -> Bool)? = nil,
        onProgress: (@Sendable (Int, Int, Double, UInt64) -> Void)? = nil,
        totalForProgress: Int
    ) async throws -> Int32? {
        let N = tokens.count
        precondition(N > 0)

        // Lazily load p128 ANE functions ONCE on first long prefill (never reload/re-allocate on subsequent turns!)
        try loadP128Resources()

        // Decompose ANY N into p128 + t6 (with 1..5 padded in t6 -> ZERO t1 trunk functions ever loaded!)
        var allBlocks: [(off: Int, len: Int)] = []
        var curOff = 0
        while curOff + 128 <= N { allBlocks.append((curOff, 128)); curOff += 128 }
        while curOff + 6 <= N   { allBlocks.append((curOff, 6));   curOff += 6 }
        if curOff < N           { allBlocks.append((curOff, N - curOff)) }

        // Group blocks into balanced tiles whose starts are 128-aligned (default 2 tiles for >= 512 tok -> minimal MoE DRAM reads!)
        let envTiles = ProcessInfo.processInfo.arguments.firstIndex(of: "-pf_tiles").flatMap { i in
            i + 1 < ProcessInfo.processInfo.arguments.count ? Int(ProcessInfo.processInfo.arguments[i + 1]) : nil
        }
        let n128 = allBlocks.prefix(while: { $0.len == 128 }).count
        let wantTiles = envTiles ?? (n128 >= 6 ? 3 : (n128 >= 4 ? 2 : 1))
        let nTiles = max(1, min(wantTiles, min(8, max(1, n128))))
        struct PfTile { let off: Int; let len: Int; let blocks: [(off: Int, len: Int)] }
        var tiles: [PfTile] = []
        if nTiles == 1 {
            tiles.append(PfTile(off: 0, len: N, blocks: allBlocks))
        } else {
            let base128 = n128 / nTiles
            let rem128  = n128 % nTiles
            var bIdx = 0
            for ti in 0..<nTiles {
                let cnt = (ti == nTiles - 1) ? (allBlocks.count - bIdx) : (base128 + (ti < rem128 ? 1 : 0))
                let sub = Array(allBlocks[bIdx..<(bIdx + cnt)])
                bIdx += cnt
                let tOff = sub.first!.off
                let tLen = sub.reduce(0) { $0 + $1.len }
                tiles.append(PfTile(off: tOff, len: tLen, blocks: sub))
            }
        }

        let startPos = pos
        let t0 = CFAbsoluteTimeGetCurrent()
        let gdn0 = msAneGdn, qsa0 = msAneQsa, qm0 = msQsaMetal, sh0 = msAneSh

        let ok = tokens.withUnsafeBufferPointer { tp in
            q4h_ane_pf_begin(eng, tp.baseAddress!, Int32(N), Int32(tiles.count))
        }
        if !ok { return nil }
        defer { q4h_ane_pf_end(eng) }

        @inline(__always)
        func submitQsaAsync(_ L: LayerSlot, _ pos0: Int, _ T: Int, _ b: BatchSurfs) {
            b.q.withBaseAddress { qp in
                b.k.withBaseAddress { kp in
                    b.v.withBaseAddress { vp in
                        b.idxQ.withBaseAddress { iqp in
                            b.idxK.withBaseAddress { ikp in
                                b.attnO.withBaseAddress { op in
                                    q4h_qsa_attend_async(
                                        eng, Int32(L.qsaSlot), Int32(pos0), Int32(T),
                                        qp,  Int32(b.q.strideElems(0)),    Int32(b.q.strideElems(1)),
                                        kp,  Int32(b.k.strideElems(0)),    Int32(b.k.strideElems(1)),
                                        vp,  Int32(b.v.strideElems(0)),    Int32(b.v.strideElems(1)),
                                        iqp, Int32(b.idxQ.strideElems(0)), Int32(b.idxQ.strideElems(1)),
                                        ikp, Int32(b.idxK.strideElems(0)),
                                        op,  Int32(b.attnO.strideElems(1))
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }

        @inline(__always)
        func runMixerTile(_ L: LayerSlot, _ tile: PfTile) async throws {
            if L.isQSA {
                // 2-slot ping-pong overlap: ANE(qsa_in, b) & ANE(qsa_out, b-1) run SIMULTANEOUSLY with GPU(QSA_M, b-1 / b)!
                let p128Count = tile.blocks.prefix(while: { $0.len == 128 }).count
                if p128Count >= 2 {
                    let bufs = [s128!, s128Alt!]
                    let fnIn = L.fnQsaInP128!
                    let fnOut = L.fnQsaOutP128!

                    // Prime block 0: copy_to -> ANE(qsa_in, 0) -> GPU_ASYNC(QSA_M, 0)
                    let blk0 = tile.blocks[0]
                    bufs[0].cos.withBaseAddress { cp in
                        bufs[0].sin.withBaseAddress { sp in
                            q4h_fill_rope_fp16(Int32(startPos + blk0.off), 128, cp, sp)
                        }
                    }
                    bufs[0].cur.withBaseAddress { cp in
                        q4h_ane_pf_copy_to_ane_attn(eng, Int32(L.index), Int32(blk0.off), 128, Int32(bufs[0].cur.rowStrideElems), cp)
                    }
                    let t0a = CFAbsoluteTimeGetCurrent()
                    try await runANE(
                        fnIn,
                        inputs: [("cur", bufs[0].cur), ("cos", bufs[0].cos), ("sin", bufs[0].sin)],
                        outputs: [("q", bufs[0].q), ("k", bufs[0].k), ("v", bufs[0].v), ("gate", bufs[0].gate), ("idx_q", bufs[0].idxQ), ("idx_k", bufs[0].idxK)]
                    )
                    msAneQsa += (CFAbsoluteTimeGetCurrent() - t0a) * 1e3
                    submitQsaAsync(L, startPos + blk0.off, 128, bufs[0])

                    // Pipelined steady state: ANE(qsa_in, bi) || GPU(QSA_M, bi-1), then GPU(QSA_M, bi) || ANE(qsa_out, bi-1)!
                    for bi in 1..<p128Count {
                        let curB  = bufs[bi & 1]
                        let prevB = bufs[(bi - 1) & 1]
                        let curBlk  = tile.blocks[bi]
                        let prevBlk = tile.blocks[bi - 1]

                        curB.cos.withBaseAddress { cp in
                            curB.sin.withBaseAddress { sp in
                                q4h_fill_rope_fp16(Int32(startPos + curBlk.off), 128, cp, sp)
                            }
                        }
                        curB.cur.withBaseAddress { cp in
                            q4h_ane_pf_copy_to_ane_attn(eng, Int32(L.index), Int32(curBlk.off), 128, Int32(curB.cur.rowStrideElems), cp)
                        }
                        let tIn0 = CFAbsoluteTimeGetCurrent()
                        try await runANE(
                            fnIn,
                            inputs: [("cur", curB.cur), ("cos", curB.cos), ("sin", curB.sin)],
                            outputs: [("q", curB.q), ("k", curB.k), ("v", curB.v), ("gate", curB.gate), ("idx_q", curB.idxQ), ("idx_k", curB.idxK)]
                        )
                        msAneQsa += (CFAbsoluteTimeGetCurrent() - tIn0) * 1e3

                        let tW0 = CFAbsoluteTimeGetCurrent()
                        q4h_qsa_attend_wait(eng)
                        msQsaMetal += (CFAbsoluteTimeGetCurrent() - tW0) * 1e3

                        submitQsaAsync(L, startPos + curBlk.off, 128, curB)

                        let tOut0 = CFAbsoluteTimeGetCurrent()
                        try await runANE(
                            fnOut,
                            inputs: [("attn_o", prevB.attnO), ("gate", prevB.gate)],
                            outputs: [("attn_out", prevB.out)]
                        )
                        msAneQsa += (CFAbsoluteTimeGetCurrent() - tOut0) * 1e3
                        prevB.out.withBaseAddress { op in
                            q4h_ane_pf_copy_from_ane_attn(eng, Int32(prevBlk.off), 128, Int32(prevB.out.rowStrideElems), op)
                        }
                    }

                    // Drain last p128 block
                    let lastB   = bufs[(p128Count - 1) & 1]
                    let lastBlk = tile.blocks[p128Count - 1]
                    let tW1 = CFAbsoluteTimeGetCurrent()
                    q4h_qsa_attend_wait(eng)
                    msQsaMetal += (CFAbsoluteTimeGetCurrent() - tW1) * 1e3

                    let tOut1 = CFAbsoluteTimeGetCurrent()
                    try await runANE(
                        fnOut,
                        inputs: [("attn_o", lastB.attnO), ("gate", lastB.gate)],
                        outputs: [("attn_out", lastB.out)]
                    )
                    msAneQsa += (CFAbsoluteTimeGetCurrent() - tOut1) * 1e3
                    lastB.out.withBaseAddress { op in
                        q4h_ane_pf_copy_from_ane_attn(eng, Int32(lastBlk.off), 128, Int32(lastB.out.rowStrideElems), op)
                    }

                    // Remaining tail blocks (t6 / t1)
                    for bi in p128Count..<tile.blocks.count {
                        let blk = tile.blocks[bi]
                        let b = batchSurfs(blk.len)
                        b.cos.withBaseAddress { cp in
                            b.sin.withBaseAddress { sp in
                                q4h_fill_rope_fp16(Int32(startPos + blk.off), Int32(blk.len), cp, sp)
                            }
                        }
                        b.cur.withBaseAddress { cp in
                            q4h_ane_pf_copy_to_ane_attn(eng, Int32(L.index), Int32(blk.off), Int32(blk.len), Int32(b.cur.rowStrideElems), cp)
                        }
                        try await runQsaLayer(L, T: blk.len, pos0: startPos + blk.off, b: b)
                        b.out.withBaseAddress { op in
                            q4h_ane_pf_copy_from_ane_attn(eng, Int32(blk.off), Int32(blk.len), Int32(b.out.rowStrideElems), op)
                        }
                    }
                } else {
                    for blk in tile.blocks {
                        let b = batchSurfs(blk.len)
                        b.cos.withBaseAddress { cp in
                            b.sin.withBaseAddress { sp in
                                q4h_fill_rope_fp16(Int32(startPos + blk.off), Int32(blk.len), cp, sp)
                            }
                        }
                        b.cur.withBaseAddress { cp in
                            q4h_ane_pf_copy_to_ane_attn(eng, Int32(L.index), Int32(blk.off), Int32(blk.len), Int32(b.cur.rowStrideElems), cp)
                        }
                        try await runQsaLayer(L, T: blk.len, pos0: startPos + blk.off, b: b)
                        b.out.withBaseAddress { op in
                            q4h_ane_pf_copy_from_ane_attn(eng, Int32(blk.off), Int32(blk.len), Int32(b.out.rowStrideElems), op)
                        }
                    }
                }
            } else {
                let tAne0 = CFAbsoluteTimeGetCurrent()
                for blk in tile.blocks {
                    let b = batchSurfs(blk.len)
                    b.cur.withBaseAddress { cp in
                        q4h_ane_pf_copy_to_ane_attn(eng, Int32(L.index), Int32(blk.off), Int32(blk.len), Int32(b.cur.rowStrideElems), cp)
                    }
                    let sIn = L.stateCur
                    let sOut = sIn ^ 1
                    if blk.len <= 6 {
                        try await runANE(
                            L.fnGdnT6!,
                            inputs: [("cur", b.cur), ("conv_state", L.convState[sIn]), ("rec_state", L.recState[sIn])],
                            outputs: [("gdn_out", b.out), ("conv_all", L.convAll6!), ("rec_all", L.recAll6!)]
                        )
                        // Commit exact blk.len tokens (1..6) of this single GDN layer from conv_all/rec_all[blk.len - 1]!
                        let cDstS1 = Int32(L.convState[sOut].strideElems(1))
                        let cSrcS1 = Int32(L.convAll6!.strideElems(1))
                        let rStride0 = L.recAll6!.strideElems(0) * L.recAll6!.elemBytes
                        let rCopyB   = min(L.recState[sOut].surface.allocationSize, rStride0)
                        L.convState[sOut].surface.lock(options: [], seed: nil)
                        L.convAll6!.surface.lock(options: .readOnly, seed: nil)
                        L.recState[sOut].surface.lock(options: [], seed: nil)
                        L.recAll6!.surface.lock(options: .readOnly, seed: nil)
                        var cd: [UnsafeMutableRawPointer?] = [L.convState[sOut].surface.baseAddress]
                        var cs: [UnsafeRawPointer?] = [UnsafeRawPointer(L.convAll6!.surface.baseAddress)]
                        var rd: [UnsafeMutableRawPointer?] = [L.recState[sOut].surface.baseAddress]
                        var rs: [UnsafeRawPointer?] = [UnsafeRawPointer(L.recAll6!.surface.baseAddress)]
                        q4h_commit_gdn_t4_states(1, Int32(blk.len - 1), &cd, &cs, cDstS1, cSrcS1, &rd, &rs, rCopyB, rStride0)
                        L.convState[sOut].surface.unlock(options: [], seed: nil)
                        L.convAll6!.surface.unlock(options: .readOnly, seed: nil)
                        L.recState[sOut].surface.unlock(options: [], seed: nil)
                        L.recAll6!.surface.unlock(options: .readOnly, seed: nil)
                        L.stateCur = sOut
                    } else {
                        try await runANE(
                            L.fnGdnP128!,
                            inputs: [("cur", b.cur), ("conv_state", L.convState[sIn]), ("rec_state", L.recState[sIn])],
                            outputs: [("gdn_out", b.out), ("new_conv_state", L.convState[sOut]), ("new_rec_state", L.recState[sOut])]
                        )
                        L.stateCur = sOut
                    }
                    b.out.withBaseAddress { op in
                        q4h_ane_pf_copy_from_ane_attn(eng, Int32(blk.off), Int32(blk.len), Int32(b.out.rowStrideElems), op)
                    }
                }
                msAneGdn += (CFAbsoluteTimeGetCurrent() - tAne0) * 1e3
            }
        }

        @inline(__always)
        func runShExpTile(_ L: LayerSlot, _ tile: PfTile) async throws {
            let tSh0 = CFAbsoluteTimeGetCurrent()
            for blk in tile.blocks {
                let b = batchSurfs(blk.len)
                let fnSh = (blk.len == 128) ? L.fnShP128! : L.fnShT6
                b.cur.withBaseAddress { cp in
                    q4h_ane_pf_copy_to_ane_sh(eng, Int32(blk.off), Int32(blk.len), Int32(b.cur.rowStrideElems), cp)
                }
                try await runANE(fnSh, inputs: [("h", b.cur)], outputs: [("sh_out", b.sh)])
                b.sh.withBaseAddress { sp in
                    q4h_ane_pf_copy_from_ane_sh(eng, Int32(blk.off), Int32(blk.len), Int32(b.sh.rowStrideElems), sp)
                }
            }
            msAneSh += (CFAbsoluteTimeGetCurrent() - tSh0) * 1e3
        }

        for il in 0..<40 {
            if let stop = shouldStop, await stop() { return -1 }
            let L = layers[il]

            if il == 0 || il == 1 {
                q4h_ane_pf_prep_attn(eng, Int32(il))
            }

            // REVERSE-WAVEFRONT PIPELINE:
            //   ANE Mixer(il, ti) || GPU FFN+Router+NAX_MoE(il, ti-1) || NVMe(il+1)
            //   Cross-layer (il=1..38): ANE Mixer(il+1, 0) || GPU FFN+MoE+Combine(il, K-1)!
            for ti in 0..<tiles.count {
                let tile = tiles[ti]
                q4h_ane_pf_wait_tile_attn_ready(eng, Int32(ti))
                try await runMixerTile(L, tile)
                q4h_ane_pf_submit_tile_ffn_moe(eng, Int32(il), Int32(ti), Int32(tile.off), Int32(tile.len))

                if ti > 0 {
                    let prev = ti - 1
                    let pTile = tiles[prev]
                    q4h_ane_pf_wait_tile_ffn_ready(eng, Int32(prev))
                    try await runShExpTile(L, pTile)
                    q4h_ane_pf_submit_tile_combine_next(eng, Int32(il), Int32(prev), Int32(pTile.off), Int32(pTile.len))
                }
            }
            let lastTi = tiles.count - 1
            let lastTile = tiles[lastTi]
            q4h_ane_pf_wait_tile_ffn_ready(eng, Int32(lastTi))
            try await runShExpTile(L, lastTile)
            q4h_ane_pf_submit_tile_combine_next(eng, Int32(il), Int32(lastTi), Int32(lastTile.off), Int32(lastTile.len))

            if let onProgress, (il % 4 == 3 || il == 39) {
                let dt = max(CFAbsoluteTimeGetCurrent() - t0, 1e-6)
                let estDone = min(N, (N * (il + 1)) / 40)
                onProgress(estDone, totalForProgress, Double(estDone) / dt, aneCallsSession)
            }
        }

        q4h_ane_pf_sync_all(eng)
        let tTrunkMs = (CFAbsoluteTimeGetCurrent() - t0) * 1e3
        pos += N

        // 6. Batched KV-only MTP40 catchup on CoreAI ANE (p256 + p64 + t6 + t1 with ZERO SSD preads!)
        let tMtp0 = CFAbsoluteTimeGetCurrent()
        if enableMtp {
            for blk in allBlocks {
                let b = batchSurfs(blk.len)
                let fnIn = (blk.len == 128) ? mtpLayer.fnQsaInP128! : mtpLayer.fnQsaInT6!
                let slice = Array(tokens[blk.off..<(blk.off + blk.len)])
                b.cos.withBaseAddress { cp in
                    b.sin.withBaseAddress { sp in
                        q4h_fill_rope_fp16(Int32(startPos + blk.off), Int32(blk.len), cp, sp)
                    }
                }
                slice.withUnsafeBufferPointer { tp in
                    b.cur.withBaseAddress { cp in
                        q4h_ane_pf_mtp_prep_block_and_hc_mix(
                            eng, tp.baseAddress!, Int32(blk.off), Int32(blk.len), true,
                            Int32(b.cur.rowStrideElems), cp
                        )
                    }
                }
                try await runANE(
                    fnIn,
                    inputs: [("cur", b.cur), ("cos", b.cos), ("sin", b.sin)],
                    outputs: [("q", b.q), ("k", b.k), ("v", b.v), ("gate", b.gate), ("idx_q", b.idxQ), ("idx_k", b.idxK)]
                )
                b.k.withBaseAddress { kp in
                    b.v.withBaseAddress { vp in
                        b.idxK.withBaseAddress { ikp in
                            q4h_qsa_append_kv_only(
                                eng, Int32(mtpLayer.qsaSlot), Int32(startPos + blk.off), Int32(blk.len),
                                kp, Int32(b.k.strideElems(0)), Int32(b.k.strideElems(1)),
                                vp, Int32(b.v.strideElems(0)), Int32(b.v.strideElems(1)),
                                ikp, Int32(b.idxK.strideElems(0))
                            )
                        }
                    }
                }
            }
        }
        let tMtpMs = (CFAbsoluteTimeGetCurrent() - tMtp0) * 1e3
        print(String(format: "[q4h_ane_pf] swift | N=%d tiles=%d trunk=%.1f ms | ANE(GDN=%.1f QSA=%.1f Sh=%.1f) QSA_M=%.1f MTP=%.1f",
                     N, tiles.count, tTrunkMs, msAneGdn - gdn0, msAneQsa - qsa0, msAneSh - sh0, msQsaMetal - qm0, tMtpMs))
        fflush(stdout)

        if !computeLogits { return 0 }
        headIn1.withBaseAddress { hp in
            q4h_ane_pf_head_mix(eng, Int32(headIn1.rowStrideElems), hp)
        }
        let tH0 = CFAbsoluteTimeGetCurrent()
        try await runANE(fnHeadT1, inputs: [("h", headIn1)], outputs: [("logits", logits1)])
        msAneHead += (CFAbsoluteTimeGetCurrent() - tH0) * 1e3
        let s1r = Int32(logits1.rowStrideElems)
        return logits1.withBaseAddress { lp -> Int32 in
            var best: Int32 = 0
            q4h_argmax_fp16(lp, 1, s1r, 248320, &best)
            return best
        }
    }

    // Fast p64/t6/t1 CoreAI ANE prefill + single-pass 3-way parallel ANE || NAX MoE || NVMe for >= 192 tok!
    func prefillTokens(
        _ ptoks: [Int32],
        enableMtp: Bool,
        shouldStop: (@Sendable () async -> Bool)? = nil,
        onProgress: (@Sendable (Int, Int, Double, UInt64) -> Void)? = nil
    ) async throws -> Int32 {
        let maxAvail = max(0, ctxLimit - pos - 32)
        guard maxAvail > 0 else { return -1 }
        let effToks = ptoks.count > maxAvail ? Array(ptoks.prefix(maxAvail)) : ptoks
        let tStart = CFAbsoluteTimeGetCurrent()
        var idx = 0
        var nextTok: Int32 = -1

        // Single-pass 3-way parallel Reverse-Wavefront ANE || Metal 4 NAX MoE || NVMe prefill for ALL N >= 128!
        if effToks.count >= 128 {
            if let r = try await prefillSinglePassAne(
                effToks,
                enableMtp: enableMtp,
                computeLogits: true,
                shouldStop: shouldStop,
                onProgress: onProgress,
                totalForProgress: effToks.count
            ) {
                return r
            }
        }

        while idx < effToks.count {
            if let stop = shouldStop, await stop() { return -1 }
            let rem = effToks.count - idx
            let step = min(6, rem)
            let chunk = Array(effToks[idx..<(idx + step)])
            let startPos = pos
            let isLast = (idx + step == effToks.count)
            let preds = try await forwardTrunk(
                tokens: chunk,
                computeLogits: isLast,
                allLogits: false,
                saveForMtp: enableMtp,
                snapshotSeq: false
            )
            commitGdnT6(nAcc: step - 1) // Commit exact step (1..6) tokens!
            if let p = preds.first { nextTok = p }
            if enableMtp {
                try await runMtpCatchupBatch(tokens: chunk, mtpPos: startPos, usePendingT0: true)
                q4h_set_pending_h_from_trunk(eng, Int32(step - 1))
            }
            idx += step
            if let onProgress {
                let dt = max(CFAbsoluteTimeGetCurrent() - tStart, 1e-6)
                onProgress(idx, effToks.count, Double(idx) / dt, aneCallsSession)
            }
        }
        if effToks.count >= 64 {
            q4h_post_prefill_trim(eng)
        }
        return nextTok
    }

    // One Dec 7 MTP5 (T=6) decode cycle:
    //   1. Draft 5 tokens on blk.40 ANE + zero-RAM 77.6K ANE draft head (~5.5 ms total head!)
    //   2. Verify [lastTok, d0..d4] in ONE T=6 40L LUT4 ANE + Metal 4 MoE + 248K LUT6 lm_head_t6 pass!
    //   3. Zero-rollback GDN commit via rec_all (< 0.5 ms!)
    //   4. Catch up blk.40 KV for accepted drafts!
    func decodeCycleMtp5(lastTok: Int32) async throws -> [Int32] {
        if pos + 6 > ctxLimit {
            if pos >= ctxLimit { return [] }
            let r = try await forwardTrunk(tokens: [lastTok], computeLogits: true, allLogits: false, saveForMtp: false, snapshotSeq: false)
            return r
        }

        let pos0 = pos
        // Adaptive confidence-gated MTP5 drafting (100% lossless greedy match!):
        //   - High-confidence tokens (code/Tetris, margin >= 1.1) draft all 5 tokens (T=6 -> 5.2+ tok/cyc!)
        //   - Low-confidence tokens (open prose/C11, margin < 1.1) stop drafting early -> saves wasted MTP steps + wasted SSD misses!
        let minMargin: Float = 1.1
        var drafts: [Int32] = []
        drafts.reserveCapacity(5)
        let d0 = try await runMtpStepT1(tok: lastTok, mtpPos: pos0, hSrc: 0, trunkIdx: 0, computeLogits: true)
        drafts.append(d0.tok)
        var prevMargin = d0.margin
        for k in 1..<5 {
            if prevMargin < minMargin { break }
            let dk = try await runMtpStepT1(tok: drafts[k - 1], mtpPos: pos0 + k, hSrc: 2, trunkIdx: 0, computeLogits: true)
            drafts.append(dk.tok)
            prevMargin = dk.margin
        }
        let nDrafts = drafts.count

        var verifyBatch: [Int32] = [lastTok]
        verifyBatch.append(contentsOf: drafts)
        let tgtPreds = try await forwardTrunk(
            tokens: verifyBatch,
            computeLogits: true,
            allLogits: true,
            saveForMtp: true,
            snapshotSeq: true
        )

        var nAcc = 0
        while nAcc < nDrafts && drafts[nAcc] == tgtPreds[nAcc] {
            mtpPosAcc[nAcc] += 1
            nAcc += 1
        }
        mtpCycles += 1
        mtpDraftedTotal += nDrafts
        mtpAcceptedTotal += nAcc

        // Zero-rollback exact GDN commit for ANY nAcc in 0..nDrafts (< 0.5 ms vs 19.0 ms replay!)
        commitGdnT6(nAcc: nAcc)
        let nKeep = nAcc + 1
        if nKeep < verifyBatch.count {
            pos = pos0 + nKeep
            q4h_commit_prefix_seq(eng, Int32(nKeep))
        }

        // Catch up blk.40 KV cache in ONE batched KV-only ANE call (slot pos0 was already computed exact in draft step 0!)
        if nAcc > 0 {
            try await runMtpCatchupBatch(tokens: Array(drafts[0..<nAcc]), mtpPos: pos0 + 1, usePendingT0: false)
        }
        q4h_set_pending_h_from_trunk(eng, Int32(nAcc))

        var emitted: [Int32] = []
        emitted.reserveCapacity(nAcc + 1)
        for j in 0..<nAcc { emitted.append(drafts[j]) }
        emitted.append(tgtPreds[nAcc])
        return emitted
    }

    func forwardBatch(tokens: [Int32], computeLogits: Bool) async throws -> Int32 {
        let r = try await forwardTrunk(tokens: tokens, computeLogits: computeLogits, allLogits: false, saveForMtp: false, snapshotSeq: false)
        return r.first ?? -1
    }

    func generateTurn(
        promptText: String,
        maxNewTokens: Int,
        enableMtp: Bool = true,
        shouldStop: @escaping @Sendable () async -> Bool,
        onPrefillProgress: (@Sendable (Int, Int, Double, UInt64) -> Void)? = nil,
        onPrefillDone: @escaping @Sendable (Double, Double, Int, UInt64) -> Void,
        onToken: @escaping @Sendable (String, Double, Double, Double, UInt64, Double) -> Void
    ) async throws -> String {
        let rawToks = tokenize(promptText)
        let maxAvail = max(0, ctxLimit - pos - 32)
        if maxAvail <= 0 {
            return String(format: "Context limit (%d tok) reached — tap Reset to start a new turn.", ctxLimit)
        }
        let ptoks = rawToks.count > maxAvail ? Array(rawToks.prefix(maxAvail)) : rawToks
        let nPtoks = ptoks.count
        guard nPtoks > 0 else { return "Empty prompt" }

        let aneCallsBeforePrefill = aneCallsSession
        let tPre0 = CFAbsoluteTimeGetCurrent()
        var nextTok = try await prefillTokens(
            ptoks,
            enableMtp: enableMtp,
            shouldStop: shouldStop,
            onProgress: onPrefillProgress
        )
        if nextTok < 0 { return "Stopped" }
        let preMs = (CFAbsoluteTimeGetCurrent() - tPre0) * 1e3
        let preTps = Double(nPtoks) / max(preMs / 1000.0, 1e-6)
        let preAneCalls = aneCallsSession - aneCallsBeforePrefill
        onPrefillDone(preTps, preMs, nPtoks, aneCallsSession)

        resetTimersAndStats()
        let tDec0 = CFAbsoluteTimeGetCurrent()
        var genCount = 0
        if !q4h_is_eog(eng, nextTok) {
            genCount = 1
            onToken(detokenize(nextTok), 0.0, 0.0, 1.0, aneCallsSession, 0.0)
        }
        var hitEog = q4h_is_eog(eng, nextTok)
        while genCount < maxNewTokens && !hitEog && pos < ctxLimit {
            if await shouldStop() { break }
            let newToks: [Int32]
            if enableMtp {
                newToks = try await decodeCycleMtp5(lastTok: nextTok)
            } else {
                let t = try await forwardBatch(tokens: [nextTok], computeLogits: true)
                newToks = [t]
            }
            if newToks.isEmpty { break }
            var piece = ""
            for tok in newToks {
                if q4h_is_eog(eng, tok) {
                    hitEog = true
                    break
                }
                piece += detokenize(tok)
                genCount += 1
                nextTok = tok
                if genCount >= maxNewTokens { break }
            }
            if !piece.isEmpty {
                let elSec = max(CFAbsoluteTimeGetCurrent() - tDec0, 1e-6)
                let st = getStats()
                let hitPct = (st.slru_hits + st.slru_misses > 0)
                    ? 100.0 * Double(st.slru_hits) / Double(st.slru_hits + st.slru_misses) : 0.0
                let tokPerCyc = mtpCycles > 0 ? Double(mtpAcceptedTotal + mtpCycles) / Double(mtpCycles) : 1.0
                let aneMsPerCyc = mtpCycles > 0 ? aneActiveMsTotal / Double(mtpCycles) : aneActiveMsTotal
                onToken(piece, Double(max(1, genCount - 1)) / elSec, hitPct, tokPerCyc, aneCallsSession, aneMsPerCyc)
            }
        }
        let decSec = max(CFAbsoluteTimeGetCurrent() - tDec0, 1e-6)
        let nDec = max(1, genCount - 1)
        let st = getStats()
        let hitPct = (st.slru_hits + st.slru_misses > 0)
            ? 100.0 * Double(st.slru_hits) / Double(st.slru_hits + st.slru_misses) : 0.0
        let tokPerCyc = mtpCycles > 0 ? Double(mtpAcceptedTotal + mtpCycles) / Double(mtpCycles) : 1.0
        let aneMsPerCyc = mtpCycles > 0 ? aneActiveMsTotal / Double(mtpCycles) : aneActiveMsTotal
        let truncNote = rawToks.count > nPtoks ? " (capped at \(ctxLimit))" : ""
        return String(format: "Prefill %d tok%@ @ %.1f t/s | Decode %d tok @ %.2f t/s (MTP5 %.2f t/c) | ANE(%@ 12/12) %llu calls (%.1f ms/c) | SLRU=%.0f%% | RAM=%.2f GB",
                      nPtoks, truncNote, preTps, genCount, Double(nDec) / decSec, tokPerCyc,
                      aneDeviceArch, preAneCalls + aneCallsTotal, aneMsPerCyc, hitPct, hybridPhysFootprintMBPublic() / 1000.0)
    }
}

// MARK: - CLI Benchmark Entrypoint (-hybrid_full)

func runFullHybridQwen4Engine(_ emit: @escaping @Sendable (String) -> Void) async {
    let args = ProcessInfo.processInfo.arguments
    func argInt(_ flag: String, _ def: Int) -> Int {
        if let i = args.firstIndex(of: flag), i + 1 < args.count, let v = Int(args[i + 1]) { return v }
        return def
    }
    func argStr(_ flag: String, _ def: String) -> String {
        if let i = args.firstIndex(of: flag), i + 1 < args.count { return args[i + 1] }
        return def
    }
    let moeCacheMiB = argInt("-moe_cache_mib", 3456)
    let nGen        = argInt("-n_gen", 128)
    let nRuns       = argInt("-runs", 2)
    let mtpMode     = argInt("-mtp", 5)
    let promptKind  = argStr("-prompt", "c11")
    let enableMtp   = (mtpMode > 0)

    emit("=== Starting ANEMLL-FORGE Qwen4-35B-A3B Hybrid Engine (12/12 CoreAI ANE LUT4/LUT6 + Metal 4 MoE + 5K QSA + Zero llama.cpp) ===")
    emit(String(format: "OS: %@ | deviceArch=%@ | start fp=%.1f MB | avail=%.1f MB | thermal=%@ | moe_cache=%d MiB mtp=%d n_gen=%d runs=%d prompt=%@",
                ProcessInfo.processInfo.operatingSystemVersionString, AIModel.deviceArchitectureName,
                hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic(),
                moeCacheMiB, mtpMode, nGen, nRuns, promptKind))

    do {
        let sess = try await Qwen4HybridSession(moeCacheMiB: moeCacheMiB, maxCtx: 5120) { msg in
            emit("  \(msg)")
        }

        let promptStr: String
        if promptKind == "tetris" {
            promptStr = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nBuild a complete, playable Tetris game in a single self-contained HTML5 file with inline CSS and JavaScript, smooth canvas rendering, score, next piece preview, and keyboard controls.<|im_end|>\n<|im_start|>assistant\n<think></think>"
        } else if promptKind == "prefill2k" || promptKind == "prefill4k" {
            let nSections = (promptKind == "prefill4k") ? 19 : 15
            let needleIdx = (promptKind == "prefill4k") ? 11 : 8
            var body = "You are reviewing a long technical architecture report on mobile LLM inference. Read all sections carefully and answer the final question concisely.\n\n"
            for i in 1...nSections {
                let kind = (i % 4 == 0) ? "QSA Sparse Attention (top-k block selection, 16 query heads, 2 KV heads, head_dim=256)" : "Gated DeltaNet Recurrent Layer (32 value heads, conv1d kernel=4, FP32 state)"
                let bw = String(format: "%.1f", 2.4 + Double(i % 5) * 0.15)
                let hit = 86 + (i % 9)
                body += "Section \(i): Layer \(i) uses \(kind).\n"
                if i == needleIdx {
                    let key = (promptKind == "prefill4k") ? "FORGE-NAX-4096" : "ANEMLL-H19P-2048"
                    let target = (promptKind == "prefill4k") ? "600 tok/s" : "500 tok/s"
                    body += "CRITICAL AUDIT NOTE: The secret passkey for this benchmark run is \(key), and the verified target prefill rate is \(target).\n"
                }
                body += "Subsystem notes: During speculative verification (batch T=6), layer \(i) routes each token across 256 IQ2/IQ3 experts (top-8 active) plus one dense shared expert with sigmoid gating. The ClassLRU device cache keeps resident hot expert slabs in unified Metal memory while cold misses stream via 8-lane 16 KiB page-aligned F_NOCACHE pread at \(bw) GB/s with \(hit)% cache hit rate. Hyper-connection mixing applies low-rank Q8 projections across 4 residual streams before and after each block, and Engram per-layer embeddings inject hashed n-gram table lookups from zero-footprint mmap SSD storage. CoreAI ANE executes dense GDN, QSA projections, and shared experts in parallel with Metal 4 NAX routed MoE.\n\n"
            }
            body += "Question: What is the secret passkey and verified target prefill rate mentioned in the CRITICAL AUDIT NOTE, and in which section did it appear? Reply in 2 concise sentences."
            promptStr = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n\(body)<|im_end|>\n<|im_start|>assistant\n<think></think>"
        } else {
            promptStr = String(cString: q4h_get_code_prompt())
        }
        let ptoks = await sess.tokenize(promptStr)
        emit("PROMPT_TOKENS: count=\(ptoks.count) (first4=\(ptoks.prefix(4).map(String.init).joined(separator: ",")) last4=\(ptoks.suffix(4).map(String.init).joined(separator: ",")))")

        for runIdx in 1...max(1, nRuns) {
            let tag = (runIdx == 1) ? "RUN1_COLD" : "RUN\(runIdx)_WARM"
            await sess.resetConversation()

            let tPre0 = CFAbsoluteTimeGetCurrent()
            let firstTok = try await sess.prefillTokens(ptoks, enableMtp: enableMtp)
            let preMs = (CFAbsoluteTimeGetCurrent() - tPre0) * 1e3
            let preTel = await sess.getAneTelemetry()
            emit(String(format: "[%@] prefill: %d tok in %.1f ms (%.2f t/s) | ANE_calls=%llu | fp=%.1f MB | avail=%.1f MB | thermal=%@",
                        tag, ptoks.count, preMs, Double(ptoks.count) / (preMs / 1000.0),
                        preTel.calls, hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
            let top5 = await sess.top5Logits()
            emit("[\(tag)] prefill_top5: " + top5.map { String(format: "%d(%.4f,'%@')", $0.0, $0.1, $0.2) }.joined(separator: " "))

            await sess.resetTimersAndStats()
            let tDec0 = CFAbsoluteTimeGetCurrent()
            var curTok = firstTok
            var genToks: [Int32] = [firstTok]
            var genText = await sess.detokenize(firstTok)
            var cycTimes: [Double] = []
            while genToks.count < nGen {
                if await sess.isEog(curTok) { break }
                let tc0 = CFAbsoluteTimeGetCurrent()
                let emitted: [Int32]
                if enableMtp {
                    emitted = try await sess.decodeCycleMtp5(lastTok: curTok)
                } else {
                    emitted = [try await sess.forwardBatch(tokens: [curTok], computeLogits: true)]
                }
                cycTimes.append((CFAbsoluteTimeGetCurrent() - tc0) * 1e3)
                if emitted.isEmpty { break }
                for t in emitted {
                    genToks.append(t)
                    genText += await sess.detokenize(t)
                    curTok = t
                    if genToks.count >= nGen { break }
                }
            }
            let decMs = (CFAbsoluteTimeGetCurrent() - tDec0) * 1e3
            cycTimes.sort()
            let medCyc = cycTimes.isEmpty ? 0.0 : cycTimes[cycTimes.count / 2]
            let nDecToks = max(1, genToks.count - 1)
            let st = await sess.getStats()
            let gdnMs = await sess.msAneGdn
            let qsaMs = await sess.msAneQsa
            let qsaMMs = await sess.msQsaMetal
            let shMs  = await sess.msAneSh
            let hdMs  = await sess.msAneHead
            let amxMs = await sess.msArgmax
            let mtpMs = await sess.msMtpTotal
            let mHdMs = await sess.msMtpHead
            let mCuMs = await sess.msMtpCatchup
            let rbMs  = await sess.msRollback
            let cycs  = await sess.mtpCycles
            let accT  = await sess.mtpAcceptedTotal
            let dftT  = await sess.mtpDraftedTotal
            let pAcc  = await sess.mtpPosAcc
            let hitRate = (st.slru_hits + st.slru_misses > 0)
                ? 100.0 * Double(st.slru_hits) / Double(st.slru_hits + st.slru_misses) : 0.0
            let mtpHitRate = (st.mtp_hits + st.mtp_misses > 0)
                ? 100.0 * Double(st.mtp_hits) / Double(st.mtp_hits + st.mtp_misses) : 0.0
            let aneTel = await sess.getAneTelemetry()

            let modeLabel = enableMtp ? "Dec7 MTP5 T=6 CoreAI-ANE LUT4/LUT6" : "T=1 no-MTP CoreAI-ANE LUT4/LUT6"
            emit(String(format: "[%@] ANE_VERIFY | arch=%@ bundles=%d/12 | calls=%llu (session=%llu) | active_ane_ms=%.1f (%.1f ms/cyc)",
                        tag, aneTel.arch, aneTel.bundles, aneTel.calls, aneTel.sessionCalls,
                        aneTel.ms, cycs > 0 ? aneTel.ms / Double(cycs) : aneTel.ms))
            emit(String(format: "[%@] DECODE (%@): %d tok in %.1f ms -> %.2f tok/s (med_cyc=%.1f ms) | fp=%.1f MB | avail=%.1f MB | thermal=%@",
                        tag, modeLabel, nDecToks, decMs, Double(nDecToks) / (decMs / 1000.0), medCyc,
                        hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
            if enableMtp && cycs > 0 {
                let c = Double(cycs)
                emit(String(format: "[%@] MTP5 STATS | cycles=%d drafted=%d accepted=%d (%.1f%%) | committed=%.2f tok/cyc | pos_acc=(%.2f,%.2f,%.2f,%.2f,%.2f) | mtp=%.1f ms/cyc (head=%.1f catchup=%.1f mtp_hit=%.1f%%) rb=%.2f ms/cyc",
                            tag, cycs, dftT, accT, 100.0 * Double(accT) / Double(max(1, dftT)),
                            Double(accT + cycs) / c,
                            Double(pAcc[0]) / c, Double(pAcc[1]) / c, Double(pAcc[2]) / c, Double(pAcc[3]) / c, Double(pAcc[4]) / c,
                            mtpMs / c, mHdMs / c, mCuMs / c, mtpHitRate, rbMs / c))
                emit(String(format: "[%@] PROFILE/CYC (%.1f ms) | ANE(GDN=%.1f QSA=%.1f Sh=%.1f Head=%.1f) QSA_M=%.1f Argmax=%.1f | mHC(tot=%.1f attn=%.1f post+rtr=%.1f gpu=%.1f) | SSD=%.1f (%.1f MB, %.2f GB/s) | PLE=%.1f | MTP=%.1f RB=%.2f | SLRU=%.1f%%",
                            tag, decMs / c,
                            gdnMs / c, qsaMs / c, shMs / c, hdMs / c, qsaMMs / c, amxMs / c,
                            st.ms_hc / c, st.ms_hc_attn / c, st.ms_hc_post_route / c, st.ms_hc_gpu_exec / c,
                            st.ms_ssd_io / c, Double(st.ssd_bytes_read) / (1e6 * c),
                            st.ms_ssd_io > 0 ? (Double(st.ssd_bytes_read) / 1e9) / (st.ms_ssd_io / 1e3) : 0.0,
                            st.ms_embed_ple / c, mtpMs / c, rbMs / c, hitRate))
            }
            emit("[\(tag)] TOKEN_IDS_HEAD16: \(Array(genToks.prefix(16)))")
            emit("[\(tag)] TEXT:\n\(genText.prefix(400))")
        }
    } catch {
        emit("ERROR in full hybrid engine: \(error)")
    }

    if args.contains("-purge_cache") {
        emit("\n--- [CLEANUP] Purging AIModelCache ---")
        try? AIModelCache.default.deleteAll()
    }
    emit(String(format: "=== ANEMLL-FORGE QWEN4-35B-A3B DONE | final fp=%.1f MB | avail=%.1f MB | thermal=%@ ===",
                hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
}
