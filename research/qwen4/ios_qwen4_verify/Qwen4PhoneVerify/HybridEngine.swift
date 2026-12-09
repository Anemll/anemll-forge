import CoreAI
import Darwin
import Foundation
import IOSurface
import Metal

// MARK: - Standalone Qwen4-35B-A3B Hybrid Engine (1 Unified 40L+LMHead CoreAI ANE .aimodelc + Zero-Copy IOSurface + Metal 4 / ggml-metal SLRU + F_NOCACHE PLE)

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

    init(desc d: NDArrayDescriptor) {
        self.d = d
        let es = hybridDtypeBytes(d.scalarType)
        let shape = d.shape
        let st = d.preferredStrides
        let width = shape.last ?? 1
        let height = max(1, shape.dropLast().reduce(1, *))
        let rowElems = (shape.count >= 2 ? st[shape.count - 2] : width)
        self.rowStrideElems = rowElems
        let rowBytes = rowElems * es
        let alloc = ((max(d.minimumByteCount, rowBytes * height, 16) + 16383) & ~16383)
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

    func zero() {
        surface.lock(options: [], seed: nil)
        memset(surface.baseAddress, 0, surface.allocationSize)
        surface.unlock(options: [], seed: nil)
    }

    func withBaseAddress<R>(_ body: (UnsafeMutableRawPointer) throws -> R) rethrows -> R {
        surface.lock(options: [], seed: nil)
        defer { surface.unlock(options: [], seed: nil) }
        return try body(surface.baseAddress)
    }
}

private func runANE(
    _ fn: InferenceFunction,
    inputs inPairs: [(String, HybridSurf)],
    outputs outPairs: [(String, HybridSurf)]
) async throws {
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
    let fnT1: InferenceFunction
    let fnT4: InferenceFunction
    let fnShT1: InferenceFunction
    let fnShT4: InferenceFunction
    var convState: [HybridSurf] = []
    var recState:  [HybridSurf] = []
    var stateCur:  Int = 0
    var kCache: HybridSurf? = nil
    var vCache: HybridSurf? = nil

    init(index: Int, isQSA: Bool, model: AIModel) throws {
        self.index = index
        self.isQSA = isQSA
        let p = String(format: "L%02d", index)
        self.fnT1   = try model.loadFunction(named: "\(p)_t1")!
        self.fnT4   = try model.loadFunction(named: "\(p)_t4")!
        self.fnShT1 = try model.loadFunction(named: "\(p)_sh_t1")!
        self.fnShT4 = try model.loadFunction(named: "\(p)_sh_t4")!
        if isQSA {
            self.kCache = HybridSurf(desc: descIn(fnT1, "k_cache"))
            self.vCache = HybridSurf(desc: descIn(fnT1, "v_cache"))
        } else {
            self.convState = [
                HybridSurf(desc: descIn(fnT1, "conv_state")),
                HybridSurf(desc: descIn(fnT1, "conv_state")),
            ]
            self.recState = [
                HybridSurf(desc: descIn(fnT1, "rec_state")),
                HybridSurf(desc: descIn(fnT1, "rec_state")),
            ]
        }
    }

    func resetState() {
        stateCur = 0
        for b in convState { b.zero() }
        for b in recState  { b.zero() }
        kCache?.zero()
        vCache?.zero()
    }
}

// MARK: - Reusable Interactive & Benchmark Session

actor Qwen4HybridSession {
    private let eng: OpaquePointer
    private let chunkModels: [AIModel]
    private let headModel: AIModel
    private let layers: [LayerSlot]
    private let fnHeadT1: InferenceFunction
    private let fnHeadT4: InferenceFunction

    // Dec 7 MTP3 (blk.40 QSA + ShExp in chunk_30_39.aimodelc)
    private let fnMtpT1: InferenceFunction
    private let fnMtpShT1: InferenceFunction
    private let mtpKCache: HybridSurf
    private let mtpVCache: HybridSurf

    private let cur1, out1, sh1, cos1, sin1, kNew1, vNew1, idxQ1, idxK1: HybridSurf
    private let cur4, out4, sh4, cos4, sin4, kNew4, vNew4, idxQ4, idxK4: HybridSurf
    private let histMask, headIn1, logits1, headIn4, logits4: HybridSurf

    // Saved T=4 GDN inputs for ultra-fast ANE-only causal rollback (30 * 4 * 2048 * 2B = 480 KB)
    private var savedGdnCur: [[UInt16]]
    private let ctxLimit: Int

    private var pos: Int = 0
    var msAneGdn: Double = 0
    var msAneQsa: Double = 0
    var msAneSh: Double = 0
    var msAneHead: Double = 0
    var msArgmax: Double = 0
    var msMtpTotal: Double = 0
    var msMtpHead: Double = 0
    var msMtpCatchup: Double = 0
    var msRollback: Double = 0
    var mtpCycles: Int = 0
    var mtpAcceptedTotal: Int = 0
    var mtpDraftedTotal: Int = 0
    var mtpPosAcc: [Int] = [0, 0, 0]

    private static func loadBundlesAndVerify(
        aneDir: URL,
        onProgress: @escaping @Sendable (String) -> Void
    ) async throws -> ([AIModel], AIModel, [LayerSlot], InferenceFunction, InferenceFunction, InferenceFunction, InferenceFunction) {
        let t0 = CFAbsoluteTimeGetCurrent()
        let aneOpts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let names = ["chunk_00_09.aimodelc", "chunk_10_19.aimodelc", "chunk_20_29.aimodelc", "chunk_30_39.aimodelc", "lm_head_int8.aimodelc"]
        var loaded = [AIModel?](repeating: nil, count: names.count)
        try await withThrowingTaskGroup(of: (Int, AIModel, URL).self) { group in
            for (i, n) in names.enumerated() {
                let u = aneDir.appendingPathComponent(n)
                group.addTask {
                    let m = try await AIModel(contentsOf: u, options: aneOpts)
                    return (i, m, u)
                }
            }
            var done = 0
            for try await (i, m, u) in group {
                loaded[i] = m
                done += 1
                await CoreAICacheLedger.shared.record(
                    bundleName: names[i],
                    modelURL: u,
                    bookmarkData: m.bookmarkData,
                    deviceArch: AIModel.deviceArchitectureName
                )
                onProgress(String(format: "Loaded %d/5 ANE bundles (%.1fs) | fp=%.1f MB",
                                  done, CFAbsoluteTimeGetCurrent() - t0, hybridPhysFootprintMBPublic()))
            }
        }
        let chunks = (0..<4).map { loaded[$0]! }
        let hm = loaded[4]!
        var ls: [LayerSlot] = []
        ls.reserveCapacity(40)
        for il in 0..<40 {
            ls.append(try LayerSlot(index: il, isQSA: (il % 4 == 3), model: chunks[il / 10]))
        }
        let h1 = try hm.loadFunction(named: "t1")!
        let h4 = try hm.loadFunction(named: "t4")!
        let m1 = try chunks[3].loadFunction(named: "L40_t1")!
        let ms1 = try chunks[3].loadFunction(named: "L40_sh_t1")!
        return (chunks, hm, ls, h1, h4, m1, ms1)
    }

    init(moeCacheMiB: Int = 1800, onProgress: @escaping @Sendable (String) -> Void) async throws {
        let fm = FileManager.default
        let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first!
        let aneDir = docs.appendingPathComponent("ane_h19p_chunks4")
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

        onProgress("Loading 4x10L ANE chunks + LM Head in parallel...")
        let t0 = CFAbsoluteTimeGetCurrent()
        let chunks: [AIModel]
        let hm: AIModel
        let ls: [LayerSlot]
        let h1, h4, m1, ms1: InferenceFunction
        do {
            (chunks, hm, ls, h1, h4, m1, ms1) = try await Self.loadBundlesAndVerify(aneDir: aneDir, onProgress: onProgress)
        } catch {
            // Self-heal stale CoreAI cache (e.g. after iOS update)
            onProgress("Rebuilding CoreAI ANE cache after OS/app change (~45s once)...")
            _ = await CoreAICacheLedger.shared.purgeAllLoggedAndDefault()
            (chunks, hm, ls, h1, h4, m1, ms1) = try await Self.loadBundlesAndVerify(aneDir: aneDir, onProgress: onProgress)
        }

        self.chunkModels = chunks
        self.headModel = hm
        self.layers = ls
        self.fnHeadT1 = h1
        self.fnHeadT4 = h4
        self.fnMtpT1 = m1
        self.fnMtpShT1 = ms1

        onProgress("Initializing Standalone Metal 4 SLRU (\(moeCacheMiB) MiB, zero llama.cpp)...")
        guard let e = q4h_init(ggufPath, plePath, smallBin, smallMan, Int32(moeCacheMiB)) else {
            throw NSError(domain: "Qwen4Hybrid", code: 1, userInfo: [NSLocalizedDescriptionKey: "q4h_init failed"])
        }
        self.eng = e
        self.mtpKCache = HybridSurf(desc: descIn(fnMtpT1, "k_cache"))
        self.mtpVCache = HybridSurf(desc: descIn(fnMtpT1, "v_cache"))
        self.ctxLimit  = self.mtpKCache.d.shape.last ?? 2048

        self.savedGdnCur = Array(repeating: [UInt16](repeating: 0, count: 4 * 2048), count: 30)

        let gdn0 = ls[0], qsa3 = ls[3]
        self.cur1   = HybridSurf(desc: descIn(gdn0.fnT1, "cur"))
        self.out1   = HybridSurf(desc: descOut(gdn0.fnT1, "gdn_out"))
        self.sh1    = HybridSurf(desc: descOut(gdn0.fnShT1, "sh_out"))
        self.cos1   = HybridSurf(desc: descIn(qsa3.fnT1, "cos"))
        self.sin1   = HybridSurf(desc: descIn(qsa3.fnT1, "sin"))
        self.kNew1  = HybridSurf(desc: descOut(qsa3.fnT1, "k_new"))
        self.vNew1  = HybridSurf(desc: descOut(qsa3.fnT1, "v_new"))
        self.idxQ1  = HybridSurf(desc: descOut(qsa3.fnT1, "idx_q"))
        self.idxK1  = HybridSurf(desc: descOut(qsa3.fnT1, "idx_k"))

        self.cur4   = HybridSurf(desc: descIn(gdn0.fnT4, "cur"))
        self.out4   = HybridSurf(desc: descOut(gdn0.fnT4, "gdn_out"))
        self.sh4    = HybridSurf(desc: descOut(gdn0.fnShT4, "sh_out"))
        self.cos4   = HybridSurf(desc: descIn(qsa3.fnT4, "cos"))
        self.sin4   = HybridSurf(desc: descIn(qsa3.fnT4, "sin"))
        self.kNew4  = HybridSurf(desc: descOut(qsa3.fnT4, "k_new"))
        self.vNew4  = HybridSurf(desc: descOut(qsa3.fnT4, "v_new"))
        self.idxQ4  = HybridSurf(desc: descOut(qsa3.fnT4, "idx_q"))
        self.idxK4  = HybridSurf(desc: descOut(qsa3.fnT4, "idx_k"))

        self.histMask = HybridSurf(desc: descIn(qsa3.fnT1, "hist_mask"))
        self.headIn1  = HybridSurf(desc: descIn(fnHeadT1, "h"))
        self.logits1  = HybridSurf(desc: descOut(fnHeadT1, "logits"))
        self.headIn4  = HybridSurf(desc: descIn(fnHeadT4, "h"))
        self.logits4  = HybridSurf(desc: descOut(fnHeadT4, "logits"))

        onProgress(String(format: "Loaded 40L+MTP ANE + LM Head in %.2fs | fp=%.1f MB",
                          CFAbsoluteTimeGetCurrent() - t0, hybridPhysFootprintMBPublic()))
    }

    deinit {
        q4h_free(eng)
    }

    func resetConversation() {
        pos = 0
        q4h_reset(eng)
        for L in layers { L.resetState() }
        mtpKCache.zero()
        mtpVCache.zero()
        resetTimersAndStats()
    }

    func resetTimersAndStats() {
        q4h_reset_stats(eng)
        msAneGdn = 0; msAneQsa = 0; msAneSh = 0; msAneHead = 0; msArgmax = 0
        msMtpTotal = 0; msMtpHead = 0; msMtpCatchup = 0; msRollback = 0
        mtpCycles = 0; mtpAcceptedTotal = 0; mtpDraftedTotal = 0; mtpPosAcc = [0, 0, 0]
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
        var buf = [Int32](repeating: 0, count: 4096)
        let n = Int(q4h_tokenize(eng, text, &buf, 4096))
        return Array(buf.prefix(max(0, n)))
    }

    func detokenize(_ tok: Int32) -> String {
        var piece = [CChar](repeating: 0, count: 64)
        _ = q4h_detokenize_token(eng, tok, &piece, 64)
        return String(cString: piece)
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

    private func setHistMask(validPos: Int) {
        let cap = ctxLimit
        histMask.withBaseAddress { ptr in
            let p = ptr.bindMemory(to: UInt16.self, capacity: cap)
            let zero = Float16(0.0).bitPattern
            let neg  = Float16(-10000.0).bitPattern
            let n = min(validPos, cap)
            for i in 0..<n { p[i] = zero }
            for i in n..<cap { p[i] = neg }
        }
    }

    private func scatterKVSurfaces(kc: HybridSurf, vc: HybridSurf, pos: Int, T: Int, kNew: HybridSurf, vNew: HybridSurf) {
        let kStrideNew = kNew.rowStrideElems
        let kStrideC   = kc.rowStrideElems
        let vStrideNew = vNew.rowStrideElems
        let vStrideC   = vc.rowStrideElems
        let cap        = ctxLimit
        kNew.withBaseAddress { srcP in
            kc.withBaseAddress { dstP in
                let src = srcP.bindMemory(to: UInt16.self, capacity: 2 * 256 * kStrideNew)
                let dst = dstP.bindMemory(to: UInt16.self, capacity: 2 * 256 * kStrideC)
                for h in 0..<2 {
                    for d in 0..<256 {
                        let sOff = (h * 256 + d) * kStrideNew
                        let dOff = (h * 256 + d) * kStrideC + pos
                        for t in 0..<T where pos + t < cap { dst[dOff + t] = src[sOff + t] }
                    }
                }
            }
        }
        vNew.withBaseAddress { srcP in
            vc.withBaseAddress { dstP in
                let src = srcP.bindMemory(to: UInt16.self, capacity: 2 * T * vStrideNew)
                let dst = dstP.bindMemory(to: UInt16.self, capacity: 2 * cap * vStrideC)
                for h in 0..<2 {
                    for t in 0..<T where pos + t < cap {
                        let sOff = (h * T + t) * vStrideNew
                        let dOff = (h * cap + pos + t) * vStrideC
                        memcpy(dst.advanced(by: dOff), src.advanced(by: sOff), 256 * 2)
                    }
                }
            }
        }
    }

    private func scatterKV(layer: LayerSlot, pos: Int, T: Int, kNew: HybridSurf, vNew: HybridSurf) {
        guard let kc = layer.kCache, let vc = layer.vCache else { return }
        scatterKVSurfaces(kc: kc, vc: vc, pos: pos, T: T, kNew: kNew, vNew: vNew)
    }

    // Run a single Dec 7 MTP (blk.40) step at position mtpPos.
    // hSrc: 0 = pending_h, 1 = saved_trunk_h[trunkIdx], 2 = saved_mtp_h.
    private func runMtpStep(tok: Int32, mtpPos: Int, hSrc: Int32, trunkIdx: Int32, computeLogits: Bool) async throws -> Int32 {
        let t0 = CFAbsoluteTimeGetCurrent()
        q4h_mtp_prep_input(eng, tok, hSrc, trunkIdx)
        cos1.withBaseAddress { cp in
            sin1.withBaseAddress { sp in
                q4h_fill_rope_fp16(Int32(mtpPos), 1, cp, sp)
            }
        }
        setHistMask(validPos: mtpPos)

        cur1.withBaseAddress { cp in
            q4h_hc_mix_to_ane(eng, 40, false, 1, Int32(cur1.rowStrideElems), cp)
        }
        try await runANE(
            fnMtpT1,
            inputs: [
                ("cur", cur1), ("cos", cos1), ("sin", sin1),
                ("hist_mask", histMask), ("k_cache", mtpKCache), ("v_cache", mtpVCache),
            ],
            outputs: [
                ("attn_out", out1), ("k_new", kNew1), ("v_new", vNew1),
                ("idx_q", idxQ1), ("idx_k", idxK1),
            ]
        )
        scatterKVSurfaces(kc: mtpKCache, vc: mtpVCache, pos: mtpPos, T: 1, kNew: kNew1, vNew: vNew1)

        out1.withBaseAddress { op in
            cur1.withBaseAddress { cp in
                q4h_post_attn_and_route(eng, 40, 1,
                                        Int32(out1.rowStrideElems), op,
                                        Int32(cur1.rowStrideElems), cp)
            }
        }

        let ePtr = eng
        let moeTask = Task.detached(priority: .userInitiated) {
            q4h_moe_fetch_and_run_metal(ePtr, 40, 1)
        }
        try await runANE(fnMtpShT1, inputs: [("h", cur1)], outputs: [("sh_out", sh1)])
        await moeTask.value

        sh1.withBaseAddress { sp in
            q4h_moe_finish_and_combine(eng, 40, 1, Int32(sh1.rowStrideElems), sp)
        }
        q4h_mtp_save_h(eng)

        var draftTok: Int32 = -1
        if computeLogits {
            let th0 = CFAbsoluteTimeGetCurrent()
            headIn1.withBaseAddress { hp in
                q4h_mtp_head_mix_to_ane(eng, Int32(headIn1.rowStrideElems), hp)
            }
            try await runANE(fnHeadT1, inputs: [("h", headIn1)], outputs: [("logits", logits1)])
            draftTok = logits1.withBaseAddress { lp -> Int32 in
                let p = lp.bindMemory(to: UInt16.self, capacity: 248320)
                var bestIdx = 0
                var bestVal = -Float.infinity
                for i in 0..<248320 {
                    let v = Float(Float16(bitPattern: p[i]))
                    if v > bestVal { bestVal = v; bestIdx = i }
                }
                return Int32(bestIdx)
            }
            msMtpHead += (CFAbsoluteTimeGetCurrent() - th0) * 1e3
        } else {
            msMtpCatchup += (CFAbsoluteTimeGetCurrent() - t0) * 1e3
        }
        msMtpTotal += (CFAbsoluteTimeGetCurrent() - t0) * 1e3
        return draftTok
    }

    // Ultra-fast ANE-only GDN causal rollback when nKeep < 4 (zero Metal/MoE/SSD/QSA recomputation!).
    private func rollbackGdnToPrefix(nKeep: Int) async throws {
        let t0 = CFAbsoluteTimeGetCurrent()
        let curStride = cur1.rowStrideElems
        var gdnIdx = 0
        for il in 0..<40 {
            let L = layers[il]
            if L.isQSA { continue }
            // Flip back to the untouched pre-T4 state buffer!
            L.stateCur ^= 1
            let saved = savedGdnCur[gdnIdx]
            for t in 0..<nKeep {
                cur1.withBaseAddress { cp in
                    let dst = cp.bindMemory(to: UInt16.self, capacity: 2048 * curStride)
                    let base = t * 2048
                    for d in 0..<2048 { dst[d * curStride] = saved[base + d] }
                }
                let sIn = L.stateCur
                let sOut = sIn ^ 1
                try await runANE(
                    L.fnT1,
                    inputs: [("cur", cur1), ("conv_state", L.convState[sIn]), ("rec_state", L.recState[sIn])],
                    outputs: [("gdn_out", out1), ("new_conv_state", L.convState[sOut]), ("new_rec_state", L.recState[sOut])]
                )
                L.stateCur = sOut
            }
            gdnIdx += 1
        }
        msRollback += (CFAbsoluteTimeGetCurrent() - t0) * 1e3
    }

    // Core trunk 40L forward for T=1 or T=4. Returns argmax token(s): 1 token if allLogits=false, 4 tokens if allLogits=true.
    private func forwardTrunk(tokens: [Int32], computeLogits: Bool, allLogits: Bool, saveForMtp: Bool, saveGdnInputs: Bool) async throws -> [Int32] {
        let T = tokens.count
        let curB  = (T == 1) ? cur1  : cur4
        let outB  = (T == 1) ? out1  : out4
        let shB   = (T == 1) ? sh1   : sh4
        let cosB  = (T == 1) ? cos1  : cos4
        let sinB  = (T == 1) ? sin1  : sin4
        let kNewB = (T == 1) ? kNew1 : kNew4
        let vNewB = (T == 1) ? vNew1 : vNew4
        let idxQB = (T == 1) ? idxQ1 : idxQ4
        let idxKB = (T == 1) ? idxK1 : idxK4

        if saveGdnInputs { q4h_snapshot_seq(eng) }

        tokens.withUnsafeBufferPointer { tp in
            q4h_embed_and_ple_gather(eng, tp.baseAddress!, Int32(T))
        }
        cosB.withBaseAddress { cp in
            sinB.withBaseAddress { sp in
                q4h_fill_rope_fp16(Int32(pos), Int32(T), cp, sp)
            }
        }
        setHistMask(validPos: pos)

        var gdnIdx = 0
        for il in 0..<40 {
            let L = layers[il]
            // L00 and L01 run standalone hc_mix (L01 needs PLE applied to res_hc first!).
            // L02..L39 had their hc_mix FUSED into the previous layer's GPU moe_combine CB (38 fewer CPU<->GPU syncs/cyc!).
            if il == 0 || il == 1 {
                if il == 1 { q4h_apply_ple_blk1(eng, Int32(T)) }
                curB.withBaseAddress { cp in
                    q4h_hc_mix_to_ane(eng, Int32(il), false, Int32(T), Int32(curB.rowStrideElems), cp)
                }
            }
            if saveGdnInputs && !L.isQSA && T == 4 {
                curB.withBaseAddress { cp in
                    let src = cp.bindMemory(to: UInt16.self, capacity: 2048 * curB.rowStrideElems)
                    let st = curB.rowStrideElems
                    savedGdnCur[gdnIdx].withUnsafeMutableBufferPointer { dst in
                        for t in 0..<4 {
                            let base = t * 2048
                            for d in 0..<2048 { dst[base + d] = src[d * st + t] }
                        }
                    }
                }
            }

            let tAne0 = CFAbsoluteTimeGetCurrent()
            let fn = (T == 1) ? L.fnT1 : L.fnT4
            if L.isQSA {
                try await runANE(
                    fn,
                    inputs: [
                        ("cur", curB), ("cos", cosB), ("sin", sinB),
                        ("hist_mask", histMask), ("k_cache", L.kCache!), ("v_cache", L.vCache!),
                    ],
                    outputs: [
                        ("attn_out", outB), ("k_new", kNewB), ("v_new", vNewB),
                        ("idx_q", idxQB), ("idx_k", idxKB),
                    ]
                )
                scatterKV(layer: L, pos: pos, T: T, kNew: kNewB, vNew: vNewB)
                msAneQsa += (CFAbsoluteTimeGetCurrent() - tAne0) * 1e3
            } else {
                let sIn = L.stateCur
                let sOut = sIn ^ 1
                try await runANE(
                    fn,
                    inputs: [
                        ("cur", curB), ("conv_state", L.convState[sIn]), ("rec_state", L.recState[sIn]),
                    ],
                    outputs: [
                        ("gdn_out", outB), ("new_conv_state", L.convState[sOut]), ("new_rec_state", L.recState[sOut]),
                    ]
                )
                L.stateCur = sOut
                gdnIdx += 1
                msAneGdn += (CFAbsoluteTimeGetCurrent() - tAne0) * 1e3
            }

            // FUSED 1-CB post-attention: hc_combine(attn_out) + ffn hc_mix -> curB + Router top-8!
            outB.withBaseAddress { op in
                curB.withBaseAddress { cp in
                    q4h_post_attn_and_route(eng, Int32(il), Int32(T),
                                            Int32(outB.rowStrideElems), op,
                                            Int32(curB.rowStrideElems), cp)
                }
            }

            // TRUE FULL OVERLAP: Run ANE Shared Expert CONCURRENTLY with BOTH SSD miss pread AND Metal 4 Routed-MoE!
            let ePtr = eng
            let fnSh = (T == 1) ? L.fnShT1 : L.fnShT4
            let moeTask = Task.detached(priority: .userInitiated) {
                q4h_moe_fetch_and_run_metal(ePtr, Int32(il), Int32(T))
            }
            let tSh0 = CFAbsoluteTimeGetCurrent()
            try await runANE(fnSh, inputs: [("h", curB)], outputs: [("sh_out", shB)])
            msAneSh += (CFAbsoluteTimeGetCurrent() - tSh0) * 1e3
            await moeTask.value

            if il >= 1 && il < 39 {
                // FUSED 1-CB GPU combine(il) + hc_mix_to_ane(il+1): ZERO CPU wait between MoE and next layer's hc_mix!
                shB.withBaseAddress { sp in
                    curB.withBaseAddress { cp in
                        q4h_moe_combine_and_next_hc(
                            eng, Int32(il), Int32(T),
                            Int32(shB.rowStrideElems), sp,
                            Int32(il + 1), Int32(curB.rowStrideElems), cp
                        )
                    }
                }
            } else {
                shB.withBaseAddress { sp in
                    q4h_moe_finish_and_combine(eng, Int32(il), Int32(T), Int32(shB.rowStrideElems), sp)
                }
            }
        }

        if saveForMtp { q4h_save_trunk_h(eng, Int32(T)) }
        pos += T
        if !computeLogits { return [] }

        if allLogits && T == 4 {
            headIn4.withBaseAddress { hp in
                q4h_head_mix_to_ane(eng, 4, false, Int32(headIn4.rowStrideElems), hp)
            }
            let tH0 = CFAbsoluteTimeGetCurrent()
            try await runANE(fnHeadT4, inputs: [("h", headIn4)], outputs: [("logits", logits4)])
            msAneHead += (CFAbsoluteTimeGetCurrent() - tH0) * 1e3

            let rowStride = logits4.rowStrideElems
            let ta0 = CFAbsoluteTimeGetCurrent()
            let res4 = logits4.withBaseAddress { lp -> [Int32] in
                let p = lp.bindMemory(to: UInt16.self, capacity: 4 * rowStride)
                var res = [Int32](repeating: 0, count: 4)
                for t in 0..<4 {
                    let row = p.advanced(by: t * rowStride)
                    var bestIdx = 0
                    var bestVal = -Float.infinity
                    for i in 0..<248320 {
                        let v = Float(Float16(bitPattern: row[i]))
                        if v > bestVal { bestVal = v; bestIdx = i }
                    }
                    res[t] = Int32(bestIdx)
                }
                return res
            }
            msArgmax += (CFAbsoluteTimeGetCurrent() - ta0) * 1e3
            return res4
        } else {
            headIn1.withBaseAddress { hp in
                q4h_head_mix_to_ane(eng, Int32(T), true, Int32(headIn1.rowStrideElems), hp)
            }
            let tH0 = CFAbsoluteTimeGetCurrent()
            try await runANE(fnHeadT1, inputs: [("h", headIn1)], outputs: [("logits", logits1)])
            msAneHead += (CFAbsoluteTimeGetCurrent() - tH0) * 1e3

            let tok = logits1.withBaseAddress { lp -> Int32 in
                let p = lp.bindMemory(to: UInt16.self, capacity: 248320)
                var bestIdx = 0
                var bestVal = -Float.infinity
                for i in 0..<248320 {
                    let v = Float(Float16(bitPattern: p[i]))
                    if v > bestVal { bestVal = v; bestIdx = i }
                }
                return Int32(bestIdx)
            }
            return [tok]
        }
    }

    // Prefill prompt tokens (and populate blk.40 MTP KV cache + pending_h when enableMtp=true).
    func prefillTokens(
        _ ptoks: [Int32],
        enableMtp: Bool,
        shouldStop: (@Sendable () async -> Bool)? = nil,
        onProgress: (@Sendable (Int, Int, Double) -> Void)? = nil
    ) async throws -> Int32 {
        let tStart = CFAbsoluteTimeGetCurrent()
        var idx = 0
        var nextTok: Int32 = -1
        while idx < ptoks.count {
            if let stop = shouldStop, await stop() { return -1 }
            let step = (ptoks.count - idx >= 4) ? 4 : 1
            let chunk = Array(ptoks[idx..<(idx + step)])
            let startPos = pos
            let preds = try await forwardTrunk(
                tokens: chunk,
                computeLogits: (idx + step == ptoks.count),
                allLogits: false,
                saveForMtp: enableMtp,
                saveGdnInputs: false
            )
            if let p = preds.first { nextTok = p }
            if enableMtp {
                for k in 0..<step {
                    let hSrc: Int32 = (k == 0) ? 0 : 1
                    _ = try await runMtpStep(tok: chunk[k], mtpPos: startPos + k, hSrc: hSrc, trunkIdx: Int32(k - 1), computeLogits: false)
                }
                q4h_set_pending_h_from_trunk(eng, Int32(step - 1))
            }
            idx += step
            if let onProgress, (idx % 16 == 0 || idx == ptoks.count) {
                let dt = max(CFAbsoluteTimeGetCurrent() - tStart, 1e-6)
                onProgress(idx, ptoks.count, Double(idx) / dt)
            }
        }
        return nextTok
    }

    // One Dec 7 MTP3 decode cycle: drafts 3 tokens on blk.40 ANE+Metal, verifies T=4 on 40L ANE+Metal,
    // rolls back GDN+PLE if nAcc < 3, catches up blk.40 KV, and returns newly emitted tokens (1..4 tokens)!
    func decodeCycleMtp3(lastTok: Int32) async throws -> [Int32] {
        // Fallback to T=1 if approaching QSA CTX ceiling
        if pos + 4 > ctxLimit {
            if pos >= ctxLimit { return [] }
            let r = try await forwardTrunk(tokens: [lastTok], computeLogits: true, allLogits: false, saveForMtp: false, saveGdnInputs: false)
            return r
        }

        let pos0 = pos
        // 1. Draft 3 tokens via Dec 7 blk.40 MTP (exact speculative.cpp pairing!)
        let d0 = try await runMtpStep(tok: lastTok, mtpPos: pos0,     hSrc: 0, trunkIdx: 0, computeLogits: true)
        let d1 = try await runMtpStep(tok: d0,      mtpPos: pos0 + 1, hSrc: 2, trunkIdx: 0, computeLogits: true)
        let d2 = try await runMtpStep(tok: d1,      mtpPos: pos0 + 2, hSrc: 2, trunkIdx: 0, computeLogits: true)
        let drafts = [d0, d1, d2]

        // 2. Verify [lastTok, d0, d1, d2] in ONE T=4 40L trunk + lm_head_t4 pass!
        let verifyBatch = [lastTok, d0, d1, d2]
        let tgtPreds = try await forwardTrunk(
            tokens: verifyBatch,
            computeLogits: true,
            allLogits: true,
            saveForMtp: true,
            saveGdnInputs: true
        )

        var nAcc = 0
        while nAcc < 3 && drafts[nAcc] == tgtPreds[nAcc] {
            mtpPosAcc[nAcc] += 1
            nAcc += 1
        }
        mtpCycles += 1
        mtpDraftedTotal += 3
        mtpAcceptedTotal += nAcc

        let nKeep = nAcc + 1
        if nKeep < 4 {
            // Exact causal rollback of token_history, blk.1 PLE conv1d, and 30L ANE GDN states!
            pos = pos0 + nKeep
            q4h_commit_prefix_seq(eng, Int32(nKeep))
            try await rollbackGdnToPrefix(nKeep: nKeep)
        }

        // 3. Catch up blk.40 KV cache for accepted drafts (slot pos0 was ALREADY computed exact in Draft step 0!)
        if nAcc > 0 {
            for j in 1...nAcc {
                _ = try await runMtpStep(tok: drafts[j - 1], mtpPos: pos0 + j, hSrc: 1, trunkIdx: Int32(j - 1), computeLogits: false)
            }
        }
        // Set pending_h = saved_trunk_h[nAcc] for the next cycle (exact speculative.cpp line 2421!)
        q4h_set_pending_h_from_trunk(eng, Int32(nAcc))

        var emitted: [Int32] = []
        emitted.reserveCapacity(nAcc + 1)
        for j in 0..<nAcc { emitted.append(drafts[j]) }
        emitted.append(tgtPreds[nAcc]) // bonus / corrected target token!
        return emitted
    }

    func forwardBatch(tokens: [Int32], computeLogits: Bool) async throws -> Int32 {
        let r = try await forwardTrunk(tokens: tokens, computeLogits: computeLogits, allLogits: false, saveForMtp: false, saveGdnInputs: false)
        return r.first ?? -1
    }

    func generateTurn(
        promptText: String,
        maxNewTokens: Int,
        enableMtp: Bool = true,
        shouldStop: @escaping @Sendable () async -> Bool,
        onPrefillProgress: (@Sendable (Int, Int, Double) -> Void)? = nil,
        onPrefillDone: @escaping @Sendable (Double, Double, Int) -> Void,
        onToken: @escaping @Sendable (String, Double, Double, Double) -> Void
    ) async throws -> String {
        let ptoks = tokenize(promptText)
        let nPtoks = ptoks.count
        guard nPtoks > 0 else { return "Empty prompt" }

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
        onPrefillDone(preTps, preMs, nPtoks)

        resetTimersAndStats()
        let tDec0 = CFAbsoluteTimeGetCurrent()
        var genCount = 0
        if !q4h_is_eog(eng, nextTok) {
            genCount = 1
            onToken(detokenize(nextTok), 0.0, 0.0, 1.0)
        }
        var hitEog = q4h_is_eog(eng, nextTok)
        while genCount < maxNewTokens && !hitEog && pos < ctxLimit {
            if await shouldStop() { break }
            let newToks: [Int32]
            if enableMtp {
                newToks = try await decodeCycleMtp3(lastTok: nextTok)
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
                onToken(piece, Double(max(1, genCount - 1)) / elSec, hitPct, tokPerCyc)
            }
        }
        let decSec = max(CFAbsoluteTimeGetCurrent() - tDec0, 1e-6)
        let nDec = max(1, genCount - 1)
        let st = getStats()
        let hitPct = (st.slru_hits + st.slru_misses > 0)
            ? 100.0 * Double(st.slru_hits) / Double(st.slru_hits + st.slru_misses) : 0.0
        let tokPerCyc = mtpCycles > 0 ? Double(mtpAcceptedTotal + mtpCycles) / Double(mtpCycles) : 1.0
        return String(format: "Prefill %d tok @ %.1f t/s | Decode %d tok @ %.2f t/s (MTP %.2f t/c) | SLRU=%.0f%% | RAM=%.2f GB",
                      nPtoks, preTps, genCount, Double(nDec) / decSec, tokPerCyc, hitPct, hybridPhysFootprintMBPublic() / 1000.0)
    }
}

// MARK: - CLI Benchmark Entrypoint (-hybrid_full)

func runFullHybridQwen4Engine(_ emit: @escaping @Sendable (String) -> Void) async {
    let args = ProcessInfo.processInfo.arguments
    func argInt(_ flag: String, _ def: Int) -> Int {
        if let i = args.firstIndex(of: flag), i + 1 < args.count, let v = Int(args[i + 1]) { return v }
        return def
    }
    let moeCacheMiB = argInt("-moe_cache_mib", 2700)
    let nGen        = argInt("-n_gen", 128)
    let nRuns       = argInt("-runs", 2)
    let mtpK        = argInt("-mtp", 3)
    let enableMtp   = (mtpK > 0)

    emit("=== Starting ANEMLL-FORGE Qwen4-35B-A3B Hybrid Engine (40L+MTP CoreAI ANE + Metal 4 / ggml-metal SLRU + F_NOCACHE PLE) ===")
    emit(String(format: "OS: %@ | deviceArch=%@ | start fp=%.1f MB | avail=%.1f MB | thermal=%@ | moe_cache=%d MiB mtp=%d n_gen=%d runs=%d",
                ProcessInfo.processInfo.operatingSystemVersionString, AIModel.deviceArchitectureName,
                hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic(), moeCacheMiB, mtpK, nGen, nRuns))

    do {
        let sess = try await Qwen4HybridSession(moeCacheMiB: moeCacheMiB) { msg in emit("  \(msg)") }
        let promptStr = String(cString: q4h_get_code_prompt()!)
        let ptoks = await sess.tokenize(promptStr)
        emit(String(format: "PROMPT_TOKENS: count=%d (first4=%d,%d,%d,%d last4=%d,%d,%d,%d)",
                    ptoks.count, ptoks[0], ptoks[1], ptoks[2], ptoks[3],
                    ptoks[ptoks.count - 4], ptoks[ptoks.count - 3], ptoks[ptoks.count - 2], ptoks[ptoks.count - 1]))

        for run in 0..<nRuns {
            let tag = (run == 0) ? "RUN1_COLD" : "RUN\(run + 1)_WARM"
            await sess.resetConversation()

            let tPre0 = CFAbsoluteTimeGetCurrent()
            var nextTok = try await sess.prefillTokens(ptoks, enableMtp: enableMtp)
            let preMs = (CFAbsoluteTimeGetCurrent() - tPre0) * 1e3
            let top5 = await sess.top5Logits()
            let top5Str = top5.map { String(format: "%d(%.4f,'%@')", $0.0, $0.1, $0.2) }.joined(separator: " ")
            emit(String(format: "[%@] prefill: %d tok in %.1f ms (%.2f t/s) | fp=%.1f MB | avail=%.1f MB | thermal=%@",
                        tag, ptoks.count, preMs, Double(ptoks.count) / (preMs / 1000.0),
                        hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
            emit("[\(tag)] prefill_top5: \(top5Str)")

            await sess.resetTimersAndStats()
            var genToks: [Int32] = [nextTok]
            var genText = await sess.detokenize(nextTok)
            let tDec0 = CFAbsoluteTimeGetCurrent()
            var cycTimes: [Double] = []
            // 256-token window tracking for 1024-tok cache trajectory analysis
            var nextWinMark = 256
            var winStartTok = 1
            var winStartTime = tDec0
            var winStartSt = await sess.getStats()
            var winStartCycs = 0
            while genToks.count < nGen {
                let ts = CFAbsoluteTimeGetCurrent()
                if enableMtp {
                    let batch = try await sess.decodeCycleMtp3(lastTok: nextTok)
                    cycTimes.append((CFAbsoluteTimeGetCurrent() - ts) * 1e3)
                    for tok in batch {
                        genToks.append(tok)
                        genText += await sess.detokenize(tok)
                        nextTok = tok
                        if genToks.count >= nGen { break }
                    }
                } else {
                    nextTok = try await sess.forwardBatch(tokens: [nextTok], computeLogits: true)
                    cycTimes.append((CFAbsoluteTimeGetCurrent() - ts) * 1e3)
                    genToks.append(nextTok)
                    genText += await sess.detokenize(nextTok)
                }
                if nGen >= 256 && (genToks.count >= nextWinMark || genToks.count >= nGen) {
                    let now = CFAbsoluteTimeGetCurrent()
                    let curSt = await sess.getStats()
                    let curCycs = await sess.mtpCycles
                    let wToks = max(1, genToks.count - winStartTok)
                    let wSec = max(1e-6, now - winStartTime)
                    let dh = curSt.slru_hits &- winStartSt.slru_hits
                    let dm = curSt.slru_misses &- winStartSt.slru_misses
                    let wHit = (dh + dm > 0) ? 100.0 * Double(dh) / Double(dh + dm) : 0.0
                    let dSsdMs = curSt.ms_ssd_io - winStartSt.ms_ssd_io
                    let dSsdMB = Double(curSt.ssd_bytes_read &- winStartSt.ssd_bytes_read) / 1e6
                    let dCycs = max(1, curCycs - winStartCycs)
                    let wTpc = Double(wToks) / Double(dCycs)
                    emit(String(format: "[%@] [WIN %4d-%4d] %.2f tok/s (%.2f t/c) | SLRU=%.1f%% | SSD=%.1f ms/cyc (%.1f MB/cyc) | fp=%.0f MB avail=%.0f MB | thermal=%@",
                                tag, winStartTok, genToks.count, Double(wToks) / wSec, wTpc, wHit,
                                dSsdMs / Double(dCycs), dSsdMB / Double(dCycs),
                                hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
                    winStartTok = genToks.count
                    winStartTime = now
                    winStartSt = curSt
                    winStartCycs = curCycs
                    nextWinMark += 256
                }
            }
            let decMs = (CFAbsoluteTimeGetCurrent() - tDec0) * 1e3
            cycTimes.sort()
            let medCyc = cycTimes.isEmpty ? 0.0 : cycTimes[cycTimes.count / 2]
            let nDecToks = max(1, genToks.count - 1)
            let st = await sess.getStats()
            let gdnMs = await sess.msAneGdn
            let qsaMs = await sess.msAneQsa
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

            let modeLabel = enableMtp ? "Dec7 MTP3 T=4" : "T=1 no-MTP"
            emit(String(format: "[%@] DECODE (%@): %d tok in %.1f ms -> %.2f tok/s (med_cyc=%.1f ms) | fp=%.1f MB | avail=%.1f MB | thermal=%@",
                        tag, modeLabel, nDecToks, decMs, Double(nDecToks) / (decMs / 1000.0), medCyc,
                        hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
            if enableMtp && cycs > 0 {
                let c = Double(cycs)
                emit(String(format: "[%@] MTP3 STATS | cycles=%d drafted=%d accepted=%d (%.1f%%) | committed=%.2f tok/cyc | pos_acc=(%.3f, %.3f, %.3f) | mtp=%.1f ms/cyc (head=%.1f catchup=%.1f mtp_hit=%.1f%%) rb=%.1f ms/cyc",
                            tag, cycs, dftT, accT, 100.0 * Double(accT) / Double(max(1, dftT)),
                            Double(accT + cycs) / c,
                            Double(pAcc[0]) / c, Double(pAcc[1]) / c, Double(pAcc[2]) / c,
                            mtpMs / c, mHdMs / c, mCuMs / c, mtpHitRate, rbMs / c))
                emit(String(format: "[%@] PROFILE/CYC (%.1f ms) | ANE(GDN=%.1f QSA=%.1f Sh=%.1f Head=%.1f Argmax=%.1f) | mHC(tot=%.1f attn=%.1f post+rtr=%.1f gpu_exec=%.1f) | MoE(alloc=%.1f comp=%.1f readback=%.1f) | SSD=%.1f (%.1f MB, %.2f GB/s, lru=%.1f) | PLE(io=%.1f cpu=%.1f) | MTP=%.1f RB=%.1f",
                            tag, decMs / c,
                            gdnMs / c, qsaMs / c, shMs / c, hdMs / c, amxMs / c,
                            st.ms_hc / c, st.ms_hc_attn / c, st.ms_hc_post_route / c, st.ms_hc_gpu_exec / c,
                            st.ms_moe_alloc / c, st.ms_moe_compute / c, st.ms_moe_readback / c,
                            st.ms_ssd_io / c, Double(st.ssd_bytes_read) / (1e6 * c),
                            st.ms_ssd_io > 0 ? (Double(st.ssd_bytes_read) / 1e9) / (st.ms_ssd_io / 1e3) : 0.0,
                            st.ms_lru_cpu / c,
                            st.ms_ple_pread / c, st.ms_ple_blk1_cpu / c,
                            mtpMs / c, rbMs / c))
            }
            emit(String(format: "[%@] BREAKDOWN/tok | ANE(GDN=%.1f QSA=%.1f Sh=%.1f Head=%.1f) | Metal(mHC=%.1f MoE=%.1f) | SSD=%.1f ms (%.1f MB) | PLE=%.2f ms | MTP=%.1f RB=%.1f | SLRU=%.1f%%",
                        tag,
                        gdnMs / Double(nDecToks), qsaMs / Double(nDecToks), shMs / Double(nDecToks), hdMs / Double(nDecToks),
                        st.ms_hc / Double(nDecToks), st.ms_moe_gpu / Double(nDecToks),
                        st.ms_ssd_io / Double(nDecToks), Double(st.ssd_bytes_read) / 1e6,
                        st.ms_embed_ple / Double(nDecToks), mtpMs / Double(nDecToks), rbMs / Double(nDecToks), hitRate))
            let lcs = await sess.getLayerCacheStats()
            var lParts: [String] = []
            var minHit = 100.0, maxHit = 0.0
            for il in 0..<40 {
                let tot = lcs.hits[il] + lcs.misses[il]
                let pct = tot > 0 ? 100.0 * Double(lcs.hits[il]) / Double(tot) : 0.0
                minHit = min(minHit, pct); maxHit = max(maxHit, pct)
                lParts.append(String(format: "L%02d:%.0f%%", il, pct))
            }
            let mTot = lcs.hits[40] + lcs.misses[40]
            let mPct = mTot > 0 ? 100.0 * Double(lcs.hits[40]) / Double(mTot) : 0.0
            emit(String(format: "[%@] LAYER_CACHE (slots=%d, min=%.1f%% max=%.1f%%, L40_MTP=%.1f%%@%d): %@",
                        tag, lcs.slots[0], minHit, maxHit, mPct, lcs.slots[40], lParts.joined(separator: " ")))
            if nGen <= 256 {
                emit("[\(tag)] TOKEN_IDS: \(genToks)")
                emit("[\(tag)] TEXT:\n\(genText)")
            } else {
                emit("[\(tag)] TOKEN_IDS_HEAD16: \(Array(genToks.prefix(16)))")
            }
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
