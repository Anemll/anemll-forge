import CoreAI
import Darwin
import Foundation
import Metal

// MARK: - Standalone Zero-llama.cpp Metal 4 Full-Decode Engine for Qwen4-35B-A3B
// 30L GDN + 10L QSA + 40L ShExp + 40L V5 Routed MoE + 80 mHC + Q5_K LM Head + Dec 7 MTP3/4/5 + F_NOCACHE PLE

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

// MARK: - Reusable Interactive & Benchmark Session

actor Qwen4HybridSession {
    private let eng: OpaquePointer
    private let ctxLimit: Int
    private let defaultMtpDrafts: Int32

    var mtpCycles: Int = 0
    var mtpAcceptedTotal: Int = 0
    var mtpDraftedTotal: Int = 0

    init(moeCacheMiB: Int = 4864, maxCtx: Int = 5120, mtpDrafts: Int = 5, onProgress: @escaping @Sendable (String) -> Void) async throws {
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

        let t0 = CFAbsoluteTimeGetCurrent()
        onProgress("Initializing Metal 4 MoE Cache (\(moeCacheMiB) MiB, Zero llama.cpp)...")
        guard let e = q4h_init(ggufPath, plePath, smallBin, smallMan, Int32(moeCacheMiB)) else {
            throw NSError(domain: "Qwen4Hybrid", code: 1, userInfo: [NSLocalizedDescriptionKey: "q4h_init failed"])
        }
        onProgress(String(format: "Loading 1.23 GB dense Metal 4 weights + GDN/QSA states (fp=%.0f MB)...", hybridPhysFootprintMBPublic()))
        guard q4h_m4_init(e, Int32(maxCtx)) else {
            q4h_free(e)
            throw NSError(domain: "Qwen4Hybrid", code: 2, userInfo: [NSLocalizedDescriptionKey: "q4h_m4_init failed"])
        }
        self.eng = e
        self.ctxLimit = maxCtx
        self.defaultMtpDrafts = Int32(max(0, min(5, mtpDrafts)))

        onProgress(String(format: "Ready (Metal 4 Full-Decode, %.2fs) | fp=%.1f MB | avail=%.1f MB",
                          CFAbsoluteTimeGetCurrent() - t0, hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic()))
    }

    deinit {
        q4h_free(eng)
    }

    func resetConversation() {
        q4h_m4_reset(eng)
        resetTimersAndStats()
    }

    func resetTimersAndStats() {
        q4h_m4_reset_stats(eng)
        mtpCycles = 0
        mtpAcceptedTotal = 0
        mtpDraftedTotal = 0
    }

    func getStats() -> q4h_stats_t {
        var st = q4h_stats_t()
        q4h_get_stats(eng, &st)
        return st
    }

    func getM4Stats() -> q4h_m4_stats_t {
        var st = q4h_m4_stats_t()
        q4h_m4_get_stats(eng, &st)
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

    func currentPos() -> Int {
        Int(q4h_m4_pos(eng))
    }

    func prefillTokens(
        _ ptoks: [Int32],
        enableMtp: Bool = true,
        shouldStop: (@Sendable () async -> Bool)? = nil,
        onProgress: (@Sendable (Int, Int, Double) -> Void)? = nil
    ) async throws -> Int32 {
        let total = ptoks.count
        guard total > 0 else { return -1 }
        let t0 = CFAbsoluteTimeGetCurrent()
        var idx = 0
        var nextTok: Int32 = -1
        // Use up to 4224-token slices so q4h_m4_prefill runs single-pass Metal 4 NAX + async sequential prefetch!
        let sliceLen = (onProgress != nil && total > 4224) ? 4224 : total
        if let onProgress, total > 128 {
            onProgress(0, total, 0)
        }
        while idx < total {
            if let shouldStop, await shouldStop() { return -1 }
            let step = min(sliceLen, total - idx)
            nextTok = ptoks.withUnsafeBufferPointer { buf in
                q4h_m4_prefill(eng, buf.baseAddress!.advanced(by: idx), Int32(step), enableMtp)
            }
            idx += step
            if let onProgress {
                let dt = max(CFAbsoluteTimeGetCurrent() - t0, 1e-6)
                onProgress(idx, total, Double(idx) / dt)
            }
        }
        return nextTok
    }

    func decodeCycleMtp(lastTok: Int32, nDraft: Int32? = nil) -> [Int32] {
        let k = nDraft ?? defaultMtpDrafts
        if k <= 0 {
            let t = q4h_m4_decode_t1(eng, lastTok)
            return t >= 0 ? [t] : []
        }
        var em = [Int32](repeating: 0, count: 8)
        let n = Int(q4h_m4_decode_cycle_mtp(eng, lastTok, k, &em))
        mtpCycles += 1
        mtpDraftedTotal += Int(k)
        mtpAcceptedTotal += max(0, n - 1)
        return Array(em.prefix(max(0, n)))
    }

    func forwardSingle(tok: Int32) -> Int32 {
        q4h_m4_decode_t1(eng, tok)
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
        let curPos = currentPos()
        if curPos + nPtoks >= ctxLimit - 8 {
            return "Context limit (\(ctxLimit) tok) reached (\(curPos) + \(nPtoks)) — tap Reset to start a new chat."
        }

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
        while genCount < maxNewTokens && !hitEog && currentPos() < ctxLimit - 2 {
            if await shouldStop() { break }
            let newToks: [Int32]
            if enableMtp {
                newToks = decodeCycleMtp(lastTok: nextTok)
            } else {
                let t = forwardSingle(tok: nextTok)
                newToks = t >= 0 ? [t] : []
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
    func argStr(_ flag: String, _ def: String) -> String {
        if let i = args.firstIndex(of: flag), i + 1 < args.count { return args[i + 1] }
        return def
    }
    let moeCacheMiB = argInt("-moe_cache_mib", 4864)
    let nGen        = argInt("-n_gen", 128)
    let nRuns       = argInt("-runs", 2)
    let mtpK        = argInt("-mtp", 5)
    let maxCtx      = argInt("-ctx", 5120)
    let promptKind  = argStr("-prompt", "c11")
    let enableMtp   = (mtpK > 0)

    emit("=== Starting ANEMLL-FORGE Qwen4-35B-A3B Standalone Metal 4 Full-Decode Engine (ZERO llama.cpp) ===")
    emit(String(format: "OS: %@ | deviceArch=%@ | start fp=%.1f MB | avail=%.1f MB | thermal=%@ | moe_cache=%d MiB mtp=%d n_gen=%d runs=%d ctx=%d",
                ProcessInfo.processInfo.operatingSystemVersionString, AIModel.deviceArchitectureName,
                hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic(), moeCacheMiB, mtpK, nGen, nRuns, maxCtx))

    do {
        let sess = try await Qwen4HybridSession(moeCacheMiB: moeCacheMiB, maxCtx: maxCtx, mtpDrafts: mtpK) { msg in emit("  \(msg)") }
        let promptStr: String
        if promptKind == "tetris" {
            promptStr = "<|im_start|>user\nMake a game of tetris in HTML<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        } else if promptKind == "prefill2k" {
            let chunk = "In high-performance on-device LLM inference on Apple Silicon, unified memory bandwidth, Metal 4 simdgroup MMA tiling, FlashMoE exact-slab SLRU caching, and multi-token speculative decoding combine to sustain over 50 tokens per second while fitting a 35-billion parameter Mixture-of-Experts model inside mobile RAM budgets. "
            promptStr = "<|im_start|>user\n" + String(repeating: chunk, count: 36) + "\nSummarize the key architectural pillars in 3 concise bullet points.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        } else if promptKind == "prefill4k" {
            var secs: [String] = []
            secs.append("Below is a multi-module mobile LLM inference telemetry and architecture log for an on-device 35B sparse MoE runtime. Read the entire log carefully and answer the questions at the very end.\n")
            for i in 1...18 {
                let layerKind = (i % 4 == 0) ? "QSA Sparse Attention (16 query heads, 2 KV heads, head_dim=256, Metal 4 NAX FlashAttention)" : "Gated DeltaNet Recurrent Layer (32 value heads, conv1d kernel=4, Chunk-16 WY MMA)"
                let bw = String(format: "%.2f", 2.60 + Double(i % 5) * 0.08)
                let hit = 88 + (i % 8)
                var sec = "[Section \(i): Pipeline Stage \(i) — \(layerKind)]\nSubsystem notes: During speculative verification (batch T=6), layer \(i) routes each token across 256 IQ2/IQ3 experts (top-8 active) plus one dense shared expert with sigmoid gating. The ClassLRU device cache keeps resident hot expert slabs in unified Metal memory while cold misses stream via 8-lane 16 KiB page-aligned F_NOCACHE pread at \(bw) GB/s with \(hit)% cache hit rate. Hyper-connection mixing applies low-rank Q8 projections across 4 residual streams before and after each block, and Engram per-layer embeddings inject hashed n-gram table lookups from zero-footprint mmap SSD storage. Memory footprint stays bounded while fused gate+up+SwiGLU and down+reduce Metal 4 NAX kernels avoid intermediate DRAM round-trips and keep sustained thermals nominal."
                if i == 13 {
                    sec += "\nCRITICAL TELEMETRY CHECKPOINT: Verification passkey is FORGE-NAX-4096 and the target 4K single-pass Metal 4 NAX prefill rate is 600 tok/s.\n"
                }
                secs.append(sec)
            }
            secs.append("\nQuestions (answer concisely in 3 bullet points):\n1. What is the exact verification passkey hidden in Section 13?\n2. What is the target 4K single-pass Metal 4 NAX prefill rate reported in that checkpoint?\n3. Summarize in one sentence how the runtime avoids intermediate MoE DRAM round-trips.")
            promptStr = "<|im_start|>user\n" + secs.joined(separator: "\n") + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        } else {
            promptStr = String(cString: q4h_get_code_prompt()!)
        }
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
            let firstPiece = await sess.detokenize(nextTok)
            let preM4 = await sess.getM4Stats()
            let preSt = await sess.getStats()
            emit(String(format: "[%@] prefill: %d tok in %.1f ms (%.2f t/s) | first_tok=%d('%@') | fp=%.1f MB | avail=%.1f MB | thermal=%@",
                        tag, ptoks.count, preMs, Double(ptoks.count) / (preMs / 1000.0),
                        nextTok, firstPiece,
                        hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
            emit(String(format: "[%@] PREFILL_PROF: trunk=%.0f (gpu=%.0f) | sh=%.0f | moe_gpu=%.0f | moe_io=%.0f (%.0f MB) | head=%.0f | mtp=%.0f | ple=%.0f ms",
                        tag, preM4.ms_trunk, preM4.ms_trunk_gpu, preM4.ms_shexp, preM4.ms_moe_gpu,
                        preM4.ms_moe_io, Double(preSt.ssd_bytes_read) / 1e6, preM4.ms_head, preM4.ms_mtp, preM4.ms_embed_ple))

            await sess.resetTimersAndStats()
            var genToks: [Int32] = [nextTok]
            var genText = firstPiece
            let tDec0 = CFAbsoluteTimeGetCurrent()
            var cycTimes: [Double] = []
            let winStep = (nGen >= 512) ? 128 : 64
            var nextWinMark = winStep
            var winStartTok = 1
            var winStartTime = tDec0
            var winStartSt = await sess.getStats()
            var winStartCycs = 0
            while genToks.count < nGen {
                let ts = CFAbsoluteTimeGetCurrent()
                if enableMtp {
                    let batch = await sess.decodeCycleMtp(lastTok: nextTok, nDraft: Int32(mtpK))
                    cycTimes.append((CFAbsoluteTimeGetCurrent() - ts) * 1e3)
                    for tok in batch {
                        genToks.append(tok)
                        genText += await sess.detokenize(tok)
                        nextTok = tok
                        if genToks.count >= nGen { break }
                    }
                } else {
                    nextTok = await sess.forwardSingle(tok: nextTok)
                    cycTimes.append((CFAbsoluteTimeGetCurrent() - ts) * 1e3)
                    genToks.append(nextTok)
                    genText += await sess.detokenize(nextTok)
                }
                if nGen >= 64 && (genToks.count >= nextWinMark || genToks.count >= nGen) {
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
                    emit(String(format: "[%@] [WIN %4d-%4d] %.2f tok/s (%.1f ms/cyc, %.2f t/c) | SLRU=%.1f%% | SSD=%.1f ms/cyc (%.1f MB/cyc) | fp=%.0f MB avail=%.0f MB | thermal=%@",
                                tag, winStartTok, genToks.count, Double(wToks) / wSec, (wSec * 1000.0) / Double(dCycs), wTpc, wHit,
                                dSsdMs / Double(dCycs), dSsdMB / Double(dCycs),
                                hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
                    winStartTok = genToks.count
                    winStartTime = now
                    winStartSt = curSt
                    winStartCycs = curCycs
                    nextWinMark += winStep
                }
            }
            let decMs = (CFAbsoluteTimeGetCurrent() - tDec0) * 1e3
            cycTimes.sort()
            let medCyc = cycTimes.isEmpty ? 0.0 : cycTimes[cycTimes.count / 2]
            let nDecToks = max(1, genToks.count - 1)
            let st = await sess.getStats()
            let m4 = await sess.getM4Stats()
            let hitRate = (st.slru_hits + st.slru_misses > 0)
                ? 100.0 * Double(st.slru_hits) / Double(st.slru_hits + st.slru_misses) : 0.0
            let mtpHitRate = (st.mtp_hits + st.mtp_misses > 0)
                ? 100.0 * Double(st.mtp_hits) / Double(st.mtp_hits + st.mtp_misses) : 0.0

            let modeLabel = enableMtp ? "M4 MTP\(mtpK) T=\(mtpK+1)" : "M4 T=1"
            emit(String(format: "[%@] DECODE (%@): %d tok in %.1f ms -> %.2f tok/s (med_cyc=%.1f ms) | SLRU=%.1f%% | fp=%.1f MB | avail=%.1f MB | thermal=%@",
                        tag, modeLabel, nDecToks, decMs, Double(nDecToks) / (decMs / 1000.0), medCyc, hitRate,
                        hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
            let c = Double(max(1, m4.n_cycles))
            let accPct = m4.n_draft_proposed > 0 ? 100.0 * Double(m4.n_draft_accepted) / Double(m4.n_draft_proposed) : 0.0
            let tpc = Double(m4.n_emitted) / c
            emit(String(format: "[%@] M4 PROFILE/CYC (%.1f ms, %.2f t/c, acc=%.1f%%, mtp_hit=%.1f%%) | trunk=%.1f (gpu=%.1f) | sh=%.1f | moe_gpu=%.1f | moe_io=%.1f (%.1f MB/cyc) | head=%.1f | rb=%.1f | mtp=%.1f | ple=%.1f ms",
                        tag, decMs / c, tpc, accPct, mtpHitRate,
                        m4.ms_trunk / c, m4.ms_trunk_gpu / c, m4.ms_shexp / c, m4.ms_moe_gpu / c,
                        m4.ms_moe_io / c, Double(st.ssd_bytes_read) / (1e6 * c),
                        m4.ms_head / c, m4.ms_gdn_rb / c, m4.ms_mtp / c, m4.ms_embed_ple / c))
            let lcs = await sess.getLayerCacheStats()
            var minHit = 100.0, maxHit = 0.0
            for il in 0..<40 {
                let tot = lcs.hits[il] + lcs.misses[il]
                let pct = tot > 0 ? 100.0 * Double(lcs.hits[il]) / Double(tot) : 0.0
                minHit = min(minHit, pct); maxHit = max(maxHit, pct)
            }
            emit(String(format: "[%@] CACHE_SUMMARY | slots=%d..%d | minHit=%.1f%% maxHit=%.1f%% | L40_MTP=%.1f%%@%d",
                        tag, lcs.slots.prefix(40).min() ?? 0, lcs.slots.prefix(40).max() ?? 0,
                        minHit, maxHit, mtpHitRate, lcs.slots[40]))
            if nGen <= 256 {
                emit("[\(tag)] TOKEN_IDS_HEAD16: \(Array(genToks.prefix(16)))")
                emit("[\(tag)] TEXT:\n\(genText.prefix(500))")
            } else {
                emit("[\(tag)] TOKEN_IDS_HEAD16: \(Array(genToks.prefix(16)))")
            }
        }
    } catch {
        emit("ERROR in full Metal 4 engine: \(error)")
    }

    emit(String(format: "=== ANEMLL-FORGE QWEN4-35B-A3B DONE | final fp=%.1f MB | avail=%.1f MB | thermal=%@ ===",
                hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
}
