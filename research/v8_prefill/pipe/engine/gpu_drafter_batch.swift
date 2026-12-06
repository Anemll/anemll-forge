// Batched GPU DFlash2 Drafter engine (A3: 5-layer drafter + batched GPU LM head + GPU top-16).
// Streams the 892 MiB drafter + 606 MiB shared LM head ONCE across all B = 1..8 active clients.
//
// Build (engine/build_engines.sh drafter):
//   swiftc -O -emit-library -module-name gpudrafterbatch -o libgpu_drafter_batch.dylib gpu_drafter_batch.swift -framework Metal -framework Accelerate

import Foundation
import Metal
import Accelerate

struct DFEntry4: Codable { let off: Int; let nbytes: Int; let M: Int; let K: Int }
struct DFMetaEnt: Codable { let off: Int; let nbytes: Int; let shape: [Int]; let dtype: String }
struct DFManifest: Codable {
    let num_hidden_layers: Int
    let hidden_size: Int
    let intermediate_size: Int
    let num_attention_heads: Int
    let num_key_value_heads: Int
    let head_dim: Int
    let rms_norm_eps: Float
    let rope_theta: Double
    let sliding_window: Int
    let block_size: Int
    let mask_token_id: Int
    let w4_file: String
    let i8_file: String
    let meta_file: String
    let w4: [String: DFEntry4]
    let i8: [String: DFEntry4]
    let meta: [String: DFMetaEnt]
}

private let TMAX = 64
private let HID = 5120
private let INTER = 17408
private let W_RING = 2048

private var dev: MTLDevice!
private var cmdQ: MTLCommandQueue!
private var srcMetal: String = ""
private var libByT: [Int: MTLLibrary] = [:]
private var psoCache: [String: MTLComputePipelineState] = [:]

private var man: DFManifest!
private var maxSlots: Int = 8
private var Lmax: Int = 98304
private var nLayers: Int = 5

private var w4Buf: MTLBuffer!
private var i8Buf: MTLBuffer!
private var metaBuf: MTLBuffer!
private var headW4: MTLBuffer!
private var headLut: MTLBuffer!
private var headScale: MTLBuffer!
private var headV: Int = 0
private var ropeCS: MTLBuffer!

// Per-slot GPU KV rings + slot_pos
private var kRing: MTLBuffer!
private var vRing: MTLBuffer!
private var slotPos: MTLBuffer!
private var ringLens: [Int] = []

// Shared I/O staging buffers (zero-copy numpy views on Python side)
private var ctxFeatIn: MTLBuffer!   // [25600][TMAX] fp16
private var noiseIn: MTLBuffer!     // [5120][TMAX] fp32
private var hpOut: MTLBuffer!       // [TMAX][256] fp32
private var topValsOut: MTLBuffer!  // [TMAX][16] fp32
private var topIdsOut: MTLBuffer!   // [TMAX][16] int32

// Private scratch buffers
private var H, X32, X16, DYN, C16, QRAW, KRAW, VRAW, QBLK, KBLK, VBLK, A16, O32, GATE, UP, M16, LOGITS: MTLBuffer!

private func pbuf(_ n: Int) -> MTLBuffer { dev.makeBuffer(length: max(n, 16), options: .storageModePrivate)! }
private func sbuf(_ n: Int) -> MTLBuffer { dev.makeBuffer(length: max(n, 16), options: .storageModeShared)! }
private func sz(_ x: Int, _ y: Int = 1, _ z: Int = 1) -> MTLSize { MTLSize(width: x, height: y, depth: z) }

private func selectT(_ rows: Int) -> Int {
    if rows <= 16 { return 16 }
    if rows <= 32 { return 32 }
    return 64
}

private func getLib(_ T: Int) -> MTLLibrary {
    if let l = libByT[T] { return l }
    let s = (T == 64) ? srcMetal : srcMetal.replacingOccurrences(of: "#define T 64", with: "#define T \(T)")
    let opts = MTLCompileOptions()
    opts.languageVersion = .version4_1
    let lib = try! dev.makeLibrary(source: s, options: opts)
    libByT[T] = lib
    return lib
}

private func pso(_ T: Int, _ name: String) -> MTLComputePipelineState {
    let key = "\(T)/\(name)"
    if let p = psoCache[key] { return p }
    let f = getLib(T).makeFunction(name: name)!
    let p = try! dev.makeComputePipelineState(function: f)
    psoCache[key] = p
    return p
}

private func mmapFile(_ path: String) -> MTLBuffer? {
    let fd = open(path, O_RDONLY)
    guard fd >= 0 else { return nil }
    var st = stat()
    guard fstat(fd, &st) == 0 else { close(fd); return nil }
    let size = Int(st.st_size)
    let page = Int(getpagesize())
    let msize = (size + page - 1) / page * page
    let p = mmap(nil, msize, PROT_READ, MAP_SHARED, fd, 0)
    close(fd)
    guard p != MAP_FAILED else { return nil }
    return dev.makeBuffer(bytesNoCopy: p!, length: msize, options: .storageModeShared, deallocator: nil)
}

private func run(
    _ e: MTLComputeCommandEncoder,
    _ p: MTLComputePipelineState,
    _ bs: [(MTLBuffer?, Int)],
    _ consts: [(Any, Int)] = [],
    grid: MTLSize,
    tg: MTLSize,
    groups: Bool = true,
    bar: Bool = true
) {
    e.setComputePipelineState(p)
    for (i, (b, off)) in bs.enumerated() where b != nil { e.setBuffer(b, offset: off, index: i) }
    for (v, idx) in consts {
        if var u = v as? UInt32 { e.setBytes(&u, length: 4, index: idx) }
        else if var f = v as? Float { e.setBytes(&f, length: 4, index: idx) }
        else if let arr = v as? [Int32] {
            arr.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: idx) }
        }
    }
    if groups { e.dispatchThreadgroups(grid, threadsPerThreadgroup: tg) }
    else { e.dispatchThreads(grid, threadsPerThreadgroup: tg) }
    if bar { e.memoryBarrier(scope: .buffers) }
}

private func w4Disp(_ e: MTLComputeCommandEncoder, _ T: Int, _ name: String, _ x16: MTLBuffer, _ out: MTLBuffer, bar: Bool = false) {
    let ew = man.w4[name]!
    let es = man.meta[name + ".scale"]!
    let el = man.meta[name + ".lut"]!
    run(e, pso(T, "df_lut4_f16_cm"),
        [(w4Buf, ew.off), (x16, 0), (metaBuf, es.off), (metaBuf, el.off), (out, 0)],
        [(UInt32(ew.M), 5), (UInt32(ew.K), 6)],
        grid: sz(ew.M / 32), tg: sz(128), bar: bar)
}

private func i8Disp(_ e: MTLComputeCommandEncoder, _ T: Int, _ name: String, _ x16: MTLBuffer, _ out: MTLBuffer, bar: Bool = false) {
    let ei = man.i8[name]!
    let es = man.meta[name + ".scale"]!
    run(e, pso(T, "df_dense_i8_f16"),
        [(i8Buf, ei.off), (x16, 0), (metaBuf, es.off), (out, 0)],
        [(UInt32(ei.M), 4), (UInt32(ei.K), 5)],
        grid: sz(ei.M / 32), tg: sz(128), bar: bar)
}

@_cdecl("df_init")
public func df_init(
    _ drafterDir: UnsafePointer<CChar>,
    _ lmHeadBin: UnsafePointer<CChar>,
    _ lmHeadMeta: UnsafePointer<CChar>,
    _ metalPath: UnsafePointer<CChar>,
    _ nSlots: Int32,
    _ lmaxIn: Int32
) -> Int32 {
    guard nSlots >= 1 && nSlots <= 8 else { return -1 }
    dev = MTLCreateSystemDefaultDevice()!
    cmdQ = dev.makeCommandQueue()!
    maxSlots = Int(nSlots)
    Lmax = max(Int(lmaxIn), 16384)

    let ddir = String(cString: drafterDir)
    let mpath = ddir + "/manifest.json"
    do {
        man = try JSONDecoder().decode(DFManifest.self, from: Data(contentsOf: URL(fileURLWithPath: mpath)))
        srcMetal = try String(contentsOfFile: String(cString: metalPath), encoding: .utf8)
    } catch {
        print("df_init error: \(error)")
        return -2
    }
    nLayers = man.num_hidden_layers
    guard nLayers == 5 && man.hidden_size == HID && man.intermediate_size == INTER else { return -3 }

    guard let bW4 = mmapFile(ddir + "/" + man.w4_file),
          let bI8 = mmapFile(ddir + "/" + man.i8_file),
          let bMeta = mmapFile(ddir + "/" + man.meta_file) else { return -4 }
    w4Buf = bW4; i8Buf = bI8; metaBuf = bMeta

    // Load shared 4-bit LM head (same file mmap'd by libgpu_v8_batch -> shared OS page cache!)
    let lbp = String(cString: lmHeadBin)
    let lmp = String(cString: lmHeadMeta)
    guard let hb = mmapFile(lbp),
          let hmeta = try? Data(contentsOf: URL(fileURLWithPath: lmp)), hmeta.count >= 16 else { return -5 }
    let (magic, ver, v32, k32): (UInt32, UInt32, UInt32, UInt32) = hmeta.withUnsafeBytes { raw in
        let p = raw.bindMemory(to: UInt32.self)
        return (p[0], p[1], p[2], p[3])
    }
    guard magic == 0x34484D4C, ver == 1, Int(k32) == HID else { return -6 }
    headV = Int(v32)
    headW4 = hb
    hmeta.withUnsafeBytes { raw in
        let base = raw.baseAddress!
        headLut = dev.makeBuffer(bytes: base.advanced(by: 16 + HID * 4), length: 16 * 4, options: .storageModeShared)!
        headScale = dev.makeBuffer(bytes: base.advanced(by: 16 + (HID + 16) * 4), length: headV * 4, options: .storageModeShared)!
    }

    // Precompile T=16, 32, 64 libraries + core PSOs so first B=2/B=4 turn has zero shader stall
    var preTs = [16, 64]
    if maxSlots > 2 { preTs.append(32) }
    for pt in preTs {
        _ = getLib(pt)
        for kn in ["df_lut4_f16_cm", "df_lut4_f16_rm", "df_dense_i8_f16", "df_dense_f16_rm",
                   "df_rmsnorm", "df_grouped_conv", "df_ctx_kv_write", "df_qkv_rope",
                   "df_flash_attn_batch", "df_swiglu", "df_topk16"] {
            _ = pso(pt, kn)
        }
    }

    // Precompute NeoX RoPE table [Lmax][64][2] fp32 in double precision (head_dim=128 -> 64 pairs)
    let inv = (0..<64).map { 1.0 / pow(man.rope_theta, Double(2 * $0) / 128.0) }
    ropeCS = sbuf(Lmax * 64 * 2 * 4)
    let rp = ropeCS.contents().bindMemory(to: Float.self, capacity: Lmax * 128)
    for pos in 0..<Lmax {
        for j in 0..<64 {
            let a = Double(pos) * inv[j]
            rp[(pos * 64 + j) * 2] = Float(cos(a))
            rp[(pos * 64 + j) * 2 + 1] = Float(sin(a))
        }
    }

    // Per-slot GPU KV rings + slot_pos
    kRing = pbuf(maxSlots * nLayers * W_RING * 8 * 128 * 2)
    vRing = pbuf(maxSlots * nLayers * W_RING * 8 * 128 * 2)
    slotPos = sbuf(maxSlots * W_RING * 4)
    let sp = slotPos.contents().bindMemory(to: Int32.self, capacity: maxSlots * W_RING)
    for i in 0..<(maxSlots * W_RING) { sp[i] = -1 }
    ringLens = [Int](repeating: 0, count: maxSlots)

    // Shared staging buffers
    ctxFeatIn = sbuf(25600 * TMAX * 2)
    noiseIn = sbuf(HID * TMAX * 4)
    hpOut = sbuf(TMAX * 256 * 4)
    topValsOut = sbuf(TMAX * 16 * 4)
    topIdsOut = sbuf(TMAX * 16 * 4)

    // Private scratch buffers
    H = pbuf(HID * TMAX * 4); X32 = pbuf(HID * TMAX * 4); X16 = pbuf(HID * TMAX * 2)
    DYN = pbuf(1280 * TMAX * 4); C16 = pbuf(HID * TMAX * 2)
    QRAW = pbuf(4096 * TMAX * 4); KRAW = pbuf(1024 * TMAX * 4); VRAW = pbuf(1024 * TMAX * 4)
    QBLK = pbuf(TMAX * 32 * 128 * 4); KBLK = pbuf(TMAX * 8 * 128 * 2); VBLK = pbuf(TMAX * 8 * 128 * 2)
    A16 = pbuf(4096 * TMAX * 2); O32 = pbuf(HID * TMAX * 4)
    GATE = pbuf(INTER * TMAX * 4); UP = pbuf(INTER * TMAX * 4); M16 = pbuf(INTER * TMAX * 2)
    LOGITS = pbuf(TMAX * headV * 2)

    return Int32(headV)
}

@_cdecl("df_ctx_feat_ptr") public func df_ctx_feat_ptr() -> UnsafeMutableRawPointer? { ctxFeatIn?.contents() }
@_cdecl("df_noise_ptr") public func df_noise_ptr() -> UnsafeMutableRawPointer? { noiseIn?.contents() }
@_cdecl("df_hp_ptr") public func df_hp_ptr() -> UnsafeMutableRawPointer? { hpOut?.contents() }
@_cdecl("df_top_vals_ptr") public func df_top_vals_ptr() -> UnsafeMutableRawPointer? { topValsOut?.contents() }
@_cdecl("df_top_ids_ptr") public func df_top_ids_ptr() -> UnsafeMutableRawPointer? { topIdsOut?.contents() }

@_cdecl("df_reset_slot")
public func df_reset_slot(_ slot: Int32) -> Int32 {
    let sid = Int(slot)
    guard sid >= 0 && sid < maxSlots else { return -1 }
    let sp = slotPos.contents().bindMemory(to: Int32.self, capacity: maxSlots * W_RING)
    let base = sid * W_RING
    for i in 0..<W_RING { sp[base + i] = -1 }
    ringLens[sid] = 0
    return 0
}

@_cdecl("df_rewind_slot")
public func df_rewind_slot(_ slot: Int32, _ keepPos: Int32) -> Int32 {
    let sid = Int(slot)
    guard sid >= 0 && sid < maxSlots else { return -1 }
    let sp = slotPos.contents().bindMemory(to: Int32.self, capacity: maxSlots * W_RING)
    let base = sid * W_RING
    var hi = 0
    for i in 0..<W_RING {
        if sp[base + i] >= keepPos {
            sp[base + i] = -1
        } else if sp[base + i] >= 0 {
            hi = i + 1
        }
    }
    ringLens[sid] = hi
    return 0
}

/// Fuse and write `nRows` (1..64) newly accepted context rows into per-slot GPU KV rings.
/// Caller packs features into `ctxFeatIn` as `[25600][T]` fp16 (where T = selectT(nRows): 16, 32, or 64).
@_cdecl("df_add_context_batch")
public func df_add_context_batch(
    _ nRows: Int32,
    _ rowSids: UnsafePointer<Int32>,
    _ rowPos: UnsafePointer<Int32>
) -> Double {
    let nr = Int(nRows)
    guard nr >= 1 && nr <= TMAX else { return -1 }
    let T = selectT(nr)
    var sids = [Int32](repeating: -1, count: nr)
    var poss = [Int32](repeating: -1, count: nr)
    for i in 0..<nr {
        let s = Int(rowSids[i]), p = Int(rowPos[i])
        guard s >= 0 && s < maxSlots && p >= 0 && p < Lmax else { return -2 }
        sids[i] = Int32(s)
        poss[i] = Int32(p)
        ringLens[s] = max(ringLens[s], min(p + 1, W_RING))
    }

    let cb = cmdQ.makeCommandBuffer()!
    let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
    let hn = man.meta["hidden_norm"]!

    // 1. fc (5120 x 25600) + hidden_norm
    w4Disp(e, T, "fc", ctxFeatIn, X32, bar: true)
    run(e, pso(T, "df_rmsnorm"),
        [(X32, 0), (metaBuf, hn.off), (H, 0), (X16, 0)],
        [(UInt32(HID), 4), (man.rms_norm_eps, 5), (Float(1.0), 6)],
        grid: sz(T), tg: sz(256), bar: true)

    // 2. For each of 5 layers: k_proj + v_proj (parallel) -> k_norm + RoPE -> write into per-slot GPU rings!
    for L in 0..<nLayers {
        w4Disp(e, T, "L\(L).k", X16, KRAW, bar: false)
        w4Disp(e, T, "L\(L).v", X16, VRAW, bar: false)
        e.memoryBarrier(scope: .buffers)
        let kn = man.meta["L\(L).k_norm"]!
        run(e, pso(T, "df_ctx_kv_write"),
            [(KRAW, 0), (VRAW, 0), (metaBuf, kn.off), (ropeCS, 0), (nil, 0), (nil, 0), (kRing, 0), (vRing, 0), (slotPos, 0)],
            [(sids, 4), (poss, 5), (UInt32(L), 9), (man.rms_norm_eps, 10)],
            grid: sz(8, nr), tg: sz(128), bar: true)
    }
    e.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    return cb.error != nil ? -3 : (cb.gpuEndTime - cb.gpuStartTime) * 1e3
}

/// Run ONE batched 5-layer DFlash2 forward + shared GPU LM head + GPU Top-16 across B active slots (1..8).
/// Caller packs `[emb[anchor], emb[mask] x 7]` per slot into `noiseIn` as `[5120][T]` fp32 (T = selectT(B*8)).
@_cdecl("df_propose_batch")
public func df_propose_batch(
    _ nSlots: Int32,
    _ slotIds: UnsafePointer<Int32>,
    _ p0s: UnsafePointer<Int32>,
    _ maskScale: Float
) -> Double {
    let B = Int(nSlots)
    guard B >= 1 && B <= maxSlots && B * 8 <= TMAX else { return -1 }
    let T = selectT(B * 8)
    var sids = [Int32](repeating: 0, count: B)
    var p0Arr = [Int32](repeating: 0, count: B)
    var rlens = [Int32](repeating: 0, count: B)
    for b in 0..<B {
        let s = Int(slotIds[b]), p = Int(p0s[b])
        guard s >= 0 && s < maxSlots && p >= 0 && p + 8 < Lmax else { return -2 }
        sids[b] = Int32(s)
        p0Arr[b] = Int32(p)
        rlens[b] = Int32(ringLens[s])
    }

    let cb = cmdQ.makeCommandBuffer()!
    // Copy noiseIn -> private H via blit so H stays in fast private memory during all 5 layers
    let bl = cb.makeBlitCommandEncoder()!
    bl.copy(from: noiseIn, sourceOffset: 0, to: H, destinationOffset: 0, size: HID * T * 4)
    bl.endEncoding()

    let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
    let eps = man.rms_norm_eps

    for L in 0..<nLayers {
        let ln1 = man.meta["L\(L).ln1"]!
        let ln2 = man.meta["L\(L).ln2"]!
        let qn = man.meta["L\(L).q_norm"]!
        let kn = man.meta["L\(L).k_norm"]!
        let abase = man.meta["L\(L).attn_base"]!
        let mbase = man.meta["L\(L).mlp_base"]!

        // Attention block
        run(e, pso(T, "df_rmsnorm"),
            [(H, 0), (metaBuf, ln1.off), (X32, 0), (X16, 0)],
            [(UInt32(HID), 4), (eps, 5), (L == 0 ? maskScale : Float(1.0), 6)],
            grid: sz(T), tg: sz(256), bar: true)
        i8Disp(e, T, "L\(L).attn_kp", X16, DYN, bar: true)
        run(e, pso(T, "df_grouped_conv"),
            [(X32, 0), (DYN, 0), (metaBuf, abase.off), (H, 0), (C16, 0)],
            [(UInt32(HID), 5), (UInt32(0), 6), (UInt32(0), 7)],
            grid: sz(HID / 256, B), tg: sz(256), bar: true)

        // Parallel Q, K, V projections
        w4Disp(e, T, "L\(L).q", C16, QRAW, bar: false)
        w4Disp(e, T, "L\(L).k", C16, KRAW, bar: false)
        w4Disp(e, T, "L\(L).v", C16, VRAW, bar: false)
        e.memoryBarrier(scope: .buffers)

        run(e, pso(T, "df_qkv_rope"),
            [(QRAW, 0), (KRAW, 0), (VRAW, 0), (metaBuf, qn.off), (metaBuf, kn.off), (ropeCS, 0), (nil, 0), (QBLK, 0), (KBLK, 0), (VBLK, 0)],
            [(p0Arr, 6), (eps, 10)],
            grid: sz(48, B * 8), tg: sz(128), bar: true)

        run(e, pso(T, "df_flash_attn_batch"),
            [(QBLK, 0), (KBLK, 0), (VBLK, 0), (kRing, 0), (vRing, 0), (slotPos, 0), (nil, 0), (nil, 0), (nil, 0), (A16, 0)],
            [(sids, 6), (p0Arr, 7), (rlens, 8), (UInt32(L), 10)],
            grid: sz(32, 8, B), tg: sz(128), bar: true)

        w4Disp(e, T, "L\(L).o", A16, O32, bar: true)
        run(e, pso(T, "df_grouped_conv"),
            [(O32, 0), (DYN, 0), (metaBuf, abase.off), (H, 0), (C16, 0)],
            [(UInt32(HID), 5), (UInt32(1), 6), (UInt32(1), 7)],
            grid: sz(HID / 256, B), tg: sz(256), bar: true)

        // MLP block
        run(e, pso(T, "df_rmsnorm"),
            [(H, 0), (metaBuf, ln2.off), (X32, 0), (X16, 0)],
            [(UInt32(HID), 4), (eps, 5), (Float(1.0), 6)],
            grid: sz(T), tg: sz(256), bar: true)
        i8Disp(e, T, "L\(L).mlp_kp", X16, DYN, bar: true)
        run(e, pso(T, "df_grouped_conv"),
            [(X32, 0), (DYN, 0), (metaBuf, mbase.off), (H, 0), (C16, 0)],
            [(UInt32(HID), 5), (UInt32(0), 6), (UInt32(0), 7)],
            grid: sz(HID / 256, B), tg: sz(256), bar: true)

        // Parallel gate + up projections
        w4Disp(e, T, "L\(L).gate", C16, GATE, bar: false)
        w4Disp(e, T, "L\(L).up", C16, UP, bar: false)
        e.memoryBarrier(scope: .buffers)

        run(e, pso(T, "df_swiglu"), [(GATE, 0), (UP, 0), (M16, 0)],
            grid: sz(INTER * T), tg: sz(256), groups: false, bar: true)
        w4Disp(e, T, "L\(L).down", M16, O32, bar: true)
        run(e, pso(T, "df_grouped_conv"),
            [(O32, 0), (DYN, 0), (metaBuf, mbase.off), (H, 0), (C16, 0)],
            [(UInt32(HID), 5), (UInt32(1), 6), (UInt32(1), 7)],
            grid: sz(HID / 256, B), tg: sz(256), bar: true)
    }

    // Final norm
    let fnorm = man.meta["norm"]!
    run(e, pso(T, "df_rmsnorm"),
        [(H, 0), (metaBuf, fnorm.off), (X32, 0), (X16, 0)],
        [(UInt32(HID), 4), (eps, 5), (Float(1.0), 6)],
        grid: sz(T), tg: sz(256), bar: true)

    // Parallel: selector hp_proj (256x5120) + shared batched GPU LM head (248320x5120)
    let hpM = man.meta["hp_proj"]!
    run(e, pso(T, "df_dense_f16_rm"),
        [(metaBuf, hpM.off), (X16, 0), (hpOut, 0)],
        [(UInt32(256), 3), (UInt32(HID), 4)],
        grid: sz(256 / 32), tg: sz(128), bar: false)

    run(e, pso(T, "df_lut4_f16_rm"),
        [(headW4, 0), (X16, 0), (headScale, 0), (headLut, 0), (LOGITS, 0)],
        [(UInt32(headV), 5), (UInt32(HID), 6)],
        grid: sz(headV / 32), tg: sz(128), bar: false)
    e.memoryBarrier(scope: .buffers)

    // GPU Top-16 across all B * 7 draft rows
    run(e, pso(T, "df_topk16"),
        [(LOGITS, 0), (topValsOut, 0), (topIdsOut, 0)],
        [(UInt32(headV), 3)],
        grid: sz(B * 7), tg: sz(256), bar: false)

    e.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    return cb.error != nil ? -3 : (cb.gpuEndTime - cb.gpuStartTime) * 1e3
}
