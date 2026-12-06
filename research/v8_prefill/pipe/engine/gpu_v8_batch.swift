// Batched multi-slot GPU mixer engine for V8 continuous batching (Step 1B — Multi-T + W8A8 INT8 + Concurrent).
// Runs all 64 layers' mixers on the GPU for B = 1..maxSlots active clients simultaneously (8 verify rows per client
// packed into T_act in {16, 32, 64} rows: T=16 for B<=2, T=32 for B<=4, T=64 for B<=8), while the ANE runs
// stateless ffn_L0..63 (T = 64) ONCE per layer across all active clients.
//
// Reuses:
//   - kernels.metal (specialized per T_act in {16, 32, 64}) for rms_partial, rms_fwht4, lut_gemm32_i8t_k256,
//     lut_gemm32c, dense_splitk, splitk_reduce, dense_gemm, dense_i8_splitk, gdn_gates, gdn_norm_fwht4, fwht4,
//     gdn_state_in, gdn_state_out
//   - kernels_batch.metal (appended to kernels.metal) for from_half_strided, to_half_strided, quant8_blk_t,
//     per-slot non-destructive GDN conv/rec + exact k-step commit, and per-slot INT8 KV8 attention prep / combine
//   - dec_kernels_tree.metal (separate MTLLibrary, unmodified) for dec_attn_r4 over each slot's KV8 segments
//
// Build (engine/build_engines.sh batch):
//   swiftc -O -emit-library -module-name gpuv8batch -o libgpu_v8_batch.dylib gpu_v8_batch.swift -framework Metal -framework Accelerate

import Foundation
import Metal
import Accelerate
import QuartzCore

struct BManifest: Codable {
    let dir: String
    let Lmax: Int
    let eps: Float
    let rope_inv: [Float]
    let hwx: [BHwx]
    let layers: [BLayer]
}
struct BHwx: Codable { let path: String; let off: Int; let size: Int }
struct BMat: Codable {
    let hwx: Int; let tab: String; let bits: Int; let G: Int; let cd: Int; let cin: Int; let cout: Int; let fmul: Float
    let lr_a: String?; let lr_b: String?
}
struct BDense: Codable {
    let w: String; let cout: Int; let cin: Int; let lr_a: String?; let lr_b: String?
    let w8: String?; let sc: String?
}
struct BLayer: Codable {
    let i: Int; let kind: String; let ln1: String; let ln2: String; let rot: [String: String]
    let mats: [String: BMat]; let dense: [String: BDense]
    let conv_w: String?; let neg_a: String?; let dt: String?; let normw: String?; let qn: String?; let kn: String?
}

struct BSeg { let start: Int; let rows: Int; let k, ks, v, vs: MTLBuffer }
struct BatchSlotAttnPrm {
    var n, p0, ck, nc: UInt32
    var start: (UInt32, UInt32, UInt32, UInt32, UInt32)
    var rows: (UInt32, UInt32, UInt32, UInt32, UInt32)
    var row0: UInt32
    var pad: UInt32
}
struct DecDPrm {
    var n, p0, ck, nc: UInt32
    var start: (UInt32, UInt32, UInt32, UInt32, UInt32)
    var rows: (UInt32, UInt32, UInt32, UInt32, UInt32)
    var am0, am1: UInt32
}

private let TMAX = 64
private let HID = 5120
private let LRMAX = 192
private let CK = 2048

private var dev: MTLDevice!
private var cmdQ: MTLCommandQueue!
private var libMixByT: [Int: MTLLibrary] = [:]
private var libDec: MTLLibrary!
private var psoCache: [String: MTLComputePipelineState] = [:]
private let psoLock = NSLock()
private let encodeQ = DispatchQueue(label: "v8b.encode", qos: .userInteractive)
private var nextLayerCB: MTLCommandBuffer? = nil
private var nextLayerKey: (Int, Int, [Int], [Int], Int, Int)? = nil
private var decAttnPSO: MTLComputePipelineState!
private var kMainSrc: String = ""
private var kBatchSrc: String = ""

private var man: BManifest!
private var Lmax: Int = 98304
private var maxSlots: Int = 4
private var kern: [MTLBuffer] = []
private var wrapped: [MTLBuffer] = []
private var unwrappedPlaceholder: MTLBuffer!

private let useI8 = ProcessInfo.processInfo.environment["V8B_I8"] != "0"
private let i8tv = ProcessInfo.processInfo.environment["V8B_I8TV"] ?? "_k256"
private let useLutC = ProcessInfo.processInfo.environment["V8B_LUTC"] != "0"
private let forceT = Int(ProcessInfo.processInfo.environment["V8B_FORCE_T"] ?? "0") ?? 0

private final class SlotGDN {
    let S: MTLBuffer          // [48][128][128] fp32
    let CS: MTLBuffer         // [3][10240] fp32
    let candQKV: MTLBuffer    // [8][10240] fp32
    let tapeK: MTLBuffer      // [16][8][128] fp32
    let tapeV: MTLBuffer      // [48][8][128] fp32
    let tapeG: MTLBuffer      // [48][8] fp32
    let tapeB: MTLBuffer      // [48][8] fp32
    init(_ d: MTLDevice) {
        S = d.makeBuffer(length: 48 * 128 * 128 * 4, options: .storageModeShared)!
        CS = d.makeBuffer(length: 3 * 10240 * 4, options: .storageModeShared)!
        candQKV = d.makeBuffer(length: 8 * 10240 * 4, options: .storageModePrivate)!
        tapeK = d.makeBuffer(length: 16 * 8 * 128 * 4, options: .storageModePrivate)!
        tapeV = d.makeBuffer(length: 48 * 8 * 128 * 4, options: .storageModePrivate)!
        tapeG = d.makeBuffer(length: 48 * 8 * 4, options: .storageModePrivate)!
        tapeB = d.makeBuffer(length: 48 * 8 * 4, options: .storageModePrivate)!
        memset(S.contents(), 0, S.length)
        memset(CS.contents(), 0, CS.length)
    }
}

private final class SlotAttnScratch {
    let Q8: MTLBuffer
    let QS: MTLBuffer
    let OP: MTLBuffer
    let MP: MTLBuffer
    let LP: MTLBuffer
    init(_ d: MTLDevice, lmax: Int) {
        let ncmax = (max(lmax, 131072) / CK + 2)
        Q8 = d.makeBuffer(length: 24 * 8 * 256, options: .storageModePrivate)!
        QS = d.makeBuffer(length: 24 * 8 * 4, options: .storageModePrivate)!
        OP = d.makeBuffer(length: 4 * ncmax * 3 * 16 * 256 * 4, options: .storageModePrivate)!
        MP = d.makeBuffer(length: 4 * ncmax * 3 * 16 * 4, options: .storageModePrivate)!
        LP = d.makeBuffer(length: 4 * ncmax * 3 * 16 * 4, options: .storageModePrivate)!
    }
}

private final class BL {
    let m: BLayer
    var bufs: [String: MTLBuffer] = [:]
    var gdnSlots: [SlotGDN] = []
    var segsBySlot: [[BSeg]] = []

    init(_ m: BLayer, _ d: MTLDevice, _ nSlots: Int, _ baseDir: String) {
        self.m = m
        func fbuf(_ f: String) -> MTLBuffer {
            let p = f.hasPrefix("/") ? f : baseDir + "/" + f
            let data = try! Data(contentsOf: URL(fileURLWithPath: p))
            return data.withUnsafeBytes { d.makeBuffer(bytes: $0.baseAddress!, length: data.count, options: .storageModeShared)! }
        }
        bufs["ln1"] = fbuf(m.ln1)
        bufs["ln2"] = fbuf(m.ln2)
        for (k, f) in m.rot { bufs["rot_" + k] = fbuf(f) }
        for (k, mt) in m.mats {
            bufs["tab_" + k] = fbuf(mt.tab)
            if let a = mt.lr_a { bufs["lra_" + k] = fbuf(a) }
            if let b = mt.lr_b { bufs["lrb_" + k] = fbuf(b) }
        }
        for (k, dn) in m.dense {
            let fp = dn.w.hasPrefix("/") ? dn.w : baseDir + "/" + dn.w
            if useI8, let w8 = dn.w8, let sc = dn.sc {
                let fp8 = w8.hasPrefix("/") ? w8 : baseDir + "/" + w8
                if FileManager.default.fileExists(atPath: fp8) {
                    bufs["w8_" + k] = fbuf(w8)
                    bufs["sc_" + k] = fbuf(sc)
                } else if FileManager.default.fileExists(atPath: fp) {
                    bufs["w_" + k] = fbuf(dn.w)
                }
            } else if FileManager.default.fileExists(atPath: fp) {
                bufs["w_" + k] = fbuf(dn.w)
            } else if let w8 = dn.w8, let sc = dn.sc {
                bufs["w8_" + k] = fbuf(w8)
                bufs["sc_" + k] = fbuf(sc)
            }
            if let a = dn.lr_a { bufs["lra_" + k] = fbuf(a) }
            if let b = dn.lr_b { bufs["lrb_" + k] = fbuf(b) }
        }
        for (k, f) in [("conv_w", m.conv_w), ("neg_a", m.neg_a), ("dt", m.dt), ("normw", m.normw), ("qn", m.qn), ("kn", m.kn)] {
            if let f { bufs[k] = fbuf(f) }
        }
        if m.kind == "gdn" {
            gdnSlots = (0..<nSlots).map { _ in SlotGDN(d) }
        } else {
            segsBySlot = Array(repeating: [], count: nSlots)
        }
    }
}

private var layers: [BL] = []
private var layerIndex: [Int: Int] = [:]
private var attnScratch: [SlotAttnScratch] = []
private var csAll: MTLBuffer!
private var pendingCommitCB: MTLCommandBuffer? = nil

// GPU clock keep-alive (holds P13 clock across ANE gaps; set V8B_KA_HOLD_MS=0 to disable)
private var kaHoldMs: Double = Double(ProcessInfo.processInfo.environment["V8B_KA_HOLD_MS"] ?? "60") ?? 60.0
private var kaQueue: MTLCommandQueue!
private var kaBuf: MTLBuffer!
private var kaPSO: MTLComputePipelineState!
private let kaIters: UInt32 = 20 * 91
private let kaN = 250
private let kaLock = NSLock()
private let kaSem = DispatchSemaphore(value: 0)
private var kaUntil = 0.0
private var kaRunning = false
private var kaThreadStarted = false

private func kaHold(_ ms: Double) {
    guard ms > 0 && kaQueue != nil else { return }
    kaLock.lock()
    if !kaThreadStarted {
        kaThreadStarted = true
        let th = Thread {
            while true {
                kaSem.wait()
                var prev: MTLCommandBuffer? = nil
                while true {
                    kaLock.lock()
                    if CACurrentMediaTime() >= kaUntil { kaRunning = false; kaLock.unlock(); break }
                    kaLock.unlock()
                    let cb = kaQueue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
                    e.setComputePipelineState(kaPSO); e.setBuffer(kaBuf, offset: 0, index: 0)
                    var n = kaIters; e.setBytes(&n, length: 4, index: 1)
                    for _ in 0..<kaN {
                        e.dispatchThreads(MTLSize(width: 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    }
                    e.endEncoding(); cb.commit()
                    prev?.waitUntilCompleted()
                    prev = cb
                }
                prev?.waitUntilCompleted()
            }
        }
        th.qualityOfService = .utility
        th.start()
    }
    kaUntil = max(kaUntil, CACurrentMediaTime() + ms * 1e-3)
    if !kaRunning { kaRunning = true; kaSem.signal() }
    kaLock.unlock()
}

private func waitPendingCommit() {
    if let cb = pendingCommitCB {
        cb.waitUntilCompleted()
        pendingCommitCB = nil
    }
}

// Shared activation scratch buffers (sized for TMAX = 64; active slice uses T_act in {16, 32, 64})
private var X, H32, H16, HQ16, BIG, Z, AB, QH, KH, VH, BETA, DEC, O, ON, ON16, KP, VP: MTLBuffer!
private var TR_A, TR16_A, TR_B, TR16_B, TR_C, TR16_C: MTLBuffer!
private var PART_A, PART_B, PART_C, PART8_K, PART8_V, RP: MTLBuffer!
private var X8A, XSA, X8B, XSB: MTLBuffer!

private func sbuf(_ n: Int) -> MTLBuffer {
    dev.makeBuffer(length: max(n, 16), options: .storageModeShared)!
}
private func pbuf(_ n: Int) -> MTLBuffer {
    dev.makeBuffer(length: max(n, 16), options: .storageModePrivate)!
}
private func sz(_ x: Int, _ y: Int = 1, _ z: Int = 1) -> MTLSize { MTLSize(width: x, height: y, depth: z) }

private func selectT(_ B: Int) -> Int {
    if forceT == 16 || forceT == 32 || forceT == 64 {
        if B * 8 <= forceT { return forceT }
    }
    if B * 8 <= 16 { return 16 }
    if B * 8 <= 32 { return 32 }
    return 64
}

private func getLibMix(_ T: Int) -> MTLLibrary {
    if let lib = libMixByT[T] { return lib }
    let src: String
    if T == 64 {
        src = kMainSrc + "\n" + kBatchSrc
    } else {
        src = kMainSrc.replacingOccurrences(of: "#define T 64", with: "#define T \(T)") + "\n" + kBatchSrc
    }
    let opts = MTLCompileOptions()
    opts.languageVersion = .version4_1
    let lib = try! dev.makeLibrary(source: src, options: opts)
    libMixByT[T] = lib
    return lib
}

private func pso(_ T: Int, _ name: String, bits: Int = 0, g: Int = 0, cin: Int = 0, acc: Bool? = nil, cd: Int = 2) -> MTLComputePipelineState {
    let key = "\(T)/\(name)/\(bits)/\(g)/\(cin)/\(String(describing: acc))/\(cd)"
    psoLock.lock()
    if let p = psoCache[key] { psoLock.unlock(); return p }
    let lib = getLibMix(T)
    psoLock.unlock()
    let fc = MTLFunctionConstantValues()
    var b = UInt32(bits), gg = UInt32(g), c = UInt32(cin), a = acc ?? false, cdv = UInt32(cd)
    if name.hasPrefix("lut_gemm") {
        fc.setConstantValue(&b, type: .uint, index: 0)
        fc.setConstantValue(&gg, type: .uint, index: 1)
        fc.setConstantValue(&c, type: .uint, index: 2)
        fc.setConstantValue(&a, type: .bool, index: 3)
        fc.setConstantValue(&cdv, type: .uint, index: 4)
    } else if name == "dense_gemm" {
        fc.setConstantValue(&a, type: .bool, index: 3)
    }
    let f = try! lib.makeFunction(name: name, constantValues: fc)
    let p = try! dev.makeComputePipelineState(function: f)
    psoLock.lock()
    psoCache[key] = p
    psoLock.unlock()
    return p
}

private func run(_ e: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, _ bs: [MTLBuffer?],
                 _ consts: [(Any, Int)] = [], grid: MTLSize, tg: MTLSize, groups: Bool = true,
                 bar: Bool = true) {
    e.setComputePipelineState(p)
    for (i, b) in bs.enumerated() where b != nil { e.setBuffer(b, offset: 0, index: i) }
    for (v, idx) in consts {
        if var u = v as? UInt32 { e.setBytes(&u, length: 4, index: idx) }
        else if var f = v as? Float { e.setBytes(&f, length: 4, index: idx) }
        else if var prm = v as? BatchSlotAttnPrm { e.setBytes(&prm, length: MemoryLayout<BatchSlotAttnPrm>.size, index: idx) }
        else if var dprm = v as? DecDPrm { e.setBytes(&dprm, length: MemoryLayout<DecDPrm>.size, index: idx) }
    }
    if groups { e.dispatchThreadgroups(grid, threadsPerThreadgroup: tg) }
    else { e.dispatchThreads(grid, threadsPerThreadgroup: tg) }
    if bar { e.memoryBarrier(scope: .buffers) }
}

private func splitCount(M: Int, K: Int) -> Int {
    var splits = max(1, min(32, 64 / max(1, M / 64)))
    while splits > 1 && (K % (splits * 64) != 0 || K / splits < 128) { splits -= 1 }
    return splits
}

private func dispatchDenseSplit(_ e: MTLComputeCommandEncoder, _ T: Int, _ w: MTLBuffer, _ x16: MTLBuffer, _ part: MTLBuffer,
                                M: Int, K: Int, bar: Bool = false) -> Int {
    let splits = splitCount(M: M, K: K)
    run(e, pso(T, "dense_splitk"), [w, x16, part], [(UInt32(M), 3), (UInt32(K), 4), (UInt32(K / splits), 5)],
        grid: sz(M / 64, splits), tg: sz(128), bar: bar)
    return splits
}

private func dispatchSplitReduce(_ e: MTLComputeCommandEncoder, _ T: Int, _ part: MTLBuffer, _ y: MTLBuffer,
                                 M: Int, splits: Int, mode: Int, y16: MTLBuffer? = nil, bar: Bool = false) {
    run(e, pso(T, "splitk_reduce"), [part, y, nil, nil, nil, y16 ?? y],
        [(UInt32(M * T), 2), (UInt32(splits), 3), (UInt32(mode), 4)],
        grid: sz(M * T), tg: sz(256), groups: false, bar: bar)
}

private func dispatchQuant8(_ e: MTLComputeCommandEncoder, _ T: Int, _ x16: MTLBuffer, _ x8: MTLBuffer, _ xs: MTLBuffer, C: Int, bar: Bool = false) {
    let tw = min(T, 32)
    run(e, pso(T, "quant8_blk_t"), [x16, x8, xs], grid: sz(C / 1024, T / tw), tg: sz(256), bar: bar)
}

private func dispatchLutMain(_ e: MTLComputeCommandEncoder, _ T: Int, _ l: BL, _ key: String,
                             _ x16: MTLBuffer, _ x8: MTLBuffer, _ xs: MTLBuffer, _ y: MTLBuffer,
                             acc: Bool = false, bar: Bool = false) {
    let m = l.m.mats[key]!
    let nsub = l.bufs["tab_" + key]!.length / 12
    if useI8 {
        let kname = "lut_gemm32_i8t" + i8tv
        let tm = i8tv.contains("m64") ? 64 : 32
        run(e, pso(T, kname, bits: m.bits, g: m.G, cin: m.cin, acc: acc, cd: m.cd),
            [kern[m.hwx], l.bufs["tab_" + key]!, x8, y, nil, xs], [(m.fmul, 4)],
            grid: sz(nsub / (tm / (m.cd * m.G))), tg: sz(128), bar: bar)
    } else if useLutC && (32 % (m.cd * m.G) == 0) && (nsub % (32 / (m.cd * m.G)) == 0) {
        run(e, pso(T, "lut_gemm32c", bits: m.bits, g: m.G, cin: m.cin, acc: acc, cd: m.cd),
            [kern[m.hwx], l.bufs["tab_" + key]!, x16, y], [(m.fmul, 4)],
            grid: sz(nsub / (32 / (m.cd * m.G))), tg: sz(128), bar: bar)
    } else {
        run(e, pso(T, "lut_gemm", bits: m.bits, g: m.G, cin: m.cin, acc: acc, cd: m.cd),
            [kern[m.hwx], l.bufs["tab_" + key]!, x16, y], [(m.fmul, 4)],
            grid: sz(nsub / (64 / (m.cd * m.G))), tg: sz(128), bar: bar)
    }
}

private func lowrankRank(_ l: BL, _ key: String, cin: Int) -> Int {
    guard let b = l.bufs["lrb_" + key], l.bufs["lra_" + key] != nil else { return 0 }
    return b.length / (cin * 2)
}

private func dispatchLowrankB(_ e: MTLComputeCommandEncoder, _ T: Int, _ l: BL, _ key: String,
                              _ x16: MTLBuffer, _ part: MTLBuffer, cin: Int) -> (Int, Int) {
    let r = lowrankRank(l, key, cin: cin)
    guard r > 0, let b = l.bufs["lrb_" + key] else { return (0, 0) }
    let splits = dispatchDenseSplit(e, T, b, x16, part, M: r, K: cin, bar: false)
    return (r, splits)
}

private func dispatchLowrankA(_ e: MTLComputeCommandEncoder, _ T: Int, _ l: BL, _ key: String,
                              _ tr16: MTLBuffer, _ y: MTLBuffer, cout: Int, r: Int, bar: Bool = false) {
    guard r > 0, let a = l.bufs["lra_" + key] else { return }
    run(e, pso(T, "dense_gemm", acc: true), [a, tr16, y], [(UInt32(cout), 3), (UInt32(r), 4)],
        grid: sz(cout / 64), tg: sz(128), bar: bar)
}

private func rotate(_ e: MTLComputeCommandEncoder, _ T: Int, _ l: BL, _ key: String, _ x: MTLBuffer, _ out: MTLBuffer, _ n: Int, bar: Bool = true) {
    if let s = l.bufs["rot_" + key] {
        run(e, pso(T, "fwht4"), [x, s, out], grid: sz(n / 1024, T / 4), tg: sz(512), bar: bar)
    } else {
        run(e, pso(T, "to_half"), [x, out], grid: sz(n * T), tg: sz(256), groups: false, bar: bar)
    }
}

@_cdecl("v8b_init")
public func v8b_init(
    _ manifestPath: UnsafePointer<CChar>,
    _ kernelsDir: UnsafePointer<CChar>,
    _ nSlots: Int32,
    _ lmaxIn: Int32
) -> Int32 {
    guard nSlots >= 1 && nSlots <= 8 else { return -1 }
    dev = MTLCreateSystemDefaultDevice()!
    cmdQ = dev.makeCommandQueue()!
    kaQueue = dev.makeCommandQueue()!
    kaBuf = dev.makeBuffer(length: 4096, options: .storageModePrivate)!
    let kaSrc = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void ka_spin(device float *o [[buffer(0)]], constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
        float a = float(i) * 1e-6f, b = 1.0001f, c = 0.9999f;
        for (uint j = 0; j < n; j++) { a = fma(a, b, c); b = fma(b, c, a); }
        if (a == 1234.5f) o[i & 1023] = b;
    }
    """
    let kaLib = try! dev.makeLibrary(source: kaSrc, options: MTLCompileOptions())
    kaPSO = try! dev.makeComputePipelineState(function: kaLib.makeFunction(name: "ka_spin")!)
    unwrappedPlaceholder = dev.makeBuffer(length: 16, options: .storageModeShared)!
    maxSlots = Int(nSlots)

    do {
        let mpath = String(cString: manifestPath)
        man = try JSONDecoder().decode(BManifest.self, from: Data(contentsOf: URL(fileURLWithPath: mpath)))
        Lmax = max(Int(lmaxIn), man.Lmax)

        let kdir = String(cString: kernelsDir)
        kMainSrc = try String(contentsOfFile: kdir + "/kernels.metal", encoding: .utf8)
        kBatchSrc = try String(contentsOfFile: kdir + "/kernels_batch.metal", encoding: .utf8)
        let kDec = try String(contentsOfFile: kdir + "/dec_kernels_tree.metal", encoding: .utf8)

        let opts = MTLCompileOptions()
        opts.languageVersion = .version4_1
        libDec = try dev.makeLibrary(source: kDec, options: opts)
        let afn = libDec.makeFunction(name: "dec_attn_r4") ?? libDec.makeFunction(name: "dec_attn")!
        decAttnPSO = try dev.makeComputePipelineState(function: afn)

        // Precompile T=16 (and T=64 for gdn_state_in/out) eagerly so first step has no shader stall
        _ = getLibMix(16)
        if maxSlots > 2 { _ = getLibMix(32) }
        if maxSlots > 4 || forceT == 64 { _ = getLibMix(64) }
    } catch {
        print("v8b_init error: \(error)")
        return -2
    }

    // Zero-copy mmap HWX weight segments
    kern = man.hwx.map { h in
        let page = Int(getpagesize())
        let size = (h.size + page - 1) / page * page
        let fd = open(h.path, O_RDONLY)
        precondition(fd >= 0, "v8b_init: open \(h.path)")
        let p = mmap(nil, size, PROT_READ, MAP_SHARED, fd, off_t(h.off))
        close(fd)
        precondition(p != MAP_FAILED, "v8b_init: mmap \(h.path)")
        return dev.makeBuffer(bytesNoCopy: p!, length: size, options: .storageModeShared, deallocator: nil)!
    }

    layers = man.layers.map { BL($0, dev, maxSlots, man.dir) }
    layerIndex = Dictionary(uniqueKeysWithValues: layers.enumerated().map { ($1.m.i, $0) })
    attnScratch = (0..<maxSlots).map { _ in SlotAttnScratch(dev, lmax: Lmax) }

    // Precompute full RoPE table [Lmax][64][2] float32 in double precision
    let ropeTheta = Double(ProcessInfo.processInfo.environment["ROPE_THETA"] ?? "10000000")!
    let ropeInv = (0..<32).map { 1.0 / pow(ropeTheta, Double(2 * $0) / 64.0) }
    csAll = sbuf(Lmax * 64 * 2 * 4)
    let csp = csAll.contents().bindMemory(to: Float.self, capacity: Lmax * 128)
    for pos in 0..<Lmax {
        for d in 0..<64 {
            let a = Double(pos) * ropeInv[d % 32]
            csp[(pos * 64 + d) * 2] = Float(cos(a))
            csp[(pos * 64 + d) * 2 + 1] = Float(sin(a))
        }
    }

    // Shared activation scratch (sized for TMAX = 64)
    X = pbuf(HID * TMAX * 4); H32 = pbuf(HID * TMAX * 4); H16 = pbuf(HID * TMAX * 2); HQ16 = pbuf(HID * TMAX * 2)
    BIG = pbuf(12288 * TMAX * 4); Z = pbuf(6144 * TMAX * 4); AB = pbuf(128 * TMAX * 4)
    QH = pbuf(16 * TMAX * 128 * 4); KH = pbuf(16 * TMAX * 128 * 4); VH = pbuf(48 * TMAX * 128 * 4)
    BETA = pbuf(48 * TMAX * 4); DEC = pbuf(48 * TMAX * 4)
    O = pbuf(48 * TMAX * 128 * 4); ON = pbuf(6144 * TMAX * 4); ON16 = pbuf(6144 * TMAX * 2)
    KP = pbuf(1024 * TMAX * 4); VP = pbuf(1024 * TMAX * 4)
    TR_A = pbuf(LRMAX * TMAX * 4); TR16_A = pbuf(LRMAX * TMAX * 2)
    TR_B = pbuf(LRMAX * TMAX * 4); TR16_B = pbuf(LRMAX * TMAX * 2)
    TR_C = pbuf(LRMAX * TMAX * 4); TR16_C = pbuf(LRMAX * TMAX * 2)
    PART_A = pbuf(4 * 1024 * 1024); PART_B = pbuf(4 * 1024 * 1024); PART_C = pbuf(4 * 1024 * 1024)
    PART8_K = pbuf(5 * 1024 * TMAX * 4); PART8_V = pbuf(5 * 1024 * TMAX * 4)
    RP = pbuf(16 * TMAX * 4)
    X8A = pbuf(HID * TMAX); XSA = pbuf((HID / 1024) * TMAX * 4)
    X8B = pbuf(6144 * TMAX); XSB = pbuf((6144 / 1024) * TMAX * 4)

    return Int32(layers.count)
}

@_cdecl("v8b_wrap")
public func v8b_wrap(_ p: UnsafeMutableRawPointer, _ n: Int) -> Int32 {
    let page = Int(getpagesize())
    guard Int(bitPattern: p) % page == 0,
          let b = dev.makeBuffer(bytesNoCopy: p, length: (n + page - 1) / page * page,
                                 options: .storageModeShared, deallocator: nil) else { return -1 }
    wrapped.append(b)
    return Int32(wrapped.count - 1)
}

private func clearPrepped() {
    encodeQ.sync {
        nextLayerCB = nil
        nextLayerKey = nil
    }
}

@_cdecl("v8b_unwrap")
public func v8b_unwrap(_ h: Int32) -> Int32 {
    clearPrepped()
    guard h >= 0 && Int(h) < wrapped.count else { return -1 }
    wrapped[Int(h)] = unwrappedPlaceholder
    return 0
}

@_cdecl("v8b_kv8_clear")
public func v8b_kv8_clear(_ slot: Int32, _ layer: Int32) -> Int32 {
    clearPrepped()
    guard slot >= 0 && Int(slot) < maxSlots, let idx = layerIndex[Int(layer)], layers[idx].m.kind != "gdn" else { return -1 }
    layers[idx].segsBySlot[Int(slot)] = []
    return 0
}

@_cdecl("v8b_kv8_seg")
public func v8b_kv8_seg(_ slot: Int32, _ layer: Int32, _ start: Int32, _ rows: Int32,
                        _ k: Int32, _ ks: Int32, _ v: Int32, _ vs: Int32) -> Int32 {
    clearPrepped()
    guard slot >= 0 && Int(slot) < maxSlots, let idx = layerIndex[Int(layer)], layers[idx].m.kind != "gdn" else { return -1 }
    let l = layers[idx]
    var segs = l.segsBySlot[Int(slot)]
    segs.removeAll { $0.start == Int(start) }
    segs.append(BSeg(start: Int(start), rows: Int(rows),
                     k: wrapped[Int(k)], ks: wrapped[Int(ks)], v: wrapped[Int(v)], vs: wrapped[Int(vs)]))
    segs.sort { $0.start < $1.start }
    guard segs.count <= 5 else { return -2 }
    l.segsBySlot[Int(slot)] = segs
    return Int32(segs.count)
}

@_cdecl("v8b_state_in")
public func v8b_state_in(_ slot: Int32, _ n: Int32, _ lay: UnsafePointer<Int32>,
                         _ hc: UnsafePointer<Int32>, _ hr: UnsafePointer<Int32>) -> Double {
    guard slot >= 0 && Int(slot) < maxSlots else { return -1 }
    let cb = cmdQ.makeCommandBuffer()!, ce = cb.makeComputeCommandEncoder()!
    let p = pso(16, "gdn_state_in")
    for i in 0..<Int(n) {
        guard let k = layerIndex[Int(lay[i])], layers[k].m.kind == "gdn" else { return -2 }
        let g = layers[k].gdnSlots[Int(slot)]
        ce.setComputePipelineState(p)
        ce.setBuffer(g.S, offset: 0, index: 0)
        ce.setBuffer(g.CS, offset: 0, index: 1)
        ce.setBuffer(wrapped[Int(hc[i])], offset: 0, index: 2)
        ce.setBuffer(wrapped[Int(hr[i])], offset: 0, index: 3)
        ce.dispatchThreads(sz(3 * 10240 + 48 * 16384), threadsPerThreadgroup: sz(256))
    }
    ce.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return cb.error != nil ? -3 : (cb.gpuEndTime - cb.gpuStartTime) * 1e3
}

@_cdecl("v8b_state_out")
public func v8b_state_out(_ slot: Int32, _ n: Int32, _ lay: UnsafePointer<Int32>,
                          _ hc: UnsafePointer<Int32>, _ hr: UnsafePointer<Int32>, _ hp: UnsafePointer<Int32>,
                          _ nconv: Int32, _ npend: Int32) -> Double {
    waitPendingCommit()
    guard slot >= 0 && Int(slot) < maxSlots else { return -1 }
    let cb = cmdQ.makeCommandBuffer()!, ce = cb.makeComputeCommandEncoder()!
    let p = pso(16, "gdn_state_out")
    var cnt = SIMD4<UInt32>(UInt32(nconv), 48 * 16384, UInt32(npend), 0)
    for i in 0..<Int(n) {
        guard let k = layerIndex[Int(lay[i])], layers[k].m.kind == "gdn" else { return -2 }
        let g = layers[k].gdnSlots[Int(slot)]
        ce.setComputePipelineState(p)
        ce.setBuffer(g.S, offset: 0, index: 0)
        ce.setBuffer(g.CS, offset: 0, index: 1)
        ce.setBuffer(wrapped[Int(hc[i])], offset: 0, index: 2)
        ce.setBuffer(wrapped[Int(hr[i])], offset: 0, index: 3)
        ce.setBuffer(wrapped[Int(hp[i])], offset: 0, index: 4)
        ce.setBytes(&cnt, length: 16, index: 5)
        ce.dispatchThreads(sz(Int(nconv) + 48 * 16384 + Int(npend)), threadsPerThreadgroup: sz(256))
    }
    ce.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return cb.error != nil ? -3 : (cb.gpuEndTime - cb.gpuStartTime) * 1e3
}

@_cdecl("v8b_commit_slot")
public func v8b_commit_slot(_ slot: Int32, _ nGdn: Int32, _ gdnLayers: UnsafePointer<Int32>, _ kAccepted: Int32) -> Double {
    waitPendingCommit()
    guard slot >= 0 && Int(slot) < maxSlots && kAccepted >= 0 && kAccepted <= 8 else { return -1 }
    if kAccepted == 0 { return 0.0 }
    let cb = cmdQ.makeCommandBuffer()!, ce = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
    let pConv = pso(16, "gdn_commit_conv_slot")
    let pRec = pso(16, "gdn_commit_rec_slot")
    var kU = UInt32(kAccepted)
    for i in 0..<Int(nGdn) {
        guard let idx = layerIndex[Int(gdnLayers[i])], layers[idx].m.kind == "gdn" else { return -2 }
        let g = layers[idx].gdnSlots[Int(slot)]
        ce.setComputePipelineState(pConv)
        ce.setBuffer(g.CS, offset: 0, index: 0)
        ce.setBuffer(g.candQKV, offset: 0, index: 1)
        ce.setBytes(&kU, length: 4, index: 2)
        ce.dispatchThreads(sz(10240), threadsPerThreadgroup: sz(256))

        ce.setComputePipelineState(pRec)
        ce.setBuffer(g.S, offset: 0, index: 0)
        ce.setBuffer(g.tapeK, offset: 0, index: 1)
        ce.setBuffer(g.tapeV, offset: 0, index: 2)
        ce.setBuffer(g.tapeG, offset: 0, index: 3)
        ce.setBuffer(g.tapeB, offset: 0, index: 4)
        ce.setBytes(&kU, length: 4, index: 5)
        ce.dispatchThreadgroups(sz(48, 4), threadsPerThreadgroup: sz(128))
    }
    ce.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return cb.error != nil ? -3 : (cb.gpuEndTime - cb.gpuStartTime) * 1e3
}

/// Async batched GDN commit across all B slots in ONE concurrent Metal command buffer (overlaps next cycle's DFlash2!).
@_cdecl("v8b_commit_batch_async")
public func v8b_commit_batch_async(
    _ nSlots: Int32,
    _ slotIds: UnsafePointer<Int32>,
    _ kAccepted: UnsafePointer<Int32>,
    _ nGdn: Int32,
    _ gdnLayers: UnsafePointer<Int32>
) -> Int32 {
    waitPendingCommit()
    let B = Int(nSlots)
    guard B >= 1 && B <= maxSlots else { return -1 }
    if kaHoldMs > 0 { kaHold(kaHoldMs) }
    let cb = cmdQ.makeCommandBuffer()!, ce = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
    let pConv = pso(16, "gdn_commit_conv_slot")
    let pRec = pso(16, "gdn_commit_rec_slot")
    for b in 0..<B {
        let sid = Int(slotIds[b])
        let kVal = Int(kAccepted[b])
        guard sid >= 0 && sid < maxSlots && kVal >= 0 && kVal <= 8 else { ce.endEncoding(); return -2 }
        if kVal == 0 { continue }
        var kU = UInt32(kVal)
        for i in 0..<Int(nGdn) {
            guard let idx = layerIndex[Int(gdnLayers[i])], layers[idx].m.kind == "gdn" else { ce.endEncoding(); return -3 }
            let g = layers[idx].gdnSlots[sid]
            ce.setComputePipelineState(pConv)
            ce.setBuffer(g.CS, offset: 0, index: 0)
            ce.setBuffer(g.candQKV, offset: 0, index: 1)
            ce.setBytes(&kU, length: 4, index: 2)
            ce.dispatchThreads(sz(10240), threadsPerThreadgroup: sz(256))

            ce.setComputePipelineState(pRec)
            ce.setBuffer(g.S, offset: 0, index: 0)
            ce.setBuffer(g.tapeK, offset: 0, index: 1)
            ce.setBuffer(g.tapeV, offset: 0, index: 2)
            ce.setBuffer(g.tapeG, offset: 0, index: 3)
            ce.setBuffer(g.tapeB, offset: 0, index: 4)
            ce.setBytes(&kU, length: 4, index: 5)
            ce.dispatchThreadgroups(sz(48, 4), threadsPerThreadgroup: sz(128))
        }
    }
    ce.endEncoding()
    cb.commit()
    pendingCommitCB = cb
    return 0
}

private func encodeMixLayer(
    _ layer: Int,
    _ B: Int,
    _ sids: [Int],
    _ p0Arr: [Int],
    _ inH: Int,
    _ outH: Int
) -> (MTLCommandBuffer?, Int32) {
    guard B >= 1 && B <= maxSlots && B * 8 <= TMAX, let idx = layerIndex[layer] else { return (nil, -1) }
    let T = selectT(B)
    let l = layers[idx]
    let eps = man.eps
    let cb = cmdQ.makeCommandBuffer()!
    let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!

    // 1. Gather active T columns from ANE [5120][64] fp16 -> packed X [5120][T] fp32 + RMSNorm + mix_in Hadamard
    if T == 64 {
        run(e, pso(T, "from_half"), [wrapped[inH], X], grid: sz(HID * T), tg: sz(256), groups: false)
    } else {
        run(e, pso(T, "from_half_strided"), [wrapped[inH], X], grid: sz(HID * T), tg: sz(256), groups: false)
    }
    run(e, pso(T, "rms_partial"), [X, RP], grid: sz(HID / 320), tg: sz(256))
    if let s = l.bufs["rot_mix_in"] {
        run(e, pso(T, "rms_fwht4"), [X, l.bufs["ln1"]!, s, HQ16, H16, RP], [(UInt32(HID), 6), (eps, 7)],
            grid: sz(HID / 1024, T / 4), tg: sz(512))
    } else {
        run(e, pso(T, "rms_apply"), [X, l.bufs["ln1"]!, H32, H16, RP], [(UInt32(HID), 5), (eps, 6)],
            grid: sz(HID * T), tg: sz(256), groups: false)
        rotate(e, T, l, "mix_in", H32, HQ16, HID)
    }

    if l.m.kind == "gdn" {
        let mqkv = l.m.mats["qkv"]!
        let mz = l.m.mats["z"]!
        let mab = l.m.dense["ab"]!
        let mout = l.m.mats["out"]!

        // 2a. Parallel: quant8(HQ16) + ab_splitk + qkv.lr_b + z.lr_b
        if useI8 {
            dispatchQuant8(e, T, HQ16, X8A, XSA, C: HID, bar: false)
        }
        let abSplits = dispatchDenseSplit(e, T, l.bufs["w_ab"]!, H16, PART_A, M: mab.cout, K: mab.cin, bar: false)
        let (rqkv, sqkv) = dispatchLowrankB(e, T, l, "qkv", HQ16, PART_B, cin: mqkv.cin)
        let (rz, sz_) = dispatchLowrankB(e, T, l, "z", HQ16, PART_C, cin: mz.cin)
        e.memoryBarrier(scope: .buffers)

        // 2b. Parallel: reduce(ab, qkv.lr_b, z.lr_b) + main LUT GEMM(qkv -> BIG) + main LUT GEMM(z -> Z)
        dispatchSplitReduce(e, T, PART_A, AB, M: mab.cout, splits: abSplits, mode: 0, bar: false)
        if rqkv > 0 { dispatchSplitReduce(e, T, PART_B, TR_A, M: rqkv, splits: sqkv, mode: 2, y16: TR16_A, bar: false) }
        if rz > 0 { dispatchSplitReduce(e, T, PART_C, TR_B, M: rz, splits: sz_, mode: 2, y16: TR16_B, bar: false) }
        dispatchLutMain(e, T, l, "qkv", HQ16, X8A, XSA, BIG, acc: false, bar: false)
        dispatchLutMain(e, T, l, "z", HQ16, X8A, XSA, Z, acc: false, bar: false)
        e.memoryBarrier(scope: .buffers)

        // 2c. Parallel: qkv.lr_a (+= BIG) + z.lr_a (+= Z) + gdn_gates(AB -> BETA, DEC)
        dispatchLowrankA(e, T, l, "qkv", TR16_A, BIG, cout: mqkv.cout, r: rqkv, bar: false)
        dispatchLowrankA(e, T, l, "z", TR16_B, Z, cout: mz.cout, r: rz, bar: false)
        run(e, pso(T, "gdn_gates"), [AB, l.bufs["dt"]!, l.bufs["neg_a"]!, BETA, DEC],
            grid: sz(48, T), tg: sz(48, 1), groups: false, bar: false)
        e.memoryBarrier(scope: .buffers)

        // 2d. Parallel across all B slots: gdn_conv_qkv_slot -> barrier -> gdn_rec_slot -> barrier
        for b in 0..<B {
            let sid = sids[b]
            let g = l.gdnSlots[sid]
            let row0 = UInt32(b * 8)
            run(e, pso(T, "gdn_conv_qkv_slot"), [BIG, g.CS, l.bufs["conv_w"]!, g.candQKV, QH, KH, VH],
                [(row0, 7)], grid: sz(80, 8), tg: sz(128), bar: false)
        }
        e.memoryBarrier(scope: .buffers)

        for b in 0..<B {
            let sid = sids[b]
            let g = l.gdnSlots[sid]
            let row0 = UInt32(b * 8)
            run(e, pso(T, "gdn_rec_slot"), [QH, KH, VH, DEC, BETA, g.S, O, g.tapeK, g.tapeV, g.tapeG, g.tapeB],
                [(row0, 11)], grid: sz(48, 4), tg: sz(128), bar: false)
        }
        e.memoryBarrier(scope: .buffers)

        // 2e. Batched gated RMSNorm + mix_out rotation
        if let s = l.bufs["rot_mix_out"] {
            run(e, pso(T, "gdn_norm_fwht4"), [O, Z, l.bufs["normw"]!, s, ON16], [(eps, 5)],
                grid: sz(6144 / 1024, T / 4), tg: sz(512))
        } else {
            run(e, pso(T, "gdn_norm"), [O, Z, l.bufs["normw"]!, ON], [(eps, 4)], grid: sz(48, T), tg: sz(128))
            rotate(e, T, l, "mix_out", ON, ON16, 6144)
        }

        // 2f. Parallel: quant8(ON16) + out.lr_b -> barrier -> reduce(out.lr_b) + out LUT (+= X) -> barrier -> out.lr_a (+= X)
        if useI8 {
            dispatchQuant8(e, T, ON16, X8B, XSB, C: 6144, bar: false)
        }
        let (rout, sout) = dispatchLowrankB(e, T, l, "out", ON16, PART_A, cin: mout.cin)
        e.memoryBarrier(scope: .buffers)

        if rout > 0 { dispatchSplitReduce(e, T, PART_A, TR_A, M: rout, splits: sout, mode: 2, y16: TR16_A, bar: false) }
        dispatchLutMain(e, T, l, "out", ON16, X8B, XSB, X, acc: true, bar: false)
        e.memoryBarrier(scope: .buffers)

        if rout > 0 {
            dispatchLowrankA(e, T, l, "out", TR16_A, X, cout: mout.cout, r: rout, bar: true)
        }
    } else {
        let mq = l.m.mats["q"]!
        let dk = l.m.dense["k"]!
        let dv = l.m.dense["v"]!
        let mo = l.m.mats["o"]!

        // 3a. Parallel: quant8(HQ16) + q.lr_b + k.lr_b + v.lr_b
        let kIsI8 = l.bufs["w8_k"] != nil
        let vIsI8 = l.bufs["w8_v"] != nil
        if useI8 || kIsI8 || vIsI8 {
            dispatchQuant8(e, T, HQ16, X8A, XSA, C: HID, bar: false)
        }
        let (rq, sq) = dispatchLowrankB(e, T, l, "q", HQ16, PART_A, cin: mq.cin)
        let (rk, sk) = dispatchLowrankB(e, T, l, "k", HQ16, PART_B, cin: dk.cin)
        let (rv, sv) = dispatchLowrankB(e, T, l, "v", HQ16, PART_C, cin: dv.cin)
        e.memoryBarrier(scope: .buffers)

        // 3b. Parallel: reduce(q/k/v lr_b) + q LUT + k dense(I8 or FP16) + v dense(I8 or FP16)
        if rq > 0 { dispatchSplitReduce(e, T, PART_A, TR_A, M: rq, splits: sq, mode: 2, y16: TR16_A, bar: false) }
        if rk > 0 { dispatchSplitReduce(e, T, PART_B, TR_B, M: rk, splits: sk, mode: 2, y16: TR16_B, bar: false) }
        if rv > 0 { dispatchSplitReduce(e, T, PART_C, TR_C, M: rv, splits: sv, mode: 2, y16: TR16_C, bar: false) }
        dispatchLutMain(e, T, l, "q", HQ16, X8A, XSA, BIG, acc: false, bar: false)
        var kSplits = 0, vSplits = 0
        if kIsI8 {
            run(e, pso(T, "dense_i8_splitk"), [l.bufs["w8_k"]!, X8A, PART8_K, l.bufs["sc_k"]!, XSA],
                [(UInt32(dk.cout), 5), (UInt32(dk.cin), 6)],
                grid: sz(dk.cout / 32, dk.cin / 1024), tg: sz(128), bar: false)
            kSplits = dk.cin / 1024
        } else {
            kSplits = dispatchDenseSplit(e, T, l.bufs["w_k"]!, HQ16, PART8_K, M: dk.cout, K: dk.cin, bar: false)
        }
        if vIsI8 {
            run(e, pso(T, "dense_i8_splitk"), [l.bufs["w8_v"]!, X8A, PART8_V, l.bufs["sc_v"]!, XSA],
                [(UInt32(dv.cout), 5), (UInt32(dv.cin), 6)],
                grid: sz(dv.cout / 32, dv.cin / 1024), tg: sz(128), bar: false)
            vSplits = dv.cin / 1024
        } else {
            vSplits = dispatchDenseSplit(e, T, l.bufs["w_v"]!, HQ16, PART8_V, M: dv.cout, K: dv.cin, bar: false)
        }
        e.memoryBarrier(scope: .buffers)

        // 3c. Parallel: reduce(k -> KP, v -> VP) + q.lr_a (+= BIG)
        dispatchSplitReduce(e, T, PART8_K, KP, M: dk.cout, splits: kSplits, mode: 0, bar: false)
        dispatchSplitReduce(e, T, PART8_V, VP, M: dv.cout, splits: vSplits, mode: 0, bar: false)
        dispatchLowrankA(e, T, l, "q", TR16_A, BIG, cout: mq.cout, r: rq, bar: false)
        e.memoryBarrier(scope: .buffers)

        // 3d. Parallel: k.lr_a (+= KP) + v.lr_a (+= VP)
        if rk > 0 || rv > 0 {
            dispatchLowrankA(e, T, l, "k", TR16_B, KP, cout: dk.cout, r: rk, bar: false)
            dispatchLowrankA(e, T, l, "v", TR16_C, VP, cout: dv.cout, r: rv, bar: false)
            e.memoryBarrier(scope: .buffers)
        }

        // Prepare per-slot segment descriptors
        var slotParams: [(Int, BatchSlotAttnPrm, DecDPrm, [BSeg], SlotAttnScratch)] = []
        for b in 0..<B {
            let sid = sids[b]
            let p0 = p0Arr[b]
            let segs = l.segsBySlot[sid]
            guard !segs.isEmpty else { e.endEncoding(); return (nil, -3) }
            let n = p0 + 8
            guard let last = segs.last, n <= last.start + last.rows else { e.endEncoding(); return (nil, -4) }
            var s5 = [UInt32](repeating: 0, count: 5), r5 = [UInt32](repeating: 0, count: 5)
            for (i, seg) in segs.enumerated() { s5[i] = UInt32(seg.start); r5[i] = UInt32(seg.rows) }
            let nc = UInt32((n - segs[0].start + CK - 1) / CK)
            let sb = (0..<5).map { segs[min($0, segs.count - 1)] }
            let sc = attnScratch[sid]
            let aprm = BatchSlotAttnPrm(
                n: UInt32(n), p0: UInt32(p0), ck: UInt32(CK), nc: nc,
                start: (s5[0], s5[1], s5[2], s5[3], s5[4]),
                rows: (r5[0], r5[1], r5[2], r5[3], r5[4]),
                row0: UInt32(b * 8), pad: 0
            )
            let dprm = DecDPrm(
                n: UInt32(n), p0: UInt32(p0), ck: UInt32(CK), nc: nc,
                start: (s5[0], s5[1], s5[2], s5[3], s5[4]),
                rows: (r5[0], r5[1], r5[2], r5[3], r5[4]),
                am0: 0, am1: 0
            )
            slotParams.append((sid, aprm, dprm, sb, sc))
        }

        // 3e. Parallel across all B slots: attn_prep_slot -> dec_attn_r4 -> dec_combine_gate_batch
        for (_, aprm, _, sb, sc) in slotParams {
            var prepBufs: [MTLBuffer?] = [BIG, KP, VP, l.bufs["qn"]!, l.bufs["kn"]!, csAll, sc.Q8, sc.QS]
            for i in 0..<5 { prepBufs.append(sb[i].k) }
            for i in 0..<5 { prepBufs.append(sb[i].ks) }
            for i in 0..<5 { prepBufs.append(sb[i].v) }
            for i in 0..<5 { prepBufs.append(sb[i].vs) }
            run(e, pso(T, "attn_prep_slot"), prepBufs, [(aprm, 28), (eps, 29)], grid: sz(32, 8), tg: sz(256), bar: false)
        }
        e.memoryBarrier(scope: .buffers)

        for (_, _, dprm, sb, sc) in slotParams {
            var attnBufs: [MTLBuffer?] = [sc.Q8, sc.QS]
            for i in 0..<5 { attnBufs.append(sb[i].k) }
            for i in 0..<5 { attnBufs.append(sb[i].ks) }
            for i in 0..<5 { attnBufs.append(sb[i].v) }
            for i in 0..<5 { attnBufs.append(sb[i].vs) }
            attnBufs.append(sc.OP); attnBufs.append(sc.MP); attnBufs.append(sc.LP)
            run(e, decAttnPSO, attnBufs, [(dprm, 25)], grid: sz(Int(dprm.nc), 3, 4), tg: sz(128), bar: false)
        }
        e.memoryBarrier(scope: .buffers)

        for (_, aprm, _, _, sc) in slotParams {
            run(e, pso(T, "dec_combine_gate_batch"), [sc.OP, sc.MP, sc.LP, BIG, ON], [(aprm, 5)],
                grid: sz(256, 48, 4), tg: sz(256), groups: false, bar: false)
        }
        e.memoryBarrier(scope: .buffers)

        // 3f. mix_out rotation + o projection (+ residual into X)
        rotate(e, T, l, "mix_out", ON, ON16, 6144, bar: true)
        if useI8 {
            dispatchQuant8(e, T, ON16, X8B, XSB, C: 6144, bar: false)
        }
        let (ro, so) = dispatchLowrankB(e, T, l, "o", ON16, PART_A, cin: mo.cin)
        e.memoryBarrier(scope: .buffers)

        if ro > 0 { dispatchSplitReduce(e, T, PART_A, TR_A, M: ro, splits: so, mode: 2, y16: TR16_A, bar: false) }
        dispatchLutMain(e, T, l, "o", ON16, X8B, XSB, X, acc: true, bar: false)
        e.memoryBarrier(scope: .buffers)

        if ro > 0 {
            dispatchLowrankA(e, T, l, "o", TR16_A, X, cout: mo.cout, r: ro, bar: true)
        }
    }

    // 4. Scatter active T columns back into ANE ffn_L [5120][64] fp16 IOSurface
    if T == 64 {
        run(e, pso(T, "to_half"), [X, wrapped[outH]], grid: sz(HID * T), tg: sz(256), groups: false, bar: false)
    } else {
        run(e, pso(T, "to_half_strided"), [X, wrapped[outH]], grid: sz(HID * T), tg: sz(256), groups: false, bar: false)
    }
    e.endEncoding()
    return (cb, 0)
}

/// Run layer `layer`'s mixer across `nSlots` active slots (each 8 verify rows packed at rows 8*b .. 8*b+7 of T_act).
/// Pre-encodes layer+1 asynchronously on `encodeQ` while layer runs on GPU and ffn_L runs on ANE!
@_cdecl("v8b_mix_layer")
public func v8b_mix_layer(
    _ layer: Int32,
    _ nSlots: Int32,
    _ slotIds: UnsafePointer<Int32>,
    _ p0s: UnsafePointer<Int32>,
    _ inH: Int32,
    _ outH: Int32
) -> Double {
    waitPendingCommit()
    if layer == 0 && kaHoldMs > 0 { kaHold(max(kaHoldMs, 220.0)) }
    let L = Int(layer), B = Int(nSlots), iH = Int(inH), oH = Int(outH)
    guard B >= 1 && B <= maxSlots && B * 8 <= TMAX, layerIndex[L] != nil else { return -1 }
    var sids = [Int](repeating: 0, count: B)
    var p0Arr = [Int](repeating: 0, count: B)
    for b in 0..<B { sids[b] = Int(slotIds[b]); p0Arr[b] = Int(p0s[b]) }

    var cb: MTLCommandBuffer? = nil
    encodeQ.sync {
        if let k = nextLayerKey, let pre = nextLayerCB,
           k.0 == L && k.1 == B && k.2 == sids && k.3 == p0Arr && k.4 == iH && k.5 == oH {
            cb = pre
        }
        nextLayerCB = nil
        nextLayerKey = nil
    }
    if cb == nil {
        let (encoded, rc) = encodeMixLayer(L, B, sids, p0Arr, iH, oH)
        guard let c = encoded else { return Double(rc) }
        cb = c
    }

    // Commit layer L immediately, then pre-encode layer L+1 asynchronously while GPU + ANE ffn_L run!
    cb!.commit()
    let nextL = L + 1
    if layerIndex[nextL] != nil {
        encodeQ.async {
            let (enc, rc) = encodeMixLayer(nextL, B, sids, p0Arr, iH, oH)
            if rc == 0, let c = enc {
                nextLayerCB = c
                nextLayerKey = (nextL, B, sids, p0Arr, iH, oH)
            }
        }
    }
    cb!.waitUntilCompleted()
    return cb!.error != nil ? -5 : (cb!.gpuEndTime - cb!.gpuStartTime) * 1e3
}
