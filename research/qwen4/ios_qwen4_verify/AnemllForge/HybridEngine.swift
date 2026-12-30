import CoreAI
import CryptoKit
import Darwin
import Foundation
import IOSurface
import Metal
#if os(iOS)
import UIKit
#endif
import os

// MARK: - Standalone Hybrid CoreAI ANE (Mode-2 INT8 h19p, T=6 MTP5, p128) + Metal 4 NAX MoE + F_NOCACHE SSD Engine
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

func hybridCompressedMemMBPublic() -> (nowMB: Double, lifetimeMB: Double) {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    guard kr == KERN_SUCCESS else { return (-1.0, -1.0) }
    return (Double(info.compressed) / 1e6, Double(info.compressed_lifetime) / 1e6)
}

func hybridAvailMemMBPublic() -> Double {
    PlatformMemory.availableMemoryMB()
}

// MARK: - Experiment B: pressure-aware auto RAM ceiling at boot (opt-in: Q4H_AUTO_RAM_CEIL=1)

struct AutoRamCeilInfo: Sendable {
    let configuredMiB: Int
    let appliedMiB: Int
    let availableMB: Double          // legacy free+inactive+purgeable figure (decimal MB), kept for compatibility
    let availablePressureMiB: Double // pressure-aware engine-available figure (MiB)
    let headroomMB: Double
    let targetTotalRamGB: Double
    let clamped: Bool
    let floorHit: Bool
    let physicalMiB: Double
    let freeMiB: Double
    let speculativeMiB: Double
    let activeMiB: Double
    let inactiveMiB: Double
    let wiredMiB: Double
    let purgeableMiB: Double
    let compressorMiB: Double
    let internalMiB: Double
    let swapUsedMiB: Double
    let pressureLevel: Int32
}

private let autoRamCeilLock = NSLock()
nonisolated(unsafe) private var g_autoRamCeilInfo: AutoRamCeilInfo?

/// Snapshot of the last boot-time auto RAM ceiling decision (nil when the env gate is off).
func hybridAutoRamCeilInfo() -> AutoRamCeilInfo? {
    autoRamCeilLock.withLock { g_autoRamCeilInfo }
}

/// Pressure-aware system memory snapshot in MiB (page counts from host_statistics64 HOST_VM_INFO64,
/// physical RAM from hw.memsize, swap from vm.swapusage, pressure level from kern.memorystatus_vm_pressure_level).
/// Why not free+inactive+purgeable ("avail_mb")? Anonymous hogs land in inactive/active pages and stay
/// "reclaimable" under that formula unless the OS swaps/compresses them, so a 10 GiB hog still reported
/// ~6.3 GB avail. Anonymous resident pages are tracked by internal_page_count; physical memory actually
/// consumed by anonymous memory = internal_page_count + compressor_page_count (compressed anon) + wire_count.
/// Pressure-aware engine-available therefore = physical - wired - compressor - internal (file-backed cache
/// pages in active/inactive are reclaimable and deliberately treated as available). Swap used and the kernel
/// pressure level are recorded; sustained swapping cannot be mistaken for free RAM because the hog's resident
/// or compressed footprint is subtracted directly.
struct AutoRamPressureSnapshot: Sendable {
    let physicalMiB: Double
    let freeMiB: Double
    let speculativeMiB: Double
    let activeMiB: Double
    let inactiveMiB: Double
    let wiredMiB: Double
    let purgeableMiB: Double
    let compressorMiB: Double
    let internalMiB: Double
    let swapTotalMiB: Double
    let swapUsedMiB: Double
    let pressureLevel: Int32
    var availablePressureMiB: Double {
        max(0.0, physicalMiB - wiredMiB - compressorMiB - internalMiB)
    }
}

func hybridPressureSnapshot() -> AutoRamPressureSnapshot {
    let physicalMiB: Double = {
        var bytes: UInt64 = 0
        var sz = MemoryLayout<UInt64>.size
        if sysctlbyname("hw.memsize", &bytes, &sz, nil, 0) == 0, bytes > 0 {
            return Double(bytes) / 1_048_576.0
        }
        return Double(ProcessInfo.processInfo.physicalMemory) / 1_048_576.0
    }()
    var vm = vm_statistics64_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
    let kr = withUnsafeMutablePointer(to: &vm) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
        }
    }
    let pageMiB = kr == KERN_SUCCESS ? Double(vm_kernel_page_size) / 1_048_576.0 : 0.0
    func p(_ v: UInt32) -> Double { Double(v) * pageMiB }
    var swapTotalMiB = 0.0
    var swapUsedMiB = 0.0
    var xsu = xsw_usage()
    var xsz = MemoryLayout<xsw_usage>.size
    if sysctlbyname("vm.swapusage", &xsu, &xsz, nil, 0) == 0 {
        swapTotalMiB = Double(xsu.xsu_total) / 1_048_576.0
        swapUsedMiB = Double(xsu.xsu_used) / 1_048_576.0
    }
    var level: Int32 = 0
    var lsz = MemoryLayout<Int32>.size
    if sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &lsz, nil, 0) != 0 { level = 0 }
    return AutoRamPressureSnapshot(
        physicalMiB: physicalMiB,
        freeMiB: p(vm.free_count),
        speculativeMiB: p(vm.speculative_count),
        activeMiB: p(vm.active_count),
        inactiveMiB: p(vm.inactive_count),
        wiredMiB: p(vm.wire_count),
        purgeableMiB: p(vm.purgeable_count),
        compressorMiB: p(vm.compressor_page_count),
        internalMiB: p(vm.internal_page_count),
        swapTotalMiB: swapTotalMiB,
        swapUsedMiB: swapUsedMiB,
        pressureLevel: level
    )
}

/// Clamps the boot SLRU/cache budget to what fits in pressure-aware available RAM after headroom.
/// Env gates: opt-in — enabled only when Q4H_AUTO_RAM_CEIL=1 (or on/true). When unset, 0, off or
/// false the gate is off (returns configuredMiB untouched, no log, no /health field).
/// Q4H_AUTO_RAM_HEADROOM_MB overrides the headroom (default 2560 MiB = 1280 MiB Metal scratch/activation headroom
/// required by the engine + 1024 MiB fixed engine base (MTP 432 + small_weights 490 + GDN 88, engine.mm:3402)
/// + 256 MiB boot margin); Q4H_AUTO_RAM_CEIL_MIN_MIB overrides the 1280 MiB engine floor.
/// Clamp is downward-only: it compares configured SLRU MiB against pressureAvailable - headroom and never raises it.
/// The formula is deliberately conservative: it treats compressible anonymous memory as unavailable (it is not
/// "free RAM"), so it can clamp earlier than the OS would; that is the intended direction.
/// When the computed safe value falls below the floor, the floor is still applied and a separate WARNING line is
/// logged plus `floor_hit=true` in /health, because the boot can still swap under that pressure.
/// Measured on this branch (M4 16 GB, ctx 131072, KV8, configured SLRU 4032 MiB):
/// idle -> pressure_avail 11,107 MiB, safe 8,547 -> no clamp; 5.5 GiB anonymous hog ->
/// pressure_avail 5,863 MiB, safe 3,303 -> clamped to 3,264 MiB (floor_hit=false);
/// 7 GiB hog -> pressure_avail 3,835 MiB, safe 1,275 -> floor 1,280 MiB with a separate WARN
/// and floor_hit=true. Legacy free+inactive+purgeable stayed ~6.8-9.5 GB in those states
/// (still reported as avail_mb).
func hybridApplyAutoRamCeil(configuredMiB: Int, targetTotalRamGB: Double) -> Int {
    let gate = getenv("Q4H_AUTO_RAM_CEIL").map { String(cString: $0).lowercased() }
    if !(gate == "1" || gate == "on" || gate == "true") {
        autoRamCeilLock.withLock { g_autoRamCeilInfo = nil }
        return configuredMiB
    }
    let headroomMB: Double = {
        if let h = getenv("Q4H_AUTO_RAM_HEADROOM_MB"), let v = Double(String(cString: h)), v >= 0 { return v }
        return 2560.0
    }()
    let floorMiB: Int = {
        if let m = getenv("Q4H_AUTO_RAM_CEIL_MIN_MIB"), let v = Int(String(cString: m)), v > 0 { return v }
        return 1280
    }()
    let legacyAvailMB = hybridAvailMemMBPublic()
    let snap = hybridPressureSnapshot()
    let availMB = snap.availablePressureMiB
    let safeRaw = availMB - headroomMB
    var applied = configuredMiB
    var clamped = false
    var floorHit = false
    if availMB > 0 && safeRaw < Double(configuredMiB) {
        let rounded = Int((safeRaw / 64.0).rounded(.down)) * 64
        let effectiveFloor = min(floorMiB, configuredMiB)
        floorHit = rounded < effectiveFloor
        let clampedMiB = max(effectiveFloor, min(configuredMiB, rounded))
        if clampedMiB < configuredMiB {
            applied = clampedMiB
            clamped = true
            print(String(format: "[AUTO-RAM-CEIL] WARNING: configured RAM target %.2f GB (SLRU %d MiB) exceeds safe boot ceiling: pressure_avail=%.0f MiB - headroom=%.0f MiB -> applied SLRU %d MiB (clamped -%d MiB)", targetTotalRamGB, configuredMiB, availMB, headroomMB, applied, configuredMiB - applied))
        }
        if floorHit {
            print(String(format: "[AUTO-RAM-CEIL] WARNING: floor hit: safe %.0f MiB is below the floor %d MiB -> applied SLRU %d MiB; boot may still swap under this pressure", safeRaw, effectiveFloor, applied))
        }
    }
    let prefix = clamped ? "WARN" : "OK"
    print(String(format: "[AUTO-RAM-CEIL] %@ pressure_avail=%.0f MiB (phys=%.0f wired=%.0f comp=%.0f internal=%.0f free=%.0f spec=%.0f active=%.0f inactive=%.0f purge=%.0f swap_used=%.0f level=%d) - headroom=%.0f = safe %.0f MiB; legacy_avail=%.0f MiB; configured SLRU %d MiB -> applied %d MiB clamped=%@",
                 prefix, availMB, snap.physicalMiB, snap.wiredMiB, snap.compressorMiB, snap.internalMiB,
                 snap.freeMiB, snap.speculativeMiB, snap.activeMiB, snap.inactiveMiB, snap.purgeableMiB,
                 snap.swapUsedMiB, snap.pressureLevel, headroomMB, safeRaw, legacyAvailMB, configuredMiB, applied, clamped ? "true" : "false"))
    fflush(stdout)
    autoRamCeilLock.withLock {
        g_autoRamCeilInfo = AutoRamCeilInfo(configuredMiB: configuredMiB, appliedMiB: applied,
                                            availableMB: legacyAvailMB, availablePressureMiB: availMB,
                                            headroomMB: headroomMB, targetTotalRamGB: targetTotalRamGB, clamped: clamped, floorHit: floorHit,
                                            physicalMiB: snap.physicalMiB, freeMiB: snap.freeMiB,
                                            speculativeMiB: snap.speculativeMiB, activeMiB: snap.activeMiB,
                                            inactiveMiB: snap.inactiveMiB, wiredMiB: snap.wiredMiB,
                                            purgeableMiB: snap.purgeableMiB, compressorMiB: snap.compressorMiB,
                                            internalMiB: snap.internalMiB, swapUsedMiB: snap.swapUsedMiB,
                                            pressureLevel: snap.pressureLevel)
    }
    return applied
}

struct PrefillProgress: Sendable {
    let doneTokens: Int
    let totalTokens: Int
    let tps: Double
    let chunkIndex: Int
    let totalChunks: Int
    let aneCalls: UInt64
}

// Share the actual shortcut text with the CLI. Preserve the historical
// longer benchmark under -prompt tetris so old results stay comparable.
let hybridTetrisShortcut = "Make a game of tetris in HTML"

// Mapped dense weights and the vocabulary head share the app memory limit
// with the expert cache. Leave extra headroom on the ~6.44 GB iOS budget.
let hybridDefaultExpertCapMiB: Int = {
    let hw = HardwareProfile.current()
    if hw.physicalRamGB < 10.0 {
        // 8 GB MacBook Neo (A18 Pro): 1792 MiB; 8 GB iOS (A17 Pro / A18): 1920 MiB (-128 MiB compensated for 65.6 MB HEAD1B)
        return hw.isMac ? 1792 : 1920
    }
    let limitMB = hybridPhysFootprintMBPublic() + hybridAvailMemMBPublic()
    if limitMB > 0 && limitMB < 6700 {
        // Reserve 128 MiB SLRU headroom on 12 GB iOS NAX (A19 Pro / A20 Pro Duo) for the 65.6 MB 1-bit Hadamard head.
        return (!hw.isMac && hw.hasMetalNax && hw.physicalRamGB >= 10.0) ? 4416 : 4544
    }
    return 4800
}()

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

private final class HybridBuf: @unchecked Sendable {
    let buffer: MTLBuffer
    let d: NDArrayDescriptor
    let rowStrideElems: Int
    let elemBytes: Int
    let allocationSize: Int
    let baseAddress: UnsafeMutableRawPointer
    let asyncVal: InferenceFunction.AsyncValue

    init(dev: MTLDevice, eng: OpaquePointer?, desc d: NDArrayDescriptor) {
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
        self.allocationSize = alloc
        let buf = dev.makeBuffer(length: alloc, options: .storageModeShared)!
        memset(buf.contents(), 0, alloc)
        self.buffer = buf
        self.baseAddress = buf.contents()
        if let eng {
            q4h_register_metal_buf(eng, self.baseAddress, Unmanaged.passUnretained(buf).toOpaque())
        }
        self.asyncVal = InferenceFunction.AsyncValue(
            unsafeBuffer: buf, byteOffset: 0,
            scalarType: d.scalarType, shape: shape, strides: st
        )
    }

    @inline(__always)
    func makeMut() -> InferenceFunction.AsyncMutableValue {
        InferenceFunction.AsyncMutableValue(
            unsafeBuffer: buffer, byteOffset: 0,
            scalarType: d.scalarType, shape: d.shape, strides: d.preferredStrides
        )
    }

    func strideElems(_ dim: Int) -> Int {
        d.preferredStrides[dim]
    }

    func zero() {
        memset(baseAddress, 0, allocationSize)
    }

    @inline(__always)
    func withBaseAddress<R>(_ body: (UnsafeMutableRawPointer) throws -> R) rethrows -> R {
        try body(baseAddress)
    }
}

// Only sample the synchronous CoreAI call. A Swift task may resume on a
// different thread after an await, so a thread CPU clock cannot span drain.
private struct SharedEncodeTiming {
    var wallNs: UInt64 = 0
    var threadNs: UInt64 = 0
}

@discardableResult
@inline(__always)
private func encodeANEImpl(
    _ fn: InferenceFunction,
    inputs: [String: InferenceFunction.AsyncValue],
    outputs outPairs: [(String, HybridBuf)],
    to stream: ComputeStream,
    profileShared: Bool = false
) throws -> SharedEncodeTiming {
    var views = InferenceFunction.AsyncMutableViews()
    switch outPairs.count {
    case 1:
        var m0 = outPairs[0].1.makeMut()
        views.insert(&m0, for: outPairs[0].0)
        let wall = profileShared ? DispatchTime.now().uptimeNanoseconds : 0
        let cpu = profileShared ? clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) : 0
        _ = try fn.encode(inputs: inputs, outputViews: views, to: stream)
        if profileShared {
            let used = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - cpu
            return SharedEncodeTiming(wallNs: DispatchTime.now().uptimeNanoseconds - wall, threadNs: used)
        }
    case 3:
        var m0 = outPairs[0].1.makeMut()
        var m1 = outPairs[1].1.makeMut()
        var m2 = outPairs[2].1.makeMut()
        views.insert(&m0, for: outPairs[0].0)
        views.insert(&m1, for: outPairs[1].0)
        views.insert(&m2, for: outPairs[2].0)
        _ = try fn.encode(inputs: inputs, outputViews: views, to: stream)
    case 6:
        var m0 = outPairs[0].1.makeMut()
        var m1 = outPairs[1].1.makeMut()
        var m2 = outPairs[2].1.makeMut()
        var m3 = outPairs[3].1.makeMut()
        var m4 = outPairs[4].1.makeMut()
        var m5 = outPairs[5].1.makeMut()
        views.insert(&m0, for: outPairs[0].0)
        views.insert(&m1, for: outPairs[1].0)
        views.insert(&m2, for: outPairs[2].0)
        views.insert(&m3, for: outPairs[3].0)
        views.insert(&m4, for: outPairs[4].0)
        views.insert(&m5, for: outPairs[5].0)
        _ = try fn.encode(inputs: inputs, outputViews: views, to: stream)
    default:
        fatalError("Unsupported ANE output count \(outPairs.count)")
    }
    return SharedEncodeTiming()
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
    // GDN fns (t6 resident for decode; p128/p64 + optional p32 tail loaded for prefill!)
    let fnGdnT6: InferenceFunction?
    var fnGdnP128: InferenceFunction? = nil
    var fnGdnP32: InferenceFunction? = nil
    var gdnPfStep: Int = 64
    // QSA split fns (t1 ONLY on MTP blk.40; t6 resident; p128 lazy!)
    let fnQsaInT1: InferenceFunction?
    let fnQsaInT6: InferenceFunction?
    var fnQsaInP128: InferenceFunction? = nil
    let fnQsaOutT1: InferenceFunction?
    let fnQsaOutT6: InferenceFunction?
    var fnQsaOutP128: InferenceFunction? = nil
    // Shared Expert fns (nil when running 0-MB Metal GPU ShExp!)
    let fnShT1: InferenceFunction?
    let fnShT6: InferenceFunction?
    var fnShP128: InferenceFunction? = nil
    // GDN ping-pong states + zero-rollback T=6 state outputs (zero-copy MTLBuffers!)
    let hasRecNext: Bool
    var convState: [HybridBuf] = []
    var recState:  [HybridBuf] = []
    var convAll6:  HybridBuf? = nil
    var recAll6:   HybridBuf? = nil
    var kh6:       HybridBuf? = nil
    var vh6:       HybridBuf? = nil
    var bg6:       HybridBuf? = nil
    var stateCur:  Int = 0

    init(index: Int, isQSA: Bool, qsaSlot: Int, model: AIModel, dev: MTLDevice, eng: OpaquePointer, isMtp: Bool = false) throws {
        self.index = index
        self.isQSA = isQSA
        self.qsaSlot = qsaSlot
        self.model = model
        let p = String(format: "L%02d", index)
        self.fnShT1 = nil // Metal 4 GPU ShExp is 0-MB and overlaps with MoE -> never load unused ANE ShExp!
        self.fnShT6 = nil
        if isQSA {
            self.fnGdnT6 = nil
            self.hasRecNext = false
            self.fnQsaInT1  = isMtp ? (try model.loadFunction(named: "\(p)_qsa_in_t1")!) : nil
            self.fnQsaInT6  = try model.loadFunction(named: "\(p)_qsa_in_t6")!
            self.fnQsaOutT1 = isMtp ? (try model.loadFunction(named: "\(p)_qsa_out_t1")!) : nil
            self.fnQsaOutT6 = isMtp ? (try? model.loadFunction(named: "\(p)_qsa_out_t6")) : (try model.loadFunction(named: "\(p)_qsa_out_t6")!)
        } else {
            self.fnQsaInT1 = nil; self.fnQsaInT6 = nil
            self.fnQsaOutT1 = nil; self.fnQsaOutT6 = nil
            let f6 = try model.loadFunction(named: "\(p)_t6")!
            self.fnGdnT6 = f6
            self.convState = [
                HybridBuf(dev: dev, eng: eng, desc: descIn(f6, "conv_state")),
                HybridBuf(dev: dev, eng: eng, desc: descIn(f6, "conv_state")),
            ]
            self.recState = [
                HybridBuf(dev: dev, eng: eng, desc: descIn(f6, "rec_state")),
                HybridBuf(dev: dev, eng: eng, desc: descIn(f6, "rec_state")),
            ]
            self.convAll6 = HybridBuf(dev: dev, eng: eng, desc: descOut(f6, "conv_all"))
            if f6.descriptor.outputDescriptor(of: "new_rec") != nil {
                self.hasRecNext = true
                self.kh6 = HybridBuf(dev: dev, eng: eng, desc: descOut(f6, "kh_out"))
                self.vh6 = HybridBuf(dev: dev, eng: eng, desc: descOut(f6, "vh_out"))
                self.bg6 = HybridBuf(dev: dev, eng: eng, desc: descOut(f6, "bg_out"))
            } else {
                self.hasRecNext = false
                self.recAll6 = HybridBuf(dev: dev, eng: eng, desc: descOut(f6, "rec_all"))
            }
        }
    }

    func loadP128() throws {
        let p = String(format: "L%02d", index)
        if fnShT6 != nil && fnShP128 == nil { fnShP128 = try? model.loadFunction(named: "\(p)_sh_p64") }
        if isQSA {
            if fnQsaInP128  == nil { fnQsaInP128  = try model.loadFunction(named: "\(p)_qsa_in_p64")! }
            if fnQsaOutP128 == nil { fnQsaOutP128 = try? model.loadFunction(named: "\(p)_qsa_out_p64") }
        } else {
            if fnGdnP128 == nil {
                if let f128 = try? model.loadFunction(named: "\(p)_p128") {
                    fnGdnP128 = f128
                    gdnPfStep = 128
                    fnGdnP32 = try? model.loadFunction(named: "\(p)_p32")
                } else if let f64 = try? model.loadFunction(named: "\(p)_p64") {
                    fnGdnP128 = f64
                    gdnPfStep = 64
                    fnGdnP32 = nil
                }
            }
        }
    }

    func releaseP128() {
        fnShP128 = nil
        fnGdnP128 = nil
        fnGdnP32 = nil
        fnQsaInP128 = nil
        fnQsaOutP128 = nil
    }

    func resetState() {
        stateCur = 0
        for b in convState { b.zero() }
        for b in recState  { b.zero() }
    }
}

// Hold the original recurrent input and first block's replay data while
// the tail writes a third state. References rotate, no state tensor copies.
private final class SplitGdnCheckpoint {
    private var conv, rec: HybridBuf
    private var convAll, recAll, kh, vh, bg: HybridBuf?

    init(layer: LayerSlot, dev: MTLDevice, eng: OpaquePointer) {
        func spare(_ b: HybridBuf) -> HybridBuf {
            HybridBuf(dev: dev, eng: eng, desc: b.d)
        }
        conv = spare(layer.convState[0])
        rec = spare(layer.recState[0])
        convAll = layer.convAll6.map(spare)
        recAll = layer.recAll6.map(spare)
        kh = layer.kh6.map(spare)
        vh = layer.vh6.map(spare)
        bg = layer.bg6.map(spare)
    }

    func exchange(_ layer: LayerSlot, index: Int) {
        swap(&conv, &layer.convState[index])
        swap(&rec, &layer.recState[index])
        swap(&convAll, &layer.convAll6)
        swap(&recAll, &layer.recAll6)
        swap(&kh, &layer.kh6)
        swap(&vh, &layer.vh6)
        swap(&bg, &layer.bg6)
    }
}

private final class BatchSurfs: @unchecked Sendable {
    let cur, out: HybridBuf
    let sh: HybridBuf?
    let cos, sin: HybridBuf?
    let q, k, v, gate, idxQ, idxK, attnO: HybridBuf?

    init(dev: MTLDevice, eng: OpaquePointer, shFn: InferenceFunction?, qsaInFn: InferenceFunction, qsaOutFn: InferenceFunction) {
        self.cur   = HybridBuf(dev: dev, eng: eng, desc: descIn(qsaInFn, "cur"))
        self.out   = HybridBuf(dev: dev, eng: eng, desc: descOut(qsaOutFn, "attn_out"))
        self.sh    = shFn.map { HybridBuf(dev: dev, eng: eng, desc: descOut($0, "sh_out")) }
        self.cos   = HybridBuf(dev: dev, eng: eng, desc: descIn(qsaInFn, "cos"))
        self.sin   = HybridBuf(dev: dev, eng: eng, desc: descIn(qsaInFn, "sin"))
        self.q     = HybridBuf(dev: dev, eng: eng, desc: descOut(qsaInFn, "q"))
        self.k     = HybridBuf(dev: dev, eng: eng, desc: descOut(qsaInFn, "k"))
        self.v     = HybridBuf(dev: dev, eng: eng, desc: descOut(qsaInFn, "v"))
        self.gate  = HybridBuf(dev: dev, eng: eng, desc: descOut(qsaInFn, "gate"))
        self.idxQ  = HybridBuf(dev: dev, eng: eng, desc: descOut(qsaInFn, "idx_q"))
        self.idxK  = HybridBuf(dev: dev, eng: eng, desc: descOut(qsaInFn, "idx_k"))
        self.attnO = HybridBuf(dev: dev, eng: eng, desc: descIn(qsaOutFn, "attn_o"))
    }

    init(dev: MTLDevice, eng: OpaquePointer, gdnFn: InferenceFunction) {
        self.cur   = HybridBuf(dev: dev, eng: eng, desc: descIn(gdnFn, "cur"))
        self.out   = HybridBuf(dev: dev, eng: eng, desc: descOut(gdnFn, "gdn_out"))
        self.sh    = nil
        self.cos   = nil; self.sin   = nil
        self.q     = nil; self.k     = nil; self.v    = nil
        self.gate  = nil; self.idxQ  = nil; self.idxK = nil; self.attnO = nil
    }
}

private final class StreamPrefillChunk: @unchecked Sendable {
    let chunkId: Int
    let model: AIModel
    let gdnP64: [Int: InferenceFunction]
    let gdnP32: [Int: InferenceFunction]
    let gdnT6: [Int: InferenceFunction]
    let pfStep: Int
    let hasRecNext: Bool

    init(chunkId: Int, model: AIModel, needT6: Bool, pfStep: Int) throws {
        self.chunkId = chunkId
        self.model = model
        var p64Map: [Int: InferenceFunction] = [:]
        var p32Map: [Int: InferenceFunction] = [:]
        var t6Map: [Int: InferenceFunction] = [:]
        var recNext = true
        var actualStep = pfStep
        for off in 0..<3 {
            let il = chunkId * 4 + off
            let p = String(format: "L%02d", il)
            if pfStep == 128 {
                var err128: Error? = nil
                var loaded128: InferenceFunction? = nil
                do {
                    loaded128 = try model.loadFunction(named: "\(p)_p128")
                } catch {
                    err128 = error
                }
                if let f128 = loaded128 {
                    p64Map[il] = f128
                    if let f32 = try? model.loadFunction(named: "\(p)_p32") { p32Map[il] = f32 }
                } else if let f64 = try? model.loadFunction(named: "\(p)_p64") {
                    p64Map[il] = f64
                    actualStep = 64
                } else {
                    let detail = err128.map { "\($0)" } ?? "loadFunction returned nil"
                    var p32Ok = false
                    var t6Ok = false
                    var p32Err = "ok"
                    var t6Err = "ok"
                    do { p32Ok = (try model.loadFunction(named: "\(p)_p32") != nil) } catch { p32Err = "\(error)" }
                    do { t6Ok  = (try model.loadFunction(named: "\(p)_t6")  != nil) } catch { t6Err  = "\(error)" }
                    print(String(format: "[ANE_STREAM_ERR] chunk=%d %@_p128 failed (%@) | probe p32=%@(%@) t6=%@(%@) | fp=%.1f MB avail=%.1f MB",
                                 chunkId, p, detail, p32Ok ? "OK" : "FAIL", p32Err, t6Ok ? "OK" : "FAIL", t6Err,
                                 hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic()))
                    fflush(stdout)
                    throw NSError(domain: "Qwen4Hybrid", code: 301, userInfo: [
                        NSLocalizedDescriptionKey: "CoreAI loadFunction(\(p)_p128) failed: \(detail) [p32=\(p32Ok) t6=\(t6Ok)]"
                    ])
                }
            } else {
                guard let f64 = try model.loadFunction(named: "\(p)_p64") else {
                    throw NSError(domain: "Qwen4Hybrid", code: 302, userInfo: [
                        NSLocalizedDescriptionKey: "CoreAI loadFunction(\(p)_p64) returned nil"
                    ])
                }
                p64Map[il] = f64
                actualStep = 64
            }
            if needT6 {
                guard let f6 = try model.loadFunction(named: "\(p)_t6") else {
                    throw NSError(domain: "Qwen4Hybrid", code: 303, userInfo: [
                        NSLocalizedDescriptionKey: "CoreAI loadFunction(\(p)_t6) returned nil"
                    ])
                }
                t6Map[il] = f6
                if off == 0 {
                    recNext = (f6.descriptor.outputDescriptor(of: "new_rec") != nil)
                }
            }
        }
        self.gdnP64 = p64Map
        self.gdnP32 = p32Map
        self.gdnT6 = t6Map
        self.pfStep = actualStep
        self.hasRecNext = recNext
    }
}

private final class AneShExpRunner: @unchecked Sendable {
    let model: AIModel
    let fns: [InferenceFunction]
    let inputs: [HybridBuf]
    let outputs: [HybridBuf]
    var inBuf: HybridBuf { inputs[0] }
    var outBuf: HybridBuf { outputs[0] }
    let shStream: ComputeStream
    let blockRows: Int
    // One outstanding launch at a time. The Metal consumer waits on sem
    // before it can read outBuf or let the next layer reuse either buffer.
    private var encodeError: Error?
    let sem = DispatchSemaphore(value: 0)
    private struct Submission: Sendable {
        let layer: Int
        let blocks: Int
        let launched: UInt64
    }
    private var requests: AsyncStream<Submission>.Continuation?
    private let shQueue: DispatchQueue?
    private let profileSubmission: Bool
    var submitMode: String { shQueue != nil ? "gcd" : (usesWorker ? "worker" : "task") }
    private(set) var dispatchNs: UInt64 = 0
    private(set) var encodeNs: UInt64 = 0
    private(set) var coreAI = SharedEncodeTiming()
    private(set) var drainNs: UInt64 = 0
    var usesWorker: Bool { requests != nil }
    var calls: UInt64 = 0
    var sessionCalls: UInt64 = 0
    var waitMs: Double = 0

    init(url: URL, dev: MTLDevice, eng: OpaquePointer, prefillRows: Int? = nil) async throws {
        if CoreAICacheGuard.noCacheMutations {
            throw NSError(
                domain: "Qwen4Hybrid",
                code: 92,
                userInfo: [NSLocalizedDescriptionKey: "-no_cache_mutations forbids AneShExpRunner CoreAI loading"]
            )
        }
        setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", ModelWeightsManager.aneBondedMode, 1)
        let env = ProcessInfo.processInfo.environment
        let worker = env["Q4H_ANE_SH_WORKER"] == "1"
        let queueDecode = prefillRows == nil && !worker && env["Q4H_ANE_SH_QUEUE"] != "0"
        shQueue = queueDecode ? DispatchQueue(label: "com.anemll.qwen4.ane_shexp", qos: .userInteractive) : nil
        profileSubmission = prefillRows == nil && env["Q4H_PROFILE_SH"] == "1"
        let opts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let m = try await AIModel(contentsOf: url, options: opts)
        var arr: [InferenceFunction] = []
        arr.reserveCapacity(40)
        self.blockRows = prefillRows ?? 6
        let suffix = prefillRows.map { "p\($0)" } ?? "t6"
        for il in 0..<40 {
            let name = String(format: "L%02d_sh_", il) + suffix
            guard let fn = try m.loadFunction(named: name) else {
                throw NSError(domain: "Qwen4Hybrid", code: 12, userInfo: [NSLocalizedDescriptionKey: "Missing \(name)"])
            }
            arr.append(fn)
        }
        let input = descIn(arr[0], "h")
        let output = descOut(arr[0], "sh_out")
        if let rows = prefillRows {
            // One stream reuses these buffers across all 40 functions.
            for fn in arr {
                for (d, layout) in [(descIn(fn, "h"), input), (descOut(fn, "sh_out"), output)] {
                    guard d.shape == [1, 2048, 1, rows], d.scalarType == .float16,
                          d.preferredStrides.count == 4, d.preferredStrides.last == 1,
                          d.preferredStrides[1] >= rows, d.preferredStrides == layout.preferredStrides,
                          d.minimumByteCount <= layout.minimumByteCount else {
                        throw NSError(domain: "Qwen4Hybrid", code: 13,
                                      userInfo: [NSLocalizedDescriptionKey: "Unexpected \(suffix) layout"])
                    }
                }
            }
        }
        self.model = m
        self.fns = arr
        // The automatic three-tile schedule needs at most 3,072 rows.
        // Larger manual tiles use the original NAX shared expert.
        let count = prefillRows == 512 ? 6 : 1
        self.inputs = (0..<count).map { _ in HybridBuf(dev: dev, eng: eng, desc: input) }
        self.outputs = (0..<count).map { _ in HybridBuf(dev: dev, eng: eng, desc: output) }
        guard let q = dev.makeCommandQueue() else { throw NSError(domain: "Qwen4Hybrid", code: 14) }
        self.shStream = ComputeStream(commandQueue: q)
        if worker {
            // The matching wait gates the next launch. One buffered element
            // suffices even when the consumer hasn't yet reached its next await.
            let (stream, sender) = AsyncStream<Submission>.makeStream(bufferingPolicy: .bufferingOldest(1))
            requests = sender
            Task.detached(priority: .high) { [weak self] in
                for await job in stream {
                    guard let runner = self else { return }
                    await runner.execute(job)
                }
            }
        }
    }

    deinit {
        requests?.finish()
    }

    // The serial GPU post queue submits at most one group per runner.
    // Each group owns its input/output surfaces through the matching wait.
    @inline(__always)
    func launch(il: Int, blocks: Int = 1) {
        precondition(fns.indices.contains(il) && (1...inputs.count).contains(blocks))
        let job = Submission(layer: il, blocks: blocks,
                             launched: profileSubmission ? DispatchTime.now().uptimeNanoseconds : 0)
        if let requests {
            guard case .enqueued = requests.yield(job) else {
                preconditionFailure("ANE shared expert already has an outstanding submission")
            }
        } else if let shQueue {
            // Enqueue the ANE work on the serial GCD queue itself. Only the
            // async completion needs a Swift task, as in the 0.1.2 runner.
            shQueue.async { [self] in
                let submitted = encode(job)
                Task.detached(priority: .high) { [self] in await complete(submitted) }
            }
        } else {
            Task.detached(priority: .high) { [self] in await execute(job) }
        }
    }

    private func execute(_ job: Submission) async {
        let submitted = encode(job)
        await complete(submitted)
    }

    private func encode(_ job: Submission) -> (count: Int, end: UInt64) {
        let start = profileSubmission ? DispatchTime.now().uptimeNanoseconds : 0
        let fn = fns[job.layer]
        var encoded = 0
        do {
            for i in 0..<job.blocks {
                let timing = try encodeANEImpl(fn, inputs: ["h": inputs[i].asyncVal],
                    outputs: [("sh_out", outputs[i])], to: shStream, profileShared: profileSubmission)
                if profileSubmission {
                    coreAI.wallNs &+= timing.wallNs
                    coreAI.threadNs &+= timing.threadNs
                }
                encoded += 1
            }
        } catch {
            encodeError = error
        }
        let end = profileSubmission ? DispatchTime.now().uptimeNanoseconds : 0
        dispatchNs &+= start - job.launched
        encodeNs &+= end - start
        return (encoded, end)
    }

    private func complete(_ submitted: (count: Int, end: UInt64)) async {
        defer { sem.signal() }
        // Also drain any successfully encoded blocks when a later one failed.
        await shStream.currentWorkCompleted()
        if profileSubmission { drainNs &+= DispatchTime.now().uptimeNanoseconds - submitted.end }
        calls &+= UInt64(submitted.count)
        sessionCalls &+= UInt64(submitted.count)
    }

    func resetStats() {
        calls = 0
        waitMs = 0
        dispatchNs = 0
        encodeNs = 0
        coreAI = SharedEncodeTiming()
        drainNs = 0
    }

    func bindPrefill(_ eng: OpaquePointer, includeQSA: Bool) -> Bool {
        let src = inputs.map { Optional($0.baseAddress) }
        let dst = outputs.map { Optional($0.baseAddress) }
        return src.withUnsafeBufferPointer { i in
            dst.withUnsafeBufferPointer { o in
                q4h_m4_hybrid_set_pf_sh(eng, Unmanaged.passUnretained(self).toOpaque(),
                    q4hPrefillShLaunch, q4hPrefillShWait, Int32(blockRows), Int32(i.count), i.baseAddress, o.baseAddress,
                    Int32(inBuf.strideElems(1)), Int32(outBuf.strideElems(1)), includeQSA)
            }
        }
    }

    func waitForPrefill() -> Bool {
        wait()
        if let error = encodeError {
            print("[ANE_SH] Prefill fell back to Metal after \(error)")
            return false
        }
        return true
    }

    func checkCompletion() throws {
        if let error = encodeError {
            encodeError = nil
            throw error
        }
    }

    @inline(__always)
    func wait() {
        let t0 = CFAbsoluteTimeGetCurrent()
        sem.wait()
        waitMs += (CFAbsoluteTimeGetCurrent() - t0) * 1e3
    }
}

private let q4hPrefillShLaunch: q4h_ane_shexp_launch_fn = { ctx, il, blocks in
    guard let ctx else { return }
    Unmanaged<AneShExpRunner>.fromOpaque(ctx).takeUnretainedValue().launch(il: Int(il), blocks: Int(blocks))
}

private let q4hPrefillShWait: q4h_ane_pf_sh_wait_fn = { ctx in
    guard let ctx else { return false }
    return Unmanaged<AneShExpRunner>.fromOpaque(ctx).takeUnretainedValue().waitForPrefill()
}

private let q4hAneShExpLaunchTrampoline: q4h_ane_shexp_launch_fn = { ctx, il, _ in
    guard let ctx else { return }
    let r = Unmanaged<AneShExpRunner>.fromOpaque(ctx).takeUnretainedValue()
    r.launch(il: Int(il))
}

private let q4hAneShExpWaitTrampoline: q4h_ane_shexp_wait_fn = { ctx in
    guard let ctx else { return }
    let r = Unmanaged<AneShExpRunner>.fromOpaque(ctx).takeUnretainedValue()
    r.wait()
}

/// Zero-overhead iOS memory pressure monitor (`DISPATCH_MEMORYPRESSURE_WARN/CRITICAL` + `didReceiveMemoryWarning`).
/// Never shrinks SLRU capacity — only triggers reactive cold-tail `MADV_FREE_REUSABLE` trims right before Jetsam would kill the app.
final class HybridMemoryPressureMonitor: @unchecked Sendable {
    static let shared = HybridMemoryPressureMonitor()

    private struct State {
        var pendingLevel: Int = 0 // 0 = none, 1 = warning, 2 = critical, 3 = repeated/escalated critical
        var lastTrimTime: CFAbsoluteTime = 0
        var lastSignalTime: CFAbsoluteTime = 0
        var lastCritTime: CFAbsoluteTime = 0
        var critStreak: Int = 0
        var totalWarnSignals: Int = 0
        var totalCritSignals: Int = 0
        var onPressure: (@Sendable (Int) -> Void)? = nil
    }

    private let state = OSAllocatedUnfairLock(initialState: State())
    private let source: DispatchSourceMemoryPressure
    private var notifToken: NSObjectProtocol?

    private init() {
        let q = DispatchQueue(label: "com.anemll.forge.mempressure", qos: .userInitiated)
        source = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical], queue: q)
        source.setEventHandler { [weak self] in
            guard let self else { return }
            let ev = self.source.data
            let lvl = ev.contains(.critical) ? 2 : (ev.contains(.warning) ? 1 : 0)
            if lvl > 0 { self.signal(level: lvl) }
        }
        source.resume()
        #if os(iOS)
        notifToken = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.signal(level: 2)
        }
        #endif
    }

    func setHandler(_ handler: (@Sendable (Int) -> Void)?) {
        state.withLock { $0.onPressure = handler }
    }

    func signal(level: Int) {
        let now = CFAbsoluteTimeGetCurrent()
        let (effLevel, cb): (Int, (@Sendable (Int) -> Void)?) = state.withLock { s in
            var eff = level
            if level >= 2 {
                // iOS fires DispatchSourceMemoryPressure(.critical) AND didReceiveMemoryWarningNotification
                // within milliseconds for the SAME single pressure event — deduplicate within 2.0s so a
                // single event does NOT immediately escalate to level 3! Only escalate to level 3 if a new
                // CRITICAL arrives *after* a prior level-2 trim already ran.
                let isDuplicateBurst = (s.lastCritTime > 0 && (now - s.lastCritTime) < 2.0)
                if !isDuplicateBurst {
                    if s.lastCritTime > 0 && (now - s.lastCritTime) <= 30.0 && s.lastTrimTime >= s.lastCritTime {
                        s.critStreak += 1
                    } else {
                        s.critStreak = 1
                    }
                    s.lastCritTime = now
                }
                s.totalCritSignals += 1
                if s.critStreak >= 2 { eff = 3 }
            } else if level == 1 {
                s.totalWarnSignals += 1
            }
            if eff > s.pendingLevel { s.pendingLevel = eff }
            s.lastSignalTime = now
            return (eff, s.onPressure)
        }
        cb?(effLevel)
    }

    func hasBeenCalm(forSec: Double) -> Bool {
        let now = CFAbsoluteTimeGetCurrent()
        return state.withLock { now - max($0.lastTrimTime, $0.lastSignalTime) >= forSec }
    }

    func signalCounts() -> (warn: Int, crit: Int) {
        state.withLock { ($0.totalWarnSignals, $0.totalCritSignals) }
    }

    /// Consumes pending pressure level if cooldown has elapsed (0.00001 ms when idle/healthy).
    /// Warning (level 1) uses a 15s cooldown to prevent sawtooth trim loops.
    /// Critical (level 2/3) uses a 1s cooldown and stays LATCHED (never discarded!) if called during cooldown.
    func consumePendingLevel(warnCooldownSec: Double = 15.0, critCooldownSec: Double = 1.0) -> Int {
        let now = CFAbsoluteTimeGetCurrent()
        return state.withLock { s in
            guard s.pendingLevel > 0 else { return 0 }
            let cd = s.pendingLevel >= 2 ? critCooldownSec : warnCooldownSec
            if now - s.lastTrimTime < cd {
                if s.pendingLevel < 2 {
                    s.pendingLevel = 0
                }
                return 0
            }
            let lvl = s.pendingLevel
            s.pendingLevel = 0
            s.lastTrimTime = now
            return lvl
        }
    }

    func markTrimmed() {
        let now = CFAbsoluteTimeGetCurrent()
        state.withLock { s in
            s.pendingLevel = 0
            s.lastTrimTime = now
        }
    }

    func clearPending() {
        state.withLock { $0.pendingLevel = 0 }
    }

    /// Clears transient WARNING (level 1) only; never discards an active OS CRITICAL (>= 2) signal.
    func clearWarningOnly() {
        state.withLock { s in
            if s.pendingLevel == 1 { s.pendingLevel = 0 }
        }
    }

    func canAutoTrim(minCooldownSec: Double = 3.0) -> Bool {
        let now = CFAbsoluteTimeGetCurrent()
        return state.withLock { now - $0.lastTrimTime >= minCooldownSec }
    }
}

enum HybridKVCacheFormat: String, CaseIterable, Identifiable, Sendable {
    case fp16 = "fp16"
    case k8   = "k8"
    case kv8  = "kv8"

    var id: String { rawValue }

    var label: String {
        switch self {
        case .fp16: return "FP16"
        case .k8:   return "K8"
        case .kv8:  return "KV8"
        }
    }

    var cValue: q4h_kv_fmt_t {
        switch self {
        case .fp16: return Q4H_KV_FP16
        case .k8:   return Q4H_KV_K8
        case .kv8:  return Q4H_KV_KV8
        }
    }

    /// Exact QSA KV MiB per 1,024 tokens across all 11 QSA layers.
    var mibPer1K: Double {
        switch self {
        case .fp16: return 22.0
        case .k8:   return 16.59
        case .kv8:  return 11.17
        }
    }
}

enum HybridDecodeSharedMode: String, CaseIterable, Identifiable, Sendable {
    case adaptive = "adaptive"
    case ane      = "ane"
    case gpu      = "gpu"

    var id: String { rawValue }

    var label: String {
        switch self {
        case .adaptive: return "Adaptive GPU→ANE 40L"
        case .ane:      return "ANE 40L (Sustained)"
        case .gpu:      return "GPU"
        }
    }

    var shortLabel: String {
        switch self {
        case .adaptive: return "Adaptive (GPU→ANE 40L)"
        case .ane:      return "ANE 40L"
        case .gpu:      return "GPU"
        }
    }
}

// Session-scoped choices for the settings sheet and device benchmark.
enum HybridLongPrefill: String, Sendable {
    case automatic
    case duo
    case duoTail
    case duoCompact
    case duoRetrieval

    var profile: q4h_long_profile_t {
        switch self {
        case .automatic: return Q4H_LONG_AUTO
        case .duo: return Q4H_LONG_DUO
        case .duoTail: return Q4H_LONG_DUO_TAIL
        case .duoCompact: return Q4H_LONG_DUO_COMPACT
        case .duoRetrieval: return Q4H_LONG_DUO_RETRIEVAL
        }
    }
}

// MARK: - Reusable Interactive & Benchmark Session (Interleaved K ANE INT8 Mode-2 + (40 - K) Metal 4 NAX)

@inline(__always)
private func syncWaitGroup(_ g: DispatchGroup) {
    g.wait()
}

@inline(__always)
private func syncWaitSem(_ s: DispatchSemaphore) {
    s.wait()
}

private struct SendableBox<T>: @unchecked Sendable {
    let v: T
}

actor Qwen4HybridSession {
    /// Optimal default ANE GDN decode layer count per Apple Silicon generation:
    /// - Single-ANE A19 Pro (h18p, Mode 1): 0L ANE GDN + 40L ANE ShExp || 40L Metal 4 NAX
    ///   (456 t/s 4K prefill, 396 t/s 8K prefill, 85.9 ms/cyc warm decode, 2.4× less prefill energy, +1.5 GB RAM).
    /// - Dual-ANE A20 / A20 Pro (h19p, Mode 2): 6L t6-only ANE GDN (L00..02, L16..18) + 40L ANE ShExp + 30L p128 prefill
    ///   (791 t/s 4K prefill, 42+ t/s warm decode).
    static var defaultAneLayers: Int {
        HardwareProfile.current().defaultAneGdnLayers
    }
    static var expectedBundles: Int {
        HardwareProfile.current().expectedAneBundles
    }
    static let draftVocabSize = 73728

    /// Part of the prefix-state hash when `Q4H_MODEL_GGUF` is in use: a KV state is only valid for the
    /// weights that produced it. Empty for the default file, whose existing states stay valid.
    private var modelKey = ""

    /// `Q4H_MODEL_GGUF` as an absolute path; nil when unset or blank. `~` is expanded.
    static func modelOverride(_ raw: String?) -> String? {
        let s = (raw ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        return s.isEmpty ? nil : URL(fileURLWithPath: (s as NSString).expandingTildeInPath).path
    }

    /// Path, size and modification time, so that replacing the file under the same name also counts as
    /// other weights. nil if there is no readable regular file.
    static func modelFileKey(_ path: String) -> String? {
        var st = stat()
        guard stat(path, &st) == 0, st.st_mode & S_IFMT == S_IFREG, access(path, R_OK) == 0 else { return nil }
        return "|model=\(path)|\(st.st_size)|\(st.st_mtimespec.tv_sec).\(st.st_mtimespec.tv_nsec)"
    }

    static func interleavedChunkIndices(aneLayers: Int) -> [Int] {
        if aneLayers <= 0 { return [] }
        let clamped = max(4, min(40, (aneLayers / 4) * 4))
        switch clamped / 4 {
        case 1:  return [0]
        case 2:  return [0, 5]
        case 3:  return [0, 4, 8]
        case 4:  return [0, 2, 6, 8]
        case 5:  return [0, 2, 4, 6, 8]
        case 6:  return [0, 2, 4, 5, 7, 9]
        case 7:  return [0, 1, 3, 4, 6, 7, 9]
        case 8:  return [0, 1, 2, 4, 5, 6, 8, 9]
        case 9:  return [0, 1, 2, 3, 4, 5, 6, 7, 9]
        default: return Array(0..<10)
        }
    }

    private let eng: OpaquePointer
    private let mtlDev: MTLDevice
    private let mtlQueue: MTLCommandQueue
    // Non-reentrant FIFO gate so concurrent server/UI turns never interleave across `await` points
    // and mutate shared engine scratch/route buffers (`eng->buf_r_ids`, `eng->buf_moe_grp_tk`).
    private var turnBusy = false
    private var turnWaiters: [CheckedContinuation<Void, Never>] = []

    private func acquireTurnGate() async {
        if !turnBusy {
            turnBusy = true
            return
        }
        await withCheckedContinuation { cont in
            turnWaiters.append(cont)
        }
    }

    private func releaseTurnGate() {
        if !turnWaiters.isEmpty {
            let next = turnWaiters.removeFirst()
            next.resume()
        } else {
            turnBusy = false
        }
    }
    private let stream: ComputeStream
    private let gpuPostQueue = DispatchQueue(label: "anemll.q4.gpuPost", qos: .userInteractive)
    private let gpuPostGroup = DispatchGroup()
    private let chunkModels: [AIModel]
    private let layers: [LayerSlot?] // 40 entries: non-nil = CoreAI ANE INT8 layer, nil = Metal 4 NAX GPU layer
    private let aneLayerIndices: [Int]
    private let gdnLayerIndices: [Int]
    private let aneLayerMask: UInt64
    private let aneDirURL: URL
    private let hasAll10AneChunks: Bool
    private let aneShExpRunner: AneShExpRunner?
    private let prefillShRunner: AneShExpRunner?

    private let s6: BatchSurfs?
    private var visionEncoder: Qwen4VisionEncoder? = nil
    static let imagePlaceholder = "<|vision_start|><|image_pad|><|vision_end|>"
    private var s128: BatchSurfs? = nil
    private var s128Alt: BatchSurfs? = nil
    private var pfCurP64: [HybridBuf] = []
    private var pfOutP64: [HybridBuf] = []
    private var pfCurP64Ptrs: [UnsafeMutableRawPointer?] = []
    private var pfOutP64Ptrs: [UnsafeRawPointer?] = []
    private var pfP64Stride: Int32 = 64
    private var anePfStep: Int = 64
    private var pfCurP32: [HybridBuf] = []
    private var pfOutP32: [HybridBuf] = []
    private var pfStreamConv: [HybridBuf] = []
    private var pfStreamRec: [HybridBuf] = []
    private var pfStreamConvAll6: HybridBuf? = nil
    private var pfStreamRecAll6: HybridBuf? = nil
    private var pfStreamKh6: HybridBuf? = nil
    private var pfStreamVh6: HybridBuf? = nil
    private var pfStreamBg6: HybridBuf? = nil
    private var pfStreamHasRecNext: Bool = true
    private var lastTop5: [(Int, Float, String)] = []

    private let ctxLimit: Int
    let kvCacheFormat: HybridKVCacheFormat
    nonisolated let liveDecodeProfileLock = OSAllocatedUnfairLock<DecodeCycleProfile?>(initialState: nil)
    nonisolated let liveShExpStateLock = OSAllocatedUnfairLock<(active: Bool, mode: String, switches: Int, budgetSec: Double, allowedBurstSec: Double, zone: String)>(initialState: (false, "off", 0, 60.0, 0.0, "static"))
    nonisolated let liveShExpReasonLock = OSAllocatedUnfairLock<String>(initialState: "init")
    nonisolated let liveAneCallsLock = OSAllocatedUnfairLock<UInt64>(initialState: 0)
    nonisolated let liveCtxPosLock = OSAllocatedUnfairLock<Int>(initialState: 0)
    private var aneShExpEnabled: Bool = false
    private let adaptiveShExpMode: String
    private var gpuBurstBudgetSec: Double = 60.0
    private var adaptiveShExpZone: String = "static"
    private var lastDecodeEndedAt: CFAbsoluteTime = 0
    private let onCacheRecompileNotice: (@Sendable (String) -> Void)?
    private var pos: Int = 0 {
        didSet {
            let curPos = pos
            liveCtxPosLock.withLock { $0 = curPos }
        }
    }
    private struct CachedServerImageSpan: Equatable {
        let sha256: String
        let tokenStart: Int
        let tokenCount: Int
        let gridH: Int
        let gridW: Int
    }
    private var cachedServerTokens: [Int32] = []
    private var cachedServerPromptTokens: [Int32] = []
    private var cachedServerPromptAneBlob: Data = Data()
    private var cachedServerImageSpans: [CachedServerImageSpan] = []
    private var cachedServerPromptImageSpans: [CachedServerImageSpan] = []
    private var encodedImageCache: [String: Qwen4EncodedImage] = [:]
    private var encodedImageCacheOrder: [String] = []
    var contextTokens: Int { pos }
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
    var msGpuLayersWall: Double = 0
    var msAnePreWall: Double = 0
    var msAnePostWall: Double = 0
    var mtpCycles: Int = 0
    var mtpAcceptedTotal: Int = 0
    var mtpDraftedTotal: Int = 0
    private let allowFinish = ProcessInfo.processInfo.environment["Q4H_MTP_FINISH"] == "1"
    private var finishTried = 0
    private var finishAccepted = 0
    var finishStats: (tried: Int, accepted: Int)? {
        allowFinish ? (finishTried, finishAccepted) : nil
    }
    private var useRetrievalDrafts = false
    private let lookupOverride: Int32? = {
        guard let value = ProcessInfo.processInfo.environment["Q4H_LOOKUP_MIN"] else { return nil }
        guard let n = Int32(value), (3...16).contains(n) else { return 0 }
        return n
    }()
    private let consensusOverride = ProcessInfo.processInfo.environment["Q4H_LOOKUP_CONSENSUS"].map { $0 == "1" }
    private var lookupMin: Int32 { lookupOverride ?? (useRetrievalDrafts ? 3 : 0) }
    private var lookupConsensus: Bool { consensusOverride ?? useRetrievalDrafts }
    var lookupMode: (minimum: Int32, consensus: Bool) { (lookupMin, lookupConsensus) }
    var lookupDrafted = 0
    var lookupAccepted = 0
    var mtpPosAcc = [Int](repeating: 0, count: MTPDraftBudget.splitMax)
    private var splitCheckpoint: SplitGdnCheckpoint?
    private(set) var splitBlocks = 0
    private(set) var splitTailRows = 0

    // Unfakeable live CoreAI ANE execution counters (incremented ONLY after InferenceFunction completes!)
    var aneCallsTotal: UInt64 = 0
    var aneActiveMsTotal: Double = 0
    var aneCallsSession: UInt64 = 0
    let aneDeviceArch: String
    let aneBundleCount: Int
    let aneLayerCount: Int

    @inline(__always)
    private func encodeANE(
        _ fn: InferenceFunction,
        inputs: [String: InferenceFunction.AsyncValue],
        outputs outPairs: [(String, HybridBuf)]
    ) throws {
        try encodeANEImpl(fn, inputs: inputs, outputs: outPairs, to: stream)
        aneCallsTotal += 1
        aneCallsSession += 1
    }

    private func runANE(
        _ fn: InferenceFunction,
        inputs: [String: InferenceFunction.AsyncValue],
        outputs outPairs: [(String, HybridBuf)]
    ) async throws {
        let t0 = CFAbsoluteTimeGetCurrent()
        try encodeANEImpl(fn, inputs: inputs, outputs: outPairs, to: stream)
        await stream.currentWorkCompleted()
        let dtMs = (CFAbsoluteTimeGetCurrent() - t0) * 1e3
        aneCallsTotal += 1
        aneCallsSession += 1
        aneActiveMsTotal += dtMs
    }

    private var totalSessionAneCalls: UInt64 {
        let tot = aneCallsSession + (aneShExpRunner?.sessionCalls ?? 0) + (prefillShRunner?.sessionCalls ?? 0)
        liveAneCallsLock.withLock { $0 = tot }
        return tot
    }

    func getAneTelemetry() -> (calls: UInt64, sessionCalls: UInt64, ms: Double, bundles: Int, arch: String, ctxLimit: Int, gdnLayers: Int, shExpActive: Bool, shExpAdaptive: Bool) {
        let shC = (aneShExpRunner?.calls ?? 0) + (prefillShRunner?.calls ?? 0)
        let shW = (aneShExpRunner?.waitMs ?? 0) + (prefillShRunner?.waitMs ?? 0)
        let sessionTot = totalSessionAneCalls
        return (aneCallsTotal + shC, sessionTot, aneActiveMsTotal + shW, aneBundleCount + (aneShExpRunner != nil ? 1 : 0) + (prefillShRunner != nil ? 1 : 0), aneDeviceArch, ctxLimit, aneLayerCount, aneShExpEnabled, adaptiveShExpMode != "off")
    }

    struct AdaptiveShExpTurnTracker: Sendable {
        var switchedAt: CFAbsoluteTime
        var prevSampleAt: CFAbsoluteTime
        var prevCyc: Int = 0
        var prevHeadMs: Double = 0.0
        var allowedBurstSec: Double = 0.0
        var highHeadStreak: Int = 0
    }

    private func setAneShExpEnabled(_ enable: Bool, zone: String, reason: String) {
        guard let r = aneShExpRunner else { return }
        let changed = (enable != aneShExpEnabled)
        if changed {
            if enable {
                q4h_m4_hybrid_set_ane_shexp(
                    eng, Unmanaged.passUnretained(r).toOpaque(),
                    q4hAneShExpLaunchTrampoline, q4hAneShExpWaitTrampoline,
                    r.inBuf.baseAddress, Int32(r.inBuf.strideElems(1)),
                    UnsafeRawPointer(r.outBuf.baseAddress), Int32(r.outBuf.strideElems(1))
                )
            } else {
                q4h_m4_hybrid_set_ane_shexp(eng, nil, nil, nil, nil, 0, nil, 0)
            }
            aneShExpEnabled = enable
        }
        adaptiveShExpZone = zone
        let isActive = aneShExpEnabled
        let curBudget = gpuBurstBudgetSec
        liveShExpStateLock.withLock { st in
            st.active = isActive
            st.zone = zone
            st.budgetSec = curBudget
            if changed { st.switches += 1 }
        }
        liveShExpReasonLock.withLock { $0 = reason }
        if changed {
            print("[AdaptiveShExp] switched -> \(enable ? "40L_ANE" : "GPU") [\(zone)] (\(reason))")
            fflush(stdout)
        }
    }

    /// Computes initial GPU vs 40L ANE ShExp state for a new turn:
    /// - `"clpc"` (default): starts on GPU when nominal, pos < 16K, and cooled/idle (>=6s or budget>=6s),
    ///   then lets the live 2-window LM-head CLPC detector switch to 40L ANE at the true P-state cliff
    ///   (~25s passive, ~40s active cooling) instead of cutting off early at a fixed 15s timer.
    /// - `"proactive"` / `"duty"`: legacy 15s leaky-bucket timer + headMs check.
    func beginAdaptiveShExpTurn(prefillSec: Double, now: CFAbsoluteTime) -> AdaptiveShExpTurnTracker {
        var tr = AdaptiveShExpTurnTracker(switchedAt: now, prevSampleAt: now)
        guard adaptiveShExpMode != "off", aneShExpRunner != nil else { return tr }
        let maxBudget = (adaptiveShExpMode == "clpc") ? 60.0 : 15.0
        let idleSec = lastDecodeEndedAt > 0 ? max(0.0, now - lastDecodeEndedAt - prefillSec) : 60.0
        gpuBurstBudgetSec = min(maxBudget, gpuBurstBudgetSec + idleSec * 0.5)
        gpuBurstBudgetSec = max(0.0, gpuBurstBudgetSec - prefillSec * 0.6)
        let isNominal = (ProcessInfo.processInfo.thermalState == .nominal)
        if !isNominal {
            gpuBurstBudgetSec = 0.0
        }
        let maxBurstForPos = 15.0 * max(0.0, 1.0 - Double(pos) / 16384.0)
        let startOnGpu: Bool
        let allowed: Double
        switch adaptiveShExpMode {
        case "clpc":
            startOnGpu = isNominal && (pos < 16384) && (idleSec >= 6.0 || gpuBurstBudgetSec >= 6.0)
            allowed = 0.0 // Driven by live 2-window CLPC headMs detector, no hardcoded 15s cutoff
        case "reactive":
            let raw = (isNominal && idleSec >= 10.0) ? 15.0 : 0.0
            allowed = (raw >= 3.0) ? raw : 0.0
            startOnGpu = (allowed >= 3.0)
        case "proactive", "duty":
            let raw = min(gpuBurstBudgetSec, maxBurstForPos)
            allowed = (raw >= 3.0) ? raw : 0.0
            startOnGpu = (allowed >= 3.0)
        default:
            allowed = 0.0
            startOnGpu = false
        }
        tr.allowedBurstSec = allowed
        let curBudget = gpuBurstBudgetSec
        liveShExpStateLock.withLock { st in
            st.budgetSec = curBudget
            st.allowedBurstSec = allowed
        }
        if startOnGpu {
            setAneShExpEnabled(
                false,
                zone: "gpu_burst",
                reason: String(format: "turn_start(%@,idle=%.0fs,pf=%.1fs,pos=%d,bud=%.1fs)",
                               adaptiveShExpMode, idleSec, prefillSec, pos, gpuBurstBudgetSec)
            )
        } else {
            setAneShExpEnabled(
                true,
                zone: "ane_sustained",
                reason: String(format: "turn_start_ane(%@,th=%@,idle=%.0fs,pf=%.1fs,pos=%d,bud=%.1fs)",
                               adaptiveShExpMode, hybridThermalStrPublic(), idleSec, prefillSec, pos, gpuBurstBudgetSec)
            )
        }
        return tr
    }

    /// Updates adaptive ShExp state every 4 MTP cycles.
    /// In `"clpc"` mode, switches GPU -> 40L ANE on:
    ///   1. 2 consecutive 4-cycle windows with LM-head GPU time `headMs4 >= 7.5 ms` (after 16-cycle warmup)
    ///      — ignores single-cycle OS preemption spikes while catching the true CLPC GPU P-state drop in ~1s.
    ///   2. `thermalState != .nominal`.
    func stepAdaptiveShExpTurn(_ tr: inout AdaptiveShExpTurnTracker, now: CFAbsoluteTime) {
        guard adaptiveShExpMode != "off", aneShExpRunner != nil, (mtpCycles - tr.prevCyc) >= 4 else { return }
        let dc = max(1, mtpCycles - tr.prevCyc)
        let dt = max(0.0, now - tr.prevSampleAt)
        let m4Cur = getM4Stats()
        let headMs4 = (m4Cur.ms_head - tr.prevHeadMs) / Double(dc)
        tr.prevCyc = mtpCycles
        tr.prevHeadMs = m4Cur.ms_head
        tr.prevSampleAt = now

        let thermalNotNominal = (ProcessInfo.processInfo.thermalState != .nominal)
        let inModeSec = now - tr.switchedAt

        if !aneShExpEnabled {
            if adaptiveShExpZone == "gpu_burst" {
                gpuBurstBudgetSec = max(0.0, gpuBurstBudgetSec - dt)
                let hitHead: Bool
                let hitTime: Bool
                if adaptiveShExpMode == "clpc" {
                    // Skip first 16 cycles (~1.5s) for cold mmap LM-head page faults; require 2 consecutive
                    // 4-cycle windows >= 7.5ms so single-cycle OS hiccups never false-trip GPU -> ANE.
                    if mtpCycles >= 16 && headMs4 >= 7.5 {
                        tr.highHeadStreak += 1
                    } else {
                        tr.highHeadStreak = 0
                    }
                    hitHead = (tr.highHeadStreak >= 2)
                    hitTime = false
                } else {
                    hitHead = (mtpCycles >= 16) && (headMs4 >= 7.8)
                    hitTime = (adaptiveShExpMode == "proactive" || adaptiveShExpMode == "duty") && (inModeSec >= tr.allowedBurstSec)
                }
                if hitHead || hitTime || thermalNotNominal {
                    if hitHead || thermalNotNominal {
                        gpuBurstBudgetSec = 0.0
                    }
                    let triggerTag: String
                    if thermalNotNominal {
                        triggerTag = "thermal(\(hybridThermalStrPublic()))"
                    } else if hitHead {
                        triggerTag = (adaptiveShExpMode == "clpc") ? "clpc_head2" : "head"
                    } else {
                        triggerTag = "timer"
                    }
                    setAneShExpEnabled(
                        true,
                        zone: "ane_sustained",
                        reason: String(format: "%@:%@ t=%.1fs cyc=%d head=%.2fms",
                                       adaptiveShExpMode, triggerTag, inModeSec, mtpCycles, headMs4)
                    )
                    tr.switchedAt = now
                } else {
                    let curBudget = gpuBurstBudgetSec
                    liveShExpStateLock.withLock { st in st.budgetSec = curBudget }
                }
            }
        } else {
            // Stay on 40L ANE ShExp for the rest of sustained/warm turns so GPU wattage stays
            // lower and CLPC can recover from Mid/Floor back toward Peak P-state.
            if adaptiveShExpMode == "duty" && inModeSec >= 40.0 && headMs4 <= 6.0 && !thermalNotNominal && pos < 12288 {
                tr.allowedBurstSec = 12.0
                setAneShExpEnabled(false, zone: "gpu_burst", reason: String(format: "duty_recover t=%.1fs head=%.1fms", inModeSec, headMs4))
                tr.switchedAt = now
            }
        }
    }

    func endDecode() {
        q4h_m4_hybrid_end_decode(eng)
    }

    func sharedDecodeStats() -> (worker: Bool, calls: UInt64, waitMs: Double, mode: String,
                                 dispatchMs: Double, encodeMs: Double, drainMs: Double,
                                 coreWallMs: Double, coreThreadMs: Double)? {
        guard let runner = aneShExpRunner else { return nil }
        return (runner.usesWorker, runner.calls, runner.waitMs, runner.submitMode,
                Double(runner.dispatchNs) / 1e6, Double(runner.encodeNs) / 1e6, Double(runner.drainNs) / 1e6,
                Double(runner.coreAI.wallNs) / 1e6, Double(runner.coreAI.threadNs) / 1e6)
    }

    private struct CoreAIBundleTarget: Sendable {
        let label: String
        let url: URL
        let requiredFns: [String]
        let fallbackFns: [String]?
        let isVision: Bool

        init(label: String, url: URL, requiredFns: [String], fallbackFns: [String]?, isVision: Bool = false) {
            self.label = label
            self.url = url
            self.requiredFns = requiredFns
            self.fallbackFns = fallbackFns
            self.isVision = isVision
        }
    }

    private static func installedCoreAIBundleTargets() -> [CoreAIBundleTarget] {
        let fm = FileManager.default
        var targets: [CoreAIBundleTarget] = []
        let shDir = ModelWeightsManager.activeShExp40Dir()
        let shURL = ModelWeightsManager.resolveBundleURL(in: shDir, stem: "shexp_all40_t6")
        if ModelWeightsManager.usesZeroAne {
            // Pure Metal 4 GPU (M3 Macs, M5 Max/Ultra): skip LLM ANE bundles, only check optional Vision.
            if ModelWeightsManager.hasVisionAdapter() {
                let vDir = ModelWeightsManager.activeVisionDir()
                for i in 0..<Qwen4VisionEncoder.chunkFileNames.count {
                    let u = Qwen4VisionEncoder.resolveChunkURL(in: vDir, index: i)
                    if fm.fileExists(atPath: u.appendingPathComponent("metadata.json").path) {
                        targets.append(CoreAIBundleTarget(
                            label: "Vision \(i + 1)/3 (\(u.lastPathComponent))",
                            url: u,
                            requiredFns: ["n256", "n576", "n1024"],
                            fallbackFns: ["n256"],
                            isVision: true
                        ))
                    }
                }
            }
            return targets
        } else if ModelWeightsManager.usesShExpOnlyAne {
            if fm.fileExists(atPath: shURL.appendingPathComponent("metadata.json").path) {
                targets.append(CoreAIBundleTarget(
                    label: "ShExp 40L (decode)",
                    url: shURL,
                    requiredFns: ["L00_sh_t6", "L39_sh_t6"],
                    fallbackFns: nil
                ))
            }
            if ModelWeightsManager.hasVisionAdapter() {
                let vDir = ModelWeightsManager.activeVisionDir()
                for i in 0..<Qwen4VisionEncoder.chunkFileNames.count {
                    let u = Qwen4VisionEncoder.resolveChunkURL(in: vDir, index: i)
                    if fm.fileExists(atPath: u.appendingPathComponent("metadata.json").path) {
                        targets.append(CoreAIBundleTarget(
                            label: "Vision \(i + 1)/3 (\(u.lastPathComponent))",
                            url: u,
                            requiredFns: ["n256", "n576", "n1024"],
                            fallbackFns: ["n256"],
                            isVision: true
                        ))
                    }
                }
            }
            return targets
        }

        let t6Dir = ModelWeightsManager.activeT6Dir()
        for c in 0..<10 {
            let stem = String(format: "chunk_%02d_%02d", c * 4, c * 4 + 3)
            let u = ModelWeightsManager.resolveBundleURL(in: t6Dir, stem: stem)
            if fm.fileExists(atPath: u.appendingPathComponent("metadata.json").path) {
                let fns = (0..<3).map { String(format: "L%02d_t6", c * 4 + $0) }
                targets.append(CoreAIBundleTarget(
                    label: "Decode \(stem)",
                    url: u,
                    requiredFns: fns,
                    fallbackFns: nil
                ))
            }
        }
        if fm.fileExists(atPath: shURL.appendingPathComponent("metadata.json").path) {
            targets.append(CoreAIBundleTarget(
                label: "ShExp 40L",
                url: shURL,
                requiredFns: ["L00_sh_t6", "L39_sh_t6"],
                fallbackFns: nil
            ))
        }
        let p128Dir = ModelWeightsManager.activeP128Dir()
        for c in 0..<10 {
            let stem = String(format: "chunk_%02d_%02d", c * 4, c * 4 + 3)
            let u = ModelWeightsManager.resolveBundleURL(in: p128Dir, stem: stem)
            if fm.fileExists(atPath: u.appendingPathComponent("metadata.json").path) {
                let fns128 = (0..<3).map { String(format: "L%02d_p128", c * 4 + $0) }
                let fns64  = (0..<3).map { String(format: "L%02d_p64", c * 4 + $0) }
                targets.append(CoreAIBundleTarget(
                    label: "Prefill \(c + 1)/10 (\(stem))",
                    url: u,
                    requiredFns: fns128,
                    fallbackFns: fns64
                ))
            }
        }
        if ModelWeightsManager.hasVisionAdapter() {
            let vDir = ModelWeightsManager.activeVisionDir()
            for i in 0..<Qwen4VisionEncoder.chunkFileNames.count {
                let u = Qwen4VisionEncoder.resolveChunkURL(in: vDir, index: i)
                if fm.fileExists(atPath: u.appendingPathComponent("metadata.json").path) {
                    targets.append(CoreAIBundleTarget(
                        label: "Vision \(i + 1)/3 (\(u.lastPathComponent))",
                        url: u,
                        requiredFns: ["n256", "n576", "n1024"],
                        fallbackFns: ["n256"],
                        isVision: true
                    ))
                }
            }
        }
        return targets
    }

    private static func verifyFunctions(in model: AIModel, target: CoreAIBundleTarget) throws {
        var firstErr: Error?
        var allPrimaryOk = true
        for fn in target.requiredFns {
            do {
                guard try model.loadFunction(named: fn) != nil else {
                    throw NSError(domain: "Qwen4Hybrid", code: 311, userInfo: [
                        NSLocalizedDescriptionKey: "CoreAI loadFunction(\(fn)) returned nil"
                    ])
                }
            } catch {
                firstErr = error
                allPrimaryOk = false
                break
            }
        }
        if allPrimaryOk { return }
        if let fallbacks = target.fallbackFns {
            var allFallbackOk = true
            for fn in fallbacks {
                if (try? model.loadFunction(named: fn)) == nil {
                    allFallbackOk = false
                    break
                }
            }
            if allFallbackOk { return }
        }
        throw firstErr ?? NSError(domain: "Qwen4Hybrid", code: 312, userInfo: [
            NSLocalizedDescriptionKey: "CoreAI function verification failed for \(target.label)"
        ])
    }

    /// Loads, verifies all required `InferenceFunction`s, and immediately releases a single `AIModel`
    /// so peak RAM stays minimal. Uses multi-step backoff retries before ever purging & recompiling
    /// a cache entry so transient `coreaid`/`aned` settle delays never wipe healthy caches.
    private static func verifyOrRecompileSingleBundle(
        target: CoreAIBundleTarget,
        opts: SpecializationOptions,
        arch: String,
        onStaleRecompile: @escaping @Sendable () -> Void
    ) async throws -> (recompiled: Bool, elapsedSec: Double) {
        try Task.checkCancellation()
        let t0 = CFAbsoluteTimeGetCurrent()
        let retryDelaysNs: [UInt64] = [250_000_000, 600_000_000, 1_200_000_000]
        var bm1: Data? = nil
        var lastErr: Error? = nil

        for attempt in 0...retryDelaysNs.count {
            try Task.checkCancellation()
            if attempt > 0 {
                let waitMs = retryDelaysNs[attempt - 1] / 1_000_000
                CoreAIDebugLog.log("Qwen4CoreAI", "verify RETRY \(target.label) attempt=\(attempt) sleep=\(waitMs)ms")
                try? await Task.sleep(nanoseconds: retryDelaysNs[attempt - 1])
                try Task.checkCancellation()
            }
            let tAttempt = CFAbsoluteTimeGetCurrent()
            do {
                var m: AIModel? = try await AIModel(contentsOf: target.url, options: opts)
                if bm1 == nil { bm1 = m?.bookmarkData }
                try verifyFunctions(in: m!, target: target)
                let bm = m!.bookmarkData
                m = nil
                await CoreAICacheLedger.shared.record(
                    bundleName: target.url.lastPathComponent,
                    modelURL: target.url,
                    bookmarkData: bm,
                    deviceArch: arch
                )
                let dt = CFAbsoluteTimeGetCurrent() - t0
                CoreAIDebugLog.log("Qwen4CoreAI", String(format: "verify OK %@ attempt=%d elapsed=%.0fms", target.label, attempt, dt * 1000.0))
                return (recompiled: dt > 2.5, elapsedSec: dt)
            } catch let err {
                if err is CancellationError || Task.isCancelled { throw err }
                lastErr = err
                let attemptMs = (CFAbsoluteTimeGetCurrent() - tAttempt) * 1000.0
                CoreAIDebugLog.log("Qwen4CoreAI", String(format: "verify FAIL %@ attempt=%d elapsed=%.0fms err=%@", target.label, attempt, attemptMs, "\(err)"))
            }
        }

        try Task.checkCancellation()
        CoreAIDebugLog.log("Qwen4CoreAI", "verify PURGE_AND_RECOMPILE \(target.label) after \(retryDelaysNs.count + 1) attempts lastErr=\(String(describing: lastErr))")
        onStaleRecompile()
        if let bm1 {
            try? AIModelCache.deleteEntry(referencedBy: bm1)
        }
        try? AIModelCache.default.deleteEntries(for: target.url)
        try? await Task.sleep(nanoseconds: 250_000_000)
        try Task.checkCancellation()
        let tRebuild = CFAbsoluteTimeGetCurrent()
        var m2: AIModel? = try await AIModel(contentsOf: target.url, options: opts)
        try verifyFunctions(in: m2!, target: target)
        let bm2 = m2!.bookmarkData
        m2 = nil
        await CoreAICacheLedger.shared.record(
            bundleName: target.url.lastPathComponent,
            modelURL: target.url,
            bookmarkData: bm2,
            deviceArch: arch
        )
        let dt = CFAbsoluteTimeGetCurrent() - t0
        CoreAIDebugLog.log("Qwen4CoreAI", String(format: "verify POST_REBUILD_OK %@ rebuild=%.0fms total=%.0fms", target.label, (CFAbsoluteTimeGetCurrent() - tRebuild) * 1000.0, dt * 1000.0))
        return (recompiled: true, elapsedSec: dt)
    }

    /// Sequentially verifies, repairs stale entries, and compiles every installed CoreAI ANE bundle on disk
    /// (decode chunks + shared expert + all 10 long-context prefill chunks on A20 Pro;
    /// 40L shared expert on single-ANE A19 Pro / Mac) so both startup ("on login") and
    /// "Clear & Rebuild" guarantee every bundle is hot in `AIModelCache` before the engine becomes Ready.
    static func precompileAllCoreAIBundles(
        isStartupCheck: Bool = false,
        onProgress: @escaping @Sendable (Int, Int, String) -> Void,
        onRecompileNotice: (@Sendable (String) -> Void)? = nil
    ) async throws -> Int {
        if CoreAICacheGuard.noCacheMutations { return 0 }
        await streamCompileGate.acquire()
        defer { Task { await streamCompileGate.release() } }
        try Task.checkCancellation()
        setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", ModelWeightsManager.aneBondedMode, 1)
        let docs = ModelWeightsManager.documentsDir
        let arch = AIModel.deviceArchitectureName
        let aneOpts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let visionOpts = Qwen4VisionEncoder.specializationOptions
        let targets = installedCoreAIBundleTargets()
        let total = targets.count
        guard total > 0 else {
            await CoreAICacheLedger.shared.markVerifiedInCurrentProcess(true)
            return 0
        }

        let tAll = CFAbsoluteTimeGetCurrent()
        var doneCount = 0
        var recompiledCount = 0
        for (idx, item) in targets.enumerated() {
            try Task.checkCancellation()
            let itemOpts = item.isVision ? visionOpts : aneOpts
            let backendTag = (item.isVision && Qwen4VisionEncoder.preferredComputeUnit == .gpu) ? "GPU" : "ANE"
            let actionVerb = isStartupCheck ? "Checking" : "Compiling"
            onProgress(idx, total, "\(actionVerb) CoreAI \(backendTag) \(idx + 1)/\(total): \(item.label)...")
            let res = try await verifyOrRecompileSingleBundle(
                target: item,
                opts: itemOpts,
                arch: arch,
                onStaleRecompile: {
                    let msg = "Stale CoreAI \(backendTag) cache detected at startup (\(idx + 1)/\(total): \(item.label)) — purging & recompiling now so prefill runs at full speed..."
                    onRecompileNotice?(msg)
                    onProgress(idx, total, "Recompiling stale \(backendTag) \(idx + 1)/\(total): \(item.label)...")
                }
            )
            if res.recompiled {
                recompiledCount += 1
                HybridMemoryPressureMonitor.shared.clearPending()
                if isStartupCheck {
                    onRecompileNotice?(String(format: "Compiled CoreAI %@ cache at startup (%d/%d: %@ in %.1fs) — finishing remaining bundles before Ready...", backendTag, idx + 1, total, item.label, res.elapsedSec))
                }
            }
            doneCount += 1
            let doneVerb = res.recompiled ? "Compiled" : (isStartupCheck ? "Verified" : "Cached")
            onProgress(doneCount, total, String(format: "%@ CoreAI %@ %d/%d: %@ (%.1fs)", doneVerb, backendTag, doneCount, total, item.label, res.elapsedSec))
        }
        let totalSec = CFAbsoluteTimeGetCurrent() - tAll
        CoreAIDebugLog.log("Qwen4CoreAI", String(format: "%@ complete: %d/%d bundles ready (%d compiled, %.1fs total, arch=%@, mode=%@)",
                     isStartupCheck ? "Startup verify" : "Full rebuild", doneCount, total, recompiledCount, totalSec, arch, ModelWeightsManager.aneBondedMode))
        _ = await CoreAICacheLedger.shared.auditAndPurgeIfVersionChanged(docs: docs, deviceArch: arch)
        await CoreAICacheLedger.shared.markVerifiedInCurrentProcess(true)
        return doneCount
    }

    private static func loadBundlesAndVerify(
        aneDir: URL,
        chunkIndices: [Int],
        aneMask: UInt64,
        dev: MTLDevice,
        eng: OpaquePointer,
        onProgress: @escaping @Sendable (String) -> Void
    ) async throws -> ([AIModel], [LayerSlot?]) {
        if CoreAICacheGuard.noCacheMutations && (!chunkIndices.isEmpty || aneMask != 0) {
            throw NSError(
                domain: "Qwen4Hybrid",
                code: 91,
                userInfo: [NSLocalizedDescriptionKey: "-no_cache_mutations forbids loading/compiling CoreAI ANE chunks (mask=0x\(String(aneMask, radix: 16)))"]
            )
        }
        let t0 = CFAbsoluteTimeGetCurrent()
        setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", ModelWeightsManager.aneBondedMode, 1)
        let aneOpts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let stems = chunkIndices.map { String(format: "chunk_%02d_%02d", $0 * 4, $0 * 4 + 3) }
        let arch = AIModel.deviceArchitectureName
        let maskLayers = aneMask.nonzeroBitCount
        onProgress("Loading \(stems.count) INT8 Mode-\(ModelWeightsManager.aneBondedMode) ANE chunks (\(maskLayers)/40L, \(arch))...")

        // Serialize AIModel specialization to avoid spawning concurrent libODIECompiler
        // thread pools during first-run CoreAI ANE compilation.
        var chunks: [AIModel] = []
        chunks.reserveCapacity(stems.count)
        for (i, stem) in stems.enumerated() {
            let u = ModelWeightsManager.resolveBundleURL(in: aneDir, stem: stem)
            let n = u.lastPathComponent
            let tb0 = CFAbsoluteTimeGetCurrent()
            let m = try await AIModel(contentsOf: u, options: aneOpts)
            let bSec = CFAbsoluteTimeGetCurrent() - tb0
            chunks.append(m)
            await CoreAICacheLedger.shared.record(
                bundleName: n,
                modelURL: u,
                bookmarkData: m.bookmarkData,
                deviceArch: arch
            )
            let verb = bSec > 3.0 ? "Compiled" : "Loaded"
            onProgress(String(format: "%@ ANE %d/%d: %@ (%.1fs) | fp=%.0f MB",
                              verb, i + 1, stems.count,
                              stem,
                              CFAbsoluteTimeGetCurrent() - t0, hybridPhysFootprintMBPublic()))
        }
        let modeStr = getenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE").map { String(cString: $0) } ?? "unset"
        print(String(format: "[ANE_MEM] mode=%@ | after %d INT8 AIModels (%d/40L mask=0x%llx): fp=%.1f MB | avail=%.1f MB",
                     modeStr, chunks.count, maskLayers, aneMask, hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic()))

        #if DEBUG
        // Test hook: Q4H_FAKE_SETUP_FAILS=N makes the first N setups fail.
        if let v = ProcessInfo.processInfo.environment["Q4H_FAKE_SETUP_FAILS"], let n = Int(v), Self.fakeSetupFails < n {
            Self.fakeSetupFails += 1
            throw NSError(domain: "Qwen4Hybrid", code: 77, userInfo: [NSLocalizedDescriptionKey: "injected ANE setup failure \(Self.fakeSetupFails)"])
        }
        #endif
        var ls = [LayerSlot?](repeating: nil, count: 40)
        var nGdnLoaded = 0
        var nQsaLoaded = 0
        for (ci, chunkId) in chunkIndices.enumerated() {
            let m = chunks[ci]
            for off in 0..<4 {
                let il = chunkId * 4 + off
                if (aneMask & (1 << UInt64(il))) == 0 { continue }
                let qsa = (il % 4 == 3)
                let qSlot = qsa ? (il / 4) : -1
                ls[il] = try LayerSlot(index: il, isQSA: qsa, qsaSlot: qSlot, model: m, dev: dev, eng: eng)
                if qsa { nQsaLoaded += 1 } else { nGdnLoaded += 1 }
            }
        }
        print(String(format: "[ANE_MEM] after %d INT8 ANE layers (%d GDN + %d QSA bufs): fp=%.1f MB | avail=%.1f MB",
                     nGdnLoaded + nQsaLoaded, nGdnLoaded, nQsaLoaded, hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic()))
        let hwLoad = HardwareProfile.current()
        onProgress(String(format: "Loaded %d/40L INT8 Mode-%@ ANE + %d/40L %@ | fp=%.0f MB | avail=%.0f MB",
                          nGdnLoaded + nQsaLoaded, hwLoad.aneBondedMode, 40 - (nGdnLoaded + nQsaLoaded), hwLoad.gpuEngineLabel,
                          hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic()))
        return (chunks, ls)
    }

    init(moeCacheMiB: Int = hybridDefaultExpertCapMiB, maxCtx: Int = 16384, aneLayers: Int = Qwen4HybridSession.defaultAneLayers, aneMaskOverride: UInt64? = nil, aneQuant: String = "int8", longPrefill: HybridLongPrefill = .automatic, kvCacheFormat: HybridKVCacheFormat = .fp16, gpuDecodeShared: Bool = HardwareProfile.current().defaultGpuDecodeShared, decodeSharedMode: HybridDecodeSharedMode? = nil, pinExpertCache: Bool = false, preemptPrefetchMode: Int = 0, naxInt8Prefill: Bool? = nil, onProgress: @escaping @Sendable (String) -> Void, onCacheRecompileNotice: (@Sendable (String) -> Void)? = nil, onCacheStageProgress: (@Sendable (Int, Int, String) -> Void)? = nil) async throws {
        let hwProfile = HardwareProfile.current()
        // Keep interactive defaults aligned with CLI: 1500 us SharedEvent poll window prevents XNU CLPC
        // from demoting low-duty-cycle waitUntilCompleted() decode threads to E-cores on sustained runs;
        // automatically drops to 0 us in Low Power Mode to save battery/CPU.
        // Explicit Q4H_SPIN_US env or CLI -spin_us still overrides.
        setenv("Q4H_SPIN_US", "\(hwProfile.defaultSpinUs)", 0)
        setenv("Q4H_POLL_NS", "6000", 0)
        setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", hwProfile.aneBondedMode, 1)
        if let i8Prefill = naxInt8Prefill {
            if i8Prefill {
                unsetenv("Q4H_I8_PREFILL")
            } else {
                setenv("Q4H_I8_PREFILL", "0", 1)
            }
        }
        let noCacheMutations = CoreAICacheGuard.noCacheMutations
        let fm = FileManager.default
        let docs = ModelWeightsManager.documentsDir
        if !noCacheMutations {
            for oldName in ["ane_h19p_lut4", "ane_h19p_p128", "ane_h19p_t6_p128", "ane_h19p_m2", "ane_h19p_m2_p32", "ane_h19p_m2_p64_2d", "ane_h19p_m2_p64_lut6", "ane_h19p_m2_p64_lut4", "ane_h19p_m2_probe_int8", "ane_h19p_m2_probe_p128", "ane_h19p_m2_probe_p256", "ane_h19p_m2_t6_b6_probe", "ane_h19p_m2_t6_b8_probe", "ane_h19p_m2_p64_int8/small_weights_compact_v1.bin", "ane_h19p_m2_p64_int8/small_weights_compact_v1.json"] {
                let oldDir = docs.appendingPathComponent(oldName)
                if fm.fileExists(atPath: oldDir.path) { try? fm.removeItem(at: oldDir) }
            }
        }
        let procArgs = ProcessInfo.processInfo.arguments
        let forceP64 = procArgs.contains("-ane_pf_p64")
        let wantT6Decode: Bool = {
            if let i = procArgs.firstIndex(of: "-ane_t6_decode"), i + 1 < procArgs.count, let v = Int(procArgs[i + 1]) { return v != 0 }
            return true
        }()
        let p128Dir = ModelWeightsManager.activeP128Dir()
        let t6Dir   = ModelWeightsManager.activeT6Dir()
        let hasP128Bundle = !forceP64 && ModelWeightsManager.hasBundle(in: p128Dir, stem: "chunk_00_03")
        let smallDir: URL = {
            for cand in [
                docs,
                p128Dir,
                docs.appendingPathComponent(ModelWeightsManager.aneSubdir),
                docs.appendingPathComponent("ane_h19p_m2_p64_int8"),
                docs.appendingPathComponent("ane_h19p_chunks4"),
            ] {
                if fm.fileExists(atPath: cand.appendingPathComponent("small_weights.bin").path) &&
                   fm.fileExists(atPath: cand.appendingPathComponent("small_weights_manifest.json").path) {
                    return cand
                }
            }
            return docs
        }()
        let resolvedTier = ModelWeightsManager.resolvedInstalledTier ?? .iq2_s
        var ggufPath = docs.appendingPathComponent(resolvedTier.fileName).path
        modelKey = ""
        if let other = Self.modelOverride(ProcessInfo.processInfo.environment["Q4H_MODEL_GGUF"]) {
            guard let key = Self.modelFileKey(other) else {
                let msg = "Q4H_MODEL_GGUF: no readable file at \(other)"
                print("[q4h] FATAL: \(msg)")
                throw NSError(domain: "Qwen4Hybrid", code: 1, userInfo: [NSLocalizedDescriptionKey: msg])
            }
            ggufPath = other
            modelKey = key
            print("[q4h] target GGUF from Q4H_MODEL_GGUF: \(other)")
        } else if resolvedTier != .iq2_s {
            modelKey = Self.modelFileKey(ggufPath) ?? "|tier=\(resolvedTier.rawValue)"
            print("[q4h] target GGUF from Model Precision tier \(resolvedTier.rawValue): \(ggufPath)")
        }
        let plePath  = docs.appendingPathComponent("Qwen4-35B-A3B-engram-IQ4_NL.gguf_file").path
        let mtpPath  = docs.appendingPathComponent("mtp-Qwen4-35B-A3B-Q4_K.gguf").path
        let smallBin = smallDir.appendingPathComponent("small_weights.bin").path
        let smallMan = smallDir.appendingPathComponent("small_weights_manifest.json").path

        if fm.fileExists(atPath: mtpPath) {
            setenv("Q4H_MTP_GGUF", mtpPath, 1)
        } else {
            unsetenv("Q4H_MTP_GGUF")
        }

        let chunkIndices: [Int]
        var mask: UInt64 = 0
        if let ov = aneMaskOverride {
            mask = ov & ((UInt64(1) << 40) - 1)
            var cset = Set<Int>()
            for il in 0..<40 where (mask & (1 << UInt64(il))) != 0 { cset.insert(il / 4) }
            chunkIndices = cset.sorted()
        } else if aneLayers == 3 || aneLayers == 6 || aneLayers == 9 || aneLayers == 12 || aneLayers == 15 {
            switch aneLayers {
            case 3:  chunkIndices = [0]
            case 6:  chunkIndices = [0, 4]
            case 9:  chunkIndices = [0, 4, 8]
            case 12: chunkIndices = [0, 2, 6, 8]
            default: chunkIndices = [0, 2, 4, 6, 8]
            }
            for c in chunkIndices { mask |= (UInt64(0x7) << UInt64(c * 4)) }
        } else {
            chunkIndices = Self.interleavedChunkIndices(aneLayers: aneLayers)
            for c in chunkIndices {
                for off in 0..<4 { mask |= (1 << UInt64(c * 4 + off)) }
            }
        }
        let maskHasQsa = (mask & 0x8888888888) != 0
        let allT6Present = !maskHasQsa && !chunkIndices.isEmpty && chunkIndices.allSatisfy { c in
            ModelWeightsManager.hasBundle(in: t6Dir, stem: String(format: "chunk_%02d_%02d", c * 4, c * 4 + 3))
        }
        let useT6DecodeDir = wantT6Decode && (aneQuant != "lut4") && allT6Present
        let decodeAneDir: URL
        let prefillAneDir: URL
        if aneQuant == "lut4" {
            decodeAneDir = docs.appendingPathComponent("ane_\(ModelWeightsManager.aneArchTag)_m2_p64_lut4")
            prefillAneDir = decodeAneDir
        } else if useT6DecodeDir {
            decodeAneDir = t6Dir
            prefillAneDir = hasP128Bundle ? p128Dir : docs.appendingPathComponent(ModelWeightsManager.aneSubdir)
        } else if hasP128Bundle && !maskHasQsa {
            decodeAneDir = p128Dir
            prefillAneDir = p128Dir
        } else {
            decodeAneDir = docs.appendingPathComponent(ModelWeightsManager.aneSubdir)
            prefillAneDir = decodeAneDir
        }
        let aneDir = decodeAneDir
        let maskLayerCnt = mask.nonzeroBitCount

        try Task.checkCancellation()
        let settings = ProcessInfo.processInfo.environment

        if noCacheMutations {
            if mask != 0 || !chunkIndices.isEmpty {
                throw NSError(
                    domain: "Qwen4Hybrid",
                    code: 91,
                    userInfo: [NSLocalizedDescriptionKey: "-no_cache_mutations requires -ane_layers 0 (got mask=0x\(String(mask, radix: 16)), chunks=\(chunkIndices.count))"]
                )
            }
            let explicitAneShExpOn: Bool = {
                if let i = procArgs.firstIndex(of: "-ane_shexp"), i + 1 < procArgs.count, let v = Int(procArgs[i + 1]) { return v != 0 }
                if let e = getenv("Q4H_ANE_SHEXP"), let v = Int(String(cString: e)) { return v != 0 }
                return false
            }()
            if explicitAneShExpOn {
                throw NSError(
                    domain: "Qwen4Hybrid",
                    code: 92,
                    userInfo: [NSLocalizedDescriptionKey: "-no_cache_mutations forbids explicit -ane_shexp / Q4H_ANE_SHEXP"]
                )
            }
            if settings["Q4H_ANE_PF_SH"] == "1" || settings["Q4H_ANE_PF_SH"] == "2" {
                throw NSError(
                    domain: "Qwen4Hybrid",
                    code: 93,
                    userInfo: [NSLocalizedDescriptionKey: "-no_cache_mutations forbids Q4H_ANE_PF_SH=\(settings["Q4H_ANE_PF_SH"] ?? "")"]
                )
            }
            if let i = procArgs.firstIndex(of: "-pf_stream_0l"), i + 1 < procArgs.count, let v = Int(procArgs[i + 1]), v != 0 {
                throw NSError(
                    domain: "Qwen4Hybrid",
                    code: 94,
                    userInfo: [NSLocalizedDescriptionKey: "-no_cache_mutations forbids explicit -pf_stream_0l \(v)"]
                )
            }
        } else {
            // Hard pre-CoreAI safety guard (runs BEFORE q4h_init so incompatible bundles fail fast with ~0 RAM allocated):
            // never feed iOS 27.2-compiled (MPSGraph 7.1+ / coreai-build-3605+) bundles into CoreAI on iOS 27.0 / 27.1.
            if !ModelWeightsManager.isIOS27_2OrLater {
                let incompatible = ModelWeightsManager.findIncompatible27_2Bundles()
                if !incompatible.isEmpty {
                    let sample = incompatible.first.map { "\($0.bundleName): \($0.detail)" } ?? "27.2+"
                    _ = await CoreAICacheLedger.shared.purgeAllLoggedAndDefault()
                    throw NSError(
                        domain: "Qwen4Hybrid",
                        code: 27,
                        userInfo: [NSLocalizedDescriptionKey: "Incompatible iOS 27.2 CoreAI ANE bundle (\(sample)) on iOS \(ModelWeightsManager.detectedIOSVersion). CoreAI & Metal caches were purged — download the compatible '27.0' branch ANE bundles."]
                    )
                }
            }

            // Proactive versioned CoreAI cache audit + startup pre-verification/pre-compilation of ALL installed ANE
            // bundles (decode + shared expert + all 10 long-context prefill chunks) BEFORE q4h_init allocates Metal/SLRU RAM.
            // This guarantees any OS/app update or iOS cache eviction is detected and recompiled at launch ("on login"),
            // never mid-inference on the first 2K/4K prefill!
            let cacheAudit = await CoreAICacheLedger.shared.auditAndPurgeIfVersionChanged(
                docs: docs,
                deviceArch: AIModel.deviceArchitectureName
            )
            if cacheAudit.requiresRecompile, let reason = cacheAudit.reason {
                let compileHint = ModelWeightsManager.usesShExpOnlyAne
                    ? "Compiling CoreAI ANE cache now (~10–25s). Future launches load from cache in <1s."
                    : "Compiling all decode, shared-expert, and prefill CoreAI ANE bundles now at startup so first prefill runs at full speed."
                let notice = "\(reason). \(cacheAudit.purgedOldCache ? "Old ANE cache was automatically removed. " : "")\(compileHint)"
                print("[CoreAICache] RECOMPILE REQUIRED: \(notice)")
                fflush(stdout)
                onCacheRecompileNotice?(notice)
                onProgress("CoreAI recompile required: \(reason)...")
            }

            // Zero-ANE machines (M3, M5 Max / Ultra) have no LLM bundles, but the optional Vision Adapter still runs on
            // the ANE: verify / compile it at startup too, or its first image pays the compile.
            if (!ModelWeightsManager.usesZeroAne || ModelWeightsManager.hasVisionAdapter()) && settings["Q4H_SKIP_BOOT_CACHE_VERIFY"] != "1" {
                let alreadyVerified = await CoreAICacheLedger.shared.isVerifiedInCurrentProcess()
                if cacheAudit.requiresRecompile || !alreadyVerified {
                    _ = try await Self.precompileAllCoreAIBundles(
                        isStartupCheck: !cacheAudit.requiresRecompile,
                        onProgress: { done, total, detail in
                            onCacheStageProgress?(done, total, detail)
                            onProgress(detail)
                        },
                        onRecompileNotice: onCacheRecompileNotice
                    )
                    onCacheStageProgress?(0, 0, "")
                    try Task.checkCancellation()
                }
            }
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        let kvHintMiB = Int((Double(maxCtx) / 1024.0 * kvCacheFormat.mibPer1K).rounded())
        q4h_set_init_kv_hint_mib(Int32(kvHintMiB))
        onProgress("Initializing Hybrid Engine (\(maskLayerCnt)L ANE INT8 + \(40 - maskLayerCnt)L Metal 4 NAX, SLRU \(moeCacheMiB) MiB)...")
        guard let e = q4h_init(ggufPath, plePath, smallBin, smallMan, Int32(moeCacheMiB)) else {
            if Task.isCancelled { throw CancellationError() }
            throw NSError(domain: "Qwen4Hybrid", code: 1, userInfo: [NSLocalizedDescriptionKey: "q4h_init failed"])
        }
        if Task.isCancelled {
            q4h_free(e)
            throw CancellationError()
        }
        q4h_qsa_init_mask(e, Int32(maxCtx), mask)
        // Preserve the full 30-layer streamed prefill when benchmarking
        // lighter T6 residency. Layer zero owns the Accelerate PLE handoff.
        // Keep other masks and short-context sessions on their usual path.
        let wantsLong = settings["Q4H_DUO_LONG"].map { $0 == "1" } ?? (longPrefill != .automatic)
        let reducedT6 = wantsLong && maxCtx > 16384 && (mask == 0x7 || mask == 0x1)
        let archLower = AIModel.deviceArchitectureName.lowercased()
        // On 0L+40Sh architectures (single-ANE A19 Pro h18p and macOS Apple Silicon), enable Metal 4
        // decode layer views without turning on dual-ANE iOS Duo defaults.
        if ModelWeightsManager.usesShExpOnlyAne && mask == 0 && settings["Q4H_DECODE_LAYER_VIEWS"] == nil {
            setenv("Q4H_DECODE_LAYER_VIEWS", "1", 0)
        }
        let duo = (archLower.hasPrefix("h19") || archLower.hasPrefix("h18")) && useT6DecodeDir && hasP128Bundle &&
            (mask == 0x70007 || reducedT6) && settings["Q4H_DUO_AUTO"] != "0"
        q4h_m4_set_kv_fmt(e, kvCacheFormat.cValue)
        guard q4h_m4_init_hybrid_configured(e, Int32(maxCtx), mask, duo, longPrefill.profile) else {
            q4h_free(e)
            if Task.isCancelled { throw CancellationError() }
            throw NSError(domain: "Qwen4Hybrid", code: 2, userInfo: [NSLocalizedDescriptionKey: "q4h_m4_init_hybrid failed"])
        }
        if Task.isCancelled {
            q4h_free(e)
            throw CancellationError()
        }
        if pinExpertCache {
            // Mode 17 = pin prefill seeds (bit 1) + pin decode fill slots (bit 16),
            // strictly capped at <= 1,600 MiB and paused automatically when avail < 1,400 MiB or system wired > 56%.
            q4h_m4_set_lock_slab(e, 17, 1600)
        }
        if preemptPrefetchMode > 0 {
            q4h_m4_set_preempt_prefetch(e, Int32(preemptPrefetchMode))
        }
        let dev = Unmanaged<MTLDevice>.fromOpaque(q4h_get_metal_device(e)!).takeUnretainedValue()
        let queue = Unmanaged<MTLCommandQueue>.fromOpaque(q4h_get_metal_queue(e)!).takeUnretainedValue()
        // Dedicated independent MTLCommandQueue for CoreAI ComputeStream so ANE executes 100% concurrently with Metal GPU MoE!
        let aneQueue = dev.makeCommandQueue() ?? queue
        let cs = ComputeStream(commandQueue: aneQueue)

        let chunks: [AIModel]
        let ls: [LayerSlot?]
        if noCacheMutations {
            chunks = []
            ls = [LayerSlot?](repeating: nil, count: 40)
        } else {
        do {
            (chunks, ls) = try await Self.loadBundlesAndVerify(aneDir: aneDir, chunkIndices: chunkIndices, aneMask: mask, dev: dev, eng: e, onProgress: onProgress)
        } catch let firstError {
            // A failed ANE layer setup used to delete every cached program,
            // which forced all ten long-prefill chunks to recompile (~100 s).
            // Recover in steps: retry as is, then recompile only the decode
            // chunks that failed, and clear everything only as a last resort.
            var loaded: ([AIModel], [LayerSlot?])?
            CoreAIDebugLog.log("Qwen4CoreAI", "ANE setup FAIL (\(firstError)); retrying without purging")
            try? await Task.sleep(nanoseconds: 350_000_000)
            do {
                loaded = try await Self.loadBundlesAndVerify(aneDir: aneDir, chunkIndices: chunkIndices, aneMask: mask, dev: dev, eng: e, onProgress: onProgress)
                CoreAIDebugLog.log("Qwen4CoreAI", "ANE setup RECOVERED on retry, cache kept")
            } catch let secondError {
                CoreAIDebugLog.log("Qwen4CoreAI", "ANE setup FAIL again (\(secondError)); recompiling \(chunkIndices.count) decode chunk(s) only")
                onProgress("Recompiling \(chunkIndices.count) ANE decode chunk(s)...")
                for c in chunkIndices {
                    let stem = String(format: "chunk_%02d_%02d", c * 4, c * 4 + 3)
                    let u = ModelWeightsManager.resolveBundleURL(in: aneDir, stem: stem)
                    try? AIModelCache.default.deleteEntries(for: u)
                }
                do {
                    loaded = try await Self.loadBundlesAndVerify(aneDir: aneDir, chunkIndices: chunkIndices, aneMask: mask, dev: dev, eng: e, onProgress: onProgress)
                    CoreAIDebugLog.log("Qwen4CoreAI", "ANE setup RECOVERED after recompiling decode chunks, other entries kept")
                } catch {
                    let notice = "CoreAI ANE cache invalidated by OS/SDK runtime (\(error.localizedDescription)). Removed older cache and recompiling automatically..."
                    CoreAIDebugLog.log("Qwen4CoreAI", "FALLBACK FULL PURGE RECOMPILE: \(notice)")
                    onCacheRecompileNotice?(notice)
                    onProgress("Rebuilding CoreAI ANE cache after OS/app change...")
                    _ = await CoreAICacheLedger.shared.purgeAllLoggedAndDefault()
                    _ = await CoreAICacheLedger.shared.auditAndPurgeIfVersionChanged(docs: docs, deviceArch: AIModel.deviceArchitectureName)
                    loaded = try await Self.loadBundlesAndVerify(aneDir: aneDir, chunkIndices: chunkIndices, aneMask: mask, dev: dev, eng: e, onProgress: onProgress)
                }
            }
            (chunks, ls) = loaded!
        }
        }

        if Task.isCancelled {
            q4h_free(e)
            throw CancellationError()
        }
        let shArgs = ProcessInfo.processInfo.arguments
        let resolvedSharedMode: HybridDecodeSharedMode = decodeSharedMode
            ?? (gpuDecodeShared ? .gpu : (hwProfile.family == .a20 ? .adaptive : .ane))
        let adaptiveModeRaw: String = {
            if let e = getenv("Q4H_ADAPTIVE_SHEXP") {
                let s = String(cString: e).trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                if ["clpc", "reactive", "proactive", "duty", "off"].contains(s) { return s }
            }
            // Live CLPC-reactive adaptive (GPU ShExp burst until 2 consecutive 4-cycle windows hit headMs >= 7.5ms
            // or thermal != nominal -> 40L ANE ShExp; rides full peak GPU window on both passive and active cooling).
            if resolvedSharedMode == .adaptive { return "clpc" }
            return "off"
        }()
        let wantAneShExp: Bool = {
            if noCacheMutations { return false }
            if let i = shArgs.firstIndex(of: "-ane_shexp"), i + 1 < shArgs.count, let v = Int(shArgs[i + 1]) { return v != 0 }
            if let e = getenv("Q4H_ANE_SHEXP"), let v = Int(String(cString: e)) { return v != 0 }
            if adaptiveModeRaw != "off" { return true }
            return resolvedSharedMode != .gpu
        }()
        let shDir = ModelWeightsManager.activeShExp40Dir()
        let shURL = ModelWeightsManager.resolveBundleURL(in: shDir, stem: "shexp_all40_t6")
        var shRunner: AneShExpRunner? = nil
        if wantAneShExp && fm.fileExists(atPath: shURL.appendingPathComponent("metadata.json").path) {
            do {
                onProgress("Compiling / loading 40/40L ANE Shared Expert (Mode-\(ModelWeightsManager.aneBondedMode) INT8)...")
                let shDelaysNs: [UInt64] = [250_000_000, 600_000_000, 1_200_000_000]
                var loadedSh: AneShExpRunner? = nil
                var lastShErr: Error? = nil
                for attempt in 0...shDelaysNs.count {
                    if attempt > 0 {
                        let waitMs = shDelaysNs[attempt - 1] / 1_000_000
                        CoreAIDebugLog.log("Qwen4CoreAI", "ShExp40 RETRY attempt=\(attempt) sleep=\(waitMs)ms")
                        try? await Task.sleep(nanoseconds: shDelaysNs[attempt - 1])
                    }
                    let tSh = CFAbsoluteTimeGetCurrent()
                    do {
                        let candidate = try await AneShExpRunner(url: shURL, dev: dev, eng: e)
                        CoreAIDebugLog.log("Qwen4CoreAI", String(format: "ShExp40 OK attempt=%d elapsed=%.0fms", attempt, (CFAbsoluteTimeGetCurrent() - tSh) * 1000.0))
                        loadedSh = candidate
                        break
                    } catch let err {
                        if err is CancellationError || Task.isCancelled { throw err }
                        lastShErr = err
                        CoreAIDebugLog.log("Qwen4CoreAI", String(format: "ShExp40 FAIL attempt=%d elapsed=%.0fms err=%@", attempt, (CFAbsoluteTimeGetCurrent() - tSh) * 1000.0, "\(err)"))
                    }
                }
                let r: AneShExpRunner
                if let loadedSh {
                    r = loadedSh
                } else {
                    try Task.checkCancellation()
                    CoreAIDebugLog.log("Qwen4CoreAI", "ShExp40 PURGE_AND_RECOMPILE \(shURL.lastPathComponent) lastErr=\(String(describing: lastShErr))")
                    try? AIModelCache.default.deleteEntries(for: shURL)
                    try? await Task.sleep(nanoseconds: 250_000_000)
                    try Task.checkCancellation()
                    onProgress("Recompiling 40/40L ANE Shared Expert (Mode-\(ModelWeightsManager.aneBondedMode) INT8)...")
                    let tRebuild = CFAbsoluteTimeGetCurrent()
                    r = try await AneShExpRunner(url: shURL, dev: dev, eng: e)
                    CoreAIDebugLog.log("Qwen4CoreAI", String(format: "ShExp40 POST_REBUILD_OK elapsed=%.0fms", (CFAbsoluteTimeGetCurrent() - tRebuild) * 1000.0))
                }
                await CoreAICacheLedger.shared.record(
                    bundleName: shURL.lastPathComponent,
                    modelURL: shURL,
                    bookmarkData: r.model.bookmarkData,
                    deviceArch: AIModel.deviceArchitectureName
                )
                q4h_m4_hybrid_set_ane_shexp(
                    e, Unmanaged.passUnretained(r).toOpaque(),
                    q4hAneShExpLaunchTrampoline, q4hAneShExpWaitTrampoline,
                    r.inBuf.baseAddress, Int32(r.inBuf.strideElems(1)),
                    UnsafeRawPointer(r.outBuf.baseAddress), Int32(r.outBuf.strideElems(1))
                )
                shRunner = r
                onProgress(String(format: "Loaded 40/40L INT8 Mode-%@ ANE Shared Expert (ShExp || GPU MoE) | fp=%.0f MB", ModelWeightsManager.aneBondedMode, hybridPhysFootprintMBPublic()))
            } catch {
                print("[CoreAICache] ShExp40 ANE load skipped after retry: \(error)")
                fflush(stdout)
                onProgress("ShExp40 ANE load skipped: \(error)")
            }
        }
        self.aneShExpRunner = shRunner
        let hasShRunner = (shRunner != nil)
        let effAdaptiveMode = hasShRunner ? adaptiveModeRaw : "off"
        let initZone = hasShRunner ? (effAdaptiveMode != "off" ? "ane_sustained" : "static_ane") : "static_gpu"
        self.aneShExpEnabled = hasShRunner
        self.adaptiveShExpMode = effAdaptiveMode
        self.adaptiveShExpZone = initZone
        self.liveShExpStateLock.withLock { st in
            st.active = hasShRunner
            st.mode = effAdaptiveMode
            st.switches = 0
            st.budgetSec = 15.0
            st.allowedBurstSec = 0.0
            st.zone = initZone
        }
        var pfRunner: AneShExpRunner?
        let longDuo = q4h_m4_duo_long_active(e)
        let sharedMode = settings["Q4H_ANE_PF_SH"] ?? (longDuo ? "1" : "0")
        if !noCacheMutations && (duo || settings["Q4H_ANE_PF_SH"] != nil) && (sharedMode == "1" || sharedMode == "2") {
            let block = settings["Q4H_ANE_PF_SH_BLOCK"] ?? (longDuo ? "3072" : "512")
            let rows = block == "3072" ? 3072 : 512
            let url = ModelWeightsManager.resolveBundleURL(in: shDir, stem: "shexp_all40_p\(rows)")
            do {
                let runner = try await AneShExpRunner(url: url, dev: dev, eng: e, prefillRows: rows)
                guard runner.bindPrefill(e, includeQSA: sharedMode == "2") else { throw NSError(domain: "Qwen4Hybrid", code: 15) }
                pfRunner = runner
                await CoreAICacheLedger.shared.record(bundleName: url.lastPathComponent,
                    modelURL: url, bookmarkData: runner.model.bookmarkData, deviceArch: AIModel.deviceArchitectureName)
                let stages = sharedMode == "2" ? "GDN and tiled QSA" : "GDN"
                onProgress("Loaded ANE shared experts for \(stages) prefill (INT8 p\(rows))")
            } catch {
                onProgress("ANE shared prefill unavailable, using Metal: \(error)")
            }
        }
        self.prefillShRunner = pfRunner

        self.eng = e
        self.kvCacheFormat = HybridKVCacheFormat(rawValue: {
            switch q4h_m4_get_kv_fmt(e) {
            case Q4H_KV_K8:   return "k8"
            case Q4H_KV_KV8:  return "kv8"
            default:          return "fp16"
            }
        }()) ?? kvCacheFormat
        self.mtlDev = dev
        self.mtlQueue = queue
        self.stream = cs
        self.chunkModels = chunks
        self.layers = ls
        self.aneLayerMask = mask
        self.aneDirURL = prefillAneDir
        var all10 = true
        for c in 0..<10 {
            if !ModelWeightsManager.hasBundle(in: prefillAneDir, stem: String(format: "chunk_%02d_%02d", c * 4, c * 4 + 3)) {
                all10 = false
                break
            }
        }
        self.hasAll10AneChunks = all10
        self.aneLayerIndices = ls.compactMap { $0?.index }
        self.gdnLayerIndices = ls.compactMap { ($0 != nil && !$0!.isQSA) ? $0!.index : nil }
        self.aneDeviceArch = AIModel.deviceArchitectureName
        self.aneBundleCount = chunks.count
        self.aneLayerCount = maskLayerCnt
        self.ctxLimit = maxCtx
        self.onCacheRecompileNotice = onCacheRecompileNotice

        if let firstQsa = ls.compactMap({ ($0 != nil && $0!.isQSA) ? $0! : nil }).first {
            self.s6 = BatchSurfs(dev: dev, eng: e, shFn: nil, qsaInFn: firstQsa.fnQsaInT6!, qsaOutFn: firstQsa.fnQsaOutT6!)
            // Pre-load p64 ANE functions in Mode-2 (+7 MiB deduped RAM) to eliminate cold ~180 ms lazy stall on 4K prefill!
            for L in ls { try L?.loadP128() }
            self.s128    = BatchSurfs(dev: dev, eng: e, shFn: nil, qsaInFn: firstQsa.fnQsaInP128!, qsaOutFn: firstQsa.fnQsaOutP128!)
            self.s128Alt = BatchSurfs(dev: dev, eng: e, shFn: nil, qsaInFn: firstQsa.fnQsaInP128!, qsaOutFn: firstQsa.fnQsaOutP128!)
        } else if let firstGdn = ls.compactMap({ ($0 != nil && !$0!.isQSA) ? $0! : nil }).first {
            self.s6 = BatchSurfs(dev: dev, eng: e, gdnFn: firstGdn.fnGdnT6!)
            for L in ls { try L?.loadP128() }
            if let fPf = firstGdn.fnGdnP128 {
                self.anePfStep = firstGdn.gdnPfStep
                self.s128    = BatchSurfs(dev: dev, eng: e, gdnFn: fPf)
                self.s128Alt = BatchSurfs(dev: dev, eng: e, gdnFn: fPf)
            } else {
                self.anePfStep = hasP128Bundle ? 128 : 64
            }
        } else {
            self.s6 = nil
            self.anePfStep = hasP128Bundle ? 128 : 64
        }

        let t6Tag = useT6DecodeDir ? "t6-only+" : ""
        let modeStr = hwProfile.aneBondedMode
        let gpuLabel = hwProfile.gpuEngineLabel
        let readySummary: String
        if self.aneLayerCount == 0 && self.aneShExpRunner == nil {
            readySummary = String(format: "Ready: 40/40L Chained %@ (GPU ShExp) in %.2fs | fp=%.0f MB | avail=%.0f MB",
                                  gpuLabel, CFAbsoluteTimeGetCurrent() - t0, hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic())
        } else if self.aneLayerCount == 0 && self.aneShExpRunner != nil {
            readySummary = String(format: "Ready: 40/40L %@ + 40/40L INT8 Mode-%@ ANE ShExp in %.2fs | fp=%.0f MB | avail=%.0f MB",
                                  gpuLabel, modeStr, CFAbsoluteTimeGetCurrent() - t0, hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic())
        } else {
            readySummary = String(format: "Ready: %d/40L INT8 Mode-%@ ANE (%@p%d) + %d/40L %@ in %.2fs | fp=%.0f MB | avail=%.0f MB",
                                  self.aneLayerCount, modeStr, t6Tag, self.anePfStep, 40 - self.aneLayerCount, gpuLabel,
                                  CFAbsoluteTimeGetCurrent() - t0, hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic())
        }
        // Discard only transient WARNING fired during CoreAI compilation; never drop an active OS CRITICAL signal!
        HybridMemoryPressureMonitor.shared.clearWarningOnly()
        onProgress(readySummary)
    }

    deinit {
        if aneShExpRunner != nil {
            q4h_m4_hybrid_set_ane_shexp(eng, nil, nil, nil, nil, 0, nil, 0)
        }
        q4h_m4_unlock_slab(eng)
        q4h_free(eng)
    }

    func resetConversation() {
        pos = 0
        chainedPendingPos = -1
        chainedPendingForTok = -1
        chainedPendingDrafts.removeAll(keepingCapacity: true)
        chainedPendingMargins.removeAll(keepingCapacity: true)
        cachedServerTokens.removeAll(keepingCapacity: true)
        cachedServerPromptTokens.removeAll(keepingCapacity: true)
        cachedServerPromptAneBlob.removeAll(keepingCapacity: false)
        cachedServerImageSpans.removeAll(keepingCapacity: true)
        cachedServerPromptImageSpans.removeAll(keepingCapacity: true)
        useRetrievalDrafts = false
        q4h_m4_reset(eng)
        q4h_qsa_reset(eng)
        visionEncoder?.unloadCachedModels()
        for L in layers { L?.resetState() }
        resetTimersAndStats()
    }

    /// Unconditionally releases any mlock'd expert cache pages back to XNU (background, Safari, memory pressure).
    func unlockSlab() {
        q4h_m4_unlock_slab(eng)
    }

    /// Toggles expert-cache mlock pinning live without reloading the engine (env Q4H_LOCK_SLAB still overrides).
    func setPinExpertCache(_ enabled: Bool) {
        q4h_m4_set_lock_slab(eng, enabled ? 17 : 0, 1600)
    }

    /// Toggles opt-in ProMoE-style preemptible D2 speculative expert prefetch live without reloading (0=Off, 1=Conservative, 2=Wide).
    func setPreemptPrefetchMode(_ mode: Int) {
        q4h_m4_set_preempt_prefetch(eng, Int32(mode))
    }

    /// Trims only the coldest CRF SLRU tail via `MADV_FREE_REUSABLE` while keeping full SLRU capacity untouched.
    func trimColdSlru(targetAvailMB: Double, minKeepFrac: Double, pressureLevel: Int = 1) -> Double {
        let rec = q4h_m4_trim_cold_slru_ex(eng, targetAvailMB, minKeepFrac, Int32(pressureLevel))
        if rec > 0 { HybridMemoryPressureMonitor.shared.markTrimmed() }
        return rec
    }

    @discardableResult
    func handlePendingMemoryPressure(allowAutoPoll: Bool = false) -> (level: Int, trimmedMB: Double) {
        let pLvl = HybridMemoryPressureMonitor.shared.consumePendingLevel(warnCooldownSec: 15.0, critCooldownSec: 2.5)
        if pLvl >= 3 {
            visionEncoder?.unloadCachedModels()
            unlockSlab()
            let rec = trimColdSlru(targetAvailMB: 1850.0, minKeepFrac: 0.55, pressureLevel: 3)
            return (pLvl, rec)
        } else if pLvl == 2 {
            unlockSlab()
            let rec = trimColdSlru(targetAvailMB: 1600.0, minKeepFrac: 0.75, pressureLevel: 2)
            return (pLvl, rec)
        } else if pLvl == 1 {
            unlockSlab()
            let rec = trimColdSlru(targetAvailMB: 1200.0, minKeepFrac: 0.80, pressureLevel: 1)
            return (pLvl, rec)
        } else if allowAutoPoll {
            if hybridAvailMemMBPublic() < 700.0 && HybridMemoryPressureMonitor.shared.canAutoTrim(minCooldownSec: 10.0) {
                let rec = trimColdSlru(targetAvailMB: 1400.0, minKeepFrac: 0.65, pressureLevel: 1)
                return (0, rec)
            }
        }
        return (0, 0.0)
    }

    var currentPos: Int { pos }
    var lastTurnDiag: String { lastTurnDiagLine }
    private var lastTurnDiagLine: String = ""

    private func expectedAneGdnBlobBytes() -> Int {
        var total = 0
        for L in layers {
            guard let L, !L.isQSA else { continue }
            total += L.convState[0].allocationSize + L.recState[0].allocationSize
        }
        return total
    }

    private func packAneGdnStateBlob() -> Data {
        let total = expectedAneGdnBlobBytes()
        var blob = Data(count: total)
        blob.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            var off = 0
            for L in layers {
                guard let L, !L.isQSA else { continue }
                let cur = L.stateCur
                let cBuf = L.convState[cur]
                let rBuf = L.recState[cur]
                memcpy(base.advanced(by: off), cBuf.baseAddress, cBuf.allocationSize)
                off += cBuf.allocationSize
                memcpy(base.advanced(by: off), rBuf.baseAddress, rBuf.allocationSize)
                off += rBuf.allocationSize
            }
        }
        return blob
    }

    private func unpackAneGdnStateBlob(_ blob: Data) {
        blob.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var off = 0
            for L in layers {
                guard let L, !L.isQSA else { continue }
                L.resetState()
                let cBuf = L.convState[0]
                let rBuf = L.recState[0]
                memcpy(cBuf.baseAddress, base.advanced(by: off), cBuf.allocationSize)
                off += cBuf.allocationSize
                memcpy(rBuf.baseAddress, base.advanced(by: off), rBuf.allocationSize)
                off += rBuf.allocationSize
                L.stateCur = 0
            }
        }
    }

    private static func fnv1a64(_ s: String) -> UInt64 {
        var h: UInt64 = 14695981039346656037
        for b in s.utf8 {
            h ^= UInt64(b)
            h &*= 1099511628211
        }
        return h
    }

    func savePrefixState(to path: String, prefixHash: UInt64) -> Bool {
        if CoreAICacheGuard.noCacheMutations { return false }
        guard pos > 0 else { return false }
        let aneBlob = packAneGdnStateBlob()
        return aneBlob.withUnsafeBytes { raw in
            q4h_m4_save_prefix_state(eng, path, Int32(pos), prefixHash, raw.baseAddress, raw.count)
        }
    }

    func loadPrefixState(from path: String, expectedHash: UInt64) -> (ok: Bool, restoredPos: Int, loadMs: Double) {
        let t0 = CFAbsoluteTimeGetCurrent()
        let blobBytes = expectedAneGdnBlobBytes()
        var aneBlob = Data(count: blobBytes)
        var outPos: Int32 = 0
        let ok = aneBlob.withUnsafeMutableBytes { raw in
            q4h_m4_load_prefix_state(eng, path, expectedHash, raw.baseAddress, raw.count, &outPos)
        }
        guard ok, outPos > 0 else { return (false, 0, 0) }
        q4h_qsa_reset(eng)
        unpackAneGdnStateBlob(aneBlob)
        pos = Int(outPos)
        _ = q4h_m4_sync_kv_slru_budget(eng, outPos)
        useRetrievalDrafts = false
        resetTimersAndStats()
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1e3
        return (true, pos, ms)
    }

    /// Upper bound for the on-disk `q4_prefix_cache` directory (oldest entries evicted first).
    private static let prefixCacheMaxTotalBytes: Int64 = 8 * 1024 * 1024 * 1024

    /// Ensures an invariant prefix string (e.g. Qwen4 Agent system prompt + 4 core tools + skill index)
    /// is loaded into live GDN+QSA+PLE state — restoring from NVMe `.q4state` in ~15 ms on cache hit,
    /// or prefilling once and atomically saving `.q4state` on cache miss.
    func prepareStaticPrefix(_ prefixText: String, cacheKey: String) async throws -> (cached: Bool, tokens: Int, ms: Double) {
        let noCacheMut = CoreAICacheGuard.noCacheMutations
        let fm = FileManager.default
        let docs = ModelWeightsManager.documentsDir
        let dir = docs.appendingPathComponent("q4_prefix_cache")
        if !noCacheMut {
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }

        let i8Key = ProcessInfo.processInfo.environment["Q4H_I8_PREFILL"] ?? "def"
        let hash = Self.fnv1a64("v4|\(aneLayerMask)|\(kvCacheFormat.rawValue)|i8=\(i8Key)\(modelKey)|\(cacheKey)|\(prefixText)")
        let fileURL = dir.appendingPathComponent(String(format: "prefix_%016llx.q4state", hash))

        if !noCacheMut {
            let loaded = loadPrefixState(from: fileURL.path, expectedHash: hash)
            if loaded.ok {
                print(String(format: "[Q4PrefixCache] HIT %@ (pos=%d tok in %.1f ms)", fileURL.lastPathComponent, loaded.restoredPos, loaded.loadMs))
                return (true, loaded.restoredPos, loaded.loadMs)
            }
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        resetConversation()
        let ptoks = tokenize(prefixText)
        guard !ptoks.isEmpty else { return (false, 0, 0) }
        _ = try await prefillTokens(ptoks, enableMtp: true)
        let saved = noCacheMut ? false : savePrefixState(to: fileURL.path, prefixHash: hash)
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1e3
        print(String(format: "[Q4PrefixCache] MISS %@ (prefilled %d tok in %.1f ms, saved=%d)", fileURL.lastPathComponent, pos, ms, saved ? 1 : 0))

        if !noCacheMut, let files = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.contentModificationDateKey, .fileSizeKey], options: [.skipsHiddenFiles]) {
            let states = files.filter { $0.pathExtension == "q4state" }
            let sorted = states.sorted {
                let d0 = (try? $0.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                let d1 = (try? $1.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                return d0 > d1
            }
            // Greedy newest-first packing: keep the newest entry plus up to 3 older entries that still
            // fit under the total size cap (entries are distinct prefix hashes, not versions of one file).
            // A newer entry that does not fit is removed while smaller older entries may still be kept;
            // entries beyond the 4-entry cap are always removed.
            var totalBytes: Int64 = 0
            for (idx, stale) in sorted.enumerated() {
                let bytes = Int64((try? stale.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
                if idx >= 4 || (idx > 0 && totalBytes + bytes > Self.prefixCacheMaxTotalBytes) {
                    try? fm.removeItem(at: stale)
                } else {
                    totalBytes += bytes
                }
            }
        }
        return (false, pos, ms)
    }

    func resetTimersAndStats() {
        q4h_m4_reset_stats(eng)
        msAneGdn = 0; msAneQsa = 0; msAneSh = 0; msAneHead = 0; msQsaMetal = 0; msArgmax = 0
        msMtpTotal = 0; msMtpHead = 0; msMtpCatchup = 0; msRollback = 0
        msGpuLayersWall = 0; msAnePreWall = 0; msAnePostWall = 0
        mtpCycles = 0; mtpAcceptedTotal = 0; mtpDraftedTotal = 0
        mtpPosAcc = [Int](repeating: 0, count: MTPDraftBudget.splitMax)
        splitBlocks = 0
        splitTailRows = 0
        finishTried = 0
        finishAccepted = 0
        lookupDrafted = 0
        lookupAccepted = 0
        aneCallsTotal = 0; aneActiveMsTotal = 0
        aneShExpRunner?.resetStats()
        prefillShRunner?.resetStats()
    }

    func getSlruFillInfo() -> (filled: Int, active: Int, total: Int) {
        var f: Int32 = 0, a: Int32 = 0, t: Int32 = 0
        q4h_m4_slru_fill_info(eng, &f, &a, &t)
        return (Int(f), Int(a), Int(t))
    }

    func getModelMemInfo() -> (expertsMiB: Double, denseMiB: Double, allResident: Bool, mmapDirect: Bool) {
        var expMiB: Double = 0, denMiB: Double = 0
        var allRes = false, mmapDir = false
        _ = q4h_get_model_mem_info(eng, &expMiB, &denMiB, &allRes, &mmapDir)
        return (expMiB, denMiB, allRes, mmapDir)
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
        if n < 0 {
            let need = -n
            var big = [Int32](repeating: 0, count: need)
            let n2 = Int(q4h_tokenize(eng, text, &big, Int32(need)))
            return Array(big.prefix(max(0, n2)))
        }
        return Array(buf.prefix(max(0, n)))
    }

    func countTokens(_ text: String) -> Int {
        var dummy: Int32 = 0
        let n = Int(q4h_tokenize(eng, text, &dummy, 0))
        return n < 0 ? -n : n
    }

    func detokenizeBytes(_ tok: Int32) -> [UInt8] {
        var piece = [CChar](repeating: 0, count: 64)
        let n = Int(q4h_detokenize_token(eng, tok, &piece, 64))
        guard n > 0 else { return [] }
        let count = min(n, 63)
        var out = [UInt8]()
        out.reserveCapacity(count)
        for i in 0..<count {
            out.append(UInt8(bitPattern: piece[i]))
        }
        return out
    }

    func detokenize(_ tok: Int32) -> String {
        let bytes = detokenizeBytes(tok)
        return String(decoding: bytes, as: UTF8.self)
    }

    func isEog(_ tok: Int32) -> Bool {
        q4h_is_eog(eng, tok)
    }

    func top5Logits() -> [(Int, Float, String)] {
        return lastTop5
    }

    private func batchSurfs(_ T: Int) -> BatchSurfs {
        if T <= 6 { return s6! }
        return s128!
    }

    private func loadP128Resources() throws {
        guard aneLayerCount > 0 else { return }
        for L in layers { try L?.loadP128() }
        if s128 == nil {
            if let firstQsa = layers.compactMap({ ($0 != nil && $0!.isQSA) ? $0! : nil }).first {
                s128    = BatchSurfs(dev: mtlDev, eng: eng, shFn: nil, qsaInFn: firstQsa.fnQsaInP128!, qsaOutFn: firstQsa.fnQsaOutP128!)
                s128Alt = BatchSurfs(dev: mtlDev, eng: eng, shFn: nil, qsaInFn: firstQsa.fnQsaInP128!, qsaOutFn: firstQsa.fnQsaOutP128!)
            } else if let firstGdn = layers.compactMap({ ($0 != nil && !$0!.isQSA) ? $0! : nil }).first,
                      let fPf = firstGdn.fnGdnP128 {
                s128    = BatchSurfs(dev: mtlDev, eng: eng, gdnFn: fPf)
                s128Alt = BatchSurfs(dev: mtlDev, eng: eng, gdnFn: fPf)
            }
        }
    }

    private func runQsaLayerStream(_ L: LayerSlot, T: Int, pos0: Int, b: BatchSurfs) async throws {
        let fnIn: InferenceFunction  = (T <= 6) ? L.fnQsaInT6!  : L.fnQsaInP128!
        let fnOut: InferenceFunction = (T <= 6) ? L.fnQsaOutT6! : L.fnQsaOutP128!
        let bCos = b.cos!, bSin = b.sin!
        let bQ = b.q!, bK = b.k!, bV = b.v!, bGate = b.gate!, bIdxQ = b.idxQ!, bIdxK = b.idxK!, bAttnO = b.attnO!

        let tA0 = CFAbsoluteTimeGetCurrent()
        try await runANE(
            fnIn,
            inputs: ["cur": b.cur.asyncVal, "cos": bCos.asyncVal, "sin": bSin.asyncVal],
            outputs: [("q", bQ), ("k", bK), ("v", bV), ("gate", bGate), ("idx_q", bIdxQ), ("idx_k", bIdxK)]
        )
        let tA1 = CFAbsoluteTimeGetCurrent()
        q4h_qsa_attend(
            eng, Int32(L.qsaSlot), Int32(pos0), Int32(T),
            bQ.baseAddress,    Int32(bQ.strideElems(0)),    Int32(bQ.strideElems(1)),
            bK.baseAddress,    Int32(bK.strideElems(0)),    Int32(bK.strideElems(1)),
            bV.baseAddress,    Int32(bV.strideElems(0)),    Int32(bV.strideElems(1)),
            bIdxQ.baseAddress, Int32(bIdxQ.strideElems(0)), Int32(bIdxQ.strideElems(1)),
            bIdxK.baseAddress, Int32(bIdxK.strideElems(0)),
            bAttnO.baseAddress, Int32(bAttnO.strideElems(1))
        )
        let tM1 = CFAbsoluteTimeGetCurrent()
        try await runANE(
            fnOut,
            inputs: ["attn_o": bAttnO.asyncVal, "gate": bGate.asyncVal],
            outputs: [("attn_out", b.out)]
        )
        let tA2 = CFAbsoluteTimeGetCurrent()
        msAneQsa += ((tA1 - tA0) + (tA2 - tM1)) * 1e3
        msQsaMetal += (tM1 - tA1) * 1e3
    }

    // Zero-rollback parallel commit of ONLY the ANE GDN layers (9-15 layers):
    private func commitGdnT6(nAcc: Int) {
        let nGdn = gdnLayerIndices.count
        guard nGdn > 0 else { return }
        let t0 = CFAbsoluteTimeGetCurrent()
        let L0 = layers[gdnLayerIndices[0]]!
        let sIn = L0.stateCur
        let sNext = sIn ^ 1
        let convDstS1 = Int32(L0.convState[0].strideElems(1))
        let convSrcS1 = Int32(L0.convAll6!.strideElems(1))

        var convDsts = [UnsafeMutableRawPointer?](repeating: nil, count: nGdn)
        var convSrcs = [UnsafeRawPointer?](repeating: nil, count: nGdn)

        if L0.hasRecNext {
            var recIns  = [UnsafeRawPointer?](repeating: nil, count: nGdn)
            var recOuts = [UnsafeMutableRawPointer?](repeating: nil, count: nGdn)
            var khSrcs  = [UnsafeRawPointer?](repeating: nil, count: nGdn)
            var vhSrcs  = [UnsafeRawPointer?](repeating: nil, count: nGdn)
            var bgSrcs  = [UnsafeRawPointer?](repeating: nil, count: nGdn)
            for (i, il) in gdnLayerIndices.enumerated() {
                let L = layers[il]!
                convDsts[i] = L.convState[sNext].baseAddress
                convSrcs[i] = UnsafeRawPointer(L.convAll6!.baseAddress)
                recIns[i]   = UnsafeRawPointer(L.recState[sIn].baseAddress)
                recOuts[i]  = L.recState[sNext].baseAddress
                khSrcs[i]   = UnsafeRawPointer(L.kh6!.baseAddress)
                vhSrcs[i]   = UnsafeRawPointer(L.vh6!.baseAddress)
                bgSrcs[i]   = UnsafeRawPointer(L.bg6!.baseAddress)
                L.stateCur  = sNext
            }
            q4h_commit_gdn_rec_gpu(
                eng, Int32(nGdn), Int32(nAcc), nAcc < 5,
                &convDsts, &convSrcs, convDstS1, convSrcS1,
                &recIns, &recOuts, Int32(L0.recState[0].strideElems(0)), Int32(L0.recState[0].strideElems(1)),
                &khSrcs, Int32(L0.kh6!.strideElems(0)), Int32(L0.kh6!.strideElems(1)),
                &vhSrcs, Int32(L0.vh6!.strideElems(0)), Int32(L0.vh6!.strideElems(1)),
                &bgSrcs, Int32(L0.bg6!.strideElems(0)), Int32(L0.bg6!.strideElems(1))
            )
        } else {
            let recSrcStride0 = L0.recAll6!.strideElems(0) * L0.recAll6!.elemBytes
            let recCopyBytes  = min(L0.recState[0].allocationSize, recSrcStride0)
            var recDsts  = [UnsafeMutableRawPointer?](repeating: nil, count: nGdn)
            var recSrcs  = [UnsafeRawPointer?](repeating: nil, count: nGdn)
            for (i, il) in gdnLayerIndices.enumerated() {
                let L = layers[il]!
                convDsts[i] = L.convState[sNext].baseAddress
                convSrcs[i] = UnsafeRawPointer(L.convAll6!.baseAddress)
                recDsts[i]  = L.recState[sNext].baseAddress
                recSrcs[i]  = UnsafeRawPointer(L.recAll6!.baseAddress)
                L.stateCur  = sNext
            }
            q4h_commit_gdn_t4_states(
                Int32(nGdn), Int32(nAcc),
                &convDsts, &convSrcs, convDstS1, convSrcS1,
                &recDsts, &recSrcs, recCopyBytes, recSrcStride0
            )
        }
        msRollback += (CFAbsoluteTimeGetCurrent() - t0) * 1e3
    }

    private func ensurePfZeroCopyPool(nP64: Int, sampleP64: InferenceFunction? = nil, sampleP32: InferenceFunction? = nil) {
        let firstGdn = layers.compactMap({ ($0 != nil && !$0!.isQSA) ? $0! : nil }).first
        guard let fnP64 = sampleP64 ?? firstGdn?.fnGdnP128 else { return }
        if pfCurP32.isEmpty, let fnP32 = sampleP32 ?? firstGdn?.fnGdnP32 {
            let c32d = descIn(fnP32, "cur")
            let o32d = descOut(fnP32, "gdn_out")
            for _ in 0..<3 {
                pfCurP32.append(HybridBuf(dev: mtlDev, eng: eng, desc: c32d))
                pfOutP32.append(HybridBuf(dev: mtlDev, eng: eng, desc: o32d))
            }
        }
        guard nP64 > pfCurP64.count else { return }
        let curDesc = descIn(fnP64, "cur")
        let outDesc = descOut(fnP64, "gdn_out")
        pfP64Stride = Int32(curDesc.preferredStrides[1])
        while pfCurP64.count < nP64 {
            let cb = HybridBuf(dev: mtlDev, eng: eng, desc: curDesc)
            let ob = HybridBuf(dev: mtlDev, eng: eng, desc: outDesc)
            pfCurP64.append(cb)
            pfOutP64.append(ob)
            pfCurP64Ptrs.append(cb.baseAddress)
            pfOutP64Ptrs.append(UnsafeRawPointer(ob.baseAddress))
        }
    }

    private func ensurePfStreamStateBufs(sampleP128: InferenceFunction? = nil, sampleT6: InferenceFunction? = nil) {
        let baseFn = sampleT6 ?? layers.compactMap({ ($0 != nil && !$0!.isQSA) ? $0!.fnGdnT6 : nil }).first ?? sampleP128
        guard let fn = baseFn else { return }
        if pfStreamConv.isEmpty {
            pfStreamConv = [
                HybridBuf(dev: mtlDev, eng: eng, desc: descIn(fn, "conv_state")),
                HybridBuf(dev: mtlDev, eng: eng, desc: descIn(fn, "conv_state")),
            ]
            pfStreamRec = [
                HybridBuf(dev: mtlDev, eng: eng, desc: descIn(fn, "rec_state")),
                HybridBuf(dev: mtlDev, eng: eng, desc: descIn(fn, "rec_state")),
            ]
        }
        let t6Fn = sampleT6 ?? layers.compactMap({ ($0 != nil && !$0!.isQSA) ? $0!.fnGdnT6 : nil }).first
        if pfStreamConvAll6 == nil, let f6 = t6Fn {
            pfStreamConvAll6 = HybridBuf(dev: mtlDev, eng: eng, desc: descOut(f6, "conv_all"))
            if f6.descriptor.outputDescriptor(of: "new_rec") != nil {
                pfStreamHasRecNext = true
                pfStreamKh6 = HybridBuf(dev: mtlDev, eng: eng, desc: descOut(f6, "kh_out"))
                pfStreamVh6 = HybridBuf(dev: mtlDev, eng: eng, desc: descOut(f6, "vh_out"))
                pfStreamBg6 = HybridBuf(dev: mtlDev, eng: eng, desc: descOut(f6, "bg_out"))
            } else {
                pfStreamHasRecNext = false
                pfStreamRecAll6 = HybridBuf(dev: mtlDev, eng: eng, desc: descOut(f6, "rec_all"))
            }
        }
    }

    #if DEBUG
    nonisolated(unsafe) private static var fakeSetupFails = 0
    #endif

    private actor StreamChunkCompileGate {
        private var busy = false
        private var waiters: [CheckedContinuation<Void, Never>] = []
        func acquire() async {
            if !busy { busy = true; return }
            await withCheckedContinuation { cont in waiters.append(cont) }
        }
        func release() {
            if !waiters.isEmpty {
                let next = waiters.removeFirst()
                next.resume()
            } else {
                busy = false
            }
        }
    }
    private static let streamCompileGate = StreamChunkCompileGate()

    private static func loadStreamPrefillChunk(aneDir: URL, chunkId: Int, needT6: Bool, pfStep: Int, onRecompileNotice: (@Sendable (String) -> Void)? = nil) async throws -> StreamPrefillChunk {
        if CoreAICacheGuard.noCacheMutations {
            throw NSError(
                domain: "Qwen4Hybrid",
                code: 94,
                userInfo: [NSLocalizedDescriptionKey: "-no_cache_mutations forbids streamed CoreAI ANE chunk loading"]
            )
        }
        try Task.checkCancellation()
        await streamCompileGate.acquire()
        defer { Task { await streamCompileGate.release() } }
        try Task.checkCancellation()
        setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", ModelWeightsManager.aneBondedMode, 1)
        let opts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let stem = String(format: "chunk_%02d_%02d", chunkId * 4, chunkId * 4 + 3)
        let u = ModelWeightsManager.resolveBundleURL(in: aneDir, stem: stem)
        let bundleName = u.lastPathComponent
        let arch = AIModel.deviceArchitectureName

        let tb0 = CFAbsoluteTimeGetCurrent()
        var m1: AIModel? = try await AIModel(contentsOf: u, options: opts)
        let dt1 = CFAbsoluteTimeGetCurrent() - tb0
        if dt1 > 3.0 {
            onRecompileNotice?(String(format: "One-time CoreAI ANE compilation for long-context prefill chunk %d/10 (%.1fs) — cached automatically for future runs.", chunkId + 1, dt1))
            HybridMemoryPressureMonitor.shared.clearPending()
        }
        do {
            let chunk = try StreamPrefillChunk(chunkId: chunkId, model: m1!, needT6: needT6, pfStep: pfStep)
            await CoreAICacheLedger.shared.record(bundleName: bundleName, modelURL: u, bookmarkData: m1!.bookmarkData, deviceArch: arch)
            return chunk
        } catch let firstErr {
            try Task.checkCancellation()
            let bm1 = m1!.bookmarkData
            m1 = nil // Release open model handles first
            // Step 1: Retry once WITHOUT purging CoreAI cache — transient ANE daemon/SRAM busy errors
            // right after releasing the previous prefill chunk should NOT delete and recompile a valid cached entry.
            print("[ANE_STREAM_RETRY] chunk=\(chunkId) loadFunction failed (\(firstErr)); retrying without purging cache...")
            fflush(stdout)
            try? await Task.sleep(nanoseconds: 250_000_000)
            try Task.checkCancellation()
            do {
                let mRetry = try await AIModel(contentsOf: u, options: opts)
                let chunk = try StreamPrefillChunk(chunkId: chunkId, model: mRetry, needT6: needT6, pfStep: pfStep)
                await CoreAICacheLedger.shared.record(bundleName: bundleName, modelURL: u, bookmarkData: mRetry.bookmarkData, deviceArch: arch)
                print("[ANE_STREAM_RETRY] chunk=\(chunkId) recovered on non-purging retry — cache kept!")
                fflush(stdout)
                return chunk
            } catch let retryErr {
                try Task.checkCancellation()
                print("[ANE_STREAM_RETRY] chunk=\(chunkId) retry failed (\(retryErr)); purging single entry & recompiling...")
                fflush(stdout)
                onRecompileNotice?("Stale CoreAI prefill cache entry detected (chunk \(chunkId + 1)/10) — purged entry and recompiling automatically...")
                try? AIModelCache.deleteEntry(referencedBy: bm1)
                try? AIModelCache.default.deleteEntries(for: u)
                try? await Task.sleep(nanoseconds: 250_000_000)
                try Task.checkCancellation()

                var m2: AIModel? = try await AIModel(contentsOf: u, options: opts)
                do {
                    let chunk = try StreamPrefillChunk(chunkId: chunkId, model: m2!, needT6: needT6, pfStep: pfStep)
                    await CoreAICacheLedger.shared.record(bundleName: bundleName, modelURL: u, bookmarkData: m2!.bookmarkData, deviceArch: arch)
                    HybridMemoryPressureMonitor.shared.clearPending()
                    return chunk
                } catch let secondErr {
                    m2 = nil
                    // Never call deleteAll() mid-stream (that wipes other valid chunks and wedges ANECompilerService);
                    // retry only this chunk once more after freeing handles.
                    print("[ANE_STREAM_RETRY] chunk=\(chunkId) recompile attempt failed (\(secondErr)); retrying single chunk once more...")
                    fflush(stdout)
                    try? AIModelCache.default.deleteEntries(for: u)
                    try? await Task.sleep(nanoseconds: 400_000_000)
                    try Task.checkCancellation()
                    let m3 = try await AIModel(contentsOf: u, options: opts)
                    let chunk = try StreamPrefillChunk(chunkId: chunkId, model: m3, needT6: needT6, pfStep: pfStep)
                    await CoreAICacheLedger.shared.record(bundleName: bundleName, modelURL: u, bookmarkData: m3.bookmarkData, deviceArch: arch)
                    HybridMemoryPressureMonitor.shared.clearPending()
                    return chunk
                }
            }
        }
    }

    // Zero-Copy Batched Tile ANE GDN Prefill (shared by permanent LayerSlots and streamed GDN30 prefill chunks):
    //   - Inputs already packed into pfCurP64[b0..<b0+nBlk] by GPU f32_row_to_fp16_col_kernel!
    //   - Batch-encodes ALL nBlk (p128/p64) + <=3 p32 tail blocks onto aneQueue with ONE single await!
    //   - Outputs stay in pfOutP64[b0..<b0+nBlk] for fused GPU mhc_combine_single_ane_f16_kernel!
    private func runAneGdnTileZeroCopyCore(
        fnP64: InferenceFunction,
        fnP32: InferenceFunction?,
        fnT6: InferenceFunction?,
        hasRecNext: Bool,
        convState: [HybridBuf],
        recState: [HybridBuf],
        convAll6: HybridBuf?,
        recAll6: HybridBuf?,
        kh6: HybridBuf?,
        vh6: HybridBuf?,
        bg6: HybridBuf?,
        stateCur: inout Int,
        T: Int,
        tOff: Int
    ) async throws {
        let tAne0 = CFAbsoluteTimeGetCurrent()
        let step = anePfStep
        let b0 = tOff / step
        let nP64 = T / step
        let remStart = nP64 * step
        let nP32 = (fnP32 != nil && pfCurP32.count >= 3) ? min(3, (T - remStart) / 32) : 0
        if nP32 > 0 {
            for pi in 0..<nP32 {
                let bCur = pfCurP32[pi]
                q4h_m4_hybrid_pack_cur(eng, Int32(tOff + remStart + pi * 32), 32, Int32(bCur.strideElems(1)), bCur.baseAddress)
            }
        }
        if nP64 > 0 || nP32 > 0 {
            for bi in 0..<nP64 {
                let sIn = stateCur
                let sOut = sIn ^ 1
                try encodeANE(
                    fnP64,
                    inputs: [
                        "cur": pfCurP64[b0 + bi].asyncVal,
                        "conv_state": convState[sIn].asyncVal,
                        "rec_state": recState[sIn].asyncVal
                    ],
                    outputs: [
                        ("gdn_out", pfOutP64[b0 + bi]),
                        ("new_conv_state", convState[sOut]),
                        ("new_rec_state", recState[sOut])
                    ]
                )
                stateCur = sOut
            }
            if nP32 > 0, let f32 = fnP32 {
                for pi in 0..<nP32 {
                    let sIn = stateCur
                    let sOut = sIn ^ 1
                    try encodeANE(
                        f32,
                        inputs: [
                            "cur": pfCurP32[pi].asyncVal,
                            "conv_state": convState[sIn].asyncVal,
                            "rec_state": recState[sIn].asyncVal
                        ],
                        outputs: [
                            ("gdn_out", pfOutP32[pi]),
                            ("new_conv_state", convState[sOut]),
                            ("new_rec_state", recState[sOut])
                        ]
                    )
                    stateCur = sOut
                }
            }
            let tw0 = CFAbsoluteTimeGetCurrent()
            await stream.currentWorkCompleted()
            aneActiveMsTotal += (CFAbsoluteTimeGetCurrent() - tw0) * 1e3
            if nP32 > 0 {
                for pi in 0..<nP32 {
                    let bOut = pfOutP32[pi]
                    q4h_m4_hybrid_unpack_out(eng, Int32(tOff + remStart + pi * 32), 32, Int32(bOut.strideElems(1)), bOut.baseAddress)
                }
            }
        }
        // Optional <32 (or <64) token tail on the very last tile (at most 5x t6 calls with p32!)
        let tailStart = remStart + nP32 * 32
        if tailStart < T, let fnT6 = fnT6 {
            var off = tailStart
            while off < T {
                let len = min(6, T - off)
                let b = s6!
                q4h_m4_hybrid_pack_cur(eng, Int32(tOff + off), Int32(len), Int32(b.cur.strideElems(1)), b.cur.baseAddress)
                let sIn = stateCur
                let sOut = sIn ^ 1
                if hasRecNext {
                    try await runANE(
                        fnT6,
                        inputs: ["cur": b.cur.asyncVal, "conv_state": convState[sIn].asyncVal, "rec_state": recState[sIn].asyncVal],
                        outputs: [("gdn_out", b.out), ("conv_all", convAll6!), ("new_rec", recState[sOut]),
                                  ("kh_out", kh6!), ("vh_out", vh6!), ("bg_out", bg6!)]
                    )
                    let cDstS1 = Int32(convState[sOut].strideElems(1))
                    let cSrcS1 = Int32(convAll6!.strideElems(1))
                    var cd: [UnsafeMutableRawPointer?] = [convState[sOut].baseAddress]
                    var cs: [UnsafeRawPointer?]        = [UnsafeRawPointer(convAll6!.baseAddress)]
                    var ri: [UnsafeRawPointer?]        = [UnsafeRawPointer(recState[sIn].baseAddress)]
                    var ro: [UnsafeMutableRawPointer?] = [recState[sOut].baseAddress]
                    var kh: [UnsafeRawPointer?]        = [UnsafeRawPointer(kh6!.baseAddress)]
                    var vh: [UnsafeRawPointer?]        = [UnsafeRawPointer(vh6!.baseAddress)]
                    var bg: [UnsafeRawPointer?]        = [UnsafeRawPointer(bg6!.baseAddress)]
                    q4h_commit_gdn_rec_gpu(
                        eng, 1, Int32(len - 1), len < 6,
                        &cd, &cs, cDstS1, cSrcS1,
                        &ri, &ro, Int32(recState[0].strideElems(0)), Int32(recState[0].strideElems(1)),
                        &kh, Int32(kh6!.strideElems(0)), Int32(kh6!.strideElems(1)),
                        &vh, Int32(vh6!.strideElems(0)), Int32(vh6!.strideElems(1)),
                        &bg, Int32(bg6!.strideElems(0)), Int32(bg6!.strideElems(1))
                    )
                } else {
                    try await runANE(
                        fnT6,
                        inputs: ["cur": b.cur.asyncVal, "conv_state": convState[sIn].asyncVal, "rec_state": recState[sIn].asyncVal],
                        outputs: [("gdn_out", b.out), ("conv_all", convAll6!), ("rec_all", recAll6!)]
                    )
                    let cDstS1 = Int32(convState[sOut].strideElems(1))
                    let cSrcS1 = Int32(convAll6!.strideElems(1))
                    let recSrcStride0 = recAll6!.strideElems(0) * recAll6!.elemBytes
                    let recCopyBytes  = min(recState[0].allocationSize, recSrcStride0)
                    var cd: [UnsafeMutableRawPointer?] = [convState[sOut].baseAddress]
                    var cs: [UnsafeRawPointer?]        = [UnsafeRawPointer(convAll6!.baseAddress)]
                    var rd: [UnsafeMutableRawPointer?] = [recState[sOut].baseAddress]
                    var rs: [UnsafeRawPointer?]        = [UnsafeRawPointer(recAll6!.baseAddress)]
                    q4h_commit_gdn_t4_states(1, Int32(len - 1), &cd, &cs, cDstS1, cSrcS1, &rd, &rs, recCopyBytes, recSrcStride0)
                }
                stateCur = sOut
                q4h_m4_hybrid_unpack_out(eng, Int32(tOff + off), Int32(len), Int32(b.out.strideElems(1)), b.out.baseAddress)
                off += len
            }
        }
        msAneGdn += (CFAbsoluteTimeGetCurrent() - tAne0) * 1e3
    }

    private func runAneGdnTileZeroCopy(_ L: LayerSlot, T: Int, tOff: Int) async throws {
        guard let fnP64 = L.fnGdnP128 else {
            // T6-only resident layer (fnGdnP128 released to save RAM) — fall back safely to T6 prefill.
            try await runAneLayerPrefill(L, T: T, pos0: 0, tOff: tOff)
            return
        }
        var sc = L.stateCur
        try await runAneGdnTileZeroCopyCore(
            fnP64: fnP64, fnP32: L.fnGdnP32, fnT6: L.fnGdnT6, hasRecNext: L.hasRecNext,
            convState: L.convState, recState: L.recState,
            convAll6: L.convAll6, recAll6: L.recAll6, kh6: L.kh6, vh6: L.vh6, bg6: L.bg6,
            stateCur: &sc, T: T, tOff: tOff
        )
        L.stateCur = sc
    }

    // Run ONE ANE layer across T > 6 tokens (p128/p64 + tail t6) during single-pass hybrid prefill!
    private func runAneLayerPrefill(_ L: LayerSlot, T: Int, pos0: Int, tOff: Int = 0) async throws {
        let pfT = L.isQSA ? 64 : (L.fnGdnP128 != nil ? L.gdnPfStep : 6)
        var blocks: [(off: Int, len: Int)] = []
        var off = 0
        while off + pfT <= T { blocks.append((off, pfT)); off += pfT }
        while off + 6 <= T   { blocks.append((off, 6));   off += 6 }
        if off < T           { blocks.append((off, T - off)) }

        if L.isQSA {
            let pfCount = blocks.prefix(while: { $0.len == pfT }).count
            if pfCount >= 2 {
                let bufs = [s128!, s128Alt!]
                let fnIn = L.fnQsaInP128!
                let fnOut = L.fnQsaOutP128!

                @inline(__always)
                func submitQsaAsync(_ p0: Int, _ b: BatchSurfs) {
                    let bQ = b.q!, bK = b.k!, bV = b.v!, bIdxQ = b.idxQ!, bIdxK = b.idxK!, bAttnO = b.attnO!
                    q4h_qsa_attend_async(
                        eng, Int32(L.qsaSlot), Int32(p0), Int32(pfT),
                        bQ.baseAddress,    Int32(bQ.strideElems(0)),    Int32(bQ.strideElems(1)),
                        bK.baseAddress,    Int32(bK.strideElems(0)),    Int32(bK.strideElems(1)),
                        bV.baseAddress,    Int32(bV.strideElems(0)),    Int32(bV.strideElems(1)),
                        bIdxQ.baseAddress, Int32(bIdxQ.strideElems(0)), Int32(bIdxQ.strideElems(1)),
                        bIdxK.baseAddress, Int32(bIdxK.strideElems(0)),
                        bAttnO.baseAddress, Int32(bAttnO.strideElems(1))
                    )
                }

                let blk0 = blocks[0]
                q4h_fill_mrope_fp16(eng, Int32(pos0 + blk0.off), Int32(pfT), bufs[0].cos!.baseAddress, bufs[0].sin!.baseAddress)
                q4h_m4_hybrid_pack_cur(eng, Int32(tOff + blk0.off), Int32(pfT), Int32(bufs[0].cur.strideElems(1)), bufs[0].cur.baseAddress)
                let t0a = CFAbsoluteTimeGetCurrent()
                try await runANE(
                    fnIn,
                    inputs: ["cur": bufs[0].cur.asyncVal, "cos": bufs[0].cos!.asyncVal, "sin": bufs[0].sin!.asyncVal],
                    outputs: [("q", bufs[0].q!), ("k", bufs[0].k!), ("v", bufs[0].v!), ("gate", bufs[0].gate!), ("idx_q", bufs[0].idxQ!), ("idx_k", bufs[0].idxK!)]
                )
                msAneQsa += (CFAbsoluteTimeGetCurrent() - t0a) * 1e3
                submitQsaAsync(pos0 + blk0.off, bufs[0])

                for bi in 1..<pfCount {
                    let curB    = bufs[bi & 1]
                    let prevB   = bufs[(bi - 1) & 1]
                    let curBlk  = blocks[bi]
                    let prevBlk = blocks[bi - 1]

                    q4h_fill_mrope_fp16(eng, Int32(pos0 + curBlk.off), Int32(pfT), curB.cos!.baseAddress, curB.sin!.baseAddress)
                    q4h_m4_hybrid_pack_cur(eng, Int32(tOff + curBlk.off), Int32(pfT), Int32(curB.cur.strideElems(1)), curB.cur.baseAddress)
                    let tIn0 = CFAbsoluteTimeGetCurrent()
                    try encodeANE(
                        fnIn,
                        inputs: ["cur": curB.cur.asyncVal, "cos": curB.cos!.asyncVal, "sin": curB.sin!.asyncVal],
                        outputs: [("q", curB.q!), ("k", curB.k!), ("v", curB.v!), ("gate", curB.gate!), ("idx_q", curB.idxQ!), ("idx_k", curB.idxK!)]
                    )
                    let tW0 = CFAbsoluteTimeGetCurrent()
                    q4h_qsa_attend_wait(eng)
                    msQsaMetal += (CFAbsoluteTimeGetCurrent() - tW0) * 1e3
                    await stream.currentWorkCompleted()
                    let dtIn = (CFAbsoluteTimeGetCurrent() - tIn0) * 1e3
                    aneActiveMsTotal += dtIn
                    msAneQsa += dtIn

                    submitQsaAsync(pos0 + curBlk.off, curB)

                    let tOut0 = CFAbsoluteTimeGetCurrent()
                    try encodeANE(
                        fnOut,
                        inputs: ["attn_o": prevB.attnO!.asyncVal, "gate": prevB.gate!.asyncVal],
                        outputs: [("attn_out", prevB.out)]
                    )
                    await stream.currentWorkCompleted()
                    let dtOut = (CFAbsoluteTimeGetCurrent() - tOut0) * 1e3
                    aneActiveMsTotal += dtOut
                    msAneQsa += dtOut
                    q4h_m4_hybrid_unpack_out(eng, Int32(tOff + prevBlk.off), Int32(pfT), Int32(prevB.out.strideElems(1)), prevB.out.baseAddress)
                }

                let lastB   = bufs[(pfCount - 1) & 1]
                let lastBlk = blocks[pfCount - 1]
                let tW1 = CFAbsoluteTimeGetCurrent()
                q4h_qsa_attend_wait(eng)
                msQsaMetal += (CFAbsoluteTimeGetCurrent() - tW1) * 1e3

                let tOut1 = CFAbsoluteTimeGetCurrent()
                try await runANE(
                    fnOut,
                    inputs: ["attn_o": lastB.attnO!.asyncVal, "gate": lastB.gate!.asyncVal],
                    outputs: [("attn_out", lastB.out)]
                )
                msAneQsa += (CFAbsoluteTimeGetCurrent() - tOut1) * 1e3
                q4h_m4_hybrid_unpack_out(eng, Int32(tOff + lastBlk.off), Int32(pfT), Int32(lastB.out.strideElems(1)), lastB.out.baseAddress)

                for bi in pfCount..<blocks.count {
                    let blk = blocks[bi]
                    let b = batchSurfs(blk.len)
                    q4h_fill_mrope_fp16(eng, Int32(pos0 + blk.off), Int32(blk.len), b.cos!.baseAddress, b.sin!.baseAddress)
                    q4h_m4_hybrid_pack_cur(eng, Int32(tOff + blk.off), Int32(blk.len), Int32(b.cur.strideElems(1)), b.cur.baseAddress)
                    try await runQsaLayerStream(L, T: blk.len, pos0: pos0 + blk.off, b: b)
                    q4h_m4_hybrid_unpack_out(eng, Int32(tOff + blk.off), Int32(blk.len), Int32(b.out.strideElems(1)), b.out.baseAddress)
                }
            } else {
                for blk in blocks {
                    let b = batchSurfs(blk.len)
                    q4h_fill_mrope_fp16(eng, Int32(pos0 + blk.off), Int32(blk.len), b.cos!.baseAddress, b.sin!.baseAddress)
                    q4h_m4_hybrid_pack_cur(eng, Int32(tOff + blk.off), Int32(blk.len), Int32(b.cur.strideElems(1)), b.cur.baseAddress)
                    try await runQsaLayerStream(L, T: blk.len, pos0: pos0 + blk.off, b: b)
                    q4h_m4_hybrid_unpack_out(eng, Int32(tOff + blk.off), Int32(blk.len), Int32(b.out.strideElems(1)), b.out.baseAddress)
                }
            }
        } else {
            let tAne0 = CFAbsoluteTimeGetCurrent()
            let pfCount = blocks.prefix(while: { $0.len == pfT }).count
            if pfCount >= 2, let bA = s128, let bB = s128Alt, let fnP64 = L.fnGdnP128 {
                let bufs = [bA, bB]
                q4h_m4_hybrid_pack_cur(eng, Int32(tOff + blocks[0].off), Int32(pfT), Int32(bufs[0].cur.strideElems(1)), bufs[0].cur.baseAddress)
                for bi in 0..<pfCount {
                    let curB = bufs[bi & 1]
                    let sIn = L.stateCur
                    let sOut = sIn ^ 1
                    try encodeANE(
                        fnP64,
                        inputs: ["cur": curB.cur.asyncVal, "conv_state": L.convState[sIn].asyncVal, "rec_state": L.recState[sIn].asyncVal],
                        outputs: [("gdn_out", curB.out), ("new_conv_state", L.convState[sOut]), ("new_rec_state", L.recState[sOut])]
                    )
                    if bi > 0 {
                        let prevB = bufs[(bi - 1) & 1]
                        q4h_m4_hybrid_unpack_out(eng, Int32(tOff + blocks[bi - 1].off), Int32(pfT), Int32(prevB.out.strideElems(1)), prevB.out.baseAddress)
                    }
                    if bi + 1 < pfCount {
                        let nextB = bufs[(bi + 1) & 1]
                        q4h_m4_hybrid_pack_cur(eng, Int32(tOff + blocks[bi + 1].off), Int32(pfT), Int32(nextB.cur.strideElems(1)), nextB.cur.baseAddress)
                    }
                    let tw0 = CFAbsoluteTimeGetCurrent()
                    await stream.currentWorkCompleted()
                    aneActiveMsTotal += (CFAbsoluteTimeGetCurrent() - tw0) * 1e3
                    L.stateCur = sOut
                }
                let lastB = bufs[(pfCount - 1) & 1]
                q4h_m4_hybrid_unpack_out(eng, Int32(tOff + blocks[pfCount - 1].off), Int32(pfT), Int32(lastB.out.strideElems(1)), lastB.out.baseAddress)
                for bi in pfCount..<blocks.count {
                    let blk = blocks[bi]
                    let b = batchSurfs(blk.len)
                    q4h_m4_hybrid_pack_cur(eng, Int32(tOff + blk.off), Int32(blk.len), Int32(b.cur.strideElems(1)), b.cur.baseAddress)
                    let sIn = L.stateCur
                    let sOut = sIn ^ 1
                    if blk.len <= 6 {
                        if L.hasRecNext {
                            try await runANE(
                                L.fnGdnT6!,
                                inputs: ["cur": b.cur.asyncVal, "conv_state": L.convState[sIn].asyncVal, "rec_state": L.recState[sIn].asyncVal],
                                outputs: [("gdn_out", b.out), ("conv_all", L.convAll6!), ("new_rec", L.recState[sOut]),
                                          ("kh_out", L.kh6!), ("vh_out", L.vh6!), ("bg_out", L.bg6!)]
                            )
                            let cDstS1 = Int32(L.convState[sOut].strideElems(1))
                            let cSrcS1 = Int32(L.convAll6!.strideElems(1))
                            var cd: [UnsafeMutableRawPointer?] = [L.convState[sOut].baseAddress]
                            var cs: [UnsafeRawPointer?]        = [UnsafeRawPointer(L.convAll6!.baseAddress)]
                            var ri: [UnsafeRawPointer?]        = [UnsafeRawPointer(L.recState[sIn].baseAddress)]
                            var ro: [UnsafeMutableRawPointer?] = [L.recState[sOut].baseAddress]
                            var kh: [UnsafeRawPointer?]        = [UnsafeRawPointer(L.kh6!.baseAddress)]
                            var vh: [UnsafeRawPointer?]        = [UnsafeRawPointer(L.vh6!.baseAddress)]
                            var bg: [UnsafeRawPointer?]        = [UnsafeRawPointer(L.bg6!.baseAddress)]
                            q4h_commit_gdn_rec_gpu(
                                eng, 1, Int32(blk.len - 1), blk.len < 6,
                                &cd, &cs, cDstS1, cSrcS1,
                                &ri, &ro, Int32(L.recState[0].strideElems(0)), Int32(L.recState[0].strideElems(1)),
                                &kh, Int32(L.kh6!.strideElems(0)), Int32(L.kh6!.strideElems(1)),
                                &vh, Int32(L.vh6!.strideElems(0)), Int32(L.vh6!.strideElems(1)),
                                &bg, Int32(L.bg6!.strideElems(0)), Int32(L.bg6!.strideElems(1))
                            )
                        } else {
                            try await runANE(
                                L.fnGdnT6!,
                                inputs: ["cur": b.cur.asyncVal, "conv_state": L.convState[sIn].asyncVal, "rec_state": L.recState[sIn].asyncVal],
                                outputs: [("gdn_out", b.out), ("conv_all", L.convAll6!), ("rec_all", L.recAll6!)]
                            )
                            let cDstS1 = Int32(L.convState[sOut].strideElems(1))
                            let cSrcS1 = Int32(L.convAll6!.strideElems(1))
                            let recSrcStride0 = L.recAll6!.strideElems(0) * L.recAll6!.elemBytes
                            let recCopyBytes  = min(L.recState[0].allocationSize, recSrcStride0)
                            var cd: [UnsafeMutableRawPointer?] = [L.convState[sOut].baseAddress]
                            var cs: [UnsafeRawPointer?]        = [UnsafeRawPointer(L.convAll6!.baseAddress)]
                            var rd: [UnsafeMutableRawPointer?] = [L.recState[sOut].baseAddress]
                            var rs: [UnsafeRawPointer?]        = [UnsafeRawPointer(L.recAll6!.baseAddress)]
                            q4h_commit_gdn_t4_states(1, Int32(blk.len - 1), &cd, &cs, cDstS1, cSrcS1, &rd, &rs, recCopyBytes, recSrcStride0)
                        }
                        L.stateCur = sOut
                    } else {
                        try await runANE(
                            fnP64,
                            inputs: ["cur": b.cur.asyncVal, "conv_state": L.convState[sIn].asyncVal, "rec_state": L.recState[sIn].asyncVal],
                            outputs: [("gdn_out", b.out), ("new_conv_state", L.convState[sOut]), ("new_rec_state", L.recState[sOut])]
                        )
                        L.stateCur = sOut
                    }
                    q4h_m4_hybrid_unpack_out(eng, Int32(tOff + blk.off), Int32(blk.len), Int32(b.out.strideElems(1)), b.out.baseAddress)
                }
            } else {
                for blk in blocks {
                    let b = batchSurfs(blk.len)
                    q4h_m4_hybrid_pack_cur(eng, Int32(tOff + blk.off), Int32(blk.len), Int32(b.cur.strideElems(1)), b.cur.baseAddress)
                    let sIn = L.stateCur
                    let sOut = sIn ^ 1
                    if blk.len <= 6 {
                        if L.hasRecNext {
                            try await runANE(
                                L.fnGdnT6!,
                                inputs: ["cur": b.cur.asyncVal, "conv_state": L.convState[sIn].asyncVal, "rec_state": L.recState[sIn].asyncVal],
                                outputs: [("gdn_out", b.out), ("conv_all", L.convAll6!), ("new_rec", L.recState[sOut]),
                                          ("kh_out", L.kh6!), ("vh_out", L.vh6!), ("bg_out", L.bg6!)]
                            )
                            let cDstS1 = Int32(L.convState[sOut].strideElems(1))
                            let cSrcS1 = Int32(L.convAll6!.strideElems(1))
                            var cd: [UnsafeMutableRawPointer?] = [L.convState[sOut].baseAddress]
                            var cs: [UnsafeRawPointer?]        = [UnsafeRawPointer(L.convAll6!.baseAddress)]
                            var ri: [UnsafeRawPointer?]        = [UnsafeRawPointer(L.recState[sIn].baseAddress)]
                            var ro: [UnsafeMutableRawPointer?] = [L.recState[sOut].baseAddress]
                            var kh: [UnsafeRawPointer?]        = [UnsafeRawPointer(L.kh6!.baseAddress)]
                            var vh: [UnsafeRawPointer?]        = [UnsafeRawPointer(L.vh6!.baseAddress)]
                            var bg: [UnsafeRawPointer?]        = [UnsafeRawPointer(L.bg6!.baseAddress)]
                            q4h_commit_gdn_rec_gpu(
                                eng, 1, Int32(blk.len - 1), blk.len < 6,
                                &cd, &cs, cDstS1, cSrcS1,
                                &ri, &ro, Int32(L.recState[0].strideElems(0)), Int32(L.recState[0].strideElems(1)),
                                &kh, Int32(L.kh6!.strideElems(0)), Int32(L.kh6!.strideElems(1)),
                                &vh, Int32(L.vh6!.strideElems(0)), Int32(L.vh6!.strideElems(1)),
                                &bg, Int32(L.bg6!.strideElems(0)), Int32(L.bg6!.strideElems(1))
                            )
                        } else {
                            try await runANE(
                                L.fnGdnT6!,
                                inputs: ["cur": b.cur.asyncVal, "conv_state": L.convState[sIn].asyncVal, "rec_state": L.recState[sIn].asyncVal],
                                outputs: [("gdn_out", b.out), ("conv_all", L.convAll6!), ("rec_all", L.recAll6!)]
                            )
                            let cDstS1 = Int32(L.convState[sOut].strideElems(1))
                            let cSrcS1 = Int32(L.convAll6!.strideElems(1))
                            let recSrcStride0 = L.recAll6!.strideElems(0) * L.recAll6!.elemBytes
                            let recCopyBytes  = min(L.recState[0].allocationSize, recSrcStride0)
                            var cd: [UnsafeMutableRawPointer?] = [L.convState[sOut].baseAddress]
                            var cs: [UnsafeRawPointer?]        = [UnsafeRawPointer(L.convAll6!.baseAddress)]
                            var rd: [UnsafeMutableRawPointer?] = [L.recState[sOut].baseAddress]
                            var rs: [UnsafeRawPointer?]        = [UnsafeRawPointer(L.recAll6!.baseAddress)]
                            q4h_commit_gdn_t4_states(1, Int32(blk.len - 1), &cd, &cs, cDstS1, cSrcS1, &rd, &rs, recCopyBytes, recSrcStride0)
                        }
                        L.stateCur = sOut
                    } else {
                        try await runANE(
                            L.fnGdnP128!,
                            inputs: ["cur": b.cur.asyncVal, "conv_state": L.convState[sIn].asyncVal, "rec_state": L.recState[sIn].asyncVal],
                            outputs: [("gdn_out", b.out), ("new_conv_state", L.convState[sOut]), ("new_rec_state", L.recState[sOut])]
                        )
                        L.stateCur = sOut
                    }
                    q4h_m4_hybrid_unpack_out(eng, Int32(tOff + blk.off), Int32(blk.len), Int32(b.out.strideElems(1)), b.out.baseAddress)
                }
            }
            msAneGdn += (CFAbsoluteTimeGetCurrent() - tAne0) * 1e3
        }
    }

    private static func makePrefillTiles(T: Int, mode: String, headTok: Int, midMax: Int, step: Int = 64) -> [(off: Int, len: Int)] {
        let s = max(64, step)
        if mode == "2half" || mode == "2half_sync" || mode == "2half_x" || T < 1024 {
            let tMid = max(s, min(T - s, ((T / 2 + s / 2) / s) * s))
            return [(0, tMid), (tMid, T - tMid)]
        }
        let n: Int
        switch mode {
        case "n3", "n3_x": n = 3
        case "n4", "n4_x": n = 4
        case "n6", "n6_x": n = 6
        case "n8", "n8_x": n = 8
        default: n = 0
        }
        if n > 0 {
            let base = max(s, ((T / n) / s) * s)
            var out: [(off: Int, len: Int)] = []
            var off = 0
            for i in 0..<n {
                let len = (i == n - 1) ? (T - off) : min(base, T - off - s)
                if len <= 0 { break }
                out.append((off, len))
                off += len
                if off >= T { break }
            }
            return out
        }
        let h = max(128, (headTok / s) * s)
        let tailBase = h
        if T <= h + tailBase + 256 {
            let tMid = max(s, min(T - s, ((T / 2 + s / 2) / s) * s))
            return [(0, tMid), (tMid, T - tMid)]
        }
        let midTotal = ((T - h - tailBase) / s) * s
        let nMid = max(1, (midTotal + midMax - 1) / max(256, midMax))
        var out: [(off: Int, len: Int)] = [(0, h)]
        var off = h
        var remMid = midTotal
        for i in 0..<nMid {
            let want = (i == nMid - 1) ? remMid : max(s, ((remMid / (nMid - i)) / s) * s)
            out.append((off, want))
            off += want
            remMid -= want
        }
        out.append((off, T - off))
        return out
    }

    // Unified Interleaved Hybrid Trunk Forward (works for BOTH Decode T=1..6 AND multi-token prefill)
    private func forwardTrunkHybrid(
        tokens: [Int32],
        computeLogits: Bool,
        allLogits: Bool,
        saveForMtp: Bool,
        saveGdnRb: Bool,
        snapshotSeq: Bool,
        useSeqPf: Bool,
        shouldStop: (@Sendable () async -> Bool)? = nil,
        onLayerProgress: (@Sendable (Int, UInt64) -> Void)? = nil
    ) async throws -> [Int32] {
        let T = tokens.count
        if snapshotSeq { q4h_snapshot_seq(eng) }

        tokens.withUnsafeBufferPointer { tp in
            q4h_m4_hybrid_trunk_begin(eng, tp.baseAddress!, Int32(T), useSeqPf)
        }
        q4h_m4_sampling_position(eng, Int32(pos + T))
        // Fast path for pure-GPU resident decode (aneLayerMask == 0, T <= 128):
        // avoids per-cycle ProcessInfo.arguments, HardwareProfile.current(), and mach host_statistics64 inside the GPU handoff!
        if aneLayerMask == 0 && !useSeqPf && T <= 128 && shouldStop == nil && onLayerProgress == nil && computeLogits && allLogits {
            let tg0 = CFAbsoluteTimeGetCurrent()
            q4h_m4_hybrid_run_gpu_layers(eng, 0, 40, Int32(T), Int32(pos), saveGdnRb, false, false)
            msGpuLayersWall += (CFAbsoluteTimeGetCurrent() - tg0) * 1e3
            var outIds = [Int32](repeating: 0, count: T)
            let tH0 = CFAbsoluteTimeGetCurrent()
            outIds.withUnsafeMutableBufferPointer { ob in
                q4h_m4_hybrid_trunk_finish(eng, Int32(T), true, false, saveForMtp, ob.baseAddress!, nil, nil)
            }
            msAneHead += (CFAbsoluteTimeGetCurrent() - tH0) * 1e3
            // Zero ANE layers can still run the shared expert on the ANE: report its failure as the normal path does.
            try aneShExpRunner?.checkCompletion()
            return outIds
        }
        if T <= 6, let b6 = s6, let bCos = b6.cos, let bSin = b6.sin {
            q4h_fill_mrope_fp16(eng, Int32(pos), Int32(T), bCos.baseAddress, bSin.baseAddress)
        }

        let pfArgs = ProcessInfo.processInfo.arguments
        func pfArgStr(_ k: String, _ d: String) -> String {
            if let i = pfArgs.firstIndex(of: k), i + 1 < pfArgs.count { return pfArgs[i + 1] }
            return d
        }
        func pfArgInt(_ k: String, _ d: Int) -> Int {
            if let i = pfArgs.firstIndex(of: k), i + 1 < pfArgs.count, let v = Int(pfArgs[i + 1]) { return v }
            return d
        }
        let pfTileMode = pfArgStr("-pf_tile_mode", T > 6144 ? "n3_x" : "2half_x")
        let pfEarlyPf  = (pfTileMode == "2half_sync") ? false : (pfArgInt("-early_pf", 1) != 0)
        let pfHeadTok  = pfArgInt("-pf_head_tok", 512)
        let pfMidMax   = pfArgInt("-pf_mid_max", 1536)
        let pfUseCross = pfTileMode.hasSuffix("_x")
        let pfUseZC    = (pfTileMode != "2half_sync") && (pfArgInt("-pf_zc", 1) != 0)
        let pfStreamOn = (pfArgInt("-pf_stream_gdn30", 1) != 0)
        let hwPfProfile = HardwareProfile.current()
        let allowZeroLayerStream: Bool = {
            if CoreAICacheGuard.noCacheMutations { return false }
            if let i = pfArgs.firstIndex(of: "-pf_stream_0l"), i + 1 < pfArgs.count, let v = Int(pfArgs[i + 1]) {
                return v != 0
            }
            return hwPfProfile.autoStreamZeroLayerP128Prefill
        }()
        let pfGpuTailArg: Int = {
            if let i = pfArgs.firstIndex(of: "-pf_gpu_tail"), i + 1 < pfArgs.count, let v = Int(pfArgs[i + 1]) {
                return v
            }
            // When streaming 30L p128 prefill from a 0L decode session (no resident t6 slots),
            // route <32 remainder tail tokens to Metal GPU instead of loading t6 functions from p128 bundles.
            return (aneLayerCount == 0 && allowZeroLayerStream) ? 1 : 0
        }()
        let availMemMB = hybridAvailMemMBPublic()
        let hasT6OnlyResident = layers.contains(where: { $0 != nil && !$0!.isQSA && $0!.fnGdnP128 == nil })
        let allowResidentStream = !useSeqPf && (aneLayerCount > 0 || allowZeroLayerStream)
        let useStreamGdn30 = !CoreAICacheGuard.noCacheMutations && (useSeqPf || allowResidentStream) && T >= 1024 && pfUseZC && pfUseCross &&
            hasAll10AneChunks && (aneLayerCount > 0 || allowZeroLayerStream) && (aneLayerCount < 30 || hasT6OnlyResident) && pfStreamOn &&
            (availMemMB >= (hwPfProfile.physicalRamGB < 10.0 ? 600.0 : 1550.0))
        let streamPreloadAhead = (availMemMB >= 2200.0)
        // Interleaved ANE+GPU split for streamed GDN layers (L04..L38):
        //   pfGpuTailArg <= 0: 100% ANE (p64 + t6 tail)
        //   pfGpuTailArg == 1: exact p64 blocks on ANE, <64 remainder tail on GPU (0 t6 loaded!)
        //   pfGpuTailArg >  1: last ~pfGpuTailArg tokens on GPU GDN (overlapped with next layer ANE!), rest p64 on ANE!
        let pfStep = anePfStep
        let pfStep32 = Int32(pfStep)
        let streamAneTokens: Int = {
            if pfGpuTailArg <= 0 { return T }
            if pfGpuTailArg == 1 { return (T / pfStep) * pfStep }
            let wantAne = max(pfStep, T - pfGpuTailArg)
            return max(pfStep, (wantAne / pfStep) * pfStep)
        }()

        if (useSeqPf || useStreamGdn30) && T >= 1024 && pfUseZC && !gdnLayerIndices.isEmpty {
            ensurePfZeroCopyPool(nP64: T / pfStep)
        }
        if useStreamGdn30 {
            ensurePfStreamStateBufs()
        }

        let activeMask: UInt64 = useStreamGdn30 ? (aneLayerMask | 0x7777777777) : aneLayerMask
        if useStreamGdn30 {
            q4h_m4_hybrid_set_active_ane_mask(eng, activeMask)
        }
        var activeStreamChunk: StreamPrefillChunk? = nil
        var nextChunkTask: Task<StreamPrefillChunk, Error>? = nil
        let needStreamT6 = (pfGpuTailArg <= 0 || hasT6OnlyResident) && ((T % 32) != 0 || (pfStep == 64 && (T % 64) != 0))
        let streamAneDir = aneDirURL
        // Defer loading chunk c+1 until entering QSA layer (il % 4 == 2 -> il+1 is QSA, where NVMe has ~75 ms idle slack!)
        // so CoreAI cache reads NEVER contend with GDN layers' 8-lane MoE NVMe prefetcher!
        defer {
            nextChunkTask?.cancel()
            nextChunkTask = nil
            activeStreamChunk = nil
            if useStreamGdn30 {
                q4h_m4_hybrid_set_active_ane_mask(eng, aneLayerMask)
            }
        }

        @inline(__always) func isAneLayer(_ idx: Int) -> Bool {
            idx >= 0 && idx < 40 && ((activeMask & (1 << UInt64(idx))) != 0)
        }
        @inline(__always) func isAneGdnLayer(_ idx: Int) -> Bool {
            isAneLayer(idx) && (idx % 4 != 3)
        }

        var prevTileCommitted: [DispatchSemaphore]? = nil
        var il = 0
        while il < 40 {
            if let stop = shouldStop, await stop() {
                syncWaitGroup(gpuPostGroup)
                return []
            }
            if !isAneLayer(il) {
                var end = il + 1
                while end < 40 && !isAneLayer(end) { end += 1 }
                let nextSupportsZC = useStreamGdn30 || (end < 40 && layers[end]?.fnGdnP128 != nil)
                let canHandoffToAne = (useSeqPf || useStreamGdn30) && T >= 1024 && pfUseCross &&
                    end >= 2 && end < 40 && isAneGdnLayer(end) && nextSupportsZC
                let tg0 = CFAbsoluteTimeGetCurrent()
                if canHandoffToAne {
                    if end - 1 > il {
                        q4h_m4_hybrid_run_gpu_layers(eng, Int32(il), Int32(end - 1), Int32(T), Int32(pos), saveGdnRb, useSeqPf, false)
                    }
                    q4h_m4_hybrid_run_gpu_layer_trunk_only(eng, Int32(end - 1), Int32(T), Int32(pos))
                    msGpuLayersWall += (CFAbsoluteTimeGetCurrent() - tg0) * 1e3

                    let tiles = Self.makePrefillTiles(T: T, mode: pfTileMode, headTok: pfHeadTok, midMax: pfMidMax, step: pfStep)
                    let useZC = pfUseZC && pfCurP64.count >= (T / pfStep)
                    let curSems = (0..<tiles.count).map { _ in DispatchSemaphore(value: 0) }
                    let gpuIl = Int32(end - 1)
                    let nTiles = Int32(tiles.count)
                    let tFull = Int32(T)
                    let engBox = SendableBox(v: eng)
                    let p64Stride = pfP64Stride
                    let curPtrsBox = SendableBox(v: useZC ? pfCurP64Ptrs : [])
                    let nextIsStreamed = (layers[end] == nil)
                    let nextAneLimit = nextIsStreamed ? streamAneTokens : T
                    for (ti, tile) in tiles.enumerated() {
                        let semToSignal = curSems[ti]
                        let b0 = tile.off / pfStep
                        let aneLen = max(0, min(tile.off + tile.len, nextAneLimit) - tile.off)
                        let nP64 = Int32(aneLen / pfStep)
                        gpuPostGroup.enter()
                        gpuPostQueue.async {
                            if useZC && nP64 > 0 {
                                let curSlice = Array(curPtrsBox.v[b0..<(b0 + Int(nP64))])
                                curSlice.withUnsafeBufferPointer { cbp in
                                    q4h_m4_hybrid_gpu_moe_tile_zc(
                                        engBox.v, gpuIl, Int32(ti), nTiles,
                                        Int32(tile.off), Int32(tile.len), tFull,
                                        pfEarlyPf, nP64, p64Stride, pfStep32, cbp.baseAddress
                                    )
                                }
                            } else {
                                q4h_m4_hybrid_gpu_moe_tile_zc(
                                    engBox.v, gpuIl, Int32(ti), nTiles,
                                    Int32(tile.off), Int32(tile.len), tFull,
                                    pfEarlyPf, 0, p64Stride, pfStep32, nil
                                )
                            }
                            semToSignal.signal()
                            self.gpuPostGroup.leave()
                        }
                    }
                    prevTileCommitted = curSems
                } else if onLayerProgress != nil && T >= 128 && (end - il) > 4 {
                    var cur = il
                    while cur < end {
                        if let stop = shouldStop, await stop() { return [] }
                        let sliceEnd = min(end, cur + 4)
                        let ts0 = CFAbsoluteTimeGetCurrent()
                        q4h_m4_hybrid_run_gpu_layers(eng, Int32(cur), Int32(sliceEnd), Int32(T), Int32(pos), saveGdnRb, useSeqPf, false)
                        msGpuLayersWall += (CFAbsoluteTimeGetCurrent() - ts0) * 1e3
                        cur = sliceEnd
                        onLayerProgress?(cur, totalSessionAneCalls)
                    }
                    prevTileCommitted = nil
                } else {
                    q4h_m4_hybrid_run_gpu_layers(eng, Int32(il), Int32(end), Int32(T), Int32(pos), saveGdnRb, useSeqPf, false)
                    msGpuLayersWall += (CFAbsoluteTimeGetCurrent() - tg0) * 1e3
                    prevTileCommitted = nil
                }
                il = end
                if !(onLayerProgress != nil && T >= 128 && !canHandoffToAne) {
                    onLayerProgress?(il, totalSessionAneCalls)
                }
            } else if let L = layers[il], (T <= 6 || T < 1024 || L.fnGdnP128 != nil || !useStreamGdn30) {
                if T <= 6, let b6 = s6 {
                    let tp0 = CFAbsoluteTimeGetCurrent()
                    q4h_m4_hybrid_ane_pre(eng, Int32(il), Int32(T), saveGdnRb, Int32(b6.cur.strideElems(1)), b6.cur.baseAddress)
                    msAnePreWall += (CFAbsoluteTimeGetCurrent() - tp0) * 1e3
                    if L.isQSA {
                        try await runQsaLayerStream(L, T: T, pos0: pos, b: b6)
                    } else {
                        let tAne0 = CFAbsoluteTimeGetCurrent()
                        let sIn = L.stateCur
                        let sOut = sIn ^ 1
                        try await runANE(
                            L.fnGdnT6!,
                            inputs: ["cur": b6.cur.asyncVal, "conv_state": L.convState[sIn].asyncVal, "rec_state": L.recState[sIn].asyncVal],
                            outputs: L.hasRecNext
                                ? [("gdn_out", b6.out), ("conv_all", L.convAll6!), ("new_rec", L.recState[sOut]),
                                   ("kh_out", L.kh6!), ("vh_out", L.vh6!), ("bg_out", L.bg6!)]
                                : [("gdn_out", b6.out), ("conv_all", L.convAll6!), ("rec_all", L.recAll6!)]
                        )
                        msAneGdn += (CFAbsoluteTimeGetCurrent() - tAne0) * 1e3
                    }
                    let tpo0 = CFAbsoluteTimeGetCurrent()
                    q4h_m4_hybrid_ane_post(eng, Int32(il), Int32(T), Int32(b6.out.strideElems(1)), b6.out.baseAddress, useSeqPf, false)
                    msAnePostWall += (CFAbsoluteTimeGetCurrent() - tpo0) * 1e3
                } else {
                    if useSeqPf && T >= 1024 && !L.isQSA {
                        let tiles = Self.makePrefillTiles(T: T, mode: pfTileMode, headTok: pfHeadTok, midMax: pfMidMax, step: pfStep)
                        let useZC = pfUseZC && (L.fnGdnP128 != nil) && pfCurP64.count >= (T / pfStep)
                        if prevTileCommitted == nil {
                            let tp0 = CFAbsoluteTimeGetCurrent()
                            if useZC {
                                let totalP64 = Int32(T / pfStep)
                                let stride = pfP64Stride
                                pfCurP64Ptrs.withUnsafeBufferPointer { bp in
                                    q4h_m4_hybrid_ane_pre_zc(eng, Int32(il), Int32(T), totalP64, stride, pfStep32, bp.baseAddress)
                                }
                            } else {
                                q4h_m4_hybrid_ane_pre(eng, Int32(il), Int32(T), false, 0, nil)
                            }
                            msAnePreWall += (CFAbsoluteTimeGetCurrent() - tp0) * 1e3
                        }
                        if pfTileMode == "2half_sync" {
                            // Exact legacy 2-Half synchronous post_half baseline for clean A/B comparison
                            for (ti, tile) in tiles.enumerated() {
                                try await runAneLayerPrefill(L, T: tile.len, pos0: pos + tile.off, tOff: tile.off)
                                let tpo = CFAbsoluteTimeGetCurrent()
                                q4h_m4_hybrid_ane_post_tile(eng, Int32(il), Int32(ti), Int32(tiles.count), Int32(tile.off), Int32(tile.len), Int32(T), pfEarlyPf, false)
                                msAnePostWall += (CFAbsoluteTimeGetCurrent() - tpo) * 1e3
                            }
                            prevTileCommitted = nil
                        } else {
                            // Decoupled 3-Engine Zero-Copy Wavefront: ANE (stream) || GPU MoE (gpuPostQueue -> eng->queue) || NVMe (early_pf on tile 0)!
                            let nextSupportsZC = useStreamGdn30 || ((il + 1) < 40 && layers[il + 1]?.fnGdnP128 != nil)
                            let canFuseNextPerTile = pfUseCross && tiles.count >= 2 && tiles.count <= 16 &&
                                (il + 1) >= 2 && (il + 1) < 40 && isAneGdnLayer(il + 1) && (!useZC || nextSupportsZC)
                            let curSems: [DispatchSemaphore]? = canFuseNextPerTile
                                ? (0..<tiles.count).map { _ in DispatchSemaphore(value: 0) } : nil
                            let curIl = Int32(il)
                            let nTiles = Int32(tiles.count)
                            let tFull = Int32(T)
                            let engBox = SendableBox(v: eng)
                            let prevSems = prevTileCommitted
                            let p64Stride = pfP64Stride
                            let outPtrsBox = SendableBox(v: useZC ? pfOutP64Ptrs : [])
                            let curPtrsBox = SendableBox(v: (useZC && canFuseNextPerTile) ? pfCurP64Ptrs : [])

                            for (ti, tile) in tiles.enumerated() {
                                if let ps = prevSems {
                                    let tw0 = CFAbsoluteTimeGetCurrent()
                                    syncWaitSem(ps[ti])
                                    q4h_m4_hybrid_wait_next_tile(engBox.v, curIl, Int32(ti))
                                    msAnePreWall += (CFAbsoluteTimeGetCurrent() - tw0) * 1e3
                                }
                                if useZC {
                                    try await runAneGdnTileZeroCopy(L, T: tile.len, tOff: tile.off)
                                } else {
                                    try await runAneLayerPrefill(L, T: tile.len, pos0: pos + tile.off, tOff: tile.off)
                                }
                                let semToSignal = curSems?[ti]
                                let b0 = tile.off / pfStep
                                let nP64 = Int32(tile.len / pfStep)
                                gpuPostGroup.enter()
                                gpuPostQueue.async {
                                    if useZC {
                                        let outSlice = Array(outPtrsBox.v[b0..<(b0 + Int(nP64))])
                                        outSlice.withUnsafeBufferPointer { obp in
                                            if canFuseNextPerTile {
                                                let curSlice = Array(curPtrsBox.v[b0..<(b0 + Int(nP64))])
                                                curSlice.withUnsafeBufferPointer { cbp in
                                                    q4h_m4_hybrid_ane_post_tile_zc(
                                                        engBox.v, curIl, Int32(ti), nTiles,
                                                        Int32(tile.off), Int32(tile.len), tFull,
                                                        pfEarlyPf, true, false, nP64, p64Stride, pfStep32,
                                                        obp.baseAddress, cbp.baseAddress
                                                    )
                                                }
                                            } else {
                                                q4h_m4_hybrid_ane_post_tile_zc(
                                                    engBox.v, curIl, Int32(ti), nTiles,
                                                    Int32(tile.off), Int32(tile.len), tFull,
                                                    pfEarlyPf, false, false, nP64, p64Stride, pfStep32,
                                                    obp.baseAddress, nil
                                                )
                                            }
                                        }
                                    } else {
                                        q4h_m4_hybrid_ane_post_tile(engBox.v, curIl, Int32(ti), nTiles, Int32(tile.off), Int32(tile.len), tFull, pfEarlyPf, canFuseNextPerTile)
                                    }
                                    semToSignal?.signal()
                                    self.gpuPostGroup.leave()
                                }
                            }
                            if canFuseNextPerTile {
                                prevTileCommitted = curSems
                            } else {
                                let tpo = CFAbsoluteTimeGetCurrent()
                                syncWaitGroup(gpuPostGroup)
                                msAnePostWall += (CFAbsoluteTimeGetCurrent() - tpo) * 1e3
                                prevTileCommitted = nil
                            }
                        }
                        // Entering QSA layer (il % 4 == 2 -> next is GPU QSA trunk with ~105 ms pure NVMe idle slack): preload next streamed chunk now!
                        if useStreamGdn30 && streamPreloadAhead && (il % 4 == 2) && nextChunkTask == nil {
                            let nextC = (il / 4) + 1
                            if nextC < 10 && (layers[nextC * 4] == nil || layers[nextC * 4]?.fnGdnP128 == nil) && isAneGdnLayer(nextC * 4) {
                                let noticeCb = self.onCacheRecompileNotice
                                nextChunkTask = Task.detached(priority: .userInitiated) {
                                    try await Self.loadStreamPrefillChunk(aneDir: streamAneDir, chunkId: nextC, needT6: needStreamT6, pfStep: pfStep, onRecompileNotice: noticeCb)
                                }
                            }
                        }
                    } else {
                        let tp0 = CFAbsoluteTimeGetCurrent()
                        q4h_m4_hybrid_ane_pre(eng, Int32(il), Int32(T), saveGdnRb, 0, nil)
                        msAnePreWall += (CFAbsoluteTimeGetCurrent() - tp0) * 1e3
                        if snapshotSeq && saveGdnRb && !useSeqPf && MTPDraftBudget.splitModes.contains(T - 1) {
                            precondition(il == 0 && !L.isQSA && gdnLayerIndices == [0])
                            if splitCheckpoint == nil {
                                splitCheckpoint = SplitGdnCheckpoint(layer: L, dev: mtlDev, eng: eng)
                            }
                            let original = L.stateCur
                            try await runAneLayerPrefill(L, T: 6, pos0: pos)
                            splitCheckpoint!.exchange(L, index: original)
                            do {
                                try await runAneLayerPrefill(L, T: T - 6, pos0: pos + 6, tOff: 6)
                            } catch {
                                splitCheckpoint!.exchange(L, index: original)
                                L.stateCur = original
                                throw error
                            }
                            splitBlocks += 1
                            splitTailRows += T - 6
                        } else {
                            try await runAneLayerPrefill(L, T: T, pos0: pos)
                        }
                        let tpo0 = CFAbsoluteTimeGetCurrent()
                        q4h_m4_hybrid_ane_post(eng, Int32(il), Int32(T), 0, nil, useSeqPf, false)
                        msAnePostWall += (CFAbsoluteTimeGetCurrent() - tpo0) * 1e3
                        prevTileCommitted = nil
                    }
                }
                il += 1
                if T >= 128 || il % 4 == 0 { onLayerProgress?(il, totalSessionAneCalls) }
            } else {
                // Streamed GDN30 ANE prefill layer (chunks 1..9: <=2 chunks in RAM, 0 MB kept for decode, exact GDN state sync!)
                let chunkId = il / 4
                if activeStreamChunk?.chunkId != chunkId {
                    activeStreamChunk = nil
                    if let task = nextChunkTask {
                        activeStreamChunk = try await task.value
                        nextChunkTask = nil
                    } else {
                        activeStreamChunk = try await Self.loadStreamPrefillChunk(aneDir: streamAneDir, chunkId: chunkId, needT6: needStreamT6, pfStep: pfStep, onRecompileNotice: self.onCacheRecompileNotice)
                    }
                }
                let scChunk = activeStreamChunk!
                let fnP64 = scChunk.gdnP64[il]!
                let fnP32 = scChunk.gdnP32[il]
                let fnT6  = scChunk.gdnT6[il]
                if pfStreamConv.isEmpty || (fnT6 != nil && pfStreamConvAll6 == nil) {
                    ensurePfStreamStateBufs(sampleP128: fnP64, sampleT6: fnT6)
                }
                if pfCurP64.count < (T / pfStep) {
                    ensurePfZeroCopyPool(nP64: T / pfStep, sampleP64: fnP64, sampleP32: fnP32)
                }
                let resL = layers[il]
                let tiles = Self.makePrefillTiles(T: T, mode: pfTileMode, headTok: pfHeadTok, midMax: pfMidMax, step: pfStep)

                if prevTileCommitted == nil {
                    let tp0 = CFAbsoluteTimeGetCurrent()
                    let totalP64 = Int32((resL != nil ? T : streamAneTokens) / pfStep)
                    let stride = pfP64Stride
                    pfCurP64Ptrs.withUnsafeBufferPointer { bp in
                        q4h_m4_hybrid_ane_pre_zc(eng, Int32(il), Int32(T), totalP64, stride, pfStep32, bp.baseAddress)
                    }
                    msAnePreWall += (CFAbsoluteTimeGetCurrent() - tp0) * 1e3
                }

                // Initialize ANE GDN state: resident t6-only layers own their own convState/recState;
                // non-resident streamed layers use shared pfStreamConv/pfStreamRec synced with GPU GDN!
                var streamStateCur: Int
                if let rL = resL {
                    if pos == 0 {
                        rL.convState[0].zero()
                        rL.recState[0].zero()
                        rL.stateCur = 0
                    }
                    streamStateCur = rL.stateCur
                } else {
                    if pos == 0 {
                        pfStreamConv[0].zero()
                        pfStreamRec[0].zero()
                    } else {
                        q4h_m4_hybrid_sync_gdn_state(
                            eng, Int32(il), false, false,
                            pfStreamConv[0].baseAddress, Int32(pfStreamConv[0].strideElems(1)),
                            pfStreamRec[0].baseAddress, Int32(pfStreamRec[0].strideElems(0)), Int32(pfStreamRec[0].strideElems(1))
                        )
                    }
                    streamStateCur = 0
                }

                let canFuseNextPerTile = pfUseCross && tiles.count >= 2 && tiles.count <= 16 &&
                    (il + 1) >= 2 && (il + 1) < 40 && isAneGdnLayer(il + 1)
                let curSems: [DispatchSemaphore]? = canFuseNextPerTile
                    ? (0..<tiles.count).map { _ in DispatchSemaphore(value: 0) } : nil
                let curIl = Int32(il)
                let nTiles = Int32(tiles.count)
                let tFull = Int32(T)
                let engBox = SendableBox(v: eng)
                let prevSems = prevTileCommitted
                let p64Stride = pfP64Stride
                let outPtrsBox = SendableBox(v: pfOutP64Ptrs)
                let curPtrsBox = SendableBox(v: canFuseNextPerTile ? pfCurP64Ptrs : [])
                let useGpuTailSplit = (resL == nil) && (pfGpuTailArg >= 1)

                for (ti, tile) in tiles.enumerated() {
                    if let ps = prevSems {
                        let tw0 = CFAbsoluteTimeGetCurrent()
                        syncWaitSem(ps[ti])
                        q4h_m4_hybrid_wait_next_tile(engBox.v, curIl, Int32(ti))
                        msAnePreWall += (CFAbsoluteTimeGetCurrent() - tw0) * 1e3
                    }
                    let aneLen = useGpuTailSplit
                        ? max(0, min(tile.off + tile.len, streamAneTokens) - tile.off)
                        : tile.len
                    let hasGpuTail = useGpuTailSplit && (aneLen < tile.len)
                    if aneLen > 0 {
                        if let rL = resL {
                            try await runAneGdnTileZeroCopyCore(
                                fnP64: fnP64, fnP32: fnP32, fnT6: fnT6, hasRecNext: scChunk.hasRecNext && rL.hasRecNext,
                                convState: rL.convState, recState: rL.recState,
                                convAll6: rL.convAll6, recAll6: rL.recAll6,
                                kh6: rL.kh6, vh6: rL.vh6, bg6: rL.bg6,
                                stateCur: &streamStateCur, T: aneLen, tOff: tile.off
                            )
                            rL.stateCur = streamStateCur
                        } else {
                            try await runAneGdnTileZeroCopyCore(
                                fnP64: fnP64, fnP32: fnP32, fnT6: fnT6, hasRecNext: scChunk.hasRecNext && pfStreamHasRecNext,
                                convState: pfStreamConv, recState: pfStreamRec,
                                convAll6: pfStreamConvAll6, recAll6: pfStreamRecAll6,
                                kh6: pfStreamKh6, vh6: pfStreamVh6, bg6: pfStreamBg6,
                                stateCur: &streamStateCur, T: aneLen, tOff: tile.off
                            )
                        }
                    }
                    // On the final tile of non-resident layers, sync ANE -> GPU BEFORE enqueueing post_tile_zc so GPU GDN tail (if any)
                    // reads exact post-ANE state from rd_ping and writes final post-T state to wr_ping!
                    if resL == nil && ti == tiles.count - 1 {
                        q4h_m4_hybrid_sync_gdn_state(
                            eng, Int32(il), true, hasGpuTail,
                            pfStreamConv[streamStateCur].baseAddress, Int32(pfStreamConv[streamStateCur].strideElems(1)),
                            pfStreamRec[streamStateCur].baseAddress, Int32(pfStreamRec[streamStateCur].strideElems(0)), Int32(pfStreamRec[streamStateCur].strideElems(1))
                        )
                    }
                    let semToSignal = curSems?[ti]
                    let b0 = tile.off / pfStep
                    let nP64 = Int32(aneLen / pfStep)
                    gpuPostGroup.enter()
                    gpuPostQueue.async {
                        if nP64 > 0 {
                            let outSlice = Array(outPtrsBox.v[b0..<(b0 + Int(nP64))])
                            outSlice.withUnsafeBufferPointer { obp in
                                if canFuseNextPerTile {
                                    let curSlice = Array(curPtrsBox.v[b0..<(b0 + Int(nP64))])
                                    curSlice.withUnsafeBufferPointer { cbp in
                                        q4h_m4_hybrid_ane_post_tile_zc(
                                            engBox.v, curIl, Int32(ti), nTiles,
                                            Int32(tile.off), Int32(tile.len), tFull,
                                            pfEarlyPf, true, hasGpuTail, nP64, p64Stride, pfStep32,
                                            obp.baseAddress, cbp.baseAddress
                                        )
                                    }
                                } else {
                                    q4h_m4_hybrid_ane_post_tile_zc(
                                        engBox.v, curIl, Int32(ti), nTiles,
                                        Int32(tile.off), Int32(tile.len), tFull,
                                        pfEarlyPf, false, hasGpuTail, nP64, p64Stride, pfStep32,
                                        obp.baseAddress, nil
                                    )
                                }
                            }
                        } else {
                            q4h_m4_hybrid_ane_post_tile_zc(
                                engBox.v, curIl, Int32(ti), nTiles,
                                Int32(tile.off), Int32(tile.len), tFull,
                                pfEarlyPf, canFuseNextPerTile, hasGpuTail, 0, p64Stride, pfStep32,
                                nil, nil
                            )
                        }
                        semToSignal?.signal()
                        self.gpuPostGroup.leave()
                    }
                }
                if il % 4 == 2 {
                    // Release this streamed chunk immediately after its 3rd GDN layer completes on ANE!
                    activeStreamChunk = nil
                }
                if canFuseNextPerTile {
                    prevTileCommitted = curSems
                } else {
                    let tpo = CFAbsoluteTimeGetCurrent()
                    syncWaitGroup(gpuPostGroup)
                    msAnePostWall += (CFAbsoluteTimeGetCurrent() - tpo) * 1e3
                    prevTileCommitted = nil
                }
                if il % 4 == 2 && streamPreloadAhead && nextChunkTask == nil {
                    // Now that il's GPU MoE + NVMe prefetch of QSA layer (il+1) is 100% done,
                    // preload next streamed chunk during QSA trunk's ~105 ms pure NVMe-idle window!
                    let nextC = (il / 4) + 1
                    if nextC < 10 && (layers[nextC * 4] == nil || layers[nextC * 4]?.fnGdnP128 == nil) && isAneGdnLayer(nextC * 4) {
                        let noticeCb = self.onCacheRecompileNotice
                        nextChunkTask = Task.detached(priority: .userInitiated) {
                            try await Self.loadStreamPrefillChunk(aneDir: streamAneDir, chunkId: nextC, needT6: needStreamT6, pfStep: pfStep, onRecompileNotice: noticeCb)
                        }
                    }
                }
                il += 1
                if T >= 128 || il % 4 == 0 { onLayerProgress?(il, totalSessionAneCalls) }
            }
        }
        syncWaitGroup(gpuPostGroup)
        if useSeqPf, let runner = prefillShRunner {
            print(String(format: "[ANE_SH] cumulative p%d calls=%llu join=%.2f ms", runner.blockRows, runner.calls, runner.waitMs))
        }

        let wantAll = (allLogits && T > 1)
        var outIds = [Int32](repeating: 0, count: computeLogits ? (wantAll ? T : 1) : 1)
        let tH0 = CFAbsoluteTimeGetCurrent()
        // Verification only consumes the device argmax, including a final
        // one-row batch. Leave the CPU vocabulary scan to the prefill path.
        if computeLogits && !allLogits {
            var t5i = [Int32](repeating: 0, count: 5)
            var t5v = [Float](repeating: 0, count: 5)
            outIds.withUnsafeMutableBufferPointer { ob in
                t5i.withUnsafeMutableBufferPointer { ib in
                    t5v.withUnsafeMutableBufferPointer { vb in
                        q4h_m4_hybrid_trunk_finish(eng, Int32(T), true, true, saveForMtp, ob.baseAddress!, ib.baseAddress!, vb.baseAddress!)
                    }
                }
            }
            lastTop5 = (0..<5).map { (Int(t5i[$0]), t5v[$0], detokenize(t5i[$0])) }
        } else {
            outIds.withUnsafeMutableBufferPointer { ob in
                q4h_m4_hybrid_trunk_finish(eng, Int32(T), computeLogits, !wantAll, saveForMtp, computeLogits ? ob.baseAddress! : nil, nil, nil)
            }
        }
        if computeLogits { msAneHead += (CFAbsoluteTimeGetCurrent() - tH0) * 1e3 }
        // trunk_finish has joined the final shared expert, including on failure.
        try aneShExpRunner?.checkCompletion()
        return computeLogits ? outIds : []
    }

    // Single-Pass Hybrid Prefill: Interleaved K ANE INT8 (p64) + (40 - K) Metal 4 NAX + 2-Buf Async NVMe!
    func prefillTokens(
        _ ptoks: [Int32],
        enableMtp: Bool,
        shouldStop: (@Sendable () async -> Bool)? = nil,
        onProgress: (@Sendable (PrefillProgress) -> Void)? = nil
    ) async throws -> Int32 {
        chainedPendingPos = -1
        chainedPendingForTok = -1
        chainedPendingDrafts.removeAll(keepingCapacity: true)
        chainedPendingMargins.removeAll(keepingCapacity: true)
        useRetrievalDrafts = false
        let maxAvail = max(0, ctxLimit - pos - 32)
        guard maxAvail > 0 else { return -1 }
        let effToks = ptoks.count > maxAvail ? Array(ptoks.prefix(maxAvail)) : ptoks
        let N = effToks.count
        guard N > 0 else { return -1 }

        // Signal prefill start immediately so UI reflects work even during first-time p128 resource load.
        onProgress?(PrefillProgress(
            doneTokens: 0, totalTokens: N, tps: 0,
            chunkIndex: 1, totalChunks: 1, aneCalls: totalSessionAneCalls
        ))

        if N >= 64 {
            try loadP128Resources()
        }

        let tStart = CFAbsoluteTimeGetCurrent()
        // Honor any pending OS memory-pressure CRITICAL/WARNING signal BEFORE borrowing SLRU or faulting KV pages!
        _ = handlePendingMemoryPressure()
        // Dynamic KV <-> SLRU sharing: trim cold SLRU tail slots BEFORE faulting in KV pages past 16K.
        _ = q4h_m4_sync_kv_slru_budget(eng, Int32(pos + N))
        var useSeqPf = false
        let rawStepCap = Int(q4h_m4_hybrid_prefill_begin(eng, Int32(N), &useSeqPf))
        let pfSplit = ProcessInfo.processInfo.environment["Q4H_PF_SPLIT"] != nil   // wall split of the non-layer prefill work
        let tBegun = CFAbsoluteTimeGetCurrent()
        var msFwd = 0.0, msCommit = 0.0
        if useSeqPf {
            effToks.withUnsafeBufferPointer { q4h_m4_hybrid_plan_passage(eng, $0.baseAddress, Int32(N)) }
        }
        let maxPfStepArg: Int? = {
            let a = ProcessInfo.processInfo.arguments
            if let i = a.firstIndex(of: "-pf_max_step"), i + 1 < a.count { return Int(a[i + 1]) }
            return nil
        }()
        // Keep the final chunk large enough for the streamed 30-layer ANE
        // path. Align intermediate chunks to whole p128 tiles. Explicit
        // -pf_max_step preserves fixed-size chunking for A/B tests.
        let passes = (N + rawStepCap - 1) / rawStepCap
        let balanced = ((N + passes - 1) / passes + 127) & ~127
        let stepCap = maxPfStepArg.map { min(rawStepCap, max(1, $0)) }
            ?? (useSeqPf ? min(balanced, rawStepCap) : rawStepCap)
        let totalChunks = max(1, (N + stepCap - 1) / stepCap)
        let lastEmitLock = OSAllocatedUnfairLock(initialState: CFAbsoluteTime(0))
        defer {
            q4h_m4_hybrid_prefill_end(eng, Int32(N))
            useRetrievalDrafts = q4h_m4_hybrid_retrieval_drafts(eng)
        }

        var idx = 0
        var chunkIdx = 0
        var nextTok: Int32 = -1
        while idx < N {
            if let stop = shouldStop, await stop() { return -1 }
            chunkIdx += 1
            let curChunk = chunkIdx
            let step = min(stepCap, N - idx)
            let chunk = Array(effToks[idx..<(idx + step)])
            let startPos = pos
            let isLast = (idx + step == N)
            let chunkPf = useSeqPf && (step >= 192)
            let baseDone = idx
            if let onProgress {
                let now = CFAbsoluteTimeGetCurrent()
                let tpsNow = baseDone > 0 ? Double(baseDone) / max(now - tStart, 1e-6) : 0.0
                lastEmitLock.withLock { $0 = now }
                onProgress(PrefillProgress(
                    doneTokens: baseDone, totalTokens: N, tps: tpsNow,
                    chunkIndex: curChunk, totalChunks: totalChunks, aneCalls: totalSessionAneCalls
                ))
            }

            let tFwd0 = CFAbsoluteTimeGetCurrent()
            defer { if pfSplit && isLast { print(String(format: "[PF_SPLIT] begin=%.1f forward=%.1f commit=%.1f total=%.1f ms (forward includes the layers and the head)", (tBegun - tStart) * 1e3, msFwd, msCommit, (CFAbsoluteTimeGetCurrent() - tStart) * 1e3)) } }
            let preds = try await forwardTrunkHybrid(
                tokens: chunk,
                computeLogits: isLast,
                allLogits: false,
                saveForMtp: enableMtp,
                saveGdnRb: false,
                snapshotSeq: false,
                useSeqPf: chunkPf,
                shouldStop: shouldStop,
                onLayerProgress: onProgress.map { cb in
                    { @Sendable doneLayers, liveAneCalls in
                        let now = CFAbsoluteTimeGetCurrent()
                        let shouldEmit = lastEmitLock.withLock { last -> Bool in
                            if doneLayers < 40 && (now - last) < 0.15 { return false }
                            last = now
                            return true
                        }
                        guard shouldEmit else { return }
                        let dt = max(now - tStart, 1e-6)
                        let layerToks = max(doneLayers > 0 ? 1 : 0, (step * doneLayers) / 40)
                        let est = min(N, baseDone + layerToks)
                        cb(PrefillProgress(
                            doneTokens: est, totalTokens: N, tps: Double(est) / dt,
                            chunkIndex: curChunk, totalChunks: totalChunks, aneCalls: liveAneCalls
                        ))
                    }
                }
            )
            msFwd += (CFAbsoluteTimeGetCurrent() - tFwd0) * 1e3
            if isLast && preds.isEmpty { return -1 }
            if step <= 6 {
                commitGdnT6(nAcc: step - 1)
            }
            let tCm0 = CFAbsoluteTimeGetCurrent()
            q4h_m4_hybrid_commit_gpu_gdn(eng, Int32(step), true)
            msCommit += (CFAbsoluteTimeGetCurrent() - tCm0) * 1e3
            if let p = preds.first { nextTok = p }

            if enableMtp {
                let tm0 = CFAbsoluteTimeGetCurrent()
                chunk.withUnsafeBufferPointer { tp in
                    q4h_m4_hybrid_mtp_catchup(eng, tp.baseAddress!, Int32(step), Int32(startPos), true, true)
                }
                q4h_m4_hybrid_set_pending_h_prefill(eng, Int32(step))
                let dtm = (CFAbsoluteTimeGetCurrent() - tm0) * 1e3
                msMtpCatchup += dtm
                msMtpTotal += dtm
            }
            pos += step
            idx += step
            if let onProgress {
                let now = CFAbsoluteTimeGetCurrent()
                let dt = max(now - tStart, 1e-6)
                lastEmitLock.withLock { $0 = now }
                onProgress(PrefillProgress(
                    doneTokens: idx, totalTokens: N, tps: Double(idx) / dt,
                    chunkIndex: curChunk, totalChunks: totalChunks, aneCalls: totalSessionAneCalls
                ))
            }
        }
        return nextTok
    }

    //   1. Draft up to five tokens (eleven with split verification) on GPU blk.40.
    //   2. Verify [lastTok, d0..d{k-1}] on Interleaved K ANE INT8 Mode-2 + (40 - K) Metal 4 NAX!
    //   3. Zero-rollback exact GDN commit for BOTH ANE GDN layers AND GPU GDN + GPU PLE!
    //   4. 1-CB GPU blk.40 KV catchup!
    private static let draftLog = ProcessInfo.processInfo.environment["Q4H_DRAFT_LOG"] != nil
    private static let cycleLog = ProcessInfo.processInfo.environment["Q4H_CYCLE_LOG"] != nil   // position, verified rows and accepted drafts per cycle
    private static let copyDrafts = q4h_m4_copy_enabled()
    private var chainedPendingForTok: Int32 = -1
    private var chainedPendingPos: Int = -1
    private var chainedPendingDrafts: [Int32] = []
    private var chainedPendingMargins: [Float] = []
    private static let isResidentM6: Bool = {
        let hw = HardwareProfile.current()
        return hw.family == .m6 && hw.ramBudget.supportsHardwiredResident
    }()
    private static let isResidentM1: Bool = {
        let hw = HardwareProfile.current()
        return hw.family == .m1 && hw.ramBudget.supportsHardwiredResident
    }()
    private static let isResidentUltraNAX: Bool = {
        let hw = HardwareProfile.current()
        guard hw.hasMetalNax && hw.ramBudget.supportsHardwiredResident else { return false }
        let gpuName = MTLCreateSystemDefaultDevice()?.name ?? ""
        return gpuName.localizedCaseInsensitiveContains("Ultra")
    }()
    private static let cachedMinMargin: Float = {
        let args = ProcessInfo.processInfo.arguments
        if let i = args.firstIndex(of: "-mtp_margin"),
           i + 1 < args.count,
           let v = Float(args[i + 1]) { return v }
        if isResidentM6 { return 1.4 } // M6 resident: -3% ms/token against 0.6 / 1.4 (m6_opt/draft_policy.py)
        if isResidentUltraNAX { return 1.4 } // M5 Ultra resident: won 5/5 prompts (+1.3..1.9% c11/prose/story, +0.6% tetris, #24)
        if isResidentM1 { return 1.2 } // M1 Max resident: steep +3.3 ms/row MoE verify favors tighter stop on c11/prose
        return 0.6 // Lossless confidence-gated MTP early exit (beats llama.cpp Phase 16 C11 52.36 tok/s!)
    }()
    private static let cachedHiMargin: Float = {
        let args = ProcessInfo.processInfo.arguments
        let lo = cachedMinMargin
        if let i = args.firstIndex(of: "-mtp_margin_hi"),
           i + 1 < args.count,
           let v = Float(args[i + 1]) { return v }
        if isResidentM6 { return max(lo, 3.0) }
        if isResidentUltraNAX { return max(lo, 2.8) }
        if isResidentM1 { return max(lo, 2.8) }
        return max(lo, 1.4) // Escalated confidence gate for d3/d4: keeps 5.06 t/c on Tetris while boosting C11 (54.1 t/s) & Prose (42.6 t/s)!
    }()
    func printCopyStats() { q4h_m4_copy_print_stats(eng) }
    func decodeCycleMtp5(lastTok: Int32, remaining: Int, maxDrafts: Int = 5) async throws -> [Int32] {
        guard pos < ctxLimit, remaining > 0 else { return [] }
        // Verification always contributes one target token. Keep both the
        // draft work and the committed prefix within the remaining budget.
        // Pure-GPU 40L sessions (aneLayerMask == 0) verify up to T=12 natively without ANE splitting.
        let gpuNativeWide = (aneLayerMask == 0 && maxDrafts >= 6 && maxDrafts <= MTPDraftBudget.splitMax)
        let split = !gpuNativeWide && MTPDraftBudget.splitModes.contains(maxDrafts)
        if split && (gdnLayerIndices != [0] || !q4h_m4_hybrid_split_verify(eng, Int32(maxDrafts + 1))) {
            throw NSError(domain: "Qwen4Hybrid", code: 16, userInfo: [NSLocalizedDescriptionKey:
                "Split verification requires ANE mask 0x1, GPU shared experts, NAX and enough routed expert slots."])
        }
        let budget = MTPDraftBudget(remaining: remaining, context: ctxLimit - pos, maxDrafts: maxDrafts, splitANE: split, gpuMaxDrafts: gpuNativeWide ? MTPDraftBudget.splitMax : 5)
        let capDrafts = budget.limit

        let pos0 = pos
        let minMargin = Self.cachedMinMargin
        let hiMargin = Self.cachedHiMargin

        let tm0 = CFAbsoluteTimeGetCurrent()
        var verifyBatch = [lastTok]
        verifyBatch.reserveCapacity(capDrafts + 1)
        var ranDraft = false
        var finishStep: Int?
        var copied = 0
        var prevMargin = Float.infinity
        var batchedDone = false
        var logMargins: [Float] = []   // Q4H_DRAFT_LOG: margins of every draft and the accepted count, for tuning the stop rule
        // Q4H_CONTEXT_COPY: take the drafts from an earlier occurrence of the same text, if there is one.
        let copyOn = Self.copyDrafts && aneLayerMask == 0 && lookupMin == 0
        var usedCopy = false, copyWasShort = false, kvHasPos0 = false
        if copyOn && capDrafts >= 2 {
            let haveChained = chainedPendingPos == pos0 && chainedPendingForTok == lastTok
            var copied = [Int32](repeating: 0, count: 7)
            let cap = min(copied.count, remaining - 1, ctxLimit - pos - 1)
            let got = Int(q4h_m4_copy_propose(eng, lastTok, haveChained ? (chainedPendingDrafts.first ?? -1) : -1,
                                              Int32(cap), Int32(pos0), &copied, &copyWasShort))
            if got >= 2 {
                usedCopy = true
                batchedDone = true
                kvHasPos0 = haveChained
                chainedPendingPos = -1
                chainedPendingForTok = -1
                chainedPendingDrafts.removeAll(keepingCapacity: true)
                chainedPendingMargins.removeAll(keepingCapacity: true)
                verifyBatch += copied[0..<got]
            }
        }
        if !usedCopy && aneLayerMask == 0 && lookupMin == 0 && capDrafts >= 2 &&
           chainedPendingPos == pos0 && chainedPendingForTok == lastTok {
            // Consume drafts already computed on GPU at the end of the previous cycle's chained step!
            let got = min(chainedPendingDrafts.count, capDrafts)
            batchedDone = true
            for k in 0..<got {
                let mThresh = (k >= 3) ? hiMargin : minMargin
                if mThresh > 0.0 && prevMargin < mThresh {
                    guard allowFinish, budget.canFinish(step: k, drafted: mtpDraftedTotal,
                                                        accepted: mtpAcceptedTotal) else { break }
                    finishStep = k
                }
                ranDraft = true
                let dk = chainedPendingDrafts[k]
                if q4h_is_eog(eng, dk) { break }
                verifyBatch.append(dk)
                prevMargin = chainedPendingMargins[k]
                if Self.draftLog { logMargins.append(prevMargin) }
            }
            chainedPendingPos = -1
            chainedPendingForTok = -1
            chainedPendingDrafts.removeAll(keepingCapacity: true)
            chainedPendingMargins.removeAll(keepingCapacity: true)
        } else if !usedCopy && aneLayerMask == 0 && lookupMin == 0 && capDrafts >= 2 {
            chainedPendingPos = -1
            var bDrafts = [Int32](repeating: 0, count: capDrafts)
            var bMargins = [Float](repeating: 0, count: capDrafts)
            let got = Int(q4h_m4_hybrid_mtp_draft_batch(eng, lastTok, Int32(pos0), Int32(capDrafts),
                                                       allowFinish ? 0 : minMargin, allowFinish ? 0 : hiMargin,
                                                       &bDrafts, &bMargins))
            if got > 0 {
                batchedDone = true
                for k in 0..<got {
                    let mThresh = (k >= 3) ? hiMargin : minMargin
                    if mThresh > 0.0 && prevMargin < mThresh {
                        guard allowFinish, budget.canFinish(step: k, drafted: mtpDraftedTotal,
                                                            accepted: mtpAcceptedTotal) else { break }
                        finishStep = k
                    }
                    ranDraft = true
                    let dk = bDrafts[k]
                    if q4h_is_eog(eng, dk) { break }
                    verifyBatch.append(dk)
                    prevMargin = bMargins[k]
                    if Self.draftLog { logMargins.append(prevMargin) }
                }
            }
        }
        if !batchedDone {
        for k in 0..<capDrafts {
            // For repeated text, complete the proposal from an earlier
            // matching span. Every token still goes through the verifier.
            if lookupMin > 0 {
                let count = capDrafts - k
                var candidates = [Int32](repeating: 0, count: count)
                let found = verifyBatch.withUnsafeBufferPointer { input in
                    q4h_lookup_continuation(eng, input.baseAddress!, Int32(input.count),
                                            lookupMin, &candidates, Int32(count), lookupConsensus)
                }
                if found {
                    for tok in candidates {
                        if q4h_is_eog(eng, tok) { break }
                        verifyBatch.append(tok)
                        copied += 1
                    }
                    break
                }
            }
            let mThresh = (k >= 3) ? hiMargin : minMargin
            if mThresh > 0.0 && prevMargin < mThresh {
                guard allowFinish, budget.canFinish(step: k, drafted: mtpDraftedTotal,
                                                    accepted: mtpAcceptedTotal) else { break }
                finishStep = k
            }
            var mk: Float = 0.0
            let dk = q4h_m4_hybrid_mtp_draft_t1(eng, verifyBatch[k],
                                                 Int32(pos0 + k), k == 0 ? 0 : 2, 0, &mk)
            ranDraft = true
            // Let the target predict the terminator. No subsequent tokens
            // should enter the history if that prediction agrees.
            if q4h_is_eog(eng, dk) { break }
            verifyBatch.append(dk)
            prevMargin = mk
        }
        }
        msMtpTotal += (CFAbsoluteTimeGetCurrent() - tm0) * 1e3
        let nDrafts = verifyBatch.count - 1
        if !usedCopy { kvHasPos0 = ranDraft }

        if usedCopy && !allowFinish && !Self.draftLog {
            var nAccOut: Int32 = 0
            var tgtOut = [Int32](repeating: 0, count: verifyBatch.count)
            let tc0 = CFAbsoluteTimeGetCurrent()
            if q4h_m4_hybrid_decode_step_copied(eng, verifyBatch, Int32(verifyBatch.count), Int32(pos0),
                                                Int32(remaining), kvHasPos0, &nAccOut, &tgtOut) >= 0 {
                let nAcc = Int(nAccOut)
                for j in 0..<nAcc { mtpPosAcc[j] += 1 }
                mtpCycles += 1
                mtpDraftedTotal += nDrafts
                mtpAcceptedTotal += nAcc
                pos = pos0 + nAcc + 1
                msGpuLayersWall += (CFAbsoluteTimeGetCurrent() - tc0) * 1e3
                q4h_m4_copy_outcome(eng, true, copyWasShort, Int32(nDrafts), nAccOut)
                if Self.cycleLog { print("CYCLE \(pos0) \(verifyBatch.count) \(nAcc) copied") }
                return Array(verifyBatch[1..<(nAcc + 1)]) + [tgtOut[nAcc]]
            }
        }

        // GPU-chained Verify -> Accept/Reject -> Rollback || Catchup -> Next Cycle's Draft (zero Handoff #1 CPU sync!)
        if aneLayerMask == 0 && lookupMin == 0 && !allowFinish && ranDraft && !Self.draftLog && maxDrafts >= 2 {
            let nextDraftCap = min(maxDrafts, 8)
            var nAccOut: Int32 = 0
            var tgtOut = [Int32](repeating: 0, count: verifyBatch.count)
            var nextDrafts = [Int32](repeating: 0, count: nextDraftCap)
            var nextMargins = [Float](repeating: 0, count: nextDraftCap)
            let tc0 = CFAbsoluteTimeGetCurrent()
            let gotNext = Int(verifyBatch.withUnsafeBufferPointer { vp in
                q4h_m4_hybrid_decode_step_chained(
                    eng, vp.baseAddress!, Int32(verifyBatch.count), Int32(pos0),
                    Int32(remaining),
                    Int32(nextDraftCap), minMargin, hiMargin,
                    &nAccOut, &tgtOut, &nextDrafts, &nextMargins
                )
            })
            if gotNext >= 0 {
                let nAcc = Int(nAccOut)
                for j in 0..<nAcc { mtpPosAcc[j] += 1 }
                mtpCycles += 1
                mtpDraftedTotal += nDrafts
                mtpAcceptedTotal += nAcc
                let nKeep = nAcc + 1
                pos = pos0 + nKeep
                msGpuLayersWall += (CFAbsoluteTimeGetCurrent() - tc0) * 1e3
                if copyOn { q4h_m4_copy_outcome(eng, false, false, 0, 0) }
                if Self.cycleLog { print("CYCLE \(pos0) \(verifyBatch.count) \(nAcc) chained") }

                let bonusTok = tgtOut[nAcc]
                if gotNext > 0 {
                    chainedPendingForTok = bonusTok
                    chainedPendingPos = pos
                    chainedPendingDrafts = Array(nextDrafts[0..<gotNext])
                    chainedPendingMargins = Array(nextMargins[0..<gotNext])
                }
                var emitted: [Int32] = []
                emitted.reserveCapacity(nKeep)
                for j in 0..<nAcc { emitted.append(verifyBatch[j + 1]) }
                emitted.append(bonusTok)
                return emitted
            }
        }

        let tgtPreds = try await forwardTrunkHybrid(
            tokens: verifyBatch,
            computeLogits: true,
            allLogits: true,
            saveForMtp: true,
            saveGdnRb: true,
            snapshotSeq: true,
            useSeqPf: false
        )

        var nAcc = 0
        while nAcc < nDrafts && verifyBatch[nAcc + 1] == tgtPreds[nAcc] {
            mtpPosAcc[nAcc] += 1
            nAcc += 1
        }
        if Self.draftLog { print("DLOG \(nAcc) " + logMargins.map { String(format: "%.3f", $0) }.joined(separator: " ")) }
        if Self.cycleLog { print("CYCLE \(pos0) \(verifyBatch.count) \(nAcc) \(usedCopy ? "copied-unchained" : "unchained")") }
        if copyOn { q4h_m4_copy_outcome(eng, usedCopy, copyWasShort, usedCopy ? Int32(nDrafts) : 0, usedCopy ? Int32(nAcc) : 0) }
        mtpCycles += 1
        mtpDraftedTotal += nDrafts
        mtpAcceptedTotal += nAcc
        if let finishStep {
            finishTried += 1
            if nAcc > finishStep { finishAccepted += 1 }
        }
        lookupDrafted += copied
        lookupAccepted += max(0, nAcc - (nDrafts - copied))

        let nKeep = nAcc + 1
        if verifyBatch.count <= 6 || gdnLayerIndices.isEmpty {
            commitGdnT6(nAcc: nAcc)
        } else {
            let layer = layers[0]!
            switch SplitGdnCommit(rows: verifyBatch.count, keep: nKeep) {
            case .full:
                break
            case .firstBlock:
                layer.stateCur ^= 1
            case .tailPrefix(let count):
                layer.stateCur ^= 1
                commitGdnT6(nAcc: count - 1)
            case .firstPrefix(let count):
                splitCheckpoint!.exchange(layer, index: layer.stateCur)
                commitGdnT6(nAcc: count - 1)
            }
        }
        let trb0 = CFAbsoluteTimeGetCurrent()
        q4h_m4_hybrid_commit_gpu_gdn(eng, Int32(nKeep), nAcc == nDrafts)
        if nKeep < verifyBatch.count {
            q4h_commit_prefix_seq(eng, Int32(nKeep))
        }
        msRollback += (CFAbsoluteTimeGetCurrent() - trb0) * 1e3
        pos = pos0 + nKeep

        // A history-only proposal and a one-token tail both skip the
        // first draft model call, so KV needs the pending input as well.
        let includeLast = !kvHasPos0
        if includeLast || nAcc > 0 {
            let tcu0 = CFAbsoluteTimeGetCurrent()
            let skip = includeLast ? 0 : 1
            verifyBatch.withUnsafeBufferPointer { tp in
                q4h_m4_hybrid_mtp_catchup(eng, tp.baseAddress! + skip, Int32(nKeep - skip),
                                         Int32(pos0 + skip), includeLast, false)
            }
            let dcu = (CFAbsoluteTimeGetCurrent() - tcu0) * 1e3
            msMtpCatchup += dcu
            msMtpTotal += dcu
        }
        q4h_set_pending_h_from_trunk(eng, Int32(nAcc))

        var emitted: [Int32] = []
        emitted.reserveCapacity(nKeep)
        for j in 0..<nAcc { emitted.append(verifyBatch[j + 1]) }
        emitted.append(tgtPreds[nAcc])
        return emitted
    }

    func forwardBatch(tokens: [Int32], computeLogits: Bool) async throws -> Int32 {
        let r = try await forwardTrunkHybrid(
            tokens: tokens,
            computeLogits: computeLogits,
            allLogits: false,
            saveForMtp: false,
            saveGdnRb: false,
            snapshotSeq: false,
            useSeqPf: false
        )
        if tokens.count <= 6 { commitGdnT6(nAcc: tokens.count - 1) }
        q4h_m4_hybrid_commit_gpu_gdn(eng, Int32(tokens.count), true)
        pos += tokens.count
        return r.first ?? -1
    }

    private func getOrLoadVisionEncoder() throws -> Qwen4VisionEncoder {
        if let existing = visionEncoder { return existing }
        let enc = try Qwen4VisionEncoder(visionDir: ModelWeightsManager.activeVisionDir(), device: mtlDev)
        visionEncoder = enc
        return enc
    }

    /// Encodes attached images on CoreAI ANE, injects `<|vision_start|><|image_pad|>...<|vision_end|>`
    /// tokens into the prompt stream, and registers each vision embedding span on `eng`.
    func encodeAndTokenizeMultimodal(
        promptText: String,
        images: [Data],
        maxTokensPerImage: Int = 256,
        onVisionStatus: (@Sendable (String) -> Void)? = nil
    ) async throws -> (tokens: [Int32], totalVisionMs: Double, totalVisionTokens: Int) {
        guard !images.isEmpty else {
            return (tokenize(promptText), 0.0, 0)
        }
        let encoder = try getOrLoadVisionEncoder()
        var encoded: [Qwen4EncodedImage] = []
        encoded.reserveCapacity(images.count)
        var totalMs = 0.0
        var totalVisToks = 0
        for (idx, data) in images.enumerated() {
            let prefix = images.count > 1 ? "Image \(idx + 1)/\(images.count): " : ""
            let res = try await encoder.encodeImageData(data, maxTokens: maxTokensPerImage) { msg in
                onVisionStatus?(prefix + msg)
            }
            encoded.append(res)
            totalMs += res.encodeMs
            totalVisToks += res.tokenCount
            let visChunks = UInt64(Qwen4VisionEncoder.chunkFileNames.count)
            aneCallsTotal += visChunks
            aneCallsSession += visChunks
            aneActiveMsTotal += res.encodeMs
            _ = totalSessionAneCalls
            print(String(format: "[vision] image %d/%d: %dx%d -> grid %dx%d (%d tok, bucket n%d) in %.1f ms",
                         idx + 1, images.count, res.resizedWidth, res.resizedHeight,
                         res.gridH, res.gridW, res.tokenCount, res.bucketPatches, res.encodeMs))
        }

        // Split promptText around `<|vision_start|><|image_pad|><|vision_end|>` placeholders if present,
        // otherwise inject all images right after the last `<|im_start|>user\n` marker.
        var segments: [String] = []
        let placeholder = Self.imagePlaceholder
        if promptText.contains(placeholder) {
            var remaining = promptText[...]
            for _ in 0..<encoded.count {
                if let range = remaining.range(of: placeholder) {
                    segments.append(String(remaining[..<range.lowerBound]))
                    remaining = remaining[range.upperBound...]
                } else {
                    break
                }
            }
            segments.append(String(remaining))
        } else if let userRange = promptText.range(of: "<|im_start|>user\n", options: .backwards) {
            segments.append(String(promptText[..<userRange.upperBound]))
            for _ in 1..<encoded.count { segments.append("") }
            segments.append(String(promptText[userRange.upperBound...]))
        } else {
            segments.append("")
            for _ in 1..<encoded.count { segments.append("") }
            segments.append(promptText)
        }

        var tokens: [Int32] = []
        tokens.reserveCapacity(promptText.utf8.count / 3 + totalVisToks + encoded.count * 2 + 16)
        for i in 0..<segments.count {
            if !segments[i].isEmpty {
                tokens.append(contentsOf: tokenize(segments[i]))
            }
            if i < encoded.count {
                let img = encoded[i]
                tokens.append(Qwen4VisionEncoder.visionStartTokenId)
                let spanStart = pos + tokens.count
                tokens.append(contentsOf: repeatElement(Qwen4VisionEncoder.imagePadTokenId, count: img.tokenCount))
                tokens.append(Qwen4VisionEncoder.visionEndTokenId)
                img.embeddings.withUnsafeBufferPointer { ptr in
                    q4h_m4_add_vision_span(
                        eng,
                        Int32(spanStart),
                        Int32(img.tokenCount),
                        Int32(img.gridH),
                        Int32(img.gridW),
                        ptr.baseAddress
                    )
                }
            }
        }
        return (tokens, totalMs, totalVisToks)
    }

    func generateTurn(
        promptText: String,
        images: [Data] = [],
        maxNewTokens: Int,
        enableMtp: Bool = true,
        shouldStop: @escaping @Sendable () async -> Bool,
        onVisionStatus: (@Sendable (String) -> Void)? = nil,
        onPrefillProgress: (@Sendable (PrefillProgress) -> Void)? = nil,
        onPrefillDone: @escaping @Sendable (Double, Double, Int, UInt64) -> Void,
        onToken: @escaping @Sendable (String, Double, Double, Double, UInt64, Double) -> Void
    ) async throws -> String {
        let res = try await generateTurnWithResult(
            promptText: promptText,
            images: images,
            maxNewTokens: maxNewTokens,
            enableMtp: enableMtp,
            stopOnSubstrings: [],
            shouldStop: shouldStop,
            onVisionStatus: onVisionStatus,
            onPrefillProgress: onPrefillProgress,
            onPrefillDone: onPrefillDone,
            onToken: onToken
        )
        return res.summary
    }

    func generateTurnWithResult(
        promptText: String,
        images: [Data] = [],
        maxNewTokens: Int,
        enableMtp: Bool = true,
        stopOnSubstrings: [String] = [],
        shouldStop: @escaping @Sendable () async -> Bool,
        onVisionStatus: (@Sendable (String) -> Void)? = nil,
        onPrefillProgress: (@Sendable (PrefillProgress) -> Void)? = nil,
        onPrefillDone: @escaping @Sendable (Double, Double, Int, UInt64) -> Void,
        onToken: @escaping @Sendable (String, Double, Double, Double, UInt64, Double) -> Void
    ) async throws -> (text: String, summary: String, hitEog: Bool, stoppedByTag: Bool, loopStoppedPeriod: Int) {
        await acquireTurnGate()
        defer { releaseTurnGate() }
        let maxAvail = max(0, ctxLimit - pos - 32)
        if maxAvail <= 0 {
            return ("", String(format: "Context limit (%d tok) reached — tap Reset to start a new turn.", ctxLimit), false, false, 0)
        }
        let rawToks: [Int32]
        if images.isEmpty {
            rawToks = tokenize(promptText)
        } else {
            let mm = try await encodeAndTokenizeMultimodal(
                promptText: promptText,
                images: images,
                onVisionStatus: onVisionStatus
            )
            rawToks = mm.tokens
        }
        if !images.isEmpty && rawToks.count > maxAvail {
            return ("", String(format: "Image + prompt (%d tok) exceeds remaining context (%d tok) — tap Reset to free context.", rawToks.count, maxAvail), false, false, 0)
        }
        let ptoks = rawToks.count > maxAvail ? Array(rawToks.prefix(maxAvail)) : rawToks
        let nPtoks = ptoks.count
        guard nPtoks > 0 else { return ("", "Empty prompt", false, false, 0) }
        defer { endDecode() }

        let aneCallsBeforePrefill = getAneTelemetry().sessionCalls
        let tPre0 = CFAbsoluteTimeGetCurrent()
        var nextTok = try await prefillTokens(
            ptoks,
            enableMtp: enableMtp,
            shouldStop: shouldStop,
            onProgress: onPrefillProgress
        )
        if nextTok < 0 { return ("", "Stopped", false, false, 0) }
        let preMs = (CFAbsoluteTimeGetCurrent() - tPre0) * 1e3
        let preTps = Double(nPtoks) / max(preMs / 1000.0, 1e-6)
        let preAneCalls = getAneTelemetry().sessionCalls - aneCallsBeforePrefill
        onPrefillDone(preTps, preMs, nPtoks, getAneTelemetry().sessionCalls)

        resetTimersAndStats()
        let tDec0 = CFAbsoluteTimeGetCurrent()
        defer { lastDecodeEndedAt = CFAbsoluteTimeGetCurrent() }
        var adaptiveTurn = beginAdaptiveShExpTurn(prefillSec: preMs / 1000.0, now: tDec0)
        var genCount = 0
        var fullText = ""
        var stoppedByTag = false
        var loopStoppedPeriod = 0
        var generatedIds: [Int32] = []
        generatedIds.reserveCapacity(min(maxNewTokens, 4096))
        var utf8Pending: [UInt8] = []

        func decodeUtf8Chunk(_ newBytes: [UInt8], flush: Bool = false) -> String {
            utf8Pending.append(contentsOf: newBytes)
            guard !utf8Pending.isEmpty else { return "" }
            if flush {
                let s = String(decoding: utf8Pending, as: UTF8.self)
                utf8Pending.removeAll()
                return s
            }
            let n = utf8Pending.count
            var safeLen = n
            var back = 1
            while back <= min(3, n) {
                let b = utf8Pending[n - back]
                if (b & 0x80) == 0 {
                    break
                } else if (b & 0xC0) == 0xC0 {
                    let expectedLen: Int
                    if (b & 0xE0) == 0xC0 { expectedLen = 2 }
                    else if (b & 0xF0) == 0xE0 { expectedLen = 3 }
                    else if (b & 0xF8) == 0xF0 { expectedLen = 4 }
                    else { expectedLen = 1 }
                    if back < expectedLen {
                        safeLen = n - back
                    }
                    break
                }
                back += 1
            }
            guard safeLen > 0 else { return "" }
            let s = String(decoding: utf8Pending[0..<safeLen], as: UTF8.self)
            utf8Pending.removeFirst(safeLen)
            return s
        }

        if !q4h_is_eog(eng, nextTok) {
            genCount = 1
            generatedIds.append(nextTok)
            let p0 = decodeUtf8Chunk(detokenizeBytes(nextTok))
            if !p0.isEmpty {
                fullText += p0
                onToken(p0, 0.0, 0.0, 1.0, totalSessionAneCalls, 0.0)
            }
        }
        var hitEog = q4h_is_eog(eng, nextTok)
        var decodeLoopIdx = 0
        let thStart = hybridThermalStrPublic()
        let compStart = hybridCompressedMemMBPublic()
        let sigStart = HybridMemoryPressureMonitor.shared.signalCounts()
        var turnTrimCount = 0
        var turnTrimMB = 0.0
        var turnMaxPLvl = 0
        var minAvailMB = hybridAvailMemMBPublic()
        // Honor any OS CRITICAL/WARNING signal that arrived during prefill right away before decode starts.
        let postPfPress = handlePendingMemoryPressure()
        if postPfPress.level > turnMaxPLvl { turnMaxPLvl = postPfPress.level }
        if postPfPress.trimmedMB > 0 { turnTrimCount += 1; turnTrimMB += postPfPress.trimmedMB }
        if HybridMemoryPressureMonitor.shared.hasBeenCalm(forSec: 60.0) {
            q4h_m4_maybe_relax_slru_cap(eng)
        }
        while genCount < maxNewTokens && !hitEog && !stoppedByTag && loopStoppedPeriod == 0 && pos < ctxLimit {
            if await shouldStop() { break }
            // Zero-overhead reactive memory-pressure defense: soft-caps active_slots after a
            // pressure trim to prevent trim->refill sawtooth loops. WARNING stays gentle;
            // CRITICAL (2) and escalated CRITICAL (3) obey iOS vm-pageshortage directly!
            let press = handlePendingMemoryPressure(allowAutoPoll: false)
            if press.level > turnMaxPLvl { turnMaxPLvl = press.level }
            if press.trimmedMB > 0 { turnTrimCount += 1; turnTrimMB += press.trimmedMB }
            if press.level == 0 && (decodeLoopIdx & 7) == 7 {
                _ = q4h_m4_sync_kv_slru_budget(eng, Int32(pos))
                let avNow = hybridAvailMemMBPublic()
                if avNow < minAvailMB { minAvailMB = avNow }
                if (decodeLoopIdx & 63) == 63 && HybridMemoryPressureMonitor.shared.hasBeenCalm(forSec: 60.0) {
                    q4h_m4_maybe_relax_slru_cap(eng)
                }
                if avNow < 700.0 && HybridMemoryPressureMonitor.shared.canAutoTrim(minCooldownSec: 10.0) {
                    let rec = trimColdSlru(targetAvailMB: 1400.0, minKeepFrac: 0.65, pressureLevel: 1)
                    if rec > 0 { turnTrimCount += 1; turnTrimMB += rec }
                }
            }
            decodeLoopIdx += 1
            let newToks: [Int32]
            if enableMtp {
                newToks = try await decodeCycleMtp5(lastTok: nextTok, remaining: maxNewTokens - genCount, maxDrafts: HardwareProfile.current().defaultMtpDrafts)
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
                let s = decodeUtf8Chunk(detokenizeBytes(tok))
                piece += s
                fullText += s
                genCount += 1
                generatedIds.append(tok)
                nextTok = tok
                if !stopOnSubstrings.isEmpty {
                    let tail = fullText.suffix(64)
                    if stopOnSubstrings.contains(where: { tail.contains($0) }) {
                        stoppedByTag = true
                        break
                    }
                }
                if genCount >= maxNewTokens { break }
            }
            if !hitEog && !stoppedByTag && generatedIds.count >= 32 {
                // Stop repeating paragraph loops (period 32..256 repeated 3x),
                // medium line loops (period 12..31 repeated 6x — avoids false positives on 4x4 matrices/tables/CSS),
                // or short token-pattern loops (period 4..11 repeated 8x).
                let longPer = Self.detectLoopPeriod(generatedIds, reps: 3, span: 1024, minPeriod: 32, maxPeriod: 256)
                if longPer > 0 {
                    loopStoppedPeriod = longPer
                } else {
                    let medPer = Self.detectLoopPeriod(generatedIds, reps: 6, span: 512, minPeriod: 12, maxPeriod: 31)
                    if medPer > 0 {
                        loopStoppedPeriod = medPer
                    } else {
                        let shortPer = Self.detectLoopPeriod(generatedIds, reps: 8, span: 256, minPeriod: 4, maxPeriod: 11)
                        if shortPer > 0 {
                            loopStoppedPeriod = shortPer
                        }
                    }
                }
            }
            if !piece.isEmpty {
                let now = CFAbsoluteTimeGetCurrent()
                let elSec = max(now - tDec0, 1e-6)
                stepAdaptiveShExpTurn(&adaptiveTurn, now: now)
                _ = totalSessionAneCalls
                let st = getStats()
                let hitPct = (st.slru_hits + st.slru_misses > 0)
                    ? 100.0 * Double(st.slru_hits) / Double(st.slru_hits + st.slru_misses) : 0.0
                let tokPerCyc = mtpCycles > 0 ? Double(mtpAcceptedTotal + mtpCycles) / Double(mtpCycles) : 1.0
                let tel = getAneTelemetry()
                let aneMsPerCyc = mtpCycles > 0 ? tel.ms / Double(mtpCycles) : tel.ms
                onToken(piece, Double(max(0, genCount - 1)) / elSec, hitPct, tokPerCyc, tel.sessionCalls, aneMsPerCyc)
            }
        }
        let tailFlush = decodeUtf8Chunk([], flush: true)
        _ = totalSessionAneCalls
        if !tailFlush.isEmpty {
            fullText += tailFlush
            onToken(tailFlush, 0.0, 0.0, 1.0, totalSessionAneCalls, 0.0)
        }
        let decSec = max(CFAbsoluteTimeGetCurrent() - tDec0, 1e-6)
        let nDec = max(0, genCount - 1)
        let st = getStats()
        let hitPct = (st.slru_hits + st.slru_misses > 0)
            ? 100.0 * Double(st.slru_hits) / Double(st.slru_hits + st.slru_misses) : 0.0
        let tokPerCyc = mtpCycles > 0 ? Double(mtpAcceptedTotal + mtpCycles) / Double(mtpCycles) : 1.0
        let tel = getAneTelemetry()
        let aneMsPerCyc = mtpCycles > 0 ? tel.ms / Double(mtpCycles) : tel.ms
        let shTag = aneShExpRunner != nil ? "+40L ShExp" : ""
        let truncNote = rawToks.count > nPtoks ? " (capped at \(ctxLimit))" : ""
        let ctxCapStr = ctxLimit >= 1024 ? "\(ctxLimit / 1024)K" : "\(ctxLimit)"
        let summary = String(format: "Ctx %d/%@ | Prefill %d tok%@ @ %.1f t/s | Decode %d tok @ %.2f t/s (MTP5 %.2f t/c) | ANE(%@ %dL%@) %llu calls (%.1f ms/c) | SLRU=%.0f%% | RAM=%.2f GB",
                      pos, ctxCapStr, nPtoks, truncNote, preTps, nDec, Double(nDec) / max(decSec, 1e-6), tokPerCyc,
                      aneDeviceArch, aneLayerCount, shTag, preAneCalls + tel.calls, aneMsPerCyc, hitPct, hybridPhysFootprintMBPublic() / 1000.0)
        let endAvailMB = hybridAvailMemMBPublic()
        if endAvailMB < minAvailMB { minAvailMB = endAvailMB }
        let thEnd = hybridThermalStrPublic()
        let compEnd = hybridCompressedMemMBPublic()
        let compDeltaMB = (compStart.lifetimeMB >= 0 && compEnd.lifetimeMB >= 0) ? max(0.0, compEnd.lifetimeMB - compStart.lifetimeMB) : 0.0
        let sigEnd = HybridMemoryPressureMonitor.shared.signalCounts()
        let dWarn = max(0, sigEnd.warn - sigStart.warn)
        let dCrit = max(0, sigEnd.crit - sigStart.crit)
        let wiredPct = q4h_m4_system_wired_frac() * 100.0
        var sFilled: Int32 = 0, sActive: Int32 = 0, sTotal: Int32 = 0
        q4h_m4_slru_fill_info(eng, &sFilled, &sActive, &sTotal)
        let cycMs = mtpCycles > 0 ? (decSec * 1000.0) / Double(mtpCycles) : 0.0
        lastTurnDiagLine = String(
            format: "cyc=%.1fms th=%@->%@ pSig=%dw/%dc pAct=%d trims=%d(%.0fMB) avail=%.0f/%.0fMB comp=%.0f(+%.0f)MB wired=%.0f%% slru=%d/%d/%d",
            cycMs, thStart, thEnd, dWarn, dCrit, turnMaxPLvl,
            turnTrimCount, turnTrimMB, minAvailMB, endAvailMB, compEnd.nowMB, compDeltaMB, wiredPct,
            sFilled, sActive, sTotal
        )
        return (fullText, summary, hitEog, stoppedByTag, loopStoppedPeriod)
    }

    struct ServerContextLengthExceededError: Error, Sendable {
        let promptTokens: Int
        let contextLimit: Int
    }

    struct DecodeCycleProfile: Sendable {
        let cycles: Int
        let recentTps: Double
        let recentTokPerCyc: Double
        let cycleMs: Double
        let trunkGpuMs: Double
        let moeGpuMs: Double
        let moeIoMs: Double
        let mtpIoMs: Double
        let headMs: Double
        let mtpMs: Double
        let aneMs: Double
        let gpuWallMs: Double
        let rollbackMs: Double
        let trunkReadMB: Double
        let slruHitPct: Double

        func jsonDict() -> [String: Any] {
            let r1: (Double) -> Double = { ($0 * 10.0).rounded() / 10.0 }
            let r2: (Double) -> Double = { ($0 * 100.0).rounded() / 100.0 }
            return [
                "cycles": cycles,
                "recent_tps": r2(recentTps),
                "tok_per_cyc": r2(recentTokPerCyc),
                "cycle_ms": r1(cycleMs),
                "trunk_gpu_ms": r1(trunkGpuMs),
                "moe_gpu_ms": r1(moeGpuMs),
                "moe_io_ms": r1(moeIoMs),
                "mtp_io_ms": r1(mtpIoMs),
                "head_ms": r1(headMs),
                "mtp_ms": r1(mtpMs),
                "ane_ms": r1(aneMs),
                "gpu_wall_ms": r1(gpuWallMs),
                "rollback_ms": r1(rollbackMs),
                "trunk_read_mb": r2(trunkReadMB),
                "slru_hit_pct": r1(slruHitPct),
            ]
        }
    }

    struct ServerTurnResult: Sendable {
        let fullText: String
        let promptTokens: Int
        let prefilledTokens: Int
        let reusedTokens: Int
        let completionTokens: Int
        let prefillSeconds: Double
        let prefillTps: Double
        let decodeSeconds: Double
        let decodeTps: Double
        let decodeCycles: Int
        let mtpTokPerCyc: Double
        let slruHitPct: Double
        let ctxUsed: Int
        let hitEog: Bool
        let stoppedBySeq: Bool
        let loopStoppedPeriod: Int
        let thinkForcedAt: Int
        let cycleProfile: DecodeCycleProfile?
    }

    /// Exact port of main-branch `loop_period`: detects a repeating tail of period `minPeriod...maxPeriod`
    /// occurring `reps` consecutive times inside the trailing `span` tokens.
    private static func detectLoopPeriod(_ out: [Int32], reps: Int, span: Int = 1536, minPeriod: Int = 4, maxPeriod: Int = 1024) -> Int {
        guard reps > 1 else { return 0 }
        let n = out.count
        guard n >= minPeriod * reps else { return 0 }
        let start = max(0, n - span)
        let tailCount = n - start
        let maxP = min(maxPeriod, tailCount / reps)
        guard maxP >= minPeriod else { return 0 }
        for p in minPeriod...maxP {
            let need = p * reps
            let base = n - need
            var ok = true
            for i in 0..<(need - p) {
                if out[base + i] != out[base + i + p] {
                    ok = false
                    break
                }
            }
            if ok { return p }
        }
        return 0
    }

    private static func imageSha256(_ data: Data) -> String {
        let digest = SHA256.hash(data: data)
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    private func getOrEncodeVisionImage(
        _ data: Data,
        sha256: String,
        index: Int,
        total: Int,
        maxTokensPerImage: Int = 256
    ) async throws -> Qwen4EncodedImage {
        if let cached = encodedImageCache[sha256] {
            return cached
        }
        let encoder = try getOrLoadVisionEncoder()
        let res = try await encoder.encodeImageData(data, maxTokens: maxTokensPerImage) { _ in }
        let visChunks = UInt64(Qwen4VisionEncoder.chunkFileNames.count)
        aneCallsTotal += visChunks
        aneCallsSession += visChunks
        aneActiveMsTotal += res.encodeMs
        _ = totalSessionAneCalls
        print(String(format: "[vision] image %d/%d: %dx%d -> grid %dx%d (%d tok, bucket n%d) in %.1f ms",
                     index + 1, total, res.resizedWidth, res.resizedHeight,
                     res.gridH, res.gridW, res.tokenCount, res.bucketPatches, res.encodeMs))
        encodedImageCache[sha256] = res
        encodedImageCacheOrder.removeAll(where: { $0 == sha256 })
        encodedImageCacheOrder.append(sha256)
        while encodedImageCacheOrder.count > 8 {
            let oldest = encodedImageCacheOrder.removeFirst()
            encodedImageCache.removeValue(forKey: oldest)
        }
        return res
    }

    private struct IncomingServerImageSpan {
        let dataIndex: Int
        let meta: CachedServerImageSpan
        let encoded: Qwen4EncodedImage?
    }

    private static func imagesMatchPrefix(
        _ cachedSpans: [CachedServerImageSpan],
        incoming: [IncomingServerImageSpan],
        prefixLen: Int
    ) -> Bool {
        var prefixIncoming: [CachedServerImageSpan] = []
        for inc in incoming {
            if inc.meta.tokenStart < prefixLen {
                guard inc.meta.tokenStart + inc.meta.tokenCount <= prefixLen else { return false }
                prefixIncoming.append(inc.meta)
            }
        }
        return prefixIncoming == cachedSpans
    }

    /// Tokenizes a server prompt with optional images WITHOUT resetting the conversation or mutating C++
    /// vision spans yet, reusing cached image dimensions/embeddings so unchanged history images keep 100% KV reuse.
    private func buildServerMultimodalTokens(
        promptText: String,
        images: [Data],
        maxTokensPerImage: Int = 256
    ) async throws -> (tokens: [Int32], spans: [IncomingServerImageSpan]) {
        guard !images.isEmpty else {
            return (tokenize(promptText), [])
        }

        var segments: [String] = []
        let placeholder = Self.imagePlaceholder
        if promptText.contains(placeholder) {
            var remaining = promptText[...]
            for _ in 0..<images.count {
                if let range = remaining.range(of: placeholder) {
                    segments.append(String(remaining[..<range.lowerBound]))
                    remaining = remaining[range.upperBound...]
                } else {
                    break
                }
            }
            segments.append(String(remaining))
        } else if let userRange = promptText.range(of: "<|im_start|>user\n", options: .backwards) {
            segments.append(String(promptText[..<userRange.upperBound]))
            for _ in 1..<images.count { segments.append("") }
            segments.append(String(promptText[userRange.upperBound...]))
        } else {
            segments.append("")
            for _ in 1..<images.count { segments.append("") }
            segments.append(promptText)
        }

        var tokens: [Int32] = []
        tokens.reserveCapacity(promptText.utf8.count / 3 + images.count * 260 + 16)
        var spans: [IncomingServerImageSpan] = []
        spans.reserveCapacity(images.count)

        for i in 0..<segments.count {
            if !segments[i].isEmpty {
                tokens.append(contentsOf: tokenize(segments[i]))
            }
            if i < images.count {
                let sha = Self.imageSha256(images[i])
                tokens.append(Qwen4VisionEncoder.visionStartTokenId)
                let spanStart = tokens.count
                let meta: CachedServerImageSpan
                let enc: Qwen4EncodedImage?
                if i < cachedServerImageSpans.count,
                   cachedServerImageSpans[i].sha256 == sha,
                   cachedServerImageSpans[i].tokenStart == spanStart {
                    meta = cachedServerImageSpans[i]
                    enc = encodedImageCache[sha]
                } else if i < cachedServerPromptImageSpans.count,
                          cachedServerPromptImageSpans[i].sha256 == sha,
                          cachedServerPromptImageSpans[i].tokenStart == spanStart {
                    meta = cachedServerPromptImageSpans[i]
                    enc = encodedImageCache[sha]
                } else {
                    let e = try await getOrEncodeVisionImage(images[i], sha256: sha, index: i, total: images.count, maxTokensPerImage: maxTokensPerImage)
                    meta = CachedServerImageSpan(sha256: sha, tokenStart: spanStart, tokenCount: e.tokenCount, gridH: e.gridH, gridW: e.gridW)
                    enc = e
                }
                tokens.append(contentsOf: repeatElement(Qwen4VisionEncoder.imagePadTokenId, count: meta.tokenCount))
                tokens.append(Qwen4VisionEncoder.visionEndTokenId)
                spans.append(IncomingServerImageSpan(dataIndex: i, meta: meta, encoded: enc))
            }
        }
        return (tokens, spans)
    }

    private func registerServerVisionSpans(
        _ spans: [IncomingServerImageSpan],
        fromTokenStart minStart: Int,
        images: [Data]
    ) async throws {
        for sp in spans where sp.meta.tokenStart >= minStart {
            let img: Qwen4EncodedImage
            if let existing = sp.encoded {
                img = existing
            } else {
                img = try await getOrEncodeVisionImage(
                    images[sp.dataIndex],
                    sha256: sp.meta.sha256,
                    index: sp.dataIndex,
                    total: images.count
                )
            }
            img.embeddings.withUnsafeBufferPointer { ptr in
                q4h_m4_add_vision_span(
                    eng,
                    Int32(sp.meta.tokenStart),
                    Int32(sp.meta.tokenCount),
                    Int32(sp.meta.gridH),
                    Int32(sp.meta.gridW),
                    ptr.baseAddress
                )
            }
        }
    }

    /// OpenAI Server Mode turn with exact KV/GDN prefix-continuation reuse across multi-turn `pi` tool loops
    /// (including conversations with earlier vision images via SHA-256 span matching).
    func generateServerTurn(
        promptText: String,
        images: [Data] = [],
        maxNewTokens: Int,
        stopSequences: [String] = [],
        enableMtp: Bool = true,
        thinkingBudget: Int = 0,
        loopGuardReps: Int = 6,
        snapshotTrimSuffix: String? = nil,
        sampling: SamplingParams = SamplingParams(),
        shouldStop: @escaping @Sendable () async -> Bool,
        onPrefillProgress: (@Sendable (PrefillProgress, Int) -> Void)? = nil,
        onPrefillDone: (@Sendable (Int, Int, Int, Double, Double, Int) -> Void)? = nil,
        onChunk: @escaping @Sendable (String, Double, Int, Double, Double, Int) -> Void
    ) async throws -> ServerTurnResult {
        await acquireTurnGate()
        defer { releaseTurnGate() }
        let maxPrompt = max(1, ctxLimit - 32)
        let built = try await buildServerMultimodalTokens(promptText: promptText, images: images)
        let rawToks = built.tokens
        let incomingImageSpans = built.spans
        if rawToks.count > maxPrompt {
            throw ServerContextLengthExceededError(promptTokens: rawToks.count, contextLimit: ctxLimit)
        }
        guard !rawToks.isEmpty else {
            return ServerTurnResult(
                fullText: "", promptTokens: 0, prefilledTokens: 0, reusedTokens: 0, completionTokens: 0,
                prefillSeconds: 0, prefillTps: 0, decodeSeconds: 0, decodeTps: 0, decodeCycles: 0,
                mtpTokPerCyc: 1, slruHitPct: 0, ctxUsed: pos,
                hitEog: true, stoppedBySeq: false, loopStoppedPeriod: 0, thinkForcedAt: 0,
                cycleProfile: nil
            )
        }
        defer { endDecode() }

        let canContinueExact = !cachedServerTokens.isEmpty
            && pos == cachedServerTokens.count
            && rawToks.count > cachedServerTokens.count
            && rawToks.prefix(cachedServerTokens.count).elementsEqual(cachedServerTokens)
            && Self.imagesMatchPrefix(cachedServerImageSpans, incoming: incomingImageSpans, prefixLen: cachedServerTokens.count)

        let canRewindPromptSnap = !canContinueExact
            && !cachedServerPromptTokens.isEmpty
            && rawToks.count > cachedServerPromptTokens.count
            && rawToks.prefix(cachedServerPromptTokens.count).elementsEqual(cachedServerPromptTokens)
            && Self.imagesMatchPrefix(cachedServerPromptImageSpans, incoming: incomingImageSpans, prefixLen: cachedServerPromptTokens.count)
            && q4h_m4_restore_prompt_state(eng, Int32(cachedServerPromptTokens.count))

        let deltaToks: [Int32]
        let reusedToks: Int
        if canContinueExact {
            reusedToks = cachedServerTokens.count
            deltaToks = Array(rawToks.dropFirst(cachedServerTokens.count))
            try await registerServerVisionSpans(incomingImageSpans, fromTokenStart: reusedToks, images: images)
            cachedServerImageSpans = incomingImageSpans.map(\.meta)
        } else if canRewindPromptSnap {
            if !cachedServerPromptAneBlob.isEmpty {
                unpackAneGdnStateBlob(cachedServerPromptAneBlob)
            }
            pos = cachedServerPromptTokens.count
            reusedToks = cachedServerPromptTokens.count
            deltaToks = Array(rawToks.dropFirst(cachedServerPromptTokens.count))
            try await registerServerVisionSpans(incomingImageSpans, fromTokenStart: reusedToks, images: images)
            cachedServerImageSpans = incomingImageSpans.map(\.meta)
        } else {
            resetConversation()
            reusedToks = 0
            deltaToks = rawToks
            try await registerServerVisionSpans(incomingImageSpans, fromTokenStart: 0, images: images)
            cachedServerImageSpans = incomingImageSpans.map(\.meta)
        }

        // If the prompt ends with a transient suffix (e.g. `<|im_start|>assistant\n<think>\n` that `pi` omits
        // or replaces with `<|im_start|>user\n...` when a turn is ESC-aborted), snapshot the GDN+PLE state
        // right BEFORE that suffix so both normal follow-ups AND ESC-aborted retries get 100% KV-cache reuse!
        let matchedSuffixToks: [Int32] = {
            guard let suf = snapshotTrimSuffix, !suf.isEmpty else { return [] }
            let t = tokenize(suf)
            guard !t.isEmpty, rawToks.suffix(t.count).elementsEqual(t) else { return [] }
            return t
        }()
        let trimSuffixToks: [Int32] = (deltaToks.count > matchedSuffixToks.count) ? matchedSuffixToks : []
        let keepExistingPreSuffixSnap = canRewindPromptSnap && !matchedSuffixToks.isEmpty && (deltaToks.count == matchedSuffixToks.count)

        // Holds for this turn only: the app's own chat and the next request start greedy again.
        if !q4h_m4_set_sampling(eng, sampling.temperature, sampling.topP, sampling.topK, sampling.seed) {
            print("[sampling] unavailable on this engine path: greedy")
        }
        defer { _ = q4h_m4_set_sampling(eng, 0, 1, 0, 0) }

        let basePos = pos
        let tPre0 = CFAbsoluteTimeGetCurrent()
        var nextTok: Int32
        if !trimSuffixToks.isEmpty {
            let mainDelta = Array(deltaToks.dropLast(trimSuffixToks.count))
            let midTok = try await prefillTokens(
                mainDelta,
                enableMtp: enableMtp,
                shouldStop: shouldStop,
                onProgress: onPrefillProgress.map { cb in
                    { @Sendable p in
                        cb(p, basePos + p.doneTokens)
                    }
                }
            )
            if midTok < 0 {
                cachedServerTokens.removeAll(keepingCapacity: true)
                cachedServerImageSpans.removeAll(keepingCapacity: true)
                if !canRewindPromptSnap {
                    cachedServerPromptTokens.removeAll(keepingCapacity: true)
                    cachedServerPromptAneBlob.removeAll(keepingCapacity: false)
                    cachedServerPromptImageSpans.removeAll(keepingCapacity: true)
                    q4h_m4_clear_prompt_snapshot(eng)
                }
                return ServerTurnResult(
                    fullText: "", promptTokens: rawToks.count, prefilledTokens: deltaToks.count, reusedTokens: reusedToks, completionTokens: 0,
                    prefillSeconds: 0, prefillTps: 0, decodeSeconds: 0, decodeTps: 0, decodeCycles: 0,
                    mtpTokPerCyc: 1, slruHitPct: 0, ctxUsed: pos,
                    hitEog: false, stoppedBySeq: false, loopStoppedPeriod: 0, thinkForcedAt: 0,
                    cycleProfile: nil
                )
            }
            if q4h_m4_snapshot_prompt_state(eng, Int32(pos)) {
                cachedServerPromptTokens = Array(rawToks.dropLast(trimSuffixToks.count))
                cachedServerPromptAneBlob = packAneGdnStateBlob()
                cachedServerPromptImageSpans = cachedServerImageSpans.filter { $0.tokenStart + $0.tokenCount <= pos }
            }
            nextTok = try await prefillTokens(
                trimSuffixToks,
                enableMtp: enableMtp,
                shouldStop: shouldStop,
                onProgress: nil
            )
        } else {
            nextTok = try await prefillTokens(
                deltaToks,
                enableMtp: enableMtp,
                shouldStop: shouldStop,
                onProgress: onPrefillProgress.map { cb in
                    { @Sendable p in
                        cb(p, basePos + p.doneTokens)
                    }
                }
            )
            if nextTok >= 0 && !keepExistingPreSuffixSnap && q4h_m4_snapshot_prompt_state(eng, Int32(pos)) {
                cachedServerPromptTokens = rawToks
                cachedServerPromptAneBlob = packAneGdnStateBlob()
                cachedServerPromptImageSpans = cachedServerImageSpans.filter { $0.tokenStart + $0.tokenCount <= pos }
            }
        }
        if nextTok < 0 {
            // Cancelled or truncated during prefill — keep any valid pre-suffix snapshot intact!
            cachedServerTokens.removeAll(keepingCapacity: true)
            cachedServerImageSpans.removeAll(keepingCapacity: true)
            if !canRewindPromptSnap && trimSuffixToks.isEmpty {
                cachedServerPromptTokens.removeAll(keepingCapacity: true)
                cachedServerPromptAneBlob.removeAll(keepingCapacity: false)
                cachedServerPromptImageSpans.removeAll(keepingCapacity: true)
                q4h_m4_clear_prompt_snapshot(eng)
            }
            return ServerTurnResult(
                fullText: "", promptTokens: rawToks.count, prefilledTokens: deltaToks.count, reusedTokens: reusedToks, completionTokens: 0,
                prefillSeconds: 0, prefillTps: 0, decodeSeconds: 0, decodeTps: 0, decodeCycles: 0,
                mtpTokPerCyc: 1, slruHitPct: 0, ctxUsed: pos,
                hitEog: false, stoppedBySeq: false, loopStoppedPeriod: 0, thinkForcedAt: 0,
                cycleProfile: nil
            )
        }
        cachedServerTokens = rawToks
        let preSec = max(CFAbsoluteTimeGetCurrent() - tPre0, 1e-6)
        let preTps = Double(deltaToks.count) / preSec
        _ = totalSessionAneCalls
        onPrefillDone?(rawToks.count, deltaToks.count, reusedToks, preSec, preTps, pos)

        resetTimersAndStats()
        liveDecodeProfileLock.withLock { $0 = nil }
        let tDec0 = CFAbsoluteTimeGetCurrent()
        defer { lastDecodeEndedAt = CFAbsoluteTimeGetCurrent() }
        var adaptiveTurn = beginAdaptiveShExpTurn(prefillSec: preSec, now: tDec0)
        var winT = tDec0
        var winToks = 0
        var winCycles = 0
        var winM4 = getM4Stats()
        var winSt = getStats()
        var winMtpMs = 0.0
        var winAneMs = 0.0
        var winGpuWallMs = 0.0
        var winRbMs = 0.0
        var genCount = 0
        var fullText = ""
        var stoppedBySeq = false
        var loopStoppedPeriod = 0
        var thinkForcedAt = 0
        var thinkClosed = (thinkingBudget <= 0)
        let promptStartsInThink = promptText.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix("<think>")
        var inOpenThink = promptStartsInThink
        var loopRecoveredThink = false
        var generatedIds: [Int32] = []
        generatedIds.reserveCapacity(min(maxNewTokens, 4096))
        var nextLoopCheck = 32
        var utf8Pending: [UInt8] = []

        func decodeUtf8Chunk(_ newBytes: [UInt8], flush: Bool = false) -> String {
            utf8Pending.append(contentsOf: newBytes)
            guard !utf8Pending.isEmpty else { return "" }
            if flush {
                let s = String(decoding: utf8Pending, as: UTF8.self)
                utf8Pending.removeAll()
                return s
            }
            let n = utf8Pending.count
            var safeLen = n
            var back = 1
            while back <= min(3, n) {
                let b = utf8Pending[n - back]
                if (b & 0x80) == 0 {
                    break
                } else if (b & 0xC0) == 0xC0 {
                    let expectedLen: Int
                    if (b & 0xE0) == 0xC0 { expectedLen = 2 }
                    else if (b & 0xF0) == 0xE0 { expectedLen = 3 }
                    else if (b & 0xF8) == 0xF0 { expectedLen = 4 }
                    else { expectedLen = 1 }
                    if back < expectedLen { safeLen = n - back }
                    break
                }
                back += 1
            }
            guard safeLen > 0 else { return "" }
            let s = String(decoding: utf8Pending[0..<safeLen], as: UTF8.self)
            utf8Pending.removeFirst(safeLen)
            return s
        }

        var hitEog = q4h_is_eog(eng, nextTok)
        if !hitEog {
            genCount = 1
            generatedIds.append(nextTok)
            let p0 = decodeUtf8Chunk(detokenizeBytes(nextTok))
            if !p0.isEmpty {
                fullText += p0
                if fullText.contains("</think>") {
                    thinkClosed = true
                    inOpenThink = false
                } else if !inOpenThink && !loopRecoveredThink && fullText.contains("<think>") {
                    inOpenThink = true
                }
                onChunk(p0, 0.0, pos, 0.0, 1.0, genCount)
            }
            if !stopSequences.isEmpty && stopSequences.contains(where: { !$0.isEmpty && fullText.contains($0) }) {
                stoppedBySeq = true
            }
        }

        let decodePaceMs: Int = {
            if let e = getenv("Q4H_DECODE_PACE_MS"), let v = Int(String(cString: e)), v > 0 { return min(v, 500) }
            return 0
        }()
        var decodeLoopIdx = 0
        let effMaxNew = max(1, min(maxNewTokens, max(1, ctxLimit - pos)))
        while genCount < effMaxNew && !hitEog && !stoppedBySeq && pos < ctxLimit {
            if await shouldStop() { break }

            // Thinking budget closure (matches main branch THINK_STOP): cleanly close thinking so the answer still runs.
            if !thinkClosed && thinkingBudget > 0 && genCount >= thinkingBudget && !fullText.contains("</think>") {
                let thinkStopStr = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.</think>"
                let stopToks = tokenize(thinkStopStr)
                let seq = [nextTok] + stopToks
                if pos + seq.count < ctxLimit - 4 {
                    thinkClosed = true
                    inOpenThink = false
                    thinkForcedAt = genCount
                    let fedNext = try await prefillTokens(seq, enableMtp: enableMtp, shouldStop: shouldStop, onProgress: nil)
                    if fedNext < 0 { break }
                    cachedServerTokens.append(contentsOf: seq)
                    generatedIds.append(contentsOf: stopToks)
                    genCount += stopToks.count
                    fullText += thinkStopStr
                    let elSec = max(CFAbsoluteTimeGetCurrent() - tDec0, 1e-6)
                    onChunk(thinkStopStr, Double(max(0, genCount - 1)) / elSec, pos, 0.0, 1.0, genCount)
                    if q4h_is_eog(eng, fedNext) {
                        hitEog = true
                        break
                    }
                    nextTok = fedNext
                    let sNext = decodeUtf8Chunk(detokenizeBytes(fedNext))
                    generatedIds.append(fedNext)
                    genCount += 1
                    if !sNext.isEmpty {
                        fullText += sNext
                        onChunk(sNext, Double(max(0, genCount - 1)) / max(CFAbsoluteTimeGetCurrent() - tDec0, 1e-6), pos, 0.0, 1.0, genCount)
                    }
                    continue
                } else {
                    thinkClosed = true
                }
            }

            let press = handlePendingMemoryPressure(allowAutoPoll: false)
            if press.level == 0 && (decodeLoopIdx & 7) == 7 {
                _ = q4h_m4_sync_kv_slru_budget(eng, Int32(pos))
                if hybridAvailMemMBPublic() < 700.0 && HybridMemoryPressureMonitor.shared.canAutoTrim(minCooldownSec: 10.0) {
                    _ = trimColdSlru(targetAvailMB: 1400.0, minKeepFrac: 0.65, pressureLevel: 1)
                }
            }
            decodeLoopIdx += 1

            let committedIn = nextTok
            let newToks: [Int32]
            if enableMtp {
                newToks = try await decodeCycleMtp5(lastTok: committedIn, remaining: effMaxNew - genCount, maxDrafts: HardwareProfile.current().defaultMtpDrafts)
            } else {
                let t = try await forwardBatch(tokens: [committedIn], computeLogits: true)
                newToks = [t]
            }
            if newToks.isEmpty { break }
            // Keep cachedServerTokens strictly synchronized with KV/GDN `pos`!
            cachedServerTokens.append(committedIn)
            if newToks.count > 1 {
                cachedServerTokens.append(contentsOf: newToks.dropLast())
            }

            var piece = ""
            for tok in newToks {
                if q4h_is_eog(eng, tok) {
                    hitEog = true
                    break
                }
                let s = decodeUtf8Chunk(detokenizeBytes(tok))
                piece += s
                fullText += s
                generatedIds.append(tok)
                genCount += 1
                nextTok = tok
                if fullText.suffix(64).contains("</think>") {
                    thinkClosed = true
                    inOpenThink = false
                } else if !inOpenThink && !loopRecoveredThink && fullText.suffix(64).contains("<think>") {
                    inOpenThink = true
                }
                if !stopSequences.isEmpty {
                    let tail = fullText.suffix(64)
                    if stopSequences.contains(where: { !$0.isEmpty && tail.contains($0) }) {
                        stoppedBySeq = true
                        break
                    }
                }
                if genCount >= effMaxNew { break }
            }
            if !piece.isEmpty {
                let now = CFAbsoluteTimeGetCurrent()
                let elSec = max(now - tDec0, 1e-6)
                stepAdaptiveShExpTurn(&adaptiveTurn, now: now)
                _ = totalSessionAneCalls
                let st = getStats()
                let hitPct = (st.slru_hits + st.slru_misses > 0)
                    ? 100.0 * Double(st.slru_hits) / Double(st.slru_hits + st.slru_misses) : 0.0
                let tokPerCyc = mtpCycles > 0 ? Double(mtpAcceptedTotal + mtpCycles) / Double(mtpCycles) : 1.0
                if (mtpCycles - winCycles) >= 12 || (now - winT) >= 3.0 {
                    let dc = max(1, mtpCycles - winCycles)
                    let dt = max(now - winT, 1e-6)
                    let dtok = max(0, genCount - winToks)
                    let m4Now = getM4Stats()
                    let aneNow = msAneGdn + (aneShExpRunner?.waitMs ?? 0.0)
                    let dHits = st.slru_hits >= winSt.slru_hits ? st.slru_hits - winSt.slru_hits : 0
                    let dMiss = st.slru_misses >= winSt.slru_misses ? st.slru_misses - winSt.slru_misses : 0
                    let winHitPct = (dHits + dMiss > 0) ? 100.0 * Double(dHits) / Double(dHits + dMiss) : hitPct
                    let dRead = m4Now.trunk_read_bytes >= winM4.trunk_read_bytes ? m4Now.trunk_read_bytes - winM4.trunk_read_bytes : 0
                    let prof = DecodeCycleProfile(
                        cycles: dc,
                        recentTps: Double(dtok) / dt,
                        recentTokPerCyc: Double(dtok) / Double(dc),
                        cycleMs: (dt * 1000.0) / Double(dc),
                        trunkGpuMs: (m4Now.ms_trunk_gpu - winM4.ms_trunk_gpu) / Double(dc),
                        moeGpuMs: ((m4Now.ms_moe_gpu + m4Now.ms_shexp) - (winM4.ms_moe_gpu + winM4.ms_shexp)) / Double(dc),
                        moeIoMs: (m4Now.ms_moe_io - winM4.ms_moe_io) / Double(dc),
                        mtpIoMs: (m4Now.ms_mtp_io - winM4.ms_mtp_io) / Double(dc),
                        headMs: (m4Now.ms_head - winM4.ms_head) / Double(dc),
                        mtpMs: (msMtpTotal - winMtpMs) / Double(dc),
                        aneMs: (aneNow - winAneMs) / Double(dc),
                        gpuWallMs: (msGpuLayersWall - winGpuWallMs) / Double(dc),
                        rollbackMs: (msRollback - winRbMs) / Double(dc),
                        trunkReadMB: Double(dRead) / (1e6 * Double(dc)),
                        slruHitPct: winHitPct
                    )
                    liveDecodeProfileLock.withLock { $0 = prof }
                    winT = now
                    winToks = genCount
                    winCycles = mtpCycles
                    winM4 = m4Now
                    winSt = st
                    winMtpMs = msMtpTotal
                    winAneMs = aneNow
                    winGpuWallMs = msGpuLayersWall
                    winRbMs = msRollback
                }
                onChunk(piece, Double(max(0, genCount - 1)) / elSec, pos, hitPct, tokPerCyc, genCount)
            }
            if loopGuardReps > 1 && !hitEog && !stoppedBySeq && generatedIds.count >= nextLoopCheck {
                nextLoopCheck = generatedIds.count + 32
                let per = Self.detectLoopPeriod(generatedIds, reps: loopGuardReps)
                if per > 0 {
                    if inOpenThink && !loopRecoveredThink && !fullText.contains("</think>") && pos + 32 < ctxLimit {
                        let thinkCloseStr = "\n</think>\n"
                        let closeToks = tokenize(thinkCloseStr)
                        let seq = [nextTok] + closeToks
                        if pos + seq.count < ctxLimit - 4 {
                            loopRecoveredThink = true
                            inOpenThink = false
                            thinkClosed = true
                            thinkForcedAt = genCount
                            print("[ServerLoopGuard] broke <think> loop (period=\(per), gen=\(genCount)) — forcing </think> to continue answer")
                            fflush(stdout)
                            let fedNext = try await prefillTokens(seq, enableMtp: enableMtp, shouldStop: shouldStop, onProgress: nil)
                            if fedNext < 0 {
                                loopStoppedPeriod = per
                                stoppedBySeq = true
                                break
                            }
                            cachedServerTokens.append(contentsOf: seq)
                            generatedIds.append(contentsOf: closeToks)
                            genCount += closeToks.count
                            fullText += thinkCloseStr
                            let elSec = max(CFAbsoluteTimeGetCurrent() - tDec0, 1e-6)
                            onChunk(thinkCloseStr, Double(max(0, genCount - 1)) / elSec, pos, 0.0, 1.0, genCount)
                            nextLoopCheck = generatedIds.count + 64
                            if q4h_is_eog(eng, fedNext) {
                                hitEog = true
                                break
                            }
                            nextTok = fedNext
                            let sNext = decodeUtf8Chunk(detokenizeBytes(fedNext))
                            generatedIds.append(fedNext)
                            genCount += 1
                            if !sNext.isEmpty {
                                fullText += sNext
                                onChunk(sNext, Double(max(0, genCount - 1)) / max(CFAbsoluteTimeGetCurrent() - tDec0, 1e-6), pos, 0.0, 1.0, genCount)
                            }
                            continue
                        }
                    }
                    loopStoppedPeriod = per
                    stoppedBySeq = true
                    break
                }
            }
            if decodePaceMs > 0 && !hitEog && !stoppedBySeq {
                try? await Task.sleep(nanoseconds: UInt64(decodePaceMs) * 1_000_000)
            }
        }

        let tailFlush = decodeUtf8Chunk([], flush: true)
        _ = totalSessionAneCalls
        if !tailFlush.isEmpty {
            fullText += tailFlush
            onChunk(tailFlush, 0.0, pos, 0.0, 1.0, genCount)
        }

        let decSec = max(CFAbsoluteTimeGetCurrent() - tDec0, 1e-6)
        let st = getStats()
        let m4End = getM4Stats()
        let hitPct = (st.slru_hits + st.slru_misses > 0)
            ? 100.0 * Double(st.slru_hits) / Double(st.slru_hits + st.slru_misses) : 0.0
        let tokPerCyc = mtpCycles > 0 ? Double(mtpAcceptedTotal + mtpCycles) / Double(mtpCycles) : 1.0
        let endProfile: DecodeCycleProfile? = mtpCycles > 0 ? DecodeCycleProfile(
            cycles: mtpCycles,
            recentTps: Double(max(0, genCount - 1)) / decSec,
            recentTokPerCyc: tokPerCyc,
            cycleMs: (decSec * 1000.0) / Double(mtpCycles),
            trunkGpuMs: m4End.ms_trunk_gpu / Double(mtpCycles),
            moeGpuMs: (m4End.ms_moe_gpu + m4End.ms_shexp) / Double(mtpCycles),
            moeIoMs: m4End.ms_moe_io / Double(mtpCycles),
            mtpIoMs: m4End.ms_mtp_io / Double(mtpCycles),
            headMs: m4End.ms_head / Double(mtpCycles),
            mtpMs: msMtpTotal / Double(mtpCycles),
            aneMs: (msAneGdn + (aneShExpRunner?.waitMs ?? 0.0)) / Double(mtpCycles),
            gpuWallMs: msGpuLayersWall / Double(mtpCycles),
            rollbackMs: msRollback / Double(mtpCycles),
            trunkReadMB: Double(m4End.trunk_read_bytes) / (1e6 * Double(mtpCycles)),
            slruHitPct: hitPct
        ) : nil
        liveDecodeProfileLock.withLock { $0 = nil }
        return ServerTurnResult(
            fullText: fullText,
            promptTokens: rawToks.count,
            prefilledTokens: deltaToks.count,
            reusedTokens: reusedToks,
            completionTokens: genCount,
            prefillSeconds: preSec,
            prefillTps: preTps,
            decodeSeconds: decSec,
            decodeTps: Double(max(0, genCount - 1)) / decSec,
            decodeCycles: mtpCycles,
            mtpTokPerCyc: tokPerCyc,
            slruHitPct: hitPct,
            ctxUsed: pos,
            hitEog: hitEog,
            stoppedBySeq: stoppedBySeq,
            loopStoppedPeriod: loopStoppedPeriod,
            thinkForcedAt: thinkForcedAt,
            cycleProfile: endProfile
        )
    }
}

// MARK: - CLI Benchmark Entrypoint (-hybrid_full)

// Sample at stage boundaries so startup and tokenization are excluded.
// Report task counters in their native units. They do not measure battery drain.
private struct HybridTaskCounters {
    let interrupts: UInt64
    let idleWakeups: UInt64
    let gpu: UInt64
    let energy: UInt64

    init?() {
        var info = task_power_info_v2_data_t()
        let size = MemoryLayout.size(ofValue: info) / MemoryLayout<integer_t>.size
        var count = mach_msg_type_number_t(size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: size) {
                task_info(mach_task_self_, task_flavor_t(TASK_POWER_INFO_V2), $0, &count)
            }
        }
        guard status == KERN_SUCCESS, count == size else { return nil }
        interrupts = info.cpu_energy.task_interrupt_wakeups
        idleWakeups = info.cpu_energy.task_platform_idle_wakeups
        gpu = info.gpu_energy.task_gpu_utilisation
        #if arch(arm64)
        energy = info.task_energy
        #else
        energy = 0
        #endif
    }

    static func delta(from start: Self?, to end: Self?) -> String {
        guard let start, let end else { return "unavailable" }
        func change(_ key: KeyPath<Self, UInt64>, requireActivity: Bool = false) -> String {
            let a = start[keyPath: key], b = end[keyPath: key]
            guard b >= a, !requireActivity || b > a else { return "n/a" }
            return String(b - a)
        }
        return "interrupt_wakeups=\(change(\.interrupts)) idle_wakeups=\(change(\.idleWakeups))"
            + " gpu_raw=\(change(\.gpu, requireActivity: true)) energy_raw=\(change(\.energy, requireActivity: true))"
    }
}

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
    func cpuMs() -> Double {
        var ru = rusage()
        guard getrusage(RUSAGE_SELF, &ru) == 0 else { return .nan }
        return Double(ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) * 1e3
            + Double(ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) / 1e3
    }
    // Instruments can launch the iOS app without forwarding its stdout.
    // Capture Swift and native metrics together for a single profiled run.
    if args.contains("-benchmark_log_id") {
        guard let id = UUID(uuidString: argStr("-benchmark_log_id", "")) else {
            emit("ERROR invalid benchmark log UUID")
            return
        }
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("forge-\(id.uuidString).log")
        let fd = open(file.path, O_WRONLY | O_CREAT | O_EXCL, 0o600)
        guard fd >= 0 else {
            emit("ERROR cannot create benchmark log")
            return
        }
        if fd != STDOUT_FILENO {
            defer { close(fd) }
            guard dup2(fd, STDOUT_FILENO) == STDOUT_FILENO else {
                emit("ERROR cannot redirect benchmark output")
                return
            }
        }
    }
    if args.contains("-thermal_probe") {
        emit("[THERMAL] state=\(hybridThermalStrPublic()) low_power=\(ProcessInfo.processInfo.isLowPowerModeEnabled)")
        return
    }
    let maxCtxArg   = argInt("-max_ctx", 16384)
    // Dynamic KV <-> SLRU sharing automatically trims cold SLRU tail slots as pos grows past 16K,
    // so 32K/64K contexts start with full SLRU capacity instead of statically subtracting KV upfront.
    let moeCacheMiB = argInt("-moe_cache_mib", hybridDefaultExpertCapMiB)
    let aneLayers   = argInt("-ane_layers", Qwen4HybridSession.defaultAneLayers)
    let aneMaskStr  = argStr("-ane_mask", "")
    let aneMaskOv: UInt64? = {
        guard !aneMaskStr.isEmpty else { return nil }
        let s = aneMaskStr.hasPrefix("0x") || aneMaskStr.hasPrefix("0X") ? String(aneMaskStr.dropFirst(2)) : aneMaskStr
        return UInt64(s, radix: 16)
    }()
    let pfTileMode  = argStr("-pf_tile_mode", "auto")
    let aneQuant    = argStr("-ane_quant", "int8")
    let nGen        = argInt("-n_gen", 128)
    let nRuns       = argInt("-runs", 2)
    let mtpMode     = argInt("-mtp", HardwareProfile.current().defaultMtpDrafts)
    let promptKind  = argStr("-prompt", "c11")
    let spinUs      = argInt("-spin_us", HardwareProfile.current().defaultSpinUs)
    let pollNs      = argInt("-poll_ns", 6000)
    let headMvTn    = argInt("-head_mvtn", 0)
    let hasHeadNsg  = args.contains("-head_nsg")
    let hasHeadNt   = args.contains("-head_nt")
    let hasQ8Nt     = args.contains("-q8_nt")
    let headNsg     = argInt("-head_nsg", 8)
    let headNt      = argInt("-head_nt", 4)
    let q8Nt        = argInt("-q8_nt", 4)
    let mtpSlots    = argInt("-mtp_slots", 0)
    let thinkEffort = argStr("-think", "off")
    let defaultKv   = (HardwareProfile.current().isMac && HardwareProfile.current().physicalRamGB < 10.0) ? "kv8" : "fp16"
    let kvFmtArg    = HybridKVCacheFormat(rawValue: argStr("-kv_fmt", defaultKv).lowercased()) ?? .fp16
    setenv("Q4H_SPIN_US", "\(spinUs)", 1)
    setenv("Q4H_POLL_NS", "\(pollNs)", 1)
    setenv("Q4H_HEAD_MVTN", "\(headMvTn)", 1)
    if hasHeadNsg { setenv("Q4H_HEAD_NSG", "\(headNsg)", 1) }
    if hasHeadNt  { setenv("Q4H_HEAD_NT",  "\(headNt)",  1) }
    if hasQ8Nt    { setenv("Q4H_Q8_NT",    "\(q8Nt)",    1) }
    if mtpSlots >= 32 { setenv("Q4H_MTP_SLOTS", "\(mtpSlots)", 1) }
    if args.contains("-debug_layers") { setenv("Q4H_DEBUG_LAYERS", "1", 1) }
    if args.contains("-debug_mem") { setenv("Q4H_DEBUG_MEM", "1", 1) }
    if mtpMode > MTPDraftBudget.splitMax {
        emit("ERROR: unsupported draft cap")
        return
    }
    if mtpMode > 5 {
        // The cache is partitioned at session creation. A control may request
        // the same floor explicitly even when its own batches are smaller.
        setenv("Q4H_VERIFY_ROWS", String(mtpMode + 1), 1)
    }
    let enableMtp   = (mtpMode > 0)
    let effAneL     = aneMaskOv?.nonzeroBitCount ?? aneLayers

    if CoreAICacheGuard.noCacheMutations {
        if args.contains("-purge_cache") || args.contains("-test_agent") {
            emit("ERROR: -no_cache_mutations cannot be combined with -purge_cache or -test_agent")
            fflush(stdout)
            Darwin.exit(2)
        }
        emit("[NO_CACHE_MUTATIONS] enabled=1 legacy_rm=blocked cache_audit=blocked cache_purge=blocked ane_compile=blocked pf_stream_0l=blocked ledger_write=blocked debug_log_disk=blocked prefix_cache_write=blocked weights_dir_write=blocked vision_ane=blocked prefs_write=blocked")
    }
    let hwBench = HardwareProfile.current()
    emit("=== Starting ANEMLL-FORGE Qwen4-35B-A3B Interleaved Hybrid Engine (\(effAneL)/40L CoreAI ANE \(aneQuant.uppercased()) Mode-\(hwBench.aneBondedMode) + \(40 - effAneL)/40L \(hwBench.gpuEngineLabel)) ===")
    emit(String(format: "OS: %@ | deviceArch=%@ | start fp=%.1f MB | avail=%.1f MB | thermal=%@ | ane_layers=%d(%@ mask=%@) pf_tile=%@ moe_cache=%d MiB max_ctx=%d think=%@ mtp=%d spin_us=%d poll_ns=%d head_nsg=%d head_nt=%d q8_nt=%d n_gen=%d runs=%d prompt=%@",
                ProcessInfo.processInfo.operatingSystemVersionString, AIModel.deviceArchitectureName,
                hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic(),
                effAneL, aneQuant, aneMaskStr.isEmpty ? "default" : aneMaskStr, pfTileMode, moeCacheMiB, maxCtxArg, thinkEffort, mtpMode, spinUs, pollNs, headNsg, headNt, q8Nt, nGen, nRuns, promptKind))

    do {
        let sess = try await Qwen4HybridSession(moeCacheMiB: moeCacheMiB, maxCtx: maxCtxArg, aneLayers: aneLayers, aneMaskOverride: aneMaskOv, aneQuant: aneQuant,
            longPrefill: HybridLongPrefill(rawValue: argStr("-long_prefill", "automatic")) ?? .automatic,
            kvCacheFormat: kvFmtArg,
            pinExpertCache: args.contains("-pin_slab"),
            preemptPrefetchMode: argInt("-preempt_prefetch", HardwareProfile.current().defaultPreemptPrefetchMode)) { msg in
            emit("  \(msg)")
        }

        if args.contains("-test_agent") {
            let effort = args.contains("-think") ? thinkEffort : "off"
            let allowWeb = !args.contains("-offline")
            let isCodeTest = args.contains("-agent_code")
            let enableCoding = isCodeTest || args.contains("-coding")
            _ = Qwen4AgentToolExecutor.startNewSession()
            let prefixStr = Qwen4AgentPromptBuilder.staticSystemPrefix(thinkingEffort: effort, allowWeb: allowWeb, enableCodingTools: enableCoding)
            let cKey = Qwen4AgentPromptBuilder.cacheKey(thinkingEffort: effort, allowWeb: allowWeb, enableCodingTools: enableCoding)
            let thinkTag = (effort == "off") ? "<think></think>" : "<think>"

            if isCodeTest {
                emit("=== [AGENT_CODE_TEST] Pi-style Coding + Multi-Hunk Edit Session (session=\(Qwen4AgentToolExecutor.currentSessionId)) ===")
                let p1 = try await sess.prepareStaticPrefix(prefixStr, cacheKey: cKey)
                emit(String(format: "  [PREFIX] key=%@ cached=%d tokens=%d ms=%.1f", cKey, p1.cached ? 1 : 0, p1.tokens, p1.ms))

                // Turn 0: Write a compact HTML5 counter app directly in Markdown (auto-saved to latest.html)
                let t0Prompt = "\n<|im_start|>user\nWrite a minimal single-file HTML5 counter app with a heading, count display starting at 0, and a +1 button inside a ```html code block.<|im_end|>\n<|im_start|>assistant\n\(thinkTag)"
                let r0 = try await sess.generateTurnWithResult(
                    promptText: t0Prompt,
                    maxNewTokens: 1024,
                    enableMtp: enableMtp,
                    stopOnSubstrings: ["</tool_call>"],
                    shouldStop: { false },
                    onPrefillDone: { tps, ms, n, _ in emit(String(format: "  [T0_PF] %d tok in %.1f ms (%.1f t/s)", n, ms, tps)) },
                    onToken: { _, _, _, _, _, _ in }
                )
                emit("  [T0_STATS] \(r0.summary) | chars=\(r0.text.count)")
                if let html0 = HybridChatViewModel.extractLastHTMLBlock(from: r0.text) {
                    _ = Qwen4AgentToolExecutor.saveHTMLFile(html0, relativePath: "latest.html")
                    emit("  [T0_SAVED] latest.html bytes=\(html0.utf8.count) lines=\(html0.components(separatedBy: "\n").count)")
                } else {
                    emit("  [T0_WARN] no ```html block extracted! head=\(r0.text.prefix(200))")
                }

                // Turn 1: Ask for a multi-hunk edit using Pi-style edit(path, edits) without re-reading!
                let closeT0 = r0.hitEog ? "\n" : "<|im_end|>\n"
                let t1Prompt = "\(closeT0)<|im_start|>user\nAdd a -1 button and a Reset button to latest.html using edit().<|im_end|>\n<|im_start|>assistant\n\(thinkTag)"
                var curPrompt = t1Prompt
                var editSucceeded = false
                for round in 0..<4 {
                    let rr = try await sess.generateTurnWithResult(
                        promptText: curPrompt,
                        maxNewTokens: 768,
                        enableMtp: enableMtp,
                        stopOnSubstrings: ["</tool_call>"],
                        shouldStop: { false },
                        onPrefillDone: { tps, ms, n, _ in emit(String(format: "  [T1_R%d_PF] %d tok in %.1f ms (%.1f t/s)", round, n, ms, tps)) },
                        onToken: { _, _, _, _, _, _ in }
                    )
                    let calls = Qwen4ToolCallParser.parse(rr.text)
                    emit("  [T1_R\(round)] calls=\(calls.count) \(calls.map(\.shortSummary)) | \(rr.summary)")
                    guard !calls.isEmpty else {
                        emit("  [T1_FINAL] \(rr.text.prefix(320))")
                        break
                    }
                    var outs: [String] = []
                    for c in calls {
                        let ex = await Qwen4AgentToolExecutor.execute(c, allowWeb: allowWeb)
                        emit("    [EXEC] \(c.name) ok=\(ex.ok ? 1 : 0) out=\(ex.output.prefix(220))")
                        if c.name == "edit" && ex.ok { editSucceeded = true }
                        outs.append(ex.output)
                    }
                    let cPrev = rr.hitEog ? "\n" : "<|im_end|>\n"
                    curPrompt = "\(cPrev)<|im_start|>tool\n\(outs.joined(separator: "\n"))\n<|im_end|>\n<|im_start|>assistant\n\(thinkTag)"
                }
                let finalDisk = Qwen4AgentToolExecutor.readSavedFile(relativePath: "latest.html") ?? ""
                let hasMinus = finalDisk.contains("-1") || finalDisk.lowercased().contains("decrement")
                let hasReset = finalDisk.lowercased().contains("reset")
                emit("  [DISK_VERIFY] editOK=\(editSucceeded) bytes=\(finalDisk.utf8.count) hasMinus=\(hasMinus) hasReset=\(hasReset)")
                emit(String(format: "=== AGENT_CODE_TEST DONE | fp=%.1f MB | avail=%.1f MB | thermal=%@ ===",
                            hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
                fflush(stdout)
                Darwin.exit(0)
            }

            let userPrompt = args.contains("-agent_web")
                ? "Search the web for Apple Silicon M5 release year and reply in 1 concise sentence."
                : "Check my iPhone's current local time, battery level, and available memory using the ios tool, then reply in 1 concise sentence."
            let userTurn = "\n<|im_start|>user\n\(userPrompt)<|im_end|>\n<|im_start|>assistant\n\(thinkTag)"

            emit("=== [AGENT_TEST 1] Cold full prefill (prefix + user turn) | coding=\(enableCoding) ===")
            await sess.resetConversation()
            let rCold = try await sess.generateTurnWithResult(
                promptText: prefixStr + userTurn,
                maxNewTokens: 256,
                enableMtp: enableMtp,
                stopOnSubstrings: ["</tool_call>"],
                shouldStop: { false },
                onPrefillDone: { tps, ms, n, _ in emit(String(format: "  [COLD] prefill %d tok in %.1f ms (%.1f t/s)", n, ms, tps)) },
                onToken: { _, _, _, _, _, _ in }
            )
            emit("  [COLD] text: \(rCold.text.prefix(320))")

            emit("=== [AGENT_TEST 2] Build .q4state prefix snapshot + restore + verify bit-exact match ===")
            let p1 = try await sess.prepareStaticPrefix(prefixStr, cacheKey: cKey)
            emit(String(format: "  [PREFIX_PREP 1] cached=%d tokens=%d ms=%.1f", p1.cached ? 1 : 0, p1.tokens, p1.ms))
            let p2 = try await sess.prepareStaticPrefix(prefixStr, cacheKey: cKey)
            emit(String(format: "  [PREFIX_PREP 2] cached=%d tokens=%d ms=%.1f", p2.cached ? 1 : 0, p2.tokens, p2.ms))

            let rWarm = try await sess.generateTurnWithResult(
                promptText: userTurn,
                maxNewTokens: 256,
                enableMtp: enableMtp,
                stopOnSubstrings: ["</tool_call>"],
                shouldStop: { false },
                onPrefillDone: { tps, ms, n, _ in emit(String(format: "  [RESTORED] user-only prefill %d tok in %.1f ms (%.1f t/s)", n, ms, tps)) },
                onToken: { _, _, _, _, _, _ in }
            )
            emit("  [RESTORED] text: \(rWarm.text.prefix(320))")
            emit("  [PREFIX_EXACT_MATCH] \(rCold.text == rWarm.text ? "PASS (100% IDENTICAL)" : "DIFF (cold=\(rCold.text.count)ch vs warm=\(rWarm.text.count)ch)")")

            let calls = Qwen4ToolCallParser.parse(rWarm.text)
            emit("  [PARSED_CALLS] count=\(calls.count) \(calls.map(\.shortSummary))")
            if let firstCall = calls.first {
                let t0 = CFAbsoluteTimeGetCurrent()
                let execRes = await Qwen4AgentToolExecutor.execute(firstCall, allowWeb: allowWeb)
                let ems = (CFAbsoluteTimeGetCurrent() - t0) * 1e3
                emit(String(format: "  [TOOL_EXEC] ok=%d ms=%.1f out=%@", execRes.ok ? 1 : 0, ems, String(execRes.output.prefix(240))))
                let toolClose = rWarm.hitEog ? "\n" : "<|im_end|>\n"
                let toolTurn = "\(toolClose)<|im_start|>tool\n\(execRes.output)\n<|im_end|>\n<|im_start|>assistant\n\(thinkTag)"
                let rFinal = try await sess.generateTurnWithResult(
                    promptText: toolTurn,
                    maxNewTokens: 256,
                    enableMtp: enableMtp,
                    stopOnSubstrings: ["</tool_call>"],
                    shouldStop: { false },
                    onPrefillDone: { tps, ms, n, _ in emit(String(format: "  [TOOL_RESULT_PF] %d tok in %.1f ms (%.1f t/s)", n, ms, tps)) },
                    onToken: { _, _, _, _, _, _ in }
                )
                emit("  [FINAL_ANSWER] \(rFinal.text.prefix(400))")
                emit("  [FINAL_STATS] \(rFinal.summary)")
            }
            emit(String(format: "=== AGENT_TEST DONE | fp=%.1f MB | avail=%.1f MB | thermal=%@ ===",
                        hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
            fflush(stdout)
            Darwin.exit(0)
        }

        let thinkSuffix = (thinkEffort == "off") ? "<think></think>" : "<think>"
        let promptStr: String
        var expectedPasskey: String?
        if promptKind == "tetris_ui" {
            promptStr = "<|im_start|>system\nReasoning effort is set to \(thinkEffort).<|im_end|>\n<|im_start|>user\n\(hybridTetrisShortcut)<|im_end|>\n<|im_start|>assistant\n\(thinkSuffix)"
        } else if promptKind == "tetris" {
            promptStr = "<|im_start|>system\nReasoning effort is set to \(thinkEffort).<|im_end|>\n<|im_start|>user\nBuild a complete, playable Tetris game in a single self-contained HTML5 file with inline CSS and JavaScript, smooth canvas rendering, score, next piece preview, and keyboard controls.<|im_end|>\n<|im_start|>assistant\n\(thinkSuffix)"
        } else if promptKind == "prose" {
            promptStr = "<|im_start|>system\nReasoning effort is set to \(thinkEffort).<|im_end|>\n<|im_start|>user\nExplain clearly how a B+ tree with 16 KiB pages achieves O(log n) lookups with only 3-4 NVMe reads over 100 million keys compared to a binary search tree, and why database engines prefer B+ trees for range scans.<|im_end|>\n<|im_start|>assistant\n\(thinkSuffix)"
        } else if ["prefill2k", "prefill4k", "prefill8k", "prefill16k", "prefill18k", "prefill32k", "prefill48k", "prefill64k"].contains(promptKind) {
            let nSections: Int
            let needleIdx: Int
            let key: String
            let target: String
            switch promptKind {
            case "prefill64k": nSections = 300; needleIdx = 123; key = "FORGE-NAX-65536"; target = "350 tok/s"
            case "prefill48k": nSections = 224; needleIdx = 89;  key = "FORGE-NAX-49152"; target = "400 tok/s"
            case "prefill32k": nSections = 148; needleIdx = 57;  key = "FORGE-NAX-32768"; target = "450 tok/s"
            case "prefill18k": nSections = 85; needleIdx = 43; key = "FORGE-NAX-18432"; target = "700 tok/s"
            case "prefill16k": nSections = 72;  needleIdx = 23;  key = "FORGE-NAX-16384"; target = "500 tok/s"
            case "prefill8k":  nSections = 38;  needleIdx = 14;  key = "FORGE-NAX-8192";  target = "550 tok/s"
            case "prefill4k":  nSections = 19;  needleIdx = 11;  key = "FORGE-NAX-4096";  target = "600 tok/s"
            default:           nSections = 15;  needleIdx = 8;   key = "ANEMLL-H19P-2048"; target = "500 tok/s"
            }
            expectedPasskey = key
            var body = "You are reviewing a long technical architecture report on mobile LLM inference. Read all sections carefully and answer the final question concisely.\n\n"
            for i in 1...nSections {
                let kind = (i % 4 == 0) ? "QSA Sparse Attention (top-k block selection, 16 query heads, 2 KV heads, head_dim=256)" : "Gated DeltaNet Recurrent Layer (32 value heads, conv1d kernel=4, FP32 state)"
                let bw = String(format: "%.1f", 2.4 + Double(i % 5) * 0.15)
                let hit = 86 + (i % 9)
                body += "Section \(i): Layer \(i) uses \(kind).\n"
                if i == needleIdx {
                    body += "CRITICAL AUDIT NOTE: The secret passkey for this benchmark run is \(key), and the verified target prefill rate is \(target).\n"
                }
                body += "Subsystem notes: During speculative verification (batch T=6), layer \(i) routes each token across 256 IQ2/IQ3 experts (top-8 active) plus one dense shared expert with sigmoid gating. The ClassLRU device cache keeps resident hot expert slabs in unified Metal memory while cold misses stream via 8-lane 16 KiB page-aligned F_NOCACHE pread at \(bw) GB/s with \(hit)% cache hit rate. Hyper-connection mixing applies low-rank Q8 projections across 4 residual streams before and after each block, and Engram per-layer embeddings inject hashed n-gram table lookups from zero-footprint mmap SSD storage. CoreAI ANE executes dense GDN, QSA projections, and shared experts in parallel with Metal 4 NAX routed MoE.\n\n"
            }
            body += "Question: What is the secret passkey and verified target prefill rate mentioned in the CRITICAL AUDIT NOTE, and in which section did it appear? Reply in 2 concise sentences."
            promptStr = "<|im_start|>system\nReasoning effort is set to \(thinkEffort).<|im_end|>\n<|im_start|>user\n\(body)<|im_end|>\n<|im_start|>assistant\n\(thinkSuffix)"
        } else if promptKind.hasPrefix("file:"), let text = try? String(contentsOfFile: String(promptKind.dropFirst(5)), encoding: .utf8) {
            promptStr = text   // raw text, cut to -prompt_tokens (quality checks)
        } else if let text = hybridContentPrompts[promptKind] {
            promptStr = "<|im_start|>system\nReasoning effort is set to \(thinkEffort).<|im_end|>\n<|im_start|>user\n\(text)<|im_end|>\n<|im_start|>assistant\n\(thinkSuffix)"
        } else {
            promptStr = String(cString: q4h_get_code_prompt())
        }
        #if Q4H_ROUTE_TRACE
        // Fixed public examples only. Never use a chat transcript for training.
        let trainingPrompts = [
            "trace_math": "Explain why the sum of the first n odd numbers is n squared. Give a geometric proof and an algebraic proof with examples.",
            "trace_travel": "Plan a week of car-free travel through northern Italy for a visitor who enjoys gardens and architecture. Explain your choices.",
            "trace_data": "Give a CSV example with twelve fictional museum exhibits, their opening years, countries, themes and daily visitor counts. Then group by theme.",
            "trace_story": "Tell a short original story about two friends restoring an abandoned garden. Use dialogue and a surprising ending.",
            "trace_science": "Explain in Spanish why a rainbow forms, how dispersion works and why a secondary rainbow has reversed colors.",
            "trace_sql": "Design a small library database in SQL. Include tables, constraints, sample data and a query for overdue loans."
        ]
        let example = args.contains("-route_capture") ? trainingPrompts[promptKind] : nil
        let input = example.map { "<|im_start|>user\n\($0)<|im_end|>\n<|im_start|>assistant\n\(thinkSuffix)" } ?? promptStr
        let ptoks = await sess.tokenize(input)
        #else
        var ptoks = await sess.tokenize(promptStr)
        if promptKind.hasPrefix("file:") { ptoks = Array(ptoks.prefix(argInt("-prompt_tokens", 4096))) }
        #endif
        if let path = ProcessInfo.processInfo.environment["Q4H_PF_EVAL"] {
            try? ptoks.map { String($0) }.joined(separator: " ").write(toFile: path + ".tok", atomically: true, encoding: .utf8)
        }
        emit("PROMPT_TOKENS: count=\(ptoks.count) (first4=\(ptoks.prefix(4).map(String.init).joined(separator: ",")) last4=\(ptoks.suffix(4).map(String.init).joined(separator: ",")))")

        let followup = args.contains("-followup")
        if followup && (nRuns != 1 || promptKind != "prefill18k") {
            emit("ERROR: -followup requires -prompt prefill18k -runs 1")
            return
        }
        var nextPrompt = ptoks
        var carried = 0
        for runIdx in 1...(followup ? 2 : max(1, nRuns)) {
            let append = followup && runIdx == 2
            let tag = append ? "FOLLOWUP" : (runIdx == 1 ? "RUN1_COLD" : "RUN\(runIdx)_WARM")
            let ptoks = nextPrompt
            if append {
                let cached = await sess.contextTokens
                guard cached == carried else {
                    emit("ERROR: follow-up cache position \(cached) disagrees with \(carried) committed tokens")
                    return
                }
                emit("[FOLLOWUP] retained=\(cached) append=\(ptoks.count)")
                await sess.resetTimersAndStats()
            } else {
                await sess.resetConversation()
            }

            // Leave room for the final speculative batch even when the
            // requested output count falls partway through that batch.
            guard !ptoks.isEmpty, nGen > 0, nGen <= maxCtxArg,
                  ptoks.count <= maxCtxArg - carried - max(32, nGen + 6) else {
                emit("ERROR: invalid token count or insufficient context for prompt and generation.")
                return
            }
            let preStart = HybridTaskCounters()
            let cpuStart = cpuMs()
            let tPre0 = CFAbsoluteTimeGetCurrent()
            let firstTok = try await sess.prefillTokens(ptoks, enableMtp: enableMtp)
            guard firstTok >= 0 else {
                emit("ERROR: prefill produced no next token.")
                return
            }
            let preMs = (CFAbsoluteTimeGetCurrent() - tPre0) * 1e3
            let cpuPre = cpuMs() - cpuStart
            let preEnd = HybridTaskCounters()
            let preReadBytes = await sess.getStats().ssd_bytes_read
            let preTel = await sess.getAneTelemetry()
            let pfGpuW = await sess.msGpuLayersWall
            let pfPreW = await sess.msAnePreWall
            let pfPostW = await sess.msAnePostWall
            let pfGdn = await sess.msAneGdn
            let pfQsa = await sess.msAneQsa
            let pfQsaM = await sess.msQsaMetal
            let pfMtpCu = await sess.msMtpCatchup
            let pfHead = await sess.msAneHead
            emit(String(format: "[%@] prefill: %d tok in %.1f ms (%.2f t/s) | ANE_calls=%llu (%.1f ms) | split(GpuL=%.0f AneGdn=%.0f AneQsa=%.0f QsaM=%.0f Pre=%.0f Post=%.0f Head=%.0f MtpCu=%.0f) | fp=%.1f MB | avail=%.1f MB | thermal=%@",
                        tag, ptoks.count, preMs, Double(ptoks.count) / (preMs / 1000.0),
                        preTel.calls, preTel.ms, pfGpuW, pfGdn, pfQsa, pfQsaM, pfPreW, pfPostW, pfHead, pfMtpCu,
                        hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
            let top5 = await sess.top5Logits()
            emit("[\(tag)] prefill_top5: " + top5.map { String(format: "%d(%.4f,'%@')", $0.0, $0.1, $0.2) }.joined(separator: " "))

            await sess.resetTimersAndStats()
            let profileCycles = ProcessInfo.processInfo.environment["Q4H_PROFILE_CYCLES"] == "1"
            if profileCycles { q4h_m4_profile_decode_boundary(true) }
            let decStart = HybridTaskCounters()
            let cpuDecStart = cpuMs()
            let tDec0 = CFAbsoluteTimeGetCurrent()
            var cliAdaptive = await sess.beginAdaptiveShExpTurn(prefillSec: preMs / 1000.0, now: tDec0)
            var curTok = firstTok
            var genToks: [Int32] = [firstTok]
            var genText = await sess.detokenize(firstTok)
            var cycTimes: [Double] = []
            var prevBytes: UInt64 = 0
            var prevIO = 0.0, prevCPU = cpuDecStart, prevMtp = 0.0
            while genToks.count < nGen {
                if await sess.isEog(curTok) { break }
                let tc0 = CFAbsoluteTimeGetCurrent()
                let emitted: [Int32]
                if enableMtp {
                    emitted = try await sess.decodeCycleMtp5(lastTok: curTok, remaining: nGen - genToks.count,
                                                             maxDrafts: mtpMode)
                } else {
                    emitted = [try await sess.forwardBatch(tokens: [curTok], computeLogits: true)]
                }
                let cycNow = CFAbsoluteTimeGetCurrent()
                await sess.stepAdaptiveShExpTurn(&cliAdaptive, now: cycNow)
                cycTimes.append((cycNow - tc0) * 1e3)
                if profileCycles {
                    let stats = await sess.getStats()
                    let mtp = await sess.msMtpTotal
                    let cpu = cpuMs()
                    emit(String(format: "[%@] CYCLE %d tokens=%d wall=%.2f cpu=%.2f io=%.2f read_MB=%.2f draft=%.2f",
                                tag, cycTimes.count, emitted.count, cycTimes.last ?? 0, cpu - prevCPU,
                                stats.ms_ssd_io - prevIO, Double(stats.ssd_bytes_read - prevBytes) / 1e6,
                                mtp - prevMtp))
                    prevIO = stats.ms_ssd_io
                    prevBytes = stats.ssd_bytes_read
                    prevCPU = cpu
                    prevMtp = mtp
                }
                if emitted.isEmpty { break }
                for t in emitted {
                    genToks.append(t)
                    genText += await sess.detokenize(t)
                    curTok = t
                    if genToks.count >= nGen { break }
                }
            }
            await sess.endDecode()
            let decMs = (CFAbsoluteTimeGetCurrent() - tDec0) * 1e3
            let cpuDec = cpuMs() - cpuDecStart
            let decEnd = HybridTaskCounters()
            if profileCycles { q4h_m4_profile_decode_boundary(false) }
            let firstCycle = cycTimes.first ?? 0
            cycTimes.sort()
            let medCyc = cycTimes.isEmpty ? 0.0 : cycTimes[cycTimes.count / 2]
            // The first token was produced by prefill. A one-token request
            // or an immediate end-of-text has no measured decode throughput.
            let nDecToks = genToks.count - 1
            let decRate = decMs > 0 ? Double(nDecToks) * 1e3 / decMs : 0
            let cpuPerDecTok = nDecToks > 0 ? cpuDec / Double(nDecToks) : 0
            let st = await sess.getStats()
            let m4 = await sess.getM4Stats()
            let gdnMs = await sess.msAneGdn
            let qsaMs = await sess.msAneQsa
            let qsaMMs = await sess.msQsaMetal
            let hdMs  = await sess.msAneHead
            let mtpMs = await sess.msMtpTotal
            let mCuMs = await sess.msMtpCatchup
            let rbMs  = await sess.msRollback
            let gpuLW = await sess.msGpuLayersWall
            let anePreW = await sess.msAnePreWall
            let anePostW = await sess.msAnePostWall
            let cycs  = await sess.mtpCycles
            let accT  = await sess.mtpAcceptedTotal
            let dftT  = await sess.mtpDraftedTotal
            let pAcc  = await sess.mtpPosAcc
            let hitRate = (st.slru_hits + st.slru_misses > 0)
                ? 100.0 * Double(st.slru_hits) / Double(st.slru_hits + st.slru_misses) : 0.0
            let mtpHitRate = (st.mtp_hits + st.mtp_misses > 0)
                ? 100.0 * Double(st.mtp_hits) / Double(st.mtp_hits + st.mtp_misses) : 0.0
            let aneTel = await sess.getAneTelemetry()
            let aneL   = sess.aneLayerCount

            let modeLabel = enableMtp
                ? String(format: "MTP%d Interleaved %d/40L ANE INT8 + %d/40L Metal4 NAX", mtpMode, aneL, 40 - aneL)
                : String(format: "T=1 Interleaved %d/40L ANE INT8 + %d/40L Metal4 NAX", aneL, 40 - aneL)
            emit(String(format: "[%@] ANE_VERIFY | arch=%@ layers=%d/40 (%d/10 chunks) | calls=%llu (session=%llu) | ane_host_ms=%.1f (%.1f ms/cyc)",
                        tag, aneTel.arch, aneL, sess.aneBundleCount, aneTel.calls, aneTel.sessionCalls,
                        aneTel.ms, cycs > 0 ? aneTel.ms / Double(cycs) : aneTel.ms))
            let cliComp = hybridCompressedMemMBPublic()
            emit(String(format: "[%@] DECODE (%@): %d tok in %.1f ms -> %.2f tok/s (med_cyc=%.1f ms) | first_cyc=%.1f ms max_cyc=%.1f ms | fp=%.1f MB | avail=%.1f MB | comp=%.0f MB (life=%.0f MB) | wired=%.0f%% | thermal=%@",
                        tag, modeLabel, nDecToks, decMs, decRate, medCyc, firstCycle, cycTimes.last ?? 0,
                        hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(),
                        cliComp.nowMB, cliComp.lifetimeMB, q4h_m4_system_wired_frac() * 100.0, hybridThermalStrPublic()))
            if enableMtp && cycs > 0 {
                let c = Double(cycs)
                if MTPDraftBudget.splitModes.contains(mtpMode) {
                    let blocks = await sess.splitBlocks
                    let tail = await sess.splitTailRows
                    if mtpMode > 7 {
                        let more = pAcc[7..<mtpMode].map(String.init).joined(separator: ",")
                        emit("[\(tag)] MTP_WIDE accepted8_onward=\(more)")
                    }
                    emit("[\(tag)] MTP_SPLIT blocks=\(blocks) tail_rows=\(tail) accepted6=\(pAcc[5]) accepted7=\(pAcc[6])")
                }
                if let finish = await sess.finishStats {
                    emit("[\(tag)] MTP_FINISH tried=\(finish.tried) accepted=\(finish.accepted)")
                }
                let mode = await sess.lookupMode
                if mode.minimum > 0 {
                    let proposed = await sess.lookupDrafted
                    let accepted = await sess.lookupAccepted
                    emit("[\(tag)] HISTORY drafted=\(proposed) accepted=\(accepted) min=\(mode.minimum) consensus=\(mode.consensus ? 1 : 0)")
                }
                emit(String(format: "[%@] MTP%d STATS | cycles=%d drafted=%d accepted=%d (%.1f%%) | committed=%.2f tok/cyc | pos_acc=(%.2f,%.2f,%.2f,%.2f,%.2f) | mtp=%.1f ms/cyc (catchup=%.1f mtp_hit=%.1f%%) rb=%.2f ms/cyc",
                            tag, mtpMode, cycs, dftT, accT, 100.0 * Double(accT) / Double(max(1, dftT)),
                            Double(accT + cycs) / c,
                            Double(pAcc[0]) / c, Double(pAcc[1]) / c, Double(pAcc[2]) / c, Double(pAcc[3]) / c, Double(pAcc[4]) / c,
                            mtpMs / c, mCuMs / c, mtpHitRate, rbMs / c))
                await sess.printCopyStats()
                // The aggregate read count also includes the PLE gather, timed separately.
                let expertBytes = Double(m4.trunk_read_bytes + m4.mtp_read_bytes)
                emit(String(format: "[%@] PROFILE/CYC (%.1f ms) | ANE(GDN=%.1f QSA=%.1f QSA_M=%.1f Pre=%.1f Post=%.1f) | GpuL=%.1f HeadWall=%.1f | SSD=%.1f (%.1f MB, %.2f GB/s) | PLE=%.1f | MTP=%.1f RB=%.2f | SLRU=%.1f%%",
                            tag, decMs / c,
                            gdnMs / c, qsaMs / c, qsaMMs / c, anePreW / c, anePostW / c,
                            gpuLW / c, hdMs / c,
                            st.ms_ssd_io / c, expertBytes / (1e6 * c),
                            st.ms_ssd_io > 0 ? expertBytes / (1e6 * st.ms_ssd_io) : 0.0,
                            m4.ms_embed_ple / c, mtpMs / c, rbMs / c, hitRate))
                if profileCycles {
                    if let shared = await sess.sharedDecodeStats() {
                        emit(String(format: "[%@] ANE_SHARED_VERIFY worker=%d calls=%llu join_ms=%.2f",
                                    tag, shared.worker ? 1 : 0, shared.calls, shared.waitMs))
                        if shared.mode != "task" || shared.drainMs > 0 {
                            emit(String(format: "[%@] ANE_SUBMIT mode=%@ dispatch_ms=%.3f encode_ms=%.3f drain_ms=%.3f",
                                        tag, shared.mode, shared.dispatchMs, shared.encodeMs, shared.drainMs))
                            if shared.coreWallMs > 0 {
                                emit(String(format: "[%@] ANE_SHARED_COREAI calls=%llu wall_ms=%.3f thread_cpu_ms=%.3f",
                                            tag, shared.calls, shared.coreWallMs, shared.coreThreadMs))
                            }
                        }
                    }
                    // GpuL is the host interval, including waits. These sums use
                    // only available Metal timestamps. Both expert command buffers
                    // can carry routed work, even when the shared expert is on ANE.
                    emit(String(format: "[%@] METAL/CYC trunk_ms=%.2f experts_ms=%.2f | decode_misses trunk=%llu draft=%llu",
                                tag, m4.ms_trunk_gpu / c, (m4.ms_moe_gpu + m4.ms_shexp) / c,
                                st.slru_misses, st.mtp_misses))
                    emit(String(format: "[%@] READS/CYC trunk_MB=%.3f trunk_ms=%.3f draft_MB=%.3f draft_ms=%.3f other_MB=%.3f",
                                tag, Double(m4.trunk_read_bytes) / (1e6 * c), m4.ms_moe_io / c,
                                Double(m4.mtp_read_bytes) / (1e6 * c), m4.ms_mtp_io / c,
                                (Double(st.ssd_bytes_read) - expertBytes) / (1e6 * c)))
                }
            }
            emit("[\(tag)] TASK prefill \(HybridTaskCounters.delta(from: preStart, to: preEnd))")
            if nDecToks > 0 {
                emit("[\(tag)] TASK decode \(HybridTaskCounters.delta(from: decStart, to: decEnd))")
            }
            let digest = genToks.reduce(UInt64(14695981039346656037)) { ($0 ^ UInt64(UInt32(bitPattern: $1))) &* 1099511628211 }
            emit(String(format: "[%@] WORK | CPU_ms/tok prefill=%.3f decode=%.3f | prefill_read_GB=%.3f decode_read_MB/tok=%.3f | token_hash=%016llx",
                        tag, cpuPre / Double(ptoks.count), cpuPerDecTok,
                        Double(preReadBytes) / 1e9, nDecToks > 0 ? Double(st.ssd_bytes_read) / (1e6 * Double(nDecToks)) : 0, digest))
            if let key = expectedPasskey {
                let status = genText.contains(key) ? "PASS" : "MISSING"
                emit("[\(tag)] PASSKEY \(status)")
            }
            emit("[\(tag)] TOKEN_IDS_HEAD16: \(Array(genToks.prefix(16)))")
            emit("[\(tag)] TEXT:\n\(genText.prefix(400))")
            if args.contains("-test_unlock_trim") && runIdx == 1 {
                let availBefore = hybridAvailMemMBPublic()
                await sess.unlockSlab()
                let recMB = await sess.trimColdSlru(targetAvailMB: 2600.0, minKeepFrac: 0.45, pressureLevel: 0)
                emit(String(format: "[UNLOCK_TRIM_TEST] reclaimed=%.1f MiB | avail: %.0f -> %.0f MiB",
                            recMB, availBefore, hybridAvailMemMBPublic()))
            }
            if followup && runIdx == 1 {
                // The last prediction has not been passed back as an input.
                // Include it once, then close the assistant turn if needed.
                carried = ptoks.count + genToks.count - 1
                let close = await sess.isEog(curTok) ? "" : "<|im_end|>"
                let question = "\(close)\n<|im_start|>user\nQuote the entire CRITICAL AUDIT NOTE verbatim, including its passkey and target rate. Then cite its section number.<|im_end|>\n<|im_start|>assistant\n\(thinkSuffix)"
                nextPrompt = [curTok] + (await sess.tokenize(question))
            }
        }
    } catch {
        emit("ERROR in full hybrid engine: \(error)")
        if CoreAICacheGuard.noCacheMutations {
            fflush(stdout)
            Darwin.exit(2)
        }
    }

    if args.contains("-purge_cache") && !CoreAICacheGuard.noCacheMutations {
        emit("\n--- [CLEANUP] Purging AIModelCache ---")
        try? AIModelCache.default.deleteAll()
    }
    emit(String(format: "=== ANEMLL-FORGE QWEN4-35B-A3B DONE | final fp=%.1f MB | avail=%.1f MB | thermal=%@ ===",
                hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
    fflush(stdout)
    Darwin.exit(0)
}


// Content-type decode prompts for `-prompt <kind>` (the same texts go to other engines through
// build_m5max/splash_bench.py): speculative decoding accepts very different draft lengths on prose, code,
// structured data and non-English text.
let hybridContentPrompts: [String: String] = [
    "math": "Explain why the sum of the first n odd numbers is n squared. Give a geometric proof and an algebraic proof with examples.",
    "travel": "Plan a week of car-free travel through northern Italy for a visitor who enjoys gardens and architecture. Explain your choices.",
    "data": "Give a CSV example with twelve fictional museum exhibits, their opening years, countries, themes and daily visitor counts. Then group by theme.",
    "story": "Tell a short original story about two friends restoring an abandoned garden. Use dialogue and a surprising ending.",
    "spanish": "Explain in Spanish why a rainbow forms, how dispersion works and why a secondary rainbow has reversed colors.",
    "sql": "Design a small library database in SQL. Include tables, constraints, sample data and a query for overdue loans.",
    "python": "Write a Python module that parses a large CSV file in streaming fashion, validates each row against a schema, and reports per-column statistics. Include type hints, docstrings and unit tests.",
    "json": "Produce a JSON document describing a fictional company's organization: 4 departments, each with a manager, 5 employees with ids, roles, start dates and skills, and a list of 3 projects with budgets and milestones."
]
