import CoreAI
import Foundation
import Metal

// MARK: - Unified Apple Silicon Hardware & Power-Mode Profile
// Single source of truth for chip detection, CoreAI ANE compile mode, Metal NAX availability,
// ANE/GPU split, streamed p128 prefill, RAM budgets, context limits, and Low Power Mode tuning.

enum AppleSiliconFamily: String, Sendable {
    case m6 = "Apple M6"
    case m5 = "Apple M5"
    case m4 = "Apple M4"
    case m3 = "Apple M3"
    case m2 = "Apple M2"
    case m1 = "Apple M1"
    case a20 = "Apple A20"
    case a19Pro = "Apple A19 Pro"
    case a18 = "Apple A18"
    case a17Pro = "Apple A17 Pro"
    case unsupported = "Unsupported"
}

struct HardwareRamBudget: Sendable {
    let minGB: Double
    let recommendedGB: Double
    let maxGB: Double
    let presetsGB: [Double]
    let usesZeroCopyMmapMoe: Bool
    /// True on 32+ GB Macs where a dedicated "Resident" preset hardwires all 41x256 MoE experts
    /// in UMA RAM and runs a continuous single-CB 40L + LM Head GPU graph.
    let supportsHardwiredResident: Bool
}

struct HardwareProfile: Sendable {
    let archRaw: String
    let family: AppleSiliconFamily
    let displayName: String
    let isSupported: Bool
    let isMac: Bool
    let hasMetalNax: Bool
    let physicalRamGB: Double
    let isLowPowerMode: Bool

    // CoreAI ANE configuration
    let aneArchTag: String
    /// Strict compliance: H18 (h18g M6) and H19+ (A20/A20 Pro) ALWAYS use Mode 2 (bonded, 1x RAM).
    /// Single-ANE chips (H16 M4, H17 M5/A18, H18p A19 Pro) ALWAYS use Mode 1. Never Mode 0.
    let aneBondedMode: String
    let isSingleAne: Bool
    /// True when the chip runs 100% pure Metal 4 GPU with ZERO CoreAI ANE bundles needed (M3 family h15*).
    let usesZeroAne: Bool
    /// True when only the 126 MB `shexp_all40_t6.aimodel` bundle is required for download/boot
    /// (saves ~1.4 GB download and ~3.5 min compile vs 10x p128 + 2x t6 bundles).
    let usesShExpOnlyAne: Bool
    let defaultAneGdnLayers: Int
    let expectedAneBundles: Int

    // ANE ↔ GPU execution balance (measured per chip & power mode)
    /// True = Chained Metal GPU Shared Experts; False = 40L ANE Shared Expert overlapped with GPU MoE.
    let defaultGpuDecodeShared: Bool
    /// True = automatically stream 30L ANE INT8 p128 GDN during long prefill (T >= 1024) when p128
    /// bundles are installed on disk (gives +25–35% faster 4K prefill & 3.3x less GPU load on Apple9 M4/A18).
    let autoStreamZeroLayerP128Prefill: Bool
    /// 0 = Off (all-resident Macs), 2 = D1 Always 82% (iOS SSD-streaming default).
    let defaultPreemptPrefetchMode: Int
    /// SharedEvent spin window in microseconds (1500 us interactive normal; 0 us in Low Power Mode).
    let defaultSpinUs: Int
    /// Optimal speculative MTP draft depth (7 on 32+ GB Resident M3 Ultra & M6; 5 elsewhere).
    let defaultMtpDrafts: Int

    // Context & memory
    let ramBudget: HardwareRamBudget
    let selectableContextOptions: [Int]

    var gpuEngineLabel: String {
        hasMetalNax ? "Metal 4 NAX" : "Metal 4 GPU"
    }

    /// CoreAI compute unit for the universal INT8 Vision Adapter (runs natively on ANE across M1–M6 & A17 Pro–A20).
    var visionComputeUnit: ComputeUnitKind {
        Qwen4VisionEncoder.preferredComputeUnit
    }

    var ramBudgetFooterNote: String {
        if ramBudget.supportsHardwiredResident {
            return "Resident (32+ GB Mac) hardwires all 41×256 MoE experts in UMA RAM and enables the continuous single-CB 40-layer + LM Head GPU graph with 8-way direct dispatch (zero inter-layer CPU syncs)."
        }
        if ramBudget.usesZeroCopyMmapMoe {
            return "12.0 GB enables zero-copy mmap MoE (all 256/256 experts direct from disk, 0 MB dirty anonymous expert RAM, cached in macOS UBC across restarts)."
        }
        if !isMac && (PlatformDevice.hwModelString.hasPrefix("RealityDevice") || archRaw.contains(".n301")) {
            return "5.00 GB (~4.0 GiB SLRU, ~93% hit rate) is the peak-speed sweet spot on Apple Vision Pro (~6.4 GB iPad-compat app ceiling alongside visionOS passthrough & compositing)."
        }
        if !isMac && (family == .m1 || family == .m2 || family == .m4 || family == .m5 || family == .m6) && physicalRamGB >= 15.0 {
            return "7.50 GB (~6.0 GiB SLRU, 98–99% hit rate) is the peak-speed sweet spot on 16 GB iPad Pro (0 MB XNU compression). Above 16K context, KV cache and SLRU dynamically share RAM as context grows."
        }
        if !isMac && physicalRamGB < 10.0 {
            return "3.25 GB (~2.0 GiB SLRU) is the peak-speed sweet spot on 8 GB iPhones (stays below the 8 GB XNU memory compression cliff). Above 16K context, KV cache and SLRU dynamically share RAM as context grows."
        }
        return "5.25 GB is the recommended peak-speed sweet spot on 12 GB iPhones (stays below XNU memory compression). Above 16K context, KV cache and SLRU dynamically share RAM so the first 16K–32K keep full SLRU speed."
    }

    var shortProfileSummary: String {
        let shStr = defaultGpuDecodeShared ? "GPU ShExp" : (family == .a20 ? "Adaptive GPU→ANE 40L ShExp" : "40L ANE ShExp")
        let lpmTag = isLowPowerMode ? " · LPM" : ""
        if usesZeroAne {
            return "\(displayName) (\(archRaw)) · Pure \(gpuEngineLabel) · \(shStr)\(lpmTag)"
        }
        let gdnStr = defaultAneGdnLayers > 0 ? "\(defaultAneGdnLayers)L ANE GDN + \(shStr)" : shStr
        return "\(displayName) (\(archRaw)) · Mode-\(aneBondedMode) ANE · \(gpuEngineLabel) · \(gdnStr)\(lpmTag)"
    }

    var unsupportedChipTitle: String {
        isMac ? "Apple M1–M6 Required" : "Apple A17 Pro–A20 or M1–M5 Required"
    }

    var unsupportedChipDetail: String {
        if isMac {
            return "This build uses CoreAI ANE + Metal GPU bundles for Apple M1 (h13*), M2 (h14*), M3 (h15*), M4 (h16*), M5 (h17*), and M6 (h18*) silicon.\n\nDetected chip: \(archRaw)"
        }
        return "This build uses CoreAI ANE bundles optimized for Apple A17 Pro (h16p), A18 (h17*), A19 Pro (h18p), A20 (h19p), and M1/M2/M4/M5 iPad & Vision Pro (h13*/h14*/h16*/h17*) silicon.\n\nDetected chip: \(archRaw)"
    }

    // MARK: - Resolution

    private static let cachedHasMetalNax: Bool = {
        guard let dev = MTLCreateSystemDefaultDevice() else { return false }
        return dev.supportsFamily(.apple10)
    }()

    static func current(
        lowPowerMode: Bool? = nil,
        processMemoryCeilingGB: Double = 0.0
    ) -> HardwareProfile {
        let arch = AIModel.deviceArchitectureName.lowercased()
        let physGB = Double(ProcessInfo.processInfo.physicalMemory) / 1e9
        let lpm = lowPowerMode ?? ProcessInfo.processInfo.isLowPowerModeEnabled
        let hasNax = cachedHasMetalNax
        #if os(macOS)
        let isMac = true
        #else
        let isMac = false
        #endif

        // 1. Identify chip family & support
        let family: AppleSiliconFamily
        let isSupported: Bool
        #if os(macOS)
        if arch.hasPrefix("h19") || arch.hasPrefix("h18") {
            family = .m6
            isSupported = true
        } else if arch.hasPrefix("h17") {
            family = (arch == "h17p" || !hasNax) ? .a18 : .m5
            isSupported = true
        } else if arch.hasPrefix("h16") {
            family = arch == "h16p" ? .a17Pro : .m4
            isSupported = true
        } else if arch.hasPrefix("h15") {
            family = .m3
            isSupported = true
        } else if arch.hasPrefix("h14") {
            family = .m2
            isSupported = true
        } else if arch.hasPrefix("h13") {
            family = .m1
            isSupported = true
        } else {
            family = .unsupported
            isSupported = false
        }
        #else
        if arch.hasPrefix("h19") {
            family = .a20
            isSupported = true
        } else if arch.hasPrefix("h18") {
            family = arch == "h18p" ? .a19Pro : .m6
            isSupported = true
        } else if arch.hasPrefix("h17") {
            family = arch.hasPrefix("h17g") ? .m5 : .a18
            isSupported = true
        } else if arch.hasPrefix("h16") {
            family = arch == "h16p" ? .a17Pro : .m4
            isSupported = true
        } else if arch.hasPrefix("h15") {
            family = .m3
            isSupported = true
        } else if arch.hasPrefix("h14") {
            family = .m2
            isSupported = true
        } else if arch.hasPrefix("h13") {
            family = .m1
            isSupported = true
        } else {
            family = .unsupported
            isSupported = false
        }
        #endif

        // 2. Display name
        let displayName: String
        #if os(macOS)
        let brand = PlatformDevice.cpuBrandString
        displayName = brand.isEmpty ? family.rawValue : brand
        #else
        displayName = family.rawValue
        #endif

        // 3. ANE arch tag & bonded compile mode (NEVER Mode 0!)
        //    - H18 (h18g M6) & H19+ (h19* A20/A20 Pro): Mode 2 (dual-ANE bonded)
        //    - H16 (M4 family), H17 (M5 / A18 family), H18p (A19 Pro): Mode 1 (single-ANE)
        let aneArchTag: String
        if arch == "h18p" {
            aneArchTag = "h18p"
        } else if arch.hasPrefix("h18") || arch.hasPrefix("h17") || arch.hasPrefix("h16") || arch.hasPrefix("h15") || arch.hasPrefix("h14") || arch.hasPrefix("h13") {
            aneArchTag = arch
        } else {
            aneArchTag = "h19p"
        }
        let aneBondedMode: String = (arch.hasPrefix("h13") || arch.hasPrefix("h14"))
            ? "0"
            : ((arch == "h18p" || arch.hasPrefix("h17") || arch.hasPrefix("h16") || (arch.hasPrefix("h15") && arch != "h15d")) ? "1" : "2")
        let isSingleAne = (aneBondedMode == "0" || aneBondedMode == "1")
        let usesZeroAne = (family == .m1 || family == .m2) || (isMac && (family == .m3 || arch == "h17c" || arch == "h17d"))
        let usesShExpOnlyAne = isMac || isSingleAne
        let defaultAneGdnLayers = usesShExpOnlyAne ? 0 : 6
        let expectedAneBundles = usesZeroAne ? 0 : (usesShExpOnlyAne ? 1 : 3)

        // 4. Measured optimal ANE ↔ GPU execution balance per family & power mode:
        //    - M6 Mac (h18g, 32+ GB Resident): Continuous 1-CB Concurrent Resident GPU ShExp + MTP7 wins
        //      (157+ vs 133 t/s ANE ShExp, +18% faster, 8.1x lower CPU)
        //    - M5 Max Mac (h17c, 40-core NAX, 128 GB Resident): Pure 40-core NAX Continuous 1-CB + MTP7
        //      (377 tok/s decode, 3,601 t/s 4K / 3,221 t/s 8K prefill, 0 ANE bundles, 6.5x lower CPU vs 6L ANE)
        //    - M5 Mac (h17g, 32+ GB Resident): Continuous 1-CB Concurrent Resident GPU ShExp + MTP7 wins
        //      (125.7 vs 81.7 t/s, +54% faster, 5.5x lower CPU)
        //    - M4 Mac (h16*, Apple9, Mode 1): ANE ShExp wins normal (113.8 vs 109.4 t/s); GPU ShExp wins LPM (87.5 vs 81.3 t/s, -40% CPU)
        //    - M3 Ultra Mac (h15d, Apple9 60-core GPU, 800 GB/s): Continuous 1-CB Concurrent Resident GPU + MTP7
        //      (317.3 tok/s decode, 1,043 t/s 4K / 944 t/s 8K prefill, 0 ANE bundles, 0.3s boot)
        //    - Fanless Apple A20 (h19p, dual Mode-2 ANE): 40L ANE Shared Experts default — shifting 40L
        //      ShExp off GPU avoids iOS CLPC's ~30s 3.1x GPU clock cliff (head_ms stays 5.7-7.5 ms vs
        //      17.7 ms floor across 4+ min Server/Agent runs; 27.7-42.2 t/s short, 16-26 t/s at 28K ctx)
        //    - Other fanless iOS/iPadOS (M4 iPad, A17P, A19P): default GPU ShExp (A19P overrides to 0L+40Sh)
        let defaultGpuDecodeShared: Bool
        #if os(macOS)
        switch family {
        case .m4, .a18:
            defaultGpuDecodeShared = lpm
        case .m6, .m5, .m3, .m2, .m1, .a20, .a19Pro, .a17Pro, .unsupported:
            defaultGpuDecodeShared = true
        }
        #else
        defaultGpuDecodeShared = (family == .a20) ? false : true
        #endif

        // Apple9 M4/A18/A17P (no NAX): offload 30L GDN prefill to ANE p128 when installed on disk.
        // H13/H14/H15 (M1/M2/M3 family) ANE lacks H16+ native INT8xINT8 GDN ops (ANECCompile failure / bad output),
        // and M1/M2/M3 GPUs run the optimized non-NAX Metal path natively.
        let autoStreamZeroLayerP128Prefill = !hasNax && !lpm && family != .m3 && family != .m2 && family != .m1

        // 5. RAM budget & zero-copy mmap MoE policy
        let usesZeroCopyMmap = isMac && ProcessInfo.processInfo.physicalMemory >= 20_000_000_000
        let isVisionPro = !isMac && (PlatformDevice.hwModelString.hasPrefix("RealityDevice") || arch.contains(".n301"))
        let isHighRamIpad = !isMac && !isVisionPro && (family == .m1 || family == .m2 || family == .m4 || family == .m5 || family == .m6) && physGB >= 15.0
        let hasExpandedIpadMem = !isMac && !isVisionPro && (processMemoryCeilingGB >= 10.0 || (processMemoryCeilingGB <= 0 && isHighRamIpad))
        let ramBudget: HardwareRamBudget
        #if os(macOS)
        let minGB: Double = physGB < 10.0 ? 2.00 : 4.25
        let supportsResident = physGB >= 30.0
        let maxGB: Double
        if physGB >= 24.0 {
            maxGB = min(18.0, (physGB * 0.58 * 4.0).rounded(.down) / 4.0)
        } else if physGB < 10.0 {
            // 8 GB MacBook Neo (Apple A18 Pro): moeCacheMiB = (totalGB - 0.74) * 953.67 MiB.
            // 2.75 GB -> 1920 MiB SLRU (zero-swap sweet spot w/ 96 MTP slots + KV8); 3.00 GB -> 2176 MiB max.
            // >= 3.50 GB (2624+ MiB SLRU) triggers XNU swap thrashing alongside macOS WindowServer.
            maxGB = 3.00
        } else {
            maxGB = max(5.25, min(12.50, (physGB * 0.55 * 4.0).rounded(.down) / 4.0))
        }
        let recGB = supportsResident ? maxGB : (physGB < 10.0 ? 2.75 : min(maxGB, physGB >= 24.0 ? 12.0 : 8.0))
        let presets: [Double] = supportsResident
            ? [6.0, 8.0, 10.0, 12.0, maxGB]
            : (physGB < 10.0 ? [2.0, 2.25, 2.5, 2.75, 3.0] : (maxGB >= 12.0 ? [6.0, 8.0, 10.0, 12.0] : [5.0, 6.0, 8.0, 10.0]))
        ramBudget = HardwareRamBudget(
            minGB: minGB,
            recommendedGB: recGB,
            maxGB: maxGB,
            presetsGB: presets.filter { $0 <= maxGB },
            usesZeroCopyMmapMoe: usesZeroCopyMmap,
            supportsHardwiredResident: supportsResident
        )
        #else
        let minGB: Double
        let maxGB: Double
        let recGB: Double
        let rawPresets: [Double]
        if hasExpandedIpadMem {
            // 16 GB+ M-series iPad Pro (iPadOS extended memory ceiling ~17 GB; Metal single-buffer cap 8 GiB):
            // 7.50 GB (~6.0 GiB SLRU) stays at 0 MB XNU compression (66% wired, 98-99.4% SLRU hit rate);
            // 9.25 GB (~7.8 GiB SLRU) stays safely under Metal's 8 GiB maxBufferLength limit.
            minGB = 5.0
            maxGB = 9.25
            recGB = 7.50
            rawPresets = [5.75, 7.5, 8.5, 9.25]
        } else if isVisionPro {
            // Apple Vision Pro (16 GB unified RAM, ~6.44 GB iPad-compat app ceiling because visionOS reserves
            // ~10 GB for passthrough/compositing/R1): 5.00 GB (~4.0 GiB SLRU, 93% hit rate) jumps decode +48%
            // from 12.4 -> 18.4 tok/s on M2 h14g.n301 with ~1.6 GB headroom and zero critical pressure trims.
            minGB = 3.50
            maxGB = 5.25
            recGB = 5.00
            rawPresets = [3.75, 4.5, 5.0, 5.25]
        } else {
            minGB = physGB < 10.0 ? 2.75 : 4.25
            let isGameMode = processMemoryCeilingGB >= 7.5
            if physGB >= 15.0 && isGameMode {
                let gmCap = ((processMemoryCeilingGB - 1.30) * 4.0).rounded(.down) / 4.0
                maxGB = max(5.75, min(7.25, gmCap))
            } else if physGB >= 15.0 {
                maxGB = 7.25
            } else if physGB < 10.0 {
                // Measured on 8 GB iPhone 15 Pro Max (A17 Pro): 2.75 GB (1920 MiB SLRU, compensated -128 MiB for
                // 65.6 MB HEAD1B) delivers 11.21 t/s warm c11 & 13.29 t/s tetris with zero XNU compressor spikes;
                // 3072 MiB SLRU (~4.25 GB) hits 3.5 GB compression thrashing (1.8 t/s).
                maxGB = 3.75
            } else {
                maxGB = max(4.25, min(5.75, (physGB * 0.53 * 4.0).rounded(.down) / 4.0))
            }
            if physGB >= 15.0 {
                recGB = min(maxGB, 5.75)
            } else if physGB < 10.0 {
                recGB = min(maxGB, 2.75)
            } else {
                recGB = min(maxGB, 5.25)
            }
            if maxGB < 4.0 {
                rawPresets = [2.75, 3.0, 3.25, 3.75]
            } else if maxGB >= 7.0 {
                rawPresets = [5.0, 5.75, 6.5, 7.25]
            } else {
                rawPresets = [4.5, 5.0, 5.25, 5.75]
            }
        }
        ramBudget = HardwareRamBudget(
            minGB: minGB,
            recommendedGB: recGB,
            maxGB: maxGB,
            presetsGB: rawPresets.filter { $0 <= maxGB },
            usesZeroCopyMmapMoe: false,
            supportsHardwiredResident: false
        )
        #endif

        // 6. Selectable context options
        let contexts: [Int]
        #if os(macOS)
        var opts = [8192, 16384, 32768, 49152, 65536]
        if physGB >= 22.0 { opts.append(98304) }
        // 128K: KV8 footprint is lazy mmap (11.17 KiB/tok) and shares RAM with SLRU above 16K,
        // so a 16 GB Mac can select 131072 as long as KV8 is used (FP16 would floor the SLRU keep ratio).
        if physGB >= 15.0 { opts.append(131072) }
        // 256K: opt-in (Q4H_ALLOW_256K=1). With the compact indexer raw prefix release
        // (MADV_FREE_REUSABLE in the engine) the extra indexer history is not held resident.
        if physGB >= 15.0 && ProcessInfo.processInfo.environment["Q4H_ALLOW_256K"] == "1" {
            opts.append(262144)
        }
        contexts = opts
        #else
        if hasExpandedIpadMem {
            contexts = [8192, 16384, 32768, 49152, 65536, 98304]
        } else {
            contexts = [8192, 16384, 32768, 49152, 65536]
        }
        #endif

        // 7. Default speculative expert prefetch:
        //    - All-resident mmap Macs: 0 (Off, 100% resident)
        //    - 16 GB+ iPads (98-99.5% warm SLRU): 1 (D1 Adaptive — fastest cold, shuts off warm for zero penalty!)
        //    - 8-12 GB iPhones/iPads: 2 (D1 Always 82%)
        let defaultPrefetch: Int = usesZeroCopyMmap ? 0 : (hasExpandedIpadMem ? 1 : 2)
        let defaultMtp: Int = (isMac && ramBudget.supportsHardwiredResident && (arch == "h15c" || arch == "h15d" || arch == "h14c" || arch == "h14d" || arch == "h13c" || arch == "h13d" || family == .m4 || family == .m6 || family == .m5)) ? 7 : 5

        return HardwareProfile(
            archRaw: arch,
            family: family,
            displayName: displayName,
            isSupported: isSupported,
            isMac: isMac,
            hasMetalNax: hasNax,
            physicalRamGB: physGB,
            isLowPowerMode: lpm,
            aneArchTag: aneArchTag,
            aneBondedMode: aneBondedMode,
            isSingleAne: isSingleAne,
            usesZeroAne: usesZeroAne,
            usesShExpOnlyAne: usesShExpOnlyAne,
            defaultAneGdnLayers: defaultAneGdnLayers,
            expectedAneBundles: expectedAneBundles,
            defaultGpuDecodeShared: defaultGpuDecodeShared,
            autoStreamZeroLayerP128Prefill: autoStreamZeroLayerP128Prefill,
            defaultPreemptPrefetchMode: defaultPrefetch,
            defaultSpinUs: (lpm || (isMac && family == .a18)) ? 0 : 1500,
            defaultMtpDrafts: defaultMtp,
            ramBudget: ramBudget,
            selectableContextOptions: contexts
        )
    }
}
