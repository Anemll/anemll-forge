// Qwen4VisionEncoder.swift — Native CoreAI ANE Vision Adapter for Qwen4-35B-A3B
//
// Runs the 27-layer ViT + 2x2 Spatial Merger (3 universal CoreAI INT8 ANE chunks:
//   vis_blk_00_08.aimodel, vis_blk_09_17.aimodel, vis_blk_18_26_merger.aimodel)
// with dynamic aspect ratio support via fixed-shape masked ANE buckets (n256, n576, n1024).
//
// Matches HF Qwen4-35B-A3B / ds4 / export_qwen4_vision_coreai.py bit-for-bit:
//   - Smart-resize to multiples of 32 (patch=16 x merge=2)
//   - Pixel normalization (rgb / 255 - 0.5) / 0.5
//   - 2x2 merge-window patch order [by, bx, my, mx, c, py, px]
//   - Bilinear align_corners 2D learned pos_embed from vis_pos_embed.f16 (48x48 x 1152)
//   - 2D Vision RoPE (theta=10000, half_hd=36 = 18 row + 18 col)
//   - Additive mask (0 valid, -1e4 pad) so padded patches contribute 0 attention weight
//   - Enforces MPSGRAPH_ANE_BONDED_COMPILE_MODE (2 on H18/H19p, 1 on H17/H18p)

import Accelerate
import CoreAI
import CoreGraphics
import Darwin
import Foundation
import ImageIO
import Metal

public struct Qwen4VisionManifest: Codable, Sendable {
    public struct ChunkMeta: Codable, Sendable {
        public let name: String
        public let size_mb: Double?
        public let layers: [Int]?
        public let with_patch: Bool?
        public let with_merger: Bool?
    }
    public let schema: String
    public let model: String
    public let quant: String
    public let buckets: [Int]
    public let patch_size: Int
    public let merge_size: Int
    public let pos_side: Int
    public let hidden_size: Int
    public let out_hidden_size: Int
    public let pos_embed_file: String
    public let chunks: [ChunkMeta]
}

public struct Qwen4EncodedImage: Sendable {
    /// Merged visual token grid dimensions (gridH * gridW == tokenCount).
    public let gridH: Int
    public let gridW: Int
    /// Number of `<|image_pad|>` tokens (`gridH * gridW`).
    public let tokenCount: Int
    /// Resized pixel dimensions fed to ViT (multiples of 32).
    public let resizedWidth: Int
    public let resizedHeight: Int
    /// Fixed ANE bucket used (256, 576, or 1024 patches).
    public let bucketPatches: Int
    /// Row-major `[tokenCount, 2048]` FP32 embeddings ready for `q4h_m4_add_vision_span`.
    public let embeddings: [Float]
    /// Total encode time in milliseconds (preprocess + 3 ANE chunks).
    public let encodeMs: Double
}

public enum Qwen4VisionError: LocalizedError {
    case visionBundleNotInstalled(String)
    case invalidManifest(String)
    case imageDecodeFailed
    case imageResizeFailed
    case missingPosEmbed(String)
    case metalUnavailable
    case missingFunction(String)
    case executionFailed(String)

    public var errorDescription: String? {
        switch self {
        case .visionBundleNotInstalled(let d):
            return "Vision adapter not installed at \(d). Download or copy ane_universal_vision_int8/ first."
        case .invalidManifest(let msg):
            return "Invalid vision_manifest.json: \(msg)"
        case .imageDecodeFailed:
            return "Could not decode attached image data."
        case .imageResizeFailed:
            return "Failed to resize image for Qwen4 Vision Encoder."
        case .missingPosEmbed(let p):
            return "Missing vis_pos_embed.f16 at \(p)"
        case .metalUnavailable:
            return "Metal device or command queue unavailable."
        case .missingFunction(let f):
            return "Vision CoreAI bundle missing function '\(f)'."
        case .executionFailed(let msg):
            return "CoreAI Vision Encoder failed: \(msg)"
        }
    }
}

/// Native CoreAI ANE Vision Encoder for Qwen4-35B-A3B.
public final class Qwen4VisionEncoder: @unchecked Sendable {
    public static let visionStartTokenId: Int32 = 248053 // <|vision_start|>
    public static let visionEndTokenId: Int32   = 248054 // <|vision_end|>
    public static let imagePadTokenId: Int32    = 248056 // <|image_pad|>

    private static let patchSize  = 16
    private static let mergeSize  = 2
    private static let factor     = 32 // patchSize * mergeSize
    private static let patchDim   = 768 // 3 * 16 * 16
    private static let hiddenDim  = 1152
    private static let outDim     = 2048
    private static let posSide    = 48
    private static let halfHeadD  = 36
    private static let ropeTheta  = 10000.0

    public static let chunkFileNames = [
        "vis_blk_00_08.aimodel",
        "vis_blk_09_17.aimodel",
        "vis_blk_18_26_merger.aimodel",
    ]
    public static let posEmbedFileName = "vis_pos_embed.f16"
    public static let manifestFileName = "vision_manifest.json"

    private struct BucketBuffers {
        let dPatch: NDArrayDescriptor
        let dPos: NDArrayDescriptor
        let dCos0: NDArrayDescriptor
        let dSin0: NDArrayDescriptor
        let dMask0: NDArrayDescriptor
        let dH0: NDArrayDescriptor
        let dX1: NDArrayDescriptor
        let dCos1: NDArrayDescriptor
        let dSin1: NDArrayDescriptor
        let dMask1: NDArrayDescriptor
        let dH1: NDArrayDescriptor
        let dX2: NDArrayDescriptor
        let dCos2: NDArrayDescriptor
        let dSin2: NDArrayDescriptor
        let dMask2: NDArrayDescriptor
        let dOut: NDArrayDescriptor

        let bPatch: MTLBuffer
        let bPos: MTLBuffer
        let bCos: MTLBuffer
        let bSin: MTLBuffer
        let bMask: MTLBuffer
        let bH0: MTLBuffer
        let bH1: MTLBuffer
        let bOut: MTLBuffer
    }

    private struct CachedGridTensors {
        let gh: Int
        let gw: Int
        let nBucket: Int
        let posF16: [UInt16]
        let cosF16: [UInt16]
        let sinF16: [UInt16]
        let maskF16: [UInt16]
    }

    private static let byteToF16LUT: [UInt16] = {
        let scale: Float = 2.0 / 255.0
        return (0..<256).map { Float16(Float($0) * scale - 1.0).bitPattern }
    }()

    private let visionDir: URL
    private let manifest: Qwen4VisionManifest
    private let posEmbedF16: [UInt16] // [2304 * 1152]
    private let dev: MTLDevice
    private let queue: MTLCommandQueue
    private let sharedStream: ComputeStream
    private let keepLoaded: Bool
    private var cachedModels: [AIModel?] = [nil, nil, nil]
    private var cachedFunctions: [[String: InferenceFunction]] = [[:], [:], [:]]
    private var cachedBucketBuffers: [Int: BucketBuffers] = [:]
    private var cachedGrid: CachedGridTensors? = nil

    /// True if all 3 CoreAI vision chunks and `vis_pos_embed.f16` exist in `dir`.
    public static func isInstalled(at dir: URL) -> Bool {
        let fm = FileManager.default
        guard fm.fileExists(atPath: dir.appendingPathComponent(posEmbedFileName).path) else {
            return false
        }
        for name in chunkFileNames {
            let base = name.replacingOccurrences(of: ".aimodel", with: "")
            let pPkg = dir.appendingPathComponent(name).path
            let pCmp = dir.appendingPathComponent(base + ".aimodelc").path
            if !fm.fileExists(atPath: pPkg) && !fm.fileExists(atPath: pCmp) {
                return false
            }
        }
        return true
    }

    public static func resolveChunkURL(in dir: URL, index: Int) -> URL {
        let name = chunkFileNames[index]
        let base = name.replacingOccurrences(of: ".aimodel", with: "")
        let compiled = dir.appendingPathComponent(base + ".aimodelc")
        if FileManager.default.fileExists(atPath: compiled.path) {
            return compiled
        }
        return dir.appendingPathComponent(name)
    }

    /// Optimal CoreAI compute unit for the universal INT8 Vision Adapter.
    /// Runs natively on `.neuralEngine` across all supported chips (including Apple M1 `h13*` with
    /// `MPSGRAPH_ANE_BONDED_COMPILE_MODE=0`: 43 ms n256 / 129 ms n576 / 318 ms n1024 on M1 Max, cos=0.9996 vs GPU).
    /// Optional debug override: `Q4H_VISION_COMPUTE=gpu|cpu|ane`.
    public static var preferredComputeUnit: ComputeUnitKind {
        if let raw = getenv("Q4H_VISION_COMPUTE") {
            switch String(cString: raw).lowercased() {
            case "gpu": return .gpu
            case "cpu": return .cpu
            default:    return .neuralEngine
            }
        }
        return .neuralEngine
    }

    public static var specializationOptions: SpecializationOptions {
        SpecializationOptions(preferredComputeUnitKind: preferredComputeUnit)
    }

    public static var computeBackendLabel: String {
        switch preferredComputeUnit {
        case .gpu: return "Metal GPU"
        case .cpu: return "CPU"
        default:   return "Neural Engine"
        }
    }

    /// Precompiles all 3 CoreAI vision chunks into `AIModelCache` (called during startup or cache rebuild).
    public static func precompileBundles(
        at dir: URL,
        onProgress: ((Int, Int, String) -> Void)? = nil
    ) async throws {
        if CoreAICacheGuard.noCacheMutations { return }
        guard isInstalled(at: dir) else { return }
        setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", ModelWeightsManager.aneBondedMode, 1)
        let opts = specializationOptions
        let retryDelaysNs: [UInt64] = [250_000_000, 600_000_000, 1_200_000_000]
        for i in 0..<chunkFileNames.count {
            try Task.checkCancellation()
            let url = resolveChunkURL(in: dir, index: i)
            onProgress?(i, chunkFileNames.count, url.lastPathComponent)
            var ok = false
            var lastErr: Error? = nil
            for attempt in 0...retryDelaysNs.count {
                try Task.checkCancellation()
                if attempt > 0 {
                    let waitMs = retryDelaysNs[attempt - 1] / 1_000_000
                    CoreAIDebugLog.log("Qwen4Vision", "precompile RETRY \(url.lastPathComponent) attempt=\(attempt) sleep=\(waitMs)ms")
                    try? await Task.sleep(nanoseconds: retryDelaysNs[attempt - 1])
                    try Task.checkCancellation()
                }
                let t0 = CFAbsoluteTimeGetCurrent()
                do {
                    _ = try await AIModel.specialize(contentsOf: url, options: opts, cache: .default, cachePolicy: .default)
                    CoreAIDebugLog.log("Qwen4Vision", String(format: "precompile OK %@ attempt=%d elapsed=%.0fms", url.lastPathComponent, attempt, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0))
                    ok = true
                    break
                } catch let err {
                    if err is CancellationError || Task.isCancelled { throw err }
                    lastErr = err
                    CoreAIDebugLog.log("Qwen4Vision", String(format: "precompile FAIL %@ attempt=%d elapsed=%.0fms err=%@", url.lastPathComponent, attempt, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0, "\(err)"))
                }
            }
            if !ok {
                try Task.checkCancellation()
                CoreAIDebugLog.log("Qwen4Vision", "precompile PURGE_AND_RECOMPILE \(url.lastPathComponent) lastErr=\(String(describing: lastErr))")
                try? AIModelCache.default.deleteEntries(for: url)
                try? await Task.sleep(nanoseconds: 250_000_000)
                try Task.checkCancellation()
                let tRebuild = CFAbsoluteTimeGetCurrent()
                _ = try await AIModel.specialize(contentsOf: url, options: opts, cache: .default, cachePolicy: .default)
                CoreAIDebugLog.log("Qwen4Vision", String(format: "precompile POST_REBUILD_OK %@ elapsed=%.0fms", url.lastPathComponent, (CFAbsoluteTimeGetCurrent() - tRebuild) * 1000.0))
            }
        }
        onProgress?(chunkFileNames.count, chunkFileNames.count, "Vision \(computeBackendLabel) ready")
    }

    public init(visionDir: URL, device: MTLDevice? = nil, keepModelsResident: Bool? = nil) throws {
        guard Self.isInstalled(at: visionDir) else {
            throw Qwen4VisionError.visionBundleNotInstalled(visionDir.path)
        }
        guard let d = device ?? MTLCreateSystemDefaultDevice(),
              let q = d.makeCommandQueue() else {
            throw Qwen4VisionError.metalUnavailable
        }
        self.visionDir = visionDir
        self.dev = d
        self.queue = q
        self.sharedStream = ComputeStream(commandQueue: q)
        #if os(iOS)
        // Release each ~140-170 MB ANE chunk immediately after encode so steady-state iOS RAM stays 0 MB!
        self.keepLoaded = keepModelsResident ?? false
        #else
        self.keepLoaded = keepModelsResident ?? true
        #endif

        let mfURL = visionDir.appendingPathComponent(Self.manifestFileName)
        if let mfData = try? Data(contentsOf: mfURL),
           let decoded = try? JSONDecoder().decode(Qwen4VisionManifest.self, from: mfData) {
            self.manifest = decoded
        } else {
            self.manifest = Qwen4VisionManifest(
                schema: "qwen4_vision_coreai_v1",
                model: "Qwen4-35B-A3B",
                quant: "int8_per_channel",
                buckets: [256, 576, 1024],
                patch_size: Self.patchSize,
                merge_size: Self.mergeSize,
                pos_side: Self.posSide,
                hidden_size: Self.hiddenDim,
                out_hidden_size: Self.outDim,
                pos_embed_file: Self.posEmbedFileName,
                chunks: []
            )
        }

        let posURL = visionDir.appendingPathComponent(manifest.pos_embed_file)
        guard let posData = try? Data(contentsOf: posURL) else {
            throw Qwen4VisionError.missingPosEmbed(posURL.path)
        }
        let expectedElems = Self.posSide * Self.posSide * Self.hiddenDim
        guard posData.count >= expectedElems * 2 else {
            throw Qwen4VisionError.missingPosEmbed("Truncated \(posURL.lastPathComponent) (\(posData.count) B)")
        }
        self.posEmbedF16 = posData.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: UInt16.self).prefix(expectedElems))
        }
    }

    public func unloadCachedModels() {
        cachedModels = [nil, nil, nil]
        cachedFunctions = [[:], [:], [:]]
        cachedBucketBuffers.removeAll()
        cachedGrid = nil
    }

    // MARK: - Image Loading (EXIF Orientation Aware)

    /// Inspects EXIF-oriented pixel dimensions without decoding full pixel data (< 0.1 ms).
    private static func probeOrientedPixelSize(from data: Data) -> (width: Int, height: Int)? {
        guard let src = CGImageSourceCreateWithData(data as CFData, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let pw = props[kCGImagePropertyPixelWidth] as? Int,
              let ph = props[kCGImagePropertyPixelHeight] as? Int,
              pw > 0, ph > 0 else {
            return nil
        }
        let orient = (props[kCGImagePropertyOrientation] as? Int) ?? 1
        // Orientations 5..8 transpose width and height (90°/270° rotations).
        if orient >= 5 && orient <= 8 {
            return (ph, pw)
        }
        return (pw, ph)
    }

    /// Decodes JPEG/PNG/HEIC/WebP image data into an upright `CGImage` (applying EXIF orientation).
    public static func loadCGImage(from data: Data, maxPixelHint: Int = 2048) -> CGImage? {
        guard let src = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelHint,
        ]
        if let oriented = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) {
            return oriented
        }
        return CGImageSourceCreateImageAtIndex(src, 0, nil)
    }

    // MARK: - Exact Qwen4 Smart-Resize & Preprocessing (Public for Unit Tests)

    /// Exact HF Qwen2VL / Qwen4 smart-resize to multiples of 32 fitting within `maxBucketPatches`.
    public static func smartResize(
        width: Int,
        height: Int,
        minTokens: Int = 64,
        maxTokens: Int = 256,
        maxBucketPatches: Int = 1024
    ) -> (width: Int, height: Int) {
        let w = max(1, width)
        let h = max(1, height)
        let f = Double(factor) // 32.0
        let maxTokCap = min(maxTokens, maxBucketPatches / 4)
        let minPixels = Double(minTokens * factor * factor)
        let maxPixels = Double(maxTokCap * factor * factor)

        var hBar = max(factor, Int((Double(h) / f).rounded()) * factor)
        var wBar = max(factor, Int((Double(w) / f).rounded()) * factor)

        if Double(hBar * wBar) > maxPixels {
            let beta = sqrt(Double(h * w) / maxPixels)
            hBar = max(factor, Int(floor(Double(h) / beta / f)) * factor)
            wBar = max(factor, Int(floor(Double(w) / beta / f)) * factor)
        } else if Double(hBar * wBar) < minPixels {
            let beta = sqrt(minPixels / Double(h * w))
            hBar = max(factor, Int(ceil(Double(h) * beta / f)) * factor)
            wBar = max(factor, Int(ceil(Double(w) * beta / f)) * factor)
        }

        // Strict guarantee that resized patch count never exceeds maxBucketPatches.
        while (hBar / patchSize) * (wBar / patchSize) > maxBucketPatches {
            if hBar >= wBar && hBar > factor {
                hBar -= factor
            } else if wBar > factor {
                wBar -= factor
            } else {
                break
            }
        }
        return (wBar, hBar)
    }

    /// Picks the smallest supported ANE bucket (`[256, 576, 1024]`) >= `nPatches`.
    public static func selectBucket(nPatches: Int, buckets: [Int]) -> Int {
        let sorted = buckets.sorted()
        for b in sorted where b >= nPatches {
            return b
        }
        return sorted.last ?? 1024
    }

    /// Resizes `cgImage` to `(dstW, dstH)` RGBA8888 (sRGB, premultipliedLast stripped/unpremultiplied) using Accelerate high-quality resampling.
    private static func resizeToRGBA8(_ cgImage: CGImage, dstW: Int, dstH: Int) throws -> [UInt8] {
        let srcW = cgImage.width
        let srcH = cgImage.height
        let colorSpace = CGColorSpaceCreateDeviceRGB()

        // First render source CGImage into a canonical RGBA8888 buffer (noneSkipLast -> unpremultiplied RGB bytes!).
        var srcBytes = [UInt8](repeating: 0, count: srcW * srcH * 4)
        let bitmapInfo = CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        let drewSrc = srcBytes.withUnsafeMutableBytes { raw -> Bool in
            guard let ctx = CGContext(
                data: raw.baseAddress,
                width: srcW,
                height: srcH,
                bitsPerComponent: 8,
                bytesPerRow: srcW * 4,
                space: colorSpace,
                bitmapInfo: bitmapInfo
            ) else { return false }
            ctx.interpolationQuality = .high
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: srcW, height: srcH))
            return true
        }
        guard drewSrc else { throw Qwen4VisionError.imageResizeFailed }
        if srcW == dstW && srcH == dstH {
            return srcBytes
        }

        var dstBytes = [UInt8](repeating: 0, count: dstW * dstH * 4)
        let err: vImage_Error = srcBytes.withUnsafeMutableBytes { sRaw in
            dstBytes.withUnsafeMutableBytes { dRaw in
                var sBuf = vImage_Buffer(
                    data: sRaw.baseAddress!,
                    height: vImagePixelCount(srcH),
                    width: vImagePixelCount(srcW),
                    rowBytes: srcW * 4
                )
                var dBuf = vImage_Buffer(
                    data: dRaw.baseAddress!,
                    height: vImagePixelCount(dstH),
                    width: vImagePixelCount(dstW),
                    rowBytes: dstW * 4
                )
                return vImageScale_ARGB8888(&sBuf, &dBuf, nil, vImage_Flags(kvImageHighQualityResampling))
            }
        }
        guard err == kvImageNoError else { throw Qwen4VisionError.imageResizeFailed }
        return dstBytes
    }

    /// Packs RGBA8888 `(W, H)` pixels into `[768, nBucket]` FP16 in exact 2x2 merge-window patch order.
    public static func packPatchesF16(
        rgba: [UInt8],
        width: Int,
        height: Int,
        nBucket: Int
    ) -> [UInt16] {
        let gh = height / patchSize
        let gw = width / patchSize
        let mH = gh / mergeSize
        let mW = gw / mergeSize
        var out = [UInt16](repeating: 0, count: patchDim * nBucket)
        let lut = byteToF16LUT
        let planeG = 256 * nBucket
        let planeB = 512 * nBucket

        rgba.withUnsafeBufferPointer { srcBuf in
            guard let src = srcBuf.baseAddress else { return }
            lut.withUnsafeBufferPointer { lutBuf in
                guard let lutP = lutBuf.baseAddress else { return }
                out.withUnsafeMutableBufferPointer { dstBuf in
                    guard let dst = dstBuf.baseAddress else { return }
                    let pStride = mergeSize * mergeSize
                    let workRow: (Int) -> Void = { by in
                        var pIdx = by * mW * pStride
                        for bx in 0..<mW {
                            for my in 0..<mergeSize {
                                let py0 = (by * mergeSize + my) * patchSize
                                for mx in 0..<mergeSize {
                                    let px0 = (bx * mergeSize + mx) * patchSize
                                    var spatialOff = pIdx
                                    for dy in 0..<patchSize {
                                        var pixOff = ((py0 + dy) * width + px0) * 4
                                        for _ in 0..<patchSize {
                                            dst[spatialOff]          = lutP[Int(src[pixOff])]
                                            dst[spatialOff + planeG] = lutP[Int(src[pixOff + 1])]
                                            dst[spatialOff + planeB] = lutP[Int(src[pixOff + 2])]
                                            pixOff += 4
                                            spatialOff += nBucket
                                        }
                                    }
                                    pIdx += 1
                                }
                            }
                        }
                    }
                    if mH >= 4 {
                        DispatchQueue.concurrentPerform(iterations: mH, execute: workRow)
                    } else {
                        for by in 0..<mH { workRow(by) }
                    }
                }
            }
        }
        return out
    }

    /// Bilinearly interpolates 48x48 learned pos_embed into `[1152, nBucket]` FP16 in 2x2 merge-window order.
    public static func buildPosEmbedF16(
        posTableF16: [UInt16],
        gridPatchH gh: Int,
        gridPatchW gw: Int,
        nBucket: Int
    ) -> [UInt16] {
        let S = posSide
        let D = hiddenDim
        let mH = gh / mergeSize
        let mW = gw / mergeSize
        let nValid = gh * gw
        var out = [UInt16](repeating: 0, count: D * nBucket)
        guard nValid > 0 else { return out }

        var w00Arr = [Float](repeating: 0, count: nValid)
        var w01Arr = [Float](repeating: 0, count: nValid)
        var w10Arr = [Float](repeating: 0, count: nValid)
        var w11Arr = [Float](repeating: 0, count: nValid)
        var o00Arr = [Int](repeating: 0, count: nValid)
        var o01Arr = [Int](repeating: 0, count: nValid)
        var o10Arr = [Int](repeating: 0, count: nValid)
        var o11Arr = [Int](repeating: 0, count: nValid)

        var pIdx = 0
        for by in 0..<mH {
            for bx in 0..<mW {
                for my in 0..<mergeSize {
                    let r = by * mergeSize + my
                    let yf = gh > 1 ? Float(r) * Float(S - 1) / Float(gh - 1) : 0.0
                    let r0 = min(Int(floor(yf)), S - 1)
                    let r1 = min(r0 + 1, S - 1)
                    let dh = yf - Float(r0)

                    for mx in 0..<mergeSize {
                        let c = bx * mergeSize + mx
                        let xf = gw > 1 ? Float(c) * Float(S - 1) / Float(gw - 1) : 0.0
                        let c0 = min(Int(floor(xf)), S - 1)
                        let c1 = min(c0 + 1, S - 1)
                        let dw = xf - Float(c0)

                        w00Arr[pIdx] = (1.0 - dh) * (1.0 - dw)
                        w01Arr[pIdx] = (1.0 - dh) * dw
                        w10Arr[pIdx] = dh * (1.0 - dw)
                        w11Arr[pIdx] = dh * dw
                        o00Arr[pIdx] = (r0 * S + c0) * D
                        o01Arr[pIdx] = (r0 * S + c1) * D
                        o10Arr[pIdx] = (r1 * S + c0) * D
                        o11Arr[pIdx] = (r1 * S + c1) * D
                        pIdx += 1
                    }
                }
            }
        }

        // Write contiguously along pIdx for each channel block in parallel across P-cores.
        let chunkD = 64
        let nChunks = (D + chunkD - 1) / chunkD
        posTableF16.withUnsafeBufferPointer { tblBuf in
            guard let tbl = tblBuf.baseAddress else { return }
            out.withUnsafeMutableBufferPointer { dstBuf in
                guard let dst = dstBuf.baseAddress else { return }
                w00Arr.withUnsafeBufferPointer { pW00 in
                w01Arr.withUnsafeBufferPointer { pW01 in
                w10Arr.withUnsafeBufferPointer { pW10 in
                w11Arr.withUnsafeBufferPointer { pW11 in
                o00Arr.withUnsafeBufferPointer { pO00 in
                o01Arr.withUnsafeBufferPointer { pO01 in
                o10Arr.withUnsafeBufferPointer { pO10 in
                o11Arr.withUnsafeBufferPointer { pO11 in
                    let w00 = pW00.baseAddress!, w01 = pW01.baseAddress!
                    let w10 = pW10.baseAddress!, w11 = pW11.baseAddress!
                    let o00 = pO00.baseAddress!, o01 = pO01.baseAddress!
                    let o10 = pO10.baseAddress!, o11 = pO11.baseAddress!
                    DispatchQueue.concurrentPerform(iterations: nChunks) { ci in
                        let dStart = ci * chunkD
                        let dEnd = min(dStart + chunkD, D)
                        for d in dStart..<dEnd {
                            let rowDst = dst.advanced(by: d * nBucket)
                            for p in 0..<nValid {
                                let v = w00[p] * Float(Float16(bitPattern: tbl[o00[p] + d]))
                                      + w01[p] * Float(Float16(bitPattern: tbl[o01[p] + d]))
                                      + w10[p] * Float(Float16(bitPattern: tbl[o10[p] + d]))
                                      + w11[p] * Float(Float16(bitPattern: tbl[o11[p] + d]))
                                rowDst[p] = Float16(v).bitPattern
                            }
                        }
                    }
                }}}}}}}}
            }
        }
        return out
    }

    /// Builds 2D Vision RoPE `(cos, sin)` `[36, nBucket]` FP16 + `attn_mask` `[nBucket]` FP16.
    public static func buildRope2DAndMaskF16(
        gridPatchH gh: Int,
        gridPatchW gw: Int,
        nBucket: Int
    ) -> (cos: [UInt16], sin: [UInt16], mask: [UInt16]) {
        let halfD = halfHeadD // 36
        let qD = halfD / 2    // 18
        var invFreq = [Double](repeating: 0.0, count: qD)
        for k in 0..<qD {
            invFreq[k] = 1.0 / pow(ropeTheta, Double(2 * k) / Double(halfD))
        }

        let oneF16 = Float16(1.0).bitPattern
        let zeroF16: UInt16 = 0
        let negMaskF16 = Float16(-10000.0).bitPattern

        var cosArr = [UInt16](repeating: oneF16, count: halfD * nBucket)
        var sinArr = [UInt16](repeating: zeroF16, count: halfD * nBucket)
        var maskArr = [UInt16](repeating: negMaskF16, count: nBucket)

        let mH = gh / mergeSize
        let mW = gw / mergeSize
        var pIdx = 0
        for by in 0..<mH {
            for bx in 0..<mW {
                for my in 0..<mergeSize {
                    let r = Double(by * mergeSize + my)
                    for mx in 0..<mergeSize {
                        let c = Double(bx * mergeSize + mx)
                        maskArr[pIdx] = zeroF16
                        for k in 0..<qD {
                            let angR = r * invFreq[k]
                            cosArr[k * nBucket + pIdx] = Float16(cos(angR)).bitPattern
                            sinArr[k * nBucket + pIdx] = Float16(sin(angR)).bitPattern
                            let angC = c * invFreq[k]
                            cosArr[(qD + k) * nBucket + pIdx] = Float16(cos(angC)).bitPattern
                            sinArr[(qD + k) * nBucket + pIdx] = Float16(sin(angC)).bitPattern
                        }
                        pIdx += 1
                    }
                }
            }
        }
        return (cosArr, sinArr, maskArr)
    }

    // MARK: - CoreAI ANE Buffer Helpers

    private func allocBuf(desc nd: NDArrayDescriptor) -> MTLBuffer {
        let shape = nd.shape
        let st = nd.preferredStrides
        let es = 2 // FP16
        let stridedTotal = (!shape.isEmpty && !st.isEmpty) ? (shape[0] * st[0] * es) : 0
        let alloc = ((max(nd.minimumByteCount, stridedTotal, 64) + 16383) & ~16383)
        let buf = dev.makeBuffer(length: alloc, options: .storageModeShared)!
        memset(buf.contents(), 0, alloc)
        return buf
    }

    private func writeF16Tensor(_ buf: MTLBuffer, desc nd: NDArrayDescriptor, src: [UInt16]) {
        let dst = buf.contents().assumingMemoryBound(to: UInt16.self)
        let shape = nd.shape
        let st = nd.preferredStrides
        if shape.count == 4 {
            let C = shape[1], H = shape[2], W = shape[3]
            var idx = 0
            for c in 0..<C {
                for h in 0..<H {
                    let rowOff = c * st[1] + h * st[2]
                    if st[3] == 1 {
                        src.withUnsafeBufferPointer { sp in
                            _ = memcpy(dst.advanced(by: rowOff), sp.baseAddress!.advanced(by: idx), W * 2)
                        }
                        idx += W
                    } else {
                        for w in 0..<W {
                            dst[rowOff + w * st[3]] = src[idx]
                            idx += 1
                        }
                    }
                }
            }
        } else {
            src.withUnsafeBufferPointer { sp in
                _ = memcpy(dst, sp.baseAddress!, src.count * 2)
            }
        }
    }

    private func descIn(_ fn: InferenceFunction, _ name: String) throws -> NDArrayDescriptor {
        guard let v = fn.descriptor.inputDescriptor(of: name), case .ndArray(let nd) = v else {
            throw Qwen4VisionError.executionFailed("Missing input descriptor '\(name)'")
        }
        return nd
    }

    private func descOut(_ fn: InferenceFunction, _ name: String) throws -> NDArrayDescriptor {
        guard let v = fn.descriptor.outputDescriptor(of: name), case .ndArray(let nd) = v else {
            throw Qwen4VisionError.executionFailed("Missing output descriptor '\(name)'")
        }
        return nd
    }

    private func loadChunkModel(_ index: Int, forceReload: Bool = false) async throws -> AIModel {
        if CoreAICacheGuard.noCacheMutations {
            throw Qwen4VisionError.executionFailed("-no_cache_mutations forbids CoreAI Vision model loading")
        }
        if !forceReload, keepLoaded, let m = cachedModels[index] {
            return m
        }
        setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", ModelWeightsManager.aneBondedMode, 1)
        let opts = Self.specializationOptions
        let url = Self.resolveChunkURL(in: visionDir, index: index)
        let m = try await AIModel(contentsOf: url, options: opts)
        if keepLoaded {
            cachedModels[index] = m
        }
        return m
    }

    private func loadChunkFunction(_ index: Int, fnName: String) async throws -> (AIModel, InferenceFunction) {
        if CoreAICacheGuard.noCacheMutations {
            throw Qwen4VisionError.executionFailed("-no_cache_mutations forbids CoreAI Vision model loading/cache mutation")
        }
        if keepLoaded, let m = cachedModels[index], let fn = cachedFunctions[index][fnName] {
            return (m, fn)
        }
        let url = Self.resolveChunkURL(in: visionDir, index: index)
        let opts = Self.specializationOptions
        let retryDelaysNs: [UInt64] = [250_000_000, 600_000_000, 1_200_000_000]
        var lastErr: Error? = nil

        for attempt in 0...retryDelaysNs.count {
            try Task.checkCancellation()
            if attempt > 0 {
                let waitMs = retryDelaysNs[attempt - 1] / 1_000_000
                CoreAIDebugLog.log("Qwen4Vision", "loadChunkFunction RETRY chunk\(index):\(fnName) attempt=\(attempt) sleep=\(waitMs)ms")
                try? await Task.sleep(nanoseconds: retryDelaysNs[attempt - 1])
                try Task.checkCancellation()
            }
            let t0 = CFAbsoluteTimeGetCurrent()
            do {
                let m = try await loadChunkModel(index, forceReload: attempt > 0)
                guard let fn = try m.loadFunction(named: fnName) else {
                    throw Qwen4VisionError.missingFunction("chunk\(index):\(fnName)")
                }
                if keepLoaded { cachedFunctions[index][fnName] = fn }
                CoreAIDebugLog.log("Qwen4Vision", String(format: "loadChunkFunction OK chunk%d:%@ attempt=%d elapsed=%.0fms", index, fnName, attempt, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0))
                return (m, fn)
            } catch let err {
                if err is CancellationError || Task.isCancelled { throw err }
                lastErr = err
                cachedModels[index] = nil
                cachedFunctions[index].removeAll()
                CoreAIDebugLog.log("Qwen4Vision", String(format: "loadChunkFunction FAIL chunk%d:%@ attempt=%d elapsed=%.0fms err=%@", index, fnName, attempt, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0, "\(err)"))
            }
        }

        // All backoff retries exhausted: purge ONLY this vision chunk's stale cache entry & recompile cleanly.
        try Task.checkCancellation()
        cachedModels[index] = nil
        cachedFunctions[index].removeAll()
        CoreAIDebugLog.log("Qwen4Vision", "loadChunkFunction PURGE_AND_RECOMPILE chunk\(index):\(fnName) lastErr=\(String(describing: lastErr))")
        try? AIModelCache.default.deleteEntries(for: url)
        try? await Task.sleep(nanoseconds: 250_000_000)
        try Task.checkCancellation()
        setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", ModelWeightsManager.aneBondedMode, 1)
        let tRebuild = CFAbsoluteTimeGetCurrent()
        let m = try await AIModel(contentsOf: url, options: opts)
        guard let fn = try m.loadFunction(named: fnName) else {
            throw Qwen4VisionError.missingFunction("chunk\(index):\(fnName)")
        }
        if keepLoaded {
            cachedModels[index] = m
            cachedFunctions[index][fnName] = fn
        }
        CoreAIDebugLog.log("Qwen4Vision", String(format: "loadChunkFunction POST_REBUILD_OK chunk%d:%@ elapsed=%.0fms", index, fnName, (CFAbsoluteTimeGetCurrent() - tRebuild) * 1000.0))
        return (m, fn)
    }

    private func getOrBuildGridTensors(gh: Int, gw: Int, nBucket: Int) -> CachedGridTensors {
        if let g = cachedGrid, g.gh == gh && g.gw == gw && g.nBucket == nBucket {
            return g
        }
        let posF16 = Self.buildPosEmbedF16(posTableF16: posEmbedF16, gridPatchH: gh, gridPatchW: gw, nBucket: nBucket)
        let (cosF16, sinF16, maskF16) = Self.buildRope2DAndMaskF16(gridPatchH: gh, gridPatchW: gw, nBucket: nBucket)
        let grid = CachedGridTensors(gh: gh, gw: gw, nBucket: nBucket, posF16: posF16, cosF16: cosF16, sinF16: sinF16, maskF16: maskF16)
        cachedGrid = grid
        return grid
    }

    private func getOrAllocBucketBuffers(
        nBucket: Int,
        fn0: InferenceFunction,
        fn1: InferenceFunction,
        fn2: InferenceFunction
    ) throws -> BucketBuffers {
        if let cached = cachedBucketBuffers[nBucket] {
            return cached
        }
        let dPatch = try descIn(fn0, "patches")
        let dPos   = try descIn(fn0, "pos_emb")
        let dCos0  = try descIn(fn0, "cos_2d")
        let dSin0  = try descIn(fn0, "sin_2d")
        let dMask0 = try descIn(fn0, "attn_mask")
        let dH0    = try descOut(fn0, "x_out")
        let dX1    = try descIn(fn1, "x")
        let dCos1  = try descIn(fn1, "cos_2d")
        let dSin1  = try descIn(fn1, "sin_2d")
        let dMask1 = try descIn(fn1, "attn_mask")
        let dH1    = try descOut(fn1, "x_out")
        let dX2    = try descIn(fn2, "x")
        let dCos2  = try descIn(fn2, "cos_2d")
        let dSin2  = try descIn(fn2, "sin_2d")
        let dMask2 = try descIn(fn2, "attn_mask")
        let dOut   = try descOut(fn2, "emb_out")

        let bufs = BucketBuffers(
            dPatch: dPatch, dPos: dPos, dCos0: dCos0, dSin0: dSin0, dMask0: dMask0, dH0: dH0,
            dX1: dX1, dCos1: dCos1, dSin1: dSin1, dMask1: dMask1, dH1: dH1,
            dX2: dX2, dCos2: dCos2, dSin2: dSin2, dMask2: dMask2, dOut: dOut,
            bPatch: allocBuf(desc: dPatch),
            bPos:   allocBuf(desc: dPos),
            bCos:   allocBuf(desc: dCos0),
            bSin:   allocBuf(desc: dSin0),
            bMask:  allocBuf(desc: dMask0),
            bH0:    allocBuf(desc: dH0),
            bH1:    allocBuf(desc: dH1),
            bOut:   allocBuf(desc: dOut)
        )
        cachedBucketBuffers[nBucket] = bufs
        return bufs
    }

    // MARK: - Main Encode Entry Point

    /// Encodes raw image bytes (JPEG/PNG/HEIC) through the 3-chunk CoreAI ANE ViT + Merger.
    public func encodeImageData(
        _ data: Data,
        maxTokens: Int = 256,
        onStatus: (@Sendable (String) -> Void)? = nil
    ) async throws -> Qwen4EncodedImage {
        // Probe image dimensions from header to avoid decoding 12MP photos at full res before smartResize.
        // Use 2x oversampling cap (min 1024) so ImageIO hardware DCT downscale stays crisp for small OCR text.
        let maxBucket = manifest.buckets.max() ?? 1024
        let decodeHint: Int
        if let sz = Self.probeOrientedPixelSize(from: data) {
            let (rw, rh) = Self.smartResize(width: sz.width, height: sz.height, minTokens: 64, maxTokens: maxTokens, maxBucketPatches: maxBucket)
            decodeHint = max(1024, min(2048, max(rw, rh) * 2))
        } else {
            decodeHint = 1536
        }
        guard let cg = Self.loadCGImage(from: data, maxPixelHint: decodeHint) else {
            throw Qwen4VisionError.imageDecodeFailed
        }
        return try await encode(cgImage: cg, maxTokens: maxTokens, onStatus: onStatus)
    }

    /// Encodes a `CGImage` through the 3-chunk CoreAI ANE ViT + 2x2 Spatial Merger.
    public func encode(
        cgImage: CGImage,
        maxTokens: Int = 256,
        onStatus: (@Sendable (String) -> Void)? = nil
    ) async throws -> Qwen4EncodedImage {
        let t0 = CFAbsoluteTimeGetCurrent()
        let maxBucket = manifest.buckets.max() ?? 1024
        let (rw, rh) = Self.smartResize(
            width: cgImage.width,
            height: cgImage.height,
            minTokens: 64,
            maxTokens: maxTokens,
            maxBucketPatches: maxBucket
        )
        let gh = rh / Self.patchSize
        let gw = rw / Self.patchSize
        let nValid = gh * gw
        let gridH = gh / Self.mergeSize
        let gridW = gw / Self.mergeSize
        let tokenCount = gridH * gridW
        let nBucket = Self.selectBucket(nPatches: nValid, buckets: manifest.buckets)
        let fnName = "n\(nBucket)"

        onStatus?("Preparing image (\(rw)×\(rh), \(tokenCount) visual tokens, bucket \(fnName))...")

        let bOut: MTLBuffer
        let dOut: NDArrayDescriptor

        if keepLoaded {
            // Resident Fast Path (macOS): preload/cache all 3 InferenceFunctions + reusable buffers
            // and chain all 3 chunks onto one ComputeStream with a single GPU/ANE sync!
            let rgba = try Self.resizeToRGBA8(cgImage, dstW: rw, dstH: rh)
            let patchesF16 = Self.packPatchesF16(rgba: rgba, width: rw, height: rh, nBucket: nBucket)
            let grid = getOrBuildGridTensors(gh: gh, gw: gw, nBucket: nBucket)

            onStatus?("Encoding image on \(Self.computeBackendLabel) (1/3)...")
            let (_, fn0) = try await loadChunkFunction(0, fnName: fnName)
            let (_, fn1) = try await loadChunkFunction(1, fnName: fnName)
            let (_, fn2) = try await loadChunkFunction(2, fnName: fnName)
            let bufs = try getOrAllocBucketBuffers(nBucket: nBucket, fn0: fn0, fn1: fn1, fn2: fn2)

            writeF16Tensor(bufs.bPatch, desc: bufs.dPatch, src: patchesF16)
            writeF16Tensor(bufs.bPos,   desc: bufs.dPos,   src: grid.posF16)
            writeF16Tensor(bufs.bCos,   desc: bufs.dCos0,  src: grid.cosF16)
            writeF16Tensor(bufs.bSin,   desc: bufs.dSin0,  src: grid.sinF16)
            writeF16Tensor(bufs.bMask,  desc: bufs.dMask0, src: grid.maskF16)

            var mv0 = InferenceFunction.AsyncMutableValue(
                unsafeBuffer: bufs.bH0, byteOffset: 0,
                scalarType: bufs.dH0.scalarType, shape: bufs.dH0.shape, strides: bufs.dH0.preferredStrides
            )
            var outs0 = InferenceFunction.AsyncMutableViews()
            outs0.insert(&mv0, for: "x_out")
            _ = try fn0.encode(
                inputs: [
                    "patches":   InferenceFunction.AsyncValue(unsafeBuffer: bufs.bPatch, byteOffset: 0, scalarType: bufs.dPatch.scalarType, shape: bufs.dPatch.shape, strides: bufs.dPatch.preferredStrides),
                    "pos_emb":   InferenceFunction.AsyncValue(unsafeBuffer: bufs.bPos,   byteOffset: 0, scalarType: bufs.dPos.scalarType,   shape: bufs.dPos.shape,   strides: bufs.dPos.preferredStrides),
                    "cos_2d":    InferenceFunction.AsyncValue(unsafeBuffer: bufs.bCos,   byteOffset: 0, scalarType: bufs.dCos0.scalarType,  shape: bufs.dCos0.shape,  strides: bufs.dCos0.preferredStrides),
                    "sin_2d":    InferenceFunction.AsyncValue(unsafeBuffer: bufs.bSin,   byteOffset: 0, scalarType: bufs.dSin0.scalarType,  shape: bufs.dSin0.shape,  strides: bufs.dSin0.preferredStrides),
                    "attn_mask": InferenceFunction.AsyncValue(unsafeBuffer: bufs.bMask,  byteOffset: 0, scalarType: bufs.dMask0.scalarType, shape: bufs.dMask0.shape, strides: bufs.dMask0.preferredStrides),
                ],
                outputViews: outs0,
                to: sharedStream
            )

            var mv1 = InferenceFunction.AsyncMutableValue(
                unsafeBuffer: bufs.bH1, byteOffset: 0,
                scalarType: bufs.dH1.scalarType, shape: bufs.dH1.shape, strides: bufs.dH1.preferredStrides
            )
            var outs1 = InferenceFunction.AsyncMutableViews()
            outs1.insert(&mv1, for: "x_out")
            _ = try fn1.encode(
                inputs: [
                    "x":         InferenceFunction.AsyncValue(unsafeBuffer: bufs.bH0,   byteOffset: 0, scalarType: bufs.dX1.scalarType,    shape: bufs.dX1.shape,    strides: bufs.dH0.preferredStrides),
                    "cos_2d":    InferenceFunction.AsyncValue(unsafeBuffer: bufs.bCos,  byteOffset: 0, scalarType: bufs.dCos1.scalarType,  shape: bufs.dCos1.shape,  strides: bufs.dCos1.preferredStrides),
                    "sin_2d":    InferenceFunction.AsyncValue(unsafeBuffer: bufs.bSin,  byteOffset: 0, scalarType: bufs.dSin1.scalarType,  shape: bufs.dSin1.shape,  strides: bufs.dSin1.preferredStrides),
                    "attn_mask": InferenceFunction.AsyncValue(unsafeBuffer: bufs.bMask, byteOffset: 0, scalarType: bufs.dMask1.scalarType, shape: bufs.dMask1.shape, strides: bufs.dMask1.preferredStrides),
                ],
                outputViews: outs1,
                to: sharedStream
            )

            var mv2 = InferenceFunction.AsyncMutableValue(
                unsafeBuffer: bufs.bOut, byteOffset: 0,
                scalarType: bufs.dOut.scalarType, shape: bufs.dOut.shape, strides: bufs.dOut.preferredStrides
            )
            var outs2 = InferenceFunction.AsyncMutableViews()
            outs2.insert(&mv2, for: "emb_out")
            _ = try fn2.encode(
                inputs: [
                    "x":         InferenceFunction.AsyncValue(unsafeBuffer: bufs.bH1,   byteOffset: 0, scalarType: bufs.dX2.scalarType,    shape: bufs.dX2.shape,    strides: bufs.dH1.preferredStrides),
                    "cos_2d":    InferenceFunction.AsyncValue(unsafeBuffer: bufs.bCos,  byteOffset: 0, scalarType: bufs.dCos2.scalarType,  shape: bufs.dCos2.shape,  strides: bufs.dCos2.preferredStrides),
                    "sin_2d":    InferenceFunction.AsyncValue(unsafeBuffer: bufs.bSin,  byteOffset: 0, scalarType: bufs.dSin2.scalarType,  shape: bufs.dSin2.shape,  strides: bufs.dSin2.preferredStrides),
                    "attn_mask": InferenceFunction.AsyncValue(unsafeBuffer: bufs.bMask, byteOffset: 0, scalarType: bufs.dMask2.scalarType, shape: bufs.dMask2.shape, strides: bufs.dMask2.preferredStrides),
                ],
                outputViews: outs2,
                to: sharedStream
            )

            let cb = queue.makeCommandBuffer()!
            cb.commit()
            await cb.completed()
            bOut = bufs.bOut
            dOut = bufs.dOut
        } else {
            // Pipelined Low-RAM Streaming Path (iOS):
            // Overlap chunk 0 AIModel+function load with CPU preprocessing, and overlap chunk (i+1) load
            // with ANE execution of chunk i, releasing each chunk immediately on completion!
            let load0Task = Task { [self] () throws -> (AIModel, InferenceFunction) in
                try await self.loadChunkFunction(0, fnName: fnName)
            }

            let rgba = try Self.resizeToRGBA8(cgImage, dstW: rw, dstH: rh)
            let patchesF16 = Self.packPatchesF16(rgba: rgba, width: rw, height: rh, nBucket: nBucket)
            let grid = getOrBuildGridTensors(gh: gh, gw: gw, nBucket: nBucket)

            // Chunk 0: patch_embed + ViT blocks 0..8
            onStatus?("Encoding image on \(Self.computeBackendLabel) (1/3)...")
            let bH0: MTLBuffer
            let dH0: NDArrayDescriptor
            let bCos: MTLBuffer
            let bSin: MTLBuffer
            let bMask: MTLBuffer
            let load1Task: Task<(AIModel, InferenceFunction), Error>
            do {
                let (_, fn0) = try await load0Task.value
                let dPatch = try descIn(fn0, "patches")
                let dPos   = try descIn(fn0, "pos_emb")
                let dCos0  = try descIn(fn0, "cos_2d")
                let dSin0  = try descIn(fn0, "sin_2d")
                let dMask0 = try descIn(fn0, "attn_mask")
                dH0        = try descOut(fn0, "x_out")

                let bPatch = allocBuf(desc: dPatch); writeF16Tensor(bPatch, desc: dPatch, src: patchesF16)
                let bPos   = allocBuf(desc: dPos);   writeF16Tensor(bPos,   desc: dPos,   src: grid.posF16)
                bCos       = allocBuf(desc: dCos0);  writeF16Tensor(bCos,   desc: dCos0,  src: grid.cosF16)
                bSin       = allocBuf(desc: dSin0);  writeF16Tensor(bSin,   desc: dSin0,  src: grid.sinF16)
                bMask      = allocBuf(desc: dMask0); writeF16Tensor(bMask,  desc: dMask0, src: grid.maskF16)
                bH0        = allocBuf(desc: dH0)

                var mvOut = InferenceFunction.AsyncMutableValue(
                    unsafeBuffer: bH0, byteOffset: 0,
                    scalarType: dH0.scalarType, shape: dH0.shape, strides: dH0.preferredStrides
                )
                var outs = InferenceFunction.AsyncMutableViews()
                outs.insert(&mvOut, for: "x_out")
                _ = try fn0.encode(
                    inputs: [
                        "patches":   InferenceFunction.AsyncValue(unsafeBuffer: bPatch, byteOffset: 0, scalarType: dPatch.scalarType, shape: dPatch.shape, strides: dPatch.preferredStrides),
                        "pos_emb":   InferenceFunction.AsyncValue(unsafeBuffer: bPos,   byteOffset: 0, scalarType: dPos.scalarType,   shape: dPos.shape,   strides: dPos.preferredStrides),
                        "cos_2d":    InferenceFunction.AsyncValue(unsafeBuffer: bCos,   byteOffset: 0, scalarType: dCos0.scalarType,  shape: dCos0.shape,  strides: dCos0.preferredStrides),
                        "sin_2d":    InferenceFunction.AsyncValue(unsafeBuffer: bSin,   byteOffset: 0, scalarType: dSin0.scalarType,  shape: dSin0.shape,  strides: dSin0.preferredStrides),
                        "attn_mask": InferenceFunction.AsyncValue(unsafeBuffer: bMask,  byteOffset: 0, scalarType: dMask0.scalarType, shape: dMask0.shape, strides: dMask0.preferredStrides),
                    ],
                    outputViews: outs,
                    to: sharedStream
                )
                let cb = queue.makeCommandBuffer()!
                cb.commit()
                // Overlap chunk 1 model+function load while ANE runs chunk 0!
                load1Task = Task { [self] () throws -> (AIModel, InferenceFunction) in
                    try await self.loadChunkFunction(1, fnName: fnName)
                }
                await cb.completed()
            }

            // Chunk 1: ViT blocks 9..17
            onStatus?("Encoding image on \(Self.computeBackendLabel) (2/3)...")
            let bH1: MTLBuffer
            let dH1: NDArrayDescriptor
            let load2Task: Task<(AIModel, InferenceFunction), Error>
            do {
                let (_, fn1) = try await load1Task.value
                let dX1    = try descIn(fn1, "x")
                let dCos1  = try descIn(fn1, "cos_2d")
                let dSin1  = try descIn(fn1, "sin_2d")
                let dMask1 = try descIn(fn1, "attn_mask")
                dH1        = try descOut(fn1, "x_out")
                bH1        = allocBuf(desc: dH1)

                var mvOut = InferenceFunction.AsyncMutableValue(
                    unsafeBuffer: bH1, byteOffset: 0,
                    scalarType: dH1.scalarType, shape: dH1.shape, strides: dH1.preferredStrides
                )
                var outs = InferenceFunction.AsyncMutableViews()
                outs.insert(&mvOut, for: "x_out")
                _ = try fn1.encode(
                    inputs: [
                        "x":         InferenceFunction.AsyncValue(unsafeBuffer: bH0,   byteOffset: 0, scalarType: dX1.scalarType,    shape: dX1.shape,    strides: dH0.preferredStrides),
                        "cos_2d":    InferenceFunction.AsyncValue(unsafeBuffer: bCos,  byteOffset: 0, scalarType: dCos1.scalarType,  shape: dCos1.shape,  strides: dCos1.preferredStrides),
                        "sin_2d":    InferenceFunction.AsyncValue(unsafeBuffer: bSin,  byteOffset: 0, scalarType: dSin1.scalarType,  shape: dSin1.shape,  strides: dSin1.preferredStrides),
                        "attn_mask": InferenceFunction.AsyncValue(unsafeBuffer: bMask, byteOffset: 0, scalarType: dMask1.scalarType, shape: dMask1.shape, strides: dMask1.preferredStrides),
                    ],
                    outputViews: outs,
                    to: sharedStream
                )
                let cb = queue.makeCommandBuffer()!
                cb.commit()
                // Overlap chunk 2 model+function load while ANE runs chunk 1!
                load2Task = Task { [self] () throws -> (AIModel, InferenceFunction) in
                    try await self.loadChunkFunction(2, fnName: fnName)
                }
                await cb.completed()
            }

            // Chunk 2: ViT blocks 18..26 + post_ln + 2x2 Spatial Merger -> [1, 2048, 1, nBucket/4]
            onStatus?("Encoding image on \(Self.computeBackendLabel) (3/3)...")
            do {
                let (_, fn2) = try await load2Task.value
                let dX2    = try descIn(fn2, "x")
                let dCos2  = try descIn(fn2, "cos_2d")
                let dSin2  = try descIn(fn2, "sin_2d")
                let dMask2 = try descIn(fn2, "attn_mask")
                dOut       = try descOut(fn2, "emb_out")
                bOut       = allocBuf(desc: dOut)

                var mvOut = InferenceFunction.AsyncMutableValue(
                    unsafeBuffer: bOut, byteOffset: 0,
                    scalarType: dOut.scalarType, shape: dOut.shape, strides: dOut.preferredStrides
                )
                var outs = InferenceFunction.AsyncMutableViews()
                outs.insert(&mvOut, for: "emb_out")
                _ = try fn2.encode(
                    inputs: [
                        "x":         InferenceFunction.AsyncValue(unsafeBuffer: bH1,   byteOffset: 0, scalarType: dX2.scalarType,    shape: dX2.shape,    strides: dH1.preferredStrides),
                        "cos_2d":    InferenceFunction.AsyncValue(unsafeBuffer: bCos,  byteOffset: 0, scalarType: dCos2.scalarType,  shape: dCos2.shape,  strides: dCos2.preferredStrides),
                        "sin_2d":    InferenceFunction.AsyncValue(unsafeBuffer: bSin,  byteOffset: 0, scalarType: dSin2.scalarType,  shape: dSin2.shape,  strides: dSin2.preferredStrides),
                        "attn_mask": InferenceFunction.AsyncValue(unsafeBuffer: bMask, byteOffset: 0, scalarType: dMask2.scalarType, shape: dMask2.shape, strides: dMask2.preferredStrides),
                    ],
                    outputViews: outs,
                    to: sharedStream
                )
                let cb = queue.makeCommandBuffer()!
                cb.commit()
                await cb.completed()
            }
        }

        // Transpose & slice [1, 2048, 1, nBucket/4] FP16 -> row-major [tokenCount, 2048] FP32 (parallel)
        let emb = Self.transposeOutputF16ToF32(
            buffer: bOut,
            desc: dOut,
            tokenCount: tokenCount,
            outDim: Self.outDim
        )

        let dtMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        return Qwen4EncodedImage(
            gridH: gridH,
            gridW: gridW,
            tokenCount: tokenCount,
            resizedWidth: rw,
            resizedHeight: rh,
            bucketPatches: nBucket,
            embeddings: emb,
            encodeMs: dtMs
        )
    }

    private static func transposeOutputF16ToF32(
        buffer: MTLBuffer,
        desc: NDArrayDescriptor,
        tokenCount: Int,
        outDim: Int
    ) -> [Float] {
        let srcPtr = buffer.contents().assumingMemoryBound(to: UInt16.self)
        let stC = desc.preferredStrides[1]
        let stW = desc.preferredStrides[3]
        var emb = [Float](repeating: 0, count: tokenCount * outDim)
        emb.withUnsafeMutableBufferPointer { dstBuf in
            guard let dst = dstBuf.baseAddress else { return }
            DispatchQueue.concurrentPerform(iterations: tokenCount) { t in
                let dstRow = dst.advanced(by: t * outDim)
                let wOff = t * stW
                for c in 0..<outDim {
                    let v = Float(Float16(bitPattern: srcPtr[c * stC + wOff]))
                    dstRow[c] = v.isFinite ? v : 0.0
                }
            }
        }
        return emb
    }
}
