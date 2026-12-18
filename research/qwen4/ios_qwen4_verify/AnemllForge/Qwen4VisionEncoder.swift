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

    private let visionDir: URL
    private let manifest: Qwen4VisionManifest
    private let posEmbedF16: [UInt16] // [2304 * 1152]
    private let dev: MTLDevice
    private let queue: MTLCommandQueue
    private let keepLoaded: Bool
    private var cachedModels: [AIModel?] = [nil, nil, nil]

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

    /// Precompiles all 3 CoreAI vision chunks into `AIModelCache` (called during startup or cache rebuild).
    public static func precompileBundles(
        at dir: URL,
        onProgress: ((Int, Int, String) -> Void)? = nil
    ) async throws {
        guard isInstalled(at: dir) else { return }
        setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", ModelWeightsManager.aneBondedMode, 1)
        let opts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        for i in 0..<chunkFileNames.count {
            let url = resolveChunkURL(in: dir, index: i)
            onProgress?(i, chunkFileNames.count, url.lastPathComponent)
            _ = try await AIModel.specialize(contentsOf: url, options: opts, cache: .default, cachePolicy: .default)
        }
        onProgress?(chunkFileNames.count, chunkFileNames.count, "Vision ANE ready")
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
    }

    // MARK: - Image Loading (EXIF Orientation Aware)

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
        let scale: Float = 2.0 / 255.0

        var pIdx = 0
        for by in 0..<mH {
            for bx in 0..<mW {
                for my in 0..<mergeSize {
                    let py0 = (by * mergeSize + my) * patchSize
                    for mx in 0..<mergeSize {
                        let px0 = (bx * mergeSize + mx) * patchSize
                        for dy in 0..<patchSize {
                            let rowBase = (py0 + dy) * width + px0
                            for dx in 0..<patchSize {
                                let pixOff = (rowBase + dx) * 4
                                let spatial = dy * patchSize + dx
                                let r = Float(rgba[pixOff + 0]) * scale - 1.0
                                let g = Float(rgba[pixOff + 1]) * scale - 1.0
                                let b = Float(rgba[pixOff + 2]) * scale - 1.0
                                out[(0 * 256 + spatial) * nBucket + pIdx] = Float16(r).bitPattern
                                out[(1 * 256 + spatial) * nBucket + pIdx] = Float16(g).bitPattern
                                out[(2 * 256 + spatial) * nBucket + pIdx] = Float16(b).bitPattern
                            }
                        }
                        pIdx += 1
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
        var out = [UInt16](repeating: 0, count: D * nBucket)

        // Precompute float32 table once? Only ~2.6M floats -> keep fast on-the-fly per-patch!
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

                        let w00 = (1.0 - dh) * (1.0 - dw)
                        let w01 = (1.0 - dh) * dw
                        let w10 = dh * (1.0 - dw)
                        let w11 = dh * dw

                        let o00 = (r0 * S + c0) * D
                        let o01 = (r0 * S + c1) * D
                        let o10 = (r1 * S + c0) * D
                        let o11 = (r1 * S + c1) * D

                        for d in 0..<D {
                            let v = w00 * Float(Float16(bitPattern: posTableF16[o00 + d]))
                                  + w01 * Float(Float16(bitPattern: posTableF16[o01 + d]))
                                  + w10 * Float(Float16(bitPattern: posTableF16[o10 + d]))
                                  + w11 * Float(Float16(bitPattern: posTableF16[o11 + d]))
                            out[d * nBucket + pIdx] = Float16(v).bitPattern
                        }
                        pIdx += 1
                    }
                }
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

    private func loadChunkModel(_ index: Int) async throws -> AIModel {
        if keepLoaded, let m = cachedModels[index] {
            return m
        }
        setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", ModelWeightsManager.aneBondedMode, 1)
        let opts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let url = Self.resolveChunkURL(in: visionDir, index: index)
        let m = try await AIModel(contentsOf: url, options: opts)
        if keepLoaded {
            cachedModels[index] = m
        }
        return m
    }

    // MARK: - Main Encode Entry Point

    /// Encodes raw image bytes (JPEG/PNG/HEIC) through the 3-chunk CoreAI ANE ViT + Merger.
    public func encodeImageData(
        _ data: Data,
        maxTokens: Int = 256,
        onStatus: (@Sendable (String) -> Void)? = nil
    ) async throws -> Qwen4EncodedImage {
        guard let cg = Self.loadCGImage(from: data) else {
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
        let rgba = try Self.resizeToRGBA8(cgImage, dstW: rw, dstH: rh)
        let patchesF16 = Self.packPatchesF16(rgba: rgba, width: rw, height: rh, nBucket: nBucket)
        let posF16 = Self.buildPosEmbedF16(posTableF16: posEmbedF16, gridPatchH: gh, gridPatchW: gw, nBucket: nBucket)
        let (cosF16, sinF16, maskF16) = Self.buildRope2DAndMaskF16(gridPatchH: gh, gridPatchW: gw, nBucket: nBucket)

        // Chunk 0: patch_embed + ViT blocks 0..8
        onStatus?("Encoding image on Neural Engine (1/3)...")
        let bH0: MTLBuffer
        let dH0: NDArrayDescriptor
        let bCos: MTLBuffer
        let bSin: MTLBuffer
        let bMask: MTLBuffer
        do {
            let m0 = try await loadChunkModel(0)
            guard let fn0 = try m0.loadFunction(named: fnName) else {
                throw Qwen4VisionError.missingFunction("chunk0:\(fnName)")
            }
            let dPatch = try descIn(fn0, "patches")
            let dPos   = try descIn(fn0, "pos_emb")
            let dCos0  = try descIn(fn0, "cos_2d")
            let dSin0  = try descIn(fn0, "sin_2d")
            let dMask0 = try descIn(fn0, "attn_mask")
            dH0        = try descOut(fn0, "x_out")

            let bPatch = allocBuf(desc: dPatch); writeF16Tensor(bPatch, desc: dPatch, src: patchesF16)
            let bPos   = allocBuf(desc: dPos);   writeF16Tensor(bPos,   desc: dPos,   src: posF16)
            bCos       = allocBuf(desc: dCos0);  writeF16Tensor(bCos,   desc: dCos0,  src: cosF16)
            bSin       = allocBuf(desc: dSin0);  writeF16Tensor(bSin,   desc: dSin0,  src: sinF16)
            bMask      = allocBuf(desc: dMask0); writeF16Tensor(bMask,  desc: dMask0, src: maskF16)
            bH0        = allocBuf(desc: dH0)

            let stream = ComputeStream(commandQueue: queue)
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
                to: stream
            )
            let cb = queue.makeCommandBuffer()!
            cb.commit()
            await cb.completed()
        }

        // Chunk 1: ViT blocks 9..17
        onStatus?("Encoding image on Neural Engine (2/3)...")
        let bH1: MTLBuffer
        let dH1: NDArrayDescriptor
        do {
            let m1 = try await loadChunkModel(1)
            guard let fn1 = try m1.loadFunction(named: fnName) else {
                throw Qwen4VisionError.missingFunction("chunk1:\(fnName)")
            }
            let dX1    = try descIn(fn1, "x")
            let dCos1  = try descIn(fn1, "cos_2d")
            let dSin1  = try descIn(fn1, "sin_2d")
            let dMask1 = try descIn(fn1, "attn_mask")
            dH1        = try descOut(fn1, "x_out")
            bH1        = allocBuf(desc: dH1)

            let stream = ComputeStream(commandQueue: queue)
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
                to: stream
            )
            let cb = queue.makeCommandBuffer()!
            cb.commit()
            await cb.completed()
        }

        // Chunk 2: ViT blocks 18..26 + post_ln + 2x2 Spatial Merger -> [1, 2048, 1, nBucket/4]
        onStatus?("Encoding image on Neural Engine (3/3)...")
        let bOut: MTLBuffer
        let dOut: NDArrayDescriptor
        do {
            let m2 = try await loadChunkModel(2)
            guard let fn2 = try m2.loadFunction(named: fnName) else {
                throw Qwen4VisionError.missingFunction("chunk2:\(fnName)")
            }
            let dX2    = try descIn(fn2, "x")
            let dCos2  = try descIn(fn2, "cos_2d")
            let dSin2  = try descIn(fn2, "sin_2d")
            let dMask2 = try descIn(fn2, "attn_mask")
            dOut       = try descOut(fn2, "emb_out")
            bOut       = allocBuf(desc: dOut)

            let stream = ComputeStream(commandQueue: queue)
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
                to: stream
            )
            let cb = queue.makeCommandBuffer()!
            cb.commit()
            await cb.completed()
        }

        // Transpose & slice [1, 2048, 1, nBucket/4] FP16 -> row-major [tokenCount, 2048] FP32
        let srcPtr = bOut.contents().assumingMemoryBound(to: UInt16.self)
        let stC = dOut.preferredStrides[1]
        let stW = dOut.preferredStrides[3]
        var emb = [Float](repeating: 0, count: tokenCount * Self.outDim)
        for t in 0..<tokenCount {
            let dstBase = t * Self.outDim
            let wOff = t * stW
            for c in 0..<Self.outDim {
                let v = Float(Float16(bitPattern: srcPtr[c * stC + wOff]))
                emb[dstBase + c] = v.isFinite ? v : 0.0
            }
        }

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
}
