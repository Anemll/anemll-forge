import CoreAI
import Foundation
import SwiftUI
import UIKit

// MARK: - CoreAI Cache Ledger (Versioned tracking of every specialized .aimodelc bookmark + auto-purge & clean uninstall)

struct CoreAICacheEntryRecord: Codable, Identifiable, Equatable {
    var id: String { modelPath }
    let bundleName: String
    let modelPath: String
    let bookmarkBase64: String
    let deviceArch: String
    let sourceBytes: Int64
    let cachedAtISO: String
    let purgePolicy: String
    let schemaVersion: String?
    let osVersion: String?
    let bondedCompileMode: String?
}

struct CoreAICacheStamp: Codable, Equatable, Sendable {
    let schemaVersion: String
    let osVersion: String
    let bondedCompileMode: String
    let deviceArch: String
    let bundleFingerprint: String
    let updatedAtISO: String

    func matchesCompatibility(with other: CoreAICacheStamp) -> Bool {
        return schemaVersion == other.schemaVersion
            && osVersion == other.osVersion
            && bondedCompileMode == other.bondedCompileMode
            && deviceArch == other.deviceArch
            && bundleFingerprint == other.bundleFingerprint
    }
}

struct CoreAICacheAuditResult: Sendable {
    let requiresRecompile: Bool
    let reason: String?
    let purgedOldCache: Bool
    let purgedSummary: String?
    let stamp: CoreAICacheStamp
}

actor CoreAICacheLedger {
    static let shared = CoreAICacheLedger()

    /// Bump ONLY when ANE bundle graph format or CoreAI compile flags change.
    /// Metal 4 GPU context window (5K/8K/16K/32K), Max Output, and Thinking Level changes do NOT require ANE recompile.
    static let currentSchemaVersion = "qwen4-35b-ane-m2-v1"

    private static var ledgerURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
            .appendingPathComponent("coreai_cache_log.json")
    }

    private static var stampURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
            .appendingPathComponent("coreai_cache_stamp.json")
    }

    private var entries: [CoreAICacheEntryRecord] = []
    private var stamp: CoreAICacheStamp?

    init() {
        self.entries = Self.loadFromDisk()
        self.stamp = Self.loadStampFromDisk()
    }

    private static func loadFromDisk() -> [CoreAICacheEntryRecord] {
        guard let data = try? Data(contentsOf: ledgerURL),
              let decoded = try? JSONDecoder().decode([CoreAICacheEntryRecord].self, from: data) else {
            return []
        }
        return decoded
    }

    private static func loadStampFromDisk() -> CoreAICacheStamp? {
        guard let data = try? Data(contentsOf: stampURL),
              let decoded = try? JSONDecoder().decode(CoreAICacheStamp.self, from: data) else {
            return nil
        }
        return decoded
    }

    private func saveToDisk() {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? enc.encode(entries) {
            try? data.write(to: Self.ledgerURL, options: .atomic)
        }
    }

    private func saveStampToDisk() {
        guard let stamp else { return }
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? enc.encode(stamp) {
            try? data.write(to: Self.stampURL, options: .atomic)
        }
    }

    private static func currentBondedModeString() -> String {
        if let raw = getenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE") {
            return String(cString: raw)
        }
        return "2"
    }

    /// Lightweight deterministic fingerprint of on-disk CoreAI .aimodelc bundles (manifest + metadata size/mtime).
    private static func computeBundleFingerprint(docs: URL) -> String {
        let fm = FileManager.default
        let roots = [
            "ane_h19p_m2_t6_int8",
            "ane_h19p_m2_shexp40_int8",
            "ane_h19p_m2_p128_int8",
        ]
        var parts: [String] = []
        for sub in roots {
            let dir = docs.appendingPathComponent(sub)
            guard let items = try? fm.contentsOfDirectory(atPath: dir.path) else { continue }
            for name in items.sorted() where name.hasSuffix(".aimodelc") {
                let bundle = dir.appendingPathComponent(name)
                for leaf in ["manifest.plist", "metadata.json"] {
                    let f = bundle.appendingPathComponent(leaf)
                    if let attrs = try? fm.attributesOfItem(atPath: f.path) {
                        let sz = (attrs[.size] as? NSNumber)?.int64Value ?? 0
                        let mt = Int64(((attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0).rounded())
                        parts.append("\(sub)/\(name)/\(leaf):\(sz):\(mt)")
                    }
                }
            }
        }
        // Simple FNV-1a 64-bit hash for compact, stable fingerprint string
        var h: UInt64 = 14695981039346656037
        let joined = parts.joined(separator: "|")
        for b in joined.utf8 {
            h ^= UInt64(b)
            h &*= 1099511628211
        }
        return String(format: "%016llx-%d", h, parts.count)
    }

    private static func directorySize(_ url: URL) -> Int64 {
        let fm = FileManager.default
        guard let en = fm.enumerator(at: url, includingPropertiesForKeys: [.fileSizeKey], options: [.skipsHiddenFiles]) else { return 0 }
        var sum: Int64 = 0
        for case let f as URL in en {
            if let v = try? f.resourceValues(forKeys: [.fileSizeKey]).fileSize {
                sum += Int64(v)
            }
        }
        return sum
    }

    func allEntries() -> [CoreAICacheEntryRecord] {
        entries
    }

    func currentStatus() -> (schema: String, osVersion: String, mode: String, entryCount: Int) {
        (
            schema: stamp?.schemaVersion ?? Self.currentSchemaVersion,
            osVersion: stamp?.osVersion ?? ProcessInfo.processInfo.operatingSystemVersionString,
            mode: stamp?.bondedCompileMode ?? Self.currentBondedModeString(),
            entryCount: entries.count
        )
    }

    /// Proactive version/OS/bundle audit before loading any CoreAI model.
    /// Automatically purges stale older AIModelCache entries whenever a version/OS/mode/bundle change requires recompilation.
    func auditAndPurgeIfVersionChanged(docs: URL, deviceArch: String) -> CoreAICacheAuditResult {
        let nowISO = ISO8601DateFormatter().string(from: Date())
        let current = CoreAICacheStamp(
            schemaVersion: Self.currentSchemaVersion,
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            bondedCompileMode: Self.currentBondedModeString(),
            deviceArch: deviceArch,
            bundleFingerprint: Self.computeBundleFingerprint(docs: docs),
            updatedAtISO: nowISO
        )

        if let prev = stamp {
            if prev.matchesCompatibility(with: current) {
                if entries.isEmpty {
                    return CoreAICacheAuditResult(
                        requiresRecompile: true,
                        reason: "First-time CoreAI ANE compilation for this device (Mode-2 INT8)",
                        purgedOldCache: false,
                        purgedSummary: nil,
                        stamp: current
                    )
                }
                return CoreAICacheAuditResult(
                    requiresRecompile: false,
                    reason: nil,
                    purgedOldCache: false,
                    purgedSummary: nil,
                    stamp: current
                )
            }

            var diffs: [String] = []
            if prev.osVersion != current.osVersion {
                diffs.append("iOS updated (\(prev.osVersion) → \(current.osVersion))")
            }
            if prev.schemaVersion != current.schemaVersion {
                diffs.append("ANE cache schema upgraded (\(prev.schemaVersion) → \(current.schemaVersion))")
            }
            if prev.bondedCompileMode != current.bondedCompileMode {
                diffs.append("ANE compile mode changed (mode \(prev.bondedCompileMode) → \(current.bondedCompileMode))")
            }
            if prev.deviceArch != current.deviceArch {
                diffs.append("Device arch changed (\(prev.deviceArch) → \(current.deviceArch))")
            }
            if prev.bundleFingerprint != current.bundleFingerprint {
                diffs.append("CoreAI ANE model bundles on disk were updated")
            }
            let reason = diffs.isEmpty ? "CoreAI cache version mismatch" : diffs.joined(separator: "; ")
            let summary = purgeAllLoggedAndDefault()
            self.stamp = current
            saveStampToDisk()
            print("[CoreAICache] Version mismatch detected (\(reason)) — purged old cache & stamped \(current.schemaVersion)")
            return CoreAICacheAuditResult(
                requiresRecompile: true,
                reason: reason,
                purgedOldCache: true,
                purgedSummary: summary,
                stamp: current
            )
        } else {
            // No stamp yet: either fresh install or upgrading from pre-versioned cache
            if !entries.isEmpty {
                let summary = purgeAllLoggedAndDefault()
                self.stamp = current
                saveStampToDisk()
                let reason = "Upgraded CoreAI cache version tracking (\(current.schemaVersion)) — removed legacy ANE cache"
                print("[CoreAICache] \(reason)")
                return CoreAICacheAuditResult(
                    requiresRecompile: true,
                    reason: reason,
                    purgedOldCache: true,
                    purgedSummary: summary,
                    stamp: current
                )
            } else {
                self.stamp = current
                saveStampToDisk()
                return CoreAICacheAuditResult(
                    requiresRecompile: true,
                    reason: "First-time CoreAI ANE compilation for this device (Mode-2 INT8)",
                    purgedOldCache: false,
                    purgedSummary: nil,
                    stamp: current
                )
            }
        }
    }

    func record(bundleName: String, modelURL: URL, bookmarkData: Data, deviceArch: String) {
        let bmB64 = bookmarkData.base64EncodedString()
        let osVer = ProcessInfo.processInfo.operatingSystemVersionString
        let modeStr = Self.currentBondedModeString()
        let schemaVer = Self.currentSchemaVersion
        if let existing = entries.first(where: { $0.modelPath == modelURL.path }),
           existing.bookmarkBase64 == bmB64,
           existing.deviceArch == deviceArch,
           existing.schemaVersion == schemaVer,
           existing.osVersion == osVer,
           existing.bondedCompileMode == modeStr {
            return // Already logged identically — avoid redundant disk enumeration/write on warm prefill chunks
        }
        let nowISO = ISO8601DateFormatter().string(from: Date())
        let rec = CoreAICacheEntryRecord(
            bundleName: bundleName,
            modelPath: modelURL.path,
            bookmarkBase64: bmB64,
            deviceArch: deviceArch,
            sourceBytes: Self.directorySize(modelURL),
            cachedAtISO: nowISO,
            purgePolicy: "storagePressure+sourceAssetChangedOrDeleted",
            schemaVersion: schemaVer,
            osVersion: osVer,
            bondedCompileMode: modeStr
        )
        entries.removeAll { $0.modelPath == rec.modelPath }
        entries.append(rec)
        entries.sort { $0.bundleName < $1.bundleName }
        saveToDisk()
        print("[CoreAICache] Logged \(bundleName) (\(rec.sourceBytes / 1_000_000) MB, arch=\(deviceArch), schema=\(schemaVer), mode=\(modeStr))")
    }

    /// Immediately purge any previously logged CoreAI cache entries whose source path is NOT inside `keepingSubdir`
    /// (e.g. old ane_h19p_lut4 or ane_h19p_p128 entries after upgrading to ane_h19p_t6_p128) without touching active entries!
    func purgeStaleEntries(keepingSubdir: String) -> Int {
        let marker = "/\(keepingSubdir)/"
        let stale = entries.filter { !$0.modelPath.contains(marker) }
        guard !stale.isEmpty else { return 0 }
        var removed = 0
        for rec in stale {
            if let bm = Data(base64Encoded: rec.bookmarkBase64) {
                try? AIModelCache.deleteEntry(referencedBy: bm)
            }
            try? AIModelCache.default.deleteEntries(for: URL(fileURLWithPath: rec.modelPath))
            removed += 1
        }
        entries.removeAll { !$0.modelPath.contains(marker) }
        saveToDisk()
        print("[CoreAICache] Auto-purged \(removed) stale cache entries (keeping \(keepingSubdir))")
        return removed
    }

    func purgeAllLoggedAndDefault() -> String {
        var bookmarkDeleted = 0
        var urlDeleted = 0
        var errs: [String] = []

        for rec in entries {
            if let bm = Data(base64Encoded: rec.bookmarkBase64) {
                do {
                    try AIModelCache.deleteEntry(referencedBy: bm)
                    bookmarkDeleted += 1
                } catch {
                    // Fallback to URL deletion below
                }
            }
            let u = URL(fileURLWithPath: rec.modelPath)
            do {
                try AIModelCache.default.deleteEntries(for: u)
                urlDeleted += 1
            } catch {
                // Ignore if already deleted by bookmark
            }
        }

        // Also delete any known current or legacy bundle paths even if not in ledger
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        for sub in [ModelWeightsManager.aneSubdirP128, "ane_h19p_m2_t6_int8", ModelWeightsManager.aneSubdir, "ane_h19p_m2_p32", "ane_h19p_m2", "ane_h19p_t6_p128", "ane_h19p_p128", "ane_h19p_lut4"] {
            let d = docs.appendingPathComponent(sub)
            for name in ModelWeightsManager.aneBundles {
                try? AIModelCache.default.deleteEntries(for: d.appendingPathComponent(name))
            }
        }
        try? AIModelCache.default.deleteEntries(for: docs.appendingPathComponent("ane_h19p_m2_shexp40_int8/shexp_all40_t6.aimodelc"))
        let legacyDir = docs.appendingPathComponent("ane_h19p_chunks4")
        for name in ["chunk_00_09.aimodelc", "chunk_10_19.aimodelc", "chunk_20_29.aimodelc", "chunk_30_39.aimodelc", "lm_head_int8.aimodelc"] {
            try? AIModelCache.default.deleteEntries(for: legacyDir.appendingPathComponent(name))
        }

        do {
            try AIModelCache.default.deleteAll()
        } catch {
            errs.append("deleteAll: \(error.localizedDescription)")
        }

        let prevCount = entries.count
        entries.removeAll()
        stamp = nil
        try? FileManager.default.removeItem(at: Self.ledgerURL)
        try? FileManager.default.removeItem(at: Self.stampURL)

        let msg = errs.isEmpty
            ? "Purged CoreAI cache (\(prevCount) logged entries, \(bookmarkDeleted) bookmarks, \(urlDeleted) URLs + deleteAll OK)"
            : "CoreAI cache purge finished with warnings: \(errs.joined(separator: "; "))"
        print("[CoreAICache] \(msg)")
        return msg
    }
}

// MARK: - Weight Component Inventory

struct WeightComponentStatus: Identifiable {
    let id: String
    let title: String
    let subtitle: String
    let approxGB: Double
    let isOptional: Bool
    var isInstalled: Bool
    var localBytes: Int64
}

private struct HFTreeEntry: Decodable {
    let type: String
    let path: String
    let size: Int64?
}

private struct PlannedDownload {
    let url: URL
    let destination: URL
    let displayName: String
    let expectedBytes: Int64
}

// MARK: - Streaming Disk-Direct Resumable File Downloader (Zero RAM Buffering for 13+ GB Files)

private final class ResumableFileDownloader: NSObject, URLSessionDataDelegate {
    private var session: URLSession!
    private var task: URLSessionDataTask?
    private var fileHandle: FileHandle?
    private var partURL: URL?
    private var destURL: URL?
    private var hfToken: String = ""
    private var resumeOffset: Int64 = 0
    private var writtenBytes: Int64 = 0
    private var expectedTotal: Int64 = 0
    private var onProgress: ((Int64, Int64) -> Void)?
    private var continuation: CheckedContinuation<Void, Error>?
    private var finished = false

    override init() {
        super.init()
        let cfg = URLSessionConfiguration.default
        cfg.waitsForConnectivity = true
        cfg.timeoutIntervalForRequest = 60
        cfg.timeoutIntervalForResource = 60 * 60 * 6 // 6 hours for large cellular/Wi-Fi weights
        cfg.allowsCellularAccess = true
        self.session = URLSession(configuration: cfg, delegate: self, delegateQueue: nil)
    }

    func cancel() {
        task?.cancel()
    }

    func invalidate() {
        task?.cancel()
        session.invalidateAndCancel()
    }

    func download(
        from url: URL,
        to destination: URL,
        expectedBytes: Int64,
        hfToken: String,
        onProgress: @escaping (Int64, Int64) -> Void
    ) async throws {
        let fm = FileManager.default
        try fm.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)

        // Skip if final file already exists with expected size
        if let attrs = try? fm.attributesOfItem(atPath: destination.path),
           let fsize = attrs[.size] as? Int64,
           fsize > 0,
           (expectedBytes <= 0 || fsize == expectedBytes) {
            onProgress(fsize, fsize)
            return
        }

        let part = destination.appendingPathExtension("part")
        var offset: Int64 = 0
        if let attrs = try? fm.attributesOfItem(atPath: part.path),
           let psize = attrs[.size] as? Int64, psize > 0 {
            if expectedBytes > 0 && psize >= expectedBytes {
                try? fm.removeItem(at: part)
                offset = 0
            } else {
                offset = psize
            }
        }

        self.partURL = part
        self.destURL = destination
        self.hfToken = hfToken.trimmingCharacters(in: .whitespacesAndNewlines)
        self.resumeOffset = offset
        self.writtenBytes = offset
        self.expectedTotal = expectedBytes
        self.onProgress = onProgress
        self.finished = false

        var req = URLRequest(url: url)
        req.httpMethod = "GET"
        if !self.hfToken.isEmpty {
            req.setValue("Bearer \(self.hfToken)", forHTTPHeaderField: "Authorization")
        }
        if offset > 0 {
            req.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range")
        }

        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
                self.continuation = cont
                let t = self.session.dataTask(with: req)
                self.task = t
                t.resume()
            }
        } onCancel: {
            self.cancel()
        }
    }

    private func completeOnce(_ result: Result<Void, Error>) {
        guard !finished else { return }
        finished = true
        try? fileHandle?.close()
        fileHandle = nil
        task = nil
        let cont = continuation
        continuation = nil
        switch result {
        case .success: cont?.resume()
        case .failure(let err): cont?.resume(throwing: err)
        }
    }

    // Strip Authorization header on cross-origin redirects (HF redirects to signed CDN/XetHub/S3 URLs)
    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        var nextReq = request
        let oldHost = task.originalRequest?.url?.host?.lowercased() ?? ""
        let newHost = request.url?.host?.lowercased() ?? ""
        if !newHost.isEmpty && newHost != oldHost && !newHost.hasSuffix("huggingface.co") {
            nextReq.setValue(nil, forHTTPHeaderField: "Authorization")
        }
        completionHandler(nextReq)
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let http = response as? HTTPURLResponse, let part = partURL else {
            completionHandler(.cancel)
            completeOnce(.failure(NSError(domain: "HFDownloader", code: -1, userInfo: [NSLocalizedDescriptionKey: "Invalid HTTP response"])))
            return
        }
        let code = http.statusCode
        guard code == 200 || code == 206 else {
            completionHandler(.cancel)
            let msg = code == 401 || code == 403
                ? "HTTP \(code) Unauthorized — add a Hugging Face token if the repo is private."
                : "HTTP \(code) while fetching \(dataTask.originalRequest?.url?.lastPathComponent ?? "file")"
            completeOnce(.failure(NSError(domain: "HFDownloader", code: code, userInfo: [NSLocalizedDescriptionKey: msg])))
            return
        }

        let fm = FileManager.default
        do {
            if code == 200 {
                // Server ignored Range or fresh download: truncate and start from 0
                if fm.fileExists(atPath: part.path) {
                    try fm.removeItem(at: part)
                }
                fm.createFile(atPath: part.path, contents: nil)
                resumeOffset = 0
                writtenBytes = 0
                if response.expectedContentLength > 0 {
                    expectedTotal = response.expectedContentLength
                }
            } else {
                // 206 Partial Content: append to existing .part
                if !fm.fileExists(atPath: part.path) {
                    fm.createFile(atPath: part.path, contents: nil)
                    resumeOffset = 0
                    writtenBytes = 0
                }
                if response.expectedContentLength > 0 {
                    expectedTotal = resumeOffset + response.expectedContentLength
                }
            }
            let fh = try FileHandle(forWritingTo: part)
            if code == 206 && resumeOffset > 0 {
                try fh.seekToEnd()
            }
            self.fileHandle = fh
            onProgress?(writtenBytes, expectedTotal)
            completionHandler(.allow)
        } catch {
            completionHandler(.cancel)
            completeOnce(.failure(error))
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard !finished, let fh = fileHandle else { return }
        do {
            try fh.write(contentsOf: data)
            writtenBytes += Int64(data.count)
            onProgress?(writtenBytes, expectedTotal)
        } catch {
            dataTask.cancel()
            completeOnce(.failure(error))
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard !finished else { return }
        if let error {
            completeOnce(.failure(error))
            return
        }
        guard let part = partURL, let dest = destURL else {
            completeOnce(.failure(NSError(domain: "HFDownloader", code: -2, userInfo: [NSLocalizedDescriptionKey: "Missing file URL"])))
            return
        }
        do {
            try fileHandle?.synchronize()
            try fileHandle?.close()
            fileHandle = nil
            let fm = FileManager.default
            if fm.fileExists(atPath: dest.path) {
                try fm.removeItem(at: dest)
            }
            try fm.moveItem(at: part, to: dest)
            onProgress?(writtenBytes, max(expectedTotal, writtenBytes))
            completeOnce(.success(()))
        } catch {
            completeOnce(.failure(error))
        }
    }
}

// MARK: - Parallel Multi-Range Resumable Downloader (6x concurrent HTTP Range + pwrite)

private struct RangeChunkState: Codable, Sendable {
    var start: Int64
    var cur: Int64
    var end: Int64
}

private struct ParallelChunksManifest: Codable, Sendable {
    let totalBytes: Int64
    var chunks: [RangeChunkState]
}

private final class ParallelByteTracker: @unchecked Sendable {
    private let lock = NSLock()
    private var completed: Int64
    private let initialCompleted: Int64
    private let startTime: CFAbsoluteTime
    private var lastEmit: CFAbsoluteTime = 0

    init(initialBytes: Int64) {
        self.completed = initialBytes
        self.initialCompleted = initialBytes
        self.startTime = CFAbsoluteTimeGetCurrent()
    }

    func add(_ delta: Int64, forceEmit: Bool = false) -> (completed: Int64, mbps: Double)? {
        lock.lock()
        completed += delta
        let now = CFAbsoluteTimeGetCurrent()
        let shouldEmit = forceEmit || (now - lastEmit >= 0.12)
        if shouldEmit {
            lastEmit = now
            let tot = completed
            let elapsed = max(now - startTime, 0.15)
            let net = max(Int64(0), tot - initialCompleted)
            let mbps = Double(net) / (1024.0 * 1024.0) / elapsed
            lock.unlock()
            return (tot, mbps)
        }
        lock.unlock()
        return nil
    }

    func snapshot() -> Int64 {
        lock.lock()
        let v = completed
        lock.unlock()
        return v
    }
}

private final class RangeSliceDownloader: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private lazy var session: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 60
        cfg.timeoutIntervalForResource = 60 * 60 * 6
        cfg.waitsForConnectivity = true
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        cfg.httpMaximumConnectionsPerHost = 2
        return URLSession(configuration: cfg, delegate: self, delegateQueue: nil)
    }()

    private let fd: Int32
    private var curOffset: Int64
    private let endOffset: Int64
    private var onBytes: ((Int64, Int64) -> Void)?
    private var continuation: CheckedContinuation<Void, Error>?
    private var task: URLSessionDataTask?
    private var finished = false
    private let stateLock = NSLock()

    init(fd: Int32, startOffset: Int64, endOffset: Int64) {
        self.fd = fd
        self.curOffset = startOffset
        self.endOffset = endOffset
        super.init()
    }

    func cancel() {
        stateLock.lock()
        let t = task
        stateLock.unlock()
        t?.cancel()
    }

    func invalidate() {
        cancel()
        session.invalidateAndCancel()
    }

    func run(url: URL, hfToken: String, onBytes: @escaping (Int64, Int64) -> Void) async throws {
        guard curOffset <= endOffset else { return }
        self.onBytes = onBytes
        self.finished = false

        var req = URLRequest(url: url)
        req.httpMethod = "GET"
        req.setValue("bytes=\(curOffset)-\(endOffset)", forHTTPHeaderField: "Range")
        let tok = hfToken.trimmingCharacters(in: .whitespacesAndNewlines)
        if !tok.isEmpty {
            req.setValue("Bearer \(tok)", forHTTPHeaderField: "Authorization")
        }

        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
                self.stateLock.lock()
                self.continuation = cont
                let t = self.session.dataTask(with: req)
                self.task = t
                self.stateLock.unlock()
                t.resume()
            }
        } onCancel: {
            self.cancel()
        }
    }

    private func completeOnce(_ result: Result<Void, Error>) {
        stateLock.lock()
        guard !finished else {
            stateLock.unlock()
            return
        }
        finished = true
        let cont = continuation
        continuation = nil
        task = nil
        stateLock.unlock()
        switch result {
        case .success: cont?.resume()
        case .failure(let err): cont?.resume(throwing: err)
        }
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        var nextReq = request
        let oldHost = task.originalRequest?.url?.host?.lowercased() ?? ""
        let newHost = request.url?.host?.lowercased() ?? ""
        if !newHost.isEmpty && newHost != oldHost && !newHost.hasSuffix("huggingface.co") {
            nextReq.setValue(nil, forHTTPHeaderField: "Authorization")
        }
        completionHandler(nextReq)
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let http = response as? HTTPURLResponse else {
            completionHandler(.cancel)
            completeOnce(.failure(NSError(domain: "HFDownloader", code: -10, userInfo: [NSLocalizedDescriptionKey: "Invalid HTTP response"])))
            return
        }
        if http.statusCode == 206 {
            completionHandler(.allow)
            return
        }
        completionHandler(.cancel)
        let code = http.statusCode == 200 ? -206 : http.statusCode
        let msg = http.statusCode == 200
            ? "Server returned 200 instead of 206 Partial Content"
            : "HTTP \(http.statusCode) while fetching \(dataTask.originalRequest?.url?.lastPathComponent ?? "chunk")"
        completeOnce(.failure(NSError(domain: "HFDownloader", code: code, userInfo: [NSLocalizedDescriptionKey: msg])))
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        if data.isEmpty { return }
        let expectedRem = endOffset - curOffset + 1
        let take = Int(min(Int64(data.count), max(Int64(0), expectedRem)))
        guard take > 0 else { return }

        var writeErr: Int32 = 0
        data.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return }
            var written = 0
            while written < take {
                let n = Darwin.pwrite(fd, base.advanced(by: written), take - written, off_t(curOffset + Int64(written)))
                if n <= 0 {
                    writeErr = errno
                    break
                }
                written += n
            }
        }
        if writeErr != 0 {
            dataTask.cancel()
            completeOnce(.failure(NSError(domain: NSPOSIXErrorDomain, code: Int(writeErr), userInfo: [NSLocalizedDescriptionKey: "Disk write error (\(writeErr))"])))
            return
        }
        curOffset += Int64(take)
        onBytes?(Int64(take), curOffset)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let error {
            completeOnce(.failure(error))
            return
        }
        if curOffset <= endOffset {
            completeOnce(.failure(NSError(domain: "HFDownloader", code: -11, userInfo: [NSLocalizedDescriptionKey: "Range chunk ended early (\(curOffset)/\(endOffset + 1))"])))
            return
        }
        completeOnce(.success(()))
    }
}

private final class ParallelManifestStore: @unchecked Sendable {
    private let lock = NSLock()
    private var manifest: ParallelChunksManifest
    private var bytesSinceSave: Int64 = 0
    private let stateURL: URL

    init(manifest: ParallelChunksManifest, stateURL: URL) {
        self.manifest = manifest
        self.stateURL = stateURL
    }

    func chunk(at idx: Int) -> RangeChunkState {
        lock.withLock { manifest.chunks[idx] }
    }

    func recordProgress(idx: Int, newCur: Int64, delta: Int64, endOffset: Int64) {
        lock.withLock {
            manifest.chunks[idx].cur = newCur
            bytesSinceSave += delta
            if bytesSinceSave >= 4_194_304 || newCur > endOffset {
                bytesSinceSave = 0
                if let enc = try? JSONEncoder().encode(manifest) {
                    try? enc.write(to: stateURL, options: .atomic)
                }
            }
        }
    }

    func flush() {
        lock.withLock {
            if let enc = try? JSONEncoder().encode(manifest) {
                try? enc.write(to: stateURL, options: .atomic)
            }
        }
    }
}

private final class AtomicSmallQueue: @unchecked Sendable {
    private let lock = NSLock()
    private var nextIdx = 0
    private var finished = 0
    let total: Int

    init(total: Int) { self.total = total }

    func claimNext() -> Int? {
        lock.withLock {
            guard nextIdx < total else { return nil }
            let i = nextIdx
            nextIdx += 1
            return i
        }
    }

    func markDone() -> Int {
        lock.withLock {
            finished += 1
            return finished
        }
    }
}

private final class ParallelRangeFileDownloader: @unchecked Sendable {
    private let lock = NSLock()
    private var activeSlices: [RangeSliceDownloader] = []
    private var cancelled = false

    func cancel() {
        let slices: [RangeSliceDownloader] = lock.withLock {
            cancelled = true
            return activeSlices
        }
        for s in slices { s.cancel() }
    }

    private func registerSlice(_ slice: RangeSliceDownloader) -> Bool {
        lock.withLock {
            if cancelled { return false }
            activeSlices.append(slice)
            return true
        }
    }

    func download(
        from url: URL,
        to destination: URL,
        expectedBytes: Int64,
        streams: Int = 6,
        hfToken: String,
        onDelta: @escaping @Sendable (Int64) -> Void
    ) async throws {
        let fm = FileManager.default
        try fm.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        let partURL = destination.appendingPathExtension("part")
        let stateURL = destination.appendingPathExtension("part.chunks.json")

        // If an older single-stream .part exists without a chunk manifest, preserve it via single-stream resume!
        if fm.fileExists(atPath: partURL.path) && !fm.fileExists(atPath: stateURL.path) {
            let legacySize = (try? fm.attributesOfItem(atPath: partURL.path)[.size] as? Int64) ?? 0
            if legacySize > 0 && legacySize < expectedBytes {
                let single = ResumableFileDownloader()
                defer { single.invalidate() }
                var prev = legacySize
                try await single.download(from: url, to: destination, expectedBytes: expectedBytes, hfToken: hfToken) { written, _ in
                    let d = written - prev
                    if d > 0 { prev = written; onDelta(d) }
                }
                return
            }
        }

        // Load or initialize N disjoint chunk ranges
        var manifest: ParallelChunksManifest
        if fm.fileExists(atPath: partURL.path),
           let data = try? Data(contentsOf: stateURL),
           let loaded = try? JSONDecoder().decode(ParallelChunksManifest.self, from: data),
           loaded.totalBytes == expectedBytes, !loaded.chunks.isEmpty {
            manifest = loaded
        } else {
            let n = max(2, min(streams, 8))
            let chunkSz = (expectedBytes + Int64(n) - 1) / Int64(n)
            var chunks: [RangeChunkState] = []
            var off: Int64 = 0
            while off < expectedBytes {
                let end = min(expectedBytes - 1, off + chunkSz - 1)
                chunks.append(RangeChunkState(start: off, cur: off, end: end))
                off = end + 1
            }
            manifest = ParallelChunksManifest(totalBytes: expectedBytes, chunks: chunks)
            if fm.fileExists(atPath: partURL.path) { try? fm.removeItem(at: partURL) }
            if let enc = try? JSONEncoder().encode(manifest) { try? enc.write(to: stateURL, options: .atomic) }
        }

        let fd = Darwin.open(partURL.path, O_CREAT | O_RDWR, 0o644)
        guard fd >= 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno), userInfo: [NSLocalizedDescriptionKey: "Failed to open \(partURL.lastPathComponent)"])
        }
        defer { Darwin.close(fd) }
        if Darwin.ftruncate(fd, off_t(expectedBytes)) != 0 {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno), userInfo: [NSLocalizedDescriptionKey: "Failed to pre-size \(partURL.lastPathComponent)"])
        }

        let store = ParallelManifestStore(manifest: manifest, stateURL: stateURL)
        let chunkCount = manifest.chunks.count
        do {
            try await withThrowingTaskGroup(of: Void.self) { group in
                for idx in 0..<chunkCount {
                    group.addTask {
                        var attempts = 0
                        while true {
                            try Task.checkCancellation()
                            let c = store.chunk(at: idx)
                            if c.cur > c.end { break }

                            let slice = RangeSliceDownloader(fd: fd, startOffset: c.cur, endOffset: c.end)
                            if !self.registerSlice(slice) {
                                slice.invalidate()
                                throw CancellationError()
                            }

                            do {
                                try await slice.run(url: url, hfToken: hfToken) { delta, newCur in
                                    onDelta(delta)
                                    store.recordProgress(idx: idx, newCur: newCur, delta: delta, endOffset: c.end)
                                }
                                slice.invalidate()
                                break
                            } catch {
                                slice.invalidate()
                                store.flush()
                                let nsErr = error as NSError
                                if error is CancellationError || (error as? URLError)?.code == .cancelled || nsErr.code == -206 {
                                    throw error
                                }
                                attempts += 1
                                if attempts >= 3 { throw error }
                                try await Task.sleep(nanoseconds: 1_500_000_000)
                            }
                        }
                    }
                }
                try await group.waitForAll()
            }
        } catch {
            store.flush()
            let nsErr = error as NSError
            if nsErr.code == -206 {
                // Fallback cleanly to single-stream download if CDN rejected Range
                try? fm.removeItem(at: stateURL)
                try? fm.removeItem(at: partURL)
                let single = ResumableFileDownloader()
                defer { single.invalidate() }
                var prev: Int64 = 0
                try await single.download(from: url, to: destination, expectedBytes: expectedBytes, hfToken: hfToken) { written, _ in
                    let d = written - prev
                    if d > 0 { prev = written; onDelta(d) }
                }
                return
            }
            throw error
        }

        Darwin.fsync(fd)
        if fm.fileExists(atPath: destination.path) { try fm.removeItem(at: destination) }
        try fm.moveItem(at: partURL, to: destination)
        try? fm.removeItem(at: stateURL)
    }

    static func resumedBytes(for destination: URL, expectedBytes: Int64) -> Int64 {
        let fm = FileManager.default
        let partURL = destination.appendingPathExtension("part")
        let stateURL = destination.appendingPathExtension("part.chunks.json")
        guard fm.fileExists(atPath: partURL.path) else { return 0 }
        if let data = try? Data(contentsOf: stateURL),
           let loaded = try? JSONDecoder().decode(ParallelChunksManifest.self, from: data),
           loaded.totalBytes == expectedBytes {
            return loaded.chunks.reduce(Int64(0)) { $0 + max(Int64(0), min($1.cur, $1.end + 1) - $1.start) }
        }
        return (try? fm.attributesOfItem(atPath: partURL.path)[.size] as? Int64) ?? 0
    }
}

// MARK: - Model Weights Manager & HF Downloader ViewModel

@MainActor
final class ModelWeightsManager: ObservableObject {
    nonisolated static let aneSubdir = "ane_h19p_m2_p64_int8"
    nonisolated static let aneSubdirP128 = "ane_h19p_m2_p128_int8"
    nonisolated static let aneSubdirT6 = "ane_h19p_m2_t6_int8"
    nonisolated static let aneSubdirShExp40 = "ane_h19p_m2_shexp40_int8"
    nonisolated static let ggufFileName = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
    nonisolated static let pleFileName  = "Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
    nonisolated static let mtpFileName  = "mtp-Qwen4-35B-A3B-Q4_K.gguf"
    nonisolated static let aneBundles   = [
        "chunk_00_03.aimodelc",
        "chunk_04_07.aimodelc",
        "chunk_08_11.aimodelc",
        "chunk_12_15.aimodelc",
        "chunk_16_19.aimodelc",
        "chunk_20_23.aimodelc",
        "chunk_24_27.aimodelc",
        "chunk_28_31.aimodelc",
        "chunk_32_35.aimodelc",
        "chunk_36_39.aimodelc",
    ]
    nonisolated static let aneT6DecodeBundles = [
        "chunk_00_03.aimodelc",
        "chunk_16_19.aimodelc",
    ]

    static var detectedDeviceArch: String {
        AIModel.deviceArchitectureName
    }

    // For iPhone, allow Apple A20 / A20 Pro (h19p) only for now
    static var isSupportedIphoneA20: Bool {
        let arch = detectedDeviceArch.lowercased()
        return arch.hasPrefix("h19")
    }

    // CoreAI MPSGraph 7.1.2 / Mode-2 ANE bundles crash CoreAICompiler on iOS 27.0 / 27.1.
    static let minimumSupportedIOS = OperatingSystemVersion(majorVersion: 27, minorVersion: 2, patchVersion: 0)

    static var detectedIOSVersion: String {
        let v = ProcessInfo.processInfo.operatingSystemVersion
        return v.patchVersion > 0
            ? "\(v.majorVersion).\(v.minorVersion).\(v.patchVersion)"
            : "\(v.majorVersion).\(v.minorVersion)"
    }

    static var isSupportedIOSVersion: Bool {
        ProcessInfo.processInfo.isOperatingSystemAtLeast(minimumSupportedIOS)
    }

    static func activeAneDir() -> URL {
        let docs = documentsDir
        let p128 = docs.appendingPathComponent(aneSubdirP128)
        if FileManager.default.fileExists(atPath: p128.appendingPathComponent("chunk_00_03.aimodelc/metadata.json").path) {
            return p128
        }
        return docs.appendingPathComponent(aneSubdir)
    }

    static func activeSmallWeightsDir() -> URL {
        let fm = FileManager.default
        let docs = documentsDir
        for cand in [
            docs.appendingPathComponent(aneSubdir),
            docs.appendingPathComponent(aneSubdirP128),
            docs.appendingPathComponent("ane_h19p_chunks4"),
            docs,
        ] {
            if fm.fileExists(atPath: cand.appendingPathComponent("small_weights.bin").path) &&
               fm.fileExists(atPath: cand.appendingPathComponent("small_weights_manifest.json").path) {
                return cand
            }
        }
        return docs.appendingPathComponent(aneSubdir)
    }

    // Configurable Hugging Face repos (persisted in UserDefaults)
    @Published var coreAIRepo: String {
        didSet { UserDefaults.standard.set(coreAIRepo, forKey: "q4_hf_coreai_repo") }
    }
    @Published var useSingleRepo: Bool {
        didSet { UserDefaults.standard.set(useSingleRepo, forKey: "q4_hf_single_repo") }
    }
    @Published var ggufURLString: String {
        didSet { UserDefaults.standard.set(ggufURLString, forKey: "q4_hf_gguf_url") }
    }
    @Published var pleURLString: String {
        didSet { UserDefaults.standard.set(pleURLString, forKey: "q4_hf_ple_url") }
    }
    @Published var mtpURLString: String {
        didSet { UserDefaults.standard.set(mtpURLString, forKey: "q4_hf_mtp_url") }
    }
    @Published var includeMtpWeights: Bool {
        didSet { UserDefaults.standard.set(includeMtpWeights, forKey: "q4_hf_include_mtp") }
    }
    @Published var hfToken: String {
        didSet { UserDefaults.standard.set(hfToken, forKey: "q4_hf_token") }
    }

    // Live download state
    @Published var components: [WeightComponentStatus] = []
    @Published var cachedCoreAIEntries: [CoreAICacheEntryRecord] = []
    @Published var cacheStatusNote: String = ""
    @Published var isDownloading: Bool = false
    @Published var statusLine: String = "Checking local weights..."
    @Published var currentFileName: String = ""
    @Published var fileCompletedBytes: Int64 = 0
    @Published var fileTotalBytes: Int64 = 0
    @Published var totalCompletedBytes: Int64 = 0
    @Published var totalExpectedBytes: Int64 = 0
    @Published var speedMBps: Double = 0
    @Published var errorMessage: String? = nil
    @Published var freeDiskGB: Double = 0

    private var downloadTask: Task<Void, Never>?
    private var activeDownloader: ResumableFileDownloader?
    private var activeParallelDownloader: ParallelRangeFileDownloader?

    static var documentsDir: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
    }

    init() {
        let ud = UserDefaults.standard
        self.coreAIRepo = ud.string(forKey: "q4_hf_coreai_repo") ?? "anemll/Qwen4-35B-A3B-CoreAI-ANE"
        self.useSingleRepo = (ud.object(forKey: "q4_hf_single_repo") as? Bool) ?? true
        self.ggufURLString = ud.string(forKey: "q4_hf_gguf_url")
            ?? "https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE/resolve/main/\(Self.ggufFileName)"
        self.pleURLString = ud.string(forKey: "q4_hf_ple_url")
            ?? "https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE/resolve/main/\(Self.pleFileName)"
        self.mtpURLString = ud.string(forKey: "q4_hf_mtp_url")
            ?? "https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE/resolve/main/\(Self.mtpFileName)"
        self.includeMtpWeights = (ud.object(forKey: "q4_hf_include_mtp") as? Bool) ?? true
        self.hfToken = ud.string(forKey: "q4_hf_token") ?? ""
        refreshLocalStatus()
    }

    static func hasAllRequiredWeights() -> Bool {
        let fm = FileManager.default
        let docs = documentsDir
        let aneDir = activeAneDir()
        let t6Dir = docs.appendingPathComponent(aneSubdirT6)
        let shDir = docs.appendingPathComponent(aneSubdirShExp40)
        let smallDir = activeSmallWeightsDir()

        for bundle in aneBundles {
            let meta = aneDir.appendingPathComponent(bundle).appendingPathComponent("metadata.json")
            if !fm.fileExists(atPath: meta.path) { return false }
        }
        for bundle in aneT6DecodeBundles {
            let meta = t6Dir.appendingPathComponent(bundle).appendingPathComponent("metadata.json")
            if !fm.fileExists(atPath: meta.path) { return false }
        }
        let shMeta = shDir.appendingPathComponent("shexp_all40_t6.aimodelc/metadata.json")
        if !fm.fileExists(atPath: shMeta.path) { return false }

        let smallBin = smallDir.appendingPathComponent("small_weights.bin")
        let smallMan = smallDir.appendingPathComponent("small_weights_manifest.json")
        guard fileSize(smallBin) > 400_000_000, fm.fileExists(atPath: smallMan.path) else { return false }

        let gguf = docs.appendingPathComponent(ggufFileName)
        let ple  = docs.appendingPathComponent(pleFileName)
        let mtp  = docs.appendingPathComponent(mtpFileName)
        guard fileSize(gguf) > 10_000_000_000, fileSize(ple) > 10_000_000_000, fileSize(mtp) > 1_000_000_000 else { return false }
        return true
    }

    var allRequiredReady: Bool {
        Self.hasAllRequiredWeights()
    }

    private static func fileSize(_ url: URL) -> Int64 {
        (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int64) ?? 0
    }

    private static func directorySize(_ url: URL) -> Int64 {
        let fm = FileManager.default
        guard let en = fm.enumerator(at: url, includingPropertiesForKeys: [.fileSizeKey], options: [.skipsHiddenFiles]) else { return 0 }
        var sum: Int64 = 0
        for case let f as URL in en {
            if let v = try? f.resourceValues(forKeys: [.fileSizeKey]).fileSize {
                sum += Int64(v)
            }
        }
        return sum
    }

    func refreshLocalStatus() {
        let fm = FileManager.default
        let docs = Self.documentsDir
        let aneDir = Self.activeAneDir()
        let t6Dir = docs.appendingPathComponent(Self.aneSubdirT6)
        let shDir = docs.appendingPathComponent(Self.aneSubdirShExp40)
        let smallDir = Self.activeSmallWeightsDir()

        // Check free disk space
        if let vals = try? docs.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let free = vals.volumeAvailableCapacityForImportantUsage {
            freeDiskGB = Double(free) / 1e9
        }

        // 1. CoreAI ANE prefill bundles (10 p128 INT8 Mode-2 .aimodelc)
        let bundlesOK = Self.aneBundles.allSatisfy {
            fm.fileExists(atPath: aneDir.appendingPathComponent($0).appendingPathComponent("metadata.json").path)
        }
        let bundlesBytes = Self.aneBundles.reduce(Int64(0)) { $0 + Self.directorySize(aneDir.appendingPathComponent($1)) }

        // 1b. CoreAI ANE decode bundles (6L t6-only INT8 GDN + 40L INT8 ShExp)
        let t6OK = Self.aneT6DecodeBundles.allSatisfy {
            fm.fileExists(atPath: t6Dir.appendingPathComponent($0).appendingPathComponent("metadata.json").path)
        }
        let shOK = fm.fileExists(atPath: shDir.appendingPathComponent("shexp_all40_t6.aimodelc/metadata.json").path)
        let decodeAneOK = t6OK && shOK
        let decodeAneBytes = Self.aneT6DecodeBundles.reduce(Int64(0)) { $0 + Self.directorySize(t6Dir.appendingPathComponent($1)) }
            + Self.directorySize(shDir.appendingPathComponent("shexp_all40_t6.aimodelc"))

        // 2. Metal 4 small_weights.bin + manifest
        let smallBinBytes = Self.fileSize(smallDir.appendingPathComponent("small_weights.bin"))
        let smallManOK = fm.fileExists(atPath: smallDir.appendingPathComponent("small_weights_manifest.json").path)
        let smallOK = smallBinBytes > 400_000_000 && smallManOK

        // 3. Routed MoE + Embeddings GGUF
        let ggufBytes = Self.fileSize(docs.appendingPathComponent(Self.ggufFileName))
        let ggufOK = ggufBytes > 10_000_000_000

        // 4. Engram PLE IQ4_NL table
        let pleBytes = Self.fileSize(docs.appendingPathComponent(Self.pleFileName))
        let pleOK = pleBytes > 10_000_000_000

        // 5. MTP5 blk.40 Routed MoE (optional, recommended)
        let mtpBytes = Self.fileSize(docs.appendingPathComponent(Self.mtpFileName))
        let mtpOK = mtpBytes > 1_000_000_000

        components = [
            WeightComponentStatus(
                id: "ane_p128",
                title: "CoreAI ANE Prefill (A20 Mode-2 INT8)",
                subtitle: "10× GDN p128+p32 bundles (30L wavefront prefill)",
                approxGB: 1.04,
                isOptional: false,
                isInstalled: bundlesOK,
                localBytes: bundlesBytes
            ),
            WeightComponentStatus(
                id: "ane_decode",
                title: "CoreAI ANE Decode (6L GDN + 40L ShExp)",
                subtitle: "2× t6 GDN chunks + 40L Shared Expert (46 ANE/cyc)",
                approxGB: 0.33,
                isOptional: false,
                isInstalled: decodeAneOK,
                localBytes: decodeAneBytes
            ),
            WeightComponentStatus(
                id: "small",
                title: "Metal 4 Meta Weights",
                subtitle: "small_weights.bin + manifest (mHC/Router/PLE/MTP)",
                approxGB: 0.51,
                isOptional: false,
                isInstalled: smallOK,
                localBytes: smallBinBytes
            ),
            WeightComponentStatus(
                id: "gguf",
                title: "Routed MoE + Token Emb (IQ2_S)",
                subtitle: Self.ggufFileName,
                approxGB: 13.39,
                isOptional: false,
                isInstalled: ggufOK,
                localBytes: ggufBytes
            ),
            WeightComponentStatus(
                id: "ple",
                title: "Engram 20.5B PLE Table (IQ4_NL)",
                subtitle: Self.pleFileName,
                approxGB: 11.52,
                isOptional: false,
                isInstalled: pleOK,
                localBytes: pleBytes
            ),
            WeightComponentStatus(
                id: "mtp",
                title: "MTP5 Drafter MoE (Q4_K)",
                subtitle: Self.mtpFileName,
                approxGB: 1.58,
                isOptional: false,
                isInstalled: mtpOK,
                localBytes: mtpBytes
            ),
        ]

        if allRequiredReady {
            statusLine = "All required weights installed and ready."
        } else {
            let missingGB = components.filter { !$0.isInstalled && (!$0.isOptional || includeMtpWeights) }
                .reduce(0.0) { $0 + $1.approxGB }
            statusLine = String(format: "Missing ~%.2f GB of weights. Tap Download to fetch from Hugging Face.", missingGB)
        }

        Task {
            let logged = await CoreAICacheLedger.shared.allEntries()
            await MainActor.run {
                self.cachedCoreAIEntries = logged
            }
        }
    }

    func startDownload(onComplete: @escaping () -> Void) {
        guard !isDownloading else { return }
        guard Self.isSupportedIphoneA20 else {
            errorMessage = "Unsupported iPhone chip (\(Self.detectedDeviceArch)). Anemll Forge requires Apple A20 / A20 Pro (h19p) for CoreAI ANE Mode-2."
            statusLine = "Apple A20 (h19p) required."
            return
        }
        guard Self.isSupportedIOSVersion else {
            errorMessage = "Unsupported iOS version (iOS \(Self.detectedIOSVersion)). Anemll Forge requires iOS 27.2 or later for CoreAI ANE Mode-2 bundles. Please update iOS in Settings."
            statusLine = "iOS 27.2 or later required."
            return
        }
        errorMessage = nil
        isDownloading = true
        UIApplication.shared.isIdleTimerDisabled = true

        let repo = coreAIRepo.trimmingCharacters(in: .whitespacesAndNewlines)
        let singleRepo = useSingleRepo
        let token = hfToken.trimmingCharacters(in: .whitespacesAndNewlines)
        let ggufURL = ggufURLString.trimmingCharacters(in: .whitespacesAndNewlines)
        let pleURL  = pleURLString.trimmingCharacters(in: .whitespacesAndNewlines)
        let mtpURL  = mtpURLString.trimmingCharacters(in: .whitespacesAndNewlines)
        let wantMtp = true

        downloadTask = Task {
            let downloader = ResumableFileDownloader()
            let parallelDl = ParallelRangeFileDownloader()
            self.activeDownloader = downloader
            self.activeParallelDownloader = parallelDl
            defer {
                downloader.invalidate()
                parallelDl.cancel()
                self.activeDownloader = nil
                self.activeParallelDownloader = nil
                self.isDownloading = false
                self.speedMBps = 0
                self.refreshLocalStatus()
            }

            do {
                self.statusLine = "Querying Hugging Face file tree for \(repo)..."
                var plan: [PlannedDownload] = []

                // 1. Enumerate A20 Mode-2 INT8 ANE folders via HF API
                //    - ane_h19p_m2_p128_int8 (10 chunks for 30L wavefront prefill)
                //    - ane_h19p_m2_t6_int8 (chunk_00_03 + chunk_16_19 for 6L decode GDN)
                //    - ane_h19p_m2_shexp40_int8 (shexp_all40_t6.aimodelc for 40L ANE ShExp)
                var hasSmallBinInPlan = false
                var hasSmallManInPlan = false
                let docsDir = Self.documentsDir

                func enqueueTree(_ subpath: String, filterPrefix: [String]? = nil) async throws {
                    let entries = try await self.fetchHFTree(repo: repo, subpath: subpath, token: token)
                    for entry in entries where entry.type == "file" {
                        if let prefixes = filterPrefix {
                            let ok = prefixes.contains { entry.path.hasPrefix("\(subpath)/\($0)/") || entry.path == "\(subpath)/\($0)" }
                            if !ok { continue }
                        }
                        let encodedPath = entry.path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? entry.path
                        guard let url = URL(string: "https://huggingface.co/\(repo)/resolve/main/\(encodedPath)") else { continue }
                        if entry.path.hasSuffix("/small_weights.bin") || entry.path == "small_weights.bin" { hasSmallBinInPlan = true }
                        if entry.path.hasSuffix("/small_weights_manifest.json") || entry.path == "small_weights_manifest.json" { hasSmallManInPlan = true }
                        let dest = docsDir.appendingPathComponent(entry.path)
                        plan.append(PlannedDownload(
                            url: url,
                            destination: dest,
                            displayName: entry.path,
                            expectedBytes: entry.size ?? 0
                        ))
                    }
                }

                try await enqueueTree(Self.aneSubdirP128)
                try await enqueueTree(Self.aneSubdirT6, filterPrefix: Self.aneT6DecodeBundles)
                try await enqueueTree(Self.aneSubdirShExp40)

                // Ensure small_weights.bin + manifest are fetched (fallback to ane_h19p_chunks4/ or root if not inside ane_h19p_m2_p128_int8/)
                if !hasSmallBinInPlan || !hasSmallManInPlan {
                    let smallDestDir = Self.documentsDir.appendingPathComponent(Self.aneSubdir)
                    let candidates = [
                        "\(Self.aneSubdirP128)/small_weights.bin",
                        "small_weights.bin",
                        "ane_h19p_chunks4/small_weights.bin",
                    ]
                    var resolvedPrefix: String? = nil
                    for cand in candidates {
                        if let u = URL(string: "https://huggingface.co/\(repo)/resolve/main/\(cand)"),
                           let sz = try? await self.headContentLength(url: u, token: token),
                           sz > 400_000_000 {
                            resolvedPrefix = cand.replacingOccurrences(of: "small_weights.bin", with: "")
                            if !hasSmallBinInPlan {
                                plan.append(PlannedDownload(
                                    url: u,
                                    destination: smallDestDir.appendingPathComponent("small_weights.bin"),
                                    displayName: cand,
                                    expectedBytes: sz
                                ))
                            }
                            break
                        }
                    }
                    if !hasSmallManInPlan, let pfx = resolvedPrefix {
                        let manPath = "\(pfx)small_weights_manifest.json"
                        if let u = URL(string: "https://huggingface.co/\(repo)/resolve/main/\(manPath)") {
                            let sz = (try? await self.headContentLength(url: u, token: token)) ?? 50_707
                            plan.append(PlannedDownload(
                                url: u,
                                destination: smallDestDir.appendingPathComponent("small_weights_manifest.json"),
                                displayName: manPath,
                                expectedBytes: max(sz, 0)
                            ))
                        }
                    }
                }

                // 2. Add large GGUF / PLE / MTP files
                func resolveFileURL(fileName: String, customURL: String) -> URL? {
                    if singleRepo {
                        return URL(string: "https://huggingface.co/\(repo)/resolve/main/\(fileName)")
                    }
                    return URL(string: customURL)
                }

                var largeTargets: [(String, String, Int64)] = [
                    (Self.ggufFileName, ggufURL, Int64(13_386_391_840)),
                    (Self.pleFileName,  pleURL,  Int64(11_520_258_240)),
                ]
                if wantMtp {
                    largeTargets.append((Self.mtpFileName, mtpURL, Int64(1_578_429_920)))
                }

                for (fname, custom, approxSize) in largeTargets {
                    guard let url = resolveFileURL(fileName: fname, customURL: custom) else {
                        throw NSError(domain: "HFDownloader", code: -3, userInfo: [NSLocalizedDescriptionKey: "Invalid URL for \(fname)"])
                    }
                    let exactSize = (try? await self.headContentLength(url: url, token: token)) ?? approxSize
                    plan.append(PlannedDownload(
                        url: url,
                        destination: Self.documentsDir.appendingPathComponent(fname),
                        displayName: fname,
                        expectedBytes: exactSize > 0 ? exactSize : approxSize
                    ))
                }

                let totalBytes = plan.reduce(Int64(0)) { $0 + max($1.expectedBytes, 0) }
                self.totalExpectedBytes = totalBytes

                // Account for already-completed files and partially-resumed large files before starting workers
                var initialAlreadyDone: Int64 = 0
                var pendingSmall: [PlannedDownload] = []
                var pendingLarge: [PlannedDownload] = []
                for item in plan {
                    let existing = Self.fileSize(item.destination)
                    if existing > 0 && (item.expectedBytes <= 0 || existing == item.expectedBytes) {
                        initialAlreadyDone += existing
                    } else if item.expectedBytes >= 64_000_000 {
                        initialAlreadyDone += ParallelRangeFileDownloader.resumedBytes(for: item.destination, expectedBytes: item.expectedBytes)
                        pendingLarge.append(item)
                    } else {
                        pendingSmall.append(item)
                    }
                }
                self.totalCompletedBytes = initialAlreadyDone
                let tracker = ParallelByteTracker(initialBytes: initialAlreadyDone)

                // Phase 1: Download all small/medium CoreAI ANE files with 6 concurrent workers
                if !pendingSmall.isEmpty {
                    let smallTotal = pendingSmall.count
                    self.statusLine = "Downloading \(smallTotal) CoreAI ANE files (6× parallel)..."
                    let maxSmallWorkers = min(6, smallTotal)
                    let smallQ = AtomicSmallQueue(total: smallTotal)

                    try await withThrowingTaskGroup(of: Void.self) { group in
                        for _ in 0..<maxSmallWorkers {
                            group.addTask {
                                let worker = ResumableFileDownloader()
                                defer { worker.invalidate() }
                                while let myIdx = smallQ.claimNext() {
                                    try Task.checkCancellation()
                                    let item = pendingSmall[myIdx]
                                    var prevW: Int64 = 0
                                    try await worker.download(
                                        from: item.url,
                                        to: item.destination,
                                        expectedBytes: item.expectedBytes,
                                        hfToken: token
                                    ) { written, _ in
                                        let d = written - prevW
                                        if d > 0 {
                                            prevW = written
                                            if let upd = tracker.add(d) {
                                                Task { @MainActor in
                                                    self.totalCompletedBytes = upd.completed
                                                    self.speedMBps = upd.mbps
                                                }
                                            }
                                        }
                                    }
                                    let doneCnt = smallQ.markDone()
                                    let snap = tracker.snapshot()
                                    Task { @MainActor in
                                        self.currentFileName = "ANE [\(doneCnt)/\(smallTotal)] \(item.destination.lastPathComponent)"
                                        self.totalCompletedBytes = snap
                                        if doneCnt % 25 == 0 || doneCnt == smallTotal {
                                            self.refreshLocalStatus()
                                        }
                                    }
                                }
                            }
                        }
                        try await group.waitForAll()
                    }
                    self.refreshLocalStatus()
                }

                // Phase 2: Download each large file (small_weights, GGUF, PLE, MTP) with 6x parallel HTTP Range + pwrite!
                for (lIdx, item) in pendingLarge.enumerated() {
                    try Task.checkCancellation()
                    let fname = item.destination.lastPathComponent
                    self.currentFileName = "[\(lIdx + 1)/\(pendingLarge.count)] \(fname) (6× parallel)"
                    self.statusLine = "Downloading \(fname) (6× parallel streams)..."
                    self.fileCompletedBytes = ParallelRangeFileDownloader.resumedBytes(for: item.destination, expectedBytes: item.expectedBytes)
                    self.fileTotalBytes = item.expectedBytes

                    try await parallelDl.download(
                        from: item.url,
                        to: item.destination,
                        expectedBytes: item.expectedBytes,
                        streams: 6,
                        hfToken: token
                    ) { delta in
                        if let upd = tracker.add(delta) {
                            Task { @MainActor in
                                self.totalCompletedBytes = upd.completed
                                self.speedMBps = upd.mbps
                            }
                        }
                    }

                    if let upd = tracker.add(0, forceEmit: true) {
                        self.totalCompletedBytes = upd.completed
                        self.speedMBps = upd.mbps
                    }
                    self.refreshLocalStatus()
                }

                self.refreshLocalStatus()
                self.currentFileName = ""
                if self.allRequiredReady {
                    self.statusLine = "Download complete! Ready to boot Hybrid Engine."
                    onComplete()
                } else {
                    self.statusLine = "Download finished, but some required files are still missing."
                }
            } catch is CancellationError {
                self.statusLine = "Download paused (partial files kept for resume)."
            } catch let urlErr as URLError where urlErr.code == .cancelled {
                self.statusLine = "Download paused (partial files kept for resume)."
            } catch {
                self.errorMessage = error.localizedDescription
                self.statusLine = "Download failed — tap Download to resume."
            }
        }
    }

    func pauseDownload() {
        activeDownloader?.cancel()
        activeParallelDownloader?.cancel()
        downloadTask?.cancel()
    }

    func purgeCoreAICacheOnly(onBeforePurge: (() -> Void)? = nil, onAfterPurge: (() -> Void)? = nil) {
        guard !isDownloading else { return }
        onBeforePurge?()
        Task {
            let summary = await CoreAICacheLedger.shared.purgeAllLoggedAndDefault()
            await MainActor.run {
                self.cacheStatusNote = summary
                self.refreshLocalStatus()
                if Self.hasAllRequiredWeights() {
                    onAfterPurge?()
                }
            }
        }
    }

    func deleteAllWeightsAndCache(onBeforeDelete: (() -> Void)? = nil) {
        guard !isDownloading else { return }
        onBeforeDelete?()
        Task {
            // 1. Purge CoreAI system cache FIRST (while source bookmarks/URLs are still resolvable)
            let summary = await CoreAICacheLedger.shared.purgeAllLoggedAndDefault()

            // 2. Delete all local weight files & partial downloads from Documents/
            let fm = FileManager.default
            let docs = Self.documentsDir
            let targets = [
                docs.appendingPathComponent(Self.aneSubdir),
                docs.appendingPathComponent(Self.aneSubdirP128),
                docs.appendingPathComponent(Self.aneSubdirT6),
                docs.appendingPathComponent(Self.aneSubdirShExp40),
                docs.appendingPathComponent("ane_h19p_chunks4"),
                docs.appendingPathComponent("draft_head_q4_0_73k.bin"),
                docs.appendingPathComponent(Self.ggufFileName),
                docs.appendingPathComponent(Self.ggufFileName + ".part"),
                docs.appendingPathComponent(Self.ggufFileName + ".part.chunks.json"),
                docs.appendingPathComponent(Self.pleFileName),
                docs.appendingPathComponent(Self.pleFileName + ".part"),
                docs.appendingPathComponent(Self.pleFileName + ".part.chunks.json"),
                docs.appendingPathComponent(Self.mtpFileName),
                docs.appendingPathComponent(Self.mtpFileName + ".part"),
                docs.appendingPathComponent(Self.mtpFileName + ".part.chunks.json"),
                docs.appendingPathComponent("coreai_cache_log.json"),
            ]
            for u in targets { try? fm.removeItem(at: u) }

            await MainActor.run {
                self.totalCompletedBytes = 0
                self.totalExpectedBytes = 0
                self.errorMessage = nil
                self.cacheStatusNote = "\(summary) · Local weights deleted — safe to uninstall."
                self.refreshLocalStatus()
            }
        }
    }

    private func fetchHFTree(repo: String, subpath: String, token: String) async throws -> [HFTreeEntry] {
        let urlStr = "https://huggingface.co/api/models/\(repo)/tree/main/\(subpath)?recursive=true"
        guard let url = URL(string: urlStr) else {
            throw NSError(domain: "HFDownloader", code: -4, userInfo: [NSLocalizedDescriptionKey: "Invalid HF repo: \(repo)"])
        }
        var req = URLRequest(url: url)
        if !token.isEmpty {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        let (data, resp) = try await URLSession.shared.data(for: req)
        guard let http = resp as? HTTPURLResponse else {
            throw NSError(domain: "HFDownloader", code: -5, userInfo: [NSLocalizedDescriptionKey: "Invalid HF API response"])
        }
        guard http.statusCode == 200 else {
            let hint = http.statusCode == 404
                ? "Folder '\(subpath)' not found in HF repo '\(repo)'. Upload A20 Mode-2 bundles (\(Self.aneSubdirP128)/, \(Self.aneSubdirT6)/, \(Self.aneSubdirShExp40)/) or check repo name."
                : "HF API returned HTTP \(http.statusCode) for \(repo)."
            throw NSError(domain: "HFDownloader", code: http.statusCode, userInfo: [NSLocalizedDescriptionKey: hint])
        }
        return try JSONDecoder().decode([HFTreeEntry].self, from: data)
    }

    private func headContentLength(url: URL, token: String) async throws -> Int64 {
        var req = URLRequest(url: url)
        req.httpMethod = "HEAD"
        if !token.isEmpty {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        let (_, resp) = try await URLSession.shared.data(for: req)
        return resp.expectedContentLength
    }
}

// MARK: - Weights Download Sheet UI

struct ModelDownloaderSheet: View {
    @ObservedObject var mgr: ModelWeightsManager
    var onReadyToBoot: () -> Void
    var onUnloadEngine: () -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var confirmDelete = false
    @State private var confirmPurgeCache = false

    private func fmtBytes(_ b: Int64) -> String {
        if b <= 0 { return "0 MB" }
        let gb = Double(b) / 1e9
        if gb >= 1.0 { return String(format: "%.2f GB", gb) }
        return String(format: "%.1f MB", Double(b) / 1e6)
    }

    var body: some View {
        NavigationStack {
            List {
                Section {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(mgr.statusLine)
                                .font(.system(size: 13, weight: .medium))
                                .foregroundColor(mgr.allRequiredReady ? .green : .white)
                            Spacer()
                            Text(String(format: "%.1f GB free", mgr.freeDiskGB))
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundColor(mgr.freeDiskGB < 29.0 && !mgr.allRequiredReady ? .orange : .gray)
                        }

                        if mgr.isDownloading || mgr.totalExpectedBytes > 0 {
                            let frac = mgr.totalExpectedBytes > 0
                                ? min(1.0, Double(mgr.totalCompletedBytes) / Double(mgr.totalExpectedBytes))
                                : 0.0
                            ProgressView(value: frac)
                                .tint(.cyan)
                            HStack {
                                Text("\(fmtBytes(mgr.totalCompletedBytes)) / \(fmtBytes(mgr.totalExpectedBytes))")
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundColor(.cyan)
                                Spacer()
                                if mgr.speedMBps > 0.05 {
                                    let remBytes = max(Int64(0), mgr.totalExpectedBytes - mgr.totalCompletedBytes)
                                    let etaSec = Double(remBytes) / (mgr.speedMBps * 1024.0 * 1024.0)
                                    let etaStr = etaSec >= 60.0
                                        ? String(format: "%dm %02ds", Int(etaSec) / 60, Int(etaSec) % 60)
                                        : String(format: "%ds", Int(etaSec))
                                    Text(String(format: "%.1f MB/s · ETA %@", mgr.speedMBps, etaStr))
                                        .font(.system(size: 11, design: .monospaced))
                                        .foregroundColor(.mint)
                                }
                            }
                            if !mgr.currentFileName.isEmpty {
                                Text(mgr.currentFileName)
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundColor(.gray)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                            }
                        }

                        if let err = mgr.errorMessage {
                            Text(err)
                                .font(.system(size: 12))
                                .foregroundColor(.red)
                        }
                    }
                    .padding(.vertical, 4)

                    HStack(spacing: 12) {
                        if mgr.isDownloading {
                            Button(action: { mgr.pauseDownload() }) {
                                Label("Pause", systemImage: "pause.fill")
                                    .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.orange)
                        } else {
                            Button(action: {
                                mgr.startDownload {
                                    onReadyToBoot()
                                    dismiss()
                                }
                            }) {
                                Label(mgr.allRequiredReady ? "Verify / Resume Missing" : "Download Weights", systemImage: "arrow.down.circle.fill")
                                    .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.blue)
                        }

                        if mgr.allRequiredReady && !mgr.isDownloading {
                            Button("Load Model") {
                                onReadyToBoot()
                                dismiss()
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.green)
                        }
                    }
                } header: {
                    Text("Anemll Forge · Qwen4-35B-A3B (A20 Pro \(ModelWeightsManager.detectedDeviceArch))")
                }

                Section("On-Device Components") {
                    ForEach(mgr.components) { item in
                        HStack(spacing: 10) {
                            Image(systemName: item.isInstalled ? "checkmark.circle.fill" : (item.isOptional ? "circle.dashed" : "arrow.down.circle"))
                                .foregroundColor(item.isInstalled ? .green : (item.isOptional ? .gray : .orange))
                                .font(.system(size: 18))
                            VStack(alignment: .leading, spacing: 2) {
                                HStack(spacing: 6) {
                                    Text(item.title)
                                        .font(.system(size: 14, weight: .semibold))
                                    if item.isOptional {
                                        Text("Optional")
                                            .font(.system(size: 10, weight: .medium))
                                            .padding(.horizontal, 5)
                                            .padding(.vertical, 1)
                                            .background(Color.gray.opacity(0.25))
                                            .cornerRadius(4)
                                    }
                                }
                                Text(item.subtitle)
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundColor(.gray)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                            }
                            Spacer()
                            Text(item.isInstalled ? fmtBytes(item.localBytes) : String(format: "~%.2f GB", item.approxGB))
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundColor(item.isInstalled ? .green : .secondary)
                        }
                    }
                }

                Section("Hugging Face Source") {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("CoreAI ANE & Weights Repo (owner/repo)")
                            .font(.caption)
                            .foregroundColor(.gray)
                        TextField("anemll/Qwen4-35B-A3B-CoreAI-ANE", text: $mgr.coreAIRepo)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                            .font(.system(size: 13, design: .monospaced))
                    }

                    Toggle("All weights hosted in same HF repo", isOn: $mgr.useSingleRepo)

                    if !mgr.useSingleRepo {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("IQ2_S Routed MoE GGUF URL")
                                .font(.caption).foregroundColor(.gray)
                            TextField("https://huggingface.co/.../resolve/main/...", text: $mgr.ggufURLString)
                                .textInputAutocapitalization(.never).autocorrectionDisabled()
                                .font(.system(size: 11, design: .monospaced))
                        }
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Engram IQ4_NL PLE URL")
                                .font(.caption).foregroundColor(.gray)
                            TextField("https://huggingface.co/.../resolve/main/...", text: $mgr.pleURLString)
                                .textInputAutocapitalization(.never).autocorrectionDisabled()
                                .font(.system(size: 11, design: .monospaced))
                        }
                        if mgr.includeMtpWeights {
                            VStack(alignment: .leading, spacing: 4) {
                                Text("Dec 7 MTP Q4_K GGUF URL")
                                    .font(.caption).foregroundColor(.gray)
                                TextField("https://huggingface.co/.../resolve/main/...", text: $mgr.mtpURLString)
                                    .textInputAutocapitalization(.never).autocorrectionDisabled()
                                    .font(.system(size: 11, design: .monospaced))
                            }
                        }
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        Text("HF Token (optional, for private/gated repos)")
                            .font(.caption).foregroundColor(.gray)
                        SecureField("hf_...", text: $mgr.hfToken)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                            .font(.system(size: 13, design: .monospaced))
                    }
                }

                Section {
                    if mgr.cachedCoreAIEntries.isEmpty {
                        Text("No CoreAI cache entries logged yet. Loaded .aimodelc bundles are registered with auto-purge on source delete/uninstall.")
                            .font(.system(size: 12))
                            .foregroundColor(.gray)
                    } else {
                        ForEach(mgr.cachedCoreAIEntries) { rec in
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(rec.bundleName)
                                        .font(.system(size: 13, weight: .semibold, design: .monospaced))
                                    Text("\(rec.deviceArch) · auto-purge on uninstall · \(rec.cachedAtISO)")
                                        .font(.system(size: 10, design: .monospaced))
                                        .foregroundColor(.gray)
                                        .lineLimit(1)
                                }
                                Spacer()
                                Text(fmtBytes(rec.sourceBytes))
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundColor(.cyan)
                            }
                        }
                    }

                    if !mgr.cacheStatusNote.isEmpty {
                        Text(mgr.cacheStatusNote)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundColor(.green)
                    }

                    Button {
                        confirmPurgeCache = true
                    } label: {
                        Label("Purge CoreAI Cache Only", systemImage: "sparkles.rectangle.stack")
                            .foregroundColor(.orange)
                    }
                    .disabled(mgr.isDownloading)

                    Button(role: .destructive) {
                        confirmDelete = true
                    } label: {
                        Label("Wipe All Weights & CoreAI Cache (Before Uninstall)", systemImage: "trash")
                    }
                    .disabled(mgr.isDownloading)
                } header: {
                    Text("CoreAI ANE Cache & Uninstall Cleanup")
                } footer: {
                    Text("Every ANE bundle is specialized with purgeConditions: [.storagePressure, .sourceAssetChangedOrDeleted] and logged to coreai_cache_log.json so iOS reclaims cache on uninstall — or tap Wipe before uninstalling to reclaim immediately.")
                        .font(.caption2)
                }
            }
            .navigationTitle("Model Weights")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                }
            }
            .alert("Purge CoreAI ANE cache?", isPresented: $confirmPurgeCache) {
                Button("Purge Cache", role: .destructive) {
                    mgr.purgeCoreAICacheOnly(
                        onBeforePurge: { onUnloadEngine() },
                        onAfterPurge: { onReadyToBoot() }
                    )
                }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text("Clears all logged CoreAI ANE cache bookmarks & AIModelCache.default while keeping downloaded weight files on disk, then immediately reloads / recompiles all 5 CoreAI ANE bundles.")
            }
            .alert("Wipe all weights & CoreAI cache?", isPresented: $confirmDelete) {
                Button("Wipe Everything", role: .destructive) {
                    mgr.deleteAllWeightsAndCache { onUnloadEngine() }
                }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text("Purges all logged CoreAI ANE cache entries first, then deletes ANE bundles, small_weights.bin, GGUF, PLE, and MTP files so the iPhone is 100% clean before uninstalling.")
            }
            .onAppear { mgr.refreshLocalStatus() }
        }
        .preferredColorScheme(.dark)
    }
}
