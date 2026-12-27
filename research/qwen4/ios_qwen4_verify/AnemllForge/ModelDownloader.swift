import CoreAI
import Foundation
import os
import SwiftUI
#if os(iOS)
import UIKit
#endif

// MARK: - Explicit No-Cache-Mutations Mode Guard

/// Explicit CLI opt-in (`-no_cache_mutations`) for validation/benchmark runs on shared Macs:
/// blocks CoreAI cache audits/purges, Metal/shader cache deletion, legacy path removal,
/// CoreAI ANE bundle compilation/recovery, zero-layer ANE prefill streaming, ledger disk writes/dir creation,
/// and debug log disk writes.
enum CoreAICacheGuard {
    static var noCacheMutations: Bool {
        ProcessInfo.processInfo.arguments.contains("-no_cache_mutations")
    }
}

// MARK: - Persistent CoreAI Lifecycle & Cache Debug Logger

/// Thread-safe, immediately flushed persistent log at
/// `~/Library/Application Support/AnemllForge/coreai_debug.log` (macOS) or `Documents/coreai_debug.log` (iOS).
/// Captures every CoreAI model load, retry, purge, recompile, and lifecycle event even when launched as a GUI app.
enum CoreAIDebugLog {
    private static let lock = OSAllocatedUnfairLock<Void>(initialState: ())
    private static let maxBytes: Int64 = 2 * 1024 * 1024 // 2 MiB rotation

    static var logURL: URL {
        #if os(macOS)
        let dir = ModelWeightsManager.defaultMacDocumentsDir
        #else
        let dir = ModelWeightsManager.documentsDir
        #endif
        if !CoreAICacheGuard.noCacheMutations {
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        return dir.appendingPathComponent("coreai_debug.log")
    }

    private static func timestampString() -> String {
        var tv = timeval()
        gettimeofday(&tv, nil)
        var t = tv.tv_sec
        var tmBuf = tm()
        localtime_r(&t, &tmBuf)
        let ms = Int(tv.tv_usec / 1000)
        return String(
            format: "%04d-%02d-%02d %02d:%02d:%02d.%03d",
            Int(tmBuf.tm_year) + 1900,
            Int(tmBuf.tm_mon) + 1,
            Int(tmBuf.tm_mday),
            Int(tmBuf.tm_hour),
            Int(tmBuf.tm_min),
            Int(tmBuf.tm_sec),
            ms
        )
    }

    static func freeDiskGB() -> Double? {
        let probe = logURL.deletingLastPathComponent()
        let homeURL = URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
        let vals = (try? probe.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey]))
            ?? (try? homeURL.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey]))
        guard let vals else { return nil }
        if let bytes = vals.volumeAvailableCapacityForImportantUsage, bytes > 0 {
            return Double(bytes) / 1_073_741_824.0
        }
        if let bytes = vals.volumeAvailableCapacity, bytes > 0 {
            return Double(bytes) / 1_073_741_824.0
        }
        return nil
    }

    static func log(_ component: String, _ message: String) {
        let pid = getpid()
        let line = "\(timestampString()) [pid=\(pid)] [\(component)] \(message)\n"
        print("[\(component)] \(message)")
        fflush(stdout)
        if CoreAICacheGuard.noCacheMutations { return }
        lock.withLock { _ in
            let url = logURL
            let path = url.path
            var st = stat()
            if stat(path, &st) == 0 && st.st_size >= maxBytes {
                let prev = url.deletingLastPathComponent().appendingPathComponent("coreai_debug.prev.log")
                try? FileManager.default.removeItem(at: prev)
                try? FileManager.default.moveItem(at: url, to: prev)
            }
            let fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0o644)
            guard fd >= 0 else { return }
            defer { close(fd) }
            line.withCString { ptr in
                let len = strlen(ptr)
                var written = 0
                while written < len {
                    let n = write(fd, ptr.advanced(by: written), len - written)
                    if n <= 0 { break }
                    written += n
                }
            }
        }
    }
}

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

    /// Store cache tracking files inside the app's own local container (matching `AIModelCache.default`),
    /// NOT inside a user-selected/external weights folder that may be moved across machines or re-selected.
    private static var ledgerDir: URL {
        #if os(macOS)
        let dir = ModelWeightsManager.defaultMacDocumentsDir
        if !CoreAICacheGuard.noCacheMutations {
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        return dir
        #else
        return ModelWeightsManager.documentsDir
        #endif
    }

    private static var ledgerURL: URL {
        ledgerDir.appendingPathComponent("coreai_cache_log.json")
    }

    private static var stampURL: URL {
        ledgerDir.appendingPathComponent("coreai_cache_stamp.json")
    }

    private var entries: [CoreAICacheEntryRecord] = []
    private var stamp: CoreAICacheStamp?
    private var verifiedInCurrentProcess: Bool = false

    init() {
        if CoreAICacheGuard.noCacheMutations {
            self.entries = []
            self.stamp = nil
            return
        }
        let loaded = Self.loadFromDisk()
        let deduped = Self.deduplicateEntries(loaded)
        self.entries = deduped
        self.stamp = Self.loadStampFromDisk()
        if deduped.count != loaded.count {
            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            if let data = try? enc.encode(deduped) {
                try? data.write(to: Self.ledgerURL, options: .atomic)
            }
        }
    }

    /// Stable logical bundle key independent of iOS's ephemeral app-container UUID
    /// (`/var/mobile/Containers/Data/Application/<UUID>/Documents/...`), so app updates
    /// never accumulate duplicate ledger rows for the same ANE bundle.
    private static func logicalBundleKey(for modelPath: String) -> String {
        if let range = modelPath.range(of: "/Documents/", options: .backwards) {
            return String(modelPath[range.upperBound...])
        }
        let u = URL(fileURLWithPath: modelPath)
        let parent = u.deletingLastPathComponent().lastPathComponent
        let name = u.lastPathComponent
        return parent.isEmpty ? name : "\(parent)/\(name)"
    }

    private static func deduplicateEntries(_ raw: [CoreAICacheEntryRecord]) -> [CoreAICacheEntryRecord] {
        var latestByKey: [String: CoreAICacheEntryRecord] = [:]
        for rec in raw {
            let key = logicalBundleKey(for: rec.modelPath)
            if let prev = latestByKey[key] {
                if rec.cachedAtISO >= prev.cachedAtISO {
                    latestByKey[key] = rec
                }
            } else {
                latestByKey[key] = rec
            }
        }
        return latestByKey.values.sorted {
            logicalBundleKey(for: $0.modelPath) < logicalBundleKey(for: $1.modelPath)
        }
    }

    func isVerifiedInCurrentProcess() -> Bool {
        verifiedInCurrentProcess
    }

    func markVerifiedInCurrentProcess(_ verified: Bool) {
        verifiedInCurrentProcess = verified
    }

    /// Canonicalizes a CoreAI JSON bookmark so random dictionary key order never looks like a change.
    private static func canonicalBookmarkKey(_ data: Data) -> String {
        if let obj = try? JSONSerialization.jsonObject(with: data),
           JSONSerialization.isValidJSONObject(obj),
           let norm = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]) {
            return norm.base64EncodedString()
        }
        return data.base64EncodedString()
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
        if CoreAICacheGuard.noCacheMutations { return }
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? enc.encode(entries) {
            try? data.write(to: Self.ledgerURL, options: .atomic)
        }
    }

    private func saveStampToDisk() {
        if CoreAICacheGuard.noCacheMutations { return }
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

    /// Lightweight content-stable fingerprint of active CoreAI .aimodel/.aimodelc bundles.
    /// Uses sizes + `main.hash` content (NOT file mtime) so copying weights or selecting an existing folder
    /// never triggers a false cache purge/recompile.
    private static func computeBundleFingerprint(docs: URL) -> String {
        let fm = FileManager.default
        let roots: [String]
        if ModelWeightsManager.usesShExpOnlyAne {
            roots = [
                ModelWeightsManager.universalAneSubdirShExp40,
                ModelWeightsManager.aneSubdirShExp40,
            ]
        } else {
            roots = [
                ModelWeightsManager.universalAneSubdirT6,
                ModelWeightsManager.universalAneSubdirShExp40,
                ModelWeightsManager.universalAneSubdirP128,
                ModelWeightsManager.aneSubdirT6,
                ModelWeightsManager.aneSubdirShExp40,
                ModelWeightsManager.aneSubdirP128,
            ]
        }
        var parts: [String] = []
        for sub in roots {
            let dir = docs.appendingPathComponent(sub)
            guard let items = try? fm.contentsOfDirectory(atPath: dir.path) else { continue }
            for name in items.sorted() where name.hasSuffix(".aimodel") || name.hasSuffix(".aimodelc") {
                let bundle = dir.appendingPathComponent(name)
                for leaf in ["manifest.plist", "metadata.json", "main.hash"] {
                    let f = bundle.appendingPathComponent(leaf)
                    if let attrs = try? fm.attributesOfItem(atPath: f.path) {
                        let sz = (attrs[.size] as? NSNumber)?.int64Value ?? 0
                        if leaf == "main.hash", let hashData = try? Data(contentsOf: f), !hashData.isEmpty {
                            let hex = hashData.prefix(64).map { String(format: "%02x", $0) }.joined()
                            parts.append("\(sub)/\(name)/\(leaf):\(sz):\(hex)")
                        } else {
                            parts.append("\(sub)/\(name)/\(leaf):\(sz)")
                        }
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
        if CoreAICacheGuard.noCacheMutations {
            let stub = CoreAICacheStamp(
                schemaVersion: Self.currentSchemaVersion,
                osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
                bondedCompileMode: Self.currentBondedModeString(),
                deviceArch: deviceArch,
                bundleFingerprint: "blocked",
                updatedAtISO: ""
            )
            return CoreAICacheAuditResult(
                requiresRecompile: false,
                reason: nil,
                purgedOldCache: false,
                purgedSummary: nil,
                stamp: stub
            )
        }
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
                        reason: "First-time CoreAI ANE compilation for this device (Mode-\(current.bondedCompileMode) INT8)",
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
                diffs.append("\(PlatformDevice.osPlatformName) updated (\(prev.osVersion) → \(current.osVersion))")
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
            self.verifiedInCurrentProcess = false
            saveStampToDisk()
            CoreAIDebugLog.log("Qwen4CacheLedger", "audit PURGE (\(reason)) — purged old cache & stamped \(current.schemaVersion) (\(summary))")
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
                    reason: "First-time CoreAI ANE compilation for this device (Mode-\(current.bondedCompileMode) INT8)",
                    purgedOldCache: false,
                    purgedSummary: nil,
                    stamp: current
                )
            }
        }
    }

    func record(bundleName: String, modelURL: URL, bookmarkData: Data, deviceArch: String) {
        if CoreAICacheGuard.noCacheMutations { return }
        let bmB64 = bookmarkData.base64EncodedString()
        let bmCanon = Self.canonicalBookmarkKey(bookmarkData)
        let osVer = ProcessInfo.processInfo.operatingSystemVersionString
        let modeStr = Self.currentBondedModeString()
        let schemaVer = Self.currentSchemaVersion
        let logicalKey = Self.logicalBundleKey(for: modelURL.path)
        if let existing = entries.first(where: { Self.logicalBundleKey(for: $0.modelPath) == logicalKey }),
           existing.modelPath == modelURL.path,
           let existingData = Data(base64Encoded: existing.bookmarkBase64),
           Self.canonicalBookmarkKey(existingData) == bmCanon,
           existing.deviceArch == deviceArch,
           existing.schemaVersion == schemaVer,
           existing.osVersion == osVer,
           existing.bondedCompileMode == modeStr {
            return // Already logged identically — avoid redundant disk enumeration/write on warm launches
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
        entries.removeAll { Self.logicalBundleKey(for: $0.modelPath) == logicalKey }
        entries.append(rec)
        entries.sort { Self.logicalBundleKey(for: $0.modelPath) < Self.logicalBundleKey(for: $1.modelPath) }
        saveToDisk()
        CoreAIDebugLog.log("Qwen4CacheLedger", "Logged \(bundleName) (\(rec.sourceBytes / 1_000_000) MB, arch=\(deviceArch), schema=\(schemaVer), mode=\(modeStr))")
    }

    /// Immediately purge any previously logged CoreAI cache entries whose source path is NOT inside `keepingSubdir`
    /// (e.g. old ane_h19p_lut4 or ane_h19p_p128 entries after upgrading to ane_h19p_t6_p128) without touching active entries!
    func purgeStaleEntries(keepingSubdir: String) -> Int {
        if CoreAICacheGuard.noCacheMutations { return 0 }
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

    /// Removes logged CoreAI cache entries matching `subdir` (e.g., optional Vision adapter removal).
    func removeEntries(inSubdir subdir: String) -> Int {
        if CoreAICacheGuard.noCacheMutations { return 0 }
        let marker = "/\(subdir)/"
        let matching = entries.filter { $0.modelPath.contains(marker) }
        guard !matching.isEmpty else { return 0 }
        for rec in matching {
            if let bm = Data(base64Encoded: rec.bookmarkBase64) {
                try? AIModelCache.deleteEntry(referencedBy: bm)
            }
            try? AIModelCache.default.deleteEntries(for: URL(fileURLWithPath: rec.modelPath))
        }
        entries.removeAll { $0.modelPath.contains(marker) }
        saveToDisk()
        return matching.count
    }

    func purgeAllLoggedAndDefault() -> String {
        if CoreAICacheGuard.noCacheMutations {
            return "Blocked by -no_cache_mutations"
        }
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
        let docs = ModelWeightsManager.documentsDir
        for sub in [
            ModelWeightsManager.universalAneSubdirP128, ModelWeightsManager.universalAneSubdirT6,
            ModelWeightsManager.aneSubdirP128, ModelWeightsManager.aneSubdirT6, ModelWeightsManager.aneSubdir,
            "ane_h19p_m2_t6_int8", "ane_h19p_m2_p32", "ane_h19p_m2", "ane_h19p_t6_p128", "ane_h19p_p128", "ane_h19p_lut4"
        ] {
            let d = docs.appendingPathComponent(sub)
            for stem in ModelWeightsManager.aneBundleStems {
                try? AIModelCache.default.deleteEntries(for: d.appendingPathComponent("\(stem).aimodel"))
                try? AIModelCache.default.deleteEntries(for: d.appendingPathComponent("\(stem).aimodelc"))
            }
        }
        for shDirName in [ModelWeightsManager.universalAneSubdirShExp40, ModelWeightsManager.aneSubdirShExp40] {
            for shStem in ["shexp_all40_t6", "shexp_all40_p512", "shexp_all40_p3072"] {
                try? AIModelCache.default.deleteEntries(for: docs.appendingPathComponent("\(shDirName)/\(shStem).aimodel"))
                try? AIModelCache.default.deleteEntries(for: docs.appendingPathComponent("\(shDirName)/\(shStem).aimodelc"))
            }
        }
        let visDir = ModelWeightsManager.activeVisionDir()
        for visName in Qwen4VisionEncoder.chunkFileNames {
            let base = visName.replacingOccurrences(of: ".aimodel", with: "")
            try? AIModelCache.default.deleteEntries(for: visDir.appendingPathComponent("\(base).aimodel"))
            try? AIModelCache.default.deleteEntries(for: visDir.appendingPathComponent("\(base).aimodelc"))
        }
        let legacyDir = docs.appendingPathComponent("ane_h19p_chunks4")
        for name in ["chunk_00_09.aimodelc", "chunk_10_19.aimodelc", "chunk_20_29.aimodelc", "chunk_30_39.aimodelc", "lm_head_int8.aimodelc"] {
            try? AIModelCache.default.deleteEntries(for: legacyDir.appendingPathComponent(name))
        }

        do {
            try AIModelCache.default.deleteAll()
        } catch {
            errs.append("deleteAll: \(error.localizedDescription)")
        }

        let metalPurged = Self.purgeMetalShaderCaches()

        let prevCount = entries.count
        entries.removeAll()
        stamp = nil
        verifiedInCurrentProcess = false
        try? FileManager.default.removeItem(at: Self.ledgerURL)
        try? FileManager.default.removeItem(at: Self.stampURL)

        let msg = errs.isEmpty
            ? "Purged CoreAI & Metal caches (\(prevCount) logged entries, \(bookmarkDeleted) bookmarks, \(urlDeleted) URLs, \(metalPurged) Metal/shader caches + deleteAll OK)"
            : "CoreAI & Metal cache purge finished with warnings: \(errs.joined(separator: "; "))"
        print("[CoreAICache] \(msg)")
        return msg
    }

    /// Removes app-owned Metal / MPSGraph / CoreAI shader and binary caches from Library/Caches and tmp.
    static func purgeMetalShaderCaches() -> Int {
        if CoreAICacheGuard.noCacheMutations { return 0 }
        let fm = FileManager.default
        var removed = 0
        var searchDirs: [URL] = []
        if let cachesDir = fm.urls(for: .cachesDirectory, in: .userDomainMask).first {
            searchDirs.append(cachesDir)
        }
        searchDirs.append(fm.temporaryDirectory)

        let keywords = ["metal", "mpsgraph", "coreai", "ane", "shader", "binaryarchive"]
        for root in searchDirs {
            guard let items = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) else { continue }
            for item in items {
                let lower = item.lastPathComponent.lowercased()
                if keywords.contains(where: { lower.contains($0) }) {
                    do {
                        try fm.removeItem(at: item)
                        removed += 1
                    } catch {
                        // Best-effort cleanup; ignore locked OS files
                    }
                }
            }
        }
        if removed > 0 {
            print("[CoreAICache] Removed \(removed) Metal / MPSGraph / CoreAI cache item(s)")
        }
        return removed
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

// MARK: - Curated GSQ-RCO Model Precision Tiers (macOS hot-swap, shared PLE/MTP/ANE)

enum ModelPrecisionTier: String, CaseIterable, Identifiable, Sendable {
    case iq2_s   = "iq2_s"
    case iq3_xxs = "iq3_xxs"
    case q4_k_s  = "q4_k_s"

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .iq2_s:   return "Compact (IQ2_S)"
        case .iq3_xxs: return "Balanced (IQ3_XXS)"
        case .q4_k_s:  return "4-bit (Q4_K_S)"
        }
    }

    var shortBadge: String {
        switch self {
        case .iq2_s:   return "2.75 bpw"
        case .iq3_xxs: return "3.25 bpw"
        case .q4_k_s:  return "4.50 bpw"
        }
    }

    var qualitySummary: String {
        switch self {
        case .iq2_s:   return "95.3% BF16 · Default · 16–32 GB Macs & iOS"
        case .iq3_xxs: return "100.2% BF16 · Best 32 GB+ Mac upgrade"
        case .q4_k_s:  return "100.6% BF16 · Q8_0 dense · 48 GB+ Macs"
        }
    }

    var fileName: String {
        switch self {
        case .iq2_s:   return "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
        case .iq3_xxs: return "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
        case .q4_k_s:  return "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf"
        }
    }

    var expectedBytes: Int64 {
        switch self {
        case .iq2_s:   return 13_386_391_840
        case .iq3_xxs: return 15_537_914_144
        case .q4_k_s:  return 20_924_383_520
        }
    }

    var approxGB: Double {
        Double(expectedBytes) / 1e9
    }

    /// Direct Hugging Face URL for higher-precision GSQ-RCO tiers hosted in ISTA-DASLab's repo.
    /// `nil` for `.iq2_s`, which resolves through the app's configured `coreAIRepo` / `ggufURLString`.
    var externalHFURLString: String? {
        switch self {
        case .iq2_s:
            return nil
        case .iq3_xxs, .q4_k_s:
            return "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/\(fileName)"
        }
    }

    /// Approximate resident UMA footprint (GiB) with 96K KV8 cache.
    var approxResidentGiB: Double {
        switch self {
        case .iq2_s:   return 12.6
        case .iq3_xxs: return 14.6
        case .q4_k_s:  return 19.6
        }
    }

    enum ResidencyKind {
        case resident
        case tight
        case streaming
    }

    func residencyBadge(physicalMemoryGiB: Double) -> (label: String, kind: ResidencyKind) {
        switch self {
        case .iq2_s:
            if physicalMemoryGiB >= 28.0 { return ("Resident ~13 GB", .resident) }
            return ("Streaming", .streaming)
        case .iq3_xxs:
            if physicalMemoryGiB >= 28.0 { return ("Resident ~15 GB", .resident) }
            return ("Streaming", .streaming)
        case .q4_k_s:
            if physicalMemoryGiB >= 36.0 { return ("Resident ~20 GB", .resident) }
            if physicalMemoryGiB >= 30.0 { return ("Tight (KV8) · 48 GB+ Rec.", .tight) }
            return ("Streaming", .streaming)
        }
    }
}

// MARK: - Model Weights Manager & HF Downloader ViewModel

@MainActor
final class ModelWeightsManager: ObservableObject {
    nonisolated static var aneArchTag: String {
        HardwareProfile.current().aneArchTag
    }
    /// Single-ANE A18/A18 Pro (h17*), A19 Pro (h18p), M4 (h16*), and M5 (h17*) use Mode 1 (non-bonded, 1x RAM);
    /// Dual-ANE A20 / A20 Pro (h19*) / M6 (h18g) use Mode 2 (bonded, 1x RAM). Never Mode 0!
    nonisolated static var aneBondedMode: String {
        HardwareProfile.current().aneBondedMode
    }
    /// True on single-ANE chips (A18 / A19 Pro / M4 / M5).
    nonisolated static var isSingleAneChip: Bool {
        HardwareProfile.current().isSingleAne
    }
    /// True when the chip runs 100% pure Metal 4 GPU and requires zero CoreAI ANE bundles (M3 Macs).
    nonisolated static var usesZeroAne: Bool {
        HardwareProfile.current().usesZeroAne
    }
    /// True when the engine runs 40/40L Metal GPU GDN+QSA paired with 40L ANE Shared Expert
    /// (single-ANE iOS chips and Apple Silicon Macs).
    nonisolated static var usesShExpOnlyAne: Bool {
        HardwareProfile.current().usesShExpOnlyAne
    }
    /// Universal OS- & chip-independent CoreAI `.aimodel` source packages (preferred on HF `main`).
    nonisolated static let universalAneSubdirP128 = "ane_universal_p128_int8"
    nonisolated static let universalAneSubdirT6 = "ane_universal_t6_int8"
    nonisolated static let universalAneSubdirShExp40 = "ane_universal_shexp40_int8"
    nonisolated static let universalAneSubdirVision = "ane_universal_vision_int8"

    /// Legacy precompiled per-chip `.aimodelc` directories (kept as seamless fallback for existing installs).
    nonisolated static var aneSubdir: String { "ane_\(aneArchTag)_m\(aneBondedMode)_p64_int8" }
    nonisolated static var aneSubdirP128: String { "ane_\(aneArchTag)_m\(aneBondedMode)_p128_int8" }
    nonisolated static var aneSubdirT6: String { "ane_\(aneArchTag)_m\(aneBondedMode)_t6_int8" }
    nonisolated static var aneSubdirShExp40: String { "ane_\(aneArchTag)_m\(aneBondedMode)_shexp40_int8" }
    nonisolated static let ggufFileName = ModelPrecisionTier.iq2_s.fileName
    nonisolated static let pleFileName  = "Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
    nonisolated static let mtpFileName  = "mtp-Qwen4-35B-A3B-Q4_K.gguf"
    nonisolated static let precisionTierKey = "q4_model_precision_tier_v1"

    nonisolated static var selectedPrecisionTierStored: ModelPrecisionTier {
        #if os(macOS)
        if let raw = UserDefaults.standard.string(forKey: precisionTierKey),
           let tier = ModelPrecisionTier(rawValue: raw) {
            return tier
        }
        return .iq2_s
        #else
        return .iq2_s
        #endif
    }

    nonisolated static func isTierInstalled(_ tier: ModelPrecisionTier) -> Bool {
        fileSize(documentsDir.appendingPathComponent(tier.fileName)) > 10_000_000_000
    }

    /// Returns the selected precision tier if installed on disk, else the first installed tier, else nil.
    nonisolated static var resolvedInstalledTier: ModelPrecisionTier? {
        let sel = selectedPrecisionTierStored
        if isTierInstalled(sel) { return sel }
        for t in ModelPrecisionTier.allCases where isTierInstalled(t) {
            return t
        }
        return nil
    }

    nonisolated static var envModelOverridePath: String? {
        guard let raw = ProcessInfo.processInfo.environment["Q4H_MODEL_GGUF"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
              !raw.isEmpty else { return nil }
        return URL(fileURLWithPath: (raw as NSString).expandingTildeInPath).path
    }
    nonisolated static let aneBundleStems = [
        "chunk_00_03",
        "chunk_04_07",
        "chunk_08_11",
        "chunk_12_15",
        "chunk_16_19",
        "chunk_20_23",
        "chunk_24_27",
        "chunk_28_31",
        "chunk_32_35",
        "chunk_36_39",
    ]
    nonisolated static let aneT6DecodeStems = [
        "chunk_00_03",
        "chunk_16_19",
    ]
    nonisolated static let aneBundles = aneBundleStems.map { "\($0).aimodel" }
    nonisolated static let aneT6DecodeBundles = aneT6DecodeStems.map { "\($0).aimodel" }
    nonisolated static let legacyAneT6DecodeBundles = aneT6DecodeStems.map { "\($0).aimodelc" }

    /// Resolves a CoreAI bundle by stem inside `dir`, preferring universal `.aimodel` over legacy `.aimodelc`.
    nonisolated static func resolveBundleURL(in dir: URL, stem: String) -> URL {
        let fm = FileManager.default
        let uni = dir.appendingPathComponent("\(stem).aimodel")
        if fm.fileExists(atPath: uni.appendingPathComponent("metadata.json").path) {
            return uni
        }
        let compiled = dir.appendingPathComponent("\(stem).aimodelc")
        if fm.fileExists(atPath: compiled.appendingPathComponent("metadata.json").path) {
            return compiled
        }
        return uni
    }

    nonisolated static func hasBundle(in dir: URL, stem: String) -> Bool {
        let u = resolveBundleURL(in: dir, stem: stem)
        return FileManager.default.fileExists(atPath: u.appendingPathComponent("metadata.json").path)
    }

    nonisolated static func hasUniversalBundle(in dir: URL, stem: String) -> Bool {
        let uni = dir.appendingPathComponent("\(stem).aimodel/metadata.json")
        return FileManager.default.fileExists(atPath: uni.path)
    }

    nonisolated static func hasAllUniversalAneBundles() -> Bool {
        if usesZeroAne { return true }
        let docs = documentsDir
        let sh   = docs.appendingPathComponent(universalAneSubdirShExp40)
        if usesShExpOnlyAne {
            return hasUniversalBundle(in: sh, stem: "shexp_all40_t6")
        }
        let p128 = docs.appendingPathComponent(universalAneSubdirP128)
        let t6   = docs.appendingPathComponent(universalAneSubdirT6)
        guard aneBundleStems.allSatisfy({ hasUniversalBundle(in: p128, stem: $0) }) else { return false }
        guard aneT6DecodeStems.allSatisfy({ hasUniversalBundle(in: t6, stem: $0) }) else { return false }
        return hasUniversalBundle(in: sh, stem: "shexp_all40_t6")
    }

    nonisolated static func activeP128Dir() -> URL {
        let docs = documentsDir
        let uni = docs.appendingPathComponent(universalAneSubdirP128)
        if !isIOS27_2OrLater { return uni }
        if hasBundle(in: uni, stem: "chunk_00_03") { return uni }
        let leg = docs.appendingPathComponent(aneSubdirP128)
        if hasBundle(in: leg, stem: "chunk_00_03") { return leg }
        let p64 = docs.appendingPathComponent(aneSubdir)
        if hasBundle(in: p64, stem: "chunk_00_03") { return p64 }
        return uni
    }

    nonisolated static func activeVisionDir() -> URL {
        let docs = documentsDir
        let uni = docs.appendingPathComponent(universalAneSubdirVision)
        if Qwen4VisionEncoder.isInstalled(at: uni) { return uni }
        #if os(macOS)
        let ssd = URL(fileURLWithPath: "/Volumes/SSD4TB/Qwen4-35B-A3B/\(universalAneSubdirVision)")
        if FileManager.default.isReadableFile(atPath: ssd.appendingPathComponent(Qwen4VisionEncoder.posEmbedFileName).path),
           Qwen4VisionEncoder.isInstalled(at: ssd) {
            return ssd
        }
        #endif
        return uni
    }

    nonisolated static func hasVisionAdapter() -> Bool {
        Qwen4VisionEncoder.isInstalled(at: activeVisionDir())
    }

    nonisolated static func activeT6Dir() -> URL {
        let docs = documentsDir
        let uni = docs.appendingPathComponent(universalAneSubdirT6)
        if !isIOS27_2OrLater { return uni }
        if hasBundle(in: uni, stem: "chunk_00_03") { return uni }
        let leg = docs.appendingPathComponent(aneSubdirT6)
        if hasBundle(in: leg, stem: "chunk_00_03") { return leg }
        return uni
    }

    nonisolated static func activeShExp40Dir() -> URL {
        let docs = documentsDir
        let uni = docs.appendingPathComponent(universalAneSubdirShExp40)
        if !isIOS27_2OrLater { return uni }
        if hasBundle(in: uni, stem: "shexp_all40_t6") { return uni }
        let leg = docs.appendingPathComponent(aneSubdirShExp40)
        if hasBundle(in: leg, stem: "shexp_all40_t6") { return leg }
        return uni
    }

    static var detectedDeviceArch: String {
        HardwareProfile.current().archRaw
    }

    static var detectedChipDisplayName: String {
        HardwareProfile.current().displayName
    }

    static var isSupportedIphoneChip: Bool {
        HardwareProfile.current().isSupported
    }

    static var isSupportedIphoneA20: Bool {
        isSupportedIphoneChip
    }

    // iOS 27.0+ is supported: iOS 27.0/27.1 use the '27.0' HF branch (MPSGraph 7.0.x); iOS 27.2+ can run both 27.0 and 27.2 bundles.
    static var minimumSupportedIOS: OperatingSystemVersion {
        OperatingSystemVersion(majorVersion: 27, minorVersion: 0, patchVersion: 0)
    }

    nonisolated static var isIOS27_2OrLater: Bool {
        ProcessInfo.processInfo.isOperatingSystemAtLeast(
            OperatingSystemVersion(majorVersion: 27, minorVersion: 2, patchVersion: 0)
        )
    }

    static var recommendedAneHFBranch: String {
        "main"
    }

    static var minimumSupportedIOSLabel: String {
        let v = minimumSupportedIOS
        return "\(v.majorVersion).\(v.minorVersion)"
    }

    /// Inspects a single `.aimodelc` bundle and returns a reason string if it was compiled with
    /// macOS 27.2+ CoreAI (`coreai-build-3605+` / MPSGraph Package Version `7.1+`), which crashes on iOS 27.0 / 27.1.
    nonisolated static func bundleRequiresIOS27_2(at bundleURL: URL) -> String? {
        let fm = FileManager.default
        let metaURL = bundleURL.appendingPathComponent("metadata.json")
        if let data = try? Data(contentsOf: metaURL),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let producer = obj["producer"] as? String,
           let range = producer.range(of: "coreai-build-") {
            let verPart = producer[range.upperBound...]
            let majorStr = verPart.split(separator: ".").first.map(String.init) ?? ""
            if let major = Int(majorStr), major >= 3605 {
                return "\(producer)"
            }
        }

        if let entries = try? fm.contentsOfDirectory(at: bundleURL, includingPropertiesForKeys: nil) {
            for child in entries where child.lastPathComponent.hasPrefix("main-") && child.lastPathComponent.hasSuffix("-delegates") {
                let manifestURL = child.appendingPathComponent("MPSGraph/mpsExecutable.mpsgraphpackage/manifest.plist")
                if let data = try? Data(contentsOf: manifestURL),
                   let plist = try? PropertyListSerialization.propertyList(from: data, options: [], format: nil) as? [String: Any],
                   let pkgVersions = plist["Package Version"] as? [String: Any] {
                    for verKey in pkgVersions.keys {
                        let nums = verKey.split(separator: ".").compactMap { Int($0) }
                        if nums.count >= 2 && (nums[0] > 7 || (nums[0] == 7 && nums[1] >= 1)) {
                            return "MPSGraph \(verKey)"
                        }
                    }
                }
            }
        }
        return nil
    }

    /// On iOS 27.0 / 27.1, flags ANY legacy precompiled `.aimodelc` bundle on disk so old OS-locked bundles are purged
    /// and universal `.aimodel` bundles are downloaded and compiled natively on-device instead.
    nonisolated static func findIncompatible27_2Bundles() -> [(dirName: String, bundleName: String, detail: String)] {
        guard !isIOS27_2OrLater else {
            return []
        }
        let fm = FileManager.default
        let docs = documentsDir
        let candidateDirs = Array(Set([
            aneSubdirP128, aneSubdirT6, aneSubdirShExp40, aneSubdir,
            "ane_h19p_m2_p128_int8", "ane_h19p_m2_t6_int8", "ane_h19p_m2_shexp40_int8", "ane_h19p_m2_p64_int8",
            "ane_h18p_m1_p128_int8", "ane_h18p_m1_t6_int8", "ane_h18p_m1_shexp40_int8", "ane_h18p_m1_p64_int8",
            "ane_h18p_m2_p128_int8", "ane_h18p_m2_t6_int8", "ane_h18p_m2_shexp40_int8", "ane_h18p_m2_p64_int8",
            "ane_h19p_chunks4",
        ])).sorted()
        var found: [(dirName: String, bundleName: String, detail: String)] = []
        for dirName in candidateDirs {
            let dir = docs.appendingPathComponent(dirName)
            guard let items = try? fm.contentsOfDirectory(atPath: dir.path) else { continue }
            for item in items.sorted() where item.hasSuffix(".aimodelc") {
                let bundleURL = dir.appendingPathComponent(item)
                let detail = bundleRequiresIOS27_2(at: bundleURL) ?? "legacy precompiled .aimodelc"
                found.append((dirName: dirName, bundleName: item, detail: detail))
            }
        }
        return found
    }

    nonisolated static var detectedIOSVersion: String {
        let v = ProcessInfo.processInfo.operatingSystemVersion
        return v.patchVersion > 0
            ? "\(v.majorVersion).\(v.minorVersion).\(v.patchVersion)"
            : "\(v.majorVersion).\(v.minorVersion)"
    }

    static var isSupportedIOSVersion: Bool {
        ProcessInfo.processInfo.isOperatingSystemAtLeast(minimumSupportedIOS)
    }

    static func activeAneDir() -> URL {
        activeP128Dir()
    }

    static func activeSmallWeightsDir() -> URL {
        let fm = FileManager.default
        let docs = documentsDir
        for cand in [
            docs,
            docs.appendingPathComponent(universalAneSubdirP128),
            docs.appendingPathComponent(aneSubdir),
            docs.appendingPathComponent(aneSubdirP128),
            docs.appendingPathComponent("ane_h19p_m2_p64_int8"),
            docs.appendingPathComponent("ane_h19p_chunks4"),
        ] {
            if fm.fileExists(atPath: cand.appendingPathComponent("small_weights.bin").path) &&
               fm.fileExists(atPath: cand.appendingPathComponent("small_weights_manifest.json").path) {
                return cand
            }
        }
        return docs
    }

    // Configurable Hugging Face repos (persisted in UserDefaults)
    @Published var coreAIRepo: String {
        didSet { if !CoreAICacheGuard.noCacheMutations { UserDefaults.standard.set(coreAIRepo, forKey: "q4_hf_coreai_repo") } }
    }
    @Published var aneHFBranch: String {
        didSet { if !CoreAICacheGuard.noCacheMutations { UserDefaults.standard.set(aneHFBranch, forKey: "q4_hf_ane_branch") } }
    }
    @Published var useSingleRepo: Bool {
        didSet { if !CoreAICacheGuard.noCacheMutations { UserDefaults.standard.set(useSingleRepo, forKey: "q4_hf_single_repo") } }
    }
    @Published var ggufURLString: String {
        didSet { if !CoreAICacheGuard.noCacheMutations { UserDefaults.standard.set(ggufURLString, forKey: "q4_hf_gguf_url") } }
    }
    @Published var pleURLString: String {
        didSet { if !CoreAICacheGuard.noCacheMutations { UserDefaults.standard.set(pleURLString, forKey: "q4_hf_ple_url") } }
    }
    @Published var mtpURLString: String {
        didSet { if !CoreAICacheGuard.noCacheMutations { UserDefaults.standard.set(mtpURLString, forKey: "q4_hf_mtp_url") } }
    }
    @Published var includeMtpWeights: Bool {
        didSet { if !CoreAICacheGuard.noCacheMutations { UserDefaults.standard.set(includeMtpWeights, forKey: "q4_hf_include_mtp") } }
    }
    @Published var hfToken: String {
        didSet { if !CoreAICacheGuard.noCacheMutations { UserDefaults.standard.set(hfToken, forKey: "q4_hf_token") } }
    }
    @Published var selectedPrecisionTier: ModelPrecisionTier {
        didSet {
            #if os(macOS)
            if !CoreAICacheGuard.noCacheMutations {
                UserDefaults.standard.set(selectedPrecisionTier.rawValue, forKey: Self.precisionTierKey)
            }
            #endif
        }
    }

    // Live download state
    @Published var components: [WeightComponentStatus] = []
    @Published var installedPrecisionTiers: Set<ModelPrecisionTier> = []
    @Published var downloadingPrecisionTier: ModelPrecisionTier? = nil
    @Published var cachedCoreAIEntries: [CoreAICacheEntryRecord] = []
    @Published var cacheStatusNote: String = ""
    @Published var isDownloading: Bool = false
    @Published var isCompilingVisionCache: Bool = false
    @Published var visionCompileStep: Int = 0
    @Published var statusLine: String = "Checking local weights..."
    @Published var currentFileName: String = ""
    @Published var fileCompletedBytes: Int64 = 0
    @Published var fileTotalBytes: Int64 = 0
    @Published var totalCompletedBytes: Int64 = 0
    @Published var totalExpectedBytes: Int64 = 0
    @Published var speedMBps: Double = 0
    @Published var errorMessage: String? = nil
    @Published var incompatibleBundleNotice: String? = nil
    @Published var hasUniversalAneInstalled: Bool = false
    @Published var isVisionInstalled: Bool = false
    @Published var freeDiskGB: Double = 0
    @Published var customWeightsDirPath: String = ""

    nonisolated static let customMacWeightsDirKey = "q4_macos_custom_weights_dir"
    nonisolated static let customMacWeightsBookmarkKey = "q4_macos_custom_weights_bookmark"

    #if os(macOS)
    private struct ScopedDirState {
        var resolved: Bool = false
        var activeURL: URL? = nil
        var isAccessing: Bool = false
    }
    nonisolated private static let macScopedState = OSAllocatedUnfairLock(initialState: ScopedDirState())

    nonisolated private static func resolveActiveMacCustomURL() -> URL? {
        macScopedState.withLock { st in
            if st.resolved { return st.activeURL }
            st.resolved = true
            let ud = UserDefaults.standard
            if let bm = ud.data(forKey: customMacWeightsBookmarkKey) {
                var stale = false
                if let url = try? URL(resolvingBookmarkData: bm, options: [.withSecurityScope], relativeTo: nil, bookmarkDataIsStale: &stale) {
                    let ok = url.startAccessingSecurityScopedResource()
                    st.activeURL = url
                    st.isAccessing = ok
                    if !CoreAICacheGuard.noCacheMutations {
                        if stale, let refreshed = try? url.bookmarkData(options: [.withSecurityScope], includingResourceValuesForKeys: nil, relativeTo: nil) {
                            ud.set(refreshed, forKey: customMacWeightsBookmarkKey)
                        }
                        ud.set(url.standardizedFileURL.path, forKey: customMacWeightsDirKey)
                    }
                    return url
                }
            }
            if let custom = ud.string(forKey: customMacWeightsDirKey)?.trimmingCharacters(in: .whitespacesAndNewlines),
               !custom.isEmpty {
                let url = URL(fileURLWithPath: (custom as NSString).expandingTildeInPath, isDirectory: true)
                st.activeURL = url
                st.isAccessing = false
                return url
            }
            return nil
        }
    }

    nonisolated private static func updateActiveMacCustomURL(_ newURL: URL?) {
        macScopedState.withLock { st in
            if st.isAccessing, let old = st.activeURL {
                old.stopAccessingSecurityScopedResource()
            }
            st.resolved = true
            if let u = newURL {
                st.isAccessing = u.startAccessingSecurityScopedResource()
                st.activeURL = u
            } else {
                st.isAccessing = false
                st.activeURL = nil
            }
        }
    }
    #endif

    private var downloadTask: Task<Void, Never>?
    private var activeDownloader: ResumableFileDownloader?
    private var activeParallelDownloader: ParallelRangeFileDownloader?

    nonisolated static var defaultMacDocumentsDir: URL {
        let appSup = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        return appSup.appendingPathComponent("AnemllForge", isDirectory: true)
    }

    nonisolated static var isUsingEnvDataDirOverride: Bool {
        #if os(macOS)
        if let envDir = ProcessInfo.processInfo.environment["ANEMLL_FORGE_DATA_DIR"], !envDir.isEmpty {
            return true
        }
        #endif
        return false
    }

    /// True on sandboxed macOS when a custom weights folder path is stored in preferences
    /// but lacks a valid security-scoped bookmark (e.g. written via CLI or external volume remounted),
    /// causing the macOS App Sandbox to deny `open()` read access (`EPERM`).
    nonisolated static var hasMacWeightsFolderPermissionError: Bool {
        #if os(macOS)
        if isUsingEnvDataDirOverride { return false }
        guard let custom = resolveActiveMacCustomURL() else { return false }
        let fm = FileManager.default
        let items: [String]
        do {
            items = try fm.contentsOfDirectory(atPath: custom.path)
        } catch {
            let ns = error as NSError
            return (ns.domain == NSCocoaErrorDomain && ns.code == NSFileReadNoPermissionError)
                || (ns.domain == NSPOSIXErrorDomain && (ns.code == Int(EPERM) || ns.code == Int(EACCES)))
        }
        // macOS App Sandbox can allow stat()/readdir() while denying open() on files inside an un-bookmarked folder.
        let probeNames = ["small_weights_manifest.json", "small_weights.bin"]
            + items.filter { $0.hasSuffix(".gguf") || $0.hasSuffix(".gguf_file") }
        for name in probeNames {
            let p = custom.appendingPathComponent(name).path
            if fm.fileExists(atPath: p) {
                let fd = Darwin.open(p, O_RDONLY)
                if fd >= 0 {
                    Darwin.close(fd)
                    return false
                }
                if errno == EPERM || errno == EACCES {
                    return true
                }
            }
        }
        return false
        #else
        return false
        #endif
    }

    nonisolated static var documentsDir: URL {
        #if os(macOS)
        let allowCreate = !CoreAICacheGuard.noCacheMutations
        if let envDir = ProcessInfo.processInfo.environment["ANEMLL_FORGE_DATA_DIR"], !envDir.isEmpty {
            let u = URL(fileURLWithPath: (envDir as NSString).expandingTildeInPath, isDirectory: true)
            if allowCreate { try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true) }
            return u
        }
        if let customURL = resolveActiveMacCustomURL() {
            if allowCreate { try? FileManager.default.createDirectory(at: customURL, withIntermediateDirectories: true) }
            return customURL
        }
        let dir = defaultMacDocumentsDir
        if allowCreate { try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true) }
        return dir
        #else
        return FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        #endif
    }

    var isCustomWeightsDirActive: Bool {
        #if os(macOS)
        return !customWeightsDirPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        #else
        return false
        #endif
    }

    /// Updates the macOS weights/models storage folder (persisting a security-scoped bookmark for App Sandbox / TestFlight),
    /// refreshes local component status, and notifies caller to unload/reload if needed.
    func setCustomWeightsFolder(_ url: URL?, onChanged: (() -> Void)? = nil) {
        #if os(macOS)
        if CoreAICacheGuard.noCacheMutations { return }
        let newPath = url?.standardizedFileURL.path ?? ""
        if newPath.isEmpty || newPath == Self.defaultMacDocumentsDir.standardizedFileURL.path {
            Self.updateActiveMacCustomURL(nil)
            UserDefaults.standard.removeObject(forKey: Self.customMacWeightsBookmarkKey)
            UserDefaults.standard.removeObject(forKey: Self.customMacWeightsDirKey)
            customWeightsDirPath = ""
        } else if let picked = url {
            Self.updateActiveMacCustomURL(picked)
            try? FileManager.default.createDirectory(at: picked, withIntermediateDirectories: true)
            if let bm = try? picked.bookmarkData(options: [.withSecurityScope], includingResourceValuesForKeys: nil, relativeTo: nil) {
                UserDefaults.standard.set(bm, forKey: Self.customMacWeightsBookmarkKey)
            } else {
                UserDefaults.standard.removeObject(forKey: Self.customMacWeightsBookmarkKey)
            }
            UserDefaults.standard.set(newPath, forKey: Self.customMacWeightsDirKey)
            customWeightsDirPath = newPath
        }
        refreshLocalStatus()
        Task { await CoreAICacheLedger.shared.markVerifiedInCurrentProcess(false) }
        onChanged?()
        #else
        _ = url
        _ = onChanged
        #endif
    }

    init() {
        let ud = UserDefaults.standard
        self.coreAIRepo = ud.string(forKey: "q4_hf_coreai_repo") ?? "anemll/Qwen4-35B-A3B-CoreAI-ANE"
        let savedBranch = ud.string(forKey: "q4_hf_ane_branch")?.trimmingCharacters(in: .whitespacesAndNewlines)
        if let b = savedBranch, !b.isEmpty, b != "27.0" {
            self.aneHFBranch = b
        } else {
            self.aneHFBranch = Self.recommendedAneHFBranch
        }
        self.useSingleRepo = (ud.object(forKey: "q4_hf_single_repo") as? Bool) ?? true
        self.ggufURLString = ud.string(forKey: "q4_hf_gguf_url")
            ?? "https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE/resolve/main/\(Self.ggufFileName)"
        self.pleURLString = ud.string(forKey: "q4_hf_ple_url")
            ?? "https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE/resolve/main/\(Self.pleFileName)"
        self.mtpURLString = ud.string(forKey: "q4_hf_mtp_url")
            ?? "https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE/resolve/main/\(Self.mtpFileName)"
        self.includeMtpWeights = (ud.object(forKey: "q4_hf_include_mtp") as? Bool) ?? true
        self.hfToken = ud.string(forKey: "q4_hf_token") ?? ""
        self.selectedPrecisionTier = Self.selectedPrecisionTierStored
        self.customWeightsDirPath = ud.string(forKey: Self.customMacWeightsDirKey) ?? ""
        refreshLocalStatus()
    }

    static func hasBaseNonGgufWeights() -> Bool {
        if !isIOS27_2OrLater && !findIncompatible27_2Bundles().isEmpty {
            return false
        }
        let fm = FileManager.default
        let docs = documentsDir
        let aneDir = activeP128Dir()
        let t6Dir = activeT6Dir()
        let shDir = activeShExp40Dir()
        let smallDir = activeSmallWeightsDir()

        if !usesZeroAne {
            if !usesShExpOnlyAne {
                for stem in aneBundleStems {
                    if !hasBundle(in: aneDir, stem: stem) { return false }
                }
                for stem in aneT6DecodeStems {
                    if !hasBundle(in: t6Dir, stem: stem) { return false }
                }
            }
            if !hasBundle(in: shDir, stem: "shexp_all40_t6") { return false }
        }

        let smallBin = smallDir.appendingPathComponent("small_weights.bin")
        let smallMan = smallDir.appendingPathComponent("small_weights_manifest.json")
        guard fileSize(smallBin) > 400_000_000, fm.fileExists(atPath: smallMan.path) else { return false }

        let ple  = docs.appendingPathComponent(pleFileName)
        let mtp  = docs.appendingPathComponent(mtpFileName)
        guard fileSize(ple) > 10_000_000_000, fileSize(mtp) > 1_000_000_000 else { return false }
        return true
    }

    static func hasAllRequiredWeights() -> Bool {
        guard hasBaseNonGgufWeights() else { return false }
        return resolvedInstalledTier != nil
    }

    var allRequiredReady: Bool {
        Self.hasAllRequiredWeights()
    }

    /// Guards iOS 27.0 / 27.1 devices: requires universal `.aimodel` bundles and removes any legacy precompiled `.aimodelc`
    /// folders + old CoreAI & Metal caches (preserving the ~26 GB shared GGUF/PLE/MTP/small_weights files).
    /// Returns `true` when universal `.aimodel` download is required after cleanup.
    func checkAndPurgeIncompatible27_2BundlesIfNeeded() async -> Bool {
        guard !Self.isIOS27_2OrLater else { return false }
        let bad = Self.findIncompatible27_2Bundles()
        let hasUniversal = Self.hasAllUniversalAneBundles()
        guard !bad.isEmpty else { return false }

        let fm = FileManager.default
        let docs = Self.documentsDir
        let sample = bad.first.map { "\($0.bundleName): \($0.detail)" } ?? "precompiled .aimodelc"
        let badDirs = Array(Set(bad.map(\.dirName))).sorted()

        // 1. Preserve small_weights.bin + manifest if stored inside a folder about to be removed.
        for dirName in badDirs {
            let dir = docs.appendingPathComponent(dirName)
            for fname in ["small_weights.bin", "small_weights_manifest.json"] {
                let src = dir.appendingPathComponent(fname)
                let dst = docs.appendingPathComponent(fname)
                if fm.fileExists(atPath: src.path) && !fm.fileExists(atPath: dst.path) {
                    try? fm.moveItem(at: src, to: dst)
                }
            }
        }

        // 2. If universal `.aimodel` is not installed yet, purge CoreAI AIModelCache AND Metal/MPSGraph shader caches.
        let purgeSummary = hasUniversal ? "Removed leftover precompiled .aimodelc folders" : await CoreAICacheLedger.shared.purgeAllLoggedAndDefault()

        // 3. Remove legacy precompiled `.aimodelc` folders (keeping GGUF/PLE/MTP/small_weights intact).
        for dirName in badDirs {
            try? fm.removeItem(at: docs.appendingPathComponent(dirName))
        }

        self.aneHFBranch = "main"
        if !hasUniversal {
            let sizeHint = Self.usesShExpOnlyAne ? "~126 MB" : "~1.54 GB"
            let msg = "iOS \(Self.detectedIOSVersion) requires universal .aimodel bundles (found \(sample)). Cleared old CoreAI & Metal caches and removed \(bad.count) precompiled .aimodelc bundle(s) while keeping your shared GGUF/PLE/MTP weights. Tap Download Weights to fetch the \(sizeHint) universal .aimodel bundle(s)."
            self.incompatibleBundleNotice = msg
            self.cacheStatusNote = purgeSummary
            self.statusLine = "Old .aimodelc cleared for iOS \(Self.detectedIOSVersion) — tap Download Weights for universal .aimodel."
            print("[CoreAICache] \(msg)")
        } else {
            self.cacheStatusNote = purgeSummary
            print("[CoreAICache] Cleaned \(bad.count) leftover .aimodelc bundle(s) on iOS \(Self.detectedIOSVersion) (universal .aimodel already present)")
        }
        self.refreshLocalStatus()
        return !hasUniversal
    }

    nonisolated private static func fileSize(_ url: URL) -> Int64 {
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
        let aneDir = Self.activeP128Dir()
        let t6Dir = Self.activeT6Dir()
        let shDir = Self.activeShExp40Dir()
        let smallDir = Self.activeSmallWeightsDir()

        // Check free disk space (use .volumeAvailableCapacityKey on macOS to avoid CacheDelete errors on external ExFAT volumes)
        #if os(macOS)
        if let vals = try? docs.resourceValues(forKeys: [.volumeAvailableCapacityKey]),
           let free = vals.volumeAvailableCapacity {
            freeDiskGB = Double(free) / 1e9
        }
        #else
        if let vals = try? docs.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let free = vals.volumeAvailableCapacityForImportantUsage {
            freeDiskGB = Double(free) / 1e9
        }
        #endif

        // 1. CoreAI ANE prefill bundles (10 p128 INT8 .aimodel / legacy .aimodelc)
        let bundlesOK = Self.aneBundleStems.allSatisfy { Self.hasBundle(in: aneDir, stem: $0) }
        let bundlesBytes = Self.aneBundleStems.reduce(Int64(0)) { $0 + Self.directorySize(Self.resolveBundleURL(in: aneDir, stem: $1)) }

        // 1b. CoreAI ANE decode bundles (6L t6-only INT8 GDN + 40L INT8 ShExp)
        let t6OK = Self.aneT6DecodeStems.allSatisfy { Self.hasBundle(in: t6Dir, stem: $0) }
        let shOK = Self.hasBundle(in: shDir, stem: "shexp_all40_t6")
        let shBytes = Self.directorySize(Self.resolveBundleURL(in: shDir, stem: "shexp_all40_t6"))
        let decodeAneOK = Self.usesShExpOnlyAne ? shOK : (t6OK && shOK)
        let decodeAneBytes = Self.usesShExpOnlyAne
            ? shBytes
            : (Self.aneT6DecodeStems.reduce(Int64(0)) { $0 + Self.directorySize(Self.resolveBundleURL(in: t6Dir, stem: $1)) } + shBytes)

        let universalOK = Self.hasAllUniversalAneBundles()
        hasUniversalAneInstalled = universalOK
        let p128IsUni = aneDir.lastPathComponent == Self.universalAneSubdirP128 && bundlesOK
        let decodeIsUni = Self.usesShExpOnlyAne
            ? (shDir.lastPathComponent == Self.universalAneSubdirShExp40 && shOK)
            : (t6Dir.lastPathComponent == Self.universalAneSubdirT6 && shDir.lastPathComponent == Self.universalAneSubdirShExp40 && decodeAneOK)

        // 2. Metal 4 small_weights.bin + manifest
        let smallBinBytes = Self.fileSize(smallDir.appendingPathComponent("small_weights.bin"))
        let smallManOK = fm.fileExists(atPath: smallDir.appendingPathComponent("small_weights_manifest.json").path)
        let smallOK = smallBinBytes > 400_000_000 && smallManOK

        // 3. Routed MoE + Embeddings GGUF (active GSQ-RCO precision tier)
        var installedSet = Set<ModelPrecisionTier>()
        for tier in ModelPrecisionTier.allCases where Self.isTierInstalled(tier) {
            installedSet.insert(tier)
        }
        installedPrecisionTiers = installedSet
        let displayTier = Self.resolvedInstalledTier ?? selectedPrecisionTier
        let ggufBytes = Self.fileSize(docs.appendingPathComponent(displayTier.fileName))
        let ggufOK = ggufBytes > 10_000_000_000

        // 4. Engram PLE IQ4_NL table
        let pleBytes = Self.fileSize(docs.appendingPathComponent(Self.pleFileName))
        let pleOK = pleBytes > 10_000_000_000

        // 5. MTP5 blk.40 Routed MoE (optional, recommended)
        let mtpBytes = Self.fileSize(docs.appendingPathComponent(Self.mtpFileName))
        let mtpOK = mtpBytes > 1_000_000_000

        // 6. CoreAI ANE Vision Adapter (optional, ~450 MB universal .aimodel, 0 MB idle RAM)
        let visDir = Self.activeVisionDir()
        let visOK = Qwen4VisionEncoder.isInstalled(at: visDir)
        let visBytes = visOK ? Self.directorySize(visDir) : 0
        isVisionInstalled = visOK

        var list: [WeightComponentStatus] = []
        if Self.usesZeroAne {
            // Pure Metal 4 GPU (M3 Macs): zero CoreAI ANE bundles needed.
        } else if Self.usesShExpOnlyAne {
            #if os(macOS)
            let shSubtitle = "40L INT8 Mode-\(Self.aneBondedMode) ShExp || Metal 4 NAX 40L"
            #else
            let shSubtitle = "40L INT8 ShExp || Metal 4 NAX 40L (A19 Pro optimal)"
            #endif
            list.append(WeightComponentStatus(
                id: "ane_decode",
                title: decodeIsUni ? "CoreAI ANE ShExp (.aimodel)" : (shOK ? "CoreAI ANE ShExp (.aimodelc)" : "CoreAI ANE ShExp (.aimodel)"),
                subtitle: shSubtitle,
                approxGB: 0.13,
                isOptional: false,
                isInstalled: shOK,
                localBytes: shBytes
            ))
        } else {
            list.append(WeightComponentStatus(
                id: "ane_p128",
                title: p128IsUni ? "CoreAI ANE Prefill (Universal .aimodel)" : (bundlesOK ? "CoreAI ANE Prefill (Legacy .aimodelc)" : "CoreAI ANE Prefill (Universal .aimodel)"),
                subtitle: "10× GDN p128+p32 bundles (30L prefill)",
                approxGB: 0.98,
                isOptional: false,
                isInstalled: bundlesOK,
                localBytes: bundlesBytes
            ))
            list.append(WeightComponentStatus(
                id: "ane_decode",
                title: decodeIsUni ? "CoreAI ANE Decode (Universal .aimodel)" : (decodeAneOK ? "CoreAI ANE Decode (Legacy .aimodelc)" : "CoreAI ANE Decode (Universal .aimodel)"),
                subtitle: "2× t6 GDN chunks + 40L Shared Expert (46 ANE/cyc)",
                approxGB: 0.56,
                isOptional: false,
                isInstalled: decodeAneOK,
                localBytes: decodeAneBytes
            ))
        }
        list.append(contentsOf: [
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
                title: "Routed MoE + Token Emb (\(displayTier.displayName))",
                subtitle: displayTier.fileName,
                approxGB: displayTier.approxGB,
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
            WeightComponentStatus(
                id: "vision",
                title: "CoreAI ANE Vision Adapter (INT8)",
                subtitle: "27L ViT + 2×2 Merger (universal .aimodel · 0 MB idle RAM)",
                approxGB: 0.45,
                isOptional: true,
                isInstalled: visOK,
                localBytes: visBytes
            ),
        ])
        components = list

        if allRequiredReady {
            statusLine = universalOK
                ? "All universal .aimodel weights installed and ready."
                : "Ready (legacy .aimodelc installed — universal .aimodel upgrade recommended)."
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

    /// Downloads the universal `.aimodel` bundles (reusing existing 25 GB GGUF/PLE/MTP/small_weights),
    /// removes legacy `.aimodelc` folders once complete, purges CoreAI & Metal caches, and triggers a clean recompile.
    func upgradeToUniversalAndRecompile(onBeforeUpgrade: @escaping () -> Void, onComplete: @escaping () -> Void) {
        guard !isDownloading else { return }
        onBeforeUpgrade()
        startDownload { [weak self] in
            guard let self else { return }
            Task {
                if Self.hasAllUniversalAneBundles() {
                    let fm = FileManager.default
                    let docs = Self.documentsDir
                    let legacyDirs = [
                        Self.aneSubdir, Self.aneSubdirP128, Self.aneSubdirT6, Self.aneSubdirShExp40,
                        "ane_h19p_m2_p64_int8", "ane_h19p_m2_p128_int8", "ane_h19p_m2_t6_int8", "ane_h19p_m2_shexp40_int8",
                        "ane_h18p_m1_p128_int8", "ane_h18p_m1_t6_int8", "ane_h18p_m1_shexp40_int8",
                        "ane_h18p_m2_p128_int8", "ane_h18p_m2_t6_int8", "ane_h18p_m2_shexp40_int8",
                        "ane_h19p_chunks4",
                    ]
                    for dirName in Set(legacyDirs) {
                        let dir = docs.appendingPathComponent(dirName)
                        for fname in ["small_weights.bin", "small_weights_manifest.json"] {
                            let src = dir.appendingPathComponent(fname)
                            let dst = docs.appendingPathComponent(fname)
                            if fm.fileExists(atPath: src.path) && !fm.fileExists(atPath: dst.path) {
                                try? fm.moveItem(at: src, to: dst)
                            }
                        }
                    }
                    let summary = await CoreAICacheLedger.shared.purgeAllLoggedAndDefault()
                    for dirName in Set(legacyDirs) {
                        try? fm.removeItem(at: docs.appendingPathComponent(dirName))
                    }
                    await MainActor.run {
                        self.cacheStatusNote = "\(summary) · Removed legacy .aimodelc bundles — compiling universal .aimodel."
                        self.refreshLocalStatus()
                        onComplete()
                    }
                } else {
                    await MainActor.run {
                        self.refreshLocalStatus()
                        onComplete()
                    }
                }
            }
        }
    }

    func downloadVisionAdapter(onComplete: (() -> Void)? = nil) {
        guard !isDownloading else { return }
        errorMessage = nil
        isDownloading = true
        isCompilingVisionCache = false
        visionCompileStep = 0
        PlatformApp.setIdleTimerDisabled(true)

        let repo = coreAIRepo.trimmingCharacters(in: .whitespacesAndNewlines)
        let token = hfToken.trimmingCharacters(in: .whitespacesAndNewlines)

        downloadTask = Task {
            let downloader = ResumableFileDownloader()
            self.activeDownloader = downloader
            defer {
                downloader.invalidate()
                self.activeDownloader = nil
                self.isDownloading = false
                self.isCompilingVisionCache = false
                self.speedMBps = 0
                self.refreshLocalStatus()
            }

            do {
                self.statusLine = "Querying Hugging Face for Vision Adapter (\(Self.universalAneSubdirVision))..."
                let entries = try await self.fetchHFTree(
                    repo: repo,
                    branch: "main",
                    subpath: Self.universalAneSubdirVision,
                    token: token
                )
                let docsDir = Self.documentsDir
                var plan: [PlannedDownload] = []
                for entry in entries where entry.type == "file" {
                    let encodedPath = entry.path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? entry.path
                    guard let url = URL(string: "https://huggingface.co/\(repo)/resolve/main/\(encodedPath)") else { continue }
                    plan.append(PlannedDownload(
                        url: url,
                        destination: docsDir.appendingPathComponent(entry.path),
                        displayName: entry.path,
                        expectedBytes: entry.size ?? 0
                    ))
                }
                guard !plan.isEmpty else {
                    throw NSError(domain: "AnemllDownloader", code: 404, userInfo: [
                        NSLocalizedDescriptionKey: "Vision Adapter folder '\(Self.universalAneSubdirVision)' not found on Hugging Face (\(repo))."
                    ])
                }

                let isDone: (PlannedDownload) -> Bool = { item in
                    let sz = Self.fileSize(item.destination)
                    return sz > 0 && (item.expectedBytes <= 0 || sz == item.expectedBytes)
                }
                let totalExp = plan.reduce(Int64(0)) { $0 + $1.expectedBytes }
                self.totalExpectedBytes = totalExp
                var doneBytes: Int64 = 0
                for item in plan where isDone(item) {
                    doneBytes += max(item.expectedBytes, Self.fileSize(item.destination))
                }
                self.totalCompletedBytes = doneBytes
                let pending = plan.filter { !isDone($0) }

                let tStart = CFAbsoluteTimeGetCurrent()
                var sessionDownloaded: Int64 = 0
                for (idx, item) in pending.enumerated() {
                    try Task.checkCancellation()
                    let fname = item.destination.lastPathComponent
                    self.currentFileName = "Vision [\(idx + 1)/\(pending.count)] \(fname)"
                    self.statusLine = "Downloading Vision Adapter (\(idx + 1)/\(pending.count))..."
                    var prevW: Int64 = 0
                    try await downloader.download(
                        from: item.url,
                        to: item.destination,
                        expectedBytes: item.expectedBytes,
                        hfToken: token
                    ) { written, _ in
                        let delta = written - prevW
                        if delta > 0 {
                            prevW = written
                            sessionDownloaded += delta
                            doneBytes += delta
                            let dt = max(0.05, CFAbsoluteTimeGetCurrent() - tStart)
                            let mbps = (Double(sessionDownloaded) / (1024.0 * 1024.0)) / dt
                            let snapDone = doneBytes
                            Task { @MainActor in
                                self.totalCompletedBytes = snapDone
                                self.speedMBps = mbps
                            }
                        }
                    }
                    self.refreshLocalStatus()
                }

                self.refreshLocalStatus()
                if Self.hasVisionAdapter() {
                    // Immediately compile & verify all 3 Vision CoreAI ANE bundles so first image encode is instant
                    // and CoreAICacheLedger tracks the compiled entries cleanly.
                    self.isCompilingVisionCache = true
                    self.speedMBps = 0
                    let visDir = Self.activeVisionDir()
                    let modeStr = Self.aneBondedMode
                    let arch = AIModel.deviceArchitectureName
                    let totalChunks = Qwen4VisionEncoder.chunkFileNames.count
                    for i in 0..<totalChunks {
                        try Task.checkCancellation()
                        let url = Qwen4VisionEncoder.resolveChunkURL(in: visDir, index: i)
                        self.visionCompileStep = i
                        let backendLabel = Qwen4VisionEncoder.computeBackendLabel
                        self.currentFileName = "Vision Cache [\(i + 1)/\(totalChunks)] \(url.lastPathComponent)"
                        self.statusLine = "Compiling Vision CoreAI \(backendLabel) cache (\(i + 1)/\(totalChunks))..."
                        try await Task.detached(priority: .userInitiated) {
                            setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", modeStr, 1)
                            let opts = Qwen4VisionEncoder.specializationOptions
                            let verifyAllBuckets: (AIModel) throws -> Void = { model in
                                for fn in ["n256", "n576", "n1024"] {
                                    guard (try model.loadFunction(named: fn)) != nil else {
                                        throw Qwen4VisionError.missingFunction("\(url.lastPathComponent):\(fn)")
                                    }
                                }
                            }
                            do {
                                var m: AIModel? = try await AIModel(contentsOf: url, options: opts)
                                try verifyAllBuckets(m!)
                                let bm = m!.bookmarkData
                                m = nil
                                await CoreAICacheLedger.shared.record(
                                    bundleName: url.lastPathComponent,
                                    modelURL: url,
                                    bookmarkData: bm,
                                    deviceArch: arch
                                )
                            } catch {
                                try? AIModelCache.default.deleteEntries(for: url)
                                var m2: AIModel? = try await AIModel(contentsOf: url, options: opts)
                                try verifyAllBuckets(m2!)
                                let bm2 = m2!.bookmarkData
                                m2 = nil
                                await CoreAICacheLedger.shared.record(
                                    bundleName: url.lastPathComponent,
                                    modelURL: url,
                                    bookmarkData: bm2,
                                    deviceArch: arch
                                )
                            }
                        }.value
                    }
                    self.visionCompileStep = totalChunks
                    self.currentFileName = ""
                    self.refreshLocalStatus()
                    self.statusLine = "CoreAI \(Qwen4VisionEncoder.computeBackendLabel) Vision Adapter installed & compiled! Attach images via the paperclip button."
                    onComplete?()
                }
            } catch is CancellationError {
                self.statusLine = "Vision download paused."
            } catch {
                self.errorMessage = error.localizedDescription
                self.statusLine = "Vision setup failed."
            }
        }
    }

    func removeVisionAdapter(onComplete: (() -> Void)? = nil) {
        guard !isDownloading else { return }
        let dir = Self.documentsDir.appendingPathComponent(Self.universalAneSubdirVision)
        for visName in Qwen4VisionEncoder.chunkFileNames {
            let base = visName.replacingOccurrences(of: ".aimodel", with: "")
            try? AIModelCache.default.deleteEntries(for: dir.appendingPathComponent("\(base).aimodel"))
            try? AIModelCache.default.deleteEntries(for: dir.appendingPathComponent("\(base).aimodelc"))
        }
        try? FileManager.default.removeItem(at: dir)
        refreshLocalStatus()
        statusLine = "Removed optional Vision Adapter (~450 MB freed)."
        Task {
            _ = await CoreAICacheLedger.shared.removeEntries(inSubdir: Self.universalAneSubdirVision)
            await MainActor.run {
                self.refreshLocalStatus()
                onComplete?()
            }
        }
    }

    /// Switches immediately to an already-installed GSQ-RCO precision tier (zero ANE recompilation).
    func selectPrecisionTier(_ tier: ModelPrecisionTier, onReloadNeeded: @escaping () -> Void) {
        guard !isDownloading else { return }
        guard Self.isTierInstalled(tier) else { return }
        selectedPrecisionTier = tier
        refreshLocalStatus()
        statusLine = "Switched to \(tier.displayName) — reloading engine..."
        onReloadNeeded()
    }

    /// Downloads ONLY the single GGUF file for `tier` (reusing existing PLE, MTP5, small_weights, and CoreAI ANE bundles),
    /// then switches `selectedPrecisionTier` to `tier` and triggers an engine reload.
    func downloadPrecisionTier(_ tier: ModelPrecisionTier, onComplete: @escaping () -> Void) {
        guard !isDownloading else { return }
        errorMessage = nil
        incompatibleBundleNotice = nil
        isDownloading = true
        downloadingPrecisionTier = tier
        PlatformApp.setIdleTimerDisabled(true)

        let repo = coreAIRepo.trimmingCharacters(in: .whitespacesAndNewlines)
        let singleRepo = useSingleRepo
        let token = hfToken.trimmingCharacters(in: .whitespacesAndNewlines)
        let customGgufURL = ggufURLString.trimmingCharacters(in: .whitespacesAndNewlines)

        downloadTask = Task {
            let parallelDl = ParallelRangeFileDownloader()
            self.activeParallelDownloader = parallelDl
            defer {
                parallelDl.cancel()
                self.activeParallelDownloader = nil
                self.isDownloading = false
                self.downloadingPrecisionTier = nil
                self.speedMBps = 0
                self.refreshLocalStatus()
            }

            do {
                let urlStr: String
                if let ext = tier.externalHFURLString {
                    urlStr = ext
                } else if singleRepo {
                    urlStr = "https://huggingface.co/\(repo)/resolve/main/\(tier.fileName)"
                } else {
                    urlStr = customGgufURL
                }
                guard let url = URL(string: urlStr) else {
                    throw NSError(domain: "HFDownloader", code: -3, userInfo: [NSLocalizedDescriptionKey: "Invalid URL for \(tier.fileName)"])
                }

                self.statusLine = "Checking \(tier.displayName) size on Hugging Face..."
                let headSize = (try? await self.headContentLength(url: url, token: token)) ?? tier.expectedBytes
                let expectedBytes = headSize > 0 ? headSize : tier.expectedBytes
                let dest = Self.documentsDir.appendingPathComponent(tier.fileName)

                let alreadyDone: Int64
                let existing = Self.fileSize(dest)
                if existing > 0 && existing == expectedBytes {
                    alreadyDone = existing
                } else {
                    alreadyDone = ParallelRangeFileDownloader.resumedBytes(for: dest, expectedBytes: expectedBytes)
                }

                self.totalExpectedBytes = expectedBytes
                self.totalCompletedBytes = alreadyDone
                self.fileTotalBytes = expectedBytes
                self.fileCompletedBytes = alreadyDone

                if alreadyDone < expectedBytes {
                    let tracker = ParallelByteTracker(initialBytes: alreadyDone)
                    self.currentFileName = "\(tier.fileName) (6× parallel)"
                    self.statusLine = "Downloading \(tier.displayName) (6× parallel streams)..."
                    try await parallelDl.download(
                        from: url,
                        to: dest,
                        expectedBytes: expectedBytes,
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
                }

                self.currentFileName = ""
                if Self.isTierInstalled(tier) {
                    self.selectedPrecisionTier = tier
                    self.refreshLocalStatus()
                    self.statusLine = "\(tier.displayName) ready! Reloading Hybrid Engine..."
                    onComplete()
                } else {
                    self.refreshLocalStatus()
                    self.statusLine = "Download finished, but \(tier.fileName) could not be verified."
                }
            } catch is CancellationError {
                self.statusLine = "\(tier.displayName) download paused (partial file kept for resume)."
            } catch let urlErr as URLError where urlErr.code == .cancelled {
                self.statusLine = "\(tier.displayName) download paused (partial file kept for resume)."
            } catch {
                self.errorMessage = error.localizedDescription
                self.statusLine = "\(tier.displayName) download failed — click Download to resume."
            }
        }
    }

    /// Removes an inactive precision tier's GGUF file (and any partial files) to reclaim disk space.
    func removePrecisionTier(_ tier: ModelPrecisionTier) {
        guard !isDownloading else { return }
        let activeTier = Self.resolvedInstalledTier ?? selectedPrecisionTier
        guard tier != activeTier else { return }
        let fm = FileManager.default
        let docs = Self.documentsDir
        for suffix in ["", ".part", ".part.chunks.json"] {
            try? fm.removeItem(at: docs.appendingPathComponent(tier.fileName + suffix))
        }
        refreshLocalStatus()
        statusLine = String(format: "Removed %@ (~%.2f GB freed).", tier.displayName, tier.approxGB)
    }

    func startDownload(onComplete: @escaping () -> Void) {
        guard !isDownloading else { return }
        guard Self.isSupportedIphoneChip else {
            let hw = HardwareProfile.current()
            errorMessage = "\(hw.unsupportedChipTitle) (\(hw.archRaw)). \(hw.unsupportedChipDetail)"
            statusLine = "\(hw.unsupportedChipTitle)."
            return
        }
        guard Self.isSupportedIOSVersion else {
            errorMessage = "Unsupported iOS version (iOS \(Self.detectedIOSVersion)). Anemll Forge requires iOS \(Self.minimumSupportedIOSLabel) or later for CoreAI ANE Mode-2 bundles. Please update iOS in Settings."
            statusLine = "iOS \(Self.minimumSupportedIOSLabel) or later required."
            return
        }
        errorMessage = nil
        incompatibleBundleNotice = nil
        isDownloading = true
        PlatformApp.setIdleTimerDisabled(true)

        let repo = coreAIRepo.trimmingCharacters(in: .whitespacesAndNewlines)
        let rawBranch = aneHFBranch.trimmingCharacters(in: .whitespacesAndNewlines)
        let aneBranch = rawBranch.isEmpty ? Self.recommendedAneHFBranch : rawBranch
        let encodedAneBranch = aneBranch.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? aneBranch
        let singleRepo = useSingleRepo
        let token = hfToken.trimmingCharacters(in: .whitespacesAndNewlines)
        let ggufURL = ggufURLString.trimmingCharacters(in: .whitespacesAndNewlines)
        let pleURL  = pleURLString.trimmingCharacters(in: .whitespacesAndNewlines)
        let mtpURL  = mtpURLString.trimmingCharacters(in: .whitespacesAndNewlines)
        let targetTier = selectedPrecisionTier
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
                self.statusLine = "Querying Hugging Face file tree for \(repo) (branch: \(aneBranch))..."
                var plan: [PlannedDownload] = []

                // 1. Enumerate Mode-2 INT8 ANE folders via HF API on `aneBranch` ('27.0' for iOS 27.0/27.1 & h18p; 'main' for h19p on iOS 27.2+)
                var hasSmallBinInPlan = false
                var hasSmallManInPlan = false
                let docsDir = Self.documentsDir

                func enqueueTree(_ subpath: String, filterPrefix: [String]? = nil) async throws {
                    let entries = try await self.fetchHFTree(repo: repo, branch: aneBranch, subpath: subpath, token: token)
                    for entry in entries where entry.type == "file" {
                        if let prefixes = filterPrefix {
                            let ok = prefixes.contains { entry.path.hasPrefix("\(subpath)/\($0)/") || entry.path == "\(subpath)/\($0)" }
                            if !ok { continue }
                        }
                        let encodedPath = entry.path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? entry.path
                        guard let url = URL(string: "https://huggingface.co/\(repo)/resolve/\(encodedAneBranch)/\(encodedPath)") else { continue }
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

                // Prefer universal `.aimodel` bundles (works on all chips + iOS 27.0–27.3+);
                // On single-ANE A19 Pro (h18p), only `shexp_all40_t6.aimodel` (~126 MB) is needed because
                // Metal 4 NAX 40L + ANE 40L ShExp beats serial ANE GDN on both decode and 4K/8K prefill.
                // Gracefully fall back to legacy precompiled `ane_h19p_m2_*` on h19p + iOS 27.2+ if universal folders are not uploaded yet.
                if Self.usesZeroAne {
                    // Pure Metal 4 GPU (M3 Macs): skip CoreAI ANE bundles entirely.
                } else if Self.usesShExpOnlyAne {
                    try await enqueueTree(Self.universalAneSubdirShExp40, filterPrefix: ["shexp_all40_t6.aimodel"])
                } else {
                    do {
                        try await enqueueTree(Self.universalAneSubdirP128)
                        try await enqueueTree(Self.universalAneSubdirT6, filterPrefix: Self.aneT6DecodeBundles)
                        try await enqueueTree(Self.universalAneSubdirShExp40)
                    } catch let uniErr as NSError where uniErr.code == 404 && Self.isIOS27_2OrLater && Self.aneArchTag == "h19p" {
                        plan.removeAll()
                        try await enqueueTree(Self.aneSubdirP128)
                        try await enqueueTree(Self.aneSubdirT6, filterPrefix: Self.legacyAneT6DecodeBundles)
                        try await enqueueTree(Self.aneSubdirShExp40)
                    }
                }

                // Ensure small_weights.bin + manifest are fetched (check active ANE branch first, then fallback to 'main')
                if !hasSmallBinInPlan || !hasSmallManInPlan {
                    let smallDestDir = Self.documentsDir
                    let branchCandidates: [(branch: String, path: String)] = [
                        (encodedAneBranch, "\(Self.aneSubdirP128)/small_weights.bin"),
                        (encodedAneBranch, "small_weights.bin"),
                        ("main", "small_weights.bin"),
                        ("main", "ane_h19p_m2_p128_int8/small_weights.bin"),
                        ("main", "ane_h19p_m2_p64_int8/small_weights.bin"),
                        ("main", "ane_h19p_chunks4/small_weights.bin"),
                    ]
                    var resolvedBranch: String? = nil
                    var resolvedPrefix: String? = nil
                    for cand in branchCandidates {
                        if let u = URL(string: "https://huggingface.co/\(repo)/resolve/\(cand.branch)/\(cand.path)"),
                           let sz = try? await self.headContentLength(url: u, token: token),
                           sz > 400_000_000 {
                            resolvedBranch = cand.branch
                            resolvedPrefix = cand.path.replacingOccurrences(of: "small_weights.bin", with: "")
                            if !hasSmallBinInPlan {
                                plan.append(PlannedDownload(
                                    url: u,
                                    destination: smallDestDir.appendingPathComponent("small_weights.bin"),
                                    displayName: cand.path,
                                    expectedBytes: sz
                                ))
                            }
                            break
                        }
                    }
                    if !hasSmallManInPlan, let br = resolvedBranch, let pfx = resolvedPrefix {
                        let manPath = "\(pfx)small_weights_manifest.json"
                        if let u = URL(string: "https://huggingface.co/\(repo)/resolve/\(br)/\(manPath)") {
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
                func resolveFileURL(fileName: String, customURL: String, directOverrideURL: String? = nil) -> URL? {
                    if let ext = directOverrideURL {
                        return URL(string: ext)
                    }
                    if singleRepo {
                        return URL(string: "https://huggingface.co/\(repo)/resolve/main/\(fileName)")
                    }
                    return URL(string: customURL)
                }

                var largeTargets: [(String, String, String?, Int64)] = [
                    (targetTier.fileName, ggufURL, targetTier.externalHFURLString, targetTier.expectedBytes),
                    (Self.pleFileName,    pleURL,  nil, Int64(11_520_258_240)),
                ]
                if wantMtp {
                    largeTargets.append((Self.mtpFileName, mtpURL, nil, Int64(1_578_429_920)))
                }

                for (fname, custom, directOverride, approxSize) in largeTargets {
                    guard let url = resolveFileURL(fileName: fname, customURL: custom, directOverrideURL: directOverride) else {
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
            var targets = [
                docs.appendingPathComponent(Self.universalAneSubdirP128),
                docs.appendingPathComponent(Self.universalAneSubdirT6),
                docs.appendingPathComponent(Self.universalAneSubdirShExp40),
                docs.appendingPathComponent(Self.aneSubdir),
                docs.appendingPathComponent(Self.aneSubdirP128),
                docs.appendingPathComponent(Self.aneSubdirT6),
                docs.appendingPathComponent(Self.aneSubdirShExp40),
                docs.appendingPathComponent("ane_h19p_chunks4"),
                docs.appendingPathComponent("draft_head_q4_0_73k.bin"),
                docs.appendingPathComponent(Self.pleFileName),
                docs.appendingPathComponent(Self.pleFileName + ".part"),
                docs.appendingPathComponent(Self.pleFileName + ".part.chunks.json"),
                docs.appendingPathComponent(Self.mtpFileName),
                docs.appendingPathComponent(Self.mtpFileName + ".part"),
                docs.appendingPathComponent(Self.mtpFileName + ".part.chunks.json"),
                docs.appendingPathComponent("coreai_cache_log.json"),
            ]
            for tier in ModelPrecisionTier.allCases {
                targets.append(docs.appendingPathComponent(tier.fileName))
                targets.append(docs.appendingPathComponent(tier.fileName + ".part"))
                targets.append(docs.appendingPathComponent(tier.fileName + ".part.chunks.json"))
            }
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

    private func fetchHFTree(repo: String, branch: String, subpath: String, token: String) async throws -> [HFTreeEntry] {
        let encodedBranch = branch.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? branch
        let urlStr = "https://huggingface.co/api/models/\(repo)/tree/\(encodedBranch)/\(subpath)?recursive=true"
        guard let url = URL(string: urlStr) else {
            throw NSError(domain: "HFDownloader", code: -4, userInfo: [NSLocalizedDescriptionKey: "Invalid HF repo/branch: \(repo) (\(branch))"])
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
                ? "Folder '\(subpath)' not found in HF repo '\(repo)' on branch '\(branch)'. Upload \(Self.aneArchTag) Mode-2 bundles (\(Self.aneSubdirP128)/, \(Self.aneSubdirT6)/, \(Self.aneSubdirShExp40)/) to branch '\(branch)' or update iOS to 27.2+."
                : "HF API returned HTTP \(http.statusCode) for \(repo) (branch '\(branch)')."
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
    var onVisionUpdated: (() -> Void)? = nil
    @Environment(\.dismiss) private var dismiss
    @State private var confirmDelete = false
    @State private var confirmPurgeCache = false
    @State private var tierPendingDelete: ModelPrecisionTier? = nil

    private func fmtBytes(_ b: Int64) -> String {
        if b <= 0 { return "0 MB" }
        let gb = Double(b) / 1e9
        if gb >= 1.0 { return String(format: "%.2f GB", gb) }
        return String(format: "%.1f MB", Double(b) / 1e6)
    }

    var body: some View {
        NavigationStack {
            List {
                #if os(macOS)
                Section {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("Weights & Models Folder")
                                .font(.caption.weight(.semibold))
                                .foregroundColor(.secondary)
                            Spacer()
                            if ModelWeightsManager.isUsingEnvDataDirOverride {
                                Text("ENV OVERRIDE")
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                    .foregroundColor(.orange)
                            } else if mgr.isCustomWeightsDirActive {
                                Text("CUSTOM")
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                    .foregroundColor(.cyan)
                            } else {
                                Text("DEFAULT")
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                    .foregroundColor(.gray)
                            }
                        }
                        Text(ModelWeightsManager.documentsDir.path)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundColor(.white.opacity(0.9))
                            .textSelection(.enabled)
                            .lineLimit(3)
                            .truncationMode(.middle)
                        HStack(spacing: 8) {
                            Button {
                                if let chosen = PlatformApp.chooseDirectory(
                                    initialURL: ModelWeightsManager.documentsDir,
                                    prompt: "Select Weights & Models Folder"
                                ) {
                                    mgr.setCustomWeightsFolder(chosen) {
                                        onUnloadEngine()
                                        if ModelWeightsManager.hasAllRequiredWeights() {
                                            onReadyToBoot()
                                            dismiss()
                                        }
                                    }
                                }
                            } label: {
                                Label("Choose Folder…", systemImage: "folder.badge.gearshape")
                            }
                            .buttonStyle(.bordered)
                            .tint(.cyan)
                            .disabled(mgr.isDownloading || ModelWeightsManager.isUsingEnvDataDirOverride)

                            Button {
                                PlatformApp.revealInFinder(ModelWeightsManager.documentsDir)
                            } label: {
                                Label("Reveal", systemImage: "arrow.up.forward.square")
                            }
                            .buttonStyle(.bordered)

                            if mgr.isCustomWeightsDirActive && !ModelWeightsManager.isUsingEnvDataDirOverride {
                                Button("Reset") {
                                    mgr.setCustomWeightsFolder(nil) {
                                        onUnloadEngine()
                                        if ModelWeightsManager.hasAllRequiredWeights() {
                                            onReadyToBoot()
                                            dismiss()
                                        }
                                    }
                                }
                                .buttonStyle(.bordered)
                                .tint(.orange)
                                .disabled(mgr.isDownloading)
                            }
                        }
                    }
                    .padding(.vertical, 2)
                } header: {
                    Text("macOS Storage Location")
                } footer: {
                    Text("Pick any local folder or external SSD to store or reuse downloaded Qwen4 weights (~28.4 GB).")
                        .font(.caption2)
                }
                #endif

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

                        if mgr.isCompilingVisionCache {
                            VStack(alignment: .leading, spacing: 6) {
                                HStack(spacing: 8) {
                                    ProgressView()
                                        .controlSize(.small)
                                    Text("Compiling Vision ANE cache (\(min(mgr.visionCompileStep + 1, 3))/3) — keep app open (~30–90s once)")
                                        .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                                        .foregroundColor(.cyan)
                                }
                                ProgressView(value: Double(mgr.visionCompileStep), total: 3.0)
                                    .tint(.cyan)
                                if !mgr.currentFileName.isEmpty {
                                    Text(mgr.currentFileName)
                                        .font(.system(size: 10, design: .monospaced))
                                        .foregroundColor(.gray)
                                        .lineLimit(1)
                                        .truncationMode(.middle)
                                }
                            }
                        } else if mgr.isDownloading || mgr.totalExpectedBytes > 0 {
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

                        if let notice = mgr.incompatibleBundleNotice {
                            HStack(alignment: .top, spacing: 8) {
                                Image(systemName: "exclamationmark.triangle.fill")
                                    .foregroundColor(.orange)
                                    .padding(.top, 2)
                                Text(notice)
                                    .font(.system(size: 12))
                                    .foregroundColor(.orange)
                            }
                            .padding(8)
                            .background(Color.orange.opacity(0.14))
                            .cornerRadius(8)
                        } else if mgr.allRequiredReady && !mgr.hasUniversalAneInstalled && !mgr.isDownloading {
                            VStack(alignment: .leading, spacing: 8) {
                                HStack(alignment: .top, spacing: 8) {
                                    Image(systemName: "sparkles")
                                        .foregroundColor(.cyan)
                                        .padding(.top, 2)
                                    VStack(alignment: .leading, spacing: 3) {
                                        Text("Universal .aimodel Recommended (\(ModelWeightsManager.usesShExpOnlyAne ? "~126 MB" : "~1.54 GB"))")
                                            .font(.system(size: 12, weight: .bold))
                                            .foregroundColor(.cyan)
                                        Text("You are using legacy precompiled .aimodelc bundles. Download universal .aimodel and recompile on-device for best speed and full iOS 27.0–27.3+ compatibility (keeps your 25 GB GGUF/PLE/MTP weights).")
                                            .font(.system(size: 11.5))
                                            .foregroundColor(.white.opacity(0.85))
                                    }
                                }
                                Button(action: {
                                    mgr.upgradeToUniversalAndRecompile(
                                        onBeforeUpgrade: { onUnloadEngine() },
                                        onComplete: {
                                            onReadyToBoot()
                                            dismiss()
                                        }
                                    )
                                }) {
                                    HStack(spacing: 6) {
                                        Image(systemName: "arrow.triangle.2.circlepath.circle.fill")
                                        Text("Download .aimodel & Recompile")
                                    }
                                    .font(.system(size: 13, weight: .semibold))
                                    .frame(maxWidth: .infinity)
                                }
                                .buttonStyle(.borderedProminent)
                                .buttonBorderShape(.roundedRectangle(radius: 9))
                                .tint(.cyan)
                                .foregroundColor(.black)
                            }
                            .padding(10)
                            .background(Color.cyan.opacity(0.12))
                            .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.cyan.opacity(0.35), lineWidth: 1))
                            .cornerRadius(10)
                        }

                        if let err = mgr.errorMessage {
                            Text(err)
                                .font(.system(size: 12))
                                .foregroundColor(.red)
                        }
                    }
                    .padding(.vertical, 4)

                    HStack(spacing: 10) {
                        if mgr.isDownloading {
                            Button(action: { mgr.pauseDownload() }) {
                                HStack(spacing: 6) {
                                    Image(systemName: mgr.isCompilingVisionCache ? "cpu" : "pause.fill")
                                    Text(mgr.isCompilingVisionCache ? "Compiling ANE Cache..." : "Pause")
                                }
                                .font(.system(size: 14, weight: .semibold))
                                .lineLimit(1)
                                .frame(maxWidth: .infinity, minHeight: 22)
                            }
                            .buttonStyle(.borderedProminent)
                            .buttonBorderShape(.roundedRectangle(radius: 11))
                            .tint(mgr.isCompilingVisionCache ? .cyan : .orange)
                            .disabled(mgr.isCompilingVisionCache)
                        } else {
                            Button(action: {
                                mgr.startDownload {
                                    onReadyToBoot()
                                    dismiss()
                                }
                            }) {
                                HStack(spacing: 6) {
                                    Image(systemName: "arrow.down.circle.fill")
                                    Text(mgr.allRequiredReady ? "Verify Files" : "Download Weights")
                                }
                                .font(.system(size: 14, weight: .semibold))
                                .lineLimit(1)
                                .minimumScaleFactor(0.85)
                                .frame(maxWidth: .infinity, minHeight: 22)
                            }
                            .buttonStyle(.borderedProminent)
                            .buttonBorderShape(.roundedRectangle(radius: 11))
                            .tint(.blue)
                        }

                        if mgr.allRequiredReady && !mgr.isDownloading {
                            Button(action: {
                                onReadyToBoot()
                                dismiss()
                            }) {
                                HStack(spacing: 6) {
                                    Image(systemName: "play.fill")
                                    Text("Load Model")
                                }
                                .font(.system(size: 14, weight: .semibold))
                                .lineLimit(1)
                                .minimumScaleFactor(0.85)
                                .frame(maxWidth: .infinity, minHeight: 22)
                            }
                            .buttonStyle(.borderedProminent)
                            .buttonBorderShape(.roundedRectangle(radius: 11))
                            .tint(.green)
                        }
                    }
                    .padding(.vertical, 2)
                } header: {
                    Text("Anemll Forge · Qwen4-35B-A3B (\(ModelWeightsManager.detectedChipDisplayName) \(ModelWeightsManager.detectedDeviceArch))")
                }

                #if os(macOS)
                Section {
                    if let envPath = ModelWeightsManager.envModelOverridePath {
                        HStack(alignment: .top, spacing: 8) {
                            Image(systemName: "terminal.fill")
                                .foregroundColor(.orange)
                                .padding(.top, 2)
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Q4H_MODEL_GGUF Environment Override Active")
                                    .font(.system(size: 12, weight: .semibold))
                                    .foregroundColor(.orange)
                                Text(envPath)
                                    .font(.system(size: 10.5, design: .monospaced))
                                    .foregroundColor(.white.opacity(0.85))
                                    .lineLimit(2)
                                    .truncationMode(.middle)
                            }
                        }
                        .padding(8)
                        .background(Color.orange.opacity(0.12))
                        .cornerRadius(8)
                    }

                    let physGiB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
                    let activeTier = ModelWeightsManager.resolvedInstalledTier ?? mgr.selectedPrecisionTier
                    let hasBase = ModelWeightsManager.hasBaseNonGgufWeights()

                    ForEach(ModelPrecisionTier.allCases) { tier in
                        let isInstalled = mgr.installedPrecisionTiers.contains(tier)
                        let isActive = isInstalled && tier == activeTier && ModelWeightsManager.envModelOverridePath == nil
                        let isThisDownloading = mgr.downloadingPrecisionTier == tier
                        let badge = tier.residencyBadge(physicalMemoryGiB: physGiB)
                        let badgeColor: Color = {
                            switch badge.kind {
                            case .resident:  return .mint
                            case .tight:     return .orange
                            case .streaming: return .gray
                            }
                        }()

                        HStack(spacing: 10) {
                            Image(systemName: isActive ? "checkmark.circle.fill" : (isInstalled ? "checkmark.circle" : "arrow.down.circle"))
                                .foregroundColor(isActive ? .green : (isInstalled ? .cyan : .secondary))
                                .font(.system(size: 18))

                            VStack(alignment: .leading, spacing: 3) {
                                HStack(spacing: 6) {
                                    Text(tier.displayName)
                                        .font(.system(size: 13.5, weight: .semibold))
                                    Text(tier.shortBadge)
                                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                        .padding(.horizontal, 5)
                                        .padding(.vertical, 1)
                                        .background(Color.cyan.opacity(0.18))
                                        .foregroundColor(.cyan)
                                        .cornerRadius(4)
                                    Text(badge.label)
                                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                                        .padding(.horizontal, 5)
                                        .padding(.vertical, 1)
                                        .background(badgeColor.opacity(0.18))
                                        .foregroundColor(badgeColor)
                                        .cornerRadius(4)
                                }
                                Text(tier.qualitySummary)
                                    .font(.system(size: 11))
                                    .foregroundColor(.gray)
                                    .lineLimit(1)
                            }

                            Spacer(minLength: 8)

                            if isActive {
                                Text("Active")
                                    .font(.system(size: 11, weight: .semibold))
                                    .foregroundColor(.green)
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 4)
                                    .background(Color.green.opacity(0.16))
                                    .cornerRadius(6)
                            } else if isInstalled {
                                HStack(spacing: 6) {
                                    Button("Use") {
                                        mgr.selectPrecisionTier(tier) {
                                            onUnloadEngine()
                                            onReadyToBoot()
                                            dismiss()
                                        }
                                    }
                                    .buttonStyle(.bordered)
                                    .tint(.cyan)
                                    .controlSize(.small)
                                    .disabled(mgr.isDownloading)

                                    Button(role: .destructive) {
                                        tierPendingDelete = tier
                                    } label: {
                                        Image(systemName: "trash")
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                    .disabled(mgr.isDownloading)
                                    .help("Remove \(tier.fileName) to free \(String(format: "%.2f", tier.approxGB)) GB")
                                }
                            } else if isThisDownloading {
                                HStack(spacing: 5) {
                                    ProgressView()
                                        .controlSize(.small)
                                    Text("Downloading")
                                        .font(.system(size: 11, design: .monospaced))
                                        .foregroundColor(.cyan)
                                }
                            } else {
                                Button {
                                    if hasBase {
                                        mgr.downloadPrecisionTier(tier) {
                                            onUnloadEngine()
                                            onReadyToBoot()
                                            dismiss()
                                        }
                                    } else {
                                        mgr.selectedPrecisionTier = tier
                                        mgr.refreshLocalStatus()
                                        mgr.startDownload {
                                            onUnloadEngine()
                                            onReadyToBoot()
                                            dismiss()
                                        }
                                    }
                                } label: {
                                    Text(String(format: "Download (%.1f GB)", tier.approxGB))
                                        .font(.system(size: 11.5, weight: .semibold))
                                }
                                .buttonStyle(.borderedProminent)
                                .tint(.blue)
                                .controlSize(.small)
                                .disabled(mgr.isDownloading)
                            }
                        }
                        .padding(.vertical, 2)
                    }
                } header: {
                    Text("Model Precision (GSQ-RCO)")
                } footer: {
                    Text("All tiers share your existing Engram PLE, MTP5, and CoreAI ANE bundles — switching downloads only the single GGUF file with zero ANE recompilation. Powered by ISTA-DASLab GSQ-RCO.")
                        .font(.caption2)
                }
                #endif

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

                    // Optional Vision Adapter quick install / remove action
                    HStack(spacing: 10) {
                        if !mgr.isVisionInstalled {
                            Button(action: { mgr.downloadVisionAdapter(onComplete: onVisionUpdated) }) {
                                HStack(spacing: 6) {
                                    Image(systemName: "eye.circle.fill")
                                    Text("Download Vision Adapter (~450 MB)")
                                }
                                .font(.system(size: 13, weight: .semibold))
                                .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.borderedProminent)
                            .buttonBorderShape(.roundedRectangle(radius: 9))
                            .tint(.cyan)
                            .foregroundColor(.black)
                            .disabled(mgr.isDownloading)
                        } else {
                            Button(role: .destructive, action: { mgr.removeVisionAdapter(onComplete: onVisionUpdated) }) {
                                HStack(spacing: 6) {
                                    Image(systemName: "trash")
                                    Text("Remove Optional Vision Adapter")
                                }
                                .font(.system(size: 12, weight: .medium))
                                .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.bordered)
                            .buttonBorderShape(.roundedRectangle(radius: 9))
                            .disabled(mgr.isDownloading)
                        }
                    }
                    .padding(.vertical, 2)
                }

                Section("Hugging Face Source") {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("CoreAI ANE & Weights Repo (owner/repo)")
                            .font(.caption)
                            .foregroundColor(.gray)
                        TextField("anemll/Qwen4-35B-A3B-CoreAI-ANE", text: $mgr.coreAIRepo)
                            .platformNoAutocap()
                            .autocorrectionDisabled()
                            .font(.system(size: 13, design: .monospaced))
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("CoreAI ANE HF Branch")
                                .font(.caption)
                                .foregroundColor(.gray)
                            Spacer()
                            Text("Auto: \(ModelWeightsManager.recommendedAneHFBranch) · \(PlatformDevice.osPlatformName) \(ModelWeightsManager.detectedIOSVersion)")
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundColor(.cyan)
                        }
                        TextField("27.0 or main", text: $mgr.aneHFBranch)
                            .platformNoAutocap()
                            .autocorrectionDisabled()
                            .font(.system(size: 13, design: .monospaced))
                    }

                    Toggle("All weights hosted in same HF repo", isOn: $mgr.useSingleRepo)

                    if !mgr.useSingleRepo {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("IQ2_S Routed MoE GGUF URL")
                                .font(.caption).foregroundColor(.gray)
                            TextField("https://huggingface.co/.../resolve/main/...", text: $mgr.ggufURLString)
                                .platformNoAutocap().autocorrectionDisabled()
                                .font(.system(size: 11, design: .monospaced))
                        }
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Engram IQ4_NL PLE URL")
                                .font(.caption).foregroundColor(.gray)
                            TextField("https://huggingface.co/.../resolve/main/...", text: $mgr.pleURLString)
                                .platformNoAutocap().autocorrectionDisabled()
                                .font(.system(size: 11, design: .monospaced))
                        }
                        if mgr.includeMtpWeights {
                            VStack(alignment: .leading, spacing: 4) {
                                Text("Dec 7 MTP Q4_K GGUF URL")
                                    .font(.caption).foregroundColor(.gray)
                                TextField("https://huggingface.co/.../resolve/main/...", text: $mgr.mtpURLString)
                                    .platformNoAutocap().autocorrectionDisabled()
                                    .font(.system(size: 11, design: .monospaced))
                            }
                        }
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        Text("HF Token (optional, for private/gated repos)")
                            .font(.caption).foregroundColor(.gray)
                        SecureField("hf_...", text: $mgr.hfToken)
                            .platformNoAutocap()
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

                    #if os(macOS)
                    Button {
                        PlatformApp.revealInFinder(ModelWeightsManager.documentsDir)
                    } label: {
                        Label("Reveal Weights Folder in Finder", systemImage: "folder")
                            .foregroundColor(.cyan)
                    }
                    #endif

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
                    Text("Every ANE bundle is specialized with purgeConditions: [.storagePressure, .sourceAssetChangedOrDeleted] and logged to coreai_cache_log.json so the OS reclaims cache on uninstall — or tap Wipe before uninstalling to reclaim immediately.")
                        .font(.caption2)
                }
            }
            .navigationTitle("Model Weights")
            .platformInlineNavTitle()
            .toolbar {
                ToolbarItem(placement: PlatformToolbarPlacement.trailing) {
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
            .alert(
                "Remove \(tierPendingDelete?.displayName ?? "model tier")?",
                isPresented: Binding(
                    get: { tierPendingDelete != nil },
                    set: { if !$0 { tierPendingDelete = nil } }
                )
            ) {
                Button("Remove File", role: .destructive) {
                    if let tier = tierPendingDelete {
                        mgr.removePrecisionTier(tier)
                    }
                    tierPendingDelete = nil
                }
                Button("Cancel", role: .cancel) {
                    tierPendingDelete = nil
                }
            } message: {
                if let tier = tierPendingDelete {
                    Text("Deletes \(tier.fileName) (~\(String(format: "%.2f", tier.approxGB)) GB) while keeping your active model, Engram PLE, MTP5, and CoreAI ANE cache intact.")
                }
            }
            .onAppear {
                Task { @MainActor in
                    _ = await mgr.checkAndPurgeIncompatible27_2BundlesIfNeeded()
                    mgr.refreshLocalStatus()
                }
            }
        }
        #if os(macOS)
        .frame(minWidth: 560, minHeight: 620)
        #endif
        .preferredColorScheme(.dark)
    }
}
