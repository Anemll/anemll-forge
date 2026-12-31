import AVFoundation
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers
#if os(iOS)
import SafariServices
import UIKit
#else
import AppKit
#endif
import WebKit
import os

private func platformSwiftUIImage(from data: Data) -> Image? {
    #if os(iOS)
    guard let ui = UIImage(data: data) else { return nil }
    return Image(uiImage: ui)
    #else
    guard let ns = NSImage(data: data) else { return nil }
    return Image(nsImage: ns)
    #endif
}

enum Qwen4ThinkingLevel: String, CaseIterable, Identifiable, Sendable {
    case off   = "off"
    case low   = "low"
    case high  = "high"
    case xhigh = "xhigh"

    var id: String { rawValue }

    var label: String {
        switch self {
        case .off:   return "Off"
        case .low:   return "Low"
        case .high:  return "High"
        case .xhigh: return "XHigh"
        }
    }

    var shortBadge: String {
        switch self {
        case .off:   return "Off"
        case .low:   return "Low"
        case .high:  return "High"
        case .xhigh: return "XHi"
        }
    }

    /// Qwen4 native tokenizer.chat_template assistant prefix
    var assistantThinkPrefix: String {
        self == .off ? "<think></think>" : "<think>"
    }

    /// Character cap (~4 chars/tok) for unclosed `<think>` scratchpad before cleanly closing `</think>`
    /// and continuing directly into the visible answer so `low`/`high` never loop endlessly in reasoning.
    var thinkingCharBudget: Int {
        switch self {
        case .off:   return 0
        case .low:   return 6144   // ~1.5K-1.8K tokens
        case .high:  return 12288  // ~3K-3.6K tokens
        case .xhigh: return 24576  // ~6K-7K tokens
        }
    }
}

private final class WeakVMBox: @unchecked Sendable {
    weak var vm: HybridChatViewModel?
    init(_ vm: HybridChatViewModel) { self.vm = vm }
}

@MainActor
final class HybridChatViewModel: ObservableObject {
    @Published var messages: [ChatMessage] = []
    @Published var inputText: String = ""
    @Published var pendingImages: [Data] = []
    @Published var statusText: String = "Starting Anemll Forge · Qwen4-35B-A3B (CoreAI ANE + Metal 4)..."

    var isVisionInstalled: Bool { ModelWeightsManager.hasVisionAdapter() }

    func refreshVisionState() {
        objectWillChange.send()
        Task {
            let status = await CoreAICacheLedger.shared.currentStatus()
            await MainActor.run {
                self.cacheEntryCount = status.entryCount
                self.objectWillChange.send()
            }
        }
    }

    func attachImageData(_ data: Data) {
        guard !data.isEmpty, pendingImages.count < 4 else { return }
        pendingImages.append(data)
    }

    func removePendingImage(at index: Int) {
        guard pendingImages.indices.contains(index) else { return }
        pendingImages.remove(at: index)
    }
    @Published var isLoaded: Bool = false
    @Published var isLoading: Bool = false
    @Published var isGenerating: Bool = false
    @Published var showWeightsSheet: Bool = false
    @Published var showRamSheet: Bool = false
    @Published var targetTotalRamGB: Double = {
        let b = HardwareProfile.current().ramBudget
        let saved = UserDefaults.standard.double(forKey: "q4_ane_target_total_ram_gb")
        if saved >= b.minGB { return min(b.maxGB, max(b.minGB, (saved * 4.0).rounded() / 4.0)) }
        return b.recommendedGB
    }()
    @Published var longPrefill = HybridLongPrefill(
        rawValue: UserDefaults.standard.string(forKey: "q4_ane_long_prefill") ?? ""
    ) ?? .automatic
    @Published var decodeSharedMode: HybridDecodeSharedMode = {
        let p = HardwareProfile.current()
        guard p.isSupported else { return .ane }
        if let raw = UserDefaults.standard.string(forKey: "q4_decode_shared_mode_v1"),
           let saved = HybridDecodeSharedMode(rawValue: raw) {
            return saved
        }
        if UserDefaults.standard.object(forKey: "q4_gpu_decode_shared_v4") != nil {
            let legacyGpu = UserDefaults.standard.bool(forKey: "q4_gpu_decode_shared_v4")
            if legacyGpu { return .gpu }
            return (p.family == .a20) ? .adaptive : .ane
        }
        if p.family == .a20 { return .adaptive }
        return p.defaultGpuDecodeShared ? .gpu : .ane
    }()
    var gpuDecodeShared: Bool { decodeSharedMode == .gpu }
    @Published var pinExpertCache: Bool = {
        let p = HardwareProfile.current()
        guard p.isSupported, !p.isSingleAne, p.physicalRamGB >= 10.0 else { return false }
        // Default OFF on iOS 27.x: mlock()ing 3+ GB of SLRU slabs pushed system-wide wired RAM
        // past 9.5 GB / 12 GB on Duo (vm-pageshortage Jetsam). Opt-in uses safe 1.6 GB + wired-RAM guard.
        if UserDefaults.standard.object(forKey: "q4_pin_expert_cache_v2") != nil {
            return UserDefaults.standard.bool(forKey: "q4_pin_expert_cache_v2")
        }
        return false
    }()
    /// Preemptible speculative expert prefetch:
    /// 0 = Off, 1 = D1 Adaptive (91% pure-EMA), 2 = D1 Always (82% + vacant zero-copy), 3 = D2 Wide (Experimental).
    @Published var preemptPrefetchMode: Int = {
        if UserDefaults.standard.object(forKey: "q4_preempt_prefetch_mode_v2") != nil {
            let saved = UserDefaults.standard.integer(forKey: "q4_preempt_prefetch_mode_v2")
            return (0...3).contains(saved) ? saved : HardwareProfile.current().defaultPreemptPrefetchMode
        }
        return HardwareProfile.current().defaultPreemptPrefetchMode
    }()
    nonisolated static var selectableContextOptions: [Int] {
        HardwareProfile.current().selectableContextOptions
    }

    /// Context options valid for a KV cache format: below 30 GB, 128K (131072) requires KV8 —
    /// FP16 KV at 128K would leave no SLRU headroom on 16 GB Macs.
    nonisolated static func selectableContextOptions(for kv: HybridKVCacheFormat) -> [Int] {
        let hw = HardwareProfile.current()
        let options = hw.selectableContextOptions
        if hw.physicalRamGB < 30.0 && kv != .kv8 {
            return options.filter { $0 < 131072 }
        }
        // Below 30 GB, 256K stays above 128K only with KV8 (non-KV8 is already filtered
        // above; KV8 at 256K would need ~2.9 GiB KV).
        if hw.physicalRamGB < 30.0 && kv == .kv8 {
            return options.filter { $0 <= 131072 }
        }
        return options
    }

    @Published var maxContextTokens: Int = {
        let saved = UserDefaults.standard.integer(forKey: "q4_ane_max_ctx")
        let hw = HardwareProfile.current()
        let savedKv = UserDefaults.standard.string(forKey: "q4_kv_cache_format")
            .flatMap(HybridKVCacheFormat.init(rawValue:))
            ?? ((hw.physicalRamGB < 10.0) ? .kv8 : .fp16)
        var allowed = HybridChatViewModel.selectableContextOptions(for: savedKv)
        allowed.append(5120)
        if allowed.contains(saved) { return saved }
        if let maxAllowed = allowed.max(), saved > maxAllowed { return maxAllowed }
        return 16384 // Lazy mmap QSA KV (22 MiB/1K only when filled; 0 MB extra on short chats!)
    }()
    @Published var kvCacheFormat: HybridKVCacheFormat = {
        if let raw = UserDefaults.standard.string(forKey: "q4_kv_cache_format"),
           let fmt = HybridKVCacheFormat(rawValue: raw) {
            return fmt
        }
        let hw = HardwareProfile.current()
        return (hw.physicalRamGB < 10.0) ? .kv8 : .fp16
    }()
    @Published var naxInt8Prefill: Bool = {
        if UserDefaults.standard.object(forKey: "q4_nax_i8_prefill_v1") != nil {
            return UserDefaults.standard.bool(forKey: "q4_nax_i8_prefill_v1")
        }
        return true
    }()
    /// `0` = Auto (scales dynamically with Context Window and Thinking Level); otherwise explicit token cap (128...16384).
    @Published var maxOutputTokens: Int = {
        guard UserDefaults.standard.object(forKey: "q4_ane_max_out_tokens") != nil else { return 0 }
        let saved = UserDefaults.standard.integer(forKey: "q4_ane_max_out_tokens")
        if saved == 0 || (saved >= 128 && saved <= 16384) { return saved }
        return 0
    }()
    @Published var thinkingLevel: Qwen4ThinkingLevel = {
        if let raw = UserDefaults.standard.string(forKey: "q4_ane_thinking_level"),
           let lvl = Qwen4ThinkingLevel(rawValue: raw) {
            return lvl
        }
        return .off
    }()
    @Published var agentModeEnabled: Bool = {
        UserDefaults.standard.bool(forKey: "q4_ane_agent_mode")
    }()
    @Published var agentAllowWeb: Bool = {
        if UserDefaults.standard.object(forKey: "q4_ane_agent_allow_web") == nil { return true }
        return UserDefaults.standard.bool(forKey: "q4_ane_agent_allow_web")
    }()
    @Published var agentCodingTools: Bool = {
        if UserDefaults.standard.object(forKey: "q4_ane_agent_coding_tools") == nil { return true }
        return UserDefaults.standard.bool(forKey: "q4_ane_agent_coding_tools")
    }()
    @Published var agentFilesInFilesApp: Bool = Qwen4AgentToolExecutor.exposeInFilesApp
    @Published var autoCompactEnabled: Bool = {
        if UserDefaults.standard.object(forKey: "q4_ane_auto_compact") == nil { return true }
        return UserDefaults.standard.bool(forKey: "q4_ane_auto_compact")
    }()
    @Published var showTelemetryBar: Bool = {
        if UserDefaults.standard.object(forKey: "q4_show_telemetry_bar") == nil { return true }
        return UserDefaults.standard.bool(forKey: "q4_show_telemetry_bar")
    }() {
        didSet { UserDefaults.standard.set(showTelemetryBar, forKey: "q4_show_telemetry_bar") }
    }
    @Published var showQuickPrompts: Bool = {
        if UserDefaults.standard.object(forKey: "q4_show_quick_prompts") == nil { return true }
        return UserDefaults.standard.bool(forKey: "q4_show_quick_prompts")
    }() {
        didSet { UserDefaults.standard.set(showQuickPrompts, forKey: "q4_show_quick_prompts") }
    }
    @Published var currentCtxPos: Int = 0
    @Published var pendingToolApprovalId: UUID? = nil
    @Published var decodeTps: Double = 0.0
    @Published var prefillTps: Double = 0.0
    @Published var isPrefilling: Bool = false
    @Published var prefillDoneTokens: Int = 0
    @Published var prefillTotalTokens: Int = 0
    @Published var prefillChunkIndex: Int = 0
    @Published var prefillTotalChunks: Int = 0
    @Published var ramGB: Double = 0.0
    @Published var slruHitPct: Double = 0.0
    @Published var mtpTokPerCyc: Double = 0.0
    @Published var thermal: String = "nominal"
    @Published var aneBundlesLoaded: Int = 0
    @Published var aneGdnLayers: Int = 0
    @Published var aneShExpActive: Bool = false
    @Published var aneShExpAdaptive: Bool = false
    @Published var aneArch: String = ""
    @Published var aneCalls: UInt64 = 0
    @Published var aneMsPerCyc: Double = 0.0
    @Published var loadedExpertsMiB: Double = 0.0
    @Published var loadedDenseMiB: Double = 0.0
    @Published var loadedAllResident: Bool = false
    @Published var loadedMmapDirect: Bool = false
    @Published var loadedSlruTotalSlots: Int = 0
    @Published var coreAiCacheError: String? = nil
    @Published var folderAccessError: String? = nil
    @Published var coreAiRecompileNotice: String? = nil
    @Published var isRebuildingCache: Bool = false
    @Published var rebuildCacheStep: Int = 0
    @Published var rebuildCacheTotal: Int = 0
    @Published var rebuildCacheDetail: String = ""
    @Published var isPreparingAneCache: Bool = false
    @Published var loadProgress: Double? = nil
    @Published var loadStageDetail: String = ""
    @Published var loadElapsedSec: Int = 0
    private var loadPollTask: Task<Void, Never>? = nil
    private var bootTask: Task<Void, Never>? = nil
    private var bootGeneration: UInt64 = 0
    @Published var cacheSchemaVersion: String = CoreAICacheLedger.currentSchemaVersion
    @Published var cacheOsVersion: String = ProcessInfo.processInfo.operatingSystemVersionString
    @Published var cacheEntryCount: Int = 0
    @Published var showAboutSheet: Bool = false
    @Published var presentedGmailMessage: GmailFullMessage? = nil
    @Published var isLoadingGmailMessage: Bool = false
    @Published var hasSavedHTML: Bool = false

    private var session: Qwen4HybridSession? = nil
    var activeSession: Qwen4HybridSession? { session }
    private var genTask: Task<Void, Never>? = nil
    private var trickleTask: Task<Void, Never>? = nil
    private var monitorTask: Task<Void, Never>? = nil
    private var pendingStreamText: String = ""
    private var activeReply: ChatReplyBuffer?
    private var pendingToolApprovalCont: CheckedContinuation<Bool, Never>? = nil
    private var needsRestoredContextCarry: Bool = false
    private var activeHTMLMessageText: String? = nil

    private static var chatPersistURL: URL {
        Qwen4AgentToolExecutor.activeSessionDir.appendingPathComponent("chat.json")
    }

    private static var legacyChatPersistURL: URL {
        Qwen4AgentToolExecutor.workspaceDir.appendingPathComponent("last_chat.json")
    }

    init() {
        loadPersistedChat()
        let box = WeakVMBox(self)
        Qwen4AgentToolExecutor.openLatestHTMLHandler = { relPath in
            box.vm?.openLatestGeneratedHTML(relativePath: relPath) ?? false
        }
        Qwen4AgentToolExecutor.testLatestHTMLHandler = { relPath, find, replace in
            guard let vm = box.vm else {
                return ("No active chat session.", false)
            }
            return await vm.testOrPatchLatestHTML(relativePath: relPath, find: find, replace: replace)
        }
        Qwen4AgentToolExecutor.webScreenshotHandler = { urlString in
            guard let vm = box.vm else {
                return ("No active chat session.", false, nil)
            }
            vm.unlockPinnedCacheForExternalUI()
            return await WebPageScreenshotRunner.capture(urlString: urlString)
        }
        Qwen4AgentToolExecutor.onSavedHTMLUpdated = { _, newHTML in
            box.vm?.syncSavedHTMLIntoChat(newHTML: newHTML)
        }
        InAppHTMLPreviewPresenter.onWillPresent = {
            box.vm?.unlockPinnedCacheForExternalUI()
        }
        InAppHTMLPreviewPresenter.onAskWithSnapshot = { jpegData in
            guard let vm = box.vm else { return }
            vm.attachImageData(jpegData)
            if vm.inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                vm.inputText = "Inspect this rendered page screenshot and tell me if anything looks wrong or how to improve it."
            }
            vm.statusText = "Attached browser screenshot — tap Send to analyze with CoreAI ANE Vision."
        }
        InAppHTMLPreviewPresenter.onFixWithAI = { errorReport in
            guard let vm = box.vm, !vm.isGenerating else { return }
            let ctx = vm.latestGeneratedHTML().map { HTMLSmokeTester.extractErrorContext(html: $0, errorText: errorReport) } ?? ""
            let ctxPart = ctx.isEmpty ? "" : "\n\nCode around the error:\n\(ctx)"
            let prompt: String
            if vm.agentModeEnabled && vm.agentCodingTools {
                prompt = "The HTML game in latest.html threw a JS runtime error:\n\(errorReport)\(ctxPart)\nCall edit(path=\"latest.html\", edits=[{\"oldText\":\"...\",\"newText\":\"...\"}]) to patch only the buggy lines (do NOT rewrite the whole file)."
            } else {
                prompt = "The HTML game threw a JS runtime error when run in the browser:\n\(errorReport)\(ctxPart)\nPlease fix the bug and output the corrected complete single-file HTML."
            }
            vm.send(prompt)
        }
        AgentTaskScheduler.shared.onExecuteTask = { task in
            guard let vm = box.vm, vm.isLoaded, !vm.isGenerating else { return false }
            vm.send(
                task.prompt,
                displayText: "⏰ [Scheduled: \(task.title)]\n\(task.prompt)",
                forceAgentMode: true,
                scheduledTaskId: task.id
            )
            return true
        }
        AgentTaskScheduler.shared.startHeartbeat()
        GmailConnector.onOpenEmail = { msg in
            box.vm?.presentedGmailMessage = msg
        }
        HybridMemoryPressureMonitor.shared.setHandler { level in
            Task { @MainActor in
                guard let vm = box.vm, let sess = vm.session else { return }
                let isGen = vm.isGenerating
                let targetMB = level >= 3 ? 1850.0 : (level >= 2 ? 1600.0 : 1400.0)
                let minKeep = level >= 3 ? 0.55 : (level >= 2 ? 0.75 : 0.80)
                Task.detached(priority: .userInitiated) {
                    await sess.unlockSlab()
                    guard !isGen else { return }
                    let rec = await sess.trimColdSlru(targetAvailMB: targetMB, minKeepFrac: minKeep, pressureLevel: level)
                    if rec > 0 {
                        await MainActor.run {
                            box.vm?.ramGB = hybridPhysFootprintMBPublic() / 1000.0
                        }
                    }
                }
            }
        }
    }

    func unlockPinnedCacheForExternalUI() {
        guard let sess = session else { return }
        Task.detached(priority: .userInitiated) {
            await sess.unlockSlab()
        }
    }

    func latestGeneratedHTML(relativePath: String? = nil) -> String? {
        if let rel = relativePath, !rel.isEmpty {
            return Qwen4AgentToolExecutor.readSavedFile(relativePath: rel)
        }
        if let draft = activeHTMLMessageText, let html = Self.extractLastHTMLBlock(from: draft) {
            return html
        }
        for msg in messages.reversed() where !msg.isUser {
            if let html = Self.extractLastHTMLBlock(from: msg.text, expectsThinking: msg.expectsThinking) {
                return html
            }
        }
        return Qwen4AgentToolExecutor.readSavedFile(relativePath: "latest.html")
    }

    func refreshSavedHTMLState() {
        let available = latestGeneratedHTML() != nil
        if hasSavedHTML != available {
            hasSavedHTML = available
        }
    }

    /// Mirrors an on-disk HTML edit (`Documents/agent/latest.html` or saved `.html`) back into the chat card so Copy / Run HTML stay in sync.
    func syncSavedHTMLIntoChat(newHTML: String) {
        hasSavedHTML = !newHTML.isEmpty
        if let draft = activeHTMLMessageText,
           Self.extractLastHTMLBlock(from: draft) != nil,
           let updatedDraft = Self.replaceLastHTMLBlock(in: draft, with: newHTML) {
            activeHTMLMessageText = updatedDraft
        }
        for msg in messages.reversed() where !msg.isUser {
            if Self.extractLastHTMLBlock(from: msg.text, expectsThinking: msg.expectsThinking) != nil,
               let updated = Self.replaceLastHTMLBlock(in: msg.text, with: newHTML) {
                msg.text = updated
                savePersistedChat()
                break
            }
        }
    }

    func openGmailMessage(id: String) {
        let cleanId = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanId.isEmpty, GmailConnector.shared.isConnected else { return }
        isLoadingGmailMessage = true
        let prevStatus = statusText
        statusText = "Opening email..."
        Task { @MainActor [weak self] in
            defer { self?.isLoadingGmailMessage = false }
            do {
                let full = try await GmailConnector.shared.readMessage(id: cleanId, maxBodyChars: 12000)
                self?.presentedGmailMessage = full
                self?.statusText = prevStatus
            } catch {
                self?.statusText = "Could not open email: \(error.localizedDescription)"
            }
        }
    }

    /// Opens a saved HTML file from Documents/agent/ or the most recent HTML fenced code block in the built-in WKWebView runner.
    @discardableResult
    func openLatestGeneratedHTML(relativePath: String? = nil) -> Bool {
        guard let html = latestGeneratedHTML(relativePath: relativePath) else { return false }
        unlockPinnedCacheForExternalUI()
        let title = (relativePath?.isEmpty == false) ? (relativePath ?? "Local HTML Runner") : "Local HTML Runner"
        InAppHTMLPreviewPresenter.present(html: html, title: title)
        return true
    }

    /// Runs a fast headless WKWebView smoke check on Documents/agent/<path> (default latest.html).
    /// When `find` is provided, patches only that snippet in-place on disk + in chat and immediately re-tests!
    func testOrPatchLatestHTML(relativePath: String? = nil, find: String?, replace: String?) async -> (String, Bool) {
        let targetFile = (relativePath?.isEmpty == false) ? relativePath! : "latest.html"
        let trimmedFind = (find ?? "").trimmingCharacters(in: .newlines)
        if !trimmedFind.isEmpty {
            let replacement = replace ?? ""
            guard let patchedHTML = applyInPlaceHTMLPatch(relativePath: targetFile, find: trimmedFind, replace: replacement) else {
                let currentHTML = latestGeneratedHTML(relativePath: relativePath) ?? ""
                let hint = currentHTML.isEmpty
                    ? "No saved HTML file exists yet."
                    : "Could not find exact 'find' snippet in Documents/agent/\(targetFile). Call file(op=\"read\", path=\"\(targetFile)\", start_line=...) to check exact lines, then retry."
                return ("PATCH FAILED: \(hint)", false)
            }
            unlockPinnedCacheForExternalUI()
            let (report, ok, snap) = await HTMLSmokeTester.test(html: patchedHTML, captureSnapshot: isVisionInstalled)
            if let snap { Qwen4AgentToolExecutor.appendCapturedToolImage(snap) }
            if report.hasPrefix("PASS:") {
                return ("PATCHED & " + report, ok)
            }
            return ("PATCHED (still failing) — " + report, ok)
        }

        // Ensure latest chat HTML is persisted to Documents/agent/latest.html before running test
        if relativePath == nil, let chatHTML = latestGeneratedHTML() {
            _ = Qwen4AgentToolExecutor.saveHTMLFile(chatHTML, relativePath: "latest.html")
        }
        guard let html = latestGeneratedHTML(relativePath: relativePath) else {
            return ("No HTML file found at Documents/agent/\(targetFile). Generate an HTML block first.", false)
        }
        unlockPinnedCacheForExternalUI()
        let (report, ok, snap) = await HTMLSmokeTester.test(html: html, captureSnapshot: isVisionInstalled)
        if let snap { Qwen4AgentToolExecutor.appendCapturedToolImage(snap) }
        return (report, ok)
    }

    /// Applies an in-place snippet patch to Documents/agent/<relativePath> and mirrors into chat.
    private func applyInPlaceHTMLPatch(relativePath: String, find: String, replace: String) -> String? {
        let existing: String? = {
            if relativePath != "latest.html" {
                return Qwen4AgentToolExecutor.readSavedFile(relativePath: relativePath)
            }
            return latestGeneratedHTML()
        }()
        guard let oldHTML = existing,
              let newHTML = Qwen4AgentToolExecutor.patchSnippet(in: oldHTML, find: find, replace: replace) else {
            return nil
        }
        _ = Qwen4AgentToolExecutor.saveHTMLFile(newHTML, relativePath: relativePath)
        if relativePath != "latest.html" {
            _ = Qwen4AgentToolExecutor.saveHTMLFile(newHTML, relativePath: "latest.html")
        }
        syncSavedHTMLIntoChat(newHTML: newHTML)
        return newHTML
    }

    /// Replaces the contents of the last fenced HTML block inside a Markdown string.
    private nonisolated static func replaceLastHTMLBlock(in text: String, with newHTML: String) -> String? {
        let lines = text.components(separatedBy: "\n")
        var inFence = false
        var fenceLang = ""
        var startLine = -1
        var lastRange: (start: Int, end: Int)? = nil
        for (i, line) in lines.enumerated() {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") {
                if !inFence {
                    inFence = true
                    fenceLang = String(trimmed.dropFirst(3)).trimmingCharacters(in: .whitespaces).lowercased()
                    startLine = i
                } else {
                    let body = lines[(startLine + 1)..<i].joined(separator: "\n")
                    let lc = body.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                    if fenceLang == "html" || fenceLang == "htm" || lc.hasPrefix("<!doctype html") || lc.hasPrefix("<html") {
                        lastRange = (startLine, i)
                    }
                    inFence = false
                    fenceLang = ""
                }
            }
        }
        guard let r = lastRange else { return nil }
        var out: [String] = []
        out.append(contentsOf: lines[0...r.start])
        out.append(contentsOf: newHTML.components(separatedBy: "\n"))
        out.append(contentsOf: lines[r.end...])
        return out.joined(separator: "\n")
    }

    /// Collapses trailing consecutive duplicate blocks (e.g. `A + A + A` -> `A`) when decode loop guard triggers.
    nonisolated static func collapseRepeatedTail(_ text: String) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count >= 40 else { return text }
        let chars = Array(trimmed)
        let n = chars.count
        // Look for the shortest unit of length 16...(n/2) that repeats >= 2 times at the end (allowing minor trailing partial cut)
        let maxPeriod = min(600, n / 2)
        if maxPeriod >= 16 {
            for p in 16...maxPeriod {
                // Check if last 2*p chars are identical
                let aStart = n - 2 * p
                let bStart = n - p
                var match = true
                for i in 0..<p {
                    if chars[aStart + i] != chars[bStart + i] {
                        match = false
                        break
                    }
                }
                if match {
                    // Walk backwards while the exact same period repeats
                    var keepEnd = bStart
                    while keepEnd >= p {
                        var prevMatch = true
                        for i in 0..<p {
                            if chars[keepEnd - p + i] != chars[bStart + i] {
                                prevMatch = false
                                break
                            }
                        }
                        if prevMatch {
                            keepEnd -= p
                        } else {
                            break
                        }
                    }
                    // Keep 1 copy of the repeated period (up to keepEnd + p)
                    let finalLen = min(n, keepEnd + p)
                    return String(chars[0..<finalLen]).trimmingCharacters(in: .whitespacesAndNewlines)
                }
            }
        }
        // Fallback: collapse identical consecutive paragraphs separated by blank lines
        let paras = trimmed.components(separatedBy: "\n\n")
        if paras.count >= 3 {
            var dedup: [String] = []
            for p in paras {
                let norm = p.trimmingCharacters(in: .whitespacesAndNewlines)
                if norm.isEmpty { continue }
                if let last = dedup.last, last == norm { continue }
                dedup.append(norm)
            }
            if dedup.count < paras.count {
                return dedup.joined(separator: "\n\n")
            }
        }
        return text
    }

    nonisolated static func extractLastHTMLBlock(from text: String, expectsThinking: Bool = false) -> String? {
        let scanText: String
        if let endThink = text.range(of: "</think>") {
            scanText = String(text[endThink.upperBound...])
        } else if expectsThinking || text.hasPrefix("<think>") {
            return nil
        } else {
            scanText = text
        }
        let lines = scanText.components(separatedBy: "\n")
        var inFence = false
        var fenceLang = ""
        var buf: [String] = []
        var latestHTML: String? = nil
        // Markdown fence scan. A closing fence is bare; a fence with an info string always opens a block, so a
        // scan that starts inside a block (e.g. text resumed after a capped <think>) re-syncs at the next tagged
        // fence instead of reading every later block inverted. A single trailing marker after text on the same
        // line ("...finalize.```html") also opens a block.
        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            var fenceInfo: String? = nil
            if trimmed.hasPrefix("```") {
                fenceInfo = String(trimmed.dropFirst(3)).trimmingCharacters(in: .whitespaces).lowercased()
            } else if !inFence, let r = trimmed.range(of: "```", options: .backwards),
                      trimmed.components(separatedBy: "```").count == 2 {
                let info = String(trimmed[r.upperBound...])
                if info.allSatisfy({ $0.isLetter || $0.isNumber || "+-#._".contains($0) }) {
                    fenceInfo = info.lowercased()
                }
            }
            if let info = fenceInfo {
                if !inFence || !info.isEmpty {
                    inFence = true
                    fenceLang = info
                    buf = []
                } else {
                    let code = buf.joined(separator: "\n")
                    let lc = code.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                    let looksLikeFullDoc = lc.contains("<!doctype html") || lc.contains("<html")
                        || (lc.contains("<body") && lc.contains("</body>"))
                        || (lc.contains("<script") && lc.contains("<style"))
                    if (looksLikeFullDoc && code.count >= 200)
                        || ((fenceLang == "html" || fenceLang == "htm") && looksLikeFullDoc) {
                        latestHTML = code
                    }
                    inFence = false
                    fenceLang = ""
                    buf = []
                }
            } else if inFence {
                buf.append(line)
            }
        }
        return latestHTML
    }

    func trimColdCacheForBackground() {
        guard let sess = session else { return }
        let isGen = isGenerating
        let box = WeakVMBox(self)
        Task.detached(priority: .userInitiated) {
            await sess.unlockSlab()
            guard !isGen else { return }
            let rec = await sess.trimColdSlru(targetAvailMB: 2600.0, minKeepFrac: 0.45, pressureLevel: 0)
            if rec > 0 {
                await MainActor.run {
                    box.vm?.ramGB = hybridPhysFootprintMBPublic() / 1000.0
                }
            }
        }
    }

    func savePersistedChat() {
        refreshSavedHTMLState()
        let snapshot = Array(messages.suffix(40)).map { PersistedChatMessage(from: $0) }
        guard !snapshot.isEmpty else {
            try? FileManager.default.removeItem(at: Self.chatPersistURL)
            return
        }
        if let data = try? JSONEncoder().encode(snapshot) {
            try? data.write(to: Self.chatPersistURL, options: .atomic)
        }
    }

    private func loadPersistedChat() {
        defer { refreshSavedHTMLState() }
        let data = (try? Data(contentsOf: Self.chatPersistURL))
            ?? (try? Data(contentsOf: Self.legacyChatPersistURL))
        guard let data,
              let restored = try? JSONDecoder().decode([PersistedChatMessage].self, from: data),
              !restored.isEmpty else { return }
        messages = restored.map { $0.toChatMessage() }
        needsRestoredContextCarry = true
    }

    static let baseEngineRamGB: Double = 0.74 // Verified 6L t6 INT8 GDN + 40L ANE ShExp + 128 MTP + lazy QSA KV/FP16 GDN (5.75 GB -> 4800 MiB SLRU, avail ~1.04 GB!)

    var devicePhysicalRamGB: Double {
        Double(ProcessInfo.processInfo.physicalMemory) / 1e9
    }

    /// Live per-process Jetsam ceiling (GB): ~6.44 GB standard, ~8.59 GB (8.00 GiB) when iOS Game Mode is active.
    var processMemoryCeilingGB: Double {
        let fp = hybridPhysFootprintMBPublic()
        let av = hybridAvailMemMBPublic()
        return (fp > 0 && av > 0) ? (fp + av) / 1000.0 : 0.0
    }

    var isGameModeExpandedMemory: Bool {
        processMemoryCeilingGB >= 7.5
    }

    var activeHardwareProfile: HardwareProfile {
        HardwareProfile.current(processMemoryCeilingGB: processMemoryCeilingGB)
    }

    var minSelectableTotalRamGB: Double {
        activeHardwareProfile.ramBudget.minGB
    }

    var maxSelectableTotalRamGB: Double {
        activeHardwareProfile.ramBudget.maxGB
    }

    static func moeCacheMiB(forTotalRamGB totalGB: Double, maxCtx: Int) -> Int {
        // On 20 GB+ Macs, >=12.0 GB target selects full 256/256 zero-copy mmap MoE (0 MB dirty anonymous expert RAM)
        // regardless of 16K/32K/64K/96K/128K context window so increasing context never silently disables mmap MoE.
        if HardwareProfile.current().ramBudget.usesZeroCopyMmapMoe && totalGB >= 12.0 {
            return 10240
        }
        // Dynamic KV <-> SLRU sharing: QSA KV is lazy demand-paged mmap (0 MB wired for untouched tail).
        // Start with full SLRU capacity for pos <= 16K and dynamically yield cold SLRU tail slots via
        // q4h_m4_sync_kv_slru_budget() only as context actually grows past 16K (22 MiB per 1K tokens).
        _ = maxCtx
        let baseCacheGB = max(1.25, totalGB - Self.baseEngineRamGB)
        let rawMiB = Int(baseCacheGB * (1000.0 / 1.048576))
        let mib = Int((Double(rawMiB) / 64.0).rounded() * 64.0)
        #if os(macOS)
        return max(1280, min(10240, mib))
        #else
        // Stay safely under iOS/iPadOS Metal single-buffer maxBufferLength (8 GiB = 8192 MiB).
        return max(1280, min(8000, mib))
        #endif
    }

    var computedMoeCacheMiB: Int {
        Self.moeCacheMiB(forTotalRamGB: targetTotalRamGB, maxCtx: maxContextTokens)
    }

    var decodeSharedLabel: String {
        if isLoaded {
            if aneShExpAdaptive { return "Adaptive (GPU→ANE 40L)" }
            return aneShExpActive ? "ANE 40L" : "GPU"
        }
        return decodeSharedMode.shortLabel
    }

    var estimatedExpertsPerLayer: Int {
        // ~37.55 MiB per slot across all 40 trunk layers (exact-slab average 961 KiB/expert)
        return max(32, min(256, Int(Double(computedMoeCacheMiB) / 37.55)))
    }

    var maxContextLabel: String {
        maxContextTokens >= 1024 ? "\(maxContextTokens / 1024)K" : "\(maxContextTokens)"
    }

    /// Resolves `maxOutputTokens` (`0` = Auto based on Context Window & Thinking Level).
    nonisolated static func resolvedMaxOutputTokens(
        setting: Int,
        maxCtx: Int,
        thinking: Qwen4ThinkingLevel
    ) -> Int {
        if setting > 0 {
            return max(128, min(maxCtx, setting))
        }
        let base: Int
        switch maxCtx {
        case ..<12288: // 5K-8K
            switch thinking {
            case .off:   base = 3072
            case .low:   base = 4096
            case .high:  base = 5120
            case .xhigh: base = 6144
            }
        case ..<24576: // 16K
            switch thinking {
            case .off:   base = 4096
            case .low:   base = 6144
            case .high:  base = 8192
            case .xhigh: base = 10240
            }
        case ..<40960: // 32K
            switch thinking {
            case .off:   base = 8192
            case .low:   base = 10240
            case .high:  base = 12288
            case .xhigh: base = 16384
            }
        default: // 48K-64K
            switch thinking {
            case .off:   base = 8192
            case .low:   base = 12288
            case .high:  base = 16384
            case .xhigh: base = 16384
            }
        }
        return min(maxCtx, base)
    }

    var effectiveMaxOutputTokens: Int {
        Self.resolvedMaxOutputTokens(setting: maxOutputTokens, maxCtx: maxContextTokens, thinking: thinkingLevel)
    }

    func applyEngineSettings(
        ramGB newTargetGB: Double,
        maxCtx newMaxCtx: Int,
        maxOut newMaxOut: Int,
        thinking newThinking: Qwen4ThinkingLevel,
        longPrefill newPrefill: HybridLongPrefill,
        kvCacheFormat newKvFormat: HybridKVCacheFormat? = nil,
        decodeSharedMode newDecodeSharedMode: HybridDecodeSharedMode,
        pinExpertCache newPinExpertCache: Bool,
        preemptPrefetchMode newPreemptPrefetchMode: Int? = nil,
        naxInt8Prefill newNaxInt8Prefill: Bool? = nil,
        reloadIfNeeded: Bool
    ) {
        let clampedRam = max(minSelectableTotalRamGB, min(maxSelectableTotalRamGB, (newTargetGB * 4.0).rounded() / 4.0))
        let effKvFmt = newKvFormat ?? kvCacheFormat
        var allowedCtx = Self.selectableContextOptions(for: effKvFmt)
        allowedCtx.append(5120)
        let validCtx: Int
        if allowedCtx.contains(newMaxCtx) {
            validCtx = newMaxCtx
        } else if let maxAllowed = allowedCtx.max(), newMaxCtx > maxAllowed {
            validCtx = maxAllowed
        } else {
            validCtx = 16384
        }
        let clampedOut = (newMaxOut == 0) ? 0 : max(128, min(validCtx, newMaxOut))
        let clampedPrefetch = max(0, min(3, newPreemptPrefetchMode ?? preemptPrefetchMode))
        let effInt8Prefill = newNaxInt8Prefill ?? naxInt8Prefill

        let needsEngineReload = (abs(clampedRam - targetTotalRamGB) > 0.01) || (validCtx != maxContextTokens)
            || (validCtx > 16384 && newPrefill != longPrefill)
            || effKvFmt != kvCacheFormat
            || newDecodeSharedMode != decodeSharedMode
            || effInt8Prefill != naxInt8Prefill
        let thinkingChanged = (newThinking != thinkingLevel)
        let pinChanged = (newPinExpertCache != pinExpertCache)
        let prefetchChanged = (clampedPrefetch != preemptPrefetchMode)

        targetTotalRamGB = clampedRam
        maxContextTokens = validCtx
        maxOutputTokens = clampedOut
        thinkingLevel = newThinking
        longPrefill = newPrefill
        kvCacheFormat = effKvFmt
        decodeSharedMode = newDecodeSharedMode
        pinExpertCache = newPinExpertCache
        preemptPrefetchMode = clampedPrefetch
        naxInt8Prefill = effInt8Prefill

        UserDefaults.standard.set(clampedRam, forKey: "q4_ane_target_total_ram_gb")
        UserDefaults.standard.set(validCtx, forKey: "q4_ane_max_ctx")
        UserDefaults.standard.set(clampedOut, forKey: "q4_ane_max_out_tokens")
        UserDefaults.standard.set(newThinking.rawValue, forKey: "q4_ane_thinking_level")
        UserDefaults.standard.set(newPrefill.rawValue, forKey: "q4_ane_long_prefill")
        UserDefaults.standard.set(effKvFmt.rawValue, forKey: "q4_kv_cache_format")
        UserDefaults.standard.set(newDecodeSharedMode.rawValue, forKey: "q4_decode_shared_mode_v1")
        UserDefaults.standard.set(newDecodeSharedMode == .gpu, forKey: "q4_gpu_decode_shared_v4")
        UserDefaults.standard.set(newPinExpertCache, forKey: "q4_pin_expert_cache_v2")
        UserDefaults.standard.set(clampedPrefetch, forKey: "q4_preempt_prefetch_mode_v2")
        UserDefaults.standard.set(effInt8Prefill, forKey: "q4_nax_i8_prefill_v1")

        if needsEngineReload && reloadIfNeeded {
            unloadEngine()
            boot()
        } else {
            if pinChanged, let sess = session {
                Task.detached(priority: .userInitiated) {
                    await sess.setPinExpertCache(newPinExpertCache)
                }
            }
            if prefetchChanged, let sess = session {
                Task.detached(priority: .userInitiated) {
                    await sess.setPreemptPrefetchMode(clampedPrefetch)
                }
            }
            if thinkingChanged && !messages.isEmpty {
                // System prompt bakes `Reasoning effort is set to <level>.` at token 0
                resetChat()
            }
        }
    }

    func applyTotalRamBudget(_ newTargetGB: Double, reloadNow: Bool) {
        applyEngineSettings(
            ramGB: newTargetGB,
            maxCtx: maxContextTokens,
            maxOut: maxOutputTokens,
            thinking: thinkingLevel,
            longPrefill: longPrefill,
            decodeSharedMode: decodeSharedMode,
            pinExpertCache: pinExpertCache,
            reloadIfNeeded: reloadNow
        )
    }

    func boot() {
        if monitorTask == nil {
            self.thermal = hybridThermalStrPublic()
            self.ramGB = hybridPhysFootprintMBPublic() / 1000.0
            monitorTask = Task { @MainActor [weak self] in
                while !Task.isCancelled {
                    guard let self else { break }
                    self.thermal = hybridThermalStrPublic()
                    self.ramGB = hybridPhysFootprintMBPublic() / 1000.0
                    try? await Task.sleep(nanoseconds: 1_500_000_000) // 1.5s live idle refresh
                }
            }
        }
        guard session == nil, !isLoading else { return }
        guard ModelWeightsManager.isSupportedIphoneChip else {
            let hw = HardwareProfile.current()
            statusText = "\(hw.unsupportedChipTitle) — detected \(hw.archRaw)"
            return
        }
        guard ModelWeightsManager.isSupportedIOSVersion else {
            statusText = "iOS \(ModelWeightsManager.minimumSupportedIOSLabel) or later required — detected iOS \(ModelWeightsManager.detectedIOSVersion)"
            return
        }
        if !ModelWeightsManager.isIOS27_2OrLater && !ModelWeightsManager.findIncompatible27_2Bundles().isEmpty {
            statusText = "Incompatible iOS 27.2 ANE bundles detected on iOS \(ModelWeightsManager.detectedIOSVersion) — clearing caches and prompting '27.0' branch download..."
            showWeightsSheet = true
            return
        }
        if ModelWeightsManager.hasMacWeightsFolderPermissionError {
            let path = ModelWeightsManager.documentsDir.path
            statusText = "Folder access needed — click Grant Access to select \(path) once."
            folderAccessError = "macOS Sandbox cannot read \(path) until you select it once."
            return
        }
        if !ModelWeightsManager.hasAllRequiredWeights() {
            statusText = "Weights not installed — tap Download to fetch Qwen4-35B-A3B from Hugging Face"
            showWeightsSheet = true
            return
        }
        isLoading = true
        isPreparingAneCache = false
        loadProgress = nil
        loadStageDetail = ""
        loadElapsedSec = 0
        loadPollTask?.cancel()
        let prevBootTask = bootTask
        prevBootTask?.cancel()
        bootGeneration &+= 1
        let myGen = bootGeneration
        coreAiCacheError = nil
        folderAccessError = nil
        coreAiRecompileNotice = nil
        PlatformApp.setIdleTimerDisabled(true)
        aneBundlesLoaded = 0
        let cacheMiB = computedMoeCacheMiB
        let ctxToks = maxContextTokens
        let prefill = longPrefill
        let kvFmt = kvCacheFormat
        let sharedMode = decodeSharedMode
        let gpuShared = (sharedMode == .gpu)
        let pinCache = pinExpertCache
        let prefetchMode = preemptPrefetchMode
        let int8Prefill = naxInt8Prefill
        let freeGBStr = CoreAIDebugLog.freeDiskGB().map { String(format: "%.1fGB", $0) } ?? "unknown"
        CoreAIDebugLog.log("AppLifecycle", "boot START gen=\(myGen) ctx=\(ctxToks) cacheMiB=\(cacheMiB) kv=\(kvFmt.rawValue) i8pf=\(int8Prefill) freeDisk=\(freeGBStr) log=\(CoreAIDebugLog.logURL.path)")
        statusText = String(format: "Loading Qwen4-35B-A3B Engine (%.2f GB · %dK ctx)...", targetTotalRamGB, ctxToks / 1024)
        let loadStart = CFAbsoluteTimeGetCurrent()
        let box = WeakVMBox(self)
        loadPollTask = Task { @MainActor [weak self] in
            var preloadStart: CFAbsoluteTime? = nil
            while !Task.isCancelled {
                guard let self, self.isLoading, self.bootGeneration == myGen else { break }
                let elapsed = CFAbsoluteTimeGetCurrent() - loadStart
                self.loadElapsedSec = Int(elapsed)
                self.ramGB = hybridPhysFootprintMBPublic() / 1000.0
                var doneL: Int32 = 0
                var totalL: Int32 = 0
                var bytesLoaded: Double = 0
                var bytesTotal: Double = 0
                q4h_get_preload_progress(&doneL, &totalL, &bytesLoaded, &bytesTotal)
                if !self.isPreparingAneCache && totalL > 0 && bytesTotal > 0 {
                    if preloadStart == nil { preloadStart = CFAbsoluteTimeGetCurrent() }
                    let pElapsed = max(0.1, CFAbsoluteTimeGetCurrent() - (preloadStart ?? loadStart))
                    if doneL < totalL {
                        let frac = max(0.0, min(0.99, bytesLoaded / bytesTotal))
                        self.loadProgress = frac
                        let gbDone = bytesLoaded / (1024.0 * 1024.0 * 1024.0)
                        let gbTot = bytesTotal / (1024.0 * 1024.0 * 1024.0)
                        let mbps = (bytesLoaded / (1024.0 * 1024.0)) / pElapsed
                        let etaSec = mbps > 1.0 ? Int(max(0.0, ((bytesTotal - bytesLoaded) / (1024.0 * 1024.0)) / mbps)) : 0
                        #if os(macOS)
                        let stagePrefix = "Warming OS page cache"
                        #else
                        let stagePrefix = "Preloading experts"
                        #endif
                        self.loadStageDetail = etaSec > 0
                            ? String(format: "%@: %d/%d layers (%.2f / %.2f GB) · %.0f MB/s · ~%ds left", stagePrefix, doneL, totalL, gbDone, gbTot, mbps, etaSec)
                            : String(format: "%@: %d/%d layers (%.2f / %.2f GB) · %.0f MB/s", stagePrefix, doneL, totalL, gbDone, gbTot, mbps)
                    } else {
                        self.loadProgress = nil
                        let gbTot = bytesTotal / (1024.0 * 1024.0 * 1024.0)
                        #if os(macOS)
                        self.loadStageDetail = String(format: "Model weights cached in OS RAM (%.2f GB) · Loading CoreAI ANE...", gbTot)
                        #else
                        self.loadStageDetail = String(format: "Experts resident in RAM (%.2f GB) · Initializing Metal 4 NAX & CoreAI ANE...", gbTot)
                        #endif
                    }
                }
                try? await Task.sleep(nanoseconds: 250_000_000)
            }
        }
        bootTask = Task.detached(priority: .userInitiated) {
            // Wait for any previously cancelled bootTask to finish tearing down before clearing the cancel flag,
            // preventing two Qwen4HybridSession initializations from racing on folder change or settings reload.
            if let prevBootTask {
                await prevBootTask.value
            }
            if Task.isCancelled { return }
            q4h_set_init_cancel(false)
            do {
                let sess = try await Qwen4HybridSession(
                    moeCacheMiB: cacheMiB,
                    maxCtx: ctxToks,
                    longPrefill: prefill,
                    kvCacheFormat: kvFmt,
                    gpuDecodeShared: gpuShared,
                    decodeSharedMode: sharedMode,
                    pinExpertCache: pinCache,
                    preemptPrefetchMode: prefetchMode,
                    naxInt8Prefill: int8Prefill,
                    onProgress: { progress in
                        Task { @MainActor in
                            guard let vm = box.vm, vm.isLoading, vm.bootGeneration == myGen else { return }
                            vm.statusText = progress
                            vm.ramGB = hybridPhysFootprintMBPublic() / 1000.0
                            vm.thermal = hybridThermalStrPublic()
                        }
                    },
                    onCacheRecompileNotice: { notice in
                        Task { @MainActor in
                            guard let vm = box.vm, vm.bootGeneration == myGen else { return }
                            vm.coreAiRecompileNotice = notice
                        }
                    },
                    onCacheStageProgress: { done, total, detail in
                        Task { @MainActor in
                            guard let vm = box.vm, vm.isLoading, vm.bootGeneration == myGen else { return }
                            if total > 0 {
                                vm.isPreparingAneCache = true
                                vm.loadProgress = Double(done) / Double(total)
                                vm.loadStageDetail = detail
                                vm.cacheEntryCount = max(vm.cacheEntryCount, done)
                            } else {
                                vm.isPreparingAneCache = false
                                vm.loadProgress = nil
                                vm.loadStageDetail = ""
                            }
                            vm.ramGB = hybridPhysFootprintMBPublic() / 1000.0
                            vm.thermal = hybridThermalStrPublic()
                        }
                    }
                )
                if Task.isCancelled { return }
                let tel = await sess.getAneTelemetry()
                let memInfo = await sess.getModelMemInfo()
                let slruInfo = await sess.getSlruFillInfo()
                let cacheInfo = await CoreAICacheLedger.shared.currentStatus()
                await MainActor.run {
                    guard let vm = box.vm, vm.isLoading, vm.bootGeneration == myGen else { return }
                    vm.session = sess
                    vm.isLoaded = true
                    vm.isLoading = false
                    vm.coreAiRecompileNotice = nil
                    vm.loadPollTask?.cancel()
                    vm.loadPollTask = nil
                    vm.bootTask = nil
                    vm.isPreparingAneCache = false
                    vm.loadProgress = nil
                    vm.loadStageDetail = ""
                    vm.aneBundlesLoaded = tel.bundles
                    vm.aneGdnLayers = tel.gdnLayers
                    vm.aneShExpActive = tel.shExpActive
                    vm.aneShExpAdaptive = tel.shExpAdaptive
                    vm.aneArch = tel.arch
                    vm.aneCalls = tel.sessionCalls
                    vm.loadedExpertsMiB = memInfo.expertsMiB
                    vm.loadedDenseMiB = memInfo.denseMiB
                    vm.loadedAllResident = memInfo.allResident
                    vm.loadedMmapDirect = memInfo.mmapDirect
                    vm.loadedSlruTotalSlots = slruInfo.total
                    vm.cacheSchemaVersion = cacheInfo.schema
                    vm.cacheOsVersion = cacheInfo.osVersion
                    vm.cacheEntryCount = cacheInfo.entryCount
                    let gpuTag = HardwareProfile.current().gpuEngineLabel
                    let engineDesc: String
                    if tel.gdnLayers == 0 && !tel.shExpActive {
                        engineDesc = "\(gpuTag) 40/40L (Chained)"
                    } else if tel.gdnLayers == 0 && tel.shExpActive {
                        engineDesc = tel.shExpAdaptive
                            ? "ANE \(tel.arch) Adaptive ShExp + \(gpuTag)"
                            : "ANE \(tel.arch) 40L ShExp + \(gpuTag)"
                    } else if tel.shExpActive {
                        engineDesc = tel.shExpAdaptive
                            ? "ANE \(tel.arch) \(tel.gdnLayers)L GDN + Adaptive ShExp"
                            : "ANE \(tel.arch) \(tel.gdnLayers)L GDN+40L ShExp"
                    } else {
                        engineDesc = "ANE \(tel.arch) \(tel.gdnLayers)/40L + GPU ShExp"
                    }
                    let lpmSuffix = ProcessInfo.processInfo.isLowPowerModeEnabled ? " · LPM" : ""
                    vm.statusText = String(format: "Ready · %@ · %dK ctx · MTP5%@", engineDesc, tel.ctxLimit / 1024, lpmSuffix)
                    vm.ramGB = hybridPhysFootprintMBPublic() / 1000.0
                    vm.thermal = hybridThermalStrPublic()
                    AgentTaskScheduler.shared.checkDueTasks()
                }
            } catch is CancellationError {
                await MainActor.run {
                    guard let vm = box.vm, vm.bootGeneration == myGen else { return }
                    vm.isLoading = false
                    vm.coreAiRecompileNotice = nil
                    vm.loadPollTask?.cancel()
                    vm.loadPollTask = nil
                    vm.bootTask = nil
                    vm.isPreparingAneCache = false
                    vm.loadProgress = nil
                    vm.loadStageDetail = ""
                    vm.statusText = "Loading cancelled — tap Load Engine to start."
                }
            } catch {
                await MainActor.run {
                    guard let vm = box.vm, vm.bootGeneration == myGen else { return }
                    if Task.isCancelled { return }
                    vm.isLoading = false
                    vm.loadPollTask?.cancel()
                    vm.loadPollTask = nil
                    vm.bootTask = nil
                    vm.isPreparingAneCache = false
                    vm.loadProgress = nil
                    vm.loadStageDetail = ""
                    vm.aneBundlesLoaded = 0
                    let desc = error.localizedDescription
                    let lower = desc.lowercased()
                    if ModelWeightsManager.hasMacWeightsFolderPermissionError
                        || lower.contains("operation not permitted")
                        || lower.contains("permission")
                    {
                        let path = ModelWeightsManager.documentsDir.path
                        vm.statusText = "Folder access needed — select \(path) once to grant macOS sandbox permission."
                        vm.folderAccessError = "macOS Sandbox cannot read \(path): \(desc)"
                    } else {
                        vm.statusText = "Load failed: \(desc)"
                        vm.coreAiCacheError = desc
                    }
                }
            }
        }
    }

    func cancelLoading() {
        guard isLoading else { return }
        bootGeneration &+= 1
        q4h_set_init_cancel(true)
        bootTask?.cancel()
        loadPollTask?.cancel()
        loadPollTask = nil
        isLoading = false
        isPreparingAneCache = false
        coreAiRecompileNotice = nil
        isPreparingAneCache = false
        loadProgress = nil
        loadStageDetail = ""
        statusText = "Loading cancelled — tap Load Engine to start."
    }

    func rebuildAneCacheAndReboot() {
        guard !isGenerating && !isRebuildingCache else { return }
        if ModelWeightsManager.hasMacWeightsFolderPermissionError {
            let path = ModelWeightsManager.documentsDir.path
            statusText = "Folder access needed — click Grant Access to select \(path) once."
            folderAccessError = "macOS Sandbox cannot read \(path) until you select it once."
            return
        }
        isRebuildingCache = true
        rebuildCacheStep = 0
        rebuildCacheTotal = 0
        rebuildCacheDetail = "Purging old CoreAI & Metal caches..."
        coreAiCacheError = nil
        folderAccessError = nil
        coreAiRecompileNotice = nil
        unloadEngine()
        PlatformApp.setIdleTimerDisabled(true)
        statusText = "Clearing CoreAI ANE cache & rebuilding..."
        let box = WeakVMBox(self)
        Task.detached(priority: .userInitiated) {
            let msg = await CoreAICacheLedger.shared.purgeAllLoggedAndDefault()
            print("[UI_CACHE_REBUILD] \(msg)")
            do {
                let count = try await Qwen4HybridSession.precompileAllCoreAIBundles(onProgress: { done, total, detail in
                    Task { @MainActor in
                        guard let vm = box.vm else { return }
                        vm.rebuildCacheStep = done
                        vm.rebuildCacheTotal = total
                        vm.rebuildCacheDetail = detail
                        vm.cacheEntryCount = done
                        vm.statusText = detail
                    }
                })
                let cacheInfo = await CoreAICacheLedger.shared.currentStatus()
                await MainActor.run {
                    guard let vm = box.vm else { return }
                    vm.rebuildCacheStep = count
                    vm.rebuildCacheTotal = max(1, count)
                    vm.rebuildCacheDetail = "Loading engine (\(count) ANE bundles cached)..."
                    vm.cacheSchemaVersion = cacheInfo.schema
                    vm.cacheOsVersion = cacheInfo.osVersion
                    vm.cacheEntryCount = cacheInfo.entryCount
                    vm.boot()
                }
                // Wait until boot() actually completes (isLoaded or error) before unlocking UI.
                while true {
                    try? await Task.sleep(nanoseconds: 150_000_000)
                    let done = await MainActor.run { () -> Bool in
                        guard let vm = box.vm else { return true }
                        return !vm.isLoading
                    }
                    if done { break }
                }
                await MainActor.run {
                    guard let vm = box.vm else { return }
                    vm.rebuildCacheDetail = vm.isLoaded
                        ? "Rebuild complete — all \(count) CoreAI ANE bundles cached."
                        : (vm.coreAiCacheError ?? "Engine reload finished.")
                    vm.isRebuildingCache = false
                }
            } catch {
                await MainActor.run {
                    guard let vm = box.vm else { return }
                    vm.coreAiCacheError = error.localizedDescription
                    vm.rebuildCacheDetail = "Rebuild failed: \(error.localizedDescription)"
                    vm.statusText = "CoreAI cache rebuild failed: \(error.localizedDescription)"
                    vm.isRebuildingCache = false
                }
            }
        }
    }

    func toggleAgentMode() {
        guard !isGenerating else { return }
        agentModeEnabled.toggle()
        UserDefaults.standard.set(agentModeEnabled, forKey: "q4_ane_agent_mode")
        if !messages.isEmpty {
            resetChat()
        }
    }

    func setAgentAllowWeb(_ allow: Bool) {
        guard allow != agentAllowWeb else { return }
        agentAllowWeb = allow
        UserDefaults.standard.set(allow, forKey: "q4_ane_agent_allow_web")
        if agentModeEnabled && !messages.isEmpty {
            resetChat()
        }
    }

    func setAgentCodingTools(_ enabled: Bool) {
        guard enabled != agentCodingTools else { return }
        agentCodingTools = enabled
        UserDefaults.standard.set(enabled, forKey: "q4_ane_agent_coding_tools")
        if agentModeEnabled && !messages.isEmpty {
            resetChat()
        }
    }

    func resolveToolApproval(_ approved: Bool) {
        pendingToolApprovalId = nil
        if let cont = pendingToolApprovalCont {
            pendingToolApprovalCont = nil
            cont.resume(returning: approved)
        }
    }

    private func requestToolApproval(eventId: UUID) async -> Bool {
        if activeReply?.stopped ?? false { return false }
        return await withCheckedContinuation { cont in
            self.pendingToolApprovalId = eventId
            self.pendingToolApprovalCont = cont
        }
    }

    private func publish(_ sample: ChatReplyBuffer.Metrics?) {
        guard let sample else { return }
        if sample.tps > 0 { decodeTps = sample.tps }
        if sample.hitPct > 0 { slruHitPct = sample.hitPct }
        if sample.tokensPerCycle > 0 { mtpTokPerCyc = sample.tokensPerCycle }
        aneCalls = sample.calls
        if let sess = session {
            aneShExpActive = sess.liveShExpStateLock.withLock { $0.active }
            let livePos = sess.liveCtxPosLock.withLock { $0 }
            if livePos > 0 { currentCtxPos = livePos }
        }
        if sample.aneMs > 0 { aneMsPerCyc = sample.aneMs }
    }

    // Silky-smooth 60 Hz adaptive jitter-buffer character pacer (`StreamTextPacer`).
    // Mutates ONLY `@Observable message.text` when chars are ready (isolating redraws to the single active bubble)
    // and refreshes global HUD metrics at most 4x/sec (zero GPU/ANE stalls!).
    private func startStreaming(_ reply: ChatReplyBuffer, into message: ChatMessage) {
        trickleTask?.cancel()
        trickleTask = Task { @MainActor [weak self] in
            var lastTick = CFAbsoluteTimeGetCurrent()
            var lastMetrics = 0.0
            var pacer = StreamTextPacer()
            while !Task.isCancelled {
                guard let self, self.activeReply === reply else { return }
                let now = CFAbsoluteTimeGetCurrent()
                let dt = now - lastTick
                lastTick = now
                let update = reply.take(publishMetrics: now - lastMetrics >= 0.25)
                if let sample = update.metrics {
                    self.publish(sample)
                    lastMetrics = now
                }
                if !update.text.isEmpty {
                    pacer.noteBurst(charCount: update.text.count, at: now)
                    self.pendingStreamText.append(update.text)
                }
                let available = self.pendingStreamText.count
                if available > 0 {
                    let take = pacer.nextTakeCount(available: available, dt: dt)
                    if take > 0 {
                        message.text.append(contentsOf: self.pendingStreamText.prefix(take))
                        self.pendingStreamText.removeFirst(take)
                    }
                } else {
                    _ = pacer.nextTakeCount(available: 0, dt: dt)
                }
                try? await Task.sleep(nanoseconds: 16_666_667) // ~60 Hz fluid ProMotion reveal
            }
        }
    }

    func setAutoCompact(_ enabled: Bool) {
        autoCompactEnabled = enabled
        UserDefaults.standard.set(enabled, forKey: "q4_ane_auto_compact")
    }

    func setAgentFilesInFilesApp(_ enabled: Bool) {
        agentFilesInFilesApp = enabled
        Qwen4AgentToolExecutor.exposeInFilesApp = enabled
        savePersistedChat()
    }

    private nonisolated static func stripThinkAndTools(_ raw: String) -> String {
        var s = Qwen4ToolCallParser.stripToolCalls(from: raw)
        if let endRange = s.range(of: "</think>") {
            s = String(s[endRange.upperBound...])
        } else if s.hasPrefix("<think>") {
            s = ""
        }
        return s.replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Sub-millisecond extractive conversation digest (~350-450 tokens max) for instant auto-compact
    /// without waiting 10-15s for an LLM summarization pass.
    private nonisolated static func buildFastCompactDigest(from prior: [(isUser: Bool, text: String)]) -> String {
        let cleaned: [(isUser: Bool, text: String)] = prior.compactMap { item in
            let t = item.isUser ? item.text.trimmingCharacters(in: .whitespacesAndNewlines) : stripThinkAndTools(item.text)
            return t.isEmpty ? nil : (item.isUser, t)
        }
        guard !cleaned.isEmpty else { return "" }
        let recentCut = max(0, cleaned.count - 4) // Keep last 2 exchanges (4 msgs) richer; older msgs 1-line
        var lines: [String] = []
        var totalChars = 0
        for (idx, item) in cleaned.enumerated() {
            let role = item.isUser ? "User" : "Assistant"
            let limit = idx >= recentCut ? 360 : 120
            let body = item.text.count > limit ? String(item.text.prefix(limit)) + "…" : item.text
            let line = "- \(role): \(body)"
            if totalChars + line.count > 1800 { break }
            lines.append(line)
            totalChars += line.count + 1
        }
        return lines.joined(separator: "\n")
    }

    func compactContextNow() {
        guard let sess = session, !isGenerating, !messages.isEmpty else { return }
        isGenerating = true
        let prior = messages.map { (isUser: $0.isUser, text: $0.text) }
        let isAgent = agentModeEnabled
        let allowWeb = agentAllowWeb
        let codingTools = agentCodingTools
        let enableGmail = GmailConnector.shared.isConnected
        let activeThinking = thinkingLevel
        let idleStatusText = statusText
        statusText = "⚡ Compacting context..."
        let box = WeakVMBox(self)
        Task.detached(priority: .userInitiated) {
            let t0 = CFAbsoluteTimeGetCurrent()
            let beforePos = await sess.currentPos
            let digest = Self.buildFastCompactDigest(from: prior)
            do {
                if isAgent {
                    let prefixStr = Qwen4AgentPromptBuilder.staticSystemPrefix(
                        thinkingEffort: activeThinking.rawValue,
                        allowWeb: allowWeb,
                        enableCodingTools: codingTools,
                        enableGmail: enableGmail
                    )
                    let cKey = Qwen4AgentPromptBuilder.cacheKey(
                        thinkingEffort: activeThinking.rawValue,
                        allowWeb: allowWeb,
                        enableCodingTools: codingTools,
                        enableGmail: enableGmail
                    )
                    _ = try await sess.prepareStaticPrefix(prefixStr, cacheKey: cKey)
                    if !digest.isEmpty {
                        let dToks = await sess.tokenize("\n<|im_start|>user\n[Compacted earlier conversation]\n\(digest)<|im_end|>\n<|im_start|>assistant\n\(activeThinking.assistantThinkPrefix)Understood. Continuing with compact context.<|im_end|>")
                        _ = try await sess.prefillTokens(dToks, enableMtp: true)
                    }
                } else {
                    await sess.resetConversation()
                    if !digest.isEmpty {
                        let dToks = await sess.tokenize("<|im_start|>system\nReasoning effort is set to \(activeThinking.rawValue).<|im_end|>\n<|im_start|>user\n[Compacted earlier conversation]\n\(digest)<|im_end|>\n<|im_start|>assistant\n\(activeThinking.assistantThinkPrefix)Understood.<|im_end|>")
                        _ = try await sess.prefillTokens(dToks, enableMtp: true)
                    }
                }
                let afterPos = await sess.currentPos
                let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1e3
                await MainActor.run {
                    guard let vm = box.vm else { return }
                    vm.currentCtxPos = afterPos
                    vm.statusText = String(format: "⚡ Compacted %d → %d tok in %.0f ms", beforePos, afterPos, ms)
                    vm.ramGB = hybridPhysFootprintMBPublic() / 1000.0
                    vm.isGenerating = false
                }
            } catch {
                await MainActor.run {
                    guard let vm = box.vm else { return }
                    vm.statusText = idleStatusText
                    vm.isGenerating = false
                }
            }
        }
    }

    func send(
        _ overridePrompt: String? = nil,
        displayText: String? = nil,
        forceAgentMode: Bool = false,
        scheduledTaskId: String? = nil
    ) {
        let rawInput = (overridePrompt ?? inputText).trimmingCharacters(in: .whitespacesAndNewlines)
        let turnImages: [Data] = (overridePrompt == nil) ? pendingImages : []
        let userText = rawInput.isEmpty && !turnImages.isEmpty ? "Describe this image in detail." : rawInput
        guard !userText.isEmpty, let sess = session, !isGenerating else { return }
        if overridePrompt == nil {
            inputText = ""
            pendingImages.removeAll()
        }
        isGenerating = true
        let reply = ChatReplyBuffer()
        activeReply = reply

        let activeThinking = thinkingLevel
        let maxCtx = maxContextTokens
        let maxOut = Self.resolvedMaxOutputTokens(setting: maxOutputTokens, maxCtx: maxCtx, thinking: activeThinking)
        let isAgent = forceAgentMode || agentModeEnabled
        let allowWeb = agentAllowWeb
        let codingTools = agentCodingTools
        let enableGmail = GmailConnector.shared.isConnected
        let enableVision = isVisionInstalled
        let autoCompact = autoCompactEnabled
        let carryRestored = needsRestoredContextCarry
        needsRestoredContextCarry = false
        let priorSnapshot = messages.map { (isUser: $0.isUser, text: $0.text) }
        messages.append(ChatMessage(
            isUser: true,
            text: displayText ?? (rawInput.isEmpty ? "Analyze attached image\(turnImages.count > 1 ? "s" : "")" : userText),
            attachedImages: turnImages
        ))
        let assistantIdx = messages.count
        let assistantMsg = ChatMessage(isUser: false, text: "", statsLine: "", expectsThinking: activeThinking != .off)
        messages.append(assistantMsg)
        savePersistedChat()
        let idleStatusText = statusText
        statusText = !turnImages.isEmpty
            ? "Encoding image on CoreAI Neural Engine..."
            : (isAgent ? "Preparing Qwen4 Agent prefix..." : "Prefilling...")

        let visionPrefix = turnImages.isEmpty
            ? ""
            : String(repeating: Qwen4HybridSession.imagePlaceholder, count: turnImages.count)
        let promptUserBody = visionPrefix + userText
        let isFirstTurn = (messages.count == 2)
        let normalPromptTurn = isFirstTurn
            ? "<|im_start|>system\nReasoning effort is set to \(activeThinking.rawValue).<|im_end|>\n<|im_start|>user\n\(promptUserBody)<|im_end|>\n<|im_start|>assistant\n\(activeThinking.assistantThinkPrefix)"
            : "<|im_end|>\n<|im_start|>user\n\(promptUserBody)<|im_end|>\n<|im_start|>assistant\n\(activeThinking.assistantThinkPrefix)"

        self.pendingStreamText = ""
        self.activeHTMLMessageText = nil
        trickleTask?.cancel()

        let box = WeakVMBox(self)
        genTask = Task.detached(priority: .high) {
            var summary = ""
            var prefixNote = ""
            var caughtCoreAiErr: String? = nil
            var preservedVerifiedHTML: String? = nil
            var endedOnTokenLimit = false
            var endedOnLoopGuard = false
            do {
                var currentTurnPrompt: String
                let curPos = await sess.currentPos
                let compactThreshold = max(2048, Int(Double(maxCtx) * 0.80))
                let needAutoCompact = (carryRestored && !priorSnapshot.isEmpty)
                    || (autoCompact && !isFirstTurn && (curPos >= compactThreshold || (maxCtx - curPos) < min(1536, maxOut + 512)))

                if needAutoCompact {
                    let tCmp0 = CFAbsoluteTimeGetCurrent()
                    let digest = Self.buildFastCompactDigest(from: priorSnapshot)
                    await MainActor.run {
                        box.vm?.statusText = String(format: "⚡ Auto-compacting %d/%dK context...", curPos, maxCtx / 1024)
                    }
                    if isAgent {
                        let prefixStr = Qwen4AgentPromptBuilder.staticSystemPrefix(
                            thinkingEffort: activeThinking.rawValue,
                            allowWeb: allowWeb,
                            enableCodingTools: codingTools,
                            enableGmail: enableGmail,
                            enableVision: enableVision
                        )
                        let cKey = Qwen4AgentPromptBuilder.cacheKey(
                            thinkingEffort: activeThinking.rawValue,
                            allowWeb: allowWeb,
                            enableCodingTools: codingTools,
                            enableGmail: enableGmail,
                            enableVision: enableVision
                        )
                        let prep = try await sess.prepareStaticPrefix(prefixStr, cacheKey: cKey)
                        let cmpMs = (CFAbsoluteTimeGetCurrent() - tCmp0) * 1e3
                        prefixNote = String(format: "⚡ AutoCompact %d→%dt/%.0fms | ", curPos, prep.tokens, cmpMs)
                        let ctxBlock = digest.isEmpty ? promptUserBody : "[Compacted earlier conversation]\n\(digest)\n\n[Current message]\n\(promptUserBody)"
                        currentTurnPrompt = "\n<|im_start|>user\n\(ctxBlock)<|im_end|>\n<|im_start|>assistant\n\(activeThinking.assistantThinkPrefix)"
                    } else {
                        await sess.resetConversation()
                        let cmpMs = (CFAbsoluteTimeGetCurrent() - tCmp0) * 1e3
                        prefixNote = String(format: "⚡ AutoCompact %d→0t/%.0fms | ", curPos, cmpMs)
                        let ctxBlock = digest.isEmpty ? promptUserBody : "[Compacted earlier conversation]\n\(digest)\n\n[Current message]\n\(promptUserBody)"
                        currentTurnPrompt = "<|im_start|>system\nReasoning effort is set to \(activeThinking.rawValue).<|im_end|>\n<|im_start|>user\n\(ctxBlock)<|im_end|>\n<|im_start|>assistant\n\(activeThinking.assistantThinkPrefix)"
                    }
                } else if isAgent {
                    if isFirstTurn {
                        let prefixStr = Qwen4AgentPromptBuilder.staticSystemPrefix(
                            thinkingEffort: activeThinking.rawValue,
                            allowWeb: allowWeb,
                            enableCodingTools: codingTools,
                            enableGmail: enableGmail,
                            enableVision: enableVision
                        )
                        let cKey = Qwen4AgentPromptBuilder.cacheKey(
                            thinkingEffort: activeThinking.rawValue,
                            allowWeb: allowWeb,
                            enableCodingTools: codingTools,
                            enableGmail: enableGmail,
                            enableVision: enableVision
                        )
                        let prep = try await sess.prepareStaticPrefix(prefixStr, cacheKey: cKey)
                        prefixNote = prep.cached
                            ? String(format: "Prefix HIT %dt/%.0fms | ", prep.tokens, prep.ms)
                            : String(format: "Prefix SAVED %dt/%.1fs | ", prep.tokens, prep.ms / 1000.0)
                        await MainActor.run {
                            box.vm?.statusText = prep.cached
                                ? String(format: "Agent prefix restored (%d tok in %.0f ms)...", prep.tokens, prep.ms)
                                : String(format: "Cached Agent prefix (%d tok) · Prefilling prompt...", prep.tokens)
                        }
                        currentTurnPrompt = "\n<|im_start|>user\n\(promptUserBody)<|im_end|>\n<|im_start|>assistant\n\(activeThinking.assistantThinkPrefix)"
                    } else {
                        currentTurnPrompt = "<|im_end|>\n<|im_start|>user\n\(promptUserBody)<|im_end|>\n<|im_start|>assistant\n\(activeThinking.assistantThinkPrefix)"
                    }
                } else {
                    currentTurnPrompt = normalPromptTurn
                }

                let maxRounds = isAgent ? 8 : 2
                var seenToolSignatures = Set<String>()
                var hostFetchCounts: [String: Int] = [:]
                var prevRoundVisNorm = ""
                var repeatPreambleHit = false
                var htmlTestRuns = 0
                let userRequestedOpenHTML: Bool = {
                    let lc = userText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                    if lc == "run" || lc == "open" || lc == "launch" || lc == "play" || lc == "preview" { return true }
                    let patterns = [
                        "open_html", "open html", "open the html", "open it", "open latest",
                        "open the game", "open the page", "open preview", "open in browser",
                        "run it", "run html", "run the game", "run the html", "run latest", "run the page",
                        "launch it", "launch the game", "launch the html", "preview it", "play it", "play the game"
                    ]
                    return patterns.contains { lc.contains($0) }
                }()
                var hadAnyToolCall = false
                var runawayAbortPending = false
                var forceFinalNextRound = false
                var continueInPlaceNextRound = false
                var autoContinueCount = 0
                var nextRoundImages: [Data] = turnImages
                var lastRawText = ""
                var lastHitEog = true
                var lastExpectsThinking = (activeThinking != .off)
                var turnLog: [String] = [
                    "=== Agent Turn (\(Date())) ===",
                    "agent=\(isAgent) allowWeb=\(allowWeb) think=\(activeThinking.rawValue) maxCtx=\(maxCtx) maxOut=\(maxOut)",
                    "user: \(userText.prefix(200))"
                ]
                defer {
                    Qwen4AgentToolExecutor.writeTurnLog(turnLog)
                }

                for round in 0..<maxRounds {
                    if reply.stopped || Task.isCancelled {
                        turnLog.append("[round \(round)] stopped by user")
                        break
                    }

                    let isFinalRound = (round + 1 >= maxRounds) || forceFinalNextRound
                    let roundExpectsThinking = (continueInPlaceNextRound || (isFinalRound && hadAnyToolCall)) ? false : (activeThinking != .off)
                    lastExpectsThinking = roundExpectsThinking

                    if round > 0 {
                        let keepInPlace = continueInPlaceNextRound
                        continueInPlaceNextRound = false
                        reply.clearText()
                        let keepHTML = preservedVerifiedHTML
                        await MainActor.run {
                            guard let vm = box.vm, vm.activeReply === reply, assistantIdx < vm.messages.count else { return }
                            vm.trickleTask?.cancel()
                            vm.trickleTask = nil
                            if keepInPlace {
                                if !vm.pendingStreamText.isEmpty {
                                    vm.messages[assistantIdx].text.append(vm.pendingStreamText)
                                    vm.pendingStreamText = ""
                                }
                            } else {
                                vm.pendingStreamText = ""
                                // Never seed verified HTML before a thinking round: the round streams raw
                                // thinking ending in `</think>`, which would swallow any pre-seeded HTML
                                // into the collapsed Thinking box. Turn-end recovery re-attaches it after `</think>`.
                                vm.messages[assistantIdx].text = (!roundExpectsThinking ? keepHTML.map { $0 + "\n\n" } : nil) ?? ""
                            }
                            vm.messages[assistantIdx].expectsThinking = roundExpectsThinking
                        }
                    }

                    let posBefore = await sess.currentPos
                    let thinkCharLimit = roundExpectsThinking ? activeThinking.thinkingCharBudget : 0
                    let runawayToolGuard = OSAllocatedUnfairLock(initialState: (inTool: false, tail: "", toolChars: 0, toolBuf: "", aborted: false))
                    let thinkCapGuard = OSAllocatedUnfairLock(initialState: (closed: !roundExpectsThinking, tail: "", chars: 0, capped: false))
                    let roundImages = nextRoundImages
                    nextRoundImages = []
                    let res = try await sess.generateTurnWithResult(
                        promptText: currentTurnPrompt,
                        images: roundImages,
                        maxNewTokens: maxOut,
                        enableMtp: true,
                        stopOnSubstrings: (isAgent && !isFinalRound) ? ["</tool_call>"] : [],
                        shouldStop: {
                            reply.stopped || Task.isCancelled
                                || runawayToolGuard.withLock { $0.aborted }
                                || thinkCapGuard.withLock { $0.capped }
                        },
                        onVisionStatus: { msg in
                            Task { @MainActor in
                                guard let vm = box.vm, vm.activeReply === reply else { return }
                                vm.statusText = msg
                            }
                        },
                        onPrefillProgress: { p in
                            Task { @MainActor in
                                guard let vm = box.vm, vm.activeReply === reply else { return }
                                vm.isPrefilling = true
                                vm.prefillDoneTokens = p.doneTokens
                                vm.prefillTotalTokens = p.totalTokens
                                vm.prefillChunkIndex = p.chunkIndex
                                vm.prefillTotalChunks = p.totalChunks
                                if p.tps > 0 { vm.prefillTps = p.tps }
                                vm.currentCtxPos = posBefore + p.doneTokens
                                vm.aneCalls = p.aneCalls
                                vm.ramGB = hybridPhysFootprintMBPublic() / 1000.0
                                vm.thermal = hybridThermalStrPublic()
                                let chunkTag = p.totalChunks > 1 ? " · chunk \(p.chunkIndex)/\(p.totalChunks)" : ""
                                if p.tps > 0 {
                                    vm.statusText = String(format: "Prefilling %d / %d tok (%.0f t/s)%@...", p.doneTokens, p.totalTokens, p.tps, chunkTag)
                                } else {
                                    vm.statusText = "Prefilling \(p.doneTokens) / \(p.totalTokens) tok\(chunkTag)..."
                                }
                            }
                        },
                        onPrefillDone: { preTps, preMs, nTok, aneCallsNow in
                            Task { @MainActor in
                                guard let vm = box.vm, vm.activeReply === reply, assistantIdx < vm.messages.count else { return }
                                vm.isPrefilling = false
                                vm.prefillDoneTokens = nTok
                                vm.prefillTotalTokens = nTok
                                vm.coreAiRecompileNotice = nil
                                vm.startStreaming(reply, into: vm.messages[assistantIdx])
                                vm.prefillTps = preTps
                                vm.aneCalls = aneCallsNow
                                vm.currentCtxPos = posBefore + nTok
                                vm.ramGB = hybridPhysFootprintMBPublic() / 1000.0
                                vm.thermal = hybridThermalStrPublic()
                                vm.statusText = String(format: "Decoding · Prefill %d tok @ %.0f t/s (%.0f ms)", nTok, preTps, preMs)
                            }
                        },
                        onToken: { piece, curTps, hitPct, tokPerCyc, aneCallsNow, aneMsCyc in
                            if thinkCharLimit > 0 {
                                thinkCapGuard.withLock { st in
                                    if !st.closed {
                                        st.chars += piece.count
                                        st.tail.append(piece)
                                        if st.tail.count > 24 {
                                            st.tail.removeFirst(st.tail.count - 24)
                                        }
                                        if st.tail.contains("</think>") {
                                            st.closed = true
                                        } else if st.chars >= thinkCharLimit {
                                            st.capped = true
                                        }
                                    }
                                }
                            }
                            if isAgent && !isFinalRound {
                                runawayToolGuard.withLock { st in
                                    if !st.inTool {
                                        st.tail.append(piece)
                                        if st.tail.count > 48 {
                                            st.tail.removeFirst(st.tail.count - 48)
                                        }
                                        if let r = st.tail.range(of: "<tool_call>") {
                                            st.inTool = true
                                            let after = String(st.tail[r.lowerBound...])
                                            st.toolChars = after.count
                                            st.toolBuf = after
                                        }
                                    } else {
                                        st.toolChars += piece.count
                                        if st.toolBuf.count < 900 { st.toolBuf.append(piece) }
                                        if st.toolChars > 380 {
                                            let lc = st.toolBuf.lowercased()
                                            let isFileWrite = lc.contains("<function=write") || (lc.contains("<function=file") && lc.contains("write"))
                                            let isFileEdit = lc.contains("<function=edit") || (lc.contains("<function=file") && lc.contains("edit")) || lc.contains("<function=html_test")
                                            if lc.contains("data:text/html") || lc.contains("%3c!doctype") {
                                                st.aborted = true
                                            } else if !isFileWrite && (lc.contains("<!doctype html") || lc.contains("<html")) {
                                                st.aborted = true
                                            } else if (isFileEdit || isFileWrite) && st.toolChars > max(6000, maxOut * 3) {
                                                // A file write / edit is as long as its file: only the output budget bounds it.
                                                st.aborted = true
                                            } else if !isFileWrite && !isFileEdit && st.toolChars > 1800 {
                                                st.aborted = true
                                            }
                                        }
                                    }
                                }
                            }
                            reply.append(piece, metrics: .init(
                                tps: curTps, hitPct: hitPct,
                                tokensPerCycle: tokPerCyc, calls: aneCallsNow, aneMs: aneMsCyc
                            ))
                        }
                    )
                    let abortedRunawayTool = runawayToolGuard.withLock { $0.aborted }
                    let cappedThinkBudget = thinkCapGuard.withLock { $0.capped }
                    summary = prefixNote + res.summary
                    lastRawText = res.text
                    lastHitEog = res.hitEog
                    let posAfter = await sess.currentPos
                    let turnDiag = await sess.lastTurnDiag
                    await MainActor.run { box.vm?.currentCtxPos = posAfter }
                    let visText = Qwen4ToolCallParser.extractVisibleAnswer(from: res.text, expectsThinking: roundExpectsThinking)
                    let visCount = visText.count
                    let visNorm = visText.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !visNorm.isEmpty && visNorm.count >= 24 && visNorm == prevRoundVisNorm {
                        repeatPreambleHit = true
                    }
                    if !visNorm.isEmpty { prevRoundVisNorm = visNorm }
                    let calls = (isAgent && !abortedRunawayTool && !cappedThinkBudget && res.loopStoppedPeriod == 0) ? Qwen4ToolCallParser.parse(res.text) : []
                    let hitMaxTokens = !res.hitEog && !res.stoppedByTag && res.loopStoppedPeriod == 0 && !reply.stopped && !Task.isCancelled && !abortedRunawayTool
                    if res.loopStoppedPeriod > 0 { endedOnLoopGuard = true }
                    let shStateEnd = sess.liveShExpStateLock.withLock { $0 }
                    let shReasonEnd = sess.liveShExpReasonLock.withLock { $0 }
                    turnLog.append("[round \(round)] pos=\(posBefore)->\(posAfter)/\(maxCtx) hitEog=\(res.hitEog) stopTag=\(res.stoppedByTag) loopPer=\(res.loopStoppedPeriod) hitMax=\(hitMaxTokens) thinkCap=\(cappedThinkBudget) userStop=\(reply.stopped) runawayAbort=\(abortedRunawayTool) calls=\(calls.count) rawChars=\(res.text.count) visChars=\(visCount) | \(res.summary) | shExp=\(shStateEnd.mode):\(shStateEnd.zone)[\(shReasonEnd)] | \(turnDiag)")

                    // Harness-level max_tokens / thinking-budget / in-think loop recovery (zero system-prompt overhead):
                    // 1) If cut off (or stuck in a repetition loop) inside <think>, close </think> and run 1 seamless answer pass.
                    // 2) If cut off mid-code-fence or mid-<tool_call> in Agent Mode with headroom, auto-continue once.
                    let loopStopped = res.loopStoppedPeriod > 0
                    let cutInThink = roundExpectsThinking && !res.text.contains("</think>")
                    if (hitMaxTokens || cappedThinkBudget || (loopStopped && cutInThink)) && calls.isEmpty {
                        let remHeadroom = max(0, maxCtx - posAfter)
                        let fenceCount = res.text.components(separatedBy: "```").count - 1
                        let cutMidArtifact = isAgent && (hitMaxTokens || cappedThinkBudget) && ((fenceCount % 2 == 1) || (res.text.contains("<tool_call>") && !res.text.contains("</tool_call>")))
                        if cutInThink && autoContinueCount < 1 && remHeadroom >= 512 && (round + 1 < maxRounds) {
                            autoContinueCount += 1
                            continueInPlaceNextRound = true
                            if loopStopped { endedOnLoopGuard = false }
                            // Cut inside a code block: close the block too, or the model resumes mid-code in the answer.
                            let thinkCloser = (fenceCount % 2 == 1) ? "\n```\n</think>\n" : "\n</think>\n"
                            let reasonTag = loopStopped ? "loopPer=\(res.loopStoppedPeriod)" : (cappedThinkBudget ? "thinkCap=\(thinkCharLimit)ch" : "maxOut=\(maxOut)")
                            turnLog.append("  [auto-continue] closed </think> after \(reasonTag) (rem=\(remHeadroom))")
                            await MainActor.run {
                                guard let vm = box.vm, vm.activeReply === reply, assistantIdx < vm.messages.count else { return }
                                let fl = reply.take(publishMetrics: true)
                                if !fl.text.isEmpty { vm.pendingStreamText.append(fl.text) }
                                if !vm.pendingStreamText.isEmpty {
                                    vm.messages[assistantIdx].text.append(vm.pendingStreamText)
                                    vm.pendingStreamText = ""
                                }
                                vm.messages[assistantIdx].text.append(thinkCloser)
                                vm.statusText = loopStopped ? "Broke thinking loop — writing answer..." : "Thinking cap reached — writing answer..."
                            }
                            currentTurnPrompt = thinkCloser
                            continue
                        } else if cutMidArtifact && autoContinueCount < 1 && remHeadroom >= 768 && (round + 1 < maxRounds) {
                            autoContinueCount += 1
                            continueInPlaceNextRound = true
                            turnLog.append("  [auto-continue] resuming mid-artifact after hitting maxOut=\(maxOut) (rem=\(remHeadroom))")
                            await MainActor.run {
                                guard let vm = box.vm, vm.activeReply === reply else { return }
                                vm.statusText = "Continuing truncated output..."
                            }
                            currentTurnPrompt = "<|im_end|>\n<|im_start|>user\nContinue seamlessly right where you left off without repeating earlier text.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
                            continue
                        } else if hitMaxTokens || cappedThinkBudget {
                            endedOnTokenLimit = true
                        }
                    }

                    guard isAgent else { break }
                    if abortedRunawayTool {
                        // The tool call was cut and never ran: always recover below, even when some text preceded it.
                        runawayAbortPending = true
                        break
                    }
                    guard !calls.isEmpty, !isFinalRound else { break }

                    hadAnyToolCall = true

                    // Flush stream buffer cleanly and strip raw <tool_call> XML before showing tool cards
                    let flushedPreTool = reply.take(publishMetrics: true)
                    let preToolVisibleText: String = await MainActor.run {
                        guard let vm = box.vm, vm.activeReply === reply, assistantIdx < vm.messages.count else { return "" }
                        vm.trickleTask?.cancel()
                        vm.trickleTask = nil
                        vm.publish(flushedPreTool.metrics)
                        if !flushedPreTool.text.isEmpty {
                            vm.pendingStreamText.append(flushedPreTool.text)
                        }
                        if !vm.pendingStreamText.isEmpty {
                            vm.messages[assistantIdx].text.append(vm.pendingStreamText)
                            vm.pendingStreamText = ""
                        }
                        let stripped = Qwen4ToolCallParser.stripToolCalls(from: vm.messages[assistantIdx].text)
                        vm.messages[assistantIdx].text = stripped
                        let vis = Qwen4ToolCallParser.extractVisibleAnswer(from: stripped, expectsThinking: roundExpectsThinking)
                        if let html = Self.extractLastHTMLBlock(from: vis) {
                            vm.activeHTMLMessageText = vis
                            _ = Qwen4AgentToolExecutor.saveHTMLFile(html, relativePath: "latest.html")
                            vm.hasSavedHTML = true
                        }
                        return vis
                    }

                    var toolResults: [String] = []
                    var htmlTestPassedThisRound = false
                    _ = await MainActor.run { Qwen4AgentToolExecutor.drainCapturedToolImages() }
                    for call in calls {
                        let isHtmlTest = (call.name == "html_test")
                            || (call.name == "ios" && (call.arguments["action"] ?? "").lowercased() == "test_html")
                        let isOpenHtml = (call.name == "ios" && (call.arguments["action"] ?? "").lowercased() == "open_html")
                        if isOpenHtml && !userRequestedOpenHTML {
                            turnLog.append("  [auto-open-blocked] \(call.shortSummary) (user did not explicitly ask to open/run)")
                            toolResults.append("HTML is saved and ready — do NOT auto-open it. Let the user tap Run HTML when ready, and reply with your concise final summary now.")
                            continue
                        }
                        let sig = "\(call.name)|\(call.shortSummary.lowercased())"
                        if isHtmlTest {
                            htmlTestRuns += 1
                            if htmlTestRuns > 3 {
                                turnLog.append("  [dup-skip] \(call.shortSummary) (limit 3)")
                                toolResults.append("html_test already ran 3 times this turn. Present your concise final summary now.")
                                continue
                            }
                        } else if seenToolSignatures.contains(sig) {
                            turnLog.append("  [dup-skip] \(call.shortSummary)")
                            toolResults.append("Already fetched \(call.shortSummary) earlier in this turn. Do not call it again; synthesize the final answer for the user now.")
                            continue
                        } else {
                            seenToolSignatures.insert(sig)
                        }

                        let initialStatus: AgentToolEventStatus = call.requiresUserConfirmation ? .awaitingApproval : .running
                        let event = AgentToolEvent(call: call, status: initialStatus)
                        let eventId = event.id
                        await MainActor.run {
                            guard let vm = box.vm, assistantIdx < vm.messages.count else { return }
                            vm.messages[assistantIdx].toolEvents.append(event)
                            vm.statusText = call.requiresUserConfirmation
                                ? "Awaiting approval: \(call.shortSummary)"
                                : "Running \(call.shortSummary)..."
                        }

                        var approved = true
                        if call.requiresUserConfirmation {
                            approved = await Task { @MainActor in
                                guard let vm = box.vm else { return false }
                                return await vm.requestToolApproval(eventId: eventId)
                            }.value
                        }

                        let tTool0 = CFAbsoluteTimeGetCurrent()
                        let toolOut: String
                        let toolLinks: [AgentSourceLink]
                        let finalStatus: AgentToolEventStatus
                        if !approved {
                            toolOut = "User denied permission for \(call.shortSummary)."
                            toolLinks = []
                            finalStatus = .denied
                        } else {
                            await MainActor.run {
                                guard let vm = box.vm, assistantIdx < vm.messages.count,
                                      let eIdx = vm.messages[assistantIdx].toolEvents.firstIndex(where: { $0.id == eventId }) else { return }
                                vm.messages[assistantIdx].toolEvents[eIdx].status = .running
                                vm.statusText = "Running \(call.shortSummary)..."
                            }
                            let execRes = await Qwen4AgentToolExecutor.execute(call, allowWeb: allowWeb)
                            toolOut = execRes.output
                            toolLinks = execRes.links
                            finalStatus = execRes.ok ? .done : .failed
                        }
                        if isHtmlTest {
                            if toolOut.contains("PASS:") {
                                htmlTestPassedThisRound = true
                                let updatedDraft: String? = await MainActor.run { box.vm?.activeHTMLMessageText }
                                if let draft = updatedDraft, Self.extractLastHTMLBlock(from: draft) != nil {
                                    preservedVerifiedHTML = draft
                                } else if Self.extractLastHTMLBlock(from: preToolVisibleText) != nil {
                                    preservedVerifiedHTML = preToolVisibleText
                                }
                            } else if toolOut.contains("FAIL:") {
                                preservedVerifiedHTML = nil
                            }
                        }
                        if call.name == "web" && (call.arguments["mode"] ?? "").lowercased() == "fetch",
                           let rawTarget = call.arguments["target"],
                           let host = URL(string: rawTarget)?.host?.lowercased() {
                            hostFetchCounts[host, default: 0] += 1
                        }
                        let toolMs = (CFAbsoluteTimeGetCurrent() - tTool0) * 1e3
                        turnLog.append("  [tool] \(call.shortSummary) status=\(finalStatus) ms=\(Int(toolMs)) chars=\(toolOut.count) links=\(toolLinks.count)")
                        toolResults.append(toolOut)

                        await MainActor.run {
                            guard let vm = box.vm, assistantIdx < vm.messages.count,
                                  let eIdx = vm.messages[assistantIdx].toolEvents.firstIndex(where: { $0.id == eventId }) else { return }
                            vm.messages[assistantIdx].toolEvents[eIdx].status = finalStatus
                            vm.messages[assistantIdx].toolEvents[eIdx].outputPreview = String(toolOut.prefix(800))
                            vm.messages[assistantIdx].toolEvents[eIdx].sourceLinks = toolLinks
                            vm.messages[assistantIdx].toolEvents[eIdx].durationMs = toolMs
                        }
                    }

                    // Keep tool payload safely inside remaining context headroom so final synthesis never starves
                    let curPosNow = await sess.currentPos
                    let remToks = max(0, maxCtx - curPosNow)
                    let maxToolChars = remToks < 2400 ? 1500 : (remToks >= 4800 ? 6000 : 3800)
                    let combinedToolOut = String(toolResults.joined(separator: "\n\n").prefix(maxToolChars))
                    let closePrev = res.hitEog ? "\n" : "<|im_end|>\n"
                    let tooManySameHostFetches = hostFetchCounts.values.contains(where: { $0 >= 3 })
                    let capturedToolImages = await MainActor.run { Qwen4AgentToolExecutor.drainCapturedToolImages() }
                    if !capturedToolImages.isEmpty && enableVision && remToks >= 1024 {
                        nextRoundImages = capturedToolImages
                    }
                    let hasVisualHtmlSnap = htmlTestPassedThisRound && !nextRoundImages.isEmpty
                    let nextIsFinal = (htmlTestPassedThisRound && (!hasVisualHtmlSnap || htmlTestRuns >= 2)) || repeatPreambleHit || tooManySameHostFetches || (round + 2 >= maxRounds) || (remToks < 1800)
                    forceFinalNextRound = nextIsFinal
                    let finishHint: String
                    if hasVisualHtmlSnap && !nextIsFinal {
                        finishHint = "\n[HTML JS CHECK PASSED + VISUAL SCREENSHOT ATTACHED ABOVE: Inspect the rendered screenshot. If it looks clean and playable, reply in 1 short sentence confirming it is ready to tap Run HTML (do NOT repeat the HTML code). If you see a clear visual defect (blank canvas, clipped/overlapping UI), call edit(path=\"latest.html\", edits=...) once to fix it.]"
                    } else if htmlTestPassedThisRound {
                        finishHint = "\n[HTML CHECK PASSED: Do NOT repeat the HTML code block (it is already shown above). Reply in 1 short sentence confirming the check passed and the game is ready to tap Run HTML.]"
                    } else if nextIsFinal {
                        finishHint = "\n[FINAL ANSWER REQUIRED: Do NOT call any more tools and do NOT repeat earlier sentences. Write one concise, direct Markdown answer for the user now using the gathered results above, with clickable [title](url) links.]"
                    } else {
                        finishHint = "\n[If the results above already answer the user's request, write the complete Markdown answer directly now instead of calling more tools.]"
                    }
                    let toolImgPrefix = nextRoundImages.isEmpty
                        ? ""
                        : String(repeating: Qwen4HybridSession.imagePlaceholder, count: nextRoundImages.count) + "\n"
                    let nextThinkPrefix = nextIsFinal ? "<think>\n</think>\n" : activeThinking.assistantThinkPrefix
                    currentTurnPrompt = "\(closePrev)<|im_start|>tool\n\(toolImgPrefix)\(combinedToolOut)\(finishHint)\n<|im_end|>\n<|im_start|>assistant\n\(nextThinkPrefix)"
                    if nextIsFinal && round + 2 < maxRounds {
                        turnLog.append("[force-final] remToks=\(remToks) repeatPreamble=\(repeatPreambleHit) sameHostCap=\(tooManySameHostFetches)")
                    }
                }

                // Safety net: if tools ran (or model got stuck emitting an unclosed <tool_call>) and final bubble has NO visible answer,
                // force one direct answer pass with <think></think> prefilled and NO tool-call stop tag.
                let stoppedAfterLoop = reply.stopped || Task.isCancelled
                let finalVisible = Qwen4ToolCallParser.extractVisibleAnswer(from: lastRawText, expectsThinking: lastExpectsThinking)
                let stalledInToolCall = (!hadAnyToolCall && lastRawText.contains("<tool_call>")) || runawayAbortPending
                if isAgent && !stoppedAfterLoop && (hadAnyToolCall || stalledInToolCall) && (finalVisible.isEmpty || runawayAbortPending) {
                    let curPosSynth = await sess.currentPos
                    turnLog.append("[forced-synthesis] triggered! pos=\(curPosSynth)/\(maxCtx) prevRaw=\(lastRawText.count)")
                    if curPosSynth + 256 < maxCtx {
                        reply.clearText()
                        await MainActor.run {
                            guard let vm = box.vm, vm.activeReply === reply, assistantIdx < vm.messages.count else { return }
                            vm.trickleTask?.cancel()
                            vm.trickleTask = nil
                            vm.pendingStreamText = ""
                            vm.messages[assistantIdx].text = ""
                            vm.messages[assistantIdx].expectsThinking = false
                            vm.statusText = "Synthesizing final answer from collected sources..."
                        }
                        let closePrev = lastHitEog ? "\n" : "<|im_end|>\n"
                        let synthHint = stalledInToolCall
                            ? (runawayAbortPending
                                ? "[Your last tool call was cut off before it ran: its argument was too long, so nothing was written or changed. Do NOT emit <tool_call>. Give the complete content directly in your answer, in one fenced code block.]"
                                : "[Do NOT emit <tool_call>. Answer the user directly in clean Markdown (use a fenced ```html code block for any HTML/CSS/JS).]")
                            : "[Tool limit reached. Do NOT emit <tool_call>. Write the final Markdown answer directly for the user based on all tool results above, with clickable [title](url) links.]"
                        let synthPrompt = "\(closePrev)<|im_start|>tool\n\(synthHint)\n<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
                        let synthPosBefore = await sess.currentPos
                        let synthRes = try await sess.generateTurnWithResult(
                            promptText: synthPrompt,
                            maxNewTokens: maxOut,
                            enableMtp: true,
                            stopOnSubstrings: [],
                            shouldStop: {
                                reply.stopped || Task.isCancelled
                            },
                            onPrefillProgress: { p in
                                Task { @MainActor in
                                    guard let vm = box.vm, vm.activeReply === reply else { return }
                                    vm.isPrefilling = true
                                    vm.prefillDoneTokens = p.doneTokens
                                    vm.prefillTotalTokens = p.totalTokens
                                    vm.prefillChunkIndex = p.chunkIndex
                                    vm.prefillTotalChunks = p.totalChunks
                                    if p.tps > 0 { vm.prefillTps = p.tps }
                                    vm.currentCtxPos = synthPosBefore + p.doneTokens
                                    vm.aneCalls = p.aneCalls
                                    let chunkTag = p.totalChunks > 1 ? " · chunk \(p.chunkIndex)/\(p.totalChunks)" : ""
                                    if p.tps > 0 {
                                        vm.statusText = String(format: "Prefilling %d / %d tok (%.0f t/s)%@...", p.doneTokens, p.totalTokens, p.tps, chunkTag)
                                    } else {
                                        vm.statusText = "Prefilling \(p.doneTokens) / \(p.totalTokens) tok\(chunkTag)..."
                                    }
                                }
                            },
                            onPrefillDone: { preTps, preMs, nTok, aneCallsNow in
                                Task { @MainActor in
                                    guard let vm = box.vm, vm.activeReply === reply, assistantIdx < vm.messages.count else { return }
                                    vm.isPrefilling = false
                                    vm.prefillDoneTokens = nTok
                                    vm.prefillTotalTokens = nTok
                                    vm.startStreaming(reply, into: vm.messages[assistantIdx])
                                    vm.prefillTps = preTps
                                    vm.aneCalls = aneCallsNow
                                    vm.currentCtxPos = synthPosBefore + nTok
                                    vm.statusText = String(format: "Writing final answer · %d tok @ %.0f t/s", nTok, preTps)
                                }
                            },
                            onToken: { piece, curTps, hitPct, tokPerCyc, aneCallsNow, aneMsCyc in
                                reply.append(piece, metrics: .init(
                                    tps: curTps, hitPct: hitPct,
                                    tokensPerCycle: tokPerCyc, calls: aneCallsNow, aneMs: aneMsCyc
                                ))
                            }
                        )
                        summary = prefixNote + synthRes.summary
                        if synthRes.loopStoppedPeriod > 0 { endedOnLoopGuard = true }
                        turnLog.append("[forced-synthesis] done rawChars=\(synthRes.text.count) hitEog=\(synthRes.hitEog) loopPer=\(synthRes.loopStoppedPeriod) | \(synthRes.summary)")
                    }
                }
            } catch {
                let desc = error.localizedDescription
                summary = "Error: \(desc)"
                let nsErr = error as NSError
                if nsErr.domain == "Qwen4Hybrid" || desc.localizedCaseInsensitiveContains("CoreAI") || desc.localizedCaseInsensitiveContains("loadFunction") || desc.localizedCaseInsensitiveContains("nilError") || desc.localizedCaseInsensitiveContains("_GenericObjCError") {
                    caughtCoreAiErr = desc
                }
            }
            let finalSummary = summary
            let finalCoreAiErr = caughtCoreAiErr
            let finalVerifiedHTML = preservedVerifiedHTML
            let finalEndedOnTokenLimit = endedOnTokenLimit
            let finalEndedOnLoopGuard = endedOnLoopGuard
            let finalPos = await sess.currentPos
            await MainActor.run {
                if let vm = box.vm, vm.activeReply === reply {
                    let latestDraftHTML = vm.activeHTMLMessageText
                    vm.activeReply = nil
                    vm.activeHTMLMessageText = nil
                    vm.trickleTask?.cancel()
                    vm.trickleTask = nil
                    let last = reply.take(publishMetrics: true)
                    vm.publish(last.metrics)
                    vm.currentCtxPos = finalPos
                    if assistantIdx < vm.messages.count {
                        let message = vm.messages[assistantIdx]
                        if !vm.pendingStreamText.isEmpty {
                            message.text.append(vm.pendingStreamText)
                            vm.pendingStreamText = ""
                        }
                        if !last.text.isEmpty {
                            message.text.append(last.text)
                        }
                        let resolvedVerifiedHTML: String? = {
                            if let draft = latestDraftHTML, Self.extractLastHTMLBlock(from: draft) != nil {
                                return draft
                            }
                            return finalVerifiedHTML
                        }()
                        if let verifiedHTML = resolvedVerifiedHTML,
                           Self.extractLastHTMLBlock(from: message.text, expectsThinking: message.expectsThinking) == nil {
                            if let endThink = message.text.range(of: "</think>") {
                                let thinkPrefix = String(message.text[..<endThink.upperBound])
                                let tail = String(message.text[endThink.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                                message.text = tail.isEmpty ? (thinkPrefix + verifiedHTML) : (thinkPrefix + verifiedHTML + "\n\n" + tail)
                            } else if message.expectsThinking || message.text.hasPrefix("<think>") {
                                let thought = message.text.trimmingCharacters(in: .whitespacesAndNewlines)
                                message.text = (thought.isEmpty ? "" : (thought + "</think>")) + verifiedHTML
                            } else {
                                let tail = message.text.trimmingCharacters(in: .whitespacesAndNewlines)
                                message.text = tail.isEmpty ? verifiedHTML : (verifiedHTML + "\n\n" + tail)
                            }
                        }
                        if finalEndedOnLoopGuard {
                            message.text = Self.collapseRepeatedTail(message.text)
                        }
                        if let finalHTML = Self.extractLastHTMLBlock(from: message.text, expectsThinking: message.expectsThinking) {
                            _ = Qwen4AgentToolExecutor.saveHTMLFile(finalHTML, relativePath: "latest.html")
                        }
                        let stopSuffix: String
                        if reply.stopped {
                            stopSuffix = " | Stopped"
                        } else if finalEndedOnLoopGuard {
                            stopSuffix = " | 🛑 Loop guard"
                        } else if finalEndedOnTokenLimit {
                            stopSuffix = " | ⚠️ Max tokens (\(maxOut))"
                        } else {
                            stopSuffix = ""
                        }
                        message.statsLine = finalSummary + stopSuffix
                    }
                    vm.statusText = idleStatusText
                    vm.coreAiRecompileNotice = nil
                    if let errStr = finalCoreAiErr {
                        vm.coreAiCacheError = errStr
                    }
                    vm.ramGB = hybridPhysFootprintMBPublic() / 1000.0
                    vm.thermal = hybridThermalStrPublic()
                    vm.isPrefilling = false
                    vm.isGenerating = false
                    vm.savePersistedChat()
                    if let taskId = scheduledTaskId {
                        let rawText = assistantIdx < vm.messages.count ? vm.messages[assistantIdx].text : ""
                        let visible = Qwen4ToolCallParser.extractVisibleAnswer(from: rawText, expectsThinking: activeThinking != .off)
                        let finalText = visible.isEmpty ? rawText : visible
                        AgentTaskScheduler.shared.recordTaskCompletion(
                            id: taskId,
                            output: finalText,
                            ok: !reply.stopped && finalCoreAiErr == nil
                        )
                    } else {
                        AgentTaskScheduler.shared.checkDueTasks()
                    }
                }
            }
        }
    }

    func stop() {
        activeReply?.stop()
        resolveToolApproval(false)
    }

    func unloadEngine() {
        stop()
        activeReply = nil
        genTask?.cancel()
        genTask = nil
        trickleTask?.cancel()
        trickleTask = nil
        loadPollTask?.cancel()
        loadPollTask = nil
        bootGeneration &+= 1
        bootTask?.cancel()
        if session != nil {
            CoreAIDebugLog.log("AppLifecycle", "unloadEngine gen=\(bootGeneration) ctxPos=\(currentCtxPos) msgs=\(messages.count)")
        }
        q4h_set_init_cancel(true)
        session = nil
        currentCtxPos = 0
        needsRestoredContextCarry = !messages.isEmpty
        isLoaded = false
        isLoading = false
        isPrefilling = false
        isGenerating = false
        coreAiRecompileNotice = nil
        aneBundlesLoaded = 0
        aneShExpActive = false
        aneShExpAdaptive = false
        aneCalls = 0
        aneMsPerCyc = 0
        statusText = "Engine unloaded — CoreAI cache / weights ready to manage."
    }

    func resetChat() {
        guard !isGenerating else { return }
        trickleTask?.cancel()
        trickleTask = nil
        pendingStreamText = ""
        activeHTMLMessageText = nil
        // Archive previous session artifacts + chat.json under Documents/agent/sessions/<old-id>/ and start a fresh folder.
        _ = Qwen4AgentToolExecutor.startNewSession()
        messages.removeAll()
        needsRestoredContextCarry = false
        savePersistedChat()
        currentCtxPos = 0
        decodeTps = 0
        prefillTps = 0
        isPrefilling = false
        prefillDoneTokens = 0
        prefillTotalTokens = 0
        if let sess = session {
            let box = WeakVMBox(self)
            Task.detached {
                await sess.resetConversation()
                await MainActor.run {
                    box.vm?.ramGB = hybridPhysFootprintMBPublic() / 1000.0
                    box.vm?.thermal = hybridThermalStrPublic()
                }
            }
        }
    }
}

/// Presents `SFSafariViewController` directly as a native UIKit modal (not embedded as a child
/// inside a SwiftUI `.sheet` hosting controller) so iOS cleanly tears down `SafariViewService`
/// and immediately stops webpage audio/video playback on Done or swipe-down dismiss.
@MainActor
private enum InAppSafariPresenter {
    static func present(_ url: URL) {
        #if os(iOS)
        guard let scene = UIApplication.shared.connectedScenes
            .compactMap({ $0 as? UIWindowScene })
            .first(where: { $0.activationState == .foregroundActive }),
              let root = scene.windows.first(where: { $0.isKeyWindow })?.rootViewController
                ?? scene.windows.first?.rootViewController else {
            UIApplication.shared.open(url)
            return
        }
        var top = root
        while let presented = top.presentedViewController {
            top = presented
        }
        if top is SFSafariViewController {
            top.dismiss(animated: false) {
                Self.present(url)
            }
            return
        }
        let cfg = SFSafariViewController.Configuration()
        cfg.entersReaderIfAvailable = false
        let vc = SFSafariViewController(url: url, configuration: cfg)
        vc.dismissButtonStyle = .done
        vc.modalPresentationStyle = .pageSheet
        top.present(vc, animated: true)
        #elseif os(macOS)
        PlatformApp.openURL(url)
        #endif
    }
}

/// Weak bridge for `WKScriptMessageHandler` to guarantee zero retain cycles with `WKUserContentController`.
private final class WeakScriptMessageHandler: NSObject, WKScriptMessageHandler {
    weak var target: (any WKScriptMessageHandler)?
    init(_ target: any WKScriptMessageHandler) { self.target = target }
    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        target?.userContentController(userContentController, didReceive: message)
    }
}

private enum HTMLJSErrorProbe {
    static let handlerName = "anemllErr"
    static let scriptSource = """
    (function() {
      if (window.__anemllErrInstalled) return;
      window.__anemllErrInstalled = true;
      function send(msg) {
        try { window.webkit.messageHandlers.anemllErr.postMessage(String(msg).slice(0, 400)); } catch (_) {}
      }
      window.addEventListener('error', function(e) {
        var loc = e.lineno ? (' (line ' + e.lineno + (e.colno ? ':' + e.colno : '') + ')') : '';
        send((e.message || 'Runtime Error') + loc);
      });
      window.addEventListener('unhandledrejection', function(e) {
        var r = e.reason;
        send('Unhandled promise rejection: ' + (r && r.message ? r.message : String(r)));
      });
      var origErr = console.error;
      console.error = function() {
        try {
          var parts = Array.prototype.slice.call(arguments).map(function(a) {
            return (a && a.message) ? a.message : String(a);
          });
          send('console.error: ' + parts.join(' '));
        } catch (_) {}
        if (origErr) { try { origErr.apply(console, arguments); } catch (_) {} }
      };
    })();
    """
}

/// Headless `WKWebView` screenshot capturer for Agent `web(mode="screenshot", target="https://...")`.
@MainActor
private final class WebPageScreenshotRunner: NSObject, WKNavigationDelegate {
    private var webView: WKWebView?
    private var continuation: CheckedContinuation<(String, Bool, Data?), Never>?
    private var timeoutTask: Task<Void, Never>?
    private var finished = false
    private var targetURLString: String = ""

    static func capture(urlString: String) async -> (String, Bool, Data?) {
        let runner = WebPageScreenshotRunner()
        return await runner.run(urlString: urlString)
    }

    private func run(urlString: String) async -> (String, Bool, Data?) {
        let normalized = urlString.contains("://") ? urlString : "https://\(urlString)"
        guard let url = URL(string: normalized),
              let scheme = url.scheme?.lowercased(),
              (scheme == "http" || scheme == "https") else {
            return ("Invalid URL for screenshot: \(urlString)", false, nil)
        }
        self.targetURLString = normalized
        return await withCheckedContinuation { cont in
            self.continuation = cont
            let cfg = WKWebViewConfiguration()
            cfg.defaultWebpagePreferences.allowsContentJavaScript = true
            cfg.mediaTypesRequiringUserActionForPlayback = .all
            #if os(macOS)
            let wv = WKWebView(frame: CGRect(x: 0, y: 0, width: 1024, height: 768), configuration: cfg)
            #else
            let wv = WKWebView(frame: CGRect(x: 0, y: 0, width: 390, height: 760), configuration: cfg)
            #endif
            wv.navigationDelegate = self
            self.webView = wv
            wv.load(URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 8.0))
            self.timeoutTask = Task { @MainActor [weak self] in
                try? await Task.sleep(nanoseconds: 6_000_000_000)
                self?.snapAndFinish(timedOut: true, navError: nil)
            }
        }
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 450_000_000)
            self?.snapAndFinish(timedOut: false, navError: nil)
        }
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        snapAndFinish(timedOut: false, navError: error.localizedDescription)
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        snapAndFinish(timedOut: false, navError: error.localizedDescription)
    }

    private func snapAndFinish(timedOut: Bool, navError: String?) {
        guard !finished else { return }
        finished = true
        timeoutTask?.cancel()
        timeoutTask = nil
        guard let wv = webView else {
            complete(report: "Browser screenshot aborted.", ok: false, data: nil)
            return
        }
        if let navError {
            complete(report: "Failed to load \(targetURLString): \(navError)", ok: false, data: nil)
            return
        }
        let title = wv.title ?? targetURLString
        wv.takeSnapshot(with: nil) { [weak self] image, err in
            Task { @MainActor in
                guard let self else { return }
                var jpeg: Data? = nil
                #if os(iOS)
                if let ui = image { jpeg = ui.jpegData(compressionQuality: 0.86) }
                #else
                if let ns = image,
                   let tiff = ns.tiffRepresentation,
                   let rep = NSBitmapImageRep(data: tiff) {
                    jpeg = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.86])
                }
                #endif
                let note = timedOut ? " (partial render after 6s timeout)" : ""
                if let jpeg {
                    self.complete(
                        report: "Captured browser screenshot of '\(title)' (\(self.targetURLString))\(note) [\(jpeg.count / 1024) KB]. The screenshot image is attached above for visual inspection.",
                        ok: true,
                        data: jpeg
                    )
                } else {
                    self.complete(
                        report: "Loaded '\(title)' but snapshot failed: \(err?.localizedDescription ?? "unknown error")",
                        ok: false,
                        data: nil
                    )
                }
            }
        }
    }

    private func complete(report: String, ok: Bool, data: Data?) {
        if let wv = webView {
            wv.navigationDelegate = nil
            wv.stopLoading()
            wv.loadHTMLString("", baseURL: nil)
            webView = nil
        }
        let cont = continuation
        continuation = nil
        cont?.resume(returning: (report, ok, data))
    }
}

/// Fast headless `WKWebView` smoke tester (390×760 iPhone portrait viewport, ~350 ms post-load check, immediate teardown).
@MainActor
private final class HTMLSmokeTester: NSObject, WKNavigationDelegate, WKScriptMessageHandler {
    private var webView: WKWebView?
    private var htmlSource: String = ""
    private var captureSnapshot: Bool = false
    private var errors: [String] = []
    private var continuation: CheckedContinuation<(String, Bool, Data?), Never>?
    private var timeoutTask: Task<Void, Never>?
    private var finished = false

    static func test(html: String, captureSnapshot: Bool = false) async -> (String, Bool, Data?) {
        let tester = HTMLSmokeTester()
        return await tester.run(html: html, captureSnapshot: captureSnapshot)
    }

    /// Extracts a compact verbatim snippet around the JS error line so the model can call html_test(find, replace).
    nonisolated static func extractErrorContext(html: String, errorText: String) -> String {
        guard let re = try? NSRegularExpression(pattern: #"line\s+(\d+)"#, options: [.caseInsensitive]) else { return "" }
        let ns = errorText as NSString
        guard let m = re.firstMatch(in: errorText, range: NSRange(location: 0, length: ns.length)),
              let lineNo = Int(ns.substring(with: m.range(at: 1))), lineNo > 0 else { return "" }
        let lines = html.components(separatedBy: "\n")
        guard !lines.isEmpty else { return "" }

        // WebKit loadHTMLString reports inline <script> error lines relative to the <script> tag (or document-absolute).
        let scriptStart = lines.firstIndex(where: { $0.lowercased().contains("<script") }) ?? 0
        var targetIdx = scriptStart + lineNo - 1
        if targetIdx < 0 || targetIdx >= lines.count {
            targetIdx = min(lines.count - 1, max(0, lineNo - 1))
        }
        let lo = max(0, targetIdx - 4)
        let hi = min(lines.count - 1, targetIdx + 4)
        var snippet = (lo...hi).map { lines[$0] }.joined(separator: "\n")
        if snippet.count > 480 {
            snippet = String(snippet.prefix(480))
        }
        return snippet
    }

    private func run(html: String, captureSnapshot: Bool) async -> (String, Bool, Data?) {
        self.htmlSource = html
        self.captureSnapshot = captureSnapshot
        return await withCheckedContinuation { cont in
            self.continuation = cont
            let cfg = WKWebViewConfiguration()
            cfg.defaultWebpagePreferences.allowsContentJavaScript = true
            cfg.mediaTypesRequiringUserActionForPlayback = .all
            let ucc = cfg.userContentController
            ucc.addUserScript(WKUserScript(source: HTMLJSErrorProbe.scriptSource, injectionTime: .atDocumentStart, forMainFrameOnly: false))
            ucc.add(WeakScriptMessageHandler(self), name: HTMLJSErrorProbe.handlerName)

            #if os(macOS)
            let wv = WKWebView(frame: CGRect(x: 0, y: 0, width: 960, height: 720), configuration: cfg)
            #else
            let wv = WKWebView(frame: CGRect(x: 0, y: 0, width: 390, height: 760), configuration: cfg)
            #endif
            wv.navigationDelegate = self
            self.webView = wv
            wv.loadHTMLString(html, baseURL: nil)

            self.timeoutTask = Task { @MainActor [weak self] in
                try? await Task.sleep(nanoseconds: 2_500_000_000)
                self?.completeWithDOMCheck(timedOut: true)
            }
        }
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.name == HTMLJSErrorProbe.handlerName, let text = message.body as? String else { return }
        if !errors.contains(text) && errors.count < 8 {
            errors.append(text)
        }
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        Task { @MainActor [weak self] in
            // Allow startup scripts, timers, and first rAF ticks to execute.
            try? await Task.sleep(nanoseconds: 350_000_000)
            self?.completeWithDOMCheck(timedOut: false)
        }
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        errors.append("Navigation failed: \(error.localizedDescription)")
        completeWithDOMCheck(timedOut: false)
    }

    private func completeWithDOMCheck(timedOut: Bool) {
        guard !finished else { return }
        finished = true
        timeoutTask?.cancel()
        timeoutTask = nil

        guard let wv = webView else {
            finish(report: "HTML smoke test aborted.", ok: false, snapshot: nil)
            return
        }

        let probeJS = """
        (function() {
          var canvases = document.querySelectorAll('canvas');
          var cInfo = [];
          for (var i = 0; i < canvases.length && i < 3; i++) {
            var r = canvases[i].getBoundingClientRect();
            cInfo.push(Math.round(r.width) + 'x' + Math.round(r.height));
          }
          var btns = document.querySelectorAll('button,[role="button"],input[type="button"]').length;
          var overflowY = (document.documentElement.scrollHeight > window.innerHeight + 12);
          return 'canvas=' + canvases.length + (cInfo.length ? ' (' + cInfo.join(', ') + ')' : '')
               + ', buttons=' + btns + ', overflowY=' + overflowY;
        })();
        """

        wv.evaluateJavaScript(probeJS) { [weak self] result, _ in
            Task { @MainActor in
                guard let self else { return }
                let domSummary = (result as? String) ?? "DOM unavailable"
                let baseReport: String
                if self.errors.isEmpty {
                    let note = timedOut ? " (timeout)" : ""
                    baseReport = "PASS: 0 JS errors after load+350ms\(note). \(domSummary)."
                } else {
                    let list = self.errors.map { "- \($0)" }.joined(separator: "\n")
                    let ctx = Self.extractErrorContext(html: self.htmlSource, errorText: self.errors[0])
                    let ctxBlock = ctx.isEmpty ? "" : "\nCode around error:\n\(ctx)\n"
                    baseReport = "FAIL: \(self.errors.count) JS error(s) detected:\n\(list)\n\(domSummary).\(ctxBlock)Patch only the buggy lines using edit(path=\"latest.html\", edits=[{\"oldText\":\"...\",\"newText\":\"...\"}]) — do NOT rewrite the whole HTML file."
                }
                if self.captureSnapshot, let activeWV = self.webView {
                    activeWV.takeSnapshot(with: nil) { [weak self] image, _ in
                        Task { @MainActor in
                            guard let self else { return }
                            var jpeg: Data? = nil
                            #if os(iOS)
                            if let ui = image { jpeg = ui.jpegData(compressionQuality: 0.85) }
                            #else
                            if let ns = image,
                               let tiff = ns.tiffRepresentation,
                               let rep = NSBitmapImageRep(data: tiff) {
                                jpeg = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.85])
                            }
                            #endif
                            let visNote = jpeg != nil ? " Visual screenshot attached above for layout inspection." : ""
                            self.finish(report: baseReport + visNote, ok: true, snapshot: jpeg)
                        }
                    }
                } else {
                    self.finish(report: baseReport, ok: true, snapshot: nil)
                }
            }
        }
    }

    private func finish(report: String, ok: Bool, snapshot: Data?) {
        if let wv = webView {
            wv.navigationDelegate = nil
            wv.configuration.userContentController.removeScriptMessageHandler(forName: HTMLJSErrorProbe.handlerName)
            wv.stopLoading()
            wv.loadHTMLString("", baseURL: nil)
            webView = nil
        }
        let cont = continuation
        continuation = nil
        cont?.resume(returning: (report, ok, snapshot))
    }
}

/// Full-screen local HTML5 runner (`WKWebView`) for 100% offline playable games & previews
/// (e.g., Tetris HTML). Captures JS runtime errors with a 1-tap "Fix with AI" banner and
/// stops audio/JS cleanly on dismiss so zero background resources linger.
#if os(iOS)
@MainActor
private final class HTMLPreviewViewController: UIViewController, WKScriptMessageHandler {
    private let htmlString: String
    private let onFixWithAI: ((String) -> Void)?
    private let onAskWithSnapshot: ((Data) -> Void)?
    private var webView: WKWebView?
    private var capturedErrors: [String] = []
    private var errorBanner: UIView?
    private var errorLabel: UILabel?

    init(html: String, title: String, onFixWithAI: ((String) -> Void)?, onAskWithSnapshot: ((Data) -> Void)? = nil) {
        self.htmlString = html
        self.onFixWithAI = onFixWithAI
        self.onAskWithSnapshot = onAskWithSnapshot
        super.init(nibName: nil, bundle: nil)
        self.title = title
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError() }

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = UIColor(red: 0.05, green: 0.06, blue: 0.09, alpha: 1.0)

        let navAppearance = UINavigationBarAppearance()
        navAppearance.configureWithOpaqueBackground()
        navAppearance.backgroundColor = UIColor(red: 0.08, green: 0.09, blue: 0.13, alpha: 1.0)
        navAppearance.titleTextAttributes = [.foregroundColor: UIColor.white]
        navigationController?.navigationBar.standardAppearance = navAppearance
        navigationController?.navigationBar.scrollEdgeAppearance = navAppearance
        navigationController?.navigationBar.tintColor = .systemCyan

        let reloadBtn = UIBarButtonItem(
            image: UIImage(systemName: "arrow.clockwise"),
            style: .plain,
            target: self,
            action: #selector(reloadHTML)
        )
        let shareBtn = UIBarButtonItem(
            image: UIImage(systemName: "square.and.arrow.up"),
            style: .plain,
            target: self,
            action: #selector(shareHTML)
        )
        var leftItems = [reloadBtn, shareBtn]
        if onAskWithSnapshot != nil && ModelWeightsManager.hasVisionAdapter() {
            let askBtn = UIBarButtonItem(
                image: UIImage(systemName: "eye"),
                style: .plain,
                target: self,
                action: #selector(askWithSnapshotTapped)
            )
            askBtn.accessibilityLabel = "Ask Qwen4 with Vision screenshot"
            leftItems.append(askBtn)
        }
        navigationItem.leftBarButtonItems = leftItems
        navigationItem.rightBarButtonItem = UIBarButtonItem(
            barButtonSystemItem: .done,
            target: self,
            action: #selector(closePreview)
        )

        let cfg = WKWebViewConfiguration()
        cfg.allowsInlineMediaPlayback = true
        cfg.mediaTypesRequiringUserActionForPlayback = []
        cfg.defaultWebpagePreferences.allowsContentJavaScript = true
        cfg.userContentController.addUserScript(
            WKUserScript(source: HTMLJSErrorProbe.scriptSource, injectionTime: .atDocumentStart, forMainFrameOnly: false)
        )
        cfg.userContentController.add(WeakScriptMessageHandler(self), name: HTMLJSErrorProbe.handlerName)

        let wv = WKWebView(frame: .zero, configuration: cfg)
        wv.translatesAutoresizingMaskIntoConstraints = false
        wv.isOpaque = false
        wv.backgroundColor = view.backgroundColor
        wv.scrollView.backgroundColor = view.backgroundColor
        view.addSubview(wv)
        NSLayoutConstraint.activate([
            wv.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor),
            wv.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            wv.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            wv.bottomAnchor.constraint(equalTo: view.bottomAnchor),
        ])
        self.webView = wv

        setupErrorBanner()
        wv.loadHTMLString(htmlString, baseURL: nil)
    }

    private func setupErrorBanner() {
        let banner = UIView()
        banner.translatesAutoresizingMaskIntoConstraints = false
        banner.backgroundColor = UIColor(red: 0.45, green: 0.08, blue: 0.10, alpha: 0.96)
        banner.layer.cornerRadius = 10
        banner.layer.borderColor = UIColor.systemRed.withAlphaComponent(0.75).cgColor
        banner.layer.borderWidth = 1
        banner.isHidden = true

        let lbl = UILabel()
        lbl.translatesAutoresizingMaskIntoConstraints = false
        lbl.font = .monospacedSystemFont(ofSize: 11, weight: .medium)
        lbl.textColor = .white
        lbl.numberOfLines = 3

        var fixCfg = UIButton.Configuration.filled()
        fixCfg.title = "Fix with AI"
        fixCfg.baseBackgroundColor = .systemOrange
        fixCfg.baseForegroundColor = .black
        fixCfg.cornerStyle = .medium
        fixCfg.contentInsets = NSDirectionalEdgeInsets(top: 5, leading: 10, bottom: 5, trailing: 10)
        fixCfg.titleTextAttributesTransformer = UIConfigurationTextAttributesTransformer { incoming in
            var out = incoming
            out.font = .systemFont(ofSize: 11, weight: .bold)
            return out
        }
        let fixBtn = UIButton(configuration: fixCfg)
        fixBtn.translatesAutoresizingMaskIntoConstraints = false
        fixBtn.addTarget(self, action: #selector(fixWithAITapped), for: .touchUpInside)
        fixBtn.setContentCompressionResistancePriority(.required, for: .horizontal)

        let closeBtn = UIButton(type: .system)
        closeBtn.translatesAutoresizingMaskIntoConstraints = false
        closeBtn.setImage(UIImage(systemName: "xmark"), for: .normal)
        closeBtn.tintColor = UIColor.white.withAlphaComponent(0.8)
        closeBtn.addTarget(self, action: #selector(hideErrorBanner), for: .touchUpInside)

        banner.addSubview(lbl)
        banner.addSubview(fixBtn)
        banner.addSubview(closeBtn)
        view.addSubview(banner)

        NSLayoutConstraint.activate([
            banner.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor, constant: 8),
            banner.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 10),
            banner.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -10),

            lbl.topAnchor.constraint(equalTo: banner.topAnchor, constant: 8),
            lbl.leadingAnchor.constraint(equalTo: banner.leadingAnchor, constant: 10),
            lbl.bottomAnchor.constraint(equalTo: banner.bottomAnchor, constant: -8),
            lbl.trailingAnchor.constraint(equalTo: fixBtn.leadingAnchor, constant: -8),

            fixBtn.centerYAnchor.constraint(equalTo: banner.centerYAnchor),
            fixBtn.trailingAnchor.constraint(equalTo: closeBtn.leadingAnchor, constant: -6),

            closeBtn.centerYAnchor.constraint(equalTo: banner.centerYAnchor),
            closeBtn.trailingAnchor.constraint(equalTo: banner.trailingAnchor, constant: -8),
            closeBtn.widthAnchor.constraint(equalToConstant: 26),
            closeBtn.heightAnchor.constraint(equalToConstant: 26),
        ])

        self.errorBanner = banner
        self.errorLabel = lbl
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.name == HTMLJSErrorProbe.handlerName, let text = message.body as? String else { return }
        if !capturedErrors.contains(text) && capturedErrors.count < 8 {
            capturedErrors.append(text)
        }
        let extra = capturedErrors.count > 1 ? " (+\(capturedErrors.count - 1) more)" : ""
        errorLabel?.text = "⚠️ JS Error\(extra): \(capturedErrors[0])"
        errorBanner?.isHidden = false
    }

    @objc private func hideErrorBanner() {
        errorBanner?.isHidden = true
    }

    @objc private func fixWithAITapped() {
        let report = capturedErrors.map { "- \($0)" }.joined(separator: "\n")
        let callback = onFixWithAI
        teardownWebView()
        dismiss(animated: true) {
            callback?(report)
        }
    }

    @objc private func askWithSnapshotTapped() {
        guard let wv = webView, let callback = onAskWithSnapshot else { return }
        wv.takeSnapshot(with: nil) { [weak self] image, _ in
            guard let self, let ui = image, let jpeg = ui.jpegData(compressionQuality: 0.88) else { return }
            Task { @MainActor in
                self.teardownWebView()
                self.dismiss(animated: true) {
                    callback(jpeg)
                }
            }
        }
    }

    @objc private func reloadHTML() {
        capturedErrors.removeAll()
        errorBanner?.isHidden = true
        webView?.loadHTMLString(htmlString, baseURL: nil)
    }

    @objc private func shareHTML() {
        let name = (title?.lowercased().hasSuffix(".html") == true) ? title : nil
        InAppHTMLSharePresenter.share(html: htmlString, suggestedFilename: name, from: self)
    }

    @objc private func closePreview() {
        teardownWebView()
        dismiss(animated: true)
    }

    override func viewDidDisappear(_ animated: Bool) {
        super.viewDidDisappear(animated)
        if isBeingDismissed || navigationController?.isBeingDismissed == true {
            teardownWebView()
        }
    }

    private func teardownWebView() {
        guard let wv = webView else { return }
        wv.configuration.userContentController.removeScriptMessageHandler(forName: HTMLJSErrorProbe.handlerName)
        wv.stopLoading()
        wv.loadHTMLString("", baseURL: nil)
        wv.removeFromSuperview()
        webView = nil
    }
}
#endif

@MainActor
private enum InAppHTMLPreviewPresenter {
    static var onWillPresent: (() -> Void)? = nil
    static var onFixWithAI: ((String) -> Void)? = nil
    static var onAskWithSnapshot: ((Data) -> Void)? = nil

    static func present(html: String, title: String = "Local HTML Runner") {
        onWillPresent?()
        #if os(iOS)
        guard let scene = UIApplication.shared.connectedScenes
            .compactMap({ $0 as? UIWindowScene })
            .first(where: { $0.activationState == .foregroundActive }),
              let root = scene.windows.first(where: { $0.isKeyWindow })?.rootViewController
                ?? scene.windows.first?.rootViewController else {
            return
        }
        var top = root
        while let next = top.presentedViewController {
            if next is UINavigationController, (next as? UINavigationController)?.topViewController is HTMLPreviewViewController {
                next.dismiss(animated: false)
                break
            }
            top = next
        }
        let vc = HTMLPreviewViewController(html: html, title: title, onFixWithAI: onFixWithAI, onAskWithSnapshot: onAskWithSnapshot)
        let nav = UINavigationController(rootViewController: vc)
        nav.modalPresentationStyle = .fullScreen
        top.present(nav, animated: true)
        #elseif os(macOS)
        MacHTMLPreviewBridge.present(html: html, title: title, onFixWithAI: onFixWithAI, onAskWithSnapshot: onAskWithSnapshot)
        #endif
    }
}

/// Shares generated HTML as a real `.html` file via the native Share Sheet (iOS) or Save Panel (macOS).
@MainActor
private enum InAppHTMLSharePresenter {
    #if os(iOS)
    static func share(html: String, suggestedFilename: String? = nil, from presenter: UIViewController? = nil) {
        let filename = resolvedFilename(html: html, suggested: suggestedFilename)
        let fileURL = FileManager.default.temporaryDirectory.appendingPathComponent(filename)
        do {
            try Data(html.utf8).write(to: fileURL, options: .atomic)
        } catch {
            return
        }

        let targetVC: UIViewController? = {
            if let presenter { return presenter }
            guard let scene = UIApplication.shared.connectedScenes
                .compactMap({ $0 as? UIWindowScene })
                .first(where: { $0.activationState == .foregroundActive }),
                  let root = scene.windows.first(where: { $0.isKeyWindow })?.rootViewController
                    ?? scene.windows.first?.rootViewController else {
                return nil
            }
            var top = root
            while let next = top.presentedViewController {
                top = next
            }
            return top
        }()

        guard let vc = targetVC else { return }
        let activity = UIActivityViewController(activityItems: [fileURL], applicationActivities: nil)
        if let pop = activity.popoverPresentationController {
            pop.sourceView = vc.view
            pop.sourceRect = CGRect(x: vc.view.bounds.midX, y: vc.view.bounds.midY, width: 1, height: 1)
            pop.permittedArrowDirections = []
        }
        vc.present(activity, animated: true)
    }
    #elseif os(macOS)
    static func share(html: String, suggestedFilename: String? = nil) {
        let filename = resolvedFilename(html: html, suggested: suggestedFilename)
        MacHTMLPreviewBridge.saveOrShare(html: html, suggestedFilename: filename)
    }
    #endif

    private static func resolvedFilename(html: String, suggested: String?) -> String {
        if let s = suggested?.trimmingCharacters(in: .whitespacesAndNewlines), !s.isEmpty {
            let clean = slug(s.replacingOccurrences(of: ".html", with: "", options: .caseInsensitive)
                .replacingOccurrences(of: ".htm", with: "", options: .caseInsensitive))
            if !clean.isEmpty { return "\(clean).html" }
        }
        if let re = try? NSRegularExpression(pattern: #"<title[^>]*>([^<]{1,48})</title>"#, options: [.caseInsensitive]) {
            let ns = html as NSString
            if let m = re.firstMatch(in: html, range: NSRange(location: 0, length: min(ns.length, 2048))) {
                let rawTitle = ns.substring(with: m.range(at: 1))
                let clean = slug(rawTitle)
                if !clean.isEmpty { return "\(clean).html" }
            }
        }
        return "anemll-forge.html"
    }

    private static func slug(_ raw: String) -> String {
        let lower = raw.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        var out = ""
        var prevDash = false
        for ch in lower {
            if ch.isASCII && (ch.isLetter || ch.isNumber) {
                out.append(ch)
                prevDash = false
            } else if !prevDash && !out.isEmpty {
                out.append("-")
                prevDash = true
            }
            if out.count >= 36 { break }
        }
        while out.hasSuffix("-") { out.removeLast() }
        return out
    }
}

struct HybridChatView: View {
    @StateObject private var vm = HybridChatViewModel()
    @StateObject private var weightsMgr = ModelWeightsManager()
    @StateObject private var server = AnemllServerController()
    #if os(iOS)
    @Environment(\.verticalSizeClass) private var verticalSizeClass
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    #endif
    @Environment(\.scenePhase) private var scenePhase
    @FocusState private var isInputFocused: Bool
    @State private var userScrolledUp: Bool = false
    @State private var photoPickerItems: [PhotosPickerItem] = []
    @State private var showPhotoLibraryPicker: Bool = false
    @State private var showImageFileImporter: Bool = false
    @State private var showCameraCapture: Bool = false
    @State private var showCameraPermissionAlert: Bool = false
    @State private var cameraPermissionMessage: String = "Camera access is required to take a photo. Enable Camera for Anemll Forge in Settings."
    @State private var showVisionAvailablePrompt: Bool = false
    @State private var hasShownVisionPromptThisSession: Bool = false

    private static let visionPromptDontShowAgainKey = "q4_vision_prompt_dont_show_again"

    private func maybePromptVisionAdapter() {
        guard !hasShownVisionPromptThisSession else { return }
        guard !UserDefaults.standard.bool(forKey: Self.visionPromptDontShowAgainKey) else { return }
        guard vm.isLoaded && !vm.isLoading else { return }
        guard ModelWeightsManager.hasAllRequiredWeights() else { return }
        guard !ModelWeightsManager.hasVisionAdapter() else { return }
        guard !vm.showWeightsSheet && !weightsMgr.isDownloading && !server.isServerMode else { return }
        hasShownVisionPromptThisSession = true
        showVisionAvailablePrompt = true
    }

    private func presentCameraIfAvailable() {
        #if os(iOS)
        guard UIImagePickerController.isSourceTypeAvailable(.camera) else {
            cameraPermissionMessage = "No camera is available on this device."
            showCameraPermissionAlert = true
            return
        }
        #else
        guard AVCaptureDevice.default(for: .video) != nil else {
            cameraPermissionMessage = "No camera is connected to this Mac."
            showCameraPermissionAlert = true
            return
        }
        #endif
        vm.unlockPinnedCacheForExternalUI()
        showCameraCapture = true
    }

    private func requestCameraAndPresent() {
        #if os(iOS)
        isInputFocused = false
        guard UIImagePickerController.isSourceTypeAvailable(.camera) else {
            cameraPermissionMessage = "No camera is available on this device."
            showCameraPermissionAlert = true
            return
        }
        #endif
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            presentCameraIfAvailable()
        case .notDetermined:
            Task {
                let granted = await AVCaptureDevice.requestAccess(for: .video)
                await MainActor.run {
                    if granted {
                        presentCameraIfAvailable()
                    } else {
                        cameraPermissionMessage = "Camera permission was denied. Enable Camera access for Anemll Forge in Settings to take photos."
                        showCameraPermissionAlert = true
                    }
                }
            }
        case .denied, .restricted:
            cameraPermissionMessage = "Camera access is disabled for Anemll Forge. Open Settings to allow Camera access."
            showCameraPermissionAlert = true
        @unknown default:
            cameraPermissionMessage = "Camera access is unavailable. Check Settings."
            showCameraPermissionAlert = true
        }
    }
    @ScaledMetric(relativeTo: .body) private var compactUserFont: CGFloat = 15
    @ScaledMetric(relativeTo: .body) private var wideUserFont: CGFloat = 18
    @ScaledMetric(relativeTo: .body) private var compactInputFont: CGFloat = 16
    @ScaledMetric(relativeTo: .body) private var wideInputFont: CGFloat = 20

    #if os(iOS)
    private var isLandscape: Bool { verticalSizeClass == .compact }
    private var isCompactPortrait: Bool { horizontalSizeClass == .compact && !isLandscape }
    private var hideChromeForKeyboard: Bool { isInputFocused && (isCompactPortrait || isLandscape) }
    #else
    private var isLandscape: Bool { false }
    private var isCompactPortrait: Bool { false }
    private var hideChromeForKeyboard: Bool { false }
    #endif

    private static func build2KPrefillPrompt() -> String {
        var sections: [String] = []
        sections.append("Below is a multi-module mobile LLM inference telemetry and architecture log for an on-device 56.4B sparse MoE runtime. Read the entire log carefully and answer the questions at the very end.\n")
        for i in 1...12 {
            let layerKind = (i % 4 == 0) ? "QSA Sparse Attention (top-k block selection, 16 query heads, 2 KV heads, head_dim=256)" : "Gated DeltaNet Recurrent Layer (32 value heads, conv1d kernel=4, FP32 state)"
            let bw = String(format: "%.2f", 2.60 + Double(i % 5) * 0.08)
            let hit = 86 + (i % 8)
            var sec = """
            [Section \(i): Pipeline Stage \(i) — \(layerKind)]
            Subsystem notes: During token generation with speculative verification (batch T=6), layer \(i) routes each token across 256 IQ2/IQ3 experts (top-8 active) plus one dense shared expert with sigmoid gating. The ClassLRU device cache maintains resident hot expert slabs in unified Metal memory while cold misses stream via 12-thread 16 KiB page-aligned F_NOCACHE pread at \(bw) GB/s with \(hit)% cache hit rate. Hyper-connection mixing applies low-rank projections across 4 residual streams before and after each block, and Engram per-layer embeddings inject hashed n-gram table lookups from lazy SSD storage. Memory footprint remains bounded under 5.6 GB while fused gate+up+SwiGLU and down+reduce Metal kernels avoid intermediate DRAM round-trips and keep sustained thermals in the fair band.
            """
            if i == 8 {
                sec += "\nCRITICAL TELEMETRY CHECKPOINT: Verification passkey is FORGE-A20-9472 and the peak measured 4K single-pass SSD prefill rate was 732 tok/s.\n"
            }
            sections.append(sec)
        }
        sections.append("\nQuestions (answer concisely in 3 bullet points):\n1. What is the exact verification passkey hidden in Section 8?\n2. What was the peak measured 4K single-pass SSD prefill rate reported in that checkpoint?\n3. Summarize in one sentence how the runtime prevents intermediate MoE DRAM round-trips.")
        return sections.joined(separator: "\n")
    }

    private static func build4KPrefillPrompt() -> String {
        var sections: [String] = []
        sections.append("Below is a multi-module mobile LLM inference telemetry and architecture log for an on-device 35B sparse MoE runtime. Read the entire log carefully and answer the questions at the very end.\n")
        for i in 1...18 {
            let layerKind = (i % 4 == 0) ? "QSA Sparse Attention (16 query heads, 2 KV heads, head_dim=256, Metal 4 NAX FlashAttention)" : "Gated DeltaNet Recurrent Layer (32 value heads, conv1d kernel=4, Chunk-16 WY MMA)"
            let bw = String(format: "%.2f", 2.60 + Double(i % 5) * 0.08)
            let hit = 88 + (i % 8)
            var sec = """
            [Section \(i): Pipeline Stage \(i) — \(layerKind)]
            Subsystem notes: During speculative verification (batch T=6), layer \(i) routes each token across 256 IQ2/IQ3 experts (top-8 active) plus one dense shared expert with sigmoid gating. The ClassLRU device cache keeps resident hot expert slabs in unified Metal memory while cold misses stream via 8-lane 16 KiB page-aligned F_NOCACHE pread at \(bw) GB/s with \(hit)% cache hit rate. Hyper-connection mixing applies low-rank Q8 projections across 4 residual streams before and after each block, and Engram per-layer embeddings inject hashed n-gram table lookups from zero-footprint mmap SSD storage. Memory footprint stays bounded while fused gate+up+SwiGLU and down+reduce Metal 4 NAX kernels avoid intermediate DRAM round-trips and keep sustained thermals nominal.
            """
            if i == 13 {
                sec += "\nCRITICAL TELEMETRY CHECKPOINT: Verification passkey is FORGE-NAX-4096 and the target 4K single-pass Metal 4 NAX prefill rate is 600 tok/s.\n"
            }
            sections.append(sec)
        }
        sections.append("\nQuestions (answer concisely in 3 bullet points):\n1. What is the exact verification passkey hidden in Section 13?\n2. What is the target 4K single-pass Metal 4 NAX prefill rate reported in that checkpoint?\n3. Summarize in one sentence how the runtime avoids intermediate MoE DRAM round-trips.")
        return sections.joined(separator: "\n")
    }

    private static func build8KPrefillPrompt() -> String {
        var sections: [String] = []
        sections.append("Below is an extended multi-module mobile LLM inference telemetry and architecture log for an on-device 56.4B sparse MoE runtime. Read all sections carefully and answer the questions at the very end.\n")
        for i in 1...38 {
            let layerKind = (i % 4 == 0) ? "QSA Sparse Attention (16 query heads, 2 KV heads, head_dim=256, Metal 4 NAX FlashAttention)" : "Gated DeltaNet Recurrent Layer (32 value heads, conv1d kernel=4, Chunk-16 WY MMA)"
            let bw = String(format: "%.2f", 2.60 + Double(i % 5) * 0.08)
            let hit = 88 + (i % 8)
            var sec = """
            [Section \(i): Pipeline Stage \(i) — \(layerKind)]
            Subsystem notes: During speculative verification (batch T=6), layer \(i) routes each token across 256 IQ2/IQ3 experts (top-8 active) plus one dense shared expert with sigmoid gating. The ClassLRU device cache keeps resident hot expert slabs in unified Metal memory while cold misses stream via 8-lane 16 KiB page-aligned F_NOCACHE pread at \(bw) GB/s with \(hit)% cache hit rate. Hyper-connection mixing applies low-rank Q8 projections across 4 residual streams before and after each block, and Engram per-layer embeddings inject hashed n-gram table lookups from zero-footprint mmap SSD storage. Memory footprint stays bounded while fused gate+up+SwiGLU and down+reduce Metal 4 NAX kernels avoid intermediate DRAM round-trips and keep sustained thermals nominal.
            """
            if i == 14 {
                sec += "\nCRITICAL TELEMETRY CHECKPOINT: Verification passkey is FORGE-NAX-8192 and the target 8K multi-chunk Metal 4 NAX prefill rate is 550 tok/s.\n"
            }
            sections.append(sec)
        }
        sections.append("\nQuestions (answer concisely in 3 bullet points):\n1. What is the exact verification passkey hidden in Section 14?\n2. What is the target 8K multi-chunk Metal 4 NAX prefill rate reported in that checkpoint?\n3. Summarize in one sentence how the runtime avoids intermediate MoE DRAM round-trips.")
        return sections.joined(separator: "\n")
    }

    #if os(macOS)
    private static let platformTetrisAgentPrompt = "Make a playable single-file HTML5 Tetris game for desktop macOS (100vh, no scroll, clean centered layout) with standard keyboard controls (Left/Right arrows to move, Up arrow or Z/X to rotate, Down arrow for soft drop, Space for hard drop, P to pause, R to restart) and no on-screen touch buttons. Include ghost piece preview, next piece preview, score/level/lines HUD, and a compact keyboard legend. After writing the ```html block (auto-saved to latest.html), call html_test() and edit latest.html to fix any JS errors."
    #else
    private static let platformTetrisAgentPrompt = "Make a playable single-file HTML5 Tetris game for iPhone portrait (100dvh, no scroll) with wide bottom touch buttons (Left/drop on left, Rotate/right on right). With ghost preview and next piece preview. After writing the ```html block (auto-saved to latest.html), call html_test() and edit latest.html to fix any JS errors."
    #endif

    private var activeAgentPresets: [(title: String, prompt: String, display: String?)] {
        #if os(macOS)
        let deviceInfoPreset: (String, String, String?) = (
            "⚡ Mac Info",
            "Check my Mac's current local time, battery/power level, thermal state, and available RAM using the ios tool, and summarize in 2 concise lines.",
            nil
        )
        #else
        let deviceInfoPreset: (String, String, String?) = (
            "⚡ Phone Info",
            "Check my iPhone's current local time, battery level, thermal state, and available RAM using the ios tool, and summarize in 2 concise lines.",
            nil
        )
        #endif
        var list: [(title: String, prompt: String, display: String?)] = [
            ("🌐 AI Tech News", "Fetch today's top 10 technical AI news from Hacker News and Hugging Face (trending models and daily papers) using the web news tool, and present a numbered Top 10 list tagged with [HN], [HF Model], or [HF Paper], with a concise 1-sentence technical summary and clickable [Source](url) link for each.", nil),
            ("☀️ Weather", "Check the live weather and 3-day forecast for San Francisco using the web weather tool and present it in a clean summary.", nil),
            deviceInfoPreset,
        ]
        if vm.agentCodingTools {
            list.append(("🎮 Tetris HTML", HybridChatView.platformTetrisAgentPrompt, nil))
        }
        list.append(("📝 Local Note", "Save a brief note in MEMORY.md recording that I prefer concise technical answers, then confirm what was saved.", nil))
        return list
    }

    private let presets: [(title: String, prompt: String, display: String?)] = [
        ("C11 SPSC Ring", "Write a concise, clean C11 lock-free single-producer single-consumer (SPSC) ring buffer with power-of-two capacity using stdatomic.h. Include init, push, pop, and brief comments.", nil),
        ("Tetris HTML", hybridTetrisShortcut, nil),
        ("2K Prefill", HybridChatView.build2KPrefillPrompt(), "[2K Prefill Test (~2,048 tokens)] Recall hidden passkey from Section 8 + summarize MoE fusion."),
        ("4K Prefill", HybridChatView.build4KPrefillPrompt(), "[4K Prefill Test (~4,150 tokens)] Recall hidden passkey FORGE-NAX-4096 from Section 13 + summarize MoE fusion."),
        ("8K Prefill", HybridChatView.build8KPrefillPrompt(), "[8K Prefill Test (~8,100 tokens)] Recall hidden passkey FORGE-NAX-8192 from Section 14 across 2×4K chunks."),
        ("Explain Qwen4 MoE", "In 4 bullet points, explain how Qwen4-35B-A3B combines Gated DeltaNet, Sparse Attention, MoE experts, and Engram n-gram tables.", nil),
        ("Swift Metal Kernel", "Write a minimal Metal compute shader that computes RMSNorm over a 2048-element float vector using simd_sum.", nil),
    ]

    var body: some View {
        if !ModelWeightsManager.isSupportedIphoneChip {
            VStack(spacing: 18) {
                Image(systemName: "cpu")
                    .font(.system(size: 52))
                    .foregroundColor(.orange)
                Text("Anemll Forge")
                    .font(.system(size: 26, weight: .bold, design: .rounded))
                    .foregroundColor(.white)
                let hw = HardwareProfile.current()
                Text(hw.unsupportedChipTitle)
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundColor(.orange)
                Text(hw.unsupportedChipDetail)
                    .font(.system(size: 13, design: .monospaced))
                    .foregroundColor(.gray)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 28)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color.black.ignoresSafeArea())
            .preferredColorScheme(.dark)
        } else if !ModelWeightsManager.isSupportedIOSVersion {
            VStack(spacing: 18) {
                Image(systemName: "arrow.down.circle")
                    .font(.system(size: 52))
                    .foregroundColor(.orange)
                Text("Anemll Forge")
                    .font(.system(size: 26, weight: .bold, design: .rounded))
                    .foregroundColor(.white)
                Text("iOS \(ModelWeightsManager.minimumSupportedIOSLabel) or Later Required")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundColor(.orange)
                Text("CoreAI ANE Mode-2 bundles require iOS \(ModelWeightsManager.minimumSupportedIOSLabel) or later on \(ModelWeightsManager.detectedDeviceArch).\nEarlier runtimes may fail during on-device ANE compilation.\n\nDetected: iOS \(ModelWeightsManager.detectedIOSVersion) · \(ModelWeightsManager.detectedDeviceArch)\n\nPlease update in Settings → General → Software Update.")
                    .font(.system(size: 13, design: .monospaced))
                    .foregroundColor(.gray)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 28)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color.black.ignoresSafeArea())
            .preferredColorScheme(.dark)
        } else {
        VStack(spacing: 0) {
            // Top HUD Header (slides away cleanly while typing on compact portrait / short landscape so chat gets full height)
            if !hideChromeForKeyboard {
            VStack(alignment: .leading, spacing: (isLandscape || isCompactPortrait) ? 5 : 6) {
                let aneActive = vm.aneBundlesLoaded > 0 || vm.aneShExpActive
                let pureMetalNax = vm.isLoaded && !aneActive && vm.gpuDecodeShared && vm.aneGdnLayers == 0
                let aneBadgeDetail: String = {
                    if vm.aneGdnLayers > 0 {
                        if vm.aneShExpAdaptive { return "\(vm.aneGdnLayers)L+Auto" }
                        return vm.aneShExpActive ? "\(vm.aneGdnLayers)L+40Sh" : "\(vm.aneGdnLayers)L"
                    }
                    return vm.aneShExpAdaptive ? "AutoSh" : "40Sh"
                }()
                let isPreloadingExperts = vm.isLoading && vm.loadProgress != nil
                let aneBadgeText = vm.isLoading
                    ? (isPreloadingExperts ? "LOADING RAM" : "LOADING")
                    : (aneActive
                       ? "ANE \(vm.aneArch) \(aneBadgeDetail)"
                       : (pureMetalNax ? "NAX \(vm.aneArch) 40L" : "ANE OFF"))
                let aneBadgeBg: Color = vm.isLoading
                    ? Color.yellow.opacity(0.25)
                    : ((aneActive || pureMetalNax) ? Color.green.opacity(0.28) : Color.red.opacity(0.32))
                let aneBadgeFg: Color = vm.isLoading ? .yellow : ((aneActive || pureMetalNax) ? .green : .red)

                if isCompactPortrait {
                    // Portrait iPhone (17 Pro / 18 Pro Max):
                    // Row 1 = Anemll Forge ⓘ
                    // Row 2 = Context · ANE · Weights · Reset (one-by-one) ... ⚙️ at the end
                    // Row 3 = Status line
                    HStack(spacing: 6) {
                        Button(action: {
                            isInputFocused = false
                            vm.showAboutSheet = true
                        }) {
                            HStack(spacing: 4) {
                                Text("Anemll Forge")
                                    .font(.system(size: 16, weight: .bold, design: .rounded))
                                    .foregroundColor(.white)
                                    .lineLimit(1)
                                    .fixedSize(horizontal: true, vertical: false)
                                Image(systemName: "info.circle")
                                    .font(.system(size: 12, weight: .semibold))
                                    .foregroundColor(.cyan.opacity(0.9))
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)

                        Spacer(minLength: 0)
                    }

                    HStack(spacing: 5) {
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 5) {
                                Button(action: {
                                    isInputFocused = false
                                    vm.showRamSheet = true
                                }) {
                                    let badge = "\(vm.maxContextLabel)·\(vm.thinkingLevel.shortBadge) ▾"
                                    Label(badge, systemImage: "slider.horizontal.3")
                                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                        .lineLimit(1)
                                        .fixedSize(horizontal: true, vertical: false)
                                        .padding(.horizontal, 7)
                                        .frame(height: 27)
                                        .background(vm.thinkingLevel == .off ? Color.orange.opacity(0.28) : Color.indigo.opacity(0.48))
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 8)
                                                .stroke(vm.thinkingLevel == .off ? Color.orange.opacity(0.55) : Color.cyan.opacity(0.5), lineWidth: 0.8)
                                        )
                                        .foregroundColor(vm.thinkingLevel == .off ? Color(red: 1.0, green: 0.72, blue: 0.30) : .cyan)
                                        .cornerRadius(8)
                                        .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                                .disabled(vm.isGenerating)

                                Button(action: {
                                    isInputFocused = false
                                    vm.showRamSheet = true
                                }) {
                                    HStack(spacing: 4) {
                                        Circle()
                                            .fill(aneBadgeFg)
                                            .frame(width: 5.5, height: 5.5)
                                        Text(aneBadgeText)
                                            .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                                            .lineLimit(1)
                                            .fixedSize(horizontal: true, vertical: false)
                                    }
                                    .padding(.horizontal, 7)
                                    .frame(height: 27)
                                    .background(aneBadgeBg)
                                    .foregroundColor(aneBadgeFg)
                                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(aneBadgeFg.opacity(0.42), lineWidth: 0.8))
                                    .cornerRadius(8)
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                                .disabled(vm.isGenerating)

                                Button(action: {
                                    isInputFocused = false
                                    weightsMgr.refreshLocalStatus()
                                    vm.showWeightsSheet = true
                                }) {
                                    Label("Weights", systemImage: weightsMgr.allRequiredReady ? "checkmark.icloud" : "icloud.and.arrow.down")
                                        .font(.system(size: 11.5, weight: .semibold))
                                        .lineLimit(1)
                                        .fixedSize(horizontal: true, vertical: false)
                                        .padding(.horizontal, 7)
                                        .frame(height: 27)
                                        .background(weightsMgr.allRequiredReady ? Color.white.opacity(0.16) : Color.blue.opacity(0.75))
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 8)
                                                .stroke(Color.white.opacity(0.22), lineWidth: 0.8)
                                        )
                                        .foregroundColor(.white)
                                        .cornerRadius(8)
                                        .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                                .disabled(vm.isGenerating)

                                Button(action: {
                                    isInputFocused = false
                                    vm.resetChat()
                                }) {
                                    Label("Reset", systemImage: "arrow.counterclockwise")
                                        .font(.system(size: 11.5, weight: .semibold))
                                        .lineLimit(1)
                                        .fixedSize(horizontal: true, vertical: false)
                                        .padding(.horizontal, 7)
                                        .frame(height: 27)
                                        .background(Color.white.opacity(0.16))
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 8)
                                                .stroke(Color.white.opacity(0.22), lineWidth: 0.8)
                                        )
                                        .foregroundColor(.white)
                                        .cornerRadius(8)
                                        .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                                .disabled(vm.isGenerating || !vm.isLoaded)
                            }
                        }

                        Button(action: {
                            isInputFocused = false
                            vm.showRamSheet = true
                        }) {
                            Image(systemName: "gearshape.fill")
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundColor(.white.opacity(0.9))
                                .frame(width: 27, height: 27)
                                .background(Color.white.opacity(0.14))
                                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.22), lineWidth: 0.8))
                                .cornerRadius(8)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Settings")
                        .disabled(vm.isGenerating)
                    }

                    Button(action: {
                        isInputFocused = false
                        vm.showRamSheet = true
                    }) {
                        HStack(spacing: 4) {
                            if vm.isLoading || vm.isPrefilling {
                                ProgressView()
                                    .progressViewStyle(.circular)
                                    .tint(.yellow)
                                    .scaleEffect(0.65)
                                    .frame(width: 12, height: 12)
                            }
                            Text(vm.statusText)
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundColor((!vm.isLoaded || vm.isPrefilling) ? .yellow : (vm.isGenerating ? .cyan : .green))
                                .lineLimit(1)
                                .truncationMode(.tail)
                            Spacer(minLength: 0)
                        }
                    }
                    .buttonStyle(.plain)
                    .disabled(vm.isGenerating)
                } else {
                    HStack(spacing: 6) {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 6) {
                                Button(action: {
                                    isInputFocused = false
                                    vm.showAboutSheet = true
                                }) {
                                    HStack(spacing: 4) {
                                        Text("Anemll Forge")
                                            .font(.system(size: isLandscape ? 13 : 15, weight: .bold, design: .rounded))
                                            .foregroundColor(.white)
                                            .lineLimit(1)
                                            .fixedSize(horizontal: true, vertical: false)
                                        Image(systemName: "info.circle")
                                            .font(.system(size: isLandscape ? 10 : 11, weight: .semibold))
                                            .foregroundColor(.cyan.opacity(0.85))
                                    }
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                                Button(action: {
                                    isInputFocused = false
                                    vm.showRamSheet = true
                                }) {
                                    HStack(spacing: 4) {
                                        Circle()
                                            .fill(aneBadgeFg)
                                            .frame(width: 5.5, height: 5.5)
                                        Text(aneBadgeText)
                                            .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                                            .lineLimit(1)
                                            .fixedSize(horizontal: true, vertical: false)
                                    }
                                    .padding(.horizontal, 7)
                                    .frame(height: 22)
                                    .background(aneBadgeBg)
                                    .foregroundColor(aneBadgeFg)
                                    .overlay(RoundedRectangle(cornerRadius: 6).stroke(aneBadgeFg.opacity(0.42), lineWidth: 0.7))
                                    .cornerRadius(6)
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                                .disabled(vm.isGenerating)
                                Button(action: {
                                    isInputFocused = false
                                    vm.showRamSheet = true
                                }) {
                                    Image(systemName: "gearshape.fill")
                                        .font(.system(size: isLandscape ? 11 : 12, weight: .semibold))
                                        .foregroundColor(.white.opacity(0.88))
                                        .frame(width: 22, height: 22)
                                        .background(Color.white.opacity(0.12))
                                        .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.white.opacity(0.22), lineWidth: 0.7))
                                        .cornerRadius(6)
                                        .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                                .accessibilityLabel("Settings")
                                .disabled(vm.isGenerating)
                                if server.isServerMode {
                                    Button(action: { server.exitServerMode() }) {
                                        HStack(spacing: 4) {
                                            Circle()
                                                .fill(server.isListening ? Color.green : Color.orange)
                                                .frame(width: 6, height: 6)
                                            Text("SERVER :\(String(server.port))")
                                                .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                                        }
                                        .padding(.horizontal, 7)
                                        .frame(height: 22)
                                        .background((server.isListening ? Color.green : Color.orange).opacity(0.20))
                                        .foregroundColor(server.isListening ? .green : .orange)
                                        .overlay(RoundedRectangle(cornerRadius: 6).stroke((server.isListening ? Color.green : Color.orange).opacity(0.45), lineWidth: 0.7))
                                        .cornerRadius(6)
                                    }
                                    .buttonStyle(.plain)
                                }
                            }
                            Button(action: {
                                isInputFocused = false
                                vm.showRamSheet = true
                            }) {
                                HStack(spacing: 5) {
                                    if vm.isLoading || vm.isPrefilling {
                                        ProgressView()
                                            .progressViewStyle(.circular)
                                            .tint(.yellow)
                                            .scaleEffect(0.65)
                                            .frame(width: 12, height: 12)
                                    }
                                    Text(vm.statusText)
                                        .font(.system(size: isLandscape ? 10 : 11, design: .monospaced))
                                        .foregroundColor((!vm.isLoaded || vm.isPrefilling) ? .yellow : (vm.isGenerating ? .cyan : .green))
                                        .lineLimit(1)
                                }
                            }
                            .buttonStyle(.plain)
                            .disabled(vm.isGenerating)
                        }
                        Spacer(minLength: 4)
                        Button(action: {
                            isInputFocused = false
                            vm.showRamSheet = true
                        }) {
                            let badge = "\(vm.maxContextLabel)·\(vm.thinkingLevel.shortBadge) ▾"
                            Label(badge, systemImage: "slider.horizontal.3")
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                .lineLimit(1)
                                .fixedSize(horizontal: true, vertical: false)
                                .padding(.horizontal, isLandscape ? 7 : 8)
                                .padding(.vertical, isLandscape ? 5 : 6)
                                .background(vm.thinkingLevel == .off ? Color.orange.opacity(0.24) : Color.indigo.opacity(0.42))
                                .foregroundColor(vm.thinkingLevel == .off ? .orange : .cyan)
                                .cornerRadius(8)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .disabled(vm.isGenerating)

                        Button(action: {
                            isInputFocused = false
                            weightsMgr.refreshLocalStatus()
                            vm.showWeightsSheet = true
                        }) {
                            Label("Weights", systemImage: weightsMgr.allRequiredReady ? "checkmark.icloud" : "icloud.and.arrow.down")
                                .font(.system(size: 12, weight: .semibold))
                                .lineLimit(1)
                                .fixedSize(horizontal: true, vertical: false)
                                .padding(.horizontal, isLandscape ? 8 : 9)
                                .padding(.vertical, isLandscape ? 5 : 6)
                                .background(weightsMgr.allRequiredReady ? Color.white.opacity(0.12) : Color.blue.opacity(0.65))
                                .foregroundColor(.white)
                                .cornerRadius(8)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .disabled(vm.isGenerating)

                        Button(action: {
                            isInputFocused = false
                            vm.resetChat()
                        }) {
                            Label("Reset", systemImage: "arrow.counterclockwise")
                                .font(.system(size: 12, weight: .semibold))
                                .lineLimit(1)
                                .fixedSize(horizontal: true, vertical: false)
                                .padding(.horizontal, isLandscape ? 8 : 9)
                                .padding(.vertical, isLandscape ? 5 : 6)
                                .background(Color.white.opacity(0.12))
                                .foregroundColor(.white)
                                .cornerRadius(8)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .disabled(vm.isGenerating || !vm.isLoaded)
                    }
                }

                // Live Telemetry Strip (toggleable in Settings; tight single scrollable row on narrow portrait iPhone)
                if vm.showTelemetryBar {
                let valSz: CGFloat = isLandscape ? 14 : (isCompactPortrait ? 14 : 17)
                let valSzSm: CGFloat = isLandscape ? 14 : (isCompactPortrait ? 14 : 16)
                let lblSz: CGFloat = (isLandscape || isCompactPortrait) ? 9.5 : 10
                let thermValSz: CGFloat = isLandscape ? 11 : (isCompactPortrait ? 12.5 : 13)
                let decodeTile = metricPill(
                    vm.isGenerating || vm.decodeTps == 0 ? "Decode" : "Avg t/s",
                    String(format: "%.1f", vm.decodeTps),
                    .cyan,
                    valSize: valSz,
                    labelSize: lblSz,
                    scrollable: isCompactPortrait
                )
                let prefillTile = metricPill(
                    vm.isPrefilling ? "Prefill ●" : "Prefill",
                    vm.prefillTps >= 100
                        ? String(format: "%.0f", vm.prefillTps)
                        : String(format: "%.1f", vm.prefillTps),
                    vm.prefillTps > 0 || vm.isPrefilling ? .yellow : .gray,
                    valSize: valSzSm,
                    labelSize: lblSz,
                    scrollable: isCompactPortrait
                )
                let ctxTile = metricPill(
                    "Ctx",
                    vm.currentCtxPos >= 1000
                        ? String(format: "%.1fK", Double(vm.currentCtxPos) / 1000.0)
                        : "\(vm.currentCtxPos)",
                    vm.currentCtxPos == 0
                        ? .gray
                        : (Double(vm.currentCtxPos) >= Double(vm.maxContextTokens) * 0.80 ? .orange : .teal),
                    valSize: valSzSm,
                    labelSize: lblSz,
                    scrollable: isCompactPortrait
                )
                let isLpm = ProcessInfo.processInfo.isLowPowerModeEnabled
                let thermText = isLpm ? "\(vm.thermal)·LPM" : vm.thermal
                let thermColor: Color = vm.thermal == "nominal"
                    ? (isLpm ? .yellow : .green)
                    : (vm.thermal == "fair" ? .yellow : (vm.thermal == "serious" ? .orange : .red))
                let thermTile = metricPill(
                    "Temp",
                    thermText,
                    thermColor,
                    valSize: thermValSz,
                    labelSize: lblSz,
                    scrollable: isCompactPortrait
                )
                let ramTile = Button(action: { vm.showRamSheet = true }) {
                    metricPill(
                        "RAM ▾",
                        String(format: "%.2f", vm.ramGB),
                        .orange,
                        valSize: valSz,
                        labelSize: lblSz,
                        scrollable: isCompactPortrait
                    )
                }
                .buttonStyle(.plain)
                .disabled(vm.isGenerating)
                let cacheTile = metricPill(
                    "Cache",
                    String(format: "%.0f%%", vm.slruHitPct),
                    .purple,
                    valSize: isLandscape ? 13 : (isCompactPortrait ? 14 : 16),
                    labelSize: lblSz,
                    scrollable: isCompactPortrait
                )
                let mtpTile = metricPill(
                    "MTP5",
                    String(format: "%.2f", vm.mtpTokPerCyc),
                    .mint,
                    valSize: valSz,
                    labelSize: lblSz,
                    scrollable: isCompactPortrait
                )
                let aneShColor: Color = vm.aneShExpActive ? .red : .green
                let aneTile = metricPill(
                    "ANE",
                    vm.aneCalls >= 1000
                        ? String(format: "%.1fk", Double(vm.aneCalls) / 1000.0)
                        : "\(vm.aneCalls)",
                    vm.aneCalls > 0 ? aneShColor : (vm.isGenerating ? .red : .gray),
                    valSize: valSzSm,
                    labelSize: lblSz,
                    labelColor: vm.isLoaded ? aneShColor : .gray,
                    scrollable: isCompactPortrait
                )

                if isCompactPortrait {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 4) {
                            decodeTile
                            prefillTile
                            ctxTile
                            thermTile
                            ramTile
                            cacheTile
                            mtpTile
                            aneTile
                        }
                    }
                } else {
                    HStack(spacing: 3) {
                        decodeTile
                        prefillTile
                        ctxTile
                        thermTile
                        ramTile
                        cacheTile
                        mtpTile
                        aneTile
                    }
                }
                if vm.isPrefilling && vm.prefillTotalTokens > 0 {
                    let frac = min(1.0, max(0.0, Double(vm.prefillDoneTokens) / Double(max(1, vm.prefillTotalTokens))))
                    HStack(spacing: 8) {
                        ProgressView(value: frac)
                            .progressViewStyle(.linear)
                            .tint(.yellow)
                        let pct = Int((frac * 100.0).rounded())
                        let chunkNote = vm.prefillTotalChunks > 1 ? " · c\(vm.prefillChunkIndex)/\(vm.prefillTotalChunks)" : ""
                        let tpsNote = vm.prefillTps > 0
                            ? (vm.prefillTps >= 100 ? String(format: " · %.0f t/s", vm.prefillTps) : String(format: " · %.1f t/s", vm.prefillTps))
                            : ""
                        Text("\(vm.prefillDoneTokens)/\(vm.prefillTotalTokens) (\(pct)%)\(tpsNote)\(chunkNote)")
                            .font(.system(size: 10, weight: .semibold, design: .monospaced))
                            .foregroundColor(.yellow)
                            .fixedSize(horizontal: true, vertical: false)
                    }
                    .padding(.top, 2)
                }
                }
            }
            .padding(.horizontal, isCompactPortrait ? 10 : 12)
            .padding(.vertical, isLandscape ? 5 : (isCompactPortrait ? 7 : 10))
            .background(
                Color(red: 0.08, green: 0.09, blue: 0.12)
                    .onTapGesture { isInputFocused = false }
            )
            .transition(.move(edge: .top).combined(with: .opacity))

            Divider().background(Color.white.opacity(0.15))
            }

            if let recompileMsg = vm.coreAiRecompileNotice {
                HStack(spacing: 10) {
                    Image(systemName: "cpu.fill")
                        .foregroundColor(.cyan)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("CoreAI ANE Cache Recompile")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundColor(.cyan)
                        Text(recompileMsg)
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundColor(.white.opacity(0.88))
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 4)
                    Button(action: { vm.coreAiRecompileNotice = nil }) {
                        Image(systemName: "xmark")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(.gray)
                            .padding(4)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(Color.cyan.opacity(0.15))
            }

            if let folderErr = vm.folderAccessError {
                HStack(spacing: 10) {
                    Image(systemName: "folder.badge.questionmark")
                        .foregroundColor(.orange)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Weights folder access required")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundColor(.orange)
                        Text(folderErr)
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundColor(.white.opacity(0.85))
                            .lineLimit(2)
                    }
                    Spacer(minLength: 4)
                    #if os(macOS)
                    Button {
                        if let chosen = PlatformApp.chooseDirectory(
                            initialURL: ModelWeightsManager.documentsDir,
                            prompt: "Grant Access to Weights Folder"
                        ) {
                            weightsMgr.setCustomWeightsFolder(chosen) {
                                vm.folderAccessError = nil
                                vm.unloadEngine()
                                if ModelWeightsManager.hasAllRequiredWeights() {
                                    vm.boot()
                                }
                            }
                        }
                    } label: {
                        Text("Grant Access…")
                            .font(.system(size: 11, weight: .bold))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 6)
                            .background(Color.orange)
                            .foregroundColor(.black)
                            .cornerRadius(7)
                    }
                    #endif
                    Button(action: { vm.folderAccessError = nil }) {
                        Image(systemName: "xmark")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(.gray)
                            .padding(4)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(Color.orange.opacity(0.16))
            }

            if let cacheErr = vm.coreAiCacheError {
                HStack(spacing: 10) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundColor(.orange)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("CoreAI ANE cache needs rebuild")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundColor(.orange)
                        Text(cacheErr)
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundColor(.white.opacity(0.8))
                            .lineLimit(2)
                    }
                    Spacer(minLength: 4)
                    Button(action: { vm.rebuildAneCacheAndReboot() }) {
                        Text(vm.isRebuildingCache ? "Rebuilding..." : "Clear & Rebuild")
                            .font(.system(size: 11, weight: .bold))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 6)
                            .background(Color.orange)
                            .foregroundColor(.black)
                            .cornerRadius(7)
                    }
                    .disabled(vm.isGenerating || vm.isRebuildingCache)
                    Button(action: { vm.coreAiCacheError = nil }) {
                        Image(systemName: "xmark")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(.gray)
                            .padding(4)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(Color.orange.opacity(0.16))
            }

            if server.isServerMode {
                ServerModeDashboardView(vm: vm, server: server)
            } else {
            // Preset Demo Chips (Agent quick chips appear first when Agent Mode is active; toggleable in Settings & hidden while typing on compact screens)
            if vm.showQuickPrompts && !hideChromeForKeyboard {
            ScrollView(.horizontal, showsIndicators: false) {
                let chipCompact = isLandscape || isCompactPortrait
                HStack(spacing: chipCompact ? 8 : 10) {
                    if vm.agentModeEnabled {
                        ForEach(activeAgentPresets, id: \.title) { preset in
                            Button(action: { vm.send(preset.prompt, displayText: preset.display) }) {
                                Text(preset.title)
                                    .font(.system(size: chipCompact ? 14 : 18, weight: .semibold))
                                    .padding(.horizontal, chipCompact ? 12 : 16)
                                    .padding(.vertical, chipCompact ? 7 : 11)
                                    .background(Color.purple.opacity(0.36))
                                    .overlay(RoundedRectangle(cornerRadius: chipCompact ? 15 : 20).stroke(Color.cyan.opacity(0.45), lineWidth: 1))
                                    .foregroundColor(.white)
                                    .cornerRadius(chipCompact ? 15 : 20)
                            }
                            .disabled(!vm.isLoaded || vm.isGenerating)
                        }
                    }
                    ForEach(presets, id: \.title) { preset in
                        Button(action: { vm.send(preset.prompt, displayText: preset.display) }) {
                            Text(preset.title)
                                .font(.system(size: chipCompact ? 14 : 20, weight: .semibold))
                                .padding(.horizontal, chipCompact ? 12 : 18)
                                .padding(.vertical, chipCompact ? 7 : 12)
                                .background(Color.blue.opacity(0.28))
                                .foregroundColor(.white)
                                .cornerRadius(chipCompact ? 15 : 20)
                        }
                        .disabled(!vm.isLoaded || vm.isGenerating)
                    }
                }
                .padding(.horizontal, chipCompact ? 10 : 12)
                .padding(.vertical, isLandscape ? 5 : (isCompactPortrait ? 7 : 10))
            }
            .background(Color(red: 0.06, green: 0.07, blue: 0.09))
            .transition(.move(edge: .top).combined(with: .opacity))
            }

            // Chat Transcript (smooth auto-scroll + effortless manual scroll-up!)
            ScrollViewReader { proxy in
                ZStack(alignment: .bottomTrailing) {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 12) {
                            if vm.messages.isEmpty {
                                VStack(spacing: 10) {
                                    Text("Anemll Forge · Qwen4-35B-A3B")
                                        .font(.system(size: 17, weight: .bold, design: .rounded))
                                        .foregroundColor(.white)
                                    Text("CoreAI ANE Mode-\(ModelWeightsManager.aneBondedMode) INT8 · Metal 4 NAX MoE · \(vm.maxContextLabel) QSA · SSD Engram\nDecode shared experts on \(vm.decodeSharedLabel)")
                                        .font(.system(size: 12))
                                        .foregroundColor(.gray)
                                        .multilineTextAlignment(.center)
                                        .padding(.horizontal, 24)
                                    if vm.isLoading {
                                        EmptyView()
                                    } else if !vm.isLoaded && weightsMgr.allRequiredReady {
                                        Button(action: { vm.boot() }) {
                                            Label("Compile & Load CoreAI ANE Engine", systemImage: "arrow.clockwise.circle.fill")
                                                .font(.system(size: 15, weight: .semibold))
                                                .padding(.horizontal, 18)
                                                .padding(.vertical, 12)
                                                .background(Color.green.opacity(0.85))
                                                .foregroundColor(.white)
                                                .cornerRadius(12)
                                        }
                                        .padding(.top, 12)
                                    } else if !weightsMgr.allRequiredReady {
                                        VStack(spacing: 8) {
                                            Text("\(ModelWeightsManager.detectedChipDisplayName) (\(ModelWeightsManager.detectedDeviceArch)) Verified · Ready to Download")
                                                .font(.system(size: 12, weight: .medium, design: .monospaced))
                                                .foregroundColor(.green)
                                            Button(action: { vm.showWeightsSheet = true }) {
                                                Label("Download Model from Hugging Face (~28.4 GB)", systemImage: "icloud.and.arrow.down.fill")
                                                    .font(.system(size: 15, weight: .semibold))
                                                    .padding(.horizontal, 18)
                                                    .padding(.vertical, 12)
                                                    .background(Color.blue)
                                                    .foregroundColor(.white)
                                                    .cornerRadius(12)
                                            }
                                        }
                                        .padding(.top, 12)
                                    }
                                }
                                .frame(maxWidth: .infinity)
                                .padding(.top, 48)
                            }

                            ForEach(vm.messages) { msg in
                                VStack(alignment: msg.isUser ? .trailing : .leading, spacing: 4) {
                                    if msg.isUser {
                                        VStack(alignment: .trailing, spacing: 6) {
                                            if !msg.attachedImages.isEmpty {
                                                HStack(spacing: 6) {
                                                    ForEach(Array(msg.attachedImages.enumerated()), id: \.offset) { _, imgData in
                                                        if let img = platformSwiftUIImage(from: imgData) {
                                                            img
                                                                .resizable()
                                                                .scaledToFill()
                                                                .frame(width: 110, height: 110)
                                                                .clipShape(RoundedRectangle(cornerRadius: 10))
                                                                .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.cyan.opacity(0.45), lineWidth: 1))
                                                        }
                                                    }
                                                }
                                            }
                                            Text(msg.text)
                                                .font(.system(size: isCompactPortrait ? compactUserFont : wideUserFont, weight: .medium))
                                                .foregroundColor(.white)
                                                .textSelection(.enabled)
                                                .padding(.horizontal, isCompactPortrait ? 12 : 14)
                                                .padding(.vertical, isCompactPortrait ? 9 : 14)
                                                .background(Color.blue.opacity(0.45))
                                                .cornerRadius(isCompactPortrait ? 12 : 14)
                                        }
                                    } else {
                                        let isMsgStreaming = vm.isGenerating && (msg.id == vm.messages.last?.id)
                                        AssistantBubbleView(msg: msg, isStreaming: isMsgStreaming, onApproveTool: { approved in
                                            vm.resolveToolApproval(approved)
                                        })
                                    }
                                    if !msg.statsLine.isEmpty {
                                        Text(msg.statsLine)
                                            .font(.system(size: 10, design: .monospaced))
                                            .foregroundColor(msg.statsLine.contains("Max tokens") ? .orange : .gray)
                                            .padding(.horizontal, 4)
                                    }
                                    if !msg.isUser && msg.id == vm.messages.last?.id && !vm.isGenerating && msg.statsLine.contains("Max tokens") {
                                        Button(action: {
                                            vm.send(
                                                "Continue right where you left off without repeating earlier text.",
                                                displayText: "Continue"
                                            )
                                        }) {
                                            Label("Continue (Max tokens reached)", systemImage: "arrow.right.circle.fill")
                                                .font(.system(size: 12, weight: .semibold))
                                                .padding(.horizontal, 12)
                                                .padding(.vertical, 6)
                                                .background(Color.orange.opacity(0.22))
                                                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.orange.opacity(0.65), lineWidth: 1))
                                                .foregroundColor(.orange)
                                                .cornerRadius(8)
                                        }
                                        .buttonStyle(.plain)
                                        .padding(.top, 2)
                                    }
                                }
                                .frame(maxWidth: .infinity, alignment: msg.isUser ? .trailing : .leading)
                                .id(msg.id)
                            }
                            Color.clear
                                .frame(height: 2)
                                .id("chatBottom")
                                .onAppear { userScrolledUp = false }
                        }
                        .padding(isCompactPortrait ? 10 : 12)
                    }
                    .background(Color.black)
                    .platformInteractiveKeyboardDismiss()
                    .simultaneousGesture(
                        DragGesture(minimumDistance: 6).onChanged { val in
                            // Downward drag pulls earlier messages down -> user is scrolling UP!
                            if val.translation.height > 10 {
                                userScrolledUp = true
                            }
                        }
                    )
                    .contentShape(Rectangle())
                    .onTapGesture { isInputFocused = false }
                    .onChange(of: vm.messages.count) { _, _ in
                        userScrolledUp = false
                        withAnimation(.easeOut(duration: 0.18)) {
                            proxy.scrollTo("chatBottom", anchor: .bottom)
                        }
                    }
                    .onScrollGeometryChange(for: CGFloat.self) { geometry in
                        geometry.contentSize.height
                    } action: { oldHeight, newHeight in
                        if newHeight > oldHeight && !userScrolledUp {
                            DispatchQueue.main.async {
                                var tx = Transaction()
                                tx.disablesAnimations = true
                                withTransaction(tx) {
                                    proxy.scrollTo("chatBottom", anchor: .bottom)
                                }
                            }
                        }
                    }

                    if vm.isLoading {
                        ZStack {
                            Color.black.opacity(0.68)
                            VStack(spacing: 12) {
                                HStack(spacing: 10) {
                                    ProgressView()
                                        .tint(.yellow)
                                    Text(vm.isPreparingAneCache ? "Preparing CoreAI ANE Cache" : (vm.loadProgress != nil ? "Loading Model Weights into RAM" : "Loading Qwen4-35B-A3B Engine"))
                                        .font(.system(size: 15, weight: .bold, design: .rounded))
                                        .foregroundColor(.yellow)
                                }

                                if let prog = vm.loadProgress {
                                    VStack(spacing: 6) {
                                        ProgressView(value: prog)
                                            .tint(.cyan)
                                        HStack {
                                            Text(String(format: "%.0f%%", prog * 100.0))
                                                .font(.system(size: 12, weight: .bold, design: .monospaced))
                                                .foregroundColor(.cyan)
                                            Spacer()
                                            Text(String(format: "%ds · RAM %.2f GB", vm.loadElapsedSec, vm.ramGB))
                                                .font(.system(size: 11, design: .monospaced))
                                                .foregroundColor(.gray)
                                        }
                                    }
                                    .frame(maxWidth: 420)
                                } else {
                                    Text(String(format: "%ds elapsed · RAM %.2f GB", vm.loadElapsedSec, vm.ramGB))
                                        .font(.system(size: 11, design: .monospaced))
                                        .foregroundColor(.gray)
                                }

                                if !vm.loadStageDetail.isEmpty {
                                    Text(vm.loadStageDetail)
                                        .font(.system(size: 12, weight: .medium, design: .monospaced))
                                        .foregroundColor(.white)
                                        .multilineTextAlignment(.center)
                                }

                                Text(vm.statusText)
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundColor(.white.opacity(0.78))
                                    .multilineTextAlignment(.center)
                                    .lineLimit(3)

                                #if os(macOS)
                                Text("Weights folder: \(ModelWeightsManager.documentsDir.path)\nZero-copy mmap MoE active — weights stream lazily into macOS OS cache and stay warm across restarts.")
                                    .font(.system(size: 11))
                                    .foregroundColor(.gray)
                                    .multilineTextAlignment(.center)
                                #else
                                Text("First-time ANE compilation caches binaries on \(ModelWeightsManager.detectedChipDisplayName) (~30–60s). Keep Anemll Forge open — future launches take < 0.5s.")
                                    .font(.system(size: 11))
                                    .foregroundColor(.gray)
                                    .multilineTextAlignment(.center)
                                #endif

                                Button(action: { vm.cancelLoading() }) {
                                    Label("Cancel Loading", systemImage: "xmark.circle.fill")
                                        .font(.system(size: 13, weight: .semibold))
                                        .padding(.horizontal, 16)
                                        .padding(.vertical, 8)
                                        .background(Color.red.opacity(0.22))
                                        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.red.opacity(0.6), lineWidth: 1))
                                        .foregroundColor(.red)
                                        .cornerRadius(10)
                                }
                                .buttonStyle(.plain)
                                .padding(.top, 4)
                            }
                            .padding(.horizontal, 24)
                            .padding(.vertical, 20)
                            .frame(maxWidth: 500)
                            .background(Color(red: 0.10, green: 0.11, blue: 0.15).opacity(0.96))
                            .overlay(
                                RoundedRectangle(cornerRadius: 16)
                                    .stroke(Color.yellow.opacity(0.45), lineWidth: 1.2)
                            )
                            .cornerRadius(16)
                            .shadow(color: .black.opacity(0.55), radius: 18)
                            .padding(.horizontal, 24)
                        }
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .transition(.opacity)
                    } else if !vm.isLoaded && !vm.messages.isEmpty && weightsMgr.allRequiredReady {
                        Button(action: { vm.boot() }) {
                            Label("Load Engine", systemImage: "play.circle.fill")
                                .font(.system(size: 13, weight: .semibold))
                                .padding(.horizontal, 14)
                                .padding(.vertical, 8)
                                .background(Color.green.opacity(0.88))
                                .foregroundColor(.white)
                                .clipShape(Capsule())
                                .shadow(radius: 4)
                        }
                        .buttonStyle(.plain)
                        .padding(.trailing, 14)
                        .padding(.bottom, 12)
                        .transition(.opacity)
                    } else if userScrolledUp {
                        Button(action: {
                            userScrolledUp = false
                            withAnimation(.easeOut(duration: 0.22)) {
                                proxy.scrollTo("chatBottom", anchor: .bottom)
                            }
                        }) {
                            Label("Latest", systemImage: "arrow.down.circle.fill")
                                .font(.system(size: 12, weight: .semibold))
                                .padding(.horizontal, 12)
                                .padding(.vertical, 7)
                                .background(Color.blue.opacity(0.88))
                                .foregroundColor(.white)
                                .clipShape(Capsule())
                                .shadow(radius: 4)
                        }
                        .padding(.trailing, 14)
                        .padding(.bottom, 12)
                        .transition(.opacity)
                    }
                }
            }

            Divider().background(Color.white.opacity(0.15))

            // Pending image attachment strip (CoreAI ANE Vision)
            if !vm.pendingImages.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(Array(vm.pendingImages.enumerated()), id: \.offset) { idx, imgData in
                            ZStack(alignment: .topTrailing) {
                                if let img = platformSwiftUIImage(from: imgData) {
                                    img
                                        .resizable()
                                        .scaledToFill()
                                        .frame(width: 54, height: 54)
                                        .clipShape(RoundedRectangle(cornerRadius: 9))
                                        .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.cyan.opacity(0.6), lineWidth: 1))
                                }
                                Button(action: { vm.removePendingImage(at: idx) }) {
                                    Image(systemName: "xmark.circle.fill")
                                        .font(.system(size: 16))
                                        .foregroundColor(.white)
                                        .background(Circle().fill(Color.black.opacity(0.75)))
                                }
                                .buttonStyle(.plain)
                                .offset(x: 4, y: -4)
                            }
                        }
                        Text("ANE Vision")
                            .font(.system(size: 11, weight: .semibold, design: .rounded))
                            .foregroundColor(.cyan)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(Color.cyan.opacity(0.14))
                            .cornerRadius(8)
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                }
                .background(Color(red: 0.08, green: 0.09, blue: 0.12))
            }

            // Input Bar (generous typing field on compact portrait iPhones; wide layout on Duo, landscape & macOS)
            let compactBar = isLandscape || isCompactPortrait
            let iconOnlyAgent = isCompactPortrait && isInputFocused
            HStack(spacing: compactBar ? 7 : 10) {
                #if os(iOS)
                if isInputFocused {
                    Button(action: { isInputFocused = false }) {
                        Image(systemName: "keyboard.chevron.compact.down")
                            .font(.system(size: compactBar ? 18 : 28))
                            .foregroundColor(.gray)
                            .frame(width: compactBar ? 34 : nil, height: compactBar ? 34 : nil)
                            .padding(compactBar ? 2 : 10)
                            .background(Color.white.opacity(0.08))
                            .cornerRadius(10)
                    }
                    .buttonStyle(.plain)
                }
                #endif

                // Paperclip image attachment button (CoreAI ANE Vision — works in Chat & Agent modes)
                if vm.isVisionInstalled {
                    let hasPendingImages = !vm.pendingImages.isEmpty
                    Menu {
                        Button {
                            requestCameraAndPresent()
                        } label: {
                            Label("Take Photo", systemImage: "camera")
                        }
                        Button {
                            #if os(iOS)
                            isInputFocused = false
                            #endif
                            showImageFileImporter = true
                        } label: {
                            Label("Choose Image File...", systemImage: "folder")
                        }
                        #if os(iOS)
                        Button {
                            isInputFocused = false
                            showPhotoLibraryPicker = true
                        } label: {
                            Label("Photo Library", systemImage: "photo.on.rectangle")
                        }
                        #endif
                        Button {
                            #if os(iOS)
                            if let uiImg = UIPasteboard.general.image,
                               let jpeg = uiImg.jpegData(compressionQuality: 0.92) {
                                vm.attachImageData(jpeg)
                            }
                            #else
                            let pb = NSPasteboard.general
                            if let tiff = pb.data(forType: .tiff),
                               let rep = NSBitmapImageRep(data: tiff),
                               let png = rep.representation(using: .png, properties: [:]) {
                                vm.attachImageData(png)
                            } else if let png = pb.data(forType: .png) {
                                vm.attachImageData(png)
                            }
                            #endif
                        } label: {
                            Label("Paste Image", systemImage: "doc.on.clipboard")
                        }
                    } label: {
                        HStack(spacing: 3) {
                            Image(systemName: "paperclip")
                                .font(.system(size: compactBar ? 15 : 18, weight: .semibold))
                            if hasPendingImages {
                                Text("\(vm.pendingImages.count)")
                                    .font(.system(size: 11, weight: .bold, design: .rounded))
                            }
                        }
                        .foregroundColor(hasPendingImages ? .cyan : .cyan.opacity(0.85))
                        .padding(.horizontal, compactBar ? 8 : 10)
                        .padding(.vertical, compactBar ? 9 : 12)
                        .background(hasPendingImages ? Color.cyan.opacity(0.22) : Color.white.opacity(0.08))
                        .overlay(
                            RoundedRectangle(cornerRadius: compactBar ? 10 : 12)
                                .stroke(hasPendingImages ? Color.cyan.opacity(0.75) : Color.white.opacity(0.15), lineWidth: 1)
                        )
                        .cornerRadius(compactBar ? 10 : 12)
                    }
                    .menuStyle(.borderlessButton)
                    .fixedSize(horizontal: true, vertical: false)
                    .disabled(vm.isGenerating || !vm.isLoaded)
                }

                Button(action: {
                    #if os(iOS)
                    isInputFocused = false
                    #endif
                    vm.toggleAgentMode()
                }) {
                    HStack(spacing: 4) {
                        Image(systemName: "sparkles")
                            .font(.system(size: compactBar ? 14 : 16, weight: .bold))
                        if !iconOnlyAgent {
                            Text("Agent")
                                .font(.system(size: compactBar ? 12 : 14, weight: .bold, design: .rounded))
                                .lineLimit(1)
                        }
                    }
                    .padding(.horizontal, iconOnlyAgent ? 10 : (compactBar ? 9 : 11))
                    .padding(.vertical, compactBar ? 9 : 12)
                    .background(vm.agentModeEnabled ? Color.purple.opacity(0.55) : Color.white.opacity(0.08))
                    .overlay(
                        RoundedRectangle(cornerRadius: compactBar ? 10 : 12)
                            .stroke(vm.agentModeEnabled ? Color.cyan.opacity(0.8) : Color.white.opacity(0.15), lineWidth: 1)
                    )
                    .foregroundColor(vm.agentModeEnabled ? .cyan : .gray)
                    .cornerRadius(compactBar ? 10 : 12)
                    .fixedSize(horizontal: true, vertical: false)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(vm.isGenerating)

                if vm.hasSavedHTML {
                    Button(action: {
                        #if os(iOS)
                        isInputFocused = false
                        #endif
                        _ = vm.openLatestGeneratedHTML()
                    }) {
                        HStack(spacing: 4) {
                            Image(systemName: "play.fill")
                                .font(.system(size: compactBar ? 12 : 13, weight: .bold))
                            if !iconOnlyAgent {
                                Text(compactBar ? "HTML" : "Run HTML")
                                    .font(.system(size: compactBar ? 12 : 13.5, weight: .bold, design: .rounded))
                                    .lineLimit(1)
                            }
                        }
                        .padding(.horizontal, iconOnlyAgent ? 10 : (compactBar ? 9 : 11))
                        .padding(.vertical, compactBar ? 9 : 12)
                        .background(Color.green.opacity(0.28))
                        .overlay(
                            RoundedRectangle(cornerRadius: compactBar ? 10 : 12)
                                .stroke(Color.green.opacity(0.75), lineWidth: 1)
                        )
                        .foregroundColor(.green)
                        .cornerRadius(compactBar ? 10 : 12)
                        .fixedSize(horizontal: true, vertical: false)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .help("Open latest.html in the built-in HTML runner")
                }

                #if os(macOS)
                let wideAgentPlaceholder = "Ask Qwen4 Agent (web, macOS, notes)..."
                #else
                let wideAgentPlaceholder = "Ask Qwen4 Agent (web, iOS, notes)..."
                #endif
                let inputField = TextField(
                    isCompactPortrait
                        ? (vm.agentModeEnabled ? "Ask Qwen4 Agent..." : "Ask Qwen4...")
                        : (vm.agentModeEnabled ? wideAgentPlaceholder : "Ask Qwen4-35B-A3B..."),
                    text: $vm.inputText,
                    axis: .vertical
                )
                    .focused($isInputFocused)
                    .lineLimit(1...(isLandscape ? 2 : 4))
                    .font(.system(size: min(compactBar ? compactInputFont : wideInputFont, 26)))
                    .foregroundColor(.white)
                    .padding(.horizontal, compactBar ? 11 : 14)
                    .padding(.vertical, compactBar ? 9 : 14)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.white.opacity(0.10))
                    .cornerRadius(compactBar ? 11 : 14)
                    .layoutPriority(1)
                    .disabled(!vm.isLoaded || vm.isGenerating)

                #if os(macOS)
                inputField
                    .textFieldStyle(.plain)
                    .onKeyPress(.return, phases: .down) { press in
                        guard !press.modifiers.contains(.shift) else { return .ignored }
                        if vm.isLoaded && !vm.isGenerating && (!vm.inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !vm.pendingImages.isEmpty) {
                            vm.send()
                            return .handled
                        }
                        return .handled
                    }
                #else
                inputField
                    .onTapGesture {
                        if vm.isLoaded && !vm.isGenerating { isInputFocused = true }
                    }
                #endif

                if vm.isGenerating {
                    Button(action: { vm.stop() }) {
                        Image(systemName: "stop.circle.fill")
                            .font(.system(size: compactBar ? 34 : 44))
                            .foregroundColor(.red)
                    }
                    .buttonStyle(.plain)
                } else {
                    let canSend = vm.isLoaded && (!vm.inputText.trimmingCharacters(in: .whitespaces).isEmpty || !vm.pendingImages.isEmpty)
                    Button(action: {
                        #if os(iOS)
                        isInputFocused = false
                        #endif
                        vm.send()
                    }) {
                        Image(systemName: "arrow.up.circle.fill")
                            .font(.system(size: compactBar ? 34 : 44))
                            .foregroundColor(canSend ? .blue : .gray)
                    }
                    .buttonStyle(.plain)
                    .disabled(!canSend)
                }
            }
            .padding(.horizontal, compactBar ? 9 : 12)
            .padding(.vertical, compactBar ? 8 : 12)
            .background(Color(red: 0.08, green: 0.09, blue: 0.12))
            }
        }
        .animation(.easeInOut(duration: 0.20), value: hideChromeForKeyboard)
        .preferredColorScheme(.dark)
        .environment(\.openURL, OpenURLAction { url in
            if let gmailId = GmailOAuthHelper.extractGmailMessageId(from: url),
               GmailConnector.shared.isConnected {
                vm.openGmailMessage(id: gmailId)
                return .handled
            }
            if let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https" {
                vm.unlockPinnedCacheForExternalUI()
                InAppSafariPresenter.present(url)
                return .handled
            }
            return .systemAction
        })
        #if os(iOS)
        .photosPicker(
            isPresented: $showPhotoLibraryPicker,
            selection: $photoPickerItems,
            maxSelectionCount: 4,
            matching: .images
        )
        #endif
        .onChange(of: photoPickerItems) { _, newItems in
            guard !newItems.isEmpty else { return }
            let picked = newItems
            photoPickerItems = []
            Task {
                for item in picked {
                    if let data = try? await item.loadTransferable(type: Data.self) {
                        await MainActor.run { vm.attachImageData(data) }
                    }
                }
            }
        }
        .fileImporter(
            isPresented: $showImageFileImporter,
            allowedContentTypes: [.image],
            allowsMultipleSelection: true
        ) { result in
            if case .success(let urls) = result {
                for url in urls.prefix(4) {
                    let scoped = url.startAccessingSecurityScopedResource()
                    defer { if scoped { url.stopAccessingSecurityScopedResource() } }
                    if let data = try? Data(contentsOf: url) {
                        vm.attachImageData(data)
                    }
                }
            }
        }
        #if os(iOS)
        .fullScreenCover(isPresented: $showCameraCapture) {
            IOSCameraCaptureSheet(
                onCapture: { data in
                    vm.attachImageData(data)
                    showCameraCapture = false
                },
                onCancel: {
                    showCameraCapture = false
                }
            )
            .ignoresSafeArea()
        }
        #else
        .sheet(isPresented: $showCameraCapture) {
            MacCameraCaptureSheet(
                onCapture: { data in
                    vm.attachImageData(data)
                    showCameraCapture = false
                },
                onCancel: {
                    showCameraCapture = false
                }
            )
        }
        #endif
        .alert("Camera Permission Required", isPresented: $showCameraPermissionAlert) {
            Button("Open Settings") {
                #if os(iOS)
                if let url = URL(string: UIApplication.openSettingsURLString) {
                    UIApplication.shared.open(url)
                }
                #else
                if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera") {
                    NSWorkspace.shared.open(url)
                }
                #endif
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text(cameraPermissionMessage)
        }
        .onChange(of: scenePhase) { _, newPhase in
            if newPhase == .background {
                vm.savePersistedChat()
                vm.trimColdCacheForBackground()
            } else if newPhase == .inactive {
                vm.savePersistedChat()
            } else if newPhase == .active {
                AgentTaskScheduler.shared.checkDueTasks()
            }
        }
        .onAppear {
            server.bind(viewModel: vm)
            Task { @MainActor in
                let purgedIncompatible = await weightsMgr.checkAndPurgeIncompatible27_2BundlesIfNeeded()
                weightsMgr.refreshLocalStatus()
                let launchArgs = ProcessInfo.processInfo.arguments
                let env = ProcessInfo.processInfo.environment
                if launchArgs.contains("-server") || env["ANEMLL_SERVER_MODE"] == "1" {
                    let envPort = env["ANEMLL_SERVER_PORT"].flatMap(Int.init)
                    let argPort: Int? = {
                        if let pi = launchArgs.firstIndex(of: "-server_port"), pi + 1 < launchArgs.count {
                            return Int(launchArgs[pi + 1])
                        }
                        return nil
                    }()
                    let lanOverride: Bool? = {
                        if let v = env["ANEMLL_SERVER_LAN"] { return v != "0" }
                        if launchArgs.contains("-server_lan") { return true }
                        return nil
                    }()
                    if envPort != nil || argPort != nil || lanOverride != nil {
                        server.updateConfig(
                            port: envPort ?? argPort ?? server.port,
                            allowLan: lanOverride ?? server.allowLanAccess
                        )
                    }
                    server.enterServerMode(viewModel: vm)
                } else if server.isServerMode {
                    // Auto-resume Server Mode with retained LAN / Prevent Sleep / Port settings across relaunches
                    server.enterServerMode(viewModel: vm)
                }
                if purgedIncompatible {
                    vm.statusText = "Cleared iOS 27.2 ANE bundles & CoreAI/Metal caches — download the '27.0' branch model"
                    vm.showWeightsSheet = true
                } else {
                    vm.boot()
                }
            }
        }
        .sheet(isPresented: $vm.showWeightsSheet, onDismiss: {
            weightsMgr.refreshLocalStatus()
            vm.refreshVisionState()
            if !vm.isLoaded && !vm.isLoading && ModelWeightsManager.hasAllRequiredWeights() {
                vm.boot()
            }
        }) {
            ModelDownloaderSheet(
                mgr: weightsMgr,
                onReadyToBoot: { vm.boot() },
                onUnloadEngine: { vm.unloadEngine() },
                onVisionUpdated: { vm.refreshVisionState() }
            )
        }
        .onChange(of: vm.isLoaded) { _, loaded in
            if loaded {
                Task { @MainActor in
                    try? await Task.sleep(nanoseconds: 450_000_000)
                    maybePromptVisionAdapter()
                }
            }
        }
        .alert("Vision Adapter Available", isPresented: $showVisionAvailablePrompt) {
            Button("Download (~450 MB)") {
                vm.showWeightsSheet = true
                weightsMgr.downloadVisionAdapter {
                    vm.refreshVisionState()
                    vm.showWeightsSheet = false
                }
            }
            Button("Don't Show Again") {
                UserDefaults.standard.set(true, forKey: Self.visionPromptDontShowAgainKey)
            }
            Button("Skip", role: .cancel) {}
        } message: {
            Text("Download the optional CoreAI ANE Vision Adapter (~450 MB) to analyze photos, camera shots, screenshots, and web pages 100% on-device. CoreAI will compile its Neural Engine cache right after download.")
        }
        .sheet(isPresented: $vm.showRamSheet) {
            RamBudgetSheet(vm: vm, weightsMgr: weightsMgr, server: server)
        }
        .sheet(isPresented: $vm.showAboutSheet) {
            AboutAnemllForgeSheet(vm: vm)
        }
        .sheet(item: $vm.presentedGmailMessage) { msg in
            GmailReaderSheet(
                message: msg,
                onOpenExternalURL: { url in
                    vm.unlockPinnedCacheForExternalUI()
                    #if os(iOS)
                    if url.scheme?.lowercased() == "http" || url.scheme?.lowercased() == "https" {
                        InAppSafariPresenter.present(url)
                    } else {
                        UIApplication.shared.open(url)
                    }
                    #else
                    NSWorkspace.shared.open(url)
                    #endif
                }
            )
        }
        }
    }

    private func metricPill(_ label: String, _ val: String, _ color: Color, valSize: CGFloat = 20, labelSize: CGFloat = 11, labelColor: Color = .gray, scrollable: Bool = false) -> some View {
        VStack(alignment: .leading, spacing: (isLandscape || scrollable) ? 1 : 2) {
            Text(label)
                .font(.system(size: labelSize, weight: .semibold))
                .foregroundColor(labelColor)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
            Text(val)
                .font(.system(size: valSize, weight: .bold, design: .monospaced))
                .foregroundColor(color)
                .lineLimit(1)
                .minimumScaleFactor(0.6)
        }
        .frame(minWidth: scrollable ? 56 : nil, maxWidth: scrollable ? nil : .infinity, alignment: .leading)
        .fixedSize(horizontal: scrollable, vertical: false)
        .padding(.horizontal, scrollable ? 7 : (isLandscape ? 5 : 6))
        .padding(.vertical, (isLandscape || scrollable) ? 4 : 9)
        .background(Color.white.opacity(0.08))
        .cornerRadius(8)
    }
}

// MARK: - ChatGPT-style Pulsing Thinking / Tool-Prep Indicator (Zero-Timer CoreAnimation)

private struct PulsingThinkingIndicator: View {
    let label: String
    let tint: Color
    @State private var pulse: Bool = false

    var body: some View {
        HStack(spacing: 8) {
            ZStack {
                Circle()
                    .fill(tint.opacity(pulse ? 0.35 : 0.10))
                    .frame(width: 18, height: 18)
                    .scaleEffect(pulse ? 1.25 : 0.80)
                Circle()
                    .fill(tint)
                    .frame(width: 8, height: 8)
                    .scaleEffect(pulse ? 1.12 : 0.85)
            }
            Text(label)
                .font(.system(size: 13.5, weight: .medium, design: .rounded))
                .foregroundColor(.white.opacity(pulse ? 0.92 : 0.48))
                .contentTransition(.identity)
                .animation(nil, value: label)
            HStack(spacing: 3) {
                ForEach(0..<3, id: \.self) { idx in
                    Circle()
                        .fill(tint.opacity(pulse ? 0.9 : 0.28))
                        .frame(width: 4, height: 4)
                        .offset(y: pulse ? -2 : 2)
                        .animation(
                            .easeInOut(duration: 0.65)
                                .repeatForever(autoreverses: true)
                                .delay(Double(idx) * 0.16),
                            value: pulse
                        )
                }
            }
        }
        .padding(.vertical, 2)
        .onAppear {
            withAnimation(.easeInOut(duration: 0.85).repeatForever(autoreverses: true)) {
                pulse = true
            }
        }
    }
}

// MARK: - Assistant Bubble (Renders Optional Qwen4 <think>...</think> Reasoning Cleanly)

private struct AssistantBubbleView: View {
    let msg: ChatMessage
    let isStreaming: Bool
    let onApproveTool: (Bool) -> Void
    @State private var showThought: Bool = true
    @State private var expandedToolIds: Set<UUID> = []
    @ScaledMetric(relativeTo: .footnote) private var thoughtFontSize: CGFloat = 12

    /// Detects an in-progress `<tool_call>` block being streamed so we show what tool is being prepared.
    private var pendingToolCallName: String? {
        guard msg.text.contains("<tool_call>") else { return nil }
        if let fStart = msg.text.range(of: "<function="),
           let fEnd = msg.text.range(of: ">", range: fStart.upperBound..<msg.text.endIndex) {
            let name = String(msg.text[fStart.upperBound..<fEnd.lowerBound])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !name.isEmpty { return name }
        }
        if let nStart = msg.text.range(of: "\"name\"") {
            let tail = msg.text[nStart.upperBound...]
            if let q1 = tail.firstIndex(of: "\""),
               let q2 = tail[tail.index(after: q1)...].firstIndex(of: "\"") {
                let name = String(tail[tail.index(after: q1)..<q2]).trimmingCharacters(in: .whitespacesAndNewlines)
                if !name.isEmpty { return name }
            }
        }
        return ""
    }

    private var parsed: (thinking: String?, answer: String, thinkingOpen: Bool) {
        let raw = Qwen4ToolCallParser.stripToolCalls(from: msg.text)
        if raw.isEmpty { return (nil, "", false) }
        if let endRange = raw.range(of: "</think>") {
            var thought = String(raw[..<endRange.lowerBound])
            if thought.hasPrefix("<think>") { thought.removeFirst("<think>".count) }
            thought = thought.trimmingCharacters(in: .whitespacesAndNewlines)
            let ans = String(raw[endRange.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
            return (thought.isEmpty ? nil : thought, ans, false)
        }
        if msg.expectsThinking || raw.hasPrefix("<think>") {
            var thought = raw
            if thought.hasPrefix("<think>") { thought.removeFirst("<think>".count) }
            return (thought, "", true)
        }
        return (nil, raw, false)
    }

    private func toolIcon(_ name: String) -> String {
        switch name {
        case "web": return "globe"
        case "ios": return "iphone"
        case "html_test": return "checkmark.shield"
        case "read", "ls": return "doc.text.magnifyingglass"
        case "write": return "square.and.pencil"
        case "edit": return "pencil.and.outline"
        case "file", "note": return "doc.text"
        case "skill": return "book"
        default: return "wrench.and.screwdriver"
        }
    }

    var body: some View {
        let p = parsed
        VStack(alignment: .leading, spacing: 8) {
            if !msg.toolEvents.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(msg.toolEvents) { ev in
                        let isExp = expandedToolIds.contains(ev.id)
                        VStack(alignment: .leading, spacing: 5) {
                            Button(action: {
                                if isExp { expandedToolIds.remove(ev.id) } else { expandedToolIds.insert(ev.id) }
                            }) {
                                HStack(spacing: 6) {
                                    Image(systemName: toolIcon(ev.call.name))
                                        .font(.system(size: 11, weight: .semibold))
                                        .foregroundColor(.cyan)
                                    Text(ev.call.shortSummary)
                                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                        .foregroundColor(.white.opacity(0.92))
                                        .lineLimit(1)
                                    Spacer(minLength: 4)
                                    switch ev.status {
                                    case .running:
                                        ProgressView().scaleEffect(0.6).tint(.cyan)
                                    case .awaitingApproval:
                                        Text("CONFIRM")
                                            .font(.system(size: 9, weight: .bold, design: .monospaced))
                                            .foregroundColor(.orange)
                                    case .done:
                                        Text(String(format: "%.0fms ✓", ev.durationMs))
                                            .font(.system(size: 10, design: .monospaced))
                                            .foregroundColor(.green)
                                    case .denied:
                                        Text("Denied")
                                            .font(.system(size: 10, design: .monospaced))
                                            .foregroundColor(.orange)
                                    case .failed:
                                        Text("Err")
                                            .font(.system(size: 10, design: .monospaced))
                                            .foregroundColor(.red)
                                    }
                                    Image(systemName: isExp ? "chevron.up" : "chevron.down")
                                        .font(.system(size: 9, weight: .semibold))
                                        .foregroundColor(.gray)
                                }
                            }
                            .buttonStyle(.plain)

                            if ev.status == .awaitingApproval {
                                HStack(spacing: 10) {
                                    Button(action: { onApproveTool(true) }) {
                                        Label("Allow", systemImage: "checkmark.circle.fill")
                                            .font(.system(size: 12, weight: .bold))
                                            .padding(.horizontal, 12)
                                            .padding(.vertical, 6)
                                            .background(Color.green.opacity(0.85))
                                            .foregroundColor(.black)
                                            .cornerRadius(8)
                                    }
                                    .buttonStyle(.plain)
                                    Button(action: { onApproveTool(false) }) {
                                        Label("Deny", systemImage: "xmark.circle.fill")
                                            .font(.system(size: 12, weight: .bold))
                                            .padding(.horizontal, 12)
                                            .padding(.vertical, 6)
                                            .background(Color.red.opacity(0.80))
                                            .foregroundColor(.white)
                                            .cornerRadius(8)
                                    }
                                    .buttonStyle(.plain)
                                }
                                .padding(.top, 2)
                            }

                            let isPassingHtmlTest = ev.call.name == "html_test" && ev.status == .done && ev.outputPreview.contains("PASS:")
                            let editedHtmlPath: String? = {
                                guard ev.status == .done else { return nil }
                                let p = (ev.call.arguments["path"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                                guard p.lowercased().hasSuffix(".html") || p.lowercased().hasSuffix(".htm") else { return nil }
                                if ev.call.name == "edit" || ev.call.name == "write" { return p }
                                if ev.call.name == "file" {
                                    let op = (ev.call.arguments["op"] ?? "").lowercased()
                                    if op == "edit" || op == "write" { return p }
                                }
                                return nil
                            }()
                            if isPassingHtmlTest || editedHtmlPath != nil {
                                let runPath = editedHtmlPath ?? ev.call.arguments["path"]
                                let autoPassed = isPassingHtmlTest || ev.outputPreview.contains("PASS:")
                                HStack(spacing: 8) {
                                    Text(autoPassed ? "0 JS errors" : "Saved \(editedHtmlPath ?? "HTML")")
                                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                        .foregroundColor(.green.opacity(0.95))
                                    Spacer()
                                    Button(action: {
                                        _ = Qwen4AgentToolExecutor.openLatestHTMLHandler?(runPath?.isEmpty == true ? nil : runPath)
                                    }) {
                                        Label("Run HTML", systemImage: "play.fill")
                                            .font(.system(size: 11, weight: .bold))
                                            .padding(.horizontal, 10)
                                            .padding(.vertical, 4)
                                            .background(Color.green.opacity(0.88))
                                            .foregroundColor(.black)
                                            .cornerRadius(6)
                                    }
                                    .buttonStyle(.plain)
                                    Button(action: {
                                        let target = (runPath?.isEmpty == false) ? runPath! : "latest.html"
                                        if let html = Qwen4AgentToolExecutor.readSavedFile(relativePath: target) {
                                            InAppHTMLSharePresenter.share(html: html, suggestedFilename: target == "latest.html" ? nil : target)
                                        }
                                    }) {
                                        Image(systemName: "square.and.arrow.up")
                                            .font(.system(size: 11, weight: .semibold))
                                            .padding(.horizontal, 8)
                                            .padding(.vertical, 4)
                                            .background(Color.white.opacity(0.10))
                                            .foregroundColor(.cyan)
                                            .cornerRadius(6)
                                    }
                                    .buttonStyle(.plain)
                                }
                                .padding(.top, 2)
                            }

                            if !ev.sourceLinks.isEmpty {
                                ScrollView(.horizontal, showsIndicators: false) {
                                    HStack(spacing: 6) {
                                        ForEach(ev.sourceLinks.prefix(10)) { link in
                                            if let u = URL(string: link.url) {
                                                Link(destination: u) {
                                                    HStack(spacing: 3) {
                                                        Image(systemName: "arrow.up.right.square")
                                                            .font(.system(size: 9))
                                                        Text(link.hostLabel)
                                                            .font(.system(size: 10, weight: .medium, design: .monospaced))
                                                            .lineLimit(1)
                                                    }
                                                    .padding(.horizontal, 7)
                                                    .padding(.vertical, 3)
                                                    .background(Color.cyan.opacity(0.16))
                                                    .foregroundColor(.cyan)
                                                    .cornerRadius(6)
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            if isExp && !ev.outputPreview.isEmpty {
                                Text(ev.outputPreview)
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundColor(.white.opacity(0.75))
                                    .padding(6)
                                    .background(Color.black.opacity(0.35))
                                    .cornerRadius(6)
                            }
                        }
                        .padding(8)
                        .background(Color.purple.opacity(0.20))
                        .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.purple.opacity(0.45), lineWidth: 1))
                        .cornerRadius(9)
                    }
                }
            }

            if let thought = p.thinking {
                VStack(alignment: .leading, spacing: 4) {
                    Button(action: { showThought.toggle() }) {
                        HStack(spacing: 5) {
                            Image(systemName: p.thinkingOpen ? "brain.head.profile" : "sparkles")
                                .font(.system(size: 11, weight: .semibold))
                            Text(p.thinkingOpen ? "Thinking..." : "Reasoning")
                                .font(.system(size: 11, weight: .semibold))
                            Spacer()
                            Image(systemName: showThought ? "chevron.up" : "chevron.down")
                                .font(.system(size: 10, weight: .semibold))
                        }
                        .foregroundColor(.cyan.opacity(0.9))
                    }
                    .buttonStyle(.plain)

                    if showThought {
                        Text(thought.isEmpty ? "▌" : thought)
                            .font(.system(size: thoughtFontSize, design: .monospaced))
                            .italic()
                            .foregroundColor(.white.opacity(0.72))
                            .modifier(ConditionalTextSelection(enabled: !isStreaming))
                    }
                }
                .padding(8)
                .background(Color.indigo.opacity(0.22))
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.cyan.opacity(0.25), lineWidth: 1))
                .cornerRadius(10)
            }

            if !p.answer.isEmpty {
                MarkdownAnswerView(text: p.answer, isStreaming: isStreaming)
            } else if isStreaming {
                if let pendingName = pendingToolCallName {
                    let base = pendingName.isEmpty ? "Preparing tool call" : "Preparing \(pendingName) tool"
                    let lbl = msg.text.count > 200 ? String(format: "%@ (%.1f KB)", base, Double(msg.text.count) / 1024.0) : base
                    PulsingThinkingIndicator(label: lbl, tint: .purple)
                } else if msg.toolEvents.contains(where: { $0.status == .running }) {
                    PulsingThinkingIndicator(label: "Running tool", tint: .cyan)
                } else if !msg.toolEvents.isEmpty {
                    PulsingThinkingIndicator(label: "Synthesizing answer", tint: .cyan)
                } else if p.thinking == nil {
                    PulsingThinkingIndicator(label: "Thinking", tint: .cyan)
                }
            } else if p.thinking == nil && msg.toolEvents.isEmpty {
                let stoppedNote: String = {
                    if let pendingName = pendingToolCallName {
                        return pendingName.isEmpty
                            ? "Stopped while preparing a tool call."
                            : "Stopped while preparing \(pendingName) tool call."
                    }
                    return "Stopped before reply text."
                }()
                Text(stoppedNote)
                    .font(.system(size: 13))
                    .italic()
                    .foregroundColor(.gray)
            }
        }
        .padding(11)
        .background(Color.white.opacity(0.08))
        .cornerRadius(14)
    }
}

// MARK: - Lightweight Native SwiftUI Markdown Renderer (Zero Dependencies, Streaming-Safe)

private struct ConditionalTextSelection: ViewModifier {
    let enabled: Bool
    func body(content: Content) -> some View {
        if enabled {
            content.textSelection(.enabled)
        } else {
            content
        }
    }
}

private struct CodeChunkView: View, Equatable {
    let text: String
    let fontSize: CGFloat
    var body: some View {
        Text(text)
            .font(.system(size: fontSize, design: .monospaced))
            .foregroundColor(Color(red: 0.88, green: 0.95, blue: 1.0))
    }
}

private enum MarkdownBlock: Identifiable {
    case heading(id: Int, level: Int, text: String)
    case paragraph(id: Int, lines: [String])
    case bullet(id: Int, indent: Int, marker: String, text: String)
    case quote(id: Int, text: String)
    case code(id: Int, lang: String, lines: [String])
    case table(id: Int, header: [String], rows: [[String]])
    case divider(id: Int)

    var id: Int {
        switch self {
        case .heading(let id, _, _),
             .paragraph(let id, _),
             .bullet(let id, _, _, _),
             .quote(let id, _),
             .code(let id, _, _),
             .table(let id, _, _),
             .divider(let id):
            return id
        }
    }
}

private struct MarkdownAnswerView: View {
    let text: String
    let isStreaming: Bool
    @State private var copiedBlockId: Int? = nil
    @ScaledMetric(relativeTo: .body) private var bodyFontSize: CGFloat = 15
    @ScaledMetric(relativeTo: .title3) private var h1FontSize: CGFloat = 18
    @ScaledMetric(relativeTo: .headline) private var h2FontSize: CGFloat = 16
    @ScaledMetric(relativeTo: .subheadline) private var h3FontSize: CGFloat = 15
    @ScaledMetric(relativeTo: .callout) private var quoteFontSize: CGFloat = 14
    @ScaledMetric(relativeTo: .footnote) private var codeFontSize: CGFloat = 12
    @ScaledMetric(relativeTo: .caption) private var tableFontSize: CGFloat = 12

    private var blocks: [MarkdownBlock] {
        var result: [MarkdownBlock] = []
        let rawLines = text.components(separatedBy: "\n")
        var idx = 0
        var nextId = 0

        func flushParagraph(_ buf: inout [String]) {
            if !buf.isEmpty {
                result.append(.paragraph(id: nextId, lines: buf))
                nextId += 1
                buf.removeAll()
            }
        }

        var paraBuf: [String] = []
        while idx < rawLines.count {
            let line = rawLines[idx]
            let trimmed = line.trimmingCharacters(in: .whitespaces)

            // Fenced code block (```lang ... ```)
            if trimmed.hasPrefix("```") {
                flushParagraph(&paraBuf)
                let lang = String(trimmed.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                idx += 1
                var codeLines: [String] = []
                while idx < rawLines.count {
                    if rawLines[idx].trimmingCharacters(in: .whitespaces).hasPrefix("```") {
                        idx += 1
                        break
                    }
                    codeLines.append(rawLines[idx])
                    idx += 1
                }
                result.append(.code(id: nextId, lang: lang, lines: codeLines))
                nextId += 1
                continue
            }

            if trimmed.isEmpty {
                flushParagraph(&paraBuf)
                idx += 1
                continue
            }

            // Horizontal rule
            if trimmed == "---" || trimmed == "***" || trimmed == "___" {
                flushParagraph(&paraBuf)
                result.append(.divider(id: nextId))
                nextId += 1
                idx += 1
                continue
            }

            // Headings (# through ######)
            if let hMatch = parseHeading(trimmed) {
                flushParagraph(&paraBuf)
                result.append(.heading(id: nextId, level: hMatch.level, text: hMatch.text))
                nextId += 1
                idx += 1
                continue
            }

            // Pipe table block (parses real cells & skips |---|---| separator lines!)
            if trimmed.hasPrefix("|") && trimmed.filter({ $0 == "|" }).count >= 2 {
                flushParagraph(&paraBuf)
                var tLines: [String] = []
                while idx < rawLines.count {
                    let t = rawLines[idx].trimmingCharacters(in: .whitespaces)
                    if t.hasPrefix("|") { tLines.append(t); idx += 1 } else { break }
                }
                let parsed = parseMarkdownTable(tLines)
                if !parsed.header.isEmpty || !parsed.rows.isEmpty {
                    result.append(.table(id: nextId, header: parsed.header, rows: parsed.rows))
                    nextId += 1
                }
                continue
            }

            // Blockquote (> ...)
            if trimmed.hasPrefix("> ") || trimmed == ">" {
                flushParagraph(&paraBuf)
                let qText = trimmed.hasPrefix("> ") ? String(trimmed.dropFirst(2)) : ""
                result.append(.quote(id: nextId, text: qText))
                nextId += 1
                idx += 1
                continue
            }

            // Unordered / ordered list item (preserving nesting indentation)
            let leadingSpaces = line.prefix(while: { $0 == " " || $0 == "\t" }).count
            if let listMatch = parseListItem(trimmed) {
                flushParagraph(&paraBuf)
                result.append(.bullet(id: nextId, indent: min(2, leadingSpaces / 2), marker: listMatch.marker, text: listMatch.text))
                nextId += 1
                idx += 1
                continue
            }

            paraBuf.append(line)
            idx += 1
        }
        flushParagraph(&paraBuf)
        return result
    }

    private func parseHeading(_ s: String) -> (level: Int, text: String)? {
        var lvl = 0
        for ch in s {
            if ch == "#" { lvl += 1 } else { break }
        }
        guard lvl >= 1 && lvl <= 6 else { return nil }
        let rest = s.dropFirst(lvl)
        guard rest.first == " " else { return nil }
        return (lvl, String(rest.dropFirst()).trimmingCharacters(in: .whitespaces))
    }

    private func parseListItem(_ s: String) -> (marker: String, text: String)? {
        if s.hasPrefix("- ") || s.hasPrefix("* ") || s.hasPrefix("• ") {
            return ("•", String(s.dropFirst(2)))
        }
        // Ordered list: "1. text" or "1) text"
        for sep: Character in [".", ")"] {
            if let idx = s.firstIndex(of: sep) {
                let prefix = s[..<idx]
                if !prefix.isEmpty && prefix.count <= 3 && prefix.allSatisfy({ $0.isNumber }) {
                    let after = s.index(after: idx)
                    if after < s.endIndex && s[after] == " " {
                        return ("\(prefix).", String(s[s.index(after: after)...]))
                    }
                }
            }
        }
        return nil
    }

    private func parseMarkdownTable(_ lines: [String]) -> (header: [String], rows: [[String]]) {
        func splitRow(_ line: String) -> [String] {
            var s = line.trimmingCharacters(in: .whitespaces)
            if s.hasPrefix("|") { s.removeFirst() }
            if s.hasSuffix("|") { s.removeLast() }
            return s.components(separatedBy: "|").map { $0.trimmingCharacters(in: .whitespaces) }
        }
        func isSeparatorRow(_ cells: [String]) -> Bool {
            !cells.isEmpty && cells.allSatisfy { c in
                !c.isEmpty && c.allSatisfy { $0 == "-" || $0 == ":" || $0 == " " }
            }
        }
        var header: [String] = []
        var rows: [[String]] = []
        for (i, line) in lines.enumerated() {
            let cells = splitRow(line)
            if isSeparatorRow(cells) { continue }
            if i == 0 && header.isEmpty {
                header = cells
            } else if !cells.isEmpty {
                rows.append(cells)
            }
        }
        return (header, rows)
    }

    private static let bareURLRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: #"(?<!\]\()(?<!href=")(https?://[^\s\)\]\>\"\'`]+)"#,
        options: []
    )

    @MainActor
    private static var inlineMarkdownCache: [String: AttributedString] = [:]

    /// Converts bare `https://...` URLs (outside existing `[text](url)` markdown links) into clickable markdown links.
    private static func autoLinkBareURLs(_ raw: String) -> String {
        guard raw.contains("http://") || raw.contains("https://") else { return raw }
        guard let re = Self.bareURLRegex else { return raw }
        let ns = raw as NSString
        let matches = re.matches(in: raw, range: NSRange(location: 0, length: ns.length)).reversed()
        var out = raw
        for m in matches {
            let curNS = out as NSString
            var urlStr = curNS.substring(with: m.range(at: 1))
            var trailing = ""
            while let last = urlStr.last, [".", ",", ";", ":", "!", "?"].contains(String(last)) {
                trailing = String(last) + trailing
                urlStr.removeLast()
            }
            guard let u = URL(string: urlStr), let host = u.host else { continue }
            let cleanHost = host.hasPrefix("www.") ? String(host.dropFirst(4)) : host
            let replacement = "[\(cleanHost)](\(urlStr))\(trailing)"
            out = curNS.replacingCharacters(in: m.range(at: 1), with: replacement)
        }
        return out
    }

    @MainActor
    private func inlineMarkdownText(_ raw: String, cacheable: Bool = true) -> Text {
        if let cached = Self.inlineMarkdownCache[raw] {
            return Text(cached)
        }
        let linked = Self.autoLinkBareURLs(raw)
        let opts = AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        if let attr = try? AttributedString(markdown: linked, options: opts) {
            if cacheable {
                if Self.inlineMarkdownCache.count > 1024 {
                    Self.inlineMarkdownCache.removeAll(keepingCapacity: true)
                }
                Self.inlineMarkdownCache[raw] = attr
            }
            return Text(attr)
        }
        return Text(raw)
    }

    var body: some View {
        let parsedBlocks = blocks
        let lastBlockId = parsedBlocks.last?.id
        VStack(alignment: .leading, spacing: 7) {
            ForEach(parsedBlocks) { block in
                let isLiveTailBlock = isStreaming && (block.id == lastBlockId)
                switch block {
                case .heading(_, let level, let content):
                    inlineMarkdownText(content, cacheable: !isLiveTailBlock)
                        .font(.system(size: level == 1 ? h1FontSize : (level == 2 ? h2FontSize : h3FontSize), weight: .bold, design: .rounded))
                        .foregroundColor(level <= 2 ? .white : .cyan.opacity(0.95))
                        .tint(.cyan)
                        .padding(.top, level == 1 ? 4 : 2)
                        .modifier(ConditionalTextSelection(enabled: !isStreaming))

                case .paragraph(_, let lines):
                    VStack(alignment: .leading, spacing: 3) {
                        ForEach(Array(lines.enumerated()), id: \.offset) { lineIdx, line in
                            let isLiveLine = isLiveTailBlock && (lineIdx == lines.count - 1)
                            inlineMarkdownText(line, cacheable: !isLiveLine)
                                .font(.system(size: bodyFontSize))
                                .foregroundColor(.white.opacity(0.95))
                                .tint(.cyan)
                                .fixedSize(horizontal: false, vertical: true)
                                .modifier(ConditionalTextSelection(enabled: !isStreaming))
                        }
                    }

                case .bullet(_, let indent, let marker, let content):
                    HStack(alignment: .top, spacing: 6) {
                        Text(marker)
                            .font(.system(size: max(12, bodyFontSize - 1), weight: .bold, design: .monospaced))
                            .foregroundColor(.cyan)
                            .frame(minWidth: marker == "•" ? 10 : 22, alignment: .trailing)
                        inlineMarkdownText(content, cacheable: !isLiveTailBlock)
                            .font(.system(size: bodyFontSize))
                            .foregroundColor(.white.opacity(0.95))
                            .tint(.cyan)
                            .fixedSize(horizontal: false, vertical: true)
                            .modifier(ConditionalTextSelection(enabled: !isStreaming))
                    }
                    .padding(.leading, CGFloat(indent) * 14)

                case .quote(_, let content):
                    HStack(alignment: .top, spacing: 8) {
                        RoundedRectangle(cornerRadius: 2)
                            .fill(Color.cyan.opacity(0.7))
                            .frame(width: 3)
                        inlineMarkdownText(content, cacheable: !isLiveTailBlock)
                            .font(.system(size: quoteFontSize))
                            .italic()
                            .foregroundColor(.white.opacity(0.8))
                            .tint(.cyan)
                            .fixedSize(horizontal: false, vertical: true)
                            .modifier(ConditionalTextSelection(enabled: !isStreaming))
                    }
                    .padding(.vertical, 2)

                case .divider:
                    Divider().background(Color.white.opacity(0.22))

                case .table(_, let header, let rows):
                    ScrollView(.horizontal, showsIndicators: false) {
                        VStack(alignment: .leading, spacing: 0) {
                            if !header.isEmpty {
                                HStack(alignment: .top, spacing: 12) {
                                    ForEach(Array(header.enumerated()), id: \.offset) { _, cell in
                                        inlineMarkdownText(cell)
                                            .font(.system(size: tableFontSize, weight: .bold))
                                            .foregroundColor(.cyan)
                                            .frame(minWidth: 72, alignment: .leading)
                                    }
                                }
                                .padding(.horizontal, 9)
                                .padding(.vertical, 6)
                                .background(Color.white.opacity(0.08))
                            }
                            ForEach(Array(rows.enumerated()), id: \.offset) { rIdx, row in
                                Divider().background(Color.white.opacity(0.12))
                                HStack(alignment: .top, spacing: 12) {
                                    ForEach(Array(row.enumerated()), id: \.offset) { _, cell in
                                        inlineMarkdownText(cell)
                                            .font(.system(size: tableFontSize))
                                            .foregroundColor(.white.opacity(0.92))
                                            .tint(.cyan)
                                            .frame(minWidth: 72, alignment: .leading)
                                    }
                                }
                                .padding(.horizontal, 9)
                                .padding(.vertical, 5)
                                .background(rIdx % 2 == 1 ? Color.white.opacity(0.03) : Color.clear)
                            }
                        }
                    }
                    .background(Color.black.opacity(0.35))
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.14), lineWidth: 1))
                    .cornerRadius(8)

                case .code(let bid, let lang, let codeLines):
                    let content = codeLines.joined(separator: "\n")
                    let langLower = lang.lowercased()
                    let firstNonEmpty = codeLines.first(where: { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty })?
                        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
                    let isRunnableHTML = langLower == "html" || langLower == "htm"
                        || firstNonEmpty.hasPrefix("<!doctype html") || firstNonEmpty.hasPrefix("<html")
                    VStack(alignment: .leading, spacing: 0) {
                        HStack(spacing: 10) {
                            Text(lang.isEmpty ? "code" : lang)
                                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                .foregroundColor(.cyan.opacity(0.9))
                            Spacer()
                            if isRunnableHTML {
                                Button(action: {
                                    InAppHTMLPreviewPresenter.present(html: content)
                                }) {
                                    Label("Run", systemImage: "play.fill")
                                        .font(.system(size: 10, weight: .bold))
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 3)
                                        .background(isStreaming ? Color.green.opacity(0.18) : Color.green.opacity(0.85))
                                        .foregroundColor(isStreaming ? .gray : .black)
                                        .cornerRadius(5)
                                }
                                .buttonStyle(.plain)
                                .disabled(isStreaming)
                            }
                            Button(action: {
                                PlatformPasteboard.copy(content)
                                copiedBlockId = bid
                            }) {
                                Label(copiedBlockId == bid ? "Copied" : "Copy", systemImage: copiedBlockId == bid ? "checkmark" : "doc.on.doc")
                                    .font(.system(size: 10, weight: .semibold))
                                    .foregroundColor(copiedBlockId == bid ? .green : .gray)
                            }
                            .buttonStyle(.plain)
                        }
                        .padding(.horizontal, 9)
                        .padding(.vertical, 5)
                        .background(Color.white.opacity(0.06))

                        ScrollView(.horizontal, showsIndicators: true) {
                            if isStreaming && codeLines.count > 24 {
                                // Chunk into immutable 24-line Equatable slices while streaming so CoreText
                                // only re-measures the trailing slice instead of O(N²) full-file relayout at 30 Hz.
                                let chunkSize = 24
                                let chunkCount = (codeLines.count + chunkSize - 1) / chunkSize
                                VStack(alignment: .leading, spacing: 0) {
                                    ForEach(0..<chunkCount, id: \.self) { cIdx in
                                        let lo = cIdx * chunkSize
                                        let hi = min(codeLines.count, lo + chunkSize)
                                        let slice = codeLines[lo..<hi].joined(separator: "\n")
                                        CodeChunkView(text: slice.isEmpty ? " " : slice, fontSize: codeFontSize)
                                            .equatable()
                                    }
                                }
                                .padding(9)
                            } else {
                                Text(content)
                                    .font(.system(size: codeFontSize, design: .monospaced))
                                    .foregroundColor(Color(red: 0.88, green: 0.95, blue: 1.0))
                                    .modifier(ConditionalTextSelection(enabled: !isStreaming))
                                    .padding(9)
                            }
                        }

                        if !isStreaming && (isRunnableHTML || content.count > 360) {
                            Divider().background(Color.white.opacity(0.10))
                            HStack(spacing: 10) {
                                if isRunnableHTML {
                                    Button(action: {
                                        InAppHTMLPreviewPresenter.present(html: content)
                                    }) {
                                        Label("Run HTML", systemImage: "play.fill")
                                            .font(.system(size: 11, weight: .bold))
                                            .padding(.horizontal, 10)
                                            .padding(.vertical, 5)
                                            .background(isStreaming ? Color.green.opacity(0.18) : Color.green.opacity(0.88))
                                            .foregroundColor(isStreaming ? .gray : .black)
                                            .cornerRadius(6)
                                    }
                                    .buttonStyle(.plain)
                                    .disabled(isStreaming)

                                    Button(action: {
                                        InAppHTMLSharePresenter.share(html: content)
                                    }) {
                                        Label("Share", systemImage: "square.and.arrow.up")
                                            .font(.system(size: 11, weight: .semibold))
                                            .padding(.horizontal, 9)
                                            .padding(.vertical, 5)
                                            .background(isStreaming ? Color.white.opacity(0.04) : Color.cyan.opacity(0.16))
                                            .foregroundColor(isStreaming ? .gray : .cyan)
                                            .cornerRadius(6)
                                    }
                                    .buttonStyle(.plain)
                                    .disabled(isStreaming)
                                }
                                Spacer()
                                Button(action: {
                                    PlatformPasteboard.copy(content)
                                    copiedBlockId = bid
                                }) {
                                    Label(copiedBlockId == bid ? "Copied" : "Copy", systemImage: copiedBlockId == bid ? "checkmark" : "doc.on.doc")
                                        .font(.system(size: 11, weight: .semibold))
                                        .padding(.horizontal, 9)
                                        .padding(.vertical, 5)
                                        .background(Color.white.opacity(0.08))
                                        .foregroundColor(copiedBlockId == bid ? .green : .white.opacity(0.85))
                                        .cornerRadius(6)
                                }
                                .buttonStyle(.plain)
                            }
                            .padding(.horizontal, 9)
                            .padding(.vertical, 6)
                            .background(Color.white.opacity(0.05))
                        }
                    }
                    .background(Color.black.opacity(0.45))
                    .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.white.opacity(0.16), lineWidth: 1))
                    .cornerRadius(9)
                }
            }
        }
    }
}

// MARK: - Engine Settings Sheet (Thinking, Context, Max Output, RAM & MoE Cache)

private struct RamBudgetSheet: View {
    @ObservedObject var vm: HybridChatViewModel
    @ObservedObject var weightsMgr: ModelWeightsManager
    @ObservedObject var server: AnemllServerController
    @ObservedObject private var gmail = GmailConnector.shared
    @ObservedObject private var scheduler = AgentTaskScheduler.shared
    @Environment(\.dismiss) private var dismiss
    @State private var draftTotalGB: Double = 5.75
    @State private var draftMaxCtx: Int = 16384
    @State private var draftMaxOut: Int = 0
    @State private var draftLongPrefill: HybridLongPrefill = .automatic
    @State private var draftKvFormat: HybridKVCacheFormat = .fp16
    @State private var draftDecodeSharedMode: HybridDecodeSharedMode = .adaptive
    @State private var draftPinExpertCache = true
    @State private var draftPreemptPrefetchMode = 0
    @State private var draftNaxInt8Prefill = true
    @State private var draftThinking: Qwen4ThinkingLevel = .off
    @State private var showGmailSetupHelp = false
    @State private var showGmailAdvancedConfig = false
    @State private var showAddTaskForm = false
    @State private var newTaskTitle = ""
    @State private var newTaskPrompt = ""
    @State private var newTaskUseDaily = true
    @State private var newTaskDailyTime = "08:00"
    @State private var newTaskIntervalMins = 60

    private var previewCacheMiB: Int {
        HybridChatViewModel.moeCacheMiB(forTotalRamGB: draftTotalGB, maxCtx: draftMaxCtx)
    }

    private var previewSlots: Int {
        max(32, min(256, Int(Double(previewCacheMiB) / 37.55)))
    }

    private var previewKvMiB: Int {
        Int((Double(draftMaxCtx / 1024) * draftKvFormat.mibPer1K).rounded())
    }

    private var availGB: Double {
        hybridAvailMemMBPublic() / 1000.0
    }

    private var needsEngineReload: Bool {
        (abs(draftTotalGB - vm.targetTotalRamGB) > 0.01) || (draftMaxCtx != vm.maxContextTokens)
            || (draftMaxCtx > 16384 && draftLongPrefill != vm.longPrefill)
            || draftKvFormat != vm.kvCacheFormat
            || draftDecodeSharedMode != vm.decodeSharedMode
            || draftNaxInt8Prefill != vm.naxInt8Prefill
    }

    // Stage the two measured chat configurations. Apply owns persistence
    // and reloads, so Cancel and manual edits work like the other controls.
    private func select32KPreset(_ profile: HybridLongPrefill) {
        draftMaxCtx = 32768
        draftTotalGB = 5.50
        draftLongPrefill = profile
        draftDecodeSharedMode = (profile == .duoRetrieval) ? .gpu : .adaptive
        draftPinExpertCache = true
    }

    private func applyAndDismiss() {
        vm.applyEngineSettings(
            ramGB: draftTotalGB,
            maxCtx: draftMaxCtx,
            maxOut: draftMaxOut,
            thinking: draftThinking,
            longPrefill: draftLongPrefill,
            kvCacheFormat: draftKvFormat,
            decodeSharedMode: draftDecodeSharedMode,
            pinExpertCache: draftPinExpertCache,
            preemptPrefetchMode: draftPreemptPrefetchMode,
            naxInt8Prefill: draftNaxInt8Prefill,
            reloadIfNeeded: vm.isLoaded || ModelWeightsManager.hasAllRequiredWeights()
        )
        dismiss()
    }

    var body: some View {
        NavigationStack {
            List {
                // Primary Apply button pinned at the TOP so it's always visible in landscape!
                Section {
                    Button(action: applyAndDismiss) {
                        let labelText = (needsEngineReload && vm.isLoaded)
                            ? String(format: "Apply & Reload (%.2f GB · %dK ctx)", draftTotalGB, draftMaxCtx / 1024)
                            : "Apply Settings"
                        Label(labelText, systemImage: needsEngineReload ? "arrow.clockwise.circle.fill" : "checkmark.circle.fill")
                            .frame(maxWidth: .infinity)
                            .font(.headline)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(needsEngineReload ? .orange : .blue)
                    .disabled(vm.isGenerating || vm.isLoading)

                    if ModelWeightsManager.isSupportedIphoneA20 && vm.maxSelectableTotalRamGB >= 5.50 {
                        Menu("32K presets · 5.50 GB") {
                            Button("Compact drafts · Adaptive shared experts") {
                                select32KPreset(.duoCompact)
                            }
                            Button("Document retrieval · GPU shared experts") {
                                select32KPreset(.duoRetrieval)
                            }
                        }
                        .disabled(vm.isGenerating || vm.isLoading)
                    }

                    Toggle("Show Live Stats Bar", isOn: $vm.showTelemetryBar)
                        .tint(.cyan)
                    Toggle("Show Quick Shortcuts", isOn: $vm.showQuickPrompts)
                        .tint(.cyan)
                }

                Section {
                    if server.isServerMode {
                        HStack(spacing: 8) {
                            Circle()
                                .fill(server.isListening ? Color.green : Color.orange)
                                .frame(width: 8, height: 8)
                            Text(server.statusLine)
                                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                                .foregroundColor(server.isListening ? .green : .orange)
                            Spacer()
                        }
                        HStack(spacing: 10) {
                            Button {
                                dismiss()
                            } label: {
                                Label("Server Dashboard", systemImage: "server.rack")
                                    .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.green)

                            Button(role: .destructive) {
                                server.exitServerMode()
                                dismiss()
                            } label: {
                                Label("Switch to Chat Mode", systemImage: "bubble.left.and.bubble.right")
                                    .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.bordered)
                        }
                    } else {
                        Button {
                            server.enterServerMode(viewModel: vm)
                            dismiss()
                        } label: {
                            Label("Switch to Server Mode (OpenAI API / pi)", systemImage: "server.rack")
                                .frame(maxWidth: .infinity)
                                .font(.headline)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.green)
                        .disabled(vm.isGenerating)
                    }
                } header: {
                    Text("Local OpenAI Server Mode")
                } footer: {
                    #if os(macOS)
                    Text("Starts a local OpenAI-compatible HTTP/SSE server on your network (port \(String(server.port))) with Prevent Sleep and one-click pi connect commands. Settings are retained across relaunches.")
                    #else
                    Text("Starts a local OpenAI-compatible HTTP/SSE server on your local network (port \(String(server.port))) and requests iOS Local Network permission so pi on your Mac can connect directly. Settings are retained across relaunches.")
                    #endif
                }

                Section {
                    Toggle("Enable Agent Mode", isOn: Binding(
                        get: { vm.agentModeEnabled },
                        set: { newVal in
                            if newVal != vm.agentModeEnabled { vm.toggleAgentMode() }
                        }
                    ))
                    .tint(.purple)
                    if vm.agentModeEnabled {
                        Toggle("Allow Web Search & Fetch", isOn: Binding(
                            get: { vm.agentAllowWeb },
                            set: { vm.setAgentAllowWeb($0) }
                        ))
                        .tint(.cyan)
                        Toggle("Coding & HTML Tools (edit, html_test)", isOn: Binding(
                            get: { vm.agentCodingTools },
                            set: { vm.setAgentCodingTools($0) }
                        ))
                        .tint(.purple)
                    }
                    Toggle("Show Agent Files in iOS Files App", isOn: Binding(
                        get: { vm.agentFilesInFilesApp },
                        set: { vm.setAgentFilesInFilesApp($0) }
                    ))
                    .tint(.cyan)
                    Toggle("Fast Auto-Compact at 80% Context", isOn: Binding(
                        get: { vm.autoCompactEnabled },
                        set: { vm.setAutoCompact($0) }
                    ))
                    .tint(.mint)
                    if vm.currentCtxPos > 0 && !vm.messages.isEmpty {
                        Button {
                            dismiss()
                            vm.compactContextNow()
                        } label: {
                            HStack {
                                Label("Compact Context Now", systemImage: "arrow.down.right.and.arrow.up.left")
                                Spacer()
                                Text("\(vm.currentCtxPos) / \(vm.maxContextLabel)")
                                    .font(.system(size: 12, design: .monospaced))
                                    .foregroundColor(.mint)
                            }
                        }
                        .disabled(vm.isGenerating)
                    }
                } header: {
                    Text("Local Qwen4 Agent Mode")
                } footer: {
                    Text("Pi-style minimal tools (web, ios, read, write, schedule; plus gmail when connected, and edit & html_test when Coding Tools is on) with ~20 ms .q4state prefix cache. Add optional AGENTS.md or skills/*.md in Files → Anemll Forge → agent/ to customize behavior without code changes.")
                }

                Section {
                    HStack(spacing: 8) {
                        Circle()
                            .fill(gmail.isConnected ? Color.green : Color.gray)
                            .frame(width: 8, height: 8)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(gmail.isConnected
                                 ? (gmail.connectedEmail.isEmpty ? "Connected (Read-Only)" : gmail.connectedEmail)
                                 : "Gmail Not Connected")
                                .font(.subheadline.weight(.semibold))
                                .foregroundColor(gmail.isConnected ? .green : .primary)
                            if !gmail.statusMessage.isEmpty {
                                Text(gmail.statusMessage)
                                    .font(.caption2)
                                    .foregroundColor(.secondary)
                            }
                        }
                        Spacer()
                        if gmail.isAuthorizing {
                            ProgressView()
                                .controlSize(.small)
                        }
                    }

                    if !gmail.hasBundledClientId {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Google OAuth Client ID (iOS client recommended)")
                                .font(.caption)
                                .foregroundColor(.secondary)
                            #if os(iOS)
                            TextField("123456789-abc.apps.googleusercontent.com", text: $gmail.clientId)
                                .font(.system(size: 12, design: .monospaced))
                                .textInputAutocapitalization(.never)
                                .autocorrectionDisabled(true)
                                .textFieldStyle(.roundedBorder)
                            #else
                            TextField("123456789-abc.apps.googleusercontent.com", text: $gmail.clientId)
                                .font(.system(size: 12, design: .monospaced))
                                .autocorrectionDisabled(true)
                                .textFieldStyle(.roundedBorder)
                            #endif
                            #if os(macOS)
                            SecureField("Optional Desktop Client Secret (leave blank for iOS Client ID)", text: $gmail.clientSecret)
                                .font(.system(size: 12, design: .monospaced))
                                .textFieldStyle(.roundedBorder)
                            #endif
                        }
                    }

                    if let err = gmail.lastError, !err.isEmpty {
                        Text(err)
                            .font(.caption)
                            .foregroundColor(.orange)
                    }

                    HStack(spacing: 8) {
                        Button {
                            Task {
                                await gmail.authorize()
                            }
                        } label: {
                            Label(
                                gmail.isConnected ? "Re-Authorize" : "Sign In with Google",
                                systemImage: "envelope.badge.shield.half.filled"
                            )
                            .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.blue)
                        .disabled(gmail.isAuthorizing || gmail.clientId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                        if gmail.isConnected {
                            Button {
                                Task { await gmail.testConnection() }
                            } label: {
                                Label("Test", systemImage: "checkmark.shield")
                            }
                            .buttonStyle(.bordered)
                            .disabled(gmail.isAuthorizing)

                            Button(role: .destructive) {
                                Task { await gmail.disconnect() }
                            } label: {
                                Image(systemName: "xmark.circle")
                            }
                            .buttonStyle(.bordered)
                            .disabled(gmail.isAuthorizing)
                        }
                    }

                    if gmail.hasBundledClientId {
                        DisclosureGroup("Advanced: Custom OAuth Client ID", isExpanded: $showGmailAdvancedConfig) {
                            VStack(alignment: .leading, spacing: 6) {
                                Text("Override the bundled app OAuth Client ID with your own Google Cloud iOS Client ID.")
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                                #if os(iOS)
                                TextField("123456789-abc.apps.googleusercontent.com", text: $gmail.clientId)
                                    .font(.system(size: 12, design: .monospaced))
                                    .textInputAutocapitalization(.never)
                                    .autocorrectionDisabled(true)
                                    .textFieldStyle(.roundedBorder)
                                #else
                                TextField("123456789-abc.apps.googleusercontent.com", text: $gmail.clientId)
                                    .font(.system(size: 12, design: .monospaced))
                                    .autocorrectionDisabled(true)
                                    .textFieldStyle(.roundedBorder)
                                SecureField("Optional Desktop Client Secret", text: $gmail.clientSecret)
                                    .font(.system(size: 12, design: .monospaced))
                                    .textFieldStyle(.roundedBorder)
                                #endif
                            }
                            .padding(.top, 4)
                        }
                        .font(.caption.weight(.medium))
                    } else {
                        DisclosureGroup("How to set up Google OAuth (2 min)", isExpanded: $showGmailSetupHelp) {
                            VStack(alignment: .leading, spacing: 6) {
                                Text("1. Open console.cloud.google.com → create/select a project → APIs & Services → Library → enable **Gmail API**.")
                                Text("2. OAuth Consent Screen → choose **External** (Testing mode) → add your Gmail address under **Test users** (no Google review needed).")
                                Text("3. Credentials → Create Credentials → **OAuth client ID** → Application type: **iOS** → Bundle ID: `com.anemll.forge` (no client secret needed; works on both iOS & macOS via Apple Web Auth + PKCE).")
                                Text("4. Paste the `*.apps.googleusercontent.com` Client ID above and tap **Sign In with Google**. Tokens are stored read-only (`gmail.readonly`) in your device Keychain only.")
                            }
                            .font(.caption)
                            .foregroundColor(.secondary)
                            .padding(.top, 4)
                        }
                        .font(.caption.weight(.medium))
                    }
                } header: {
                    Text("Gmail Connector (Read-Only OAuth)")
                } footer: {
                    Text("100% direct on-device OAuth 2.0 + PKCE (zero proxy server). Strictly read-only (`gmail.readonly`) — the agent can check latest/unread emails, search history, and summarize threads, never send or delete.")
                }

                Section {
                    if scheduler.tasks.isEmpty {
                        Text("No periodic tasks yet. Add a preset below or ask Agent Mode in chat (e.g. \"Every morning at 8 AM summarize my unread Gmail\").")
                            .font(.caption)
                            .foregroundColor(.secondary)
                    } else {
                        ForEach(scheduler.tasks) { task in
                            VStack(alignment: .leading, spacing: 6) {
                                HStack {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(task.title)
                                            .font(.subheadline.weight(.semibold))
                                        Text("\(task.scheduleSummary) · Next: \(AgentTaskScheduler.shortStamp(task.nextRunAt))")
                                            .font(.system(size: 11, design: .monospaced))
                                            .foregroundColor(.cyan)
                                    }
                                    Spacer()
                                    Toggle("", isOn: Binding(
                                        get: { task.enabled },
                                        set: { scheduler.setEnabled(id: task.id, enabled: $0) }
                                    ))
                                    .labelsHidden()
                                    .tint(.purple)
                                }
                                Text(task.prompt)
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                                    .lineLimit(2)
                                if let lastAt = task.lastRunAt {
                                    Text("Last: \(AgentTaskScheduler.shortStamp(lastAt)) (\(task.lastStatus))\(task.lastOutputPreview.isEmpty ? "" : " — \(task.lastOutputPreview)")")
                                        .font(.caption2)
                                        .foregroundColor(task.lastStatus == "error" ? .orange : .green)
                                        .lineLimit(2)
                                }
                                HStack(spacing: 8) {
                                    Button {
                                        dismiss()
                                        _ = scheduler.runNow(id: task.id)
                                    } label: {
                                        Label("Run Now", systemImage: "play.fill")
                                            .font(.caption.weight(.semibold))
                                    }
                                    .buttonStyle(.bordered)
                                    .tint(.purple)
                                    .disabled(!vm.isLoaded || vm.isGenerating)

                                    Spacer()

                                    Button(role: .destructive) {
                                        _ = scheduler.deleteTask(id: task.id)
                                    } label: {
                                        Label("Delete", systemImage: "trash")
                                            .font(.caption)
                                    }
                                    .buttonStyle(.bordered)
                                }
                            }
                            .padding(.vertical, 3)
                        }
                    }

                    HStack(spacing: 8) {
                        Button {
                            _ = scheduler.addDailyGmailDigestPreset()
                        } label: {
                            Label("Daily Digest 08:00", systemImage: "sun.max")
                                .font(.caption.weight(.semibold))
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)
                        .tint(.purple)

                        Button {
                            _ = scheduler.addHourlyGmailCheckPreset()
                        } label: {
                            Label("Hourly Check", systemImage: "clock.arrow.circlepath")
                                .font(.caption.weight(.semibold))
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)
                        .tint(.cyan)
                    }

                    DisclosureGroup("Add Custom Periodic Task", isExpanded: $showAddTaskForm) {
                        VStack(alignment: .leading, spacing: 8) {
                            TextField("Task title (e.g. Morning Inbox Summary)", text: $newTaskTitle)
                                .textFieldStyle(.roundedBorder)
                                .font(.caption)
                            Picker("Schedule", selection: $newTaskUseDaily) {
                                Text("Daily Time").tag(true)
                                Text("Interval").tag(false)
                            }
                            .pickerStyle(.segmented)
                            if newTaskUseDaily {
                                HStack {
                                    Text("Local time (24h HH:MM)")
                                        .font(.caption)
                                        .foregroundColor(.secondary)
                                    Spacer()
                                    TextField("08:00", text: $newTaskDailyTime)
                                        .font(.system(size: 12, design: .monospaced))
                                        .textFieldStyle(.roundedBorder)
                                        .frame(width: 84)
                                }
                            } else {
                                Stepper("Every \(newTaskIntervalMins) min", value: $newTaskIntervalMins, in: 5...1440, step: 15)
                                    .font(.caption)
                            }
                            TextField("Prompt for Qwen4 Agent...", text: $newTaskPrompt, axis: .vertical)
                                .lineLimit(2...4)
                                .textFieldStyle(.roundedBorder)
                                .font(.caption)
                            Button {
                                let cleanPrompt = newTaskPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
                                guard !cleanPrompt.isEmpty else { return }
                                _ = scheduler.addTask(
                                    title: newTaskTitle.isEmpty ? "Scheduled Task" : newTaskTitle,
                                    prompt: cleanPrompt,
                                    intervalMinutes: newTaskUseDaily ? nil : newTaskIntervalMins,
                                    dailyTime: newTaskUseDaily ? newTaskDailyTime : nil
                                )
                                newTaskTitle = ""
                                newTaskPrompt = ""
                                showAddTaskForm = false
                            } label: {
                                Label("Save Periodic Task", systemImage: "plus.circle.fill")
                                    .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.purple)
                            .disabled(newTaskPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        }
                        .padding(.top, 4)
                    }
                    .font(.caption.weight(.medium))
                } header: {
                    Text("Periodic Agent Tasks")
                } footer: {
                    Text("Tasks execute locally via Qwen4 Agent Mode whenever Anemll Forge is open or resumed (and continuously on macOS / Server Mode). Full outputs are saved to agent/tasks/<id>_last.md. iOS background limits prevent running a 4 GB LLM while suspended, so overdue tasks catch up automatically when you reopen Forge.")
                }

                Section {
                    Picker("Thinking Level", selection: $draftThinking) {
                        ForEach(Qwen4ThinkingLevel.allCases) { level in
                            Text(level.label).tag(level)
                        }
                    }
                    .pickerStyle(.segmented)
                } header: {
                    Text("Qwen4 Thinking Level (Reasoning Effort)")
                } footer: {
                    Text("Uses Qwen4's native reasoning_effort modes (off / low / high / xhigh). Off skips <think> for fastest answers; Low/High/XHigh streams reasoning before the final response. Changing level resets an active chat.")
                }

                Section {
                    let ctxOpts = HybridChatViewModel.selectableContextOptions(for: draftKvFormat)
                    LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 6), count: min(ctxOpts.count, 5)), spacing: 6) {
                        ForEach(ctxOpts, id: \.self) { ctx in
                            Button("\(ctx / 1024)K") {
                                draftMaxCtx = ctx
                                if draftMaxOut > 0 && draftMaxOut > ctx { draftMaxOut = ctx }
                            }
                            .buttonStyle(.bordered)
                            .tint(draftMaxCtx == ctx ? .cyan : .gray)
                            .frame(maxWidth: .infinity)
                        }
                    }
                    Picker("KV Cache Compression", selection: $draftKvFormat) {
                        ForEach(HybridKVCacheFormat.allCases) { fmt in
                            Text(fmt.label).tag(fmt)
                        }
                    }
                    .pickerStyle(.segmented)
                    .onChange(of: draftKvFormat) { _, newKv in
                        let opts = HybridChatViewModel.selectableContextOptions(for: newKv)
                        if !opts.contains(draftMaxCtx), let maxCtx = opts.max() {
                            draftMaxCtx = maxCtx
                            if draftMaxOut > maxCtx { draftMaxOut = maxCtx }
                        }
                    }
                    HStack {
                        Text("Max QSA KV Cache (Lazy mmap · \(draftKvFormat.label))")
                            .font(.subheadline).foregroundColor(.secondary)
                        Spacer()
                        Text("\(previewKvMiB) MiB @ \(draftMaxCtx / 1024)K")
                            .font(.system(size: 12, weight: .semibold, design: .monospaced))
                            .foregroundColor(draftMaxCtx >= 49152 && draftKvFormat == .fp16 ? .orange : .cyan)
                    }
                } header: {
                    Text("Context Window (No ANE Recompile Needed)")
                } footer: {
                    #if os(macOS)
                    Text("QSA KV uses lazy demand-paged mmap (0 MB wired for unused positions; 22 MiB per 1K filled tokens). 96K unlocks on 22 GB+ Macs and 128K unlocks on 15 GB+ Macs with KV8.")
                    #else
                    Text("QSA KV uses lazy demand-paged mmap (0 MB wired for unused positions; 22 MiB per 1K filled tokens). Above 16K, KV cache and MoE SLRU dynamically share RAM as context actually grows — keeping full SLRU speed in the first 16K–32K and reclaiming 100% on Reset.")
                    #endif
                }

                if vm.activeHardwareProfile.hasMetalNax && vm.activeHardwareProfile.ramBudget.supportsHardwiredResident {
                    Section {
                        Toggle("INT8 NAX Prefill Activations (Default)", isOn: $draftNaxInt8Prefill)
                            .tint(.cyan)
                    } header: {
                        Text("Metal 4 NAX Prefill")
                    } footer: {
                        Text("Uses Metal 4 NAX INT8 matrix units for long prefills (≥2K tokens; +15–50% faster 4K–16K prefill) while keeping <2K system prompts and short turns pure FP16. Turn off for pure FP16 everywhere (reloads engine).")
                    }
                }

                if ModelWeightsManager.isSupportedIphoneA20 {
                    Section {
                        Picker("Decode shared experts", selection: $draftDecodeSharedMode) {
                            Text("Adaptive").tag(HybridDecodeSharedMode.adaptive)
                            Text("ANE 40L").tag(HybridDecodeSharedMode.ane)
                            Text("GPU").tag(HybridDecodeSharedMode.gpu)
                        }
                        .pickerStyle(.segmented)
                        Toggle("Pin hot experts in RAM", isOn: $draftPinExpertCache)
                            .tint(.cyan)
                    } header: {
                        Text("Decode Shared Experts")
                    } footer: {
                        Text("Adaptive (Recommended on A20 Pro) runs short 0–15s bursts on GPU (33–39 t/s) using a leaky-bucket thermal budget, then switches in <1 µs to 40L ANE before the ~30s 3.1× GPU thermal cliff (+54% more tokens over 3 min; 16–26 t/s at 28K context). ANE 40L stays on ANE continuously for coolest sustained throughput. GPU stays on Metal GPU only (fastest for brief replies, throttles after ~30s). Pinning hot experts is off by default on 12 GB iPhones.")
                    }
                }

                Section {
                    Picker("Speculative expert prefetch", selection: $draftPreemptPrefetchMode) {
                        Text("D1 Adaptive (Default)").tag(1)
                        Text("D1 Always (82%)").tag(2)
                        Text("Off").tag(0)
                        Text("D2 Wide (Experimental)").tag(3)
                    }
                    .pickerStyle(.menu)
                } footer: {
                    Text("D1 Adaptive (91% pure-EMA) stays idle during warm chat for peak sustained speed and engages automatically under heavy SSD pressure (+10–18%). D1 Always (82% + zero-copy) prefetches continuously for short bursts. Applies immediately without reload.")
                }

                if draftMaxCtx > 16384 && ModelWeightsManager.isSupportedIphoneA20 {
                    Section {
                        Picker("Long-context inference", selection: $draftLongPrefill) {
                            Text("Automatic").tag(HybridLongPrefill.automatic)
                            Text("ANE + NAX").tag(HybridLongPrefill.duo)
                            Text("ANE + NAX with Accelerate tail").tag(HybridLongPrefill.duoTail)
                            Text("Accelerate tail + compact drafts").tag(HybridLongPrefill.duoCompact)
                            Text("Accelerate tail + retrieval drafts").tag(HybridLongPrefill.duoRetrieval)
                        }
                        .pickerStyle(.menu)
                    } footer: {
                        if draftLongPrefill == .duoRetrieval {
                            Text("For questions about long documents. Uses matching passages to choose which experts to keep in memory. Recent terms and repeated phrases help draft replies. The full model checks every proposal. Choose the decode shared experts setting separately.")
                        } else if draftLongPrefill == .duoCompact {
                            Text("Uses ANE + NAX with the Accelerate tail. On long prompts, a smaller draft vocabulary can speed up replies. The full model checks every proposal. Speed varies by language and prompt.")
                        } else {
                            Text("ANE + NAX uses shared experts when the p3072 model is installed. Accelerate handles the final partial block of key and value projections.")
                        }
                    }
                }

                Section {
                    let outChoices = [0, 1024, 2048, 4096, 8192, 16384].filter { $0 == 0 || $0 <= draftMaxCtx }
                    let resolvedOut = HybridChatViewModel.resolvedMaxOutputTokens(
                        setting: draftMaxOut,
                        maxCtx: draftMaxCtx,
                        thinking: draftThinking
                    )
                    HStack(spacing: 6) {
                        ForEach(outChoices, id: \.self) { nOut in
                            Button(nOut == 0 ? "Auto" : "\(nOut / 1024)K") {
                                draftMaxOut = nOut
                            }
                            .buttonStyle(.bordered)
                            .tint(draftMaxOut == nOut ? .mint : .gray)
                            .font(.system(size: 12, weight: .semibold))
                            .frame(maxWidth: .infinity)
                        }
                    }
                    HStack {
                        Text("Max Tokens Per Turn")
                            .font(.subheadline).foregroundColor(.secondary)
                        Spacer()
                        Text(draftMaxOut == 0 ? "Auto · \(resolvedOut) tok" : "\(resolvedOut) tokens")
                            .font(.system(size: 12, weight: .semibold, design: .monospaced))
                            .foregroundColor(.mint)
                    }
                } header: {
                    Text("Max Output Tokens")
                } footer: {
                    Text("Applies immediately without reloading the engine. Auto scales with Context Window and Thinking Level (3K–16K). If a reply hits the cap mid-thought or mid-code, the harness auto-continues once or offers a 1-tap Continue button.")
                }

                Section {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text("Target Total RAM")
                                .font(.headline)
                            Spacer()
                            Text(String(format: "%.2f GB", draftTotalGB))
                                .font(.system(size: 20, weight: .bold, design: .monospaced))
                                .foregroundColor(.orange)
                        }

                        let hwBudget = vm.activeHardwareProfile.ramBudget
                        Slider(
                            value: $draftTotalGB,
                            in: hwBudget.minGB...max(hwBudget.minGB + 0.25, hwBudget.maxGB),
                            step: 0.25
                        )
                        .tint(.orange)

                        let recGB = hwBudget.recommendedGB

                        HStack {
                            Text(String(format: "%.2f GB (Safe)", hwBudget.minGB))
                                .font(.caption2).foregroundColor(.gray)
                            Spacer()
                            Text(String(format: "%.2f GB ★ Recommended", recGB))
                                .font(.caption2.weight(.semibold))
                                .foregroundColor(.green)
                            Spacer()
                            Text(String(format: "%.2f GB (Max)", hwBudget.maxGB))
                                .font(.caption2).foregroundColor(.gray)
                        }

                        HStack(spacing: 8) {
                            let presets = hwBudget.presetsGB
                            ForEach(presets.filter { $0 <= vm.maxSelectableTotalRamGB }, id: \.self) { preset in
                                let isSel = abs(draftTotalGB - preset) < 0.05
                                let isRec = abs(preset - recGB) < 0.05
                                let isResidentPreset = hwBudget.supportsHardwiredResident && abs(preset - hwBudget.maxGB) < 0.05
                                Button {
                                    draftTotalGB = preset
                                } label: {
                                    let label = isResidentPreset
                                        ? "Resident ★"
                                        : (isRec ? String(format: "%.3g GB ★", preset) : String(format: "%.3g GB", preset))
                                    Text(label)
                                        .font(.system(size: 13, weight: (isRec || isResidentPreset) ? .semibold : .regular))
                                        .lineLimit(1)
                                        .minimumScaleFactor(0.75)
                                        .frame(maxWidth: .infinity)
                                }
                                .buttonStyle(.bordered)
                                .tint(isSel ? .orange : ((isRec || isResidentPreset) ? .green : .gray))
                            }
                        }

                        Divider()

                        HStack {
                            Text("MoE Experts")
                                .font(.subheadline).foregroundColor(.secondary)
                            Spacer()
                            if vm.isLoaded && vm.loadedExpertsMiB > 0 {
                                if vm.loadedAllResident {
                                    let modeTag = vm.loadedMmapDirect ? "Resident mmap" : "Resident RAM"
                                    Text(String(format: "%.2f GiB · %@ (256/256 exp/L)", vm.loadedExpertsMiB / 1024.0, modeTag))
                                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                                        .foregroundColor(.green)
                                } else {
                                    let avgExp = max(1, vm.loadedSlruTotalSlots / 40)
                                    Text(String(format: "%.2f GiB SLRU · ~%d/256 exp/L (%.2f GiB model)", Double(previewCacheMiB) / 1024.0, avgExp, vm.loadedExpertsMiB / 1024.0))
                                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                                        .foregroundColor(.orange)
                                }
                            } else {
                                Text(String(format: "%.2f GB (%d MiB · ~%d/256 exp/L)", Double(previewCacheMiB) / 1024.0, previewCacheMiB, previewSlots))
                                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                                    .foregroundColor(.cyan)
                            }
                        }
                        HStack {
                            Text(vm.isLoaded && vm.loadedDenseMiB > 0 ? "Dense + Base + KV (\(draftKvFormat.label))" : "CoreAI ANE + MTP + Lazy KV Base")
                                .font(.subheadline).foregroundColor(.secondary)
                            Spacer()
                            if vm.isLoaded && vm.loadedDenseMiB > 0 {
                                let estBaseGiB = (vm.loadedDenseMiB + 1024.0 + Double(previewKvMiB)) / 1024.0
                                Text(String(format: "~%.2f GiB (%.2f dense + %.2f KV)", estBaseGiB, vm.loadedDenseMiB / 1024.0, Double(previewKvMiB) / 1024.0))
                                    .font(.system(size: 12, design: .monospaced))
                                    .foregroundColor(.gray)
                            } else {
                                Text(String(format: "~%.2f GB", HybridChatViewModel.baseEngineRamGB))
                                    .font(.system(size: 12, design: .monospaced))
                                    .foregroundColor(.gray)
                            }
                        }
                    }
                    .padding(.vertical, 2)
                } header: {
                    Text("Total RAM & MoE Cache Allocation")
                } footer: {
                    Text(vm.activeHardwareProfile.ramBudgetFooterNote)
                }

                Section("Live Device Memory") {
                    HStack {
                        Text("Device Physical RAM")
                        Spacer()
                        Text(String(format: "%.1f GB", vm.devicePhysicalRamGB))
                            .font(.system(.body, design: .monospaced))
                            .foregroundColor(.secondary)
                    }
                    if vm.processMemoryCeilingGB > 0 {
                        HStack {
                            Text("App Memory Limit")
                            Spacer()
                            let extLabel = vm.processMemoryCeilingGB >= 10.0 ? " (Extended)" : (vm.isGameModeExpandedMemory ? " (Game Mode)" : "")
                            Text(String(format: "%.2f GB%@", vm.processMemoryCeilingGB, extLabel))
                                .font(.system(.body, design: .monospaced))
                                .foregroundColor(vm.isGameModeExpandedMemory ? .green : .secondary)
                        }
                    }
                    HStack {
                        Text("Current App Footprint")
                        Spacer()
                        Text(String(format: "%.2f GB", vm.ramGB))
                            .font(.system(.body, design: .monospaced))
                            .foregroundColor(.orange)
                    }
                    HStack {
                        Text("Available Headroom")
                        Spacer()
                        Text(String(format: "%.2f GB", availGB))
                            .font(.system(.body, design: .monospaced))
                            .foregroundColor(availGB < 1.0 ? .red : .green)
                    }
                }

                Section {
                    HStack {
                        Text("Cache Schema")
                        Spacer()
                        Text(vm.cacheSchemaVersion)
                            .font(.system(size: 12, design: .monospaced))
                            .foregroundColor(.cyan)
                    }
                    HStack {
                        Text("Tracked OS Build")
                        Spacer()
                        Text(vm.cacheOsVersion)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundColor(.secondary)
                            .lineLimit(1)
                    }
                    HStack {
                        Text("Cached ANE Bundles")
                        Spacer()
                        Text("\(vm.cacheEntryCount) entries (Mode-\(ModelWeightsManager.aneBondedMode))")
                            .font(.system(size: 12, design: .monospaced))
                            .foregroundColor(.secondary)
                    }
                    if vm.isRebuildingCache {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 8) {
                                ProgressView()
                                    .tint(.cyan)
                                Text(vm.rebuildCacheDetail.isEmpty ? "Rebuilding CoreAI ANE cache..." : vm.rebuildCacheDetail)
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundColor(.cyan)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                            if vm.rebuildCacheTotal > 0 {
                                ProgressView(value: Double(vm.rebuildCacheStep), total: Double(vm.rebuildCacheTotal))
                                    .tint(.cyan)
                            }
                        }
                        .padding(.vertical, 4)
                    } else if !vm.rebuildCacheDetail.isEmpty {
                        Text(vm.rebuildCacheDetail)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundColor(vm.coreAiCacheError == nil ? .green : .orange)
                    }
                    Button(role: .destructive) {
                        vm.rebuildAneCacheAndReboot()
                    } label: {
                        Label(vm.isRebuildingCache ? "Rebuilding CoreAI Cache..." : "Clear & Rebuild CoreAI ANE Cache", systemImage: "arrow.triangle.2.circlepath")
                            .frame(maxWidth: .infinity)
                    }
                    .disabled(vm.isGenerating || vm.isLoading || vm.isRebuildingCache)
                } header: {
                    Text("CoreAI ANE Cache (Version Tracked)")
                } footer: {
                    Text("Clears stale entries and waits until every installed decode, shared-expert, and 10-chunk prefill ANE bundle finishes recompiling and reloads the engine. Context Window, Max Output, and Thinking Level changes run on Metal 4 GPU and never recompile ANE.")
                }

                #if os(macOS)
                Section {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("Weights & Models Folder")
                                .font(.subheadline)
                            Spacer()
                            if ModelWeightsManager.isUsingEnvDataDirOverride {
                                Text("ENV OVERRIDE")
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                    .foregroundColor(.orange)
                            } else if weightsMgr.isCustomWeightsDirActive {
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
                            .foregroundColor(.white.opacity(0.88))
                            .textSelection(.enabled)
                            .lineLimit(3)
                            .truncationMode(.middle)

                        HStack(spacing: 8) {
                            Button {
                                if let chosen = PlatformApp.chooseDirectory(
                                    initialURL: ModelWeightsManager.documentsDir,
                                    prompt: "Select Weights & Models Folder"
                                ) {
                                    weightsMgr.setCustomWeightsFolder(chosen) {
                                        vm.unloadEngine()
                                        if ModelWeightsManager.hasAllRequiredWeights() {
                                            vm.boot()
                                            dismiss()
                                        }
                                    }
                                }
                            } label: {
                                Label("Choose Folder…", systemImage: "folder.badge.gearshape")
                            }
                            .buttonStyle(.bordered)
                            .tint(.cyan)
                            .disabled(vm.isGenerating || vm.isLoading || weightsMgr.isDownloading || ModelWeightsManager.isUsingEnvDataDirOverride)

                            Button {
                                PlatformApp.revealInFinder(ModelWeightsManager.documentsDir)
                            } label: {
                                Label("Reveal in Finder", systemImage: "arrow.up.forward.square")
                            }
                            .buttonStyle(.bordered)

                            if weightsMgr.isCustomWeightsDirActive && !ModelWeightsManager.isUsingEnvDataDirOverride {
                                Button("Reset to Default") {
                                    weightsMgr.setCustomWeightsFolder(nil) {
                                        vm.unloadEngine()
                                        if ModelWeightsManager.hasAllRequiredWeights() {
                                            vm.boot()
                                            dismiss()
                                        }
                                    }
                                }
                                .buttonStyle(.bordered)
                                .tint(.orange)
                                .disabled(vm.isGenerating || vm.isLoading || weightsMgr.isDownloading)
                            }
                        }
                    }
                    .padding(.vertical, 2)
                } header: {
                    Text("macOS Storage Location")
                } footer: {
                    Text("Select a custom folder or external SSD to store and load Qwen4 weights, CoreAI ANE bundles, and chat sessions. Changing folders reloads the engine automatically when weights are present.")
                }
                #endif
            }
            .navigationTitle("Engine Settings")
            .platformInlineNavTitle()
            .interactiveDismissDisabled(vm.isRebuildingCache)
            .toolbar {
                ToolbarItem(placement: PlatformToolbarPlacement.leading) {
                    Button("Cancel") { dismiss() }
                        .disabled(vm.isRebuildingCache)
                }
                ToolbarItem(placement: PlatformToolbarPlacement.trailing) {
                    Button("Apply") { applyAndDismiss() }
                        .fontWeight(.bold)
                        .foregroundColor(.orange)
                        .disabled(vm.isGenerating || vm.isLoading || vm.isRebuildingCache)
                }
            }
            .onAppear {
                draftTotalGB = min(vm.maxSelectableTotalRamGB, max(vm.minSelectableTotalRamGB, vm.targetTotalRamGB))
                draftMaxCtx = vm.maxContextTokens
                draftMaxOut = vm.maxOutputTokens
                draftThinking = vm.thinkingLevel
                draftLongPrefill = vm.longPrefill
                draftKvFormat = vm.kvCacheFormat
                draftDecodeSharedMode = vm.decodeSharedMode
                draftPinExpertCache = vm.pinExpertCache
                draftPreemptPrefetchMode = vm.preemptPrefetchMode
                draftNaxInt8Prefill = vm.naxInt8Prefill
            }
        }
        #if os(macOS)
        .frame(minWidth: 540, minHeight: 620)
        #endif
        .preferredColorScheme(.dark)
    }
}

// MARK: - About Anemll Forge Sheet (Tap "Anemll Forge" Header Title)

private struct AboutAnemllForgeSheet: View {
    @ObservedObject var vm: HybridChatViewModel
    @Environment(\.dismiss) private var dismiss

    private var appVersion: String {
        let short = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "0.1.0"
        let build = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "1"
        return "v\(short) (\(build))"
    }

    private func ackRow(_ title: String, _ detail: String, url: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            if let u = URL(string: url) {
                Link(destination: u) {
                    HStack(spacing: 4) {
                        Text(title)
                            .font(.subheadline.weight(.semibold))
                            .foregroundColor(.cyan)
                        Image(systemName: "arrow.up.right.square")
                            .font(.caption2)
                            .foregroundColor(.cyan.opacity(0.8))
                    }
                }
            } else {
                Text(title)
                    .font(.subheadline.weight(.semibold))
                    .foregroundColor(.white)
            }
            Text(detail)
                .font(.caption)
                .foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.vertical, 2)
    }

    private func linkRow(_ label: String, subtitle: String, icon: String, url: String) -> some View {
        Group {
            if let u = URL(string: url) {
                Link(destination: u) {
                    HStack(spacing: 10) {
                        Image(systemName: icon)
                            .foregroundColor(.cyan)
                            .frame(width: 22)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(label)
                                .font(.subheadline.weight(.medium))
                                .foregroundColor(.white)
                            Text(subtitle)
                                .font(.caption2)
                                .foregroundColor(.secondary)
                                .lineLimit(1)
                        }
                        Spacer()
                        Image(systemName: "arrow.up.right")
                            .font(.caption)
                            .foregroundColor(.gray)
                    }
                }
            }
        }
    }

    var body: some View {
        NavigationStack {
            List {
                Section {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(alignment: .firstTextBaseline) {
                            Text("Anemll Forge")
                                .font(.title2.bold())
                                .foregroundColor(.white)
                            Spacer()
                            Text(appVersion)
                                .font(.system(size: 13, weight: .semibold, design: .monospaced))
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(Color.cyan.opacity(0.2))
                                .foregroundColor(.cyan)
                                .cornerRadius(6)
                        }
                        Text("Qwen4-35B-A3B (56.4B total params w/ Engram) · Alpha Research Preview")
                            .font(.caption)
                            .foregroundColor(.orange)
                        Text("On-device CoreAI ANE (Mode-\(ModelWeightsManager.aneBondedMode) INT8) + Metal 4 GPU + 8-Lane NVMe SSD Streaming + ANEMLL Dedup-MoE + Adaptive MTP5 Drafter on Apple Silicon (A18–A20 / M4–M6).")
                            .font(.caption)
                            .foregroundColor(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .padding(.vertical, 4)

                    HStack {
                        Text("Hardware Profile")
                        Spacer()
                        Text(vm.activeHardwareProfile.shortProfileSummary)
                            .font(.system(.caption2, design: .monospaced))
                            .foregroundColor(.green)
                            .multilineTextAlignment(.trailing)
                    }
                    HStack {
                        Text("CoreAI Cache Schema")
                        Spacer()
                        Text("\(vm.cacheSchemaVersion) (Mode-\(ModelWeightsManager.aneBondedMode))")
                            .font(.system(.caption, design: .monospaced))
                            .foregroundColor(.cyan)
                    }
                    HStack {
                        Text("OS Version")
                        Spacer()
                        Text(vm.cacheOsVersion)
                            .font(.system(.caption2, design: .monospaced))
                            .foregroundColor(.secondary)
                            .lineLimit(1)
                    }
                }

                Section("Repositories & Links") {
                    linkRow("Anemll Forge (qwen4-35B)", subtitle: "github.com/Anemll/anemll-forge/tree/qwen4-35B", icon: "chevron.left.forwardslash.chevron.right", url: "https://github.com/Anemll/anemll-forge/tree/qwen4-35B")
                    linkRow("Hugging Face Weights", subtitle: "huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE", icon: "cube.box.fill", url: "https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE")
                    linkRow("ANEMLL Flash-MoE (llama.cpp)", subtitle: "github.com/Anemll/anemll-flash-llama.cpp", icon: "bolt.fill", url: "https://github.com/Anemll/anemll-flash-llama.cpp")
                    linkRow("Public TestFlight Beta", subtitle: "testflight.apple.com/join/ThyEupev", icon: "airplane.circle.fill", url: "https://testflight.apple.com/join/ThyEupev")
                    linkRow("ANEMLL Project", subtitle: "anemll.com", icon: "globe", url: "https://anemll.com")
                }

                Section("Acknowledgments") {
                    ackRow(
                        "ggml-org / llama.cpp",
                        "GGUF format, K-quant & IQ2_S/IQ4_NL block layouts, and foundational Metal & MoE kernel designs. ANEMLL's original SSD-streamed MoE & Dedup-MoE algorithm was first built and validated in our anemll-flash-llama.cpp fork.",
                        url: "https://github.com/ggml-org/llama.cpp"
                    )
                    ackRow(
                        "Qwen Team (Alibaba Cloud)",
                        "Qwen4-35B-A3B hybrid Gated DeltaNet + QSA Sparse Attention + 256-expert MoE + Engram + MTP5 architecture and Apache-2.0 weights.",
                        url: "https://huggingface.co/Qwen"
                    )
                    ackRow(
                        "ISTA-DASLab",
                        "GSQ / RCO extreme low-bit IQ2_S routed expert and IQ4_NL Engram PLE quantization research.",
                        url: "https://huggingface.co/ISTA-DASLab"
                    )
                    ackRow(
                        "Unsloth AI",
                        "Qwen4 GGUF packaging, Engram PLE table extraction, and MTP5 community tooling.",
                        url: "https://huggingface.co/unsloth"
                    )
                    ackRow(
                        "Apple CoreAI & Metal 4 NAX",
                        "CoreAI Apple Neural Engine runtime (Mode-2 bonded compilation) and Metal 4.0 Hardware NAX tensor pipelines on A20 Pro.",
                        url: "https://developer.apple.com"
                    )
                    ackRow(
                        "Salvatore Sanfilippo (antirez/ds4)",
                        "Early Qwen4 standalone reference exploration.",
                        url: "https://github.com/antirez/ds4"
                    )
                }

                Section("Licenses") {
                    HStack {
                        Text("Anemll Forge App & Engine")
                        Spacer()
                        Text("MIT License")
                            .font(.system(.caption, design: .monospaced))
                            .foregroundColor(.green)
                    }
                    HStack {
                        Text("Qwen4-35B-A3B Model Weights")
                        Spacer()
                        Text("Apache-2.0")
                            .font(.system(.caption, design: .monospaced))
                            .foregroundColor(.secondary)
                    }
                    HStack {
                        Text("GGUF / Quant Format Heritage")
                        Spacer()
                        Text("MIT (ggml / llama.cpp)")
                            .font(.system(.caption, design: .monospaced))
                            .foregroundColor(.secondary)
                    }
                }
            }
            .navigationTitle("About")
            .platformInlineNavTitle()
            .toolbar {
                ToolbarItem(placement: PlatformToolbarPlacement.trailing) {
                    Button("Done") { dismiss() }
                        .fontWeight(.bold)
                }
            }
        }
        #if os(macOS)
        .frame(minWidth: 480, minHeight: 520)
        #endif
        .preferredColorScheme(.dark)
    }
}

// MARK: - Server Mode Dashboard (OpenAI-Compatible HTTP/SSE Server + Easy `pi` Connect)

private struct ServerModeDashboardView: View {
    @ObservedObject var vm: HybridChatViewModel
    @ObservedObject var server: AnemllServerController
    @State private var portText: String = ""
    @State private var copiedTag: String? = nil
    @State private var showModelsJson: Bool = false

    private var activeBaseURL: String {
        server.primaryConnectBaseURL
    }

    private var quickPiCmd: String {
        OpenAIServerHelpers.piQuickConnectCommand(
            baseURL: activeBaseURL,
            maxCtx: vm.maxContextTokens,
            maxOut: vm.effectiveMaxOutputTokens
        )
    }

    private var launchPiCmd: String {
        OpenAIServerHelpers.piLaunchOnlyCommand()
    }

    private var modelsJsonSnippet: String {
        OpenAIServerHelpers.piProviderJSON(
            baseURL: activeBaseURL,
            maxCtx: vm.maxContextTokens,
            maxOut: vm.effectiveMaxOutputTokens
        )
    }

    private var curlCmd: String {
        OpenAIServerHelpers.curlQuickTestCommand(baseURL: activeBaseURL)
    }

    private func copyWithFeedback(_ text: String, tag: String) {
        PlatformPasteboard.copy(text)
        copiedTag = tag
        Task { @MainActor in
            try? await Task.sleep(nanoseconds: 1_800_000_000)
            if copiedTag == tag { copiedTag = nil }
        }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                // 1. Live Server Status & Controls Card
                VStack(alignment: .leading, spacing: 12) {
                    HStack(spacing: 10) {
                        ZStack {
                            Circle()
                                .fill((server.isListening ? Color.green : Color.orange).opacity(0.22))
                                .frame(width: 34, height: 34)
                            Image(systemName: server.isListening ? "antenna.radiowaves.left.and.right" : "server.rack")
                                .font(.system(size: 16, weight: .bold))
                                .foregroundColor(server.isListening ? .green : .orange)
                        }
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Anemll Forge · Server Mode")
                                .font(.system(size: 17, weight: .bold, design: .rounded))
                                .foregroundColor(.white)
                            Text(server.statusLine)
                                .font(.system(size: 12, design: .monospaced))
                                .foregroundColor(server.isListening ? .green : .orange)
                        }
                        Spacer()
                        Button {
                            server.exitServerMode()
                        } label: {
                            Label("Chat Mode", systemImage: "bubble.left.and.bubble.right")
                                .font(.system(size: 12, weight: .semibold))
                        }
                        .buttonStyle(.bordered)
                        .tint(.cyan)
                    }

                    if !vm.isLoaded {
                        HStack(spacing: 8) {
                            if vm.isLoading {
                                ProgressView()
                                    .tint(.yellow)
                                    .scaleEffect(0.8)
                                Text(vm.loadStageDetail.isEmpty ? vm.statusText : vm.loadStageDetail)
                                    .font(.system(size: 11.5, design: .monospaced))
                                    .foregroundColor(.yellow)
                            } else {
                                Image(systemName: "exclamationmark.triangle.fill")
                                    .foregroundColor(.orange)
                                Text("Model not loaded yet — requests return 503 until weights are loaded.")
                                    .font(.system(size: 11.5, design: .monospaced))
                                    .foregroundColor(.orange)
                                Spacer()
                                Button("Load Model") { vm.boot() }
                                    .buttonStyle(.borderedProminent)
                                    .tint(.blue)
                                    .controlSize(.small)
                            }
                        }
                        .padding(8)
                        .background(Color.yellow.opacity(0.10))
                        .cornerRadius(8)
                    }

                    if server.activeRequests > 0 {
                        let accent: Color = server.isPrefilling ? .yellow : .cyan
                        let activityText: String = server.activeActivityLine.isEmpty ? "Processing request..." : server.activeActivityLine
                        let tpsText: String? = {
                            if server.isPrefilling && server.lastPrefillTps > 0 {
                                return server.lastPrefillTps >= 100
                                    ? String(format: "%.0f t/s", server.lastPrefillTps)
                                    : String(format: "%.1f t/s", server.lastPrefillTps)
                            }
                            if !server.isPrefilling && server.lastDecodeTps > 0 {
                                return String(format: "%.1f t/s", server.lastDecodeTps)
                            }
                            return nil
                        }()
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 8) {
                                ProgressView()
                                    .tint(accent)
                                    .scaleEffect(0.75)
                                Text(activityText)
                                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                                    .foregroundColor(accent)
                                    .lineLimit(2)
                                Spacer(minLength: 4)
                                if let tpsText {
                                    Text(tpsText)
                                        .font(.system(size: 11.5, weight: .bold, design: .monospaced))
                                        .foregroundColor(accent)
                                }
                            }
                            if server.isPrefilling && server.prefillTotalTokens > 0 {
                                let frac = min(1.0, max(0.0, Double(server.prefillDoneTokens) / Double(max(1, server.prefillTotalTokens))))
                                ProgressView(value: frac)
                                    .progressViewStyle(.linear)
                                    .tint(.yellow)
                            }
                        }
                        .padding(10)
                        .background(accent.opacity(0.12))
                        .overlay(RoundedRectangle(cornerRadius: 8).stroke(accent.opacity(0.35), lineWidth: 1))
                        .cornerRadius(8)
                    }

                    if let err = server.lastError {
                        HStack(spacing: 8) {
                            Image(systemName: "exclamationmark.octagon.fill")
                                .foregroundColor(.red)
                            Text(err)
                                .font(.system(size: 11.5, design: .monospaced))
                                .foregroundColor(.red.opacity(0.95))
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        .padding(8)
                        .background(Color.red.opacity(0.14))
                        .cornerRadius(8)
                    }

                    // Endpoint & Model Info
                    VStack(alignment: .leading, spacing: 6) {
                        endpointRow(label: "API Base URL", value: activeBaseURL, copyTag: "url")
                        if server.allowLanAccess, let lan = server.lanBaseURL, lan != server.localhostBaseURL {
                            endpointRow(label: "Localhost URL", value: server.localhostBaseURL, copyTag: "local")
                        }
                        endpointRow(label: "Model ID", value: OpenAIServerHelpers.modelId, copyTag: "model")
                    }
                    .padding(10)
                    .background(Color.black.opacity(0.35))
                    .cornerRadius(9)

                    // Network Scope & Port Controls
                    VStack(alignment: .leading, spacing: 10) {
                        Toggle(isOn: Binding(
                            get: { server.allowLanAccess },
                            set: { newVal in server.updateConfig(port: server.port, allowLan: newVal) }
                        )) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Allow Local Network (LAN) Access")
                                    .font(.system(size: 13.5, weight: .semibold))
                                    .foregroundColor(.white)
                                Text(server.allowLanAccess
                                     ? "Bound to 0.0.0.0:\(String(server.port)) (Bonjour advertised — requests OS local network / firewall permission)"
                                     : "Bound to 127.0.0.1:\(String(server.port)) (this device only — enable LAN to connect from another Mac)")
                                    .font(.system(size: 11))
                                    .foregroundColor(.gray)
                            }
                        }
                        .tint(.green)

                        Toggle(isOn: Binding(
                            get: { server.preventSleep },
                            set: { newVal in server.setPreventSleep(newVal) }
                        )) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Prevent Sleep while Serving")
                                    .font(.system(size: 13.5, weight: .semibold))
                                    .foregroundColor(.white)
                                #if os(macOS)
                                Text(server.preventSleep
                                     ? "System & display sleep disabled while server is listening"
                                     : "System may sleep when idle — enable for unattended pi sessions")
                                    .font(.system(size: 11))
                                    .foregroundColor(.gray)
                                #else
                                Text(server.preventSleep
                                     ? "Auto-lock disabled while server is listening (recommended for LAN serving)"
                                     : "Screen may auto-lock and suspend incoming requests when idle")
                                    .font(.system(size: 11))
                                    .foregroundColor(.gray)
                                #endif
                            }
                        }
                        .tint(.orange)

                        #if os(macOS)   // not tested on iPhone yet
                        Toggle(isOn: Binding(
                            get: { server.samplingEnabled },
                            set: { newVal in server.setSampling(newVal) }
                        )) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Follow Client Temperature")
                                    .font(.system(size: 13.5, weight: .semibold))
                                    .foregroundColor(.white)
                                Text(server.samplingEnabled
                                     ? "Requests that send a temperature get varied answers; others stay deterministic"
                                     : "Off: always the most likely token, whatever temperature the client sends")
                                    .font(.system(size: 11))
                                    .foregroundColor(.gray)
                            }
                        }
                        .tint(.blue)
                        #endif

                        HStack(spacing: 8) {
                            Text("Port:")
                                .font(.system(size: 12.5, weight: .semibold))
                                .foregroundColor(.secondary)
                            ForEach([8081, 8080, 11434], id: \.self) { preset in
                                Button(String(preset)) {
                                    portText = String(preset)
                                    server.updateConfig(port: preset, allowLan: server.allowLanAccess)
                                }
                                .buttonStyle(.bordered)
                                .tint(server.port == preset ? .green : .gray)
                                .controlSize(.small)
                            }
                            TextField("Port", text: $portText)
                                .font(.system(size: 12.5, design: .monospaced))
                                .frame(width: 68)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 4)
                                .background(Color.white.opacity(0.08))
                                .cornerRadius(6)
                                .onSubmit {
                                    if let p = Int(portText.trimmingCharacters(in: .whitespaces)) {
                                        server.updateConfig(port: p, allowLan: server.allowLanAccess)
                                    }
                                }
                            Spacer()
                            Button {
                                if server.isListening { server.stop() } else { server.start() }
                            } label: {
                                Label(server.isListening ? "Stop Server" : "Start Server",
                                      systemImage: server.isListening ? "stop.fill" : "play.fill")
                                    .font(.system(size: 12.5, weight: .semibold))
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(server.isListening ? .red : .green)
                            .controlSize(.small)
                        }
                    }
                }
                .padding(14)
                .background(Color.white.opacity(0.06))
                .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.white.opacity(0.14), lineWidth: 1))
                .cornerRadius(12)

                // 2. Easy `pi` Connect Card
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Label("Connect in pi (Coding Agent)", systemImage: "terminal.fill")
                            .font(.system(size: 15, weight: .bold))
                            .foregroundColor(.cyan)
                        Spacer()
                        Text("OpenAI API · Tools · Thinking · KV Reuse")
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundColor(.gray)
                    }

                    Text("1. One-click setup + launch (registers `\(OpenAIServerHelpers.providerId)` in ~/.pi/agent/models.json and starts pi):")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundColor(.white.opacity(0.88))

                    copyableCommandBlock(text: quickPiCmd, tag: "pi-quick", buttonLabel: "Copy Setup + Launch")

                    Text("2. Launch pi again anytime once configured:")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundColor(.white.opacity(0.88))

                    copyableCommandBlock(text: launchPiCmd, tag: "pi-launch", buttonLabel: "Copy Launch")

                    Text("3. Quick curl verification:")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundColor(.white.opacity(0.88))

                    copyableCommandBlock(text: curlCmd, tag: "curl", buttonLabel: "Copy curl")

                    DisclosureGroup(isExpanded: $showModelsJson) {
                        VStack(alignment: .leading, spacing: 6) {
                            copyableCommandBlock(text: modelsJsonSnippet, tag: "models-json", buttonLabel: "Copy JSON")
                        }
                        .padding(.top, 6)
                    } label: {
                        Text("Show ~/.pi/agent/models.json provider snippet")
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundColor(.cyan.opacity(0.9))
                    }
                }
                .padding(14)
                .background(Color.cyan.opacity(0.07))
                .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.cyan.opacity(0.28), lineWidth: 1))
                .cornerRadius(12)

                // 3. Live Request Log Card
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Label("Live Server Activity", systemImage: "list.bullet.rectangle")
                            .font(.system(size: 14, weight: .bold))
                            .foregroundColor(.white)
                        Spacer()
                        Text("Requests: \(server.totalRequests) · Active: \(server.activeRequests)")
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundColor(.gray)
                    }

                    if server.recentLogs.isEmpty {
                        Text("Waiting for requests on \(activeBaseURL)…")
                            .font(.system(size: 12, design: .monospaced))
                            .foregroundColor(.gray)
                            .padding(.vertical, 8)
                    } else {
                        ForEach(server.recentLogs) { entry in
                            HStack(alignment: .firstTextBaseline, spacing: 8) {
                                Text(entry.timestamp, style: .time)
                                    .font(.system(size: 10.5, design: .monospaced))
                                    .foregroundColor(.gray)
                                Text(String(entry.statusCode))
                                    .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                                    .foregroundColor(entry.statusCode < 300 ? .green : (entry.statusCode < 500 ? .orange : .red))
                                Text("\(entry.method) \(entry.path)")
                                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                    .foregroundColor(.cyan)
                                Text(entry.summary)
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundColor(.white.opacity(0.85))
                                    .lineLimit(2)
                                Spacer(minLength: 0)
                            }
                            .padding(.vertical, 3)
                            Divider().background(Color.white.opacity(0.08))
                        }
                    }
                }
                .padding(14)
                .background(Color.white.opacity(0.05))
                .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.white.opacity(0.12), lineWidth: 1))
                .cornerRadius(12)
            }
            .padding(14)
        }
        .background(Color.black)
        .onAppear {
            portText = "\(server.port)"
            server.refreshNetworkInfo()
        }
    }

    private func endpointRow(label: String, value: String, copyTag: String) -> some View {
        HStack(spacing: 8) {
            Text(label)
                .font(.system(size: 11.5, weight: .semibold))
                .foregroundColor(.gray)
                .frame(width: 96, alignment: .leading)
            Text(value)
                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                .foregroundColor(.green)
                .textSelection(.enabled)
                .lineLimit(1)
                .truncationMode(.middle)
            Spacer()
            Button {
                copyWithFeedback(value, tag: copyTag)
            } label: {
                Label(copiedTag == copyTag ? "Copied" : "Copy",
                      systemImage: copiedTag == copyTag ? "checkmark" : "doc.on.doc")
                    .font(.system(size: 11, weight: .semibold))
            }
            .buttonStyle(.bordered)
            .tint(copiedTag == copyTag ? .green : .gray)
            .controlSize(.mini)
        }
    }

    private func copyableCommandBlock(text: String, tag: String, buttonLabel: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            ScrollView(.horizontal, showsIndicators: false) {
                Text(text)
                    .font(.system(size: 11.5, design: .monospaced))
                    .foregroundColor(.white.opacity(0.92))
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.black.opacity(0.55))
            .cornerRadius(7)

            HStack {
                Spacer()
                Button {
                    copyWithFeedback(text, tag: tag)
                } label: {
                    Label(copiedTag == tag ? "Copied!" : buttonLabel,
                          systemImage: copiedTag == tag ? "checkmark.circle.fill" : "doc.on.doc")
                        .font(.system(size: 11.5, weight: .semibold))
                }
                .buttonStyle(.borderedProminent)
                .tint(copiedTag == tag ? .green : .cyan)
                .controlSize(.small)
            }
        }
    }
}

// MARK: - Native In-App Gmail Email Reader Sheet (Opens Exact Email Directly on iOS & macOS)

private struct GmailReaderSheet: View {
    let message: GmailFullMessage
    let onOpenExternalURL: (URL) -> Void
    @Environment(\.dismiss) private var dismiss

    private var renderedHTML: String {
        if let rawHTML = message.htmlBody, !rawHTML.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            let lower = rawHTML.lowercased()
            if lower.contains("<html") {
                return rawHTML
            }
            return """
            <!doctype html>
            <html>
            <head>
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <style>
            body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; font-size: 15px; line-height: 1.5; margin: 14px; color: #1c1c1e; background: #ffffff; word-wrap: break-word; }
            img { max-width: 100%; height: auto; }
            a { color: #0a66c2; }
            pre, code { white-space: pre-wrap; word-break: break-word; }
            </style>
            </head>
            <body>\(rawHTML)</body>
            </html>
            """
        }
        let escaped = message.body
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
            .replacingOccurrences(of: "\n", with: "<br>")
        return """
        <!doctype html>
        <html>
        <head>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <style>
        body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; font-size: 15px; line-height: 1.55; margin: 16px; color: #f2f2f7; background: #14161c; word-wrap: break-word; }
        a { color: #64d2ff; }
        </style>
        </head>
        <body>\(escaped)</body>
        </html>
        """
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                VStack(alignment: .leading, spacing: 6) {
                    Text(message.summary.subject)
                        .font(.headline)
                        .foregroundColor(.primary)
                        .fixedSize(horizontal: false, vertical: true)
                    HStack(spacing: 6) {
                        Text("From:")
                            .font(.caption.weight(.semibold))
                            .foregroundColor(.secondary)
                        Text(message.summary.from)
                            .font(.caption)
                            .foregroundColor(.primary)
                            .lineLimit(1)
                    }
                    if !message.summary.date.isEmpty {
                        Text(message.summary.date)
                            .font(.caption2)
                            .foregroundColor(.secondary)
                    }
                    if !message.links.isEmpty {
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 6) {
                                ForEach(message.links.prefix(5)) { link in
                                    if let u = URL(string: link.url) {
                                        Button {
                                            dismiss()
                                            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
                                                onOpenExternalURL(u)
                                            }
                                        } label: {
                                            Label(link.title, systemImage: "arrow.up.right.square")
                                                .font(.caption2.weight(.semibold))
                                                .lineLimit(1)
                                        }
                                        .buttonStyle(.bordered)
                                        .tint(.cyan)
                                        .controlSize(.mini)
                                    }
                                }
                            }
                        }
                        .padding(.top, 2)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(Color(red: 0.10, green: 0.11, blue: 0.15))

                Divider()

                GmailHTMLWebView(html: renderedHTML) { url in
                    dismiss()
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
                        onOpenExternalURL(url)
                    }
                }
            }
            .navigationTitle("Email")
            #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Done") { dismiss() }
                }
                ToolbarItemGroup(placement: .primaryAction) {
                    if let mailURL = message.summary.appleMailURL {
                        Button {
                            onOpenExternalURL(mailURL)
                        } label: {
                            Label("Mail", systemImage: "envelope.open")
                        }
                    }
                    if let webURL = URL(string: message.summary.webURL) {
                        Button {
                            dismiss()
                            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
                                onOpenExternalURL(webURL)
                            }
                        } label: {
                            Label("Web", systemImage: "safari")
                        }
                    }
                }
            }
        }
        #if os(macOS)
        .frame(minWidth: 640, minHeight: 560)
        #endif
    }
}

#if os(iOS)
private struct GmailHTMLWebView: UIViewRepresentable {
    let html: String
    let onOpenLink: (URL) -> Void

    func makeCoordinator() -> Coordinator { Coordinator(onOpenLink: onOpenLink) }

    func makeUIView(context: Context) -> WKWebView {
        let cfg = WKWebViewConfiguration()
        cfg.defaultWebpagePreferences.allowsContentJavaScript = false
        let wv = WKWebView(frame: .zero, configuration: cfg)
        wv.navigationDelegate = context.coordinator
        wv.loadHTMLString(html, baseURL: nil)
        return wv
    }

    func updateUIView(_ uiView: WKWebView, context: Context) {}

    final class Coordinator: NSObject, WKNavigationDelegate {
        let onOpenLink: (URL) -> Void
        init(onOpenLink: @escaping (URL) -> Void) { self.onOpenLink = onOpenLink }

        func webView(
            _ webView: WKWebView,
            decidePolicyFor navigationAction: WKNavigationAction,
            decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
        ) {
            if navigationAction.navigationType == .linkActivated, let url = navigationAction.request.url {
                onOpenLink(url)
                decisionHandler(.cancel)
                return
            }
            decisionHandler(.allow)
        }
    }
}
#elseif os(macOS)
private struct GmailHTMLWebView: NSViewRepresentable {
    let html: String
    let onOpenLink: (URL) -> Void

    func makeCoordinator() -> Coordinator { Coordinator(onOpenLink: onOpenLink) }

    func makeNSView(context: Context) -> WKWebView {
        let cfg = WKWebViewConfiguration()
        cfg.defaultWebpagePreferences.allowsContentJavaScript = false
        let wv = WKWebView(frame: .zero, configuration: cfg)
        wv.navigationDelegate = context.coordinator
        wv.loadHTMLString(html, baseURL: nil)
        return wv
    }

    func updateNSView(_ nsView: WKWebView, context: Context) {}

    final class Coordinator: NSObject, WKNavigationDelegate {
        let onOpenLink: (URL) -> Void
        init(onOpenLink: @escaping (URL) -> Void) { self.onOpenLink = onOpenLink }

        func webView(
            _ webView: WKWebView,
            decidePolicyFor navigationAction: WKNavigationAction,
            decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
        ) {
            if navigationAction.navigationType == .linkActivated, let url = navigationAction.request.url {
                onOpenLink(url)
                decisionHandler(.cancel)
                return
            }
            decisionHandler(.allow)
        }
    }
}
#endif

// MARK: - Camera Capture Sheet (iOS UIImagePickerController + macOS AVCaptureSession)

#if os(iOS)
private struct IOSCameraCaptureSheet: UIViewControllerRepresentable {
    let onCapture: (Data) -> Void
    let onCancel: () -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(onCapture: onCapture, onCancel: onCancel)
    }

    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.cameraCaptureMode = .photo
        picker.allowsEditing = false
        picker.delegate = context.coordinator
        return picker
    }

    func updateUIViewController(_ uiViewController: UIImagePickerController, context: Context) {}

    final class Coordinator: NSObject, UINavigationControllerDelegate, UIImagePickerControllerDelegate {
        let onCapture: (Data) -> Void
        let onCancel: () -> Void
        init(onCapture: @escaping (Data) -> Void, onCancel: @escaping () -> Void) {
            self.onCapture = onCapture
            self.onCancel = onCancel
        }

        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) {
            onCancel()
        }

        func imagePickerController(
            _ picker: UIImagePickerController,
            didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]
        ) {
            if let img = info[.originalImage] as? UIImage,
               let jpeg = img.jpegData(compressionQuality: 0.90) {
                onCapture(jpeg)
            } else {
                onCancel()
            }
        }
    }
}
#elseif os(macOS)
private final class UncheckedAVSessionBox: @unchecked Sendable {
    let session: AVCaptureSession
    init(_ session: AVCaptureSession) { self.session = session }
}

@MainActor
private final class MacCameraController: NSObject, ObservableObject, AVCapturePhotoCaptureDelegate {
    let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "com.anemll.forge.macCamera")
    private let photoOutput = AVCapturePhotoOutput()
    @Published var errorMessage: String? = nil
    @Published var isCapturing: Bool = false
    private var onCaptured: ((Data) -> Void)?
    private var isConfigured: Bool = false

    func start() {
        guard !session.isRunning else { return }
        if !isConfigured {
            session.beginConfiguration()
            session.sessionPreset = .photo
            guard let device = AVCaptureDevice.default(for: .video),
                  let input = try? AVCaptureDeviceInput(device: device),
                  session.canAddInput(input) else {
                session.commitConfiguration()
                errorMessage = "Could not open camera input."
                return
            }
            session.addInput(input)
            if session.canAddOutput(photoOutput) {
                session.addOutput(photoOutput)
            }
            session.commitConfiguration()
            isConfigured = true
        }
        let box = UncheckedAVSessionBox(session)
        sessionQueue.async {
            if !box.session.isRunning {
                box.session.startRunning()
            }
        }
    }

    func stop() {
        let box = UncheckedAVSessionBox(session)
        sessionQueue.async {
            if box.session.isRunning {
                box.session.stopRunning()
            }
        }
    }

    func capturePhoto(completion: @escaping (Data) -> Void) {
        guard !isCapturing else { return }
        isCapturing = true
        onCaptured = completion
        let settings = AVCapturePhotoSettings()
        photoOutput.capturePhoto(with: settings, delegate: self)
    }

    nonisolated func photoOutput(
        _ output: AVCapturePhotoOutput,
        didFinishProcessingPhoto photo: AVCapturePhoto,
        error: Error?
    ) {
        let errDesc = error?.localizedDescription
        let raw = errDesc == nil ? photo.fileDataRepresentation() : nil
        Task { @MainActor [weak self] in
            guard let self else { return }
            self.isCapturing = false
            if let errDesc {
                self.errorMessage = errDesc
                return
            }
            guard let raw else {
                self.errorMessage = "Failed to capture image data."
                return
            }
            self.stop()
            let cb = self.onCaptured
            self.onCaptured = nil
            cb?(raw)
        }
    }
}

private struct MacCameraPreviewNSView: NSViewRepresentable {
    let session: AVCaptureSession

    func makeNSView(context: Context) -> NSView {
        let view = NSView(frame: .zero)
        view.wantsLayer = true
        let preview = AVCaptureVideoPreviewLayer(session: session)
        preview.videoGravity = .resizeAspectFill
        preview.frame = view.bounds
        preview.autoresizingMask = [.layerWidthSizable, .layerHeightSizable]
        view.layer?.addSublayer(preview)
        return view
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        nsView.layer?.sublayers?.first?.frame = nsView.bounds
    }
}

private struct MacCameraCaptureSheet: View {
    let onCapture: (Data) -> Void
    let onCancel: () -> Void
    @StateObject private var cam = MacCameraController()

    var body: some View {
        VStack(spacing: 12) {
            HStack {
                Text("Take Photo (CoreAI ANE Vision)")
                    .font(.headline)
                Spacer()
                Button("Cancel") {
                    cam.stop()
                    onCancel()
                }
            }

            if let err = cam.errorMessage {
                Text(err)
                    .foregroundColor(.red)
                    .font(.caption)
                    .frame(maxWidth: .infinity, minHeight: 280)
            } else {
                MacCameraPreviewNSView(session: cam.session)
                    .frame(minWidth: 480, minHeight: 340)
                    .clipShape(RoundedRectangle(cornerRadius: 12))
            }

            HStack {
                Spacer()
                Button {
                    cam.capturePhoto(completion: onCapture)
                } label: {
                    Label(cam.isCapturing ? "Capturing..." : "Capture Photo", systemImage: "camera.circle.fill")
                        .font(.system(size: 14, weight: .semibold))
                        .padding(.horizontal, 14)
                        .padding(.vertical, 6)
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
                .foregroundColor(.black)
                .disabled(cam.isCapturing || cam.errorMessage != nil)
                Spacer()
            }
        }
        .padding(16)
        .frame(minWidth: 520, minHeight: 430)
        .onAppear { cam.start() }
        .onDisappear { cam.stop() }
    }
}
#endif
