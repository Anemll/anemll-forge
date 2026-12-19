import Foundation
import CryptoKit
import Combine
import UserNotifications

// MARK: - Periodic Agent Task Model & Pure Schedule Math

struct AgentScheduledTask: Codable, Identifiable, Equatable, Sendable {
    var id: String
    var title: String
    var prompt: String
    /// Periodic interval in minutes (>= 5) when `dailyTime` is nil.
    var intervalMinutes: Int?
    /// Optional local 24-hour daily run time formatted as "HH:MM" (e.g. "08:00").
    var dailyTime: String?
    var enabled: Bool
    var createdAt: Date
    var lastRunAt: Date?
    var nextRunAt: Date
    var lastStatus: String
    var lastOutputPreview: String
    var lastOutputPath: String?
    // Optional for old schedules. A value here alone never authorizes mailbox access.
    var privateGmail: Bool?

    func grantFingerprint(account: String) -> String {
        let fields = [id, title, prompt, dailyTime ?? "", String(intervalMinutes ?? 0), account]
        let data = Data(fields.map { "\($0.utf8.count):\($0)" }.joined().utf8)
        return Data(SHA256.hash(data: data)).base64EncodedString()
    }

    var scheduleSummary: String {
        if let dt = dailyTime, !dt.isEmpty {
            return "Daily \(dt)"
        }
        let mins = max(5, intervalMinutes ?? 60)
        if mins % 1440 == 0 {
            let days = mins / 1440
            return days == 1 ? "Every 24h" : "Every \(days)d"
        }
        if mins % 60 == 0 {
            let hrs = mins / 60
            return hrs == 1 ? "Every 1h" : "Every \(hrs)h"
        }
        return "Every \(mins)m"
    }
}

enum AgentTaskScheduleMath {
    /// Parses "HH:MM" (24-hour) into `(hour, minute)`.
    static func parseDailyTime(_ raw: String?) -> (hour: Int, minute: Int)? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let parts = trimmed.split(separator: ":")
        guard parts.count == 2,
              let h = Int(parts[0]), let m = Int(parts[1]),
              (0...23).contains(h), (0...59).contains(m) else {
            return nil
        }
        return (h, m)
    }

    static func normalizedDailyTime(_ raw: String?) -> String? {
        guard let (h, m) = parseDailyTime(raw) else { return nil }
        return String(format: "%02d:%02d", h, m)
    }

    /// Computes the next run date strictly after `reference`.
    static func computeNextRun(
        after reference: Date,
        intervalMinutes: Int?,
        dailyTime: String?,
        calendar: Calendar = .current
    ) -> Date {
        if let (hour, minute) = parseDailyTime(dailyTime) {
            var comps = calendar.dateComponents([.year, .month, .day], from: reference)
            comps.hour = hour
            comps.minute = minute
            comps.second = 0
            if let todaySlot = calendar.date(from: comps) {
                if todaySlot > reference {
                    return todaySlot
                }
                if let tomorrowSlot = calendar.date(byAdding: .day, value: 1, to: todaySlot) {
                    return tomorrowSlot
                }
            }
        }
        let mins = max(5, min(10080, intervalMinutes ?? 60))
        return reference.addingTimeInterval(TimeInterval(mins * 60))
    }

    static func makeSlug(from title: String) -> String {
        let lower = title.lowercased()
        let cleaned = lower.replacingOccurrences(of: #"[^a-z0-9]+"#, with: "-", options: .regularExpression)
            .trimmingCharacters(in: CharacterSet(charactersIn: "-"))
        let base = cleaned.isEmpty ? "task" : String(cleaned.prefix(24))
        let suffix = String(UUID().uuidString.prefix(4)).lowercased()
        return "\(base)-\(suffix)"
    }
}

// MARK: - On-Device Periodic Agent Task Scheduler

@MainActor
final class AgentTaskScheduler: ObservableObject {
    static let shared = AgentTaskScheduler()

    @Published private(set) var tasks: [AgentScheduledTask] = []
    @Published private(set) var activeTaskId: String? = nil
    @Published private(set) var lastSchedulerMessage: String = ""

    /// Registered by `HybridChatViewModel` to execute a due/manual task in Agent Mode.
    /// Returns `true` if the turn was started (engine loaded & idle), `false` to retry on the next tick.
    var onExecuteTask: ((AgentScheduledTask) -> Bool)?

    @Published private(set) var privateResults: [String: String] = [:]
    private let preferences: UserDefaults

    // Grants live outside the agent-writable task file, and bind the entire instruction and account.
    func permitsGmail(_ task: AgentScheduledTask, account: String) -> Bool {
        task.privateGmail == true && !account.isEmpty &&
        preferences.string(forKey: "forge.mail.task." + task.id) == task.grantFingerprint(account: account)
    }

    func authorizeGmail(_ task: AgentScheduledTask, account: String) {
        guard !account.isEmpty, let index = tasks.firstIndex(of: task) else { return }
        privateResults[task.id] = nil
        tasks[index].privateGmail = true
        tasks[index].lastOutputPreview = ""
        tasks[index].lastOutputPath = nil
        preferences.set(task.grantFingerprint(account: account), forKey: "forge.mail.task." + task.id)
        save()
    }

    func clearPrivateResults() {
        privateResults.removeAll()
    }

    func forgetGmailAccess() {
        clearPrivateResults()
        let privateIds = Set(tasks.filter { $0.privateGmail == true }.map(\.id))
        queuedManualTaskIds.removeAll { privateIds.contains($0) }
        for task in tasks where task.privateGmail == true {
            preferences.removeObject(forKey: "forge.mail.task." + task.id)
            setEnabled(id: task.id, enabled: false)
        }
    }

    private let customStorageURL: URL?
    private var tickTask: Task<Void, Never>? = nil
    private var queuedManualTaskIds: [String] = []

    init(storageURL: URL? = nil, preferences: UserDefaults = .standard) {
        self.preferences = preferences
        self.customStorageURL = storageURL
        load()
    }

    private var storeURL: URL {
        if let customStorageURL { return customStorageURL }
        return Qwen4AgentToolExecutor.workspaceDir.appendingPathComponent("scheduled_tasks.json")
    }

    private var tasksOutputDir: URL {
        let base = customStorageURL?.deletingLastPathComponent() ?? Qwen4AgentToolExecutor.workspaceDir
        let dir = base.appendingPathComponent("tasks")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    func load() {
        let url = storeURL
        guard let data = try? Data(contentsOf: url) else {
            tasks = []
            return
        }
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        if let decoded = try? dec.decode([AgentScheduledTask].self, from: data) {
            var seen = Set<String>()
            tasks = decoded.filter { task in
                !task.id.isEmpty && !task.id.contains("/") && !task.id.contains("..") && seen.insert(task.id).inserted
            }
            // Recognize old presets for the upgrade UI only. Never infer permission from their text.
            for index in tasks.indices where tasks[index].privateGmail == nil &&
                tasks[index].prompt.lowercased().contains("gmail(action=") {
                tasks[index].privateGmail = true
                tasks[index].enabled = false
                tasks[index].lastOutputPreview = ""
                tasks[index].lastOutputPath = nil
            }
        }
    }

    func clearHistory() throws {
        try ForgeHistory.clear(in: storeURL.deletingLastPathComponent())
        clearPrivateResults()
        for index in tasks.indices {
            tasks[index].lastOutputPreview = ""
            tasks[index].lastOutputPath = nil
        }
        try writeTasks()
    }

    func save() {
        do { try writeTasks() }
        catch { lastSchedulerMessage = "Could not save tasks." }
    }

    private func writeTasks() throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        enc.dateEncodingStrategy = .iso8601
        let data = try enc.encode(tasks)
        let dir = storeURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try data.write(to: storeURL, options: .atomic)
    }

    func startHeartbeat() {
        guard tickTask == nil else { return }
        tickTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 30_000_000_000)
                if Task.isCancelled { break }
                self?.checkDueTasks()
            }
        }
    }

    func stopHeartbeat() {
        tickTask?.cancel()
        tickTask = nil
    }

    @discardableResult
    func addTask(
        title: String,
        prompt: String,
        intervalMinutes: Int? = nil,
        dailyTime: String? = nil,
        enabled: Bool = true,
        now: Date = Date()
    ) -> AgentScheduledTask {
        let cleanTitle = title.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanPrompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let normDaily = AgentTaskScheduleMath.normalizedDailyTime(dailyTime)
        let effInterval: Int? = normDaily == nil ? max(5, min(10080, intervalMinutes ?? 60)) : nil
        let nextRun = AgentTaskScheduleMath.computeNextRun(
            after: now,
            intervalMinutes: effInterval,
            dailyTime: normDaily
        )
        let task = AgentScheduledTask(
            id: AgentTaskScheduleMath.makeSlug(from: cleanTitle),
            title: cleanTitle.isEmpty ? "Scheduled Task" : cleanTitle,
            prompt: cleanPrompt,
            intervalMinutes: effInterval,
            dailyTime: normDaily,
            enabled: enabled,
            createdAt: now,
            lastRunAt: nil,
            nextRunAt: nextRun,
            lastStatus: "pending",
            lastOutputPreview: "",
            lastOutputPath: nil
        )
        tasks.append(task)
        save()
        requestNotificationPermissionIfNeeded()
        return task
    }

    @discardableResult
    func updateTask(
        id: String,
        title: String? = nil,
        prompt: String? = nil,
        intervalMinutes: Int? = nil,
        dailyTime: String? = nil,
        enabled: Bool? = nil,
        now: Date = Date()
    ) -> AgentScheduledTask? {
        guard let idx = tasks.firstIndex(where: { $0.id == id }) else { return nil }
        if let title, !title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            tasks[idx].title = title.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if let prompt, !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            tasks[idx].prompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if let dailyTime {
            if let norm = AgentTaskScheduleMath.normalizedDailyTime(dailyTime) {
                tasks[idx].dailyTime = norm
                tasks[idx].intervalMinutes = nil
            } else if dailyTime.isEmpty {
                tasks[idx].dailyTime = nil
            }
        }
        if let intervalMinutes {
            tasks[idx].dailyTime = nil
            tasks[idx].intervalMinutes = max(5, min(10080, intervalMinutes))
        }
        if let enabled {
            tasks[idx].enabled = enabled
        }
        if intervalMinutes != nil || dailyTime != nil || enabled == true {
            tasks[idx].nextRunAt = AgentTaskScheduleMath.computeNextRun(
                after: now,
                intervalMinutes: tasks[idx].intervalMinutes,
                dailyTime: tasks[idx].dailyTime
            )
        }
        save()
        return tasks[idx]
    }

    func setEnabled(id: String, enabled: Bool) {
        _ = updateTask(id: id, enabled: enabled)
    }

    @discardableResult
    func deleteTask(id: String) -> Bool {
        privateResults[id] = nil
        preferences.removeObject(forKey: "forge.mail.task." + id)
        let before = tasks.count
        tasks.removeAll { $0.id == id }
        queuedManualTaskIds.removeAll { $0 == id }
        if tasks.count != before {
            save()
            return true
        }
        return false
    }

    /// Requests immediate execution. If the engine is currently busy, queues it to run as soon as idle.
    @discardableResult
    func runNow(id: String) -> Bool {
        guard let task = tasks.first(where: { $0.id == id }) else { return false }
        if activeTaskId == nil, let exec = onExecuteTask, exec(task) {
            markTaskStarted(id: task.id)
            return true
        }
        if !queuedManualTaskIds.contains(id) {
            queuedManualTaskIds.append(id)
        }
        lastSchedulerMessage = "Queued '\(task.title)' (will run once engine is idle)"
        return true
    }

    /// Checks manual queue first, then any enabled task whose `nextRunAt <= now`.
    func checkDueTasks(now: Date = Date()) {
        guard activeTaskId == nil, let exec = onExecuteTask else { return }

        while let manualId = queuedManualTaskIds.first {
            queuedManualTaskIds.removeFirst()
            if let task = tasks.first(where: { $0.id == manualId }) {
                if exec(task) {
                    markTaskStarted(id: task.id)
                    return
                } else {
                    if task.privateGmail == true && !tasks.contains(where: { $0.id == manualId && $0.enabled }) { continue }
                    // Engine busy or not loaded yet — put back at front
                    queuedManualTaskIds.insert(manualId, at: 0)
                    return
                }
            }
        }

        if let due = tasks
            .filter({ $0.enabled && $0.nextRunAt <= now })
            .sorted(by: { $0.nextRunAt < $1.nextRunAt })
            .first {
            if exec(due) {
                markTaskStarted(id: due.id)
            }
        }
    }

    private func markTaskStarted(id: String) {
        activeTaskId = id
        if let idx = tasks.firstIndex(where: { $0.id == id }) {
            tasks[idx].lastStatus = "running"
            lastSchedulerMessage = "Running scheduled task: \(tasks[idx].title)"
            save()
        }
    }

    private func writeOrdinaryResult(_ cleaned: String, id: String, idx: Int, ok: Bool, now: Date) {
        let relPath = "tasks/\(id)_last.md"
        let outURL = tasksOutputDir.appendingPathComponent("\(id)_last.md")
        let histURL = tasksOutputDir.appendingPathComponent("\(id)_history.md")
        let stamp = Self.isoStamp(now)
        let doc = """
        # \(tasks[idx].title)
        - Run at: \(stamp)
        - Status: \(ok ? "ok" : "error")
        - Schedule: \(tasks[idx].scheduleSummary)

        \(cleaned)
        """
        try? doc.write(to: outURL, atomically: true, encoding: .utf8)

        let entry = "\n## \(stamp) (\(ok ? "ok" : "error"))\n\(String(cleaned.prefix(1200)))\n"
        if let existing = try? String(contentsOf: histURL, encoding: .utf8) {
            let trimmed = existing.count > 24000 ? String(existing.suffix(16000)) : existing
            try? (trimmed + entry).write(to: histURL, atomically: true, encoding: .utf8)
        } else {
            try? ("# History: \(tasks[idx].title)\n" + entry).write(to: histURL, atomically: true, encoding: .utf8)
        }

        tasks[idx].lastOutputPreview = String(cleaned.replacingOccurrences(of: "\n", with: " ").prefix(240))
        tasks[idx].lastOutputPath = relPath
    }

    func recordTaskCompletion(id: String, output: String, ok: Bool, conversation: ForgeConversation = .ordinary, now: Date = Date()) {
        if activeTaskId == id {
            activeTaskId = nil
        }
        guard let idx = tasks.firstIndex(where: { $0.id == id }) else { return }
        let cleaned = output.trimmingCharacters(in: .whitespacesAndNewlines)
        let isPrivate = conversation.isPrivate || tasks[idx].privateGmail == true
        if isPrivate {
            privateResults[id] = ok ? cleaned : nil
            tasks[idx].lastOutputPreview = ""
            tasks[idx].lastOutputPath = nil
        } else {
            writeOrdinaryResult(cleaned, id: id, idx: idx, ok: ok, now: now)
        }
        tasks[idx].lastRunAt = now
        tasks[idx].lastStatus = ok ? "ok" : "error"
        tasks[idx].nextRunAt = AgentTaskScheduleMath.computeNextRun(
            after: now,
            intervalMinutes: tasks[idx].intervalMinutes,
            dailyTime: tasks[idx].dailyTime
        )
        let title = tasks[idx].title
        lastSchedulerMessage = "Completed '\(title)'"
        save()
        let notification = Self.notification(for: tasks[idx], privateRun: isPrivate, ok: ok)
        postLocalNotification(title: notification.title, body: notification.body)

        // Immediately check if another queued/overdue task is waiting
        Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 1_500_000_000)
            self?.checkDueTasks()
        }
    }

    static func notification(for task: AgentScheduledTask, privateRun: Bool, ok: Bool) -> (title: String, body: String) {
        if privateRun || task.privateGmail == true {
            return ("Anemll Forge", ok ? "Private result ready in Periodic Agent Tasks." : "Check your private task in Settings.")
        }
        return ("Anemll Forge · \(task.title)", task.lastOutputPreview)
    }

    // MARK: - Preset Helpers

    @discardableResult
    func addDailyGmailDigestPreset() -> AgentScheduledTask {
        addTask(
            title: "Daily Gmail Digest",
            prompt: "Use gmail(action='unread', max_results=12) to check my unread emails. Group them by priority (Action Required, Updates, Newsletters), write a concise bullet summary with sender, subject, and dates, and highlight anything urgent.",
            dailyTime: "08:00"
        )
    }

    @discardableResult
    func addHourlyGmailCheckPreset() -> AgentScheduledTask {
        addTask(
            title: "Hourly Unread Check",
            prompt: "Use gmail(action='unread', query='newer_than:2h', max_results=8) to check for any new unread emails from the last 2 hours. Summarize only important or time-sensitive messages concisely; if none are urgent, reply in one short sentence.",
            intervalMinutes: 60
        )
    }

    // MARK: - Agent Tool Execution (`schedule`)

    func executeToolCall(_ args: [String: String]) -> (output: String, ok: Bool) {
        let action = (args["action"] ?? "list").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let id = (args["id"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let title = (args["title"] ?? args["name"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let prompt = (args["prompt"] ?? args["task"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let intervalMins = Int(args["interval_minutes"] ?? args["interval"] ?? "")
        let dailyTime = args["daily_time"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let enabledArg: Bool? = {
            guard let raw = args["enabled"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !raw.isEmpty else { return nil }
            if raw == "true" || raw == "1" || raw == "yes" { return true }
            if raw == "false" || raw == "0" || raw == "no" { return false }
            return nil
        }()

        if tasks.contains(where: { $0.id == id && $0.privateGmail == true }) {
            return ("Manage private tasks in Settings.", false)
        }
        switch action {
        case "list":
            let tasks = self.tasks.filter { $0.privateGmail != true }
            if tasks.isEmpty {
                return ("No periodic agent tasks configured yet. Use schedule(action='add', title=..., prompt=..., daily_time='08:00' or interval_minutes=60) to create one.", true)
            }
            var lines: [String] = ["Periodic Agent Tasks (\(tasks.count)):"]
            for (i, t) in tasks.enumerated() {
                let state = t.enabled ? "ON" : "PAUSED"
                let last = t.lastRunAt.map { Self.shortStamp($0) } ?? "never"
                let next = Self.shortStamp(t.nextRunAt)
                lines.append("\(i + 1). [\(state)] \(t.title) (id: \(t.id)) — \(t.scheduleSummary) | next: \(next) | last: \(last) (\(t.lastStatus))\n   Prompt: \(t.prompt)")
            }
            return (lines.joined(separator: "\n"), true)

        case "add", "create":
            guard !prompt.isEmpty else {
                return ("Error: schedule(action='add') requires 'prompt' (what the agent should do when the task runs).", false)
            }
            if let dt = dailyTime, !dt.isEmpty, AgentTaskScheduleMath.parseDailyTime(dt) == nil {
                return ("Error: daily_time must be 24-hour 'HH:MM' (e.g. '08:00' or '18:30').", false)
            }
            let effectiveTitle = title.isEmpty ? String(prompt.prefix(36)) : title
            let created = addTask(
                title: effectiveTitle,
                prompt: prompt,
                intervalMinutes: intervalMins,
                dailyTime: dailyTime,
                enabled: enabledArg ?? true
            )
            return ("Added periodic task '\(created.title)' (id: \(created.id), \(created.scheduleSummary)). Next run: \(Self.shortStamp(created.nextRunAt)). Tasks run automatically while Anemll Forge is open or resumed.", true)

        case "update", "edit":
            guard !id.isEmpty else {
                return ("Error: schedule(action='update') requires 'id'. Call schedule(action='list') to see task IDs.", false)
            }
            if let dt = dailyTime, !dt.isEmpty, AgentTaskScheduleMath.parseDailyTime(dt) == nil {
                return ("Error: daily_time must be 24-hour 'HH:MM' (e.g. '08:00').", false)
            }
            guard let updated = updateTask(
                id: id,
                title: title.isEmpty ? nil : title,
                prompt: prompt.isEmpty ? nil : prompt,
                intervalMinutes: intervalMins,
                dailyTime: dailyTime,
                enabled: enabledArg
            ) else {
                return ("Error: No scheduled task found with id '\(id)'.", false)
            }
            return ("Updated task '\(updated.title)' (id: \(updated.id), \(updated.scheduleSummary), \(updated.enabled ? "ON" : "PAUSED"), next: \(Self.shortStamp(updated.nextRunAt))).", true)

        case "delete", "remove":
            guard !id.isEmpty else {
                return ("Error: schedule(action='delete') requires 'id'.", false)
            }
            if deleteTask(id: id) {
                return ("Deleted scheduled task '\(id)'.", true)
            }
            return ("Error: No scheduled task found with id '\(id)'.", false)

        case "run_now", "run":
            guard !id.isEmpty else {
                return ("Error: schedule(action='run_now') requires 'id'.", false)
            }
            guard let t = tasks.first(where: { $0.id == id }) else {
                return ("Error: No scheduled task found with id '\(id)'.", false)
            }
            _ = runNow(id: id)
            return ("Queued scheduled task '\(t.title)' (id: \(id)) to run immediately after this turn finishes.", true)

        default:
            return ("Unknown schedule action '\(action)'. Use one of: list, add, update, delete, run_now.", false)
        }
    }

    // MARK: - Local Notifications & Formatting

    private func requestNotificationPermissionIfNeeded() {
        guard Bundle.main.bundleIdentifier != nil else { return }
        UNUserNotificationCenter.current().getNotificationSettings { settings in
            if settings.authorizationStatus == .notDetermined {
                UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
            }
        }
    }

    private func postLocalNotification(title: String, body: String) {
        guard Bundle.main.bundleIdentifier != nil else { return }
        let content = UNMutableNotificationContent()
        content.title = title
        content.body = body.isEmpty ? "Task finished. Open Anemll Forge to view the summary." : body
        content.sound = .default
        let req = UNNotificationRequest(identifier: "forge-task-\(UUID().uuidString)", content: content, trigger: nil)
        UNUserNotificationCenter.current().add(req) { _ in }
    }

    static func shortStamp(_ date: Date) -> String {
        let df = DateFormatter()
        df.dateStyle = .short
        df.timeStyle = .short
        return df.string(from: date)
    }

    private static func isoStamp(_ date: Date) -> String {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        return f.string(from: date)
    }
}
