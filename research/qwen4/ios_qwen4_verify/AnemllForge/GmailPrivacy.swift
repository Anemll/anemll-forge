import Foundation

/// A mailbox conversation has its own tool set and never enters chat history.
enum ForgeConversation: Sendable {
    case ordinary
    case gmail
    case scheduledGmail

    var isPrivate: Bool { self != .ordinary }

    func permits(_ call: Qwen4ToolCall) -> Bool {
        if !isPrivate { return call.name != "gmail" }
        guard call.name == "gmail" else { return false }
        let action = (call.arguments["action"] ?? "latest").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch action {
        case "open", "view", "show": return self == .gmail
        case "profile", "latest", "recent", "inbox", "unread", "search", "read", "get", "message", "thread": return true
        default: return false
        }
    }
}

extension ForgeConversation {
    /// nil means skip persistence entirely, including deletion or replacement of the ordinary transcript.
    func snapshot(_ messages: [ChatMessage]) -> [PersistedChatMessage]? {
        guard !isPrivate else { return nil }
        return Self.beforeLegacyMail(messages).suffix(40).map(PersistedChatMessage.init(from:))
    }

    func saveTranscript(_ messages: [ChatMessage], to url: @autoclosure () -> URL) throws {
        guard let snapshot = snapshot(messages) else { return }
        let destination = url()
        if snapshot.isEmpty {
            if FileManager.default.fileExists(atPath: destination.path) {
                try FileManager.default.removeItem(at: destination)
            }
        } else {
            try JSONEncoder().encode(snapshot).write(to: destination, options: .atomic)
        }
    }

    /// Older builds mixed Gmail with chat. Later turns can quote the same mail.
    static func beforeLegacyMail(_ messages: [ChatMessage]) -> [ChatMessage] {
        guard let index = messages.firstIndex(where: { msg in
            msg.toolEvents.contains { $0.call.name == "gmail" }
        }) else { return messages }
        let end = messages[..<index].lastIndex(where: { $0.isUser }) ?? index
        return Array(messages.prefix(end))
    }

    /// Do not turn untrusted markup into ChatML control tokens or executable tool delimiters.
    static func quotedMail(_ text: String) -> String {
        text.replacingOccurrences(of: "<", with: "‹").replacingOccurrences(of: ">", with: "›")
    }

    static func safeExternalLink(_ url: URL) -> Bool {
        url.scheme?.lowercased() == "https" && url.host?.isEmpty == false &&
        url.user == nil && url.password == nil
    }
}

/// Earlier versions mixed email and ordinary turns, so selective erasure cannot be guaranteed.
/// User-initiated only. Never recursively remove a folder or follow a link into another workspace.
enum ForgeHistory {
    static func clear(in root: URL) throws {
        let fm = FileManager.default
        func children(_ dir: URL) throws -> [URL] {
            guard fm.fileExists(atPath: dir.path) else { return [] }
            let attributes = try dir.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
            guard attributes.isSymbolicLink != true, attributes.isDirectory == true else { return [] }
            return try fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey])
        }
        func removeFile(_ file: URL) throws {
            let attributes = try file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            if attributes.isRegularFile == true && attributes.isSymbolicLink != true {
                try fm.removeItem(at: file)
            }
        }
        for item in try children(root) {
            switch item.lastPathComponent {
            case "last_chat.json", "last_turn.log":
                try removeFile(item)
            case "sessions":
                for session in try children(item) {
                    for file in try children(session) where ["chat.json", "last_turn.log"].contains(file.lastPathComponent) {
                        try removeFile(file)
                    }
                }
            case "tasks":
                for file in try children(item) where file.lastPathComponent.hasSuffix("_last.md") || file.lastPathComponent.hasSuffix("_history.md") {
                    try removeFile(file)
                }
            default: break
            }
        }
    }
}
