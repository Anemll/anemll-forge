import Foundation
import UIKit

// MARK: - Local Qwen4 Agentic Kernel (Pi-style Minimal Core + Progressive Disclosure + Zero-Bloat Swift Tools)

struct Qwen4ToolCall: Identifiable, Equatable, Sendable {
    let id = UUID()
    let name: String
    let arguments: [String: String]

    var requiresUserConfirmation: Bool {
        if name == "ios" {
            let act = (arguments["action"] ?? "").lowercased()
            return act == "shortcut" || act == "open_url"
        }
        return false
    }

    var shortSummary: String {
        let sorted = arguments.keys.sorted().map { k -> String in
            let v = arguments[k] ?? ""
            let clipped = v.count > 48 ? String(v.prefix(48)) + "…" : v
            return "\(k)=\(clipped)"
        }.joined(separator: ", ")
        return sorted.isEmpty ? "\(name)()" : "\(name)(\(sorted))"
    }
}

enum AgentToolEventStatus: Equatable, Sendable {
    case running
    case awaitingApproval
    case done
    case denied
    case failed
}

struct AgentToolEvent: Identifiable, Equatable, Sendable {
    let id = UUID()
    let call: Qwen4ToolCall
    var status: AgentToolEventStatus
    var outputPreview: String = ""
    var durationMs: Double = 0
}

enum Qwen4AgentPromptBuilder {
    /// Strictly static, invariant system prefix for Qwen4-35B-A3B.
    /// NEVER embeds dynamic timestamps/battery/location here so `.q4state` prefix snapshot hits 100% (~15 ms restore).
    static func staticSystemPrefix(thinkingEffort: String, allowWeb: Bool) -> String {
        var tools: [String] = []
        var skills: [String] = []

        if allowWeb {
            tools.append("""
            {"type": "function", "function": {"name": "web", "description": "Search the web or fetch a webpage as clean plain text.", "parameters": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["search", "fetch"]}, "target": {"type": "string", "description": "Search query for mode=search, or https URL for mode=fetch"}}, "required": ["mode", "target"]}}}
            """)
            skills.append("- web_research: search query refinement, fetching primary pages, and concise citations")
        }

        tools.append("""
        {"type": "function", "function": {"name": "ios", "description": "Read local iPhone status (time, date, battery, thermal, RAM) or run an Apple Shortcut / open a URL.", "parameters": {"type": "object", "properties": {"action": {"type": "string", "enum": ["device_info", "shortcut", "open_url"]}, "arg": {"type": "string", "description": "Shortcut name or URL (omit for device_info)"}, "input": {"type": "string", "description": "Optional text input passed to shortcut"}}, "required": ["action"]}}}
        """)
        tools.append("""
        {"type": "function", "function": {"name": "note", "description": "List, read, or write local markdown notes in Documents/agent/ (e.g. USER.md, MEMORY.md).", "parameters": {"type": "object", "properties": {"op": {"type": "string", "enum": ["ls", "read", "write"]}, "path": {"type": "string", "description": "Relative file name inside agent workspace"}, "content": {"type": "string", "description": "Markdown text when op=write"}}, "required": ["op"]}}}
        """)
        tools.append("""
        {"type": "function", "function": {"name": "skill", "description": "Load on-demand instructions for a skill listed in the skill index.", "parameters": {"type": "object", "properties": {"name": {"type": "string", "description": "Skill name"}}, "required": ["name"]}}}
        """)

        skills.append("- ios_controls: triggering Apple Shortcuts (HomeKit, timers, Focus, apps) and safe iOS URL schemes")
        skills.append("- memory_notes: organizing persistent USER.md and MEMORY.md notes locally")

        // Include any user-added custom skills in Documents/agent/skills/*.md (Layer-1 name only!)
        for custom in Qwen4AgentToolExecutor.listCustomSkillNames() {
            skills.append("- \(custom): user skill in Documents/agent/skills/\(custom).md")
        }

        let toolsBlock = tools.joined(separator: "\n")
        let skillsBlock = skills.joined(separator: "\n")

        return """
        <|im_start|>system
        Reasoning effort is set to \(thinkingEffort).
        You are Anemll Forge, a sharp, helpful, no-fluff personal iOS assistant running locally on Qwen4-35B-A3B.
        Be direct, clear, and practical. Use clean Markdown (headings, bullets, bold, clickable [title](url) links when citing sources).
        Use tools only when needed for live news/web info, current iPhone time/status, iOS actions, local notes, or skill docs. Never fabricate tool results.

        # Tools

        You may call one or more functions to assist with the user query.

        You are provided with function signatures within <tools></tools> XML tags:
        <tools>
        \(toolsBlock)
        </tools>

        Available skills (call skill(name) only when needed):
        \(skillsBlock)

        If you choose to call a function, use exactly this format:
        <tool_call>
        <function={function-name}>
        <parameter={parameter-name}>
        {parameter-value}
        </parameter>
        </function>
        </tool_call><|im_end|>
        """
    }

    static func cacheKey(thinkingEffort: String, allowWeb: Bool) -> String {
        let custom = Qwen4AgentToolExecutor.listCustomSkillNames().joined(separator: ",")
        return "agent_v1|effort=\(thinkingEffort)|web=\(allowWeb ? 1 : 0)|skills=\(custom)"
    }
}

enum Qwen4ToolCallParser {
    /// Extracts all `<tool_call>...</tool_call>` calls from a Qwen4 assistant turn.
    /// Supports Qwen4's native XML `<function=...><parameter=...>...</parameter></function>` format
    /// as well as a JSON fallback (`{"name": ..., "arguments": {...}}`).
    static func parse(_ text: String) -> [Qwen4ToolCall] {
        var calls: [Qwen4ToolCall] = []
        var searchStart = text.startIndex

        while let openRange = text.range(of: "<tool_call>", range: searchStart..<text.endIndex),
              let closeRange = text.range(of: "</tool_call>", range: openRange.upperBound..<text.endIndex) {
            let body = String(text[openRange.upperBound..<closeRange.lowerBound])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if let call = parseSingleBody(body) {
                calls.append(call)
            }
            searchStart = closeRange.upperBound
        }
        return calls
    }

    /// Removes `<tool_call>...</tool_call>` blocks from assistant text for clean UI display.
    static func stripToolCalls(from text: String) -> String {
        var result = text
        while let openRange = result.range(of: "<tool_call>") {
            if let closeRange = result.range(of: "</tool_call>", range: openRange.upperBound..<result.endIndex) {
                result.removeSubrange(openRange.lowerBound..<closeRange.upperBound)
            } else {
                // Hide partial in-flight <tool_call> tag while streaming
                result.removeSubrange(openRange.lowerBound..<result.endIndex)
                break
            }
        }
        return result.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func parseSingleBody(_ body: String) -> Qwen4ToolCall? {
        // 1. Native Qwen4 XML format: <function=NAME> <parameter=KEY>VAL</parameter> </function>
        if let fnStart = body.range(of: "<function="),
           let fnEnd = body.range(of: ">", range: fnStart.upperBound..<body.endIndex) {
            let fnName = String(body[fnStart.upperBound..<fnEnd.lowerBound])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let fnBodyEnd = body.range(of: "</function>", range: fnEnd.upperBound..<body.endIndex)?.lowerBound ?? body.endIndex
            let paramsRegion = String(body[fnEnd.upperBound..<fnBodyEnd])

            var args: [String: String] = [:]
            var cur = paramsRegion.startIndex
            while let pStart = paramsRegion.range(of: "<parameter=", range: cur..<paramsRegion.endIndex),
                  let pNameEnd = paramsRegion.range(of: ">", range: pStart.upperBound..<paramsRegion.endIndex) {
                let pName = String(paramsRegion[pStart.upperBound..<pNameEnd.lowerBound])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                guard let pClose = paramsRegion.range(of: "</parameter>", range: pNameEnd.upperBound..<paramsRegion.endIndex) else {
                    break
                }
                let pVal = String(paramsRegion[pNameEnd.upperBound..<pClose.lowerBound])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !pName.isEmpty { args[pName] = pVal }
                cur = pClose.upperBound
            }
            if !fnName.isEmpty {
                return Qwen4ToolCall(name: fnName, arguments: args)
            }
        }

        // 2. JSON fallback: {"name": "...", "arguments": {...}}
        if let data = body.data(using: .utf8),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let name = obj["name"] as? String, !name.isEmpty {
            var args: [String: String] = [:]
            if let dict = obj["arguments"] as? [String: Any] {
                for (k, v) in dict {
                    args[k] = String(describing: v)
                }
            }
            return Qwen4ToolCall(name: name, arguments: args)
        }
        return nil
    }
}

// MARK: - Zero-Bloat Local Tool Executor (URLSession + Pure Swift + Local iOS APIs; Zero WKWebView)

enum Qwen4AgentToolExecutor {
    private static let maxFetchChars = 4800
    private static let maxNoteBytes = 32 * 1024

    static var workspaceDir: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let dir = docs.appendingPathComponent("agent")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static var skillsDir: URL {
        let dir = workspaceDir.appendingPathComponent("skills")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func listCustomSkillNames() -> [String] {
        guard let items = try? FileManager.default.contentsOfDirectory(atPath: skillsDir.path) else { return [] }
        return items
            .filter { $0.hasSuffix(".md") }
            .map { String($0.dropLast(3)) }
            .sorted()
            .prefix(8)
            .map { $0 }
    }

    static func execute(_ call: Qwen4ToolCall, allowWeb: Bool) async -> (output: String, ok: Bool) {
        switch call.name {
        case "web":
            guard allowWeb else {
                return ("Web tool is disabled (Offline mode). Answer using local knowledge or ask the user to enable Web in Engine Settings.", false)
            }
            let mode = (call.arguments["mode"] ?? "search").lowercased()
            let target = (call.arguments["target"] ?? call.arguments["query"] ?? call.arguments["url"] ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !target.isEmpty else { return ("Error: missing 'target' parameter.", false) }
            if mode == "fetch" {
                return await webFetch(urlString: target)
            } else {
                return await webSearch(query: target)
            }

        case "ios":
            let action = (call.arguments["action"] ?? "device_info").lowercased()
            let arg = (call.arguments["arg"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let input = (call.arguments["input"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            return await executeIosAction(action: action, arg: arg, input: input)

        case "note":
            let op = (call.arguments["op"] ?? "ls").lowercased()
            let path = (call.arguments["path"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let content = call.arguments["content"] ?? ""
            return executeNoteOp(op: op, path: path, content: content)

        case "skill":
            let name = (call.arguments["name"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            return loadSkill(name: name)

        default:
            return ("Unknown tool '\(call.name)'. Available tools: \(allowWeb ? "web, " : "")ios, note, skill.", false)
        }
    }

    // MARK: Web Search (Pure URLSession DuckDuckGo HTML Lite — zero API key, < 2 MB RAM)

    private static func webSearch(query: String) async -> (String, Bool) {
        guard let encoded = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let url = URL(string: "https://html.duckduckgo.com/html/?q=\(encoded)") else {
            return ("Invalid search query.", false)
        }
        var req = URLRequest(url: url, timeoutInterval: 8.0)
        req.setValue("Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148", forHTTPHeaderField: "User-Agent")
        req.setValue("en-US,en;q=0.9", forHTTPHeaderField: "Accept-Language")

        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
            guard (200...299).contains(code), let html = String(data: data.prefix(256 * 1024), encoding: .utf8) else {
                return await wikipediaFallbackSearch(query: query)
            }
            let results = parseDuckDuckGoHTML(html)
            if results.isEmpty {
                return await wikipediaFallbackSearch(query: query)
            }
            var lines: [String] = ["Web search results for \"\(query)\":"]
            for (idx, r) in results.prefix(10).enumerated() {
                lines.append("\(idx + 1). \(r.title)\n   URL: \(r.url)\n   \(r.snippet)")
            }
            let out = lines.joined(separator: "\n")
            return (String(out.prefix(4800)), true)
        } catch {
            return ("Web search failed: \(error.localizedDescription)", false)
        }
    }

    private static func wikipediaFallbackSearch(query: String) async -> (String, Bool) {
        guard let encoded = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let url = URL(string: "https://en.wikipedia.org/w/api.php?action=opensearch&search=\(encoded)&limit=5&namespace=0&format=json") else {
            return ("No web search results returned.", false)
        }
        do {
            let (data, _) = try await URLSession.shared.data(for: URLRequest(url: url, timeoutInterval: 6.0))
            if let arr = try JSONSerialization.jsonObject(with: data) as? [Any], arr.count >= 4,
               let titles = arr[1] as? [String], let descs = arr[2] as? [String], let urls = arr[3] as? [String],
               !titles.isEmpty {
                var lines = ["Search results (Wikipedia fallback) for \"\(query)\":"]
                for i in 0..<min(5, titles.count) {
                    let d = i < descs.count ? descs[i] : ""
                    let u = i < urls.count ? urls[i] : ""
                    lines.append("\(i + 1). \(titles[i]) — \(d) (\(u))")
                }
                return (lines.joined(separator: "\n"), true)
            }
        } catch {}
        return ("No web search results found for \"\(query)\".", false)
    }

    private static func parseDuckDuckGoHTML(_ html: String) -> [(title: String, url: String, snippet: String)] {
        var out: [(String, String, String)] = []
        let pattern = #"<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>"#
        let snipPattern = #"<a[^>]*class="result__snippet"[^>]*>(.*?)</a>|<div[^>]*class="result__snippet"[^>]*>(.*?)</div>"#
        guard let reA = try? NSRegularExpression(pattern: pattern, options: [.dotMatchesLineSeparators]),
              let reS = try? NSRegularExpression(pattern: snipPattern, options: [.dotMatchesLineSeparators]) else {
            return []
        }
        let ns = html as NSString
        let fullRange = NSRange(location: 0, length: ns.length)
        let matchesA = reA.matches(in: html, range: fullRange)
        let matchesS = reS.matches(in: html, range: fullRange)

        for (i, m) in matchesA.prefix(12).enumerated() {
            var rawHref = ns.substring(with: m.range(at: 1))
            if let uddgRange = rawHref.range(of: "uddg=") {
                let tail = String(rawHref[uddgRange.upperBound...])
                let clean = tail.components(separatedBy: "&").first ?? tail
                rawHref = clean.removingPercentEncoding ?? rawHref
            }
            let title = cleanHTMLFragment(ns.substring(with: m.range(at: 2)))
            var snippet = ""
            if i < matchesS.count {
                let ms = matchesS[i]
                if ms.range(at: 1).location != NSNotFound {
                    snippet = cleanHTMLFragment(ns.substring(with: ms.range(at: 1)))
                } else if ms.range(at: 2).location != NSNotFound {
                    snippet = cleanHTMLFragment(ns.substring(with: ms.range(at: 2)))
                }
            }
            if !title.isEmpty {
                out.append((title, rawHref, snippet))
            }
        }
        return out
    }

    // MARK: Web Fetch (Pure URLSession + Pure-Swift HTML Stripper — Zero WKWebView, Capped 4.8 KB)

    private static func webFetch(urlString: String) async -> (String, Bool) {
        guard let url = URL(string: urlString),
              let scheme = url.scheme?.lowercased(),
              scheme == "https" || scheme == "http" else {
            return ("Error: web fetch only allows http:// or https:// URLs.", false)
        }
        var req = URLRequest(url: url, timeoutInterval: 8.0)
        req.setValue("Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15", forHTTPHeaderField: "User-Agent")
        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
            guard (200...299).contains(code) else {
                return ("HTTP \(code) fetching \(urlString)", false)
            }
            let capped = data.prefix(512 * 1024)
            let raw = String(data: capped, encoding: .utf8) ?? String(data: capped, encoding: .isoLatin1) ?? ""
            let text = stripHTMLToPlainText(raw)
            let truncated = text.count > maxFetchChars
                ? String(text.prefix(maxFetchChars)) + "\n...[truncated]"
                : text
            return ("Fetched \(urlString):\n\(truncated)", true)
        } catch {
            return ("Fetch failed: \(error.localizedDescription)", false)
        }
    }

    private static func stripHTMLToPlainText(_ html: String) -> String {
        var s = html
        for pat in [
            #"(?is)<script[^>]*>.*?</script>"#,
            #"(?is)<style[^>]*>.*?</style>"#,
            #"(?is)<noscript[^>]*>.*?</noscript>"#,
            #"(?is)<!--.*?-->"#,
            #"(?i)</(p|div|li|h[1-6]|tr|br|section|article)[^>]*>"#,
            #"(?is)<[^>]+>"#,
        ] {
            if let re = try? NSRegularExpression(pattern: pat, options: []) {
                let repl = pat.contains("p|div") ? "\n" : " "
                s = re.stringByReplacingMatches(in: s, range: NSRange(location: 0, length: (s as NSString).length), withTemplate: repl)
            }
        }
        return decodeHTMLEntities(s)
            .components(separatedBy: .newlines)
            .map { $0.replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression).trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
            .joined(separator: "\n")
    }

    private static func cleanHTMLFragment(_ s: String) -> String {
        let stripped = s.replacingOccurrences(of: #"<[^>]+>"#, with: "", options: .regularExpression)
        return decodeHTMLEntities(stripped)
            .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func decodeHTMLEntities(_ s: String) -> String {
        var out = s
            .replacingOccurrences(of: "&amp;", with: "&")
            .replacingOccurrences(of: "&lt;", with: "<")
            .replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&quot;", with: "\"")
            .replacingOccurrences(of: "&#39;", with: "'")
            .replacingOccurrences(of: "&#x27;", with: "'")
            .replacingOccurrences(of: "&apos;", with: "'")
            .replacingOccurrences(of: "&nbsp;", with: " ")
            .replacingOccurrences(of: "&mdash;", with: "—")
            .replacingOccurrences(of: "&ndash;", with: "–")
            .replacingOccurrences(of: "&rsquo;", with: "’")
            .replacingOccurrences(of: "&lsquo;", with: "‘")
            .replacingOccurrences(of: "&rdquo;", with: "”")
            .replacingOccurrences(of: "&ldquo;", with: "“")
            .replacingOccurrences(of: "&hellip;", with: "…")
        // Decode decimal numeric entities like &#8217; or &#8212;
        if let re = try? NSRegularExpression(pattern: #"&#(\d+);"#, options: []) {
            let matches = re.matches(in: out, range: NSRange(location: 0, length: (out as NSString).length)).reversed()
            for m in matches {
                let ns = out as NSString
                if let code = UInt32(ns.substring(with: m.range(at: 1))), let scalar = UnicodeScalar(code) {
                    out = ns.replacingCharacters(in: m.range, with: String(scalar))
                }
            }
        }
        return out
    }

    // MARK: Local iOS Actions (Zero extra entitlements; Shortcuts & URL schemes gated by UI confirmation)

    private static func executeIosAction(action: String, arg: String, input: String) async -> (String, Bool) {
        switch action {
        case "device_info":
            return await MainActor.run {
                UIDevice.current.isBatteryMonitoringEnabled = true
                let batLevel = UIDevice.current.batteryLevel
                let batPct = batLevel >= 0 ? String(format: "%.0f%%", batLevel * 100.0) : "unknown"
                let batState: String = {
                    switch UIDevice.current.batteryState {
                    case .charging: return "charging"
                    case .full: return "full"
                    case .unplugged: return "unplugged"
                    default: return "unknown"
                    }
                }()
                let df = DateFormatter()
                df.dateFormat = "yyyy-MM-dd HH:mm:ss zzz (EEEE)"
                let nowStr = df.string(from: Date())
                let info = """
                Local Date/Time: \(nowStr)
                Timezone: \(TimeZone.current.identifier)
                Device: \(UIDevice.current.model) · iOS \(UIDevice.current.systemVersion) · Chip \(ModelWeightsManager.detectedDeviceArch)
                Battery: \(batPct) (\(batState)) · LowPower=\(ProcessInfo.processInfo.isLowPowerModeEnabled)
                Thermal: \(hybridThermalStrPublic())
                Memory: footprint=\(String(format: "%.2f", hybridPhysFootprintMBPublic() / 1000.0)) GB, available=\(String(format: "%.2f", hybridAvailMemMBPublic() / 1000.0)) GB
                """
                return (info, true)
            }

        case "shortcut":
            guard !arg.isEmpty else { return ("Error: provide shortcut name in 'arg'.", false) }
            guard let encName = arg.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) else {
                return ("Error: invalid shortcut name.", false)
            }
            var urlStr = "shortcuts://run-shortcut?name=\(encName)"
            if !input.isEmpty, let encIn = input.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) {
                urlStr += "&input=text&text=\(encIn)"
            }
            guard let url = URL(string: urlStr) else { return ("Error: malformed shortcut URL.", false) }
            let opened = await Task { @MainActor in
                await UIApplication.shared.open(url)
            }.value
            return opened
                ? ("Triggered Apple Shortcut '\(arg)'.", true)
                : ("Failed to open Shortcuts app for '\(arg)'.", false)

        case "open_url":
            guard let url = URL(string: arg),
                  let scheme = url.scheme?.lowercased(),
                  ["https", "http", "maps", "mailto", "tel", "calshow", "shortcuts"].contains(scheme) else {
                return ("Error: disallowed or invalid URL scheme (allowed: https, http, maps, mailto, tel, calshow, shortcuts).", false)
            }
            let opened = await Task { @MainActor in
                await UIApplication.shared.open(url)
            }.value
            return opened ? ("Opened \(arg).", true) : ("Could not open \(arg).", false)

        default:
            return ("Unknown ios action '\(action)'. Allowed: device_info, shortcut, open_url.", false)
        }
    }

    // MARK: Sandboxed Local Notes (Documents/agent/)

    private static func sanitizeRelativePath(_ raw: String) -> String? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              !trimmed.hasPrefix("/"),
              !trimmed.contains(".."),
              !trimmed.contains("\\") else { return nil }
        return trimmed
    }

    private static func executeNoteOp(op: String, path: String, content: String) -> (String, Bool) {
        let fm = FileManager.default
        switch op {
        case "ls":
            guard let items = try? fm.contentsOfDirectory(atPath: workspaceDir.path) else {
                return ("Workspace is empty.", true)
            }
            let sorted = items.filter { !$0.hasPrefix(".") }.sorted()
            return sorted.isEmpty
                ? ("Documents/agent/ is empty.", true)
                : ("Documents/agent/ files:\n" + sorted.joined(separator: "\n"), true)

        case "read":
            guard let rel = sanitizeRelativePath(path) else {
                return ("Error: invalid relative note path.", false)
            }
            let fileURL = workspaceDir.appendingPathComponent(rel)
            guard let data = try? Data(contentsOf: fileURL),
                  let text = String(data: data.prefix(maxNoteBytes), encoding: .utf8) else {
                return ("Note '\(rel)' does not exist yet.", false)
            }
            return (text, true)

        case "write":
            guard let rel = sanitizeRelativePath(path) else {
                return ("Error: invalid relative note path.", false)
            }
            let data = Data(content.utf8.prefix(maxNoteBytes))
            let fileURL = workspaceDir.appendingPathComponent(rel)
            try? fm.createDirectory(at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            do {
                try data.write(to: fileURL, options: .atomic)
                return ("Saved \(data.count) bytes to Documents/agent/\(rel).", true)
            } catch {
                return ("Failed to write '\(rel)': \(error.localizedDescription)", false)
            }

        default:
            return ("Unknown note op '\(op)'. Allowed: ls, read, write.", false)
        }
    }

    // MARK: Progressive Disclosure Skills (Layer 2)

    private static func loadSkill(name: String) -> (String, Bool) {
        let clean = name.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        // 1. Check user skill file Documents/agent/skills/<name>.md first
        if let safe = sanitizeRelativePath("\(clean).md") {
            let customURL = skillsDir.appendingPathComponent(safe)
            if let data = try? Data(contentsOf: customURL),
               let text = String(data: data.prefix(8192), encoding: .utf8) {
                return (text, true)
            }
        }
        // 2. Built-in minimal Layer-2 skill docs
        switch clean {
        case "web_research":
            return ("""
            # Skill: web_research
            1. Start with web(mode="search", target="<concise keywords>") for current facts.
            2. If snippets are insufficient, call web(mode="fetch", target="<best primary URL>") on 1-2 authoritative URLs.
            3. Synthesize concisely and include source URLs. Never invent facts not present in tool output.
            """, true)
        case "ios_controls":
            return ("""
            # Skill: ios_controls
            - Read live clock, battery, thermal state, RAM: ios(action="device_info").
            - Trigger any user-created Apple Shortcut (HomeKit lights, timers, Focus, Messages, music):
              ios(action="shortcut", arg="<Exact Shortcut Name>", input="<optional text>").
            - Open safe iOS URL schemes: ios(action="open_url", arg="maps://?q=coffee" | "https://..." | "calshow://").
            - Note: shortcut and open_url always ask the user for 1-tap Allow/Deny confirmation.
            """, true)
        case "memory_notes":
            return ("""
            # Skill: memory_notes
            - Workspace path: Documents/agent/
            - Store user preferences in USER.md and persistent facts in MEMORY.md.
            - Use note(op="ls") to discover files, note(op="read", path="MEMORY.md") before updating, and note(op="write", path="MEMORY.md", content="...") to save concise markdown.
            """, true)
        default:
            return ("Skill '\(name)' not found. Built-in skills: web_research, ios_controls, memory_notes.", false)
        }
    }
}
