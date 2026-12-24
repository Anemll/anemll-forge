import Foundation

// Byte-exact Swift rendering of the Qwen4 model's own Jinja chat template, plus the parser for the
// tool-call form that template asks for. Foundation only, so it compiles and tests on its own.

// MARK: - Order-preserving JSON (the template's `tojson` keeps the client's key order)

indirect enum OrderedJSON: Sendable {
    case object([(String, OrderedJSON)])
    case array([OrderedJSON])
    case string(String)
    case number(String)
    case bool(Bool)
    case null

    subscript(_ key: String) -> OrderedJSON? {
        guard case .object(let pairs) = self else { return nil }
        return pairs.first(where: { $0.0 == key })?.1
    }

    var stringValue: String? { if case .string(let s) = self { return s }; return nil }
    var arrayValue: [OrderedJSON]? { if case .array(let a) = self { return a }; return nil }
    var isNull: Bool { if case .null = self { return true }; return false }

    /// Python truthiness.
    var isTruthy: Bool {
        switch self {
        case .object(let p): return !p.isEmpty
        case .array(let a): return !a.isEmpty
        case .string(let s): return !s.isEmpty
        case .number(let n): return Double(n) != 0
        case .bool(let b): return b
        case .null: return false
        }
    }

    static func parse(_ text: String) -> OrderedJSON? { parse(bytes: Array(text.utf8)) }

    static func parse(bytes: [UInt8]) -> OrderedJSON? {
        var p = Parser(b: bytes)
        guard let v = p.value(depth: 0) else { return nil }
        p.skipSpace()
        return p.i == p.b.count ? v : nil
    }

    /// `json.dumps(x, ensure_ascii=False)`, which is what HF's `tojson` filter emits.
    var pythonJSON: String {
        var out = ""
        write(into: &out)
        return out
    }

    private func write(into out: inout String) {
        switch self {
        case .object(let pairs):
            out += "{"
            for (n, pair) in pairs.enumerated() {
                if n > 0 { out += ", " }
                out += Self.quoted(pair.0) + ": "
                pair.1.write(into: &out)
            }
            out += "}"
        case .array(let items):
            out += "["
            for (n, item) in items.enumerated() {
                if n > 0 { out += ", " }
                item.write(into: &out)
            }
            out += "]"
        case .string(let s): out += Self.quoted(s)
        case .number(let n): out += Self.pythonNumber(n)
        case .bool(let b): out += b ? "true" : "false"
        case .null: out += "null"
        }
    }

    static func quoted(_ s: String) -> String {
        var out = "\""
        out.reserveCapacity(s.utf8.count + 16)
        for scalar in s.unicodeScalars {
            switch scalar.value {
            case 0x22: out += "\\\""
            case 0x5C: out += "\\\\"
            case 0x08: out += "\\b"
            case 0x0C: out += "\\f"
            case 0x0A: out += "\\n"
            case 0x0D: out += "\\r"
            case 0x09: out += "\\t"
            case 0x00..<0x20: out += String(format: "\\u%04x", scalar.value)
            default: out.unicodeScalars.append(scalar)
            }
        }
        return out + "\""
    }

    /// Integers pass through; floats are rewritten as Python's `float.__repr__`.
    static func pythonNumber(_ raw: String) -> String {
        guard raw.contains(where: { $0 == "." || $0 == "e" || $0 == "E" }) else {
            return raw == "-0" ? "0" : raw
        }
        guard let d = Double(raw) else { return raw }
        if d.isInfinite { return d > 0 ? "Infinity" : "-Infinity" }
        if d == 0 { return d.sign == .minus ? "-0.0" : "0.0" }
        // Shortest round-trip digits from Swift, laid out by Python's rules.
        let parts = abs(d).description.split(separator: "e")
        let mantissa = parts[0]
        var exp10 = parts.count > 1 ? Int(parts[1]) ?? 0 : 0
        let intPart = mantissa.prefix(while: { $0 != "." })
        var digits = String(mantissa.filter { $0 != "." })
        exp10 += intPart.count - 1
        while digits.hasPrefix("0") { digits.removeFirst(); exp10 -= 1 }
        while digits.count > 1 && digits.hasSuffix("0") { digits.removeLast() }
        let sign = d < 0 ? "-" : ""
        if exp10 < -4 || exp10 >= 16 {
            let frac = digits.count > 1 ? "." + digits.dropFirst() : ""
            let e = String(abs(exp10))
            return sign + digits.prefix(1) + frac + "e" + (exp10 < 0 ? "-" : "+") + (e.count < 2 ? "0" + e : e)
        }
        if exp10 < 0 { return sign + "0." + String(repeating: "0", count: -exp10 - 1) + digits }
        if digits.count <= exp10 + 1 { return sign + digits + String(repeating: "0", count: exp10 + 1 - digits.count) + ".0" }
        return sign + digits.prefix(exp10 + 1) + "." + digits.dropFirst(exp10 + 1)
    }

    private struct Parser {
        let b: [UInt8]
        var i = 0

        init(b: [UInt8]) { self.b = b }

        mutating func skipSpace() {
            while i < b.count, b[i] == 0x20 || b[i] == 0x0A || b[i] == 0x0D || b[i] == 0x09 { i += 1 }
        }

        mutating func eat(_ c: Character) -> Bool {
            skipSpace()
            guard i < b.count, b[i] == c.asciiValue else { return false }
            i += 1
            return true
        }

        mutating func literal(_ word: String) -> Bool {
            let w = Array(word.utf8)
            guard i + w.count <= b.count, b[i..<i + w.count].elementsEqual(w) else { return false }
            i += w.count
            return true
        }

        mutating func value(depth: Int) -> OrderedJSON? {
            skipSpace()
            guard i < b.count, depth < 256 else { return nil }
            switch b[i] {
            case UInt8(ascii: "{"):
                i += 1
                var pairs: [(String, OrderedJSON)] = []
                var index: [String: Int] = [:]
                if eat("}") { return .object(pairs) }
                while true {
                    skipSpace()
                    guard let k = string(), eat(":"), let v = value(depth: depth + 1) else { return nil }
                    // Python dict: a repeated key keeps its first position and takes the last value.
                    if let at = index[k] { pairs[at].1 = v } else { index[k] = pairs.count; pairs.append((k, v)) }
                    if eat(",") { continue }
                    return eat("}") ? .object(pairs) : nil
                }
            case UInt8(ascii: "["):
                i += 1
                var items: [OrderedJSON] = []
                if eat("]") { return .array(items) }
                while true {
                    guard let v = value(depth: depth + 1) else { return nil }
                    items.append(v)
                    if eat(",") { continue }
                    return eat("]") ? .array(items) : nil
                }
            case UInt8(ascii: "\""):
                return string().map { .string($0) }
            default:
                if literal("true") { return .bool(true) }
                if literal("false") { return .bool(false) }
                if literal("null") { return .null }
                let start = i
                while i < b.count, "+-.eE0123456789".utf8.contains(b[i]) { i += 1 }
                let n = String(decoding: b[start..<i], as: UTF8.self)
                return Double(n) != nil ? .number(n) : nil
            }
        }

        mutating func hex4() -> UInt32? {
            guard i + 4 <= b.count, let v = UInt32(String(decoding: b[i..<i + 4], as: UTF8.self), radix: 16) else { return nil }
            i += 4
            return v
        }

        mutating func string() -> String? {
            guard i < b.count, b[i] == UInt8(ascii: "\"") else { return nil }
            i += 1
            var out: [UInt8] = []
            while i < b.count {
                let c = b[i]
                i += 1
                if c == UInt8(ascii: "\"") { return String(decoding: out, as: UTF8.self) }
                guard c == UInt8(ascii: "\\") else { out.append(c); continue }
                guard i < b.count else { return nil }
                let e = b[i]
                i += 1
                switch e {
                case UInt8(ascii: "n"): out.append(0x0A)
                case UInt8(ascii: "t"): out.append(0x09)
                case UInt8(ascii: "r"): out.append(0x0D)
                case UInt8(ascii: "b"): out.append(0x08)
                case UInt8(ascii: "f"): out.append(0x0C)
                case UInt8(ascii: "u"):
                    guard var u = hex4() else { return nil }
                    if (0xD800..<0xDC00).contains(u), literal("\\u"), let lo = hex4(), (0xDC00..<0xE000).contains(lo) {
                        u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00)
                    }
                    out.append(contentsOf: Array(String(Character(Unicode.Scalar(u) ?? "\u{FFFD}")).utf8))
                default: out.append(e)
                }
            }
            return nil
        }
    }
}

// MARK: - Prompt rendering

enum Qwen4Template {
    static let imagePlaceholderText = "<|vision_start|><|image_pad|><|vision_end|>"

    /// Maps a request's thinking switch and effort word onto the template's `off|low|high|xhigh`.
    static func effort(enabled: Bool, requested: String?) -> String {
        guard enabled else { return "off" }
        switch requested?.lowercased() {
        case "minimal", "low", "off", "none", "false": return "low"
        case "xhigh", "max": return "xhigh"
        default: return "high"
        }
    }

    /// The tools the model gets to see: none when the client sets `tool_choice` to "none".
    static func tools(in body: OrderedJSON?) -> [OrderedJSON]? {
        body?["tool_choice"]?.stringValue?.lowercased() == "none" ? nil : body?["tools"]?.arrayValue
    }

    static func generationPrompt(effort: String) -> String {
        "<|im_start|>assistant\n<think>" + (effort == "off" ? "</think>" : "")
    }

    /// Python `str.strip()`.
    static func strip(_ s: String) -> String {
        func isSpace(_ u: Unicode.Scalar) -> Bool {
            switch u.value {
            case 0x09...0x0D, 0x1C...0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000: return true
            default: return false
            }
        }
        let u = s.unicodeScalars
        guard let first = u.firstIndex(where: { !isSpace($0) }), let last = u.lastIndex(where: { !isSpace($0) }) else { return "" }
        return String(u[first...last])
    }

    static func content(_ c: OrderedJSON?) -> String {
        switch c {
        case nil, .null?: return ""
        case .string(let s)?: return s
        case .array(let items)?:
            return items.map { item -> String in
                if let s = item.stringValue { return s }
                switch item["type"]?.stringValue {
                case "text": return item["text"]?.stringValue ?? ""
                case "image", "image_url", "input_image": return imagePlaceholderText
                case "video", "video_url": return "<|vision_start|><|video_pad|><|vision_end|>"
                case "audio", "audio_url": return "<|audio_start|><|audio_pad|><|audio_end|>"
                default: return ""
                }
            }.joined()
        case let other?: return other.pythonJSON
        }
    }

    private static func reasoning(_ r: OrderedJSON) -> String {
        switch r {
        case .null: return ""
        case .string(let s): return s
        case .array(let items):
            return items.map { item -> String in
                if let s = item.stringValue { return s }
                let type = item["type"]
                if type == nil || type!.isNull || type?.stringValue == "text" { return item["text"]?.stringValue ?? "" }
                return item.pythonJSON
            }.joined()
        default: return r.pythonJSON
        }
    }

    private static func toolsBlock(_ tools: [OrderedJSON]) -> String {
        var out = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        for tool in tools {
            let function = tool["function"]
            if tool["type"]?.stringValue == "function" && function != nil {
                out += tool.pythonJSON
            } else {
                out += OrderedJSON.object([("type", .string("function")), ("function", function ?? tool)]).pythonJSON
            }
            out += "\n"
        }
        return out + "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            + "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
    }

    private static func toolCalls(_ calls: [OrderedJSON]) -> String {
        var out = ""
        for call in calls {
            var source = call
            if let f = call["function"], case .object = f { source = f }
            out += "<tool_call>\n<function=" + (source["name"]?.stringValue ?? "") + ">\n"
            // OpenAI sends `arguments` as a JSON string; the template wants the decoded object.
            var args = source["arguments"]
            if let s = args?.stringValue { args = OrderedJSON.parse(s) }
            if case .object(let pairs)? = args {
                for (k, v) in pairs {
                    out += "<parameter=" + k + ">\n" + (v.stringValue ?? v.pythonJSON) + "\n</parameter>\n"
                }
            }
            out += "</function>\n</tool_call>"
        }
        return out
    }

    /// Orders each run of tool results like the calls that produced them (only when all resolve).
    private static func orderToolResults(_ messages: [(Int, OrderedJSON)]) -> [(Int, OrderedJSON)] {
        var result: [(Int, OrderedJSON)] = []
        var callIds: [String] = []
        var pending: [(position: Int, message: (Int, OrderedJSON))] = []
        var unresolved = false
        func flush() {
            if !unresolved {
                pending = pending.enumerated()
                    .sorted { ($0.element.position, $0.offset) < ($1.element.position, $1.offset) }
                    .map { $0.element }
            }
            result += pending.map { $0.message }
            pending = []
            unresolved = false
        }
        func idText(_ v: OrderedJSON?) -> String? {
            guard let v, !v.isNull else { return nil }
            return v.stringValue ?? v.pythonJSON
        }
        for entry in messages {
            let m = entry.1
            if m["role"]?.stringValue != "tool" {
                flush()
                if m["role"]?.stringValue == "assistant" {
                    callIds = (m["tool_calls"]?.arrayValue ?? []).compactMap { idText($0["id"]) }
                }
                result.append(entry)
                continue
            }
            switch m["content"] {
            case nil, .null?, .string?: break
            case .array(let parts)?:
                if parts.contains(where: { $0.stringValue == nil && $0["type"]?.stringValue != "text" }) { unresolved = true }
            case .object?: break
            default: unresolved = true
            }
            let position = idText(m["tool_call_id"]).flatMap { callIds.firstIndex(of: $0) }
            if position == nil { unresolved = true }
            pending.append((position ?? 0, entry))
        }
        flush()
        return result
    }

    /// - Parameters:
    ///   - contentOverrides: replacement text by message index (server-side truncation of huge tool output).
    ///   - toolNotice: appended to the last tool result (tool-loop breaker).
    static func render(
        messages: [OrderedJSON],
        tools: [OrderedJSON]?,
        effort: String,
        preserveThinking: Bool = true,
        contentOverrides: [Int: String] = [:],
        toolNotice: String? = nil,
        addGenerationPrompt: Bool = true
    ) -> String {
        var out = "<|im_start|>system\nReasoning effort is set to " + effort + "."
        if let tools, !tools.isEmpty { out += "\n\n" + toolsBlock(tools) }
        out += "<|im_end|>\n"

        let ordered = orderToolResults(Array(messages.enumerated()).map { ($0.offset, $0.element) })
        let lastUser = preserveThinking ? -1 : (ordered.lastIndex(where: { $0.1["role"]?.stringValue == "user" }) ?? -1)
        let lastTool = toolNotice == nil ? nil : ordered.lastIndex(where: { $0.1["role"]?.stringValue == "tool" })

        for (index, entry) in ordered.enumerated() {
            let (original, m) = entry
            var role = m["role"]?.stringValue ?? "user"
            if role == "developer" { role = "system" }
            var text = contentOverrides[original] ?? content(m["content"])
            switch role {
            case "assistant":
                var thought = ""
                if preserveThinking || index >= lastUser, let r = m["reasoning_content"] ?? m["reasoning"] {
                    thought = strip(reasoning(r))
                }
                out += "<|im_start|>assistant\n<think>"
                if effort == "off" && thought.isEmpty { out += "</think>" } else { out += thought + "</think>" }
                out += strip(text)
                if let calls = m["tool_calls"]?.arrayValue { out += toolCalls(calls) }
                out += "<|im_end|>\n"
            case "tool":
                if index == lastTool, let toolNotice { text += toolNotice }
                out += "<|im_start|>tool\n" + text + "\n<|im_end|>\n"
            default:
                out += "<|im_start|>" + role + "\n" + text + "<|im_end|>\n"
            }
        }
        if addGenerationPrompt { out += generationPrompt(effort: effort) }
        return out
    }
}

// MARK: - Tool-call parsing (whole and streamed go through the same incremental parser)

/// One step of a tool call: `name` is set on the first delta of a call only.
struct Qwen4ToolDelta: Sendable {
    let index: Int
    let id: String?
    let name: String?
    let argumentsDelta: String
}

/// Splits assistant text (after `</think>`) into visible content and tool calls. Feed any chunking to
/// `push`, then call `finish`; the result does not depend on where the chunks were cut.
///
/// A call that generation stopped in the middle of (`finish(truncated: true)`) is never completed: what was
/// already streamed stays open, invalid JSON, `cutOff` is set and `completeCalls` leaves the call out.
struct Qwen4ToolCallStream {
    struct Call { let id: String; let name: String; var arguments: String }

    private(set) var content = ""
    private(set) var calls: [Call] = []
    private(set) var cutOff = false
    private var hasOpenCall = false
    var completeCalls: [Call] { hasOpenCall ? Array(calls.dropLast()) : calls }

    private enum State {
        case outside
        case header
        case json
        case params
        case value(key: String, stream: Bool, types: Set<String>)
        case tail
    }
    private var state = State.outside
    private var buf: [UInt8] = []
    private var at = 0
    private var scanFrom = 0
    private var heldSpace: [UInt8] = []
    private var raw: [UInt8] = []          // text of a call not yet recognised, returned as content if it never is
    private var paramCount = 0
    private var valueSent = 0
    private let types: [String: [String: Set<String>]]

    private var newContent = ""
    private var deltas: [Qwen4ToolDelta] = []

    init(tools: [OrderedJSON]?) {
        var map: [String: [String: Set<String>]] = [:]
        for tool in tools ?? [] {
            let f = tool["function"] ?? tool
            guard let name = f["name"]?.stringValue, case .object(let props)? = f["parameters"]?["properties"] else { continue }
            var m: [String: Set<String>] = [:]
            for (key, schema) in props { m[key] = Self.schemaTypes(schema) }
            map[name] = m
        }
        types = map
    }

    private static func schemaTypes(_ schema: OrderedJSON) -> Set<String> {
        var out = Set<String>()
        if let t = schema["type"]?.stringValue { out.insert(t) }
        for t in schema["type"]?.arrayValue ?? [] { if let s = t.stringValue { out.insert(s) } }
        for key in ["anyOf", "oneOf"] {
            for sub in schema[key]?.arrayValue ?? [] { out.formUnion(schemaTypes(sub)) }
        }
        return out
    }

    mutating func push(_ text: String) -> (content: String, deltas: [Qwen4ToolDelta]) {
        buf.append(contentsOf: Array(text.utf8))
        return run(final: false)
    }

    /// - Parameter truncated: generation was stopped (token limit, stop sequence, loop guard); the model did not end it.
    mutating func finish(truncated: Bool = false) -> (content: String, deltas: [Qwen4ToolDelta]) {
        guard truncated else { return run(final: true) }
        newContent = ""
        deltas = []
        switch state {
        case .outside:
            return run(final: true)
        case .tail:
            break   // the call is complete; only its closing tag is missing
        case .json where OrderedJSON.parse(Qwen4Template.strip(text(at..<buf.count))) != nil:
            return run(final: true)
        case .header, .json:
            cutOff = true
        case .params, .value:
            cutOff = true
            // Some clients read empty arguments as "no arguments".
            if calls[calls.count - 1].arguments.isEmpty { add("{") }
        }
        at = buf.count
        raw = []
        state = .outside
        return (newContent, deltas)
    }

    private mutating func run(final: Bool) -> (content: String, deltas: [Qwen4ToolDelta]) {
        newContent = ""
        deltas = []
        while step(final: final) {}
        if at > 4096 { buf.removeFirst(at); scanFrom = max(0, scanFrom - at); at = 0 }
        return (newContent, deltas)
    }

    private static let open = Array("<tool_call>".utf8)
    private static let close = Array("</tool_call>".utf8)
    private static let function = Array("<function=".utf8)
    private static let functionEnd = Array("</function>".utf8)
    private static let parameter = Array("<parameter=".utf8)
    private static let parameterEnd = Array("</parameter>".utf8)

    private static func isSpace(_ c: UInt8) -> Bool { c == 0x20 || (0x09...0x0D).contains(c) }

    /// true: `tag` is at `i`. false: it is not. nil: the buffer ends inside a possible `tag`.
    private func match(_ tag: [UInt8], at i: Int) -> Bool? {
        for k in 0..<tag.count {
            if i + k >= buf.count { return nil }
            if buf[i + k] != tag[k] { return false }
        }
        return true
    }

    private func find(_ tag: [UInt8], from: Int) -> Int? {
        var i = max(from, 0)
        while i + tag.count <= buf.count {
            if buf[i] == tag[0] && match(tag, at: i) == true { return i }
            i += 1
        }
        return nil
    }

    /// Longest suffix of the buffer (from `at`) that is a proper prefix of `tag`.
    private func partialSuffix(_ tag: [UInt8]) -> Int {
        var n = min(tag.count - 1, buf.count - at)
        while n > 0 {
            if buf[(buf.count - n)...].elementsEqual(tag[0..<n]) { return n }
            n -= 1
        }
        return 0
    }

    private func text(_ range: Range<Int>) -> String { String(decoding: buf[range], as: UTF8.self) }

    /// Largest cut `<= end` that does not split a UTF-8 sequence.
    private func boundary(_ end: Int, final: Bool) -> Int {
        if final && end == buf.count { return end }
        var i = end - 1
        var back = 1
        while i >= at && back <= 4 {
            let c = buf[i]
            if c & 0xC0 != 0x80 {
                let len = c < 0x80 ? 1 : (c >= 0xF0 ? 4 : (c >= 0xE0 ? 3 : 2))
                return back >= len ? end : i
            }
            i -= 1
            back += 1
        }
        return end
    }

    /// Content outside tool calls, without leading/trailing whitespace and without the gaps between calls.
    private mutating func emit(_ bytes: ArraySlice<UInt8>) {
        var run = Array(bytes)
        if content.isEmpty { run = Array(run.drop(while: Self.isSpace)) }
        guard let last = run.lastIndex(where: { !Self.isSpace($0) }) else {
            if !content.isEmpty { heldSpace += run }
            return
        }
        let s = String(decoding: heldSpace + run[...last], as: UTF8.self)
        heldSpace = Array(run[(last + 1)...])
        content += s
        newContent += s
    }

    private mutating func skipSpace() {
        while at < buf.count && Self.isSpace(buf[at]) { raw.append(buf[at]); at += 1 }
    }

    private mutating func add(_ s: String) {
        calls[calls.count - 1].arguments += s
        deltas.append(Qwen4ToolDelta(index: calls.count - 1, id: nil, name: nil, argumentsDelta: s))
    }

    private mutating func begin(name: String, arguments: String = "") {
        let id = "call_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12).lowercased()
        calls.append(Call(id: id, name: name, arguments: arguments))
        deltas.append(Qwen4ToolDelta(index: calls.count - 1, id: id, name: name, argumentsDelta: arguments))
        paramCount = 0
        raw = []
    }

    private mutating func endCall() {
        add(paramCount > 0 ? "}" : "{}")
        hasOpenCall = false
        state = .tail
    }

    /// Advances the state machine; false when it needs more input.
    private mutating func step(final: Bool) -> Bool {
        switch state {
        case .outside:
            if let i = find(Self.open, from: at) {
                emit(buf[at..<i])
                heldSpace = []
                at = i + Self.open.count
                raw = Self.open
                state = .header
                return true
            }
            let end = boundary(buf.count - (final ? 0 : partialSuffix(Self.open)), final: final)
            if end > at { emit(buf[at..<end]); at = end }
            return false

        case .header:
            skipSpace()
            if at < buf.count, buf[at] == UInt8(ascii: "{") { state = .json; return true }
            switch match(Self.function, at: at) {
            case true?:
                if let gt = buf[(at + Self.function.count)...].firstIndex(of: UInt8(ascii: ">")) {
                    let name = Qwen4Template.strip(text((at + Self.function.count)..<gt))
                    if !name.isEmpty && !name.contains("\n") {
                        at = gt + 1
                        begin(name: name)
                        hasOpenCall = true
                        state = .params
                        return true
                    }
                } else if !final {
                    return false
                }
            case nil:
                if !final { return false }
            case false?:
                break
            }
            // Not a call after all: hand the text back as content.
            emit(raw[...])
            raw = []
            state = .outside
            return true

        case .json:
            // Fallback for a JSON `{"name":…,"arguments":…}` body.
            let end = find(Self.close, from: at)
            if end == nil && !final { return false }
            let stop = end ?? buf.count
            let body = Qwen4Template.strip(text(at..<stop))
            if let obj = OrderedJSON.parse(body), let name = obj["name"]?.stringValue, !name.isEmpty {
                let a = obj["arguments"]
                begin(name: name, arguments: a?.stringValue ?? a?.pythonJSON ?? "{}")
                at = end == nil ? stop : stop + Self.close.count
            } else {
                at = end == nil ? stop : stop + Self.close.count
                emit((raw + Array(body.utf8) + (end == nil ? [] : Self.close))[...])
            }
            raw = []
            state = .outside
            return true

        case .params:
            skipSpace()
            let p = match(Self.parameter, at: at)
            if p == true {
                guard let gt = buf[(at + Self.parameter.count)...].firstIndex(of: UInt8(ascii: ">")) else {
                    if final { at = buf.count; endCall(); return true }
                    return false
                }
                // The newline after `>` belongs to the format, so wait for the byte that follows it.
                if gt + 1 >= buf.count && !final { return false }
                let key = Qwen4Template.strip(text((at + Self.parameter.count)..<gt))
                at = gt + 1
                if at < buf.count && buf[at] == 0x0A { at += 1 }
                let t = types[calls[calls.count - 1].name]?[key] ?? []
                state = .value(key: key, stream: t == ["string"], types: t)
                scanFrom = at
                valueSent = -1
                return true
            }
            let f = match(Self.functionEnd, at: at)
            if f == true { at += Self.functionEnd.count; endCall(); return true }
            let c = match(Self.close, at: at)
            let o = match(Self.open, at: at)
            if c == true || o == true { endCall(); return true }
            if !final && (p == nil || f == nil || c == nil || o == nil) { return false }
            if at >= buf.count {
                if final { endCall() }
                return false
            }
            at += 1
            return true

        case .value(let key, let stream, let t):
            return value(key: key, stream: stream, types: t, final: final)

        case .tail:
            skipSpace()
            let c = match(Self.close, at: at)
            if c == true { at += Self.close.count; raw = []; state = .outside; return true }
            if match(Self.function, at: at) == true { state = .header; return true }
            if !final && (c == nil || match(Self.function, at: at) == nil) { return false }
            raw = []
            state = .outside
            return true
        }
    }

    /// The value ends at a `</parameter>` that is followed by the next parameter or the end of the
    /// function; any other `</parameter>` is part of the value (code, XML).
    private mutating func value(key: String, stream: Bool, types t: Set<String>, final: Bool) -> Bool {
        var end: Int? = nil
        var after = 0
        var undecided: Int? = nil
        var from = scanFrom
        while let i = find(Self.parameterEnd, from: from) {
            var j = i + Self.parameterEnd.count
            while j < buf.count && Self.isSpace(buf[j]) { j += 1 }
            let p = match(Self.parameter, at: j)
            let f = match(Self.functionEnd, at: j)
            if p == true || f == true { end = i; after = j; break }
            if p == nil || f == nil {
                if final { end = i; after = j } else { undecided = i }
                break
            }
            from = i + 1
            scanFrom = from
        }
        // Nothing found: a later match can only start in the last few bytes, so never rescan the whole value.
        if end == nil && undecided == nil { scanFrom = max(scanFrom, buf.count - Self.parameterEnd.count) }

        // Where the value stops as far as is known now.
        var stop = end ?? undecided ?? (final ? buf.count : buf.count - partialSuffix(Self.parameterEnd))
        if stop > at && buf[stop - 1] == 0x0A && !(final && end == nil && stop < buf.count) { stop -= 1 }
        let done = end != nil || final
        if !done { stop = boundary(stop, final: false) }
        let prefix = (paramCount == 0 ? "{" : ", ") + OrderedJSON.quoted(key) + ": "

        if stream {
            // `valueSent` < 0: the opening quote is still to come; else bytes of the value already sent.
            var piece = ""
            if valueSent < 0 { piece = prefix + "\""; valueSent = 0 }
            if stop - at > valueSent {
                piece += String(OrderedJSON.quoted(text((at + valueSent)..<stop)).dropFirst().dropLast())
                valueSent = stop - at
            }
            if done { piece += "\"" }
            if !piece.isEmpty { add(piece) }
        } else if done {
            let s = text(at..<max(at, stop))
            add(prefix + Self.typed(s, types: t))
        }
        guard done else { return false }
        paramCount += 1
        at = end != nil ? after : buf.count
        state = .params
        return true
    }

    private static func typed(_ s: String, types: Set<String>) -> String {
        let trimmed = Qwen4Template.strip(s)
        if let v = OrderedJSON.parse(trimmed) {
            let accept: Bool
            switch v {
            case .string: accept = false
            case .object: accept = types.isEmpty || types.contains("object") || !types.contains("string")
            case .array: accept = types.isEmpty || types.contains("array") || !types.contains("string")
            case .number: accept = types.isEmpty || types.contains("integer") || types.contains("number") || !types.contains("string")
            case .bool: accept = types.isEmpty || types.contains("boolean") || !types.contains("string")
            case .null: accept = types.isEmpty || types.contains("null") || !types.contains("string")
            }
            if accept { return trimmed }
        }
        return OrderedJSON.quoted(s)
    }
}
