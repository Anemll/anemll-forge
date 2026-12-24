"""Qwen4 server prompt renderer and tool-call parser (Qwen4Template.swift), on synthetic requests only.

Expected renders in qwen4_template_cases.json are the output of the model's own chat template (tokenizer.chat_template
in the target GGUF). To check them against a template file again, set QWEN4_CHAT_TEMPLATE=<path> (needs jinja2);
add --update to rewrite the file after changing a case. Needs swiftc; no model is loaded."""
import copy
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
RENDERER = TESTS.parent / "research/qwen4/ios_qwen4_verify/AnemllForge/Qwen4Template.swift"
EXPECTED = TESTS / "qwen4_template_cases.json"

HARNESS = r'''
import Foundation

// harness render <bodies.json> <out.json> | harness parse <cases.json> <out.json>
let args = CommandLine.arguments
let input = OrderedJSON.parse(bytes: [UInt8](FileManager.default.contents(atPath: args[2])!))!.arrayValue!

func effort(_ body: OrderedJSON) -> String {
    let kwargs = body["chat_template_kwargs"]
    var enabled = true
    if case .bool(let b)? = kwargs?["enable_thinking"] { enabled = b }
    let requested = body["reasoning_effort"]?.stringValue ?? kwargs?["reasoning_effort"]?.stringValue
    if requested == "off" || requested == "none" { enabled = false }
    return Qwen4Template.effort(enabled: enabled, requested: requested)
}

let output: [OrderedJSON] = input.map { item in
    if args[1] == "render" {
        var preserve = true
        if case .bool(let b)? = item["chat_template_kwargs"]?["preserve_thinking"] { preserve = b }
        return .string(Qwen4Template.render(
            messages: item["messages"]!.arrayValue!, tools: Qwen4Template.tools(in: item),
            effort: effort(item), preserveThinking: preserve))
    }
    var stream = Qwen4ToolCallStream(tools: item["tools"]?.arrayValue)
    var content = "", names: [String] = [], arguments: [String] = []
    func take(_ r: (content: String, deltas: [Qwen4ToolDelta])) {
        content += r.content
        for d in r.deltas {
            if let name = d.name { names.append(name); arguments.append("") }
            arguments[d.index] += d.argumentsDelta
        }
    }
    for chunk in item["chunks"]!.arrayValue! { take(stream.push(chunk.stringValue!)) }
    var truncated = false
    if case .bool(let b)? = item["truncated"] { truncated = b }
    take(stream.finish(truncated: truncated))
    func list(_ calls: [(String, String)]) -> OrderedJSON {
        .array(calls.map { name, a in
            .object([("name", .string(name)), ("arguments", OrderedJSON.parse(a) ?? .string("INVALID " + a))])
        })
    }
    return .object([("content", .string(content)), ("calls", list(Array(zip(names, arguments)))),
                    ("complete", list(stream.completeCalls.map { ($0.name, $0.arguments) })),
                    ("cut_off", .bool(stream.cutOff))])
}
try! OrderedJSON.array(output).pythonJSON.write(toFile: args[3], atomically: true, encoding: .utf8)
'''


def render_cases():
    tools = [{"type": "function", "function": {"name": "f", "description": "Grüße 🎉 </tools> \u2028 \x01",
              "parameters": {"type": "object", "properties": {"z": {"type": "string"}, "a": {
                  "type": "number", "default": 1.0, "maximum": 1e16, "minimum": 1e-7, "x": -0.0}}}}},
             {"function": {"name": "g", "parameters": {}}}, {"name": "h", "b": None, "a": True}]

    def call(i, args):
        return {"id": i, "type": "function", "function": {"name": "f", "arguments": args}}

    nested = json.dumps({"z": "line1\nline2 </parameter> ü", "a": {"k": [1, 2.5, None, True, {"d": "é"}], "b": {}},
                         "n": 10**25})
    return [
        {"messages": [{"role": "user", "content": "hi"}]},
        {"messages": [{"role": "system", "content": "one"}, {"role": "developer", "content": "two"},
                      {"role": "user", "content": " q \n"}, {"role": "system", "content": "three"},
                      {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}],
         "tools": tools, "reasoning_effort": "low"},
        # parallel calls, results out of order, an unknown id and an already answered id
        {"messages": [{"role": "user", "content": "go"},
                      {"role": "assistant", "content": "\n\n text \n", "reasoning_content": " \nthink\u00a0\n",
                       "tool_calls": [call("a", nested), call("b", "{}"), call("c", '{"z":"x"}')]},
                      {"role": "tool", "tool_call_id": "c", "content": "three"},
                      {"role": "tool", "tool_call_id": "a", "content": "one\n"},
                      {"role": "tool", "tool_call_id": "b", "content": [{"type": "text", "text": "two"}]},
                      {"role": "assistant", "content": None, "reasoning": ""},
                      {"role": "tool", "tool_call_id": "zz", "content": "unresolved"},
                      {"role": "tool", "tool_call_id": "a", "content": "stays"}],
         "tools": tools, "reasoning_effort": "xhigh"},
        {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "c"},
                      {"role": "assistant", "content": "d", "reasoning_content": "r"}, {"role": "user", "content": "v"}],
         "reasoning_effort": "off", "tools": []},
        {"messages": [{"role": "user", "content": "u"},
                      {"role": "assistant", "content": "c", "reasoning_content": "old"},
                      {"role": "user", "content": "v"},
                      {"role": "assistant", "content": "d", "reasoning_content": "new"}],
         "chat_template_kwargs": {"preserve_thinking": False, "reasoning_effort": "medium"}},
        {"messages": [{"role": "user", "content": "u"}], "chat_template_kwargs": {"enable_thinking": False}},
        # the client forbids tools: the model must not see them
        {"messages": [{"role": "user", "content": "u"}], "tools": tools, "tool_choice": "none"},
        {"messages": [{"role": "user", "content": "u"}], "tools": tools[1:2], "tool_choice": "auto"},
    ]


def parse_cases():
    """(text, expected calls, expected content)"""
    tools = [{"type": "function", "function": {"name": "w", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "content": {"type": "string"}, "n": {"type": "integer"}, "x": {"type": "number"},
        "b": {"type": "boolean"}, "o": {"type": "object"}, "l": {"type": "array"},
        "u": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}}}]

    def xml(name, args):
        body = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n"
                       "</parameter>\n" for k, v in args.items())
        return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"

    def case(calls, before="", between="", after=""):
        text = before + between.join(xml(n, a) for n, a in calls) + after
        return text, [{"name": n, "arguments": a} for n, a in calls], before.strip()

    code = ('def f():\n    s = "</parameter>"\n    t = """\n</parameter>\n  </other></tool_call></function>\n"""\n'
            '\treturn "é🎉<tool_call>"\n')
    return tools, [
        case([("w", {"path": "a/b.txt", "content": code})], before="Writing it.\n\n"),
        case([("w", {"n": 3, "x": -2.5, "b": False, "o": {"k": [1, {"z": None}]}, "l": []})]),
        case([("w", {"path": "p", "content": "\n  lead and trail  \n\n"}), ("w", {"u": None}), ("w", {"u": "text"})],
             between="\n"),
        case([("w", {}), ("other", {"free": "tekst", "num": 7, "obj": {"a": 1}})]),
        case([("w", {"content": "<p>x</p>\r\n</parameter", "path": ""})], after="\n"),
        ("just text with <tool and a < b ", [], "just text with <tool and a < b"),
        ('<tool_call>\n{"name": "w", "arguments": {"path": "j"}}\n</tool_call>',
         [{"name": "w", "arguments": {"path": "j"}}], ""),
        # the model itself ended the reply without the closing tags
        ("<tool_call>\n<function=w>\n<parameter=content>\nleft open",
         [{"name": "w", "arguments": {"content": "left open"}}], ""),
    ]


def cut_off_cases():
    """(text, content, complete calls, streamed arguments of the call left open or None, cut off)"""
    done = "<tool_call>\n<function=w>\n<parameter=path>\na.txt\n</parameter>\n</function>"
    call = {"name": "w", "arguments": {"path": "a.txt"}}
    return [
        ("Hi.\n<tool_call>\n<function=w>\n<parameter=content>\nrm -rf /tmp/a", "Hi.", [],
         '{"content": "rm -rf /tmp/a', True),
        # `</parameter>` may still turn out to be part of the value here, so the string stays open
        ("<tool_call>\n<function=w>\n<parameter=path>\na.txt\n</parameter>\n", "", [], '{"path": "a.txt', True),
        ("<tool_call>\n<function=w>\n<parameter=path>\na.txt\n</parameter>\n<parameter=con", "", [],
         '{"path": "a.txt"', True),
        ("<tool_call>\n<function=w>\n<parameter=n>\n12", "", [], "{", True),   # 12 may have become 123
        ("<tool_call>\n<function=w>\n", "", [], "{", True),
        ("<tool_call>\n<func", "", [], None, True),
        ('<tool_call>\n{"name": "w", "arguments": {"path": "a', "", [], None, True),
        (done + "\n</tool_call>\n<tool_call>\n<function=w>\n<parameter=content>\nx", "", [call],
         '{"content": "x', True),
        # nothing is missing from these calls
        (done, "", [call], None, False),
        (done + "\n</tool_c", "", [call], None, False),
        (done + "\n</tool_call>", "", [call], None, False),
        ('<tool_call>\n{"name": "w", "arguments": {"path": "a.txt"}}\n', "", [call], None, False),
        ("plain text that stops he", "plain text that stops he", [], None, False),
    ]


def chunkings(text, rng, trials=60):
    for trial in range(trials):   # trial 0: whole text, trial 1: one code point at a time
        chunks, i = [], 0
        while i < len(text):
            step = len(text) if trial == 0 else rng.randint(1, 1 + (trial - 1) % 23)
            chunks.append(text[i:i + step])
            i += step
        yield chunks


def jinja_render(template_path, bodies):
    import jinja2
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(Extension):
        tags = {"generation"}

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(["name:endgeneration"], drop_needle=True)

    def raise_exception(message):
        raise ValueError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[Generation, jinja2.ext.loopcontrols])
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    env.globals["raise_exception"] = raise_exception
    template = env.from_string(Path(template_path).read_text(encoding="utf-8"))
    out = []
    for body in copy.deepcopy(bodies):
        for m in body["messages"]:
            for c in m.get("tool_calls") or []:
                fn = c.get("function", c)
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"])
        kwargs = body.get("chat_template_kwargs") or {}
        effort = body.get("reasoning_effort") or kwargs.get("reasoning_effort")
        enabled = kwargs.get("enable_thinking", True) and effort not in ("off", "none")
        effort = "off" if not enabled else {"low": "low", "minimal": "low", "xhigh": "xhigh"}.get(effort, "high")
        tools = None if body.get("tool_choice") == "none" else body.get("tools")
        out.append(template.render(messages=body["messages"], tools=tools, reasoning_effort=effort,
                                   preserve_thinking=kwargs.get("preserve_thinking", True),
                                   add_generation_prompt=True))
    return out


@unittest.skipUnless(shutil.which("swiftc"), "needs swiftc")
class Qwen4TemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.work = Path(cls.tmp.name)
        (cls.work / "main.swift").write_text(HARNESS, encoding="utf-8")
        subprocess.run(["swiftc", str(RENDERER), str(cls.work / "main.swift"), "-o", str(cls.work / "harness")],
                       check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def harness(self, mode, items):
        src, dst = self.work / f"{mode}.json", self.work / f"{mode}.out.json"
        src.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        subprocess.run([str(self.work / "harness"), mode, str(src), str(dst)], check=True)
        return json.loads(dst.read_text(encoding="utf-8"))

    def test_render_matches_the_model_template(self):
        expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
        got = self.harness("render", render_cases())
        self.assertEqual(len(got), len(expected))
        for n, (mine, want) in enumerate(zip(got, expected)):
            with self.subTest(case=n):
                self.assertEqual(mine, want)

    @unittest.skipUnless(os.environ.get("QWEN4_CHAT_TEMPLATE"), "set QWEN4_CHAT_TEMPLATE")
    def test_expected_renders_match_the_template_file(self):
        self.assertEqual(jinja_render(os.environ["QWEN4_CHAT_TEMPLATE"], render_cases()),
                         json.loads(EXPECTED.read_text(encoding="utf-8")))

    def test_tool_calls_parse_the_same_in_any_chunking(self):
        tools, cases = parse_cases()
        rng = random.Random(1)
        items, want = [], []
        for text, calls, content in cases:
            for chunks in chunkings(text, rng):
                items.append({"tools": tools, "chunks": chunks})
                want.append({"content": content, "calls": calls, "complete": calls, "cut_off": False})
        got = self.harness("parse", items)
        self.assertEqual(len(got), len(want))
        for n, (mine, expected) in enumerate(zip(got, want)):
            self.assertEqual(mine, expected, f"case {n // 60}, chunking {n % 60}")

    def test_a_cut_off_tool_call_is_never_completed(self):
        tools, _ = parse_cases()
        rng = random.Random(2)
        items, want = [], []
        for text, content, complete, left_open, cut_off in cut_off_cases():
            calls = complete + ([] if left_open is None else [{"name": "w", "arguments": "INVALID " + left_open}])
            for chunks in chunkings(text, rng):
                items.append({"tools": tools, "chunks": chunks, "truncated": True})
                want.append({"content": content, "calls": calls, "complete": complete, "cut_off": cut_off})
        got = self.harness("parse", items)
        self.assertEqual(len(got), len(want))
        for n, (mine, expected) in enumerate(zip(got, want)):
            self.assertEqual(mine, expected, f"case {n // 60}, chunking {n % 60}")


if __name__ == "__main__":
    if "--update" in sys.argv:
        renders = jinja_render(os.environ["QWEN4_CHAT_TEMPLATE"], render_cases())
        EXPECTED.write_text(json.dumps(renders, ensure_ascii=True, indent=1) + "\n", encoding="utf-8")
    else:
        unittest.main()
