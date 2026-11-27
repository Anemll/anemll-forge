"""OpenAI chat-completions front end that behaves like the forge server (scripts/qwen38_server.py) but generates with
vLLM, and logs the exact token ids of every request (24 Nov 2026, super-adapter trace generation on Colab).

Copied from qwen38_server.py so Pi sees forge's behaviour: prompt rendering (developer -> system, reasoning ->
reasoning_content, tool-call arguments parsed to dicts, the model's chat template with the request's
chat_template_kwargs), the defaults (temperature 1.0 / top_p 0.95 with thinking, 0.7 / 0.8 without, top_k 20, presence
0 / 1.5), the effort mapping (minimal / low -> low, medium, else xhigh), thinking off for Pi's compaction requests, the
thinking budget (low 2048, medium 6144, xhigh 12288, ANSWER_RESERVE 4096) closed with Qwen's budget phrase THINK_STOP,
and the output parsing / streaming (split_output, typed_args, stream_calls, StreamSplitter, the chunk envelope).
Generation: vLLM /v1/completions on token ids (phase 1 = thinking up to the budget, stopped at </think>; THINK_STOP
appended when the budget is hit; phase 2 = the answer). Token ids come back through logprobs as "token_id:N".

Log: LOG (gzip JSONL), one record per request: prompt ids, completion ids (with the injected THINK_STOP span),
budget hit, finish, timings.
    VLLM=http://127.0.0.1:8000 MODEL_DIR=<stand-in dir> LOG=traces.jsonl.gz PORT=8765 python forge_proxy.py"""
import gzip, json, os, re, threading, time, urllib.request, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from transformers import AutoTokenizer

VLLM = os.environ.get("VLLM", "http://127.0.0.1:8000")
VLLM_MODEL = os.environ.get("VLLM_MODEL", "standin")
MODEL_ID = os.environ.get("MODEL_ID", "qwen38-27b-ane")
CTX = int(os.environ.get("CTX", "98304"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "4096"))
BUDGETS = {k: int(v) for k, v in (kv.split("=") for kv in os.environ.get("THINK_BUDGET", "low=2048,medium=6144,xhigh=12288").split(","))}
PRESENCE, PRESENCE_NOTHINK, MIN_P = 0.0, 1.5, 0.0
SUMMARY_PROMPTS = ("You are a context summarization assistant",)
THINK_STOP = ("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly "
              "now.\n</think>\n\n")
ANSWER_RESERVE = 4096
tok = AutoTokenizer.from_pretrained(os.environ["MODEL_DIR"])
THINK_CLOSE = tok.convert_tokens_to_ids("</think>")
EOS = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>") if tok.convert_tokens_to_ids(t) is not None}
STOP_IDS = sorted(EOS)
LOG_LOCK = threading.Lock()
LOGF = gzip.open(os.environ.get("LOG", "traces.jsonl.gz"), "at")


def is_summary_request(messages) -> bool:
    if not messages or messages[0].get("role") not in ("system", "developer"):
        return False
    c = messages[0].get("content")
    text = c if isinstance(c, str) else "".join(p.get("text", "") for p in (c or []) if isinstance(p, dict))
    return text.lstrip().startswith(SUMMARY_PROMPTS)


def _text(content):
    if content is None:
        return ""
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content)


def render(messages, tools, kw):
    msgs = []
    for m in messages:
        m = dict(m)
        m["role"] = "system" if m.get("role") == "developer" else m.get("role")
        m["content"] = _text(m.get("content"))
        if m.get("reasoning") and not m.get("reasoning_content"):
            m["reasoning_content"] = m["reasoning"]
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                f = dict(c.get("function", c))
                if isinstance(f.get("arguments"), str):
                    try:
                        f["arguments"] = json.loads(f["arguments"]) if f["arguments"].strip() else {}
                    except json.JSONDecodeError:
                        f["arguments"] = {"arguments": f["arguments"]}
                calls.append({"type": "function", "function": f})
            m["tool_calls"] = calls
        msgs.append(m)
    text = tok.apply_chat_template(msgs, tools=tools or None, add_generation_prompt=True, tokenize=False, **kw)
    return tok.encode(text, add_special_tokens=False)


def think_budget(thinking, effort, max_tokens):
    b = BUDGETS.get(effort or "medium", BUDGETS.get("medium", 0)) if thinking else 0
    return min(b, max(max_tokens - ANSWER_RESERVE, max_tokens // 2)) if b else 0


def split_output(text, thinking):
    reasoning = ""
    if thinking or text.lstrip().startswith("<think>"):
        body = text.split("<think>", 1)[1] if text.lstrip().startswith("<think>") else text
        if "</think>" in body:
            reasoning, text = body.split("</think>", 1)
        else:
            reasoning, text = body, ""
    calls = []
    for fn, body in re.findall(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", text, re.S):
        params = {k: v for k, v in re.findall(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", body, re.S)}
        calls.append((fn, params))
    content = text.split("<tool_call>", 1)[0] if calls else text
    return reasoning.strip(), content.strip(), calls


def typed_args(name, params, tools):
    schema = {}
    for t in tools or []:
        f = t.get("function", t)
        if f.get("name") == name:
            schema = f.get("parameters", {}).get("properties", {})
    out = {}
    for k, v in params.items():
        typ = schema.get(k, {}).get("type")
        if typ in ("integer", "number", "boolean", "array", "object", "null"):
            try:
                out[k] = json.loads(v)
                continue
            except json.JSONDecodeError:
                pass
        out[k] = v
    return out


PARAM_CLOSE = "\n</parameter>"


def stream_calls(region, tools, final):
    schema = {}
    for t in tools or []:
        f = t.get("function", t)
        schema[f.get("name")] = f.get("parameters", {}).get("properties", {})
    calls = []
    for part in region.split("<tool_call>")[1:]:
        m = re.search(r"<function=([^>\s]+)>", part)
        if not m:
            break
        name, body = m.group(1), part[m.end():]
        props = schema.get(name, {})
        args, n, complete = "", 0, False
        for pm in re.finditer(r"<parameter=([^>\s]+)>", body):
            key = pm.group(1)
            rest = body[pm.end():]
            rest = rest[1:] if rest.startswith("\n") else rest
            end = rest.find("</parameter>")
            args += ("{" if n == 0 else ", ") + json.dumps(key) + ": "
            n += 1
            typed = props.get(key, {}).get("type") in ("integer", "number", "boolean", "array", "object", "null")
            if end < 0:
                if not typed:
                    v = rest if final else rest[:max(0, len(rest) - len(PARAM_CLOSE))]
                    args += '"' + json.dumps(v)[1:-1]
                break
            v = rest[:end]
            v = v[:-1] if v.endswith("\n") else v
            if typed:
                try:
                    args += json.dumps(json.loads(v))
                    continue
                except json.JSONDecodeError:
                    pass
            args += json.dumps(v)
        else:
            if "</function>" in body:
                args += "}" if n else "{}"
                complete = True
        calls.append((name, args, complete))
        if not complete:
            break
    return calls


class StreamSplitter:
    def __init__(self, thinking, tools=None):
        self.acc, self.sent_r, self.sent_c, self.thinking = "", 0, 0, thinking
        self.tools, self.calls = tools, []

    def feed(self, delta, final=False):
        self.acc += delta
        acc, out = self.acc, {}
        hold = 0 if final else 12
        if self.thinking or acc.lstrip().startswith("<think>"):
            body = acc.split("<think>", 1)[1] if acc.lstrip().startswith("<think>") else acc
            end = body.find("</think>")
            r = body if end < 0 else body[:end]
            limit = len(r) if end >= 0 else max(0, len(r) - hold)
            if limit > self.sent_r:
                out["reasoning_content"] = r[self.sent_r:limit].lstrip("\n") if self.sent_r == 0 else r[self.sent_r:limit]
                self.sent_r = limit
            if end < 0:
                return out
            content = body[end + len("</think>"):]
        elif not final and "<think>".startswith(acc.lstrip()) and acc.strip():
            return out
        else:
            content = acc
        stopper = content.find("<tool_call>")
        if stopper >= 0:
            deltas = []
            for i, (name, args, _) in enumerate(stream_calls(content[stopper:], self.tools, final)):
                if i == len(self.calls):
                    self.calls.append([f"call_{uuid.uuid4().hex[:12]}", name, ""])
                    deltas.append({"index": i, "id": self.calls[i][0], "type": "function",
                                   "function": {"name": name, "arguments": ""}})
                sent = self.calls[i][2]
                if len(args) > len(sent) and args.startswith(sent):
                    deltas.append({"index": i, "function": {"arguments": args[len(sent):]}})
                    self.calls[i][2] = args
            if deltas:
                out["tool_calls"] = deltas
        limit = stopper if stopper >= 0 else max(0, len(content) - (0 if final else hold))
        c = content[:limit]
        skipped = len(c) - len(c.lstrip("\n")) if self.sent_c == 0 else 0
        if limit > self.sent_c + skipped:
            out["content"] = content[self.sent_c + skipped:limit]
            self.sent_c = limit
        return out


def vllm_stream(prompt_ids, max_tokens, sp, stop_ids, on_ids):
    """Stream a vLLM completion over token ids; on_ids(list of new ids); -> finish_reason."""
    body = {"model": VLLM_MODEL, "prompt": prompt_ids, "max_tokens": max_tokens, "stream": True, "logprobs": 0,
            "return_tokens_as_token_ids": True, "skip_special_tokens": False, "stop_token_ids": stop_ids,
            "include_stop_str_in_output": True, **sp}
    req = urllib.request.Request(VLLM + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    finish = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ch = json.loads(line[5:])["choices"][0]
            toks = (ch.get("logprobs") or {}).get("tokens") or []
            ids = [int(t.split(":", 1)[1]) for t in toks if t.startswith("token_id:")]
            if ids:
                on_ids(ids)
            finish = ch.get("finish_reason") or finish
    return finish


def generate(ids, max_tokens, sp, budget, on_text):
    """Forge's generation contract on vLLM: -> (text, finish, completion ids, injected span, budget hit)."""
    out, dec_len = [], [0]

    def take(new):
        out.extend(new)
        visible = [t for t in out if t not in EOS]
        text = tok.decode(visible, skip_special_tokens=False)
        on_text(text[dec_len[0]:])
        dec_len[0] = len(text)
    injected, hit = None, False
    if budget:
        f1 = vllm_stream(ids, budget, sp, STOP_IDS + [THINK_CLOSE], take)
        if out and out[-1] in EOS:
            return tok.decode([t for t in out if t not in EOS], skip_special_tokens=False), "stop", out, None, False
        if not out or out[-1] != THINK_CLOSE:   # the budget ran out inside the thinking: close it like forge
            hit = True
            stop_ids = tok.encode(THINK_STOP, add_special_tokens=False)
            injected = [len(out), len(out) + len(stop_ids)]
            take(stop_ids)
        left = max_tokens - len(out)
        f2 = vllm_stream(ids + out, max(1, left), sp, STOP_IDS, take) if left > 0 else "length"
        finish = f2
    else:
        finish = vllm_stream(ids, max_tokens, sp, STOP_IDS, take)
    finish = "length" if finish == "length" else "stop"
    return tok.decode([t for t in out if t not in EOS], skip_special_tokens=False), finish, out, injected, hit


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            return self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "anemll",
                                                                 "max_model_len": CTX}]})
        if self.path.rstrip("/") == "/health":
            return self._json(200, {"status": "ok"})
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            return self._json(404, {"error": {"message": "not found"}})
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        kw = dict(req.get("chat_template_kwargs") or {})
        kw.setdefault("enable_thinking", True)
        effort = req.get("reasoning_effort") or kw.get("reasoning_effort")
        if effort:
            kw["reasoning_effort"] = {"minimal": "low", "low": "low", "medium": "medium"}.get(effort, "xhigh")
        summary = kw["enable_thinking"] and is_summary_request(req.get("messages"))
        if summary:
            kw["enable_thinking"] = False
            kw.pop("reasoning_effort", None)
        thinking = bool(kw["enable_thinking"])
        tools = req.get("tools") if req.get("tool_choice") != "none" else None
        temp = req.get("temperature"); temp = (1.0 if thinking else 0.7) if temp is None else float(temp)
        top_p = req.get("top_p"); top_p = (0.95 if thinking else 0.8) if top_p is None else float(top_p)
        top_k = int(req.get("top_k") or 20)
        min_p = req.get("min_p"); min_p = (MIN_P if thinking else 0.0) if min_p is None else float(min_p)
        presence = req.get("presence_penalty")
        presence = (PRESENCE if thinking else PRESENCE_NOTHINK) if presence is None else float(presence)
        sp = {"temperature": temp, "top_p": top_p, "top_k": top_k, "min_p": min_p, "presence_penalty": presence}
        if req.get("seed") is not None:
            sp["seed"] = int(req["seed"])
        stream = bool(req.get("stream"))
        include_usage = bool((req.get("stream_options") or {}).get("include_usage"))
        rid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())
        try:
            ids = render(req.get("messages", []), tools, kw)
        except Exception as e:  # noqa: BLE001
            return self._json(400, {"error": {"message": f"template error: {e}"}})
        room = CTX - len(ids) - 1
        if room <= 0:
            return self._json(400, {"error": {"message": f"prompt is {len(ids)} tokens; context is {CTX}",
                                              "code": "context_length_exceeded"}})
        max_tokens = min(req.get("max_completion_tokens") or req.get("max_tokens") or MAX_TOKENS, room)
        budget = int(req["thinking_budget"]) if thinking and req.get("thinking_budget") is not None else \
            think_budget(thinking, kw.get("reasoning_effort"), max_tokens)
        t0 = time.time()
        if stream:
            self.send_response(200); self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "close"); self.end_headers()

            def emit(delta, finish=None, usage=None):
                chunk = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                         "choices": [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}]}
                if usage:
                    chunk["usage"] = usage
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode()); self.wfile.flush()
            splitter = StreamSplitter(thinking, tools)
            emit({"role": "assistant", "content": ""})

            def on_text(d):
                o = splitter.feed(d)
                if o:
                    emit(o)
            text, finish, out, injected, hit = generate(ids, max_tokens, sp, budget, on_text)
            tail = splitter.feed("", final=True)
            if tail:
                emit(tail)
            if splitter.calls:
                finish = "tool_calls"
            else:
                _, _, calls = split_output(text, thinking)
                if calls:
                    emit({"tool_calls": [{"index": i, "id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                                          "function": {"name": fn, "arguments": json.dumps(typed_args(fn, p, tools))}}
                                         for i, (fn, p) in enumerate(calls)]})
                    finish = "tool_calls"
            emit({}, finish=finish)
            if include_usage:
                emit({}, usage={"prompt_tokens": len(ids), "completion_tokens": len(out),
                                "total_tokens": len(ids) + len(out), "prompt_tokens_details": {"cached_tokens": 0}})
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        else:
            text, finish, out, injected, hit = generate(ids, max_tokens, sp, budget, lambda d: None)
            reasoning, content, calls = split_output(text, thinking)
            msg = {"role": "assistant", "content": content or (None if calls else "")}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if calls:
                msg["tool_calls"] = [{"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                                      "function": {"name": fn, "arguments": json.dumps(typed_args(fn, p, tools))}}
                                     for fn, p in calls]
                finish = "tool_calls"
            self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                             "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                             "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out),
                                       "total_tokens": len(ids) + len(out)}})
        rec = {"rid": rid, "t": t0, "seconds": round(time.time() - t0, 2), "session": self.headers.get("X-Trace-Session"),
               "thinking": thinking, "effort": kw.get("reasoning_effort"), "summary": summary, "budget": budget,
               "budget_hit": hit, "injected": injected, "finish": finish, "sampling": sp, "n_tools": len(tools or []),
               "prompt_ids": ids, "completion_ids": out}
        with LOG_LOCK:
            LOGF.write(json.dumps(rec) + "\n"); LOGF.flush()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8765"))
    print(f"forge_proxy on :{port} -> {VLLM} ({VLLM_MODEL}), budgets {BUDGETS}, ctx {CTX}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
