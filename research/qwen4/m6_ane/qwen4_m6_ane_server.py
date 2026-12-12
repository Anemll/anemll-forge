#!/usr/bin/env python3
"""OpenAI-compatible 96K M6 CoreAI ANE + Metal 4 Server for Qwen4-35B-A3B (`ane-qwen4` for pi).

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (streaming SSE + non-streaming, Qwen4 reasoning_content + tool_calls!)

Features matching anemll-forge CoreAI workflow:
  - 281/281 M6 h18g ANE functions (30L GDN + 10L QSA proj + 40L ShExp + MTP40 + 16-split LM Head)
  - Metal 4 IQ2_S Routed MoE (mlp-in-ram) overlapped concurrently with ANE ShExp
  - 96K (98,304 tok) Metal QSA Block-4 Sparse FlashAttention + KV Cache
  - Exact prefix-continuation KV/GDN reuse for multi-turn pi agent sessions
  - Dec 7 MTP3 (T=4) parallel ANE+Metal verification
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path

# MANDATORY Global Rule: enforce bonded Mode 2 before importing CoreAI on M6 (h18g)
os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_m6_ane_engine import (  # noqa: E402
    Qwen4M6ANEEngine, Qwen4M6HybridEngine, ANE_DIR, HYBRID_ANE_DIR, GGUF_PATH, PLE_PATH, MTP_GGUF_PATH,
)

MODEL_ID = "qwen4-35b-a3b-ane"


def format_qwen4_prompt(messages: list[dict], tools: list[dict] | None, enable_thinking: bool) -> str:
    """Format OpenAI chat messages + optional tools into exact Qwen4 ChatML."""
    out: list[str] = []
    sys_parts: list[str] = []
    rest: list[dict] = []
    for m in messages:
        role = m.get("role", "user")
        if role == "system" and not rest:
            c = m.get("content", "")
            if isinstance(c, list):
                c = "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            if c:
                sys_parts.append(c)
        else:
            rest.append(m)

    if not enable_thinking:
        sys_parts.append("Reasoning effort is set to off.")

    if tools:
        tool_descs = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
        sys_parts.append(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            f"{tool_descs}\n</tools>\n\n"
            "For each function call, return a json object with function name and arguments within "
            "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"
        )

    if sys_parts:
        out.append("<|im_start|>system\n" + "\n\n".join(sys_parts) + "<|im_end|>\n")

    for m in rest:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
        if content is None:
            content = ""

        if role == "tool":
            out.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")
        elif role == "assistant":
            tc_str = ""
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args_obj = json.loads(args)
                    except Exception:
                        args_obj = args
                else:
                    args_obj = args
                tc_str += "\n<tool_call>\n" + json.dumps({"name": fn.get("name", ""), "arguments": args_obj}, ensure_ascii=False) + "\n</tool_call>"
            body = content + tc_str
            if not enable_thinking and not body.startswith("<think>"):
                body = "<think></think>" + body
            out.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
        else:
            out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    if enable_thinking:
        out.append("<|im_start|>assistant\n<think>\n")
    else:
        out.append("<|im_start|>assistant\n<think></think>")
    return "".join(out)


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Extract <tool_call>...</tool_call> blocks into OpenAI tool_calls list."""
    calls: list[dict] = []
    def _repl(m):
        raw = m.group(1).strip()
        try:
            obj = json.loads(raw)
            name = obj.get("name", "")
            args = obj.get("arguments", {})
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            calls.append({
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": name, "arguments": args},
            })
            return ""
        except Exception:
            return m.group(0)
    cleaned = re.sub(r"<tool_call>\s*(.*?)\s*</tool_call>", _repl, text, flags=re.S).strip()
    return cleaned, calls


def sample_token(logits: np.ndarray, temp: float, top_p: float, top_k: int) -> int:
    if temp <= 1e-5:
        return int(np.argmax(logits))
    x = logits.astype(np.float32) / float(temp)
    if top_k > 0 and top_k < x.size:
        idx = np.argpartition(x, -top_k)[-top_k:]
        vals = x[idx]
    else:
        idx = np.arange(x.size)
        vals = x
    vals = vals - np.max(vals)
    probs = np.exp(vals)
    probs /= np.sum(probs)
    if 0.0 < top_p < 1.0:
        order = np.argsort(-probs)
        csum = np.cumsum(probs[order])
        cut = int(np.searchsorted(csum, top_p)) + 1
        order = order[: max(1, cut)]
        probs = probs[order]
        probs /= np.sum(probs)
        idx = idx[order]
    return int(np.random.choice(idx, p=probs))


class ANEServerState:
    def __init__(self, eng: Qwen4M6ANEEngine | Qwen4M6HybridEngine, use_mtp3: bool = True):
        self.eng = eng
        self.is_hybrid = isinstance(eng, Qwen4M6HybridEngine)
        self.use_mtp3 = use_mtp3 and eng.use_mtp
        self.lock = threading.Lock()
        self.cached_tokens: list[int] = []
        self.last_logits_buf = None
        self.mtp_seeded = False

    def generate_stream(
        self,
        prompt_tokens: list[int],
        max_tokens: int,
        temp: float,
        top_p: float,
        top_k: int,
        enable_thinking: bool,
        stop_seqs: list[str],
    ):
        with self.lock:
            eng = self.eng
            # Exact prefix continuation check (zero re-prefill on multi-turn pi tool loops!)
            can_continue = (
                len(self.cached_tokens) > 0
                and len(prompt_tokens) > len(self.cached_tokens)
                and prompt_tokens[: len(self.cached_tokens)] == self.cached_tokens
            )
            if can_continue:
                delta = prompt_tokens[len(self.cached_tokens) :]
                t0 = time.perf_counter()
                logits_buf, pre_ms = eng.prefill(delta)
                n_prefilled = len(delta)
            else:
                eng.reset()
                self.cached_tokens = []
                logits_buf, pre_ms = eng.prefill(prompt_tokens)
                n_prefilled = len(prompt_tokens)

            self.cached_tokens = list(prompt_tokens)
            pre_tps = n_prefilled / max(1e-6, pre_ms / 1000.0)

            # First token
            if temp <= 1e-5:
                cur = eng.argmax(logits_buf, 1)[0]
            else:
                cur = sample_token(eng.logits_f32(logits_buf, 0), temp, top_p, top_k)

            # MTP3 greedy fast path when temp == 0
            use_mtp_now = self.use_mtp3 and (temp <= 1e-5)
            out_tokens: list[int] = []
            t_dec0 = time.perf_counter()
            utf8_buf = bytearray()
            in_think = enable_thinking
            full_content = ""
            n_cycles = 0
            n_drafted = 0
            n_accepted = 0

            def emit_tokens(toks: list[int]):
                nonlocal in_think, full_content
                events = []
                for tk in toks:
                    if eng.is_eog(tk):
                        events.append(("eog", ""))
                        return events, True
                    out_tokens.append(tk)
                    utf8_buf.extend(eng.detokenize_token(tk))
                    # Flush valid UTF-8 prefix
                    try:
                        s = utf8_buf.decode("utf-8")
                        utf8_buf.clear()
                    except UnicodeDecodeError as e:
                        if e.start > 0:
                            s = bytes(utf8_buf[: e.start]).decode("utf-8", errors="ignore")
                            del utf8_buf[: e.start]
                        else:
                            s = ""
                    if not s:
                        continue
                    if in_think:
                        if "</think>" in s:
                            before, after = s.split("</think>", 1)
                            if before:
                                events.append(("reasoning", before))
                            in_think = False
                            if after:
                                full_content += after
                                events.append(("content", after))
                        else:
                            events.append(("reasoning", s))
                    else:
                        full_content += s
                        events.append(("content", s))
                    for st in stop_seqs:
                        if st and st in full_content:
                            events.append(("stop", ""))
                            return events, True
                return events, False

            evs, done = emit_tokens([cur])
            for kind, txt in evs:
                if kind in ("reasoning", "content"):
                    yield kind, txt, None
            if done or len(out_tokens) >= max_tokens:
                # Commit cur into cache so next turn continues cleanly
                pass

            if not done and len(out_tokens) < max_tokens:
                mtp_margin_pos = 7 if self.is_hybrid else 5
                while not done and len(out_tokens) < max_tokens and eng.pos + mtp_margin_pos < eng.max_ctx:
                    if not use_mtp_now or ((not self.is_hybrid) and (max_tokens - len(out_tokens) < 4)):
                        if self.is_hybrid:
                            lb = eng.forward_t1(cur)
                            self.cached_tokens.append(cur)
                        else:
                            lb = eng.forward_trunk_block([cur], eng.pos, need_logits=True, last_only=True)
                            if eng.use_mtp:
                                eng.L.q4h_save_trunk_h(eng.eng, 1)
                                eng._run_mtp_t1(cur, eng.pos, h_src=0, trunk_idx=0, need_logits=False)
                                eng.L.q4h_set_pending_h_from_trunk(eng.eng, 0)
                            self.cached_tokens.append(cur)
                            eng.pos += 1
                        cur = eng.argmax(lb, 1)[0] if temp <= 1e-5 else sample_token(eng.logits_f32(lb, 0), temp, top_p, top_k)
                        n_cycles += 1
                        evs, done = emit_tokens([cur])
                        for kind, txt in evs:
                            if kind in ("reasoning", "content"):
                                yield kind, txt, None
                    elif self.is_hybrid:
                        committed_in = cur
                        batch_new, n_acc, n_dft, bonus = eng.mtp5_step(cur)
                        self.cached_tokens.append(committed_in)
                        for tk in batch_new[:-1]:
                            self.cached_tokens.append(tk)
                        n_cycles += 1
                        n_drafted += n_dft
                        n_accepted += n_acc

                        evs, done = emit_tokens(batch_new)
                        for kind, txt in evs:
                            if kind in ("reasoning", "content"):
                                yield kind, txt, None
                        cur = bonus
                    else:
                        # Zero-rollback MTP3 (T=4) + 81K ANE draft head + exact blk.40 KV catch-up!
                        committed_in = cur
                        batch_new, n_acc, bonus = eng.mtp3_step(cur)
                        # Committed trunk inputs are [committed_in] + accepted drafts (= batch_new[:-1])
                        self.cached_tokens.append(committed_in)
                        for tk in batch_new[:-1]:
                            self.cached_tokens.append(tk)
                        n_cycles += 1
                        n_drafted += 3
                        n_accepted += n_acc

                        evs, done = emit_tokens(batch_new)
                        for kind, txt in evs:
                            if kind in ("reasoning", "content"):
                                yield kind, txt, None
                        cur = bonus

            dec_ms = (time.perf_counter() - t_dec0) * 1000.0
            dec_tps = max(1, len(out_tokens)) / max(1e-6, dec_ms / 1000.0)
            stats = {
                "prompt_tokens": len(prompt_tokens),
                "prefilled_tokens": n_prefilled,
                "completion_tokens": len(out_tokens),
                "prompt_per_second": round(pre_tps, 2),
                "predicted_per_second": round(dec_tps, 2),
                "draft_n": n_drafted,
                "draft_n_accepted": n_accepted,
                "full_content": full_content,
            }
            print(
                f"[ane-qwen4] prompt={len(prompt_tokens)} (new={n_prefilled} @ {pre_tps:.1f} t/s) | "
                f"gen={len(out_tokens)} @ {dec_tps:.1f} t/s | mtp={n_accepted}/{n_drafted} | pos={eng.pos}",
                flush=True,
            )
            yield "done", "", stats


def make_handler(state: ANEServerState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path == "/health":
                backend = (
                    f"m6-hybrid-{state.eng.ane_layers}L-ane-m2+{40 - state.eng.ane_layers}L-metal4-nax"
                    if state.is_hybrid
                    else "m6-coreai-ane+metal4"
                )
                self._send_json(200, {"status": "ok", "model": MODEL_ID, "backend": backend, "ctx": state.eng.max_ctx})
            elif self.path in ("/v1/models", "/models"):
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": MODEL_ID,
                        "object": "model",
                        "owned_by": "anemll-forge",
                        "context_window": state.eng.max_ctx,
                    }],
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = body.get("messages", [])
            tools = body.get("tools")
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
            temp = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 0.95))
            top_k = int(body.get("top_k", 20))
            stream = bool(body.get("stream", False))
            stop = body.get("stop") or []
            if isinstance(stop, str):
                stop = [stop]

            ctk = body.get("chat_template_kwargs") or {}
            if "enable_thinking" in ctk:
                enable_thinking = bool(ctk["enable_thinking"])
            elif body.get("reasoning_effort") in ("none", "off", False):
                enable_thinking = False
            else:
                enable_thinking = False  # default crisp direct answers unless thinking explicitly requested

            prompt = format_qwen4_prompt(messages, tools, enable_thinking)
            ptoks = state.eng.tokenize(prompt)
            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if not stream:
                reasoning_chunks = []
                content_chunks = []
                stats = {}
                for kind, txt, st in state.generate_stream(ptoks, max_tokens, temp, top_p, top_k, enable_thinking, stop):
                    if kind == "reasoning":
                        reasoning_chunks.append(txt)
                    elif kind == "content":
                        content_chunks.append(txt)
                    elif kind == "done":
                        stats = st or {}
                raw_content = "".join(content_chunks)
                cleaned, tool_calls = parse_tool_calls(raw_content) if tools else (raw_content, [])
                msg: dict = {"role": "assistant", "content": cleaned if cleaned or not tool_calls else None}
                if reasoning_chunks:
                    msg["reasoning_content"] = "".join(reasoning_chunks)
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                self._send_json(200, {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
                    "usage": {
                        "prompt_tokens": stats.get("prompt_tokens", len(ptoks)),
                        "completion_tokens": stats.get("completion_tokens", 0),
                        "total_tokens": stats.get("prompt_tokens", len(ptoks)) + stats.get("completion_tokens", 0),
                    },
                    "timings": stats,
                })
                return

            # SSE streaming response (OpenAI compatible for pi!)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            def _send_sse(payload: dict):
                line = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()

            stats = {}
            buf_content = []
            suppress_stream = bool(tools)  # buffer tool_call tags if tools provided, or stream normally until <tool_call>
            in_tc = False
            for kind, txt, st in state.generate_stream(ptoks, max_tokens, temp, top_p, top_k, enable_thinking, stop):
                if kind == "reasoning":
                    _send_sse({
                        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": {"reasoning_content": txt}, "finish_reason": None}],
                    })
                elif kind == "content":
                    buf_content.append(txt)
                    if suppress_stream and ("<tool_call" in txt or in_tc):
                        in_tc = True
                        continue
                    _send_sse({
                        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": {"content": txt}, "finish_reason": None}],
                    })
                elif kind == "done":
                    stats = st or {}

            tool_calls = []
            if tools and in_tc:
                _, tool_calls = parse_tool_calls("".join(buf_content))
                for idx, tc in enumerate(tool_calls):
                    _send_sse({
                        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": {"tool_calls": [{"index": idx, **tc}]}, "finish_reason": None}],
                    })

            _send_sse({
                "id": req_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if tool_calls else "stop"}],
                "usage": {
                    "prompt_tokens": stats.get("prompt_tokens", len(ptoks)),
                    "completion_tokens": stats.get("completion_tokens", 0),
                    "total_tokens": stats.get("prompt_tokens", len(ptoks)) + stats.get("completion_tokens", 0),
                },
            })
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--ctx", type=int, default=98304)
    ap.add_argument("--mtp", type=int, default=1)
    ap.add_argument("--mode", choices=["hybrid", "legacy40"], default="hybrid")
    ap.add_argument("--ane-layers", type=int, default=4)
    ap.add_argument("--moe-cache-mib", type=int, default=0, help="0 = full mlp-in-ram on M6")
    ap.add_argument("--mtp-drafts", type=int, default=5)
    ap.add_argument("--mtp-margin", type=float, default=0.6)
    ap.add_argument("--ane-dir", default="")
    ap.add_argument("--gguf", default=GGUF_PATH)
    ap.add_argument("--ple", default=PLE_PATH)
    ap.add_argument("--mtp-gguf", default=MTP_GGUF_PATH)
    args = ap.parse_args()

    if args.mode == "hybrid":
        ane_dir = Path(args.ane_dir) if args.ane_dir else HYBRID_ANE_DIR
        eng = Qwen4M6HybridEngine(
            ane_dir=ane_dir,
            gguf_path=args.gguf,
            ple_path=args.ple,
            mtp_gguf_path=args.mtp_gguf,
            max_ctx=args.ctx,
            moe_cache_mib=args.moe_cache_mib,
            ane_layers=args.ane_layers,
            use_mtp=bool(args.mtp),
            mtp_max_drafts=args.mtp_drafts,
            mtp_min_margin=args.mtp_margin,
        )
    else:
        ane_dir = Path(args.ane_dir) if args.ane_dir else ANE_DIR
        eng = Qwen4M6ANEEngine(
            ane_dir=ane_dir,
            gguf_path=args.gguf,
            ple_path=args.ple,
            mtp_gguf_path=args.mtp_gguf,
            max_ctx=args.ctx,
            use_mtp=bool(args.mtp),
        )
    state = ANEServerState(eng, use_mtp3=bool(args.mtp))
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(
        f"[ane-qwen4] Listening on http://{args.host}:{args.port} "
        f"(mode={args.mode}, ane={args.ane_layers}L, ctx={args.ctx}, mtp={args.mtp})",
        flush=True,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
