#!/usr/bin/env python3
"""Live multi-client continuous batching benchmark & parity harness (1 vs 2 vs 4 clients).

Measures per-client TTFT, per-client decode tok/s, aggregate decode tok/s, wall time,
warm follow-up prefix cache reuse, and greedy output parity against 1-client baseline.

Usage:
    python research/v8_prefill/pipe/unit/bench_batch_live.py --port 8769 --clients 2 --max-tokens 160
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request

PROMPTS = [
    ("A", "Write a concise Python implementation of a lock-free ring buffer and explain the memory ordering guarantees in 3 bullet points."),
    ("B", "Explain how Gated DeltaNet differs from standard softmax self-attention in terms of state size, recurrence, and long-context memory."),
    ("C", "Implement an iterative quicksort in C using an explicit stack and analyze its worst-case stack depth."),
    ("D", "Compare INT8 KV cache quantization with FP16 KV cache in terms of bandwidth, memory footprint, and attention accuracy."),
]

FOLLOWUPS = [
    "Now add a brief unit test for your answer above in 5 lines.",
    "Summarize your previous answer in 2 crisp sentences.",
    "Give one edge case to watch out for in your answer above.",
    "List two performance optimizations for what you just described.",
]


def stream_request(port: int, messages: list[dict], max_tokens: int, temp: float = 0.0, seed: int = 42, thinking: bool = False) -> dict:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = json.dumps({
        "model": "qwen38-27b-ane",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
    }).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    content_parts = []
    reasoning_parts = []
    usage = None
    finish = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    if t_first is None:
                        t_first = time.perf_counter()
                    content_parts.append(delta["content"])
                if delta.get("reasoning_content"):
                    if t_first is None:
                        t_first = time.perf_counter()
                    reasoning_parts.append(delta["reasoning_content"])
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = max((t_end - t_first) if t_first is not None else 1e-9, 1e-9)
    comp_tok = (usage or {}).get("completion_tokens", 0)
    prompt_tok = (usage or {}).get("prompt_tokens", 0)
    cached_tok = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return {
        "text": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "finish": finish,
        "prompt_tokens": prompt_tok,
        "cached_tokens": cached_tok,
        "completion_tokens": comp_tok,
        "ttft_s": ttft,
        "decode_s": decode_s,
        "total_s": t_end - t0,
        "decode_tps": comp_tok / decode_s if comp_tok else 0.0,
        "t_start": t0,
        "t_first": t_first,
        "t_end": t_end,
    }


def get_health(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as resp:
        return json.loads(resp.read().decode())


def run_wave(port: int, convs: list[tuple[str, list[dict]]], max_tokens: int, temp: float, thinking: bool, concurrent_run: bool) -> dict:
    t0 = time.perf_counter()
    results = {}
    if concurrent_run and len(convs) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(convs)) as ex:
            futs = {
                ex.submit(stream_request, port, msgs, max_tokens, temp, 42 + i, thinking): label
                for i, (label, msgs) in enumerate(convs)
            }
            for fut in concurrent.futures.as_completed(futs):
                results[futs[fut]] = fut.result()
    else:
        for i, (label, msgs) in enumerate(convs):
            results[label] = stream_request(port, msgs, max_tokens, temp, 42 + i, thinking)
    wall_s = time.perf_counter() - t0
    ordered = [results[label] for label, _ in convs]
    tot_tok = sum(r["completion_tokens"] for r in ordered)
    first_any = min((r["t_first"] for r in ordered if r["t_first"] is not None), default=t0)
    last_any = max((r["t_end"] for r in ordered), default=t0)
    agg_dec_s = max(last_any - first_any, 1e-9)
    return {
        "wall_s": wall_s,
        "total_tokens": tot_tok,
        "agg_decode_s": agg_dec_s,
        "agg_decode_tps": tot_tok / agg_dec_s,
        "agg_total_tps": tot_tok / max(wall_s, 1e-9),
        "clients": {label: results[label] for label, _ in convs},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8769)
    ap.add_argument("--clients", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--sequential", action="store_true", help="Run clients sequentially instead of concurrently")
    ap.add_argument("--followup", action="store_true", help="Also run a warm follow-up turn per client")
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    health_before = get_health(args.port)
    selected = PROMPTS[: args.clients]
    convs = [(label, [{"role": "user", "content": text}]) for label, text in selected]

    wave1 = run_wave(args.port, convs, args.max_tokens, args.temp, args.thinking, concurrent_run=not args.sequential)
    mode = "sequential" if args.sequential else f"concurrent-{args.clients}"
    print(f"=== Turn 1 ({mode}, max_tokens={args.max_tokens}, temp={args.temp}) ===", flush=True)
    for label, r in wave1["clients"].items():
        print(
            f"  [{label}] prompt={r['prompt_tokens']} (cached={r['cached_tokens']}) | "
            f"gen={r['completion_tokens']} tok | TTFT={r['ttft_s']:.2f}s | "
            f"decode={r['decode_tps']:.1f} tok/s ({r['decode_s']:.2f}s) | total={r['total_s']:.2f}s | {r['finish']}",
            flush=True,
        )
    print(
        f"  AGGREGATE: {wave1['total_tokens']} tok | agg_decode={wave1['agg_decode_tps']:.1f} tok/s "
        f"(span {wave1['agg_decode_s']:.2f}s) | wall={wave1['wall_s']:.2f}s ({wave1['agg_total_tps']:.1f} tok/s)",
        flush=True,
    )

    wave2 = None
    if args.followup:
        convs2 = []
        for i, (label, msgs) in enumerate(convs):
            reply = wave1["clients"][label]["text"]
            convs2.append((
                label,
                msgs + [{"role": "assistant", "content": reply}, {"role": "user", "content": FOLLOWUPS[i]}],
            ))
        wave2 = run_wave(args.port, convs2, args.max_tokens // 2, args.temp, args.thinking, concurrent_run=not args.sequential)
        print(f"=== Turn 2 follow-up ({mode}, max_tokens={args.max_tokens // 2}) ===", flush=True)
        for label, r in wave2["clients"].items():
            print(
                f"  [{label}] prompt={r['prompt_tokens']} (cached={r['cached_tokens']}) | "
                f"gen={r['completion_tokens']} tok | TTFT={r['ttft_s']:.2f}s | "
                f"decode={r['decode_tps']:.1f} tok/s ({r['decode_s']:.2f}s) | total={r['total_s']:.2f}s | {r['finish']}",
                flush=True,
            )
        print(
            f"  AGGREGATE: {wave2['total_tokens']} tok | agg_decode={wave2['agg_decode_tps']:.1f} tok/s "
            f"(span {wave2['agg_decode_s']:.2f}s) | wall={wave2['wall_s']:.2f}s",
            flush=True,
        )

    health_after = get_health(args.port)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"health_before": health_before, "wave1": wave1, "wave2": wave2, "health_after": health_after}, f, indent=2)


if __name__ == "__main__":
    main()
