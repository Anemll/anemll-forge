#!/usr/bin/env python3
"""Profile Forge C1 + Job B LUT4 GPTQ live server on port 8765:
  Part 1: Short-context decode profile across workload types (code, JSON, math, prose, technical, thinking, sampled).
  Part 2: Context-size scaling sweep (1K, 2K, 4K, 8K, 16K, 32K, 64K, 90K): cold prefill TPS + code/prose/thinking decode TPS.
"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

URL = os.environ.get("FORGE_URL", "http://127.0.0.1:8765")
MODEL = os.environ.get("FORGE_MODEL", "qwen38-27b-ane")
REALISTIC_JSON = Path("/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/bench_tree/realistic_v1.json")
TOKENIZER_DIR = "/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/model"
OUT_JSON = Path(os.environ.get(
    "OUT_JSON",
    "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/review_tp2/window27_c1/c1_profile_sweep.json",
))


def get_health():
    with urllib.request.urlopen(URL + "/health", timeout=30) as r:
        return json.loads(r.read().decode())


def run_chat(messages, max_tokens=320, temp=0.0, think=False, timeout=900.0):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": bool(think)},
    }
    req = urllib.request.Request(
        URL + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    t_last = None
    usage = None
    content_chars = 0
    reasoning_chars = 0
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c or rc:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    content_chars += len(c)
                    reasoning_chars += len(rc)
                    chunks += 1
    t_end = time.perf_counter()
    health = get_health()
    pf = health.get("prefill") or {}
    dc = health.get("decode") or {}
    phase = dc.get("phase_seconds") or {}
    cycles = dc.get("cycles") or 0
    gen_toks = (usage or {}).get("completion_tokens") or dc.get("tokens") or 0
    prompt_toks = (usage or {}).get("prompt_tokens") or ((pf.get("tokens") or 0) + (pf.get("cached_tokens") or 0))
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    stream_decode_s = (t_last - t_first) if (t_first is not None and t_last is not None and t_last > t_first) else (dc.get("seconds") or 0.0)
    stream_tps = ((gen_toks - 1) / stream_decode_s) if (gen_toks > 1 and stream_decode_s > 0) else (dc.get("tokens_per_second") or 0.0)
    return {
        "prompt_tokens": prompt_toks,
        "cached_tokens": pf.get("cached_tokens", 0),
        "prefill_tokens": pf.get("tokens", 0),
        "prefill_s": round(pf.get("seconds", 0.0), 3),
        "prefill_tps": round(pf.get("tokens_per_second", 0.0), 1),
        "ttft_s": round(ttft_s, 3),
        "gen_tokens": gen_toks,
        "decode_s": round(dc.get("seconds", 0.0), 3),
        "decode_tps_server": round(dc.get("tokens_per_second", 0.0), 2),
        "decode_tps_client": round(stream_tps, 2),
        "cycles": cycles,
        "tok_per_verify": round(dc.get("tokens_per_call", 0.0), 2),
        "accept_pct": round(dc.get("draft_accept_percent", 0.0), 1),
        "draft_ms": round(1000.0 * phase.get("draft", 0.0) / cycles, 2) if cycles else 0.0,
        "verify_ms": round(1000.0 * phase.get("verify", 0.0) / cycles, 2) if cycles else 0.0,
        "cycle_ms": round(1000.0 * dc.get("seconds", 0.0) / cycles, 2) if cycles else 0.0,
        "finish_reason": dc.get("finish_reason"),
        "content_chars": content_chars,
        "reasoning_chars": reasoning_chars,
        "temp": temp,
        "think": think,
    }


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    data = json.load(open(REALISTIC_JSON))
    tasks_2k = data["rungs"]["2k"]
    corpus_96k = data["rungs"]["96k"][0]["messages"][0]["content"]
    corpus_ids = tok.encode(corpus_96k, add_special_tokens=False)
    print(f"Loaded corpus_96k: {len(corpus_ids)} tokens", flush=True)

    # User prompts from realistic_v1 + extra workload types
    u_code_he0 = tasks_2k[0]["messages"][1]["content"]
    u_code_mbpp = tasks_2k[2]["messages"][1]["content"]
    u_math_gsm = tasks_2k[3]["messages"][1]["content"]
    u_math_500 = tasks_2k[5]["messages"][1]["content"]
    u_prose_tree = tasks_2k[8]["messages"][1]["content"]
    u_prose_mkt = tasks_2k[7]["messages"][1]["content"]
    u_code_json = (
        "Generate a complete, realistic OpenAPI 3.1 JSON specification for a distributed inference "
        "cluster management service with endpoints for `/v1/nodes`, `/v1/models/load`, and `/v1/metrics/stream`. "
        "Output valid JSON only."
    )
    u_prose_tech = (
        "Explain how speculative decoding with a draft model and tree verification works in an LLM inference engine, "
        "and why memory bandwidth limits standard autoregressive decode on Apple Silicon. Be thorough and well-structured."
    )
    u_think_arch = (
        "Design a tensor-parallel (TP2) KV-cache and prefill scheduling strategy for two Mac Studios connected via "
        "Thunderbolt 4 RDMA running a hybrid 64-layer Gated DeltaNet + Full Attention model. Analyze the main bottlenecks "
        "between 4K and 96K context."
    )
    u_ctx_summary = (
        "Based strictly on the reference code base provided in the system message, summarize the main modules, "
        "architectural components, and key data structures present in the provided files."
    )

    results = {"meta": {"url": URL, "model": MODEL, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, "decode_types": [], "context_sweep": []}

    # Warmup tiny call so Metal/ANE clocks are steady
    _ = run_chat([{"role": "user", "content": "Say OK."}], max_tokens=8, temp=0.0, think=False)

    print("\n=== PART 1: Decode Workload Profile (Short Context) ===", flush=True)
    part1 = [
        ("code_humaneval", "code", "You are a helpful coding assistant. [p1-he0]", u_code_he0, 320, 0.0, False),
        ("code_mbpp", "code", "You are a helpful coding assistant. [p1-mbpp]", u_code_mbpp, 320, 0.0, False),
        ("code_json_schema", "structured_json", "You are a helpful API architect. [p1-json]", u_code_json, 320, 0.0, False),
        ("math_gsm8k", "math", "You are a helpful math tutor. [p1-gsm]", u_math_gsm, 320, 0.0, False),
        ("math_500", "math", "You are a helpful mathematician. [p1-m500]", u_math_500, 320, 0.0, False),
        ("prose_creative", "prose", "You are a creative writer. [p1-tree]", u_prose_tree, 320, 0.0, False),
        ("prose_descriptive", "prose", "You are a creative writer. [p1-mkt]", u_prose_mkt, 320, 0.0, False),
        ("prose_technical", "technical_prose", "You are a systems engineer. [p1-tech]", u_prose_tech, 320, 0.0, False),
        ("prose_sampled_t07", "prose_sampled", "You are a creative writer. [p1-tree-s07]", u_prose_tree, 320, 0.7, False),
        ("think_math500", "thinking_math", "You are a helpful mathematician. [p1-thk-m500]", u_math_500, 512, 0.0, True),
        ("think_code_he0", "thinking_code", "You are a helpful coding assistant. [p1-thk-he0]", u_code_he0, 512, 0.0, True),
        ("think_arch_t10", "thinking_sampled", "You are a systems architect. [p1-thk-arch]", u_think_arch, 512, 1.0, True),
    ]
    for name, cat, sys_p, usr_p, mtok, temp, think in part1:
        r = run_chat([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], max_tokens=mtok, temp=temp, think=think)
        r["name"] = name
        r["category"] = cat
        results["decode_types"].append(r)
        print(
            f"  {name:20s} | p={r['prompt_tokens']:4d} gen={r['gen_tokens']:3d} | "
            f"dec={r['decode_tps_client']:5.1f} (srv {r['decode_tps_server']:5.1f}) tok/s | "
            f"t/v={r['tok_per_verify']:4.2f} acc={r['accept_pct']:4.1f}% | "
            f"cyc={r['cycle_ms']:5.1f}ms (d={r['draft_ms']:4.1f} v={r['verify_ms']:5.1f}) | "
            f"rc={r['reasoning_chars']} cc={r['content_chars']}",
            flush=True,
        )

    print("\n=== PART 2: Context-Size Scaling Sweep (Cold Prefill + Multi-Type Decode) ===", flush=True)
    # Ascending context sizes so KV snapshot memory stays lean
    rungs = [
        ("1k", 1024, False),
        ("2k", 2048, False),
        ("4k", 4096, False),
        ("8k", 8192, True),
        ("16k", 16384, False),
        ("32k", 32768, True),
        ("64k", 65536, True),
        ("90k", 90000, False),
    ]
    for label, target_toks, do_think in rungs:
        # Leave room for chat template + user prompt (~300 tok)
        sys_budget = max(256, target_toks - 300)
        header = f"[PROFILE_RUNG={label} TARGET={target_toks} TS={int(time.time())}]\n"
        hdr_ids = tok.encode(header, add_special_tokens=False)
        slice_ids = corpus_ids[: max(64, sys_budget - len(hdr_ids))]
        sys_text = header + tok.decode(slice_ids, skip_special_tokens=True)

        # 1) Cold prefill + Code decode
        r_code = run_chat(
            [{"role": "system", "content": sys_text}, {"role": "user", "content": u_code_he0}],
            max_tokens=320, temp=0.0, think=False,
        )
        r_code["rung"] = label
        r_code["target_tokens"] = target_toks
        r_code["workload"] = "code"
        r_code["cold_prefill"] = True
        results["context_sweep"].append(r_code)
        print(
            f"  [{label:3s}] COLD PF={r_code['prefill_tokens']:5d} tok in {r_code['prefill_s']:5.2f}s "
            f"({r_code['prefill_tps']:6.1f} tok/s, ttft={r_code['ttft_s']:5.2f}s, cached={r_code['cached_tokens']}) | "
            f"CODE dec={r_code['decode_tps_client']:5.1f} tok/s (t/v={r_code['tok_per_verify']:4.2f}, "
            f"v={r_code['verify_ms']:5.1f}ms, d={r_code['draft_ms']:4.1f}ms)",
            flush=True,
        )

        # 2) Reuse cached system context -> Prose decode
        r_prose = run_chat(
            [{"role": "system", "content": sys_text}, {"role": "user", "content": u_prose_tree}],
            max_tokens=320, temp=0.0, think=False,
        )
        r_prose["rung"] = label
        r_prose["target_tokens"] = target_toks
        r_prose["workload"] = "prose"
        r_prose["cold_prefill"] = False
        results["context_sweep"].append(r_prose)
        print(
            f"  [{label:3s}] cached={r_prose['cached_tokens']:5d} pf={r_prose['prefill_tokens']:4d} | "
            f"PROSE dec={r_prose['decode_tps_client']:5.1f} tok/s (t/v={r_prose['tok_per_verify']:4.2f}, "
            f"v={r_prose['verify_ms']:5.1f}ms, d={r_prose['draft_ms']:4.1f}ms)",
            flush=True,
        )

        # 3) Optional Thinking decode at 8K, 32K, 64K
        if do_think:
            r_thk = run_chat(
                [{"role": "system", "content": sys_text}, {"role": "user", "content": u_math_500}],
                max_tokens=384, temp=0.0, think=True,
            )
            r_thk["rung"] = label
            r_thk["target_tokens"] = target_toks
            r_thk["workload"] = "thinking_math"
            r_thk["cold_prefill"] = False
            results["context_sweep"].append(r_thk)
            print(
                f"  [{label:3s}] cached={r_thk['cached_tokens']:5d} pf={r_thk['prefill_tokens']:4d} | "
                f"THINK dec={r_thk['decode_tps_client']:5.1f} tok/s (t/v={r_thk['tok_per_verify']:4.2f}, "
                f"v={r_thk['verify_ms']:5.1f}ms, d={r_thk['draft_ms']:4.1f}ms, rc={r_thk['reasoning_chars']})",
                flush=True,
            )

        # 4) Codebase summary over 32K context
        if label == "32k":
            r_sum = run_chat(
                [{"role": "system", "content": sys_text}, {"role": "user", "content": u_ctx_summary}],
                max_tokens=320, temp=0.0, think=False,
            )
            r_sum["rung"] = label
            r_sum["target_tokens"] = target_toks
            r_sum["workload"] = "ctx_summary"
            r_sum["cold_prefill"] = False
            results["context_sweep"].append(r_sum)
            print(
                f"  [{label:3s}] cached={r_sum['cached_tokens']:5d} pf={r_sum['prefill_tokens']:4d} | "
                f"SUMRY dec={r_sum['decode_tps_client']:5.1f} tok/s (t/v={r_sum['tok_per_verify']:4.2f}, "
                f"v={r_sum['verify_ms']:5.1f}ms, d={r_sum['draft_ms']:4.1f}ms)",
                flush=True,
            )

        # Save incremental progress after each rung
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, indent=2))

    results["meta"]["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full profile to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
