"""Capture exact greedy token IDs from live served v8_dec8ts_sa (http://127.0.0.1:8765)
on smoke_2k_v1.json prompts (mbpp-t0, gsm8k-t0, humaneval-t0 idx 0 & 1) for the 64-layer
token-level parity gate (zero server disruption: plain HTTP /v1/chat/completions requests).

Also provides --compare mode to decode & diff TP2's generated token IDs vs served v8_dec8ts_sa.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

TOK_DIR = "/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/model"
SMOKE_JSON = "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/bench_tree/smoke_2k_v1.json"


def query_served(url: str, messages: list[dict], max_tokens: int) -> str:
    body = {
        "model": "qwen3.8-27b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    return d["choices"][0]["message"]["content"]


def prepare(out_dir: Path, url: str, max_tokens: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TOK_DIR, trust_remote_code=True)
    data = json.loads(Path(SMOKE_JSON).read_text())["rungs"]["2k"]
    # Pick 4 diverse tasks from smoke_2k_v1: 0 (humaneval-0), 1 (humaneval-1), 2 (mbpp-0), 3 (gsm8k-0)
    picks = [(0, "c0_humaneval0"), (1, "c1_humaneval1"), (2, "c2_mbpp0"), (3, "c3_gsm8k0")]
    meta = []
    for idx, cname in picks:
        task = data[idx]
        prompt_str = tok.apply_chat_template(
            task["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        pids = tok.encode(prompt_str, add_special_tokens=False)
        print(f"[{cname}] querying {url} (prompt={len(pids)} tok, max_tokens={max_tokens})...", flush=True)
        reply = query_served(url, task["messages"], max_tokens)
        gids = tok.encode(reply, add_special_tokens=False)
        np.asarray(pids, np.int32).tofile(out_dir / f"{cname}_prompt.i32")
        np.asarray(gids, np.int32).tofile(out_dir / f"{cname}_refgen.i32")
        (out_dir / f"{cname}_ref.txt").write_text(reply)
        sha = hashlib.sha256(reply.encode()).hexdigest()[:16]
        print(f"  -> got {len(gids)} tok (sha={sha}): {reply[:80].replace(chr(10), ' ')}...", flush=True)
        meta.append({"name": cname, "set": task["set"], "prompt_len": len(pids), "gen_len": len(gids), "ref_sha": sha})
    (out_dir / "cases.json").write_text(json.dumps(meta, indent=2))


def compare(out_dir: Path):
    tok = AutoTokenizer.from_pretrained(TOK_DIR, trust_remote_code=True)
    meta = json.loads((out_dir / "cases.json").read_text())
    for m in meta:
        c = m["name"]
        ref_ids = np.fromfile(out_dir / f"{c}_refgen.i32", np.int32)
        tp2_p = out_dir / f"{c}_tp2gen.i32"
        tf_p = out_dir / f"{c}_tp2tf.i32"
        if not tf_p.exists():
            continue
        tf_ids = np.fromfile(tf_p, np.int32)
        n = min(len(ref_ids), len(tf_ids))
        tf_match = int(np.sum(tf_ids[:n] == ref_ids[:n]))
        print(f"\n[{c}] n={n}: TF_greedy_match={tf_match}/{n} ({100*tf_match/n:.1f}%)")
        diffs = np.where(tf_ids[:n] != ref_ids[:n])[0]
        if len(diffs) > 0:
            for d in diffs[:5]:
                print(f"  diff@{d}: REF={tok.decode([int(ref_ids[d])])!r} ({ref_ids[d]}) vs TP2={tok.decode([int(tf_ids[d])])!r} ({tf_ids[d]})")
        if tp2_p.exists():
            tp2_ids = np.fromfile(tp2_p, np.int32)
            ar_prefix = 0
            while ar_prefix < n and tp2_ids[ar_prefix] == ref_ids[ar_prefix]:
                ar_prefix += 1
            print(f"  AR_prefix={ar_prefix}/{n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    if a.compare:
        compare(Path(a.out))
    else:
        prepare(Path(a.out), a.url, a.max_tokens)


if __name__ == "__main__":
    main()
