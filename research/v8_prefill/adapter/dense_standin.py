"""Dense BF16 stand-in of a forge export (24 Nov 2026): the checkpoint whose weights equal what the forge Core AI build
computes with, so a GPU (vLLM) can generate the deployed model's text, e.g. agent traces for drafter distillation.

Every matrix the export carries is replaced exactly as scripts/qwen38_kl.py apply_export does it: dequantized (LUT /
vector LUT / INT8, per-channel scales), the online rotation folded back (MLP: seed_in for gate / up, seed_mid for
down; mixers: seed_in for the readers, seed_out for o_proj / out_proj), plus the export's fp16 low-rank factors
lr_a @ lr_b (the release's corrections and, in an adapter export from adapter_export.py, the adapter). The LUT4 head
replaces lm_head. Everything else (embeddings, norms, DeltaNet A_log / dt_bias / conv1d / in_proj_a / in_proj_b, the
MTP layer, the vision tower) is copied from the BF16 checkpoint. Not modelled: the ANE's fp16 arithmetic and the
INT8 / FP8 attention and KV cache (runtime numerics, not weights).

The rotation is applied blockwise (1024-channel signed Hadamard blocks), on CUDA when available.
    MODEL=<BF16 dir> EXPORT_DIR=<export> OUT=<new dir> [LAYERS=lo-hi] [CHECK=1] python dense_standin.py"""
import json, os, re, shutil, sys, time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from scipy.linalg import hadamard

MODEL, EXPORT, OUT = Path(os.environ["MODEL"]), Path(os.environ["EXPORT_DIR"]), Path(os.environ["OUT"])
LAYERS = tuple(int(x) for x in os.environ["LAYERS"].split("-")) if os.environ.get("LAYERS") else None
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BLOCK = 1024
H = torch.from_numpy(hadamard(BLOCK) / np.sqrt(BLOCK)).float().to(DEV)
torch.set_grad_enabled(False)


def rot_t(w, seed):
    """w @ M^T with M = qwen38_kl.rotation(n, seed) (block-diagonal: rows of each 1024 block scaled by a sign, times
    the normalized Hadamard), without building M: per block (w_b @ H^T) * s_b, H symmetric."""
    n = w.shape[1]
    s = torch.from_numpy(np.random.default_rng(seed).choice([-1.0, 1.0], n)).float().to(w.device)
    return ((w.view(w.shape[0], n // BLOCK, BLOCK) @ H) * s.view(n // BLOCK, BLOCK)).view(w.shape)


def dequant(t, key):
    """= qwen38_kl.dequant (export tensors of one matrix -> float32, stored basis)."""
    if f"{key}.weight" in t:
        return t[f"{key}.weight"].float()
    if f"{key}.int8" in t:
        return t[f"{key}.int8"].float() * t[f"{key}.scale"].float()[:, None]
    lut, idx = t[f"{key}.lut"].float(), t[f"{key}.idx"].long()
    cd = lut.shape[1]
    w = lut[idx].permute(0, 2, 1).reshape(idx.shape[0] * cd, idx.shape[1])
    return w * t[f"{key}.scale"].float()[:, None] if f"{key}.scale" in t else w


def dense(t, key, seed):
    w = dequant(t, key).to(DEV)
    if seed is not None:
        w = rot_t(w, seed)
    if f"{key}.lr_a" in t:
        w = w + t[f"{key}.lr_a"].float().to(DEV) @ t[f"{key}.lr_b"].float().to(DEV)
    return w


def plan():
    """HF tensor name -> (export file, export key, rotation seed or None)."""
    p = {}
    for f in sorted(EXPORT.glob("*.safetensors")):
        with safe_open(f, framework="pt") as h:
            meta, keys = h.metadata() or {}, {k.rsplit(".", 1)[0] for k in h.keys()}
        if f.name == "lm_head.safetensors":
            p["lm_head.weight"] = (f, "lm_head", None)
            continue
        m = re.match(r"layer_(\d+)(_mixer)?\.safetensors$", f.name)
        if not m:
            continue
        i, mixer = int(m.group(1)), bool(m.group(2))
        if LAYERS and not LAYERS[0] <= i <= LAYERS[1]:
            continue
        online = meta.get("basis") == "online"
        pre = f"model.language_model.layers.{i}."
        if not mixer:
            for mm in ("gate", "up", "down"):
                if mm in keys:
                    seed = (int(meta["seed_mid"]) if mm == "down" else int(meta["seed_in"])) if online else None
                    p[f"{pre}mlp.{mm}_proj.weight"] = (f, mm, seed)
        else:
            for k in keys:
                writer = k.endswith(("out_proj", "o_proj"))
                seed = None
                if online and (not writer or "seed_out" in meta):
                    seed = int(meta["seed_out" if writer else "seed_in"])
                p[f"{pre}{k}.weight"] = (f, k, seed)
    return p


def main():
    idx = json.loads((MODEL / "model.safetensors.index.json").read_text())
    wmap, P = idx["weight_map"], plan()
    missing = [n for n in P if n not in wmap]
    assert not missing, f"export names not in the checkpoint: {missing[:5]}"
    OUT.mkdir(parents=True, exist_ok=True)
    for f in MODEL.iterdir():   # config, tokenizer, chat template, generation config, index
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy(f, OUT / f.name)
    cache, t0, n, rows = {}, time.time(), 0, []
    for shard in sorted(set(wmap.values())):
        names = [k for k, v in wmap.items() if v == shard]
        if LAYERS and not any(k in P for k in names):
            continue
        out = {}
        with safe_open(MODEL / shard, framework="pt") as h:
            for k in names:
                w0 = h.get_tensor(k)
                if k in P:
                    f, key, seed = P[k]
                    if f not in cache:
                        cache.clear(); cache[f] = load_file(f)
                    w = dense(cache[f], key, seed)
                    assert tuple(w.shape) == tuple(w0.shape), (k, w.shape, w0.shape)
                    rel = float((w - w0.float().to(DEV)).norm() / w0.float().norm())
                    rows.append({"name": k, "rel_to_bf16": rel, "lowrank": f"{key}.lr_a" in cache[f],
                                 "rank": int(cache[f][f"{key}.lr_a"].shape[1]) if f"{key}.lr_a" in cache[f] else 0})
                    out[k] = w.to(torch.bfloat16).cpu().contiguous()
                    n += 1
                else:
                    out[k] = w0.contiguous()
        save_file(out, str(OUT / shard), metadata={"format": "pt"})
        print(f"{shard}: {len(names)} tensors, replaced so far {n} ({time.time() - t0:.0f}s)", flush=True)
    (OUT / "dense_standin.json").write_text(json.dumps({"model": str(MODEL), "export": str(EXPORT), "replaced": n,
                                                        "planned": len(P), "rows": rows}, indent=1))
    print(f"done: {n} of {len(P)} planned matrices replaced -> {OUT} ({time.time() - t0:.0f}s)")
    if not LAYERS:
        assert n == len(P), "not every planned matrix was replaced"


if __name__ == "__main__":
    main()
