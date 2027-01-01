#!/usr/bin/env python3
"""Zero-copy HWX mixer table builder for SkyCUA-27B V8 Hybrid (ANE FFN + Metal GPU Mixers).

Maps every GDN (`qkv`, `z`, `out`) and Full-Attention (`q`, `o`) LUT weight matrix directly
into the compiled ANE `model.hwx` `__KERN_*` segments (covering multi-segment `__KERN_0..N`),
writing only tiny `.tab` offset tables + small unquantized tensors + FP16 `lr_a`/`lr_b` adapters.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import mmap
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time

import numpy as np

V8_DIR = Path(__file__).resolve().parent
COREAI_DIR = V8_DIR.parent
FORGE_ROOT = COREAI_DIR.parent
SCRIPTS_DIR = FORGE_ROOT / "scripts"
BPY = "/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python"


def kern_span(p: str) -> tuple[int, int]:
    """Return contiguous (file_off, total_size) spanning all __KERN_* segments in model.hwx."""
    with open(p, "rb") as f:
        b = f.read(65536)
    ncmds, off = struct.unpack_from("<I", b, 16)[0], 32
    lo, hi = None, 0
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<2I", b, off)
        if cmd == 0x19 and b[off + 8 : off + 24].rstrip(b"\0").decode(errors="ignore").startswith("__KERN"):
            fo, fs = struct.unpack_from("<2Q", b, off + 40)
            lo = fo if lo is None else min(lo, fo)
            hi = max(hi, fo + fs)
        off += size
    assert lo is not None and hi > lo, f"No __KERN segment in {p}"
    return lo, hi - lo


def unpack_bits(buf: bytes, bits: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(buf, np.uint8), bitorder="little").reshape(-1, bits) @ (1 << np.arange(bits))


def locate_table(mm: mmap.mmap, fo: int, fs: int, lut: np.ndarray, idx: np.ndarray, sc: np.ndarray):
    """Identify HWX subgroup offsets (pal_off, sg_off, row0) for a palettized matrix."""
    R, cin = idx.shape
    cd, bits = lut.shape[1], int(np.log2(lut.shape[0]))
    pat = np.ascontiguousarray(lut, np.float16).tobytes()
    hits, pos, end = [], fo, fo + fs
    while True:
        h = mm.find(pat, pos, end)
        if h < 0:
            break
        hits.append(h - fo)
        pos = h + 1
    look = {bytes(idx[r]): r for r in range(R)}

    def first_row(h, palb, G):
        o = h + palb + 2 * G * cd
        nbytes = G * cin * bits // 8
        if o + nbytes > fs:
            return None
        rows = unpack_bits(mm[fo + o : fo + o + nbytes], bits).reshape(cin, G).T.astype(np.uint8)
        r = [look.get(bytes(x)) for x in rows]
        return r[0] if r[0] is not None and r == list(range(r[0], r[0] + G)) else None

    found = None
    for h0 in hits:
        for palb in sorted({lut.nbytes, -(-lut.nbytes // 64) * 64}):
            for G in (32, 16, 8):
                if first_row(h0, palb, G) is not None:
                    found = (palb, G, 2 * G * cd + G * cin * bits // 8)
                    break
            if found:
                break
        if found:
            break
    if not found:
        raise ValueError(f"HWX layout not recognized (lut={lut.shape}, idx={idx.shape}, hits={len(hits)})")

    palb, G, sgb = found
    seen, keep = set(), []
    for h in hits:
        r = first_row(h, palb, G)
        if r is not None and r not in seen:
            seen.add(r)
            keep.append(h)
    hits = keep
    nblk = len(hits)
    if nblk == 0 or R % (nblk * G) != 0:
        raise ValueError(f"Invalid block count {nblk} for R={R}, G={G}")

    nsg = R // nblk // G
    tab, ratios = [], []
    for h in hits:
        for s_ in range(nsg):
            so = h + palb + s_ * sgb
            rows = unpack_bits(mm[fo + so + 2 * G * cd : fo + so + sgb], bits).reshape(cin, G).T.astype(np.uint8)
            r0, rl = look.get(bytes(rows[0])), look.get(bytes(rows[-1]))
            if r0 is None or rl != r0 + G - 1:
                raise ValueError(f"subgroup at {so:#x}: rows {r0}..{rl}")
            tab.append((h, so, r0))
            if len(ratios) < 24:
                st = np.frombuffer(mm[fo + so : fo + so + 2 * G * cd], np.float16).astype(np.float64)
                ratios.append(st / sc[cd * r0 : cd * r0 + G * cd].astype(np.float64))
    if sorted(t[2] for t in tab) != list(range(0, R, G)):
        raise ValueError("subgroups do not cover every row once")
    ratios = np.concatenate(ratios)
    if np.abs(ratios / ratios.mean() - 1).max() > 1e-3:
        raise ValueError(f"non-uniform scale fold {ratios.min()}..{ratios.max()}")
    return np.asarray(tab, np.uint32), G, float(ratios.mean()), cd


SMALL_KEYS = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "linear_attn.in_proj_b.weight",
    "linear_attn.in_proj_a.weight",
    "linear_attn.conv1d.weight",
    "linear_attn.A_log",
    "linear_attn.dt_bias",
    "linear_attn.norm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
)


def load_mixer_layer(ck, export_dir: Path, i: int, M) -> dict:
    """Fast loader: reads ONLY small 1D/dense checkpoint tensors + layer_XX_mixer.safetensors (skips 54 GB BF16 + MLP)."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    pre = f"model.language_model.layers.{i}."
    arrs = {}
    for k in SMALL_KEYS:
        full = pre + k
        if full in ck.wmap:
            arrs[f"{i}/{k}"] = ck.get(full).float().numpy()

    mixer = export_dir / f"layer_{i:02d}_mixer.safetensors"
    with safe_open(mixer, framework="pt") as f:
        mmeta = f.metadata() or {}
    tm = load_file(mixer)
    mon = mmeta.get("basis") == "online"
    m_in = int(mmeta["seed_in"]) if mon and "seed_in" in mmeta else None
    m_out = int(mmeta["seed_out"]) if mon and "seed_out" in mmeta else None
    if mon:
        arrs[f"{i}/mix.rotation"] = np.array([-1 if m_in is None else m_in, -1 if m_out is None else m_out], np.int64)

    for name in M.MIXERS:
        rot_seed = m_in if name in M.MIX_READERS else m_out if name in M.MIX_WRITERS else None
        v = M.as_quant(tm, name, rot_seed)
        if v is None:
            continue
        k = f"{name}.weight"
        lr = None
        if isinstance(v[0], str) and v[0] == "int8":
            arrs[f"{i}/{k}/int8"], arrs[f"{i}/{k}/scale"] = v[1], np.asarray(v[2], np.float16)
            lr = v[3] if len(v) > 3 else None
        elif isinstance(v[0], str) and v[0] == "dense":
            arrs[f"{i}/{k}/dense"] = np.asarray(v[1], np.float16)
        else:
            lut, idx, s = v[:3]
            arrs[f"{i}/{k}/lut"], arrs[f"{i}/{k}/idx"] = np.asarray(lut, np.float16), np.asarray(idx, np.uint8)
            if s is not None:
                arrs[f"{i}/{k}/scale"] = np.asarray(s, np.float16).reshape(-1)
            lr = v[4] if len(v) > 4 else None
        if lr is not None:
            arrs[f"{i}/{k}/lr_a"], arrs[f"{i}/{k}/lr_b"] = np.asarray(lr[0], np.float16), np.asarray(lr[1], np.float16)
    return arrs


def prep_chunk_worker(args_tuple):
    build_str, ch, out_str, model_str, export_str = args_tuple
    os.environ["MODEL"] = model_str
    os.environ["EXPORT_DIR"] = export_str
    sys.path[:0] = [str(COREAI_DIR), str(SCRIPTS_DIR)]
    import qwen38_ane_model as M

    build, out, export_dir = Path(build_str), Path(out_str), Path(export_str)
    cfg = M.cfg()
    ck = M.Checkpoint()

    mp = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "m6_hwx_inspect.py"), "map", str(build / ch["file"])],
        capture_output=True, text=True,
    ).stdout
    paths = [p for p in re.findall(r"(/Library/Caches/com\.apple\.aned/\S+/model\.hwx)", mp) if os.path.exists(p)]
    assert paths, f"No live compiled model.hwx found for {ch['file']}:\n{mp}"
    p = paths[0]
    fo, fs = kern_span(p)
    f_hwx = open(p, "rb")
    mm = mmap.mmap(f_hwx.fileno(), 0, access=mmap.ACCESS_READ)

    w32 = lambda name, a: (np.ascontiguousarray(a, np.float32).tofile(out / name), name)[1]
    w16 = lambda name, a: (np.ascontiguousarray(a, np.float16).tofile(out / name), name)[1]

    layers_out = []
    l0, l1 = ch["layers"]
    try:
      for i in range(l0, l1 + 1):
        W = load_mixer_layer(ck, export_dir, i, M)
        kind = "gdn" if cfg["layer_types"][i] == "linear_attention" else "attn"
        L = {
            "i": i,
            "kind": kind,
            "ln1": w32(f"{i}_ln1.f32", 1 + W[f"{i}/input_layernorm.weight"]),
            "ln2": w32(f"{i}_ln2.f32", 1 + W[f"{i}/post_attention_layernorm.weight"]),
            "rot": {},
            "mats": {},
            "dense": {},
        }
        m_in, m_out = [int(v) for v in W.get(f"{i}/mix.rotation", [-1, -1])]
        for key, seed, n in (("mix_in", m_in, 5120), ("mix_out", m_out, 6144)):
            if seed >= 0:
                L["rot"][key] = w32(f"{i}_rot_{key}.f32", np.random.default_rng(seed).choice([-1.0, 1.0], n))

        mats = (
            {"qkv": "linear_attn.in_proj_qkv", "z": "linear_attn.in_proj_z", "out": "linear_attn.out_proj"}
            if kind == "gdn"
            else {"q": "self_attn.q_proj", "o": "self_attn.o_proj"}
        )
        for name, key in mats.items():
            kp = f"{i}/{key}.weight"
            lut, idx, sc = W[kp + "/lut"], W[kp + "/idx"], W[kp + "/scale"]
            tab, G, fold, cd = locate_table(mm, fo, fs, lut, idx, sc)
            tab.tofile(out / f"{i}_{name}.tab")
            m = {
                "hwx": 0,  # remapped in parent
                "tab": f"{i}_{name}.tab",
                "bits": int(np.log2(lut.shape[0])),
                "G": G,
                "cin": int(idx.shape[1]),
                "cout": int(idx.shape[0] * cd),
                "cd": cd,
                "fmul": 1.0 / fold,
                "lr_a": w16(f"{i}_{name}.lra", W[kp + "/lr_a"]) if kp + "/lr_a" in W else None,
                "lr_b": w16(f"{i}_{name}.lrb", W[kp + "/lr_b"]) if kp + "/lr_b" in W else None,
            }
            L["mats"][name] = m

        if kind == "gdn":
            kp = f"{i}/linear_attn."
            ab = np.zeros((128, 5120), np.float32)
            ab[:48], ab[64:112] = W[kp + "in_proj_b.weight"], W[kp + "in_proj_a.weight"]
            L["dense"]["ab"] = {"w": w16(f"{i}_ab.f16", ab), "cout": 128, "cin": 5120, "lr_a": None, "lr_b": None}
            L["conv_w"] = w32(f"{i}_convw.f32", W[kp + "conv1d.weight"][:, 0].T)
            L["neg_a"] = w32(f"{i}_nega.f32", -np.exp(W[kp + "A_log"]))
            L["dt"] = w32(f"{i}_dt.f32", W[kp + "dt_bias"])
            L["normw"] = w32(f"{i}_normw.f32", W[kp + "norm.weight"])
        else:
            kp = f"{i}/self_attn."
            for n in ("k", "v"):
                q = kp + f"{n}_proj.weight"
                wd = W[q + "/int8"].astype(np.float32) * W[q + "/scale"].astype(np.float32)[:, None]
                L["dense"][n] = {
                    "w": w16(f"{i}_{n}.f16", wd),
                    "cout": 1024,
                    "cin": 5120,
                    "lr_a": w16(f"{i}_{n}.lra", W[q + "/lr_a"]) if q + "/lr_a" in W else None,
                    "lr_b": w16(f"{i}_{n}.lrb", W[q + "/lr_b"]) if q + "/lr_b" in W else None,
                }
            L["qn"] = w32(f"{i}_qn.f32", 1 + W[kp + "q_norm.weight"])
            L["kn"] = w32(f"{i}_kn.f32", 1 + W[kp + "k_norm.weight"])
        layers_out.append(L)
    finally:
      mm.close()
      f_hwx.close()

    return {"path": p, "off": fo, "size": fs}, layers_out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/coreai/release_vq3pA_skycua_v8"))
    ap.add_argument("--out", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/coreai/release_vq3pA_skycua_v8_gpu"))
    ap.add_argument("--export-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/export/release_vq3pA_skycua"))
    ap.add_argument("--model-dir", type=Path, default=Path("/Volumes/SSD4TB/Qwen3.8-27B"))
    ap.add_argument("--lmax", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    os.environ["MODEL"] = str(args.model_dir)
    os.environ["EXPORT_DIR"] = str(args.export_dir)
    sys.path[:0] = [str(COREAI_DIR), str(SCRIPTS_DIR)]
    import qwen38_ane_model as M

    args.out.mkdir(parents=True, exist_ok=True)
    man = json.loads((args.build / "manifest.json").read_text())
    chunks = sorted(man["chunks"], key=lambda c: c["layers"][0])
    cfg = M.cfg()
    rot = int(cfg["head_dim"] * cfg["rope_parameters"]["partial_rotary_factor"])
    rope_inv = (1.0 / cfg["rope_parameters"]["rope_theta"] ** (np.arange(0, rot, 2) / rot)).astype(np.float32).tolist()

    t0 = time.time()
    print(f"Mapping zero-copy HWX mixer tables for {len(chunks)} chunks ({args.workers} workers)...", flush=True)
    jobs = [(str(args.build), ch, str(args.out), str(args.model_dir), str(args.export_dir)) for ch in chunks]
    hwx_list, all_layers = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, (hwx_entry, layers_out) in enumerate(pool.map(prep_chunk_worker, jobs)):
            hi = len(hwx_list)
            hwx_list.append(hwx_entry)
            for L in layers_out:
                for m in L["mats"].values():
                    m["hwx"] = hi
                all_layers.append(L)
            print(f"  [{idx+1}/{len(chunks)}] mapped {chunks[idx]['file']} -> {Path(hwx_entry['path']).parent.name[:10]} ({hwx_entry['size']/1e6:.0f} MB span)", flush=True)

    res = {
        "dir": str(args.out.resolve()),
        "Lmax": args.lmax,
        "eps": cfg["rms_norm_eps"],
        "rope_inv": rope_inv,
        "hwx": hwx_list,
        "layers": all_layers,
    }
    out_man = args.out / "manifest.json"
    out_man.write_text(json.dumps(res, indent=1) + "\n")
    mb = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file()) / 1e6
    print(f"DONE: {out_man} ({len(all_layers)} layers, {mb:.1f} MB tables/adapters, 0 MB duplicated LUT weights) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
