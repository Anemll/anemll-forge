"""Bonsai-2 / Bonsai-2.5 (Prism ML's Ternary-Bonsai-2/2.5-27B, Qwen3.8-27B whose linears live in a block-Hadamard basis)
for the Core AI / V8 builder. Run with the build environment's Python (check imports the builder).

    python scripts/bonsai_coreai_prep.py model  --pack <MLX pack> --base <Qwen3.8 model dir> [--norms <norms.safetensors>] --out <model dir>
    python scripts/bonsai_coreai_prep.py export --pack <MLX pack> --src <vq export or 1c_gptq_db> [--manifest <manifest.json>] [--overlay <QAT dir>] --out <export dir>
    MODEL=<model dir> EXPORT_DIR=<export dir> python scripts/bonsai_coreai_prep.py check --pack <MLX pack> --src <vq export or 1c_gptq_db> [--manifest <manifest.json>] [--overlay ...]

model: the small checkpoint the builder and the runtime read as MODEL: config, tokenizer and chat template (the base
  model's; Bonsai's tokenizer and template are byte-identical, its text config differs only in mtp_num_hidden_layers, 0:
  no MTP head, which the ANE build never uses), Bonsai's small tensors in the HF layout (norms as zero-centred weights,
  conv1d (C, 1, K)), optional QAT norm overlay (--norms selected_overlay/norms.safetensors, HF parameter names already
  zero-centred for shifted norms), dflash.mask_token_embedding (row 248070 in original basis), behind a
  model.safetensors.index.json, and Bonsai's FP16 embedding table (embed_tokens_fp16.npy, original basis) for host lookup.
export: a bonsai_vq.py `vector 2x16 + pcs` export (layer_XX.safetensors + lm_head.safetensors: {pn}.lut (16, 2),
  {pn}.idx4 (Cout/2, Cin/2) two 4-bit pair indices per byte, low nibble = even input column, {pn}.scale (Cout,)) or a
  bonsai_vq4x64.py `vector 4x64 + pcs` export ({pn}.lut (64, 4), {pn}.idx (Cout/4, Cin) one 6-bit code per byte), OR a
  mixed dual-format GPTQ DB (--src 1c_gptq_db --manifest manifest_B_5.14GiB.json picking 2x16 or 4x64 per matrix),
  optionally with a QAT overlay ({pn}.lut / {pn}.scale replace the export's; indices stay; trained low-rank factors
  {pn}.lr_a (Cout, r) / {pn}.lr_b (r, Cin), original basis, pass through as {key}.lr_a / {key}.lr_b), in the layout of
  qwen38_ane_model.layer_quant: layer_NN.safetensors (MLP gate / up / down), layer_NN_mixer.safetensors and
  lm_head.safetensors, indices unpacked to uint8 (Cout/cd, Cin).
check: the converted export against the source (indices, tables, scales bit-exact) and the builder's modules against the
  folded dense weight in float32: one reader, writer, gate and down per checked layer, and the LM head.
Rotation: Prism stores each quantized linear as W' = W D H (H the normalized Sylvester Hadamard per 1024 block, D one
  explicit sign vector per input width, 5120 / 6144 / 17408, the same in every layer). The export marks its files
  basis=online with sign ids 905120 / 906144 / 917408 (Prism's nominal seeds; the signs are not their default_rng draw)
  and writes Prism's signs to rotation_signs.safetensors, which qwen38_ane_model.rotation_signs reads: the builder
  rotates every quantized reader's input online, x -> (x D) H, the LM head's included."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

PRE = "language_model.model."
HEAD = "language_model.lm_head"
SIGN_IDS = {5120: 905120, 6144: 906144, 17408: 917408}
NORMS_SHIFTED = ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight",
                 "self_attn.k_norm.weight")
MLP = {"mlp.gate_proj": "gate", "mlp.up_proj": "up", "mlp.down_proj": "down"}
READERS = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
WRITERS = ("linear_attn.out_proj", "self_attn.o_proj")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
                   "vocab.json", "merges.txt")
DFLASH_MASK_TOKEN_ID = 248070
DFLASH_MASK_ROW = "dflash.mask_token_embedding"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def global_signs(pack: Path) -> dict[int, np.ndarray]:
    hj = json.loads((pack / "hadamard.json").read_text())
    assert hj["prism.hadamard.block_size"] == 1024 and hj["prism.hadamard.sign_mode"] == "explicit", hj
    assert hj["prism.hadamard.transform"] == "normalized-sylvester-walsh-hadamard", hj["prism.hadamard.transform"]
    out, off = {}, 0
    for w in hj["prism.hadamard.sign_widths"]:
        out[w] = np.asarray(hj["prism.hadamard.sign_values"][off:off + w], np.float32)
        off += w
    assert all(set(np.unique(s)) == {-1.0, 1.0} for s in out.values())
    return out


def wht(x: np.ndarray) -> np.ndarray:
    """Normalized Sylvester WHT over 1024-blocks of the last axis, exact butterflies (bonsai_exp.wht)."""
    sh = x.shape
    y = x.reshape(-1, 1024)
    h = 1
    while h < 1024:
        y = y.reshape(-1, 1024 // (2 * h), 2, h)
        y = np.stack((y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]), 2)
        h *= 2
    return y.reshape(sh) / 32.0


def unpack2(w: np.ndarray) -> np.ndarray:
    """MLX uint32 (r, c / 16) -> codes (r, c) in 0..3."""
    sh = 2 * np.arange(16, dtype=np.uint32)
    return ((w[..., None] >> sh) & 3).reshape(w.shape[0], -1).astype(np.uint8)


def unpack4(p: np.ndarray) -> np.ndarray:
    """bonsai_vq idx4 (G, n / 2) -> uint8 (G, n), low nibble = even input column."""
    return np.stack((p & 15, p >> 4), -1).reshape(p.shape[0], -1)


def source_idx(t: dict, pn: str) -> np.ndarray:
    """A source matrix's indices as uint8 (G, n): 2x16 idx4 unpacked, or 4x64 idx (one code per byte)."""
    return unpack4(t[pn + ".idx4"]) if pn + ".idx4" in t else t[pn + ".idx"]


def deq(lut, idx, scale) -> np.ndarray:
    """W'[cd g + t, j] = scale[cd g + t] * lut[idx[g, j], t] (float64), cd = lut.shape[1]."""
    u = lut.astype(np.float64)[idx]                              # (G, n, cd)
    return u.transpose(0, 2, 1).reshape(-1, idx.shape[1]) * scale.astype(np.float64)[:, None]


def fold(wp: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """W = (W' H) D: the original-basis weight of a pack-basis matrix (bonsai_exp.fold)."""
    return wht(wp) * signs.astype(np.float64)


# ---- model -------------------------------------------------------------------------------------------------------
def cmd_model(a):
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    pc, bc = json.loads((a.pack / "config.json").read_text()), json.loads((a.base / "config.json").read_text())
    pt, bt = pc["text_config"], bc["text_config"]
    diff = {k for k in set(pt) | set(bt) if pt.get(k) != bt.get(k)}
    if diff - {"mtp_num_hidden_layers", "quantization", "quantization_config"}:
        raise SystemExit(f"text_config differs from the base beyond MTP/quantization: {sorted(diff)}")
    shutil.copy2(a.base / "config.json", out / "config.json")
    for f in TOKENIZER_FILES:
        if (a.pack / f).exists():
            if (a.base / f).exists() and sha256(a.pack / f) != sha256(a.base / f):
                print(f"note: using pack's {f} (differs from base)")
            shutil.copy2(a.pack / f, out / f)
        elif (a.base / f).exists():
            shutil.copy2(a.base / f, out / f)
    f = safe_open(str(a.pack / "model.safetensors"), framework="np")
    keys = set(f.keys())
    qnames = {k[:-7] for k in keys if k.endswith(".scales") and k[:-7] + ".weight" in keys and "embed_tokens" not in k}
    small = {}
    for k in sorted(keys):
        if not k.startswith(PRE) or k.endswith((".scales", ".biases", ".signs")) or "embed_tokens" in k or k[:-7] in qnames:
            continue
        v = f.get_tensor(k)
        assert v.dtype != np.uint32, k
        v = v.astype(np.float32)
        if k.endswith(NORMS_SHIFTED) or k == f"{PRE}norm.weight":
            v = v - 1.0                                          # MLX stores 1 + w; HF Qwen3.8 the zero-centred w
        if k.endswith("conv1d.weight"):
            v = np.ascontiguousarray(v.transpose(0, 2, 1))       # MLX (C, K, 1) -> HF (C, 1, K)
        small["model.language_model." + k[len(PRE):]] = v

    norms_applied = 0
    norms_max_delta = 0.0
    if a.norms is not None:
        import torch
        from safetensors.torch import load_file as load_file_pt
        ov_norms = load_file_pt(str(a.norms))
        for nk, nv in sorted(ov_norms.items()):
            # G4-2 norms.safetensors stores HF Qwen3_5ForCausalLM parameter names: model.layers.X... / model.norm.weight
            # already zero-centred for NORMS_SHIFTED and model.norm.weight, unshifted for linear_attn.norm.weight.
            if nk.startswith("model.language_model."):
                sk = nk
            elif nk.startswith("model."):
                sk = "model.language_model." + nk[len("model."):]
            else:
                raise SystemExit(f"unexpected norm overlay key: {nk}")
            if sk not in small:
                raise SystemExit(f"norm overlay key {nk} -> {sk} not found in pack small tensors")
            arr = nv.to(torch.float32).cpu().numpy()
            assert arr.shape == small[sk].shape, (nk, arr.shape, small[sk].shape)
            delta = float(np.abs(arr - small[sk]).max())
            norms_max_delta = max(norms_max_delta, delta)
            small[sk] = arr
            norms_applied += 1
        print(f"applied {norms_applied} QAT norm tensors from {a.norms} (max |delta| {norms_max_delta:.4g})")

    t0 = time.time()
    w, s, b = (f.get_tensor(f"{PRE}embed_tokens.{x}") for x in ("weight", "scales", "biases"))
    es = (f.get_tensor(f"{PRE}embed_tokens.signs") if f"{PRE}embed_tokens.signs" in keys
          else global_signs(a.pack)[5120]).astype(np.float64)
    vocab, hid = bt["vocab_size"], bt["hidden_size"]
    assert w.shape == (vocab, hid // 16), w.shape
    tmp = out / "embed_tokens_fp16.tmp.npy"
    emb = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(vocab, hid))
    for r in range(0, vocab, 8192):
        c = unpack2(w[r:r + 8192]).astype(np.float64).reshape(-1, hid // 128, 128)
        x = (c * s[r:r + 8192, :, None].astype(np.float64) + b[r:r + 8192, :, None].astype(np.float64)).reshape(-1, hid)
        emb[r:r + 8192] = (wht(x) * es).astype(np.float16)     # the pack stores (E D) H: E = (x H) D
    # Save DFlash2 mask token embedding row inside bonsai_small.safetensors for standalone drafter builds
    small[DFLASH_MASK_ROW] = np.ascontiguousarray(emb[DFLASH_MASK_TOKEN_ID:DFLASH_MASK_TOKEN_ID + 1].astype(np.float32))
    emb.flush()
    del emb
    tmp.rename(out / "embed_tokens_fp16.npy")

    save_file(small, str(out / "bonsai_small.safetensors"), metadata={"source": str(a.pack), "format": "pt"})
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"note": "Bonsai small tensors only (the quantized linears come from EXPORT_DIR)"},
         "weight_map": {k: "bonsai_small.safetensors" for k in sorted(small)}}, indent=1))

    files_json = a.pack / "files.json"
    pack_sha = json.loads(files_json.read_text())["model.safetensors"]["sha256"] if files_json.exists() else sha256(a.pack / "model.safetensors")
    prov = {"pack": str(a.pack), "pack_sha256": pack_sha,
            "norms": str(a.norms) if a.norms else "", "norms_sha256": sha256(a.norms) if a.norms else "",
            "norms_applied": norms_applied, "norms_max_delta": norms_max_delta,
            "base_config": str(a.base / "config.json"), "text_config_diff": sorted(diff), "small_tensors": len(small),
            "embed": {"shape": [vocab, hid], "dtype": "float16", "basis": "original (pack rows (E D) H inverted)"}}
    (out / "bonsai_model.json").write_text(json.dumps(prov, indent=1))
    print(f"model dir {out}: {len(small)} small tensors ({norms_applied} QAT norms), embedding {vocab} x {hid} fp16 in {time.time() - t0:.0f}s")


# ---- export ------------------------------------------------------------------------------------------------------
def load_overlay(d: Path | None) -> dict[str, np.ndarray]:
    if d is None:
        return {}
    ov = {}
    for p in sorted(d.glob("*.safetensors")):
        if p.name == "norms.safetensors":
            continue
        for k, v in load_file(str(p)).items():
            if k.rsplit(".", 1)[1] in ("lut", "scale", "lr_a", "lr_b"):
                ov[k] = v
    return ov


def _apply_overlay(pn: str, lut: np.ndarray, idx: np.ndarray, scale: np.ndarray, overlay: dict, used: set):
    for part in ("lut", "scale"):
        o = overlay.get(f"{pn}.{part}")
        if o is not None:
            ref = lut if part == "lut" else scale
            assert o.shape == ref.shape and o.dtype == ref.dtype, (pn, part, o.shape, ref.shape, o.dtype, ref.dtype)
            lut, scale = (o, scale) if part == "lut" else (lut, o)
            used.add(f"{pn}.{part}")
    n_lut, cd = lut.shape
    assert (n_lut, cd) in ((16, 2), (64, 4)) and lut.dtype == np.float16, (pn, lut.shape, lut.dtype)
    assert idx.dtype == np.uint8 and idx.max() < n_lut, (pn, idx.dtype, idx.max(), n_lut)
    assert scale.shape == (cd * idx.shape[0],) and scale.dtype == np.float16, (pn, scale.shape, scale.dtype)
    lr = None
    if f"{pn}.lr_a" in overlay:
        lr = overlay[f"{pn}.lr_a"], overlay[f"{pn}.lr_b"]
        r = lr[0].shape[1]
        assert lr[0].shape == (scale.shape[0], r) and lr[1].shape == (r, idx.shape[1]), (pn, lr[0].shape, lr[1].shape)
        assert lr[0].dtype == lr[1].dtype == np.float16, pn
        used |= {f"{pn}.lr_a", f"{pn}.lr_b"}
    return lut, idx, scale, lr


def _file_for_pn(pn: str) -> str:
    if pn == HEAD:
        return "lm_head.safetensors"
    i = int(pn[len(PRE) + 7:].split(".")[0])
    return f"layer_{i:02d}.safetensors"


def source_files(src: Path, overlay: dict, manifest: dict | None = None):
    """Per source file: (name, [(pn, lut, idx (G, n) uint8, scale, lr), ...]), overlay applied.
    When manifest is given (dual-format GPTQ DB: src/{2x16,4x64}/...), each matrix pn is pulled from src/manifest[pn]/file."""
    used = set()
    if manifest is not None:
        fmts = manifest["formats"]
        by_file: dict[str, list[tuple[str, str]]] = {}
        for pn, fmt in sorted(fmts.items()):
            by_file.setdefault(_file_for_pn(pn), []).append((pn, fmt))
        for fname in sorted(by_file):
            needed_fmts = sorted({fmt for _, fmt in by_file[fname]})
            loaded = {fmt: load_file(str(src / fmt / fname)) for fmt in needed_fmts}
            mats = []
            for pn, fmt in by_file[fname]:
                t = loaded[fmt]
                lut, scale = t[pn + ".lut"], t[pn + ".scale"]
                idx = source_idx(t, pn)
                lut, idx, scale, lr = _apply_overlay(pn, lut, idx, scale, overlay, used)
                mats.append((pn, lut, idx, scale, lr))
            del loaded
            yield fname, mats
        if overlay and used != set(overlay):
            raise SystemExit(f"overlay tensors without a matrix: {sorted(set(overlay) - used)[:5]}")
        return

    for p in sorted(src.glob("*.safetensors")):
        if p.name == "rotation_signs.safetensors":
            continue
        t = load_file(str(p))
        mats = []
        for k in sorted(t):
            if k.endswith(".idx4"):    # 2x16: two 4-bit pair indices per byte
                pn = k[:-5]
            elif k.endswith(".idx"):   # 4x64 (bonsai_vq4x64.py): (Cout/4, Cin) uint8, one 6-bit code per byte
                pn = k[:-4]
            else:
                continue
            lut, scale = t[pn + ".lut"], t[pn + ".scale"]
            idx = unpack4(t[k]) if k.endswith(".idx4") else t[k]
            lut, idx, scale, lr = _apply_overlay(pn, lut, idx, scale, overlay, used)
            mats.append((pn, lut, idx, scale, lr))
        del t
        yield p.name, mats
    if overlay and used != set(overlay):
        raise SystemExit(f"overlay tensors without a matrix: {sorted(set(overlay) - used)[:5]}")


def dest(pn: str, n: int) -> tuple[str, str]:
    """(export file, tensor key) of a matrix in qwen38_ane_model.layer_quant's layout; checks its input width."""
    if pn == HEAD:
        assert n == 5120, (pn, n)
        return "lm_head.safetensors", "lm_head"
    i, sub = int(pn[len(PRE) + 7:].split(".")[0]), ".".join(pn[len(PRE) + 7:].split(".")[1:])
    if sub in MLP:
        assert n == (17408 if sub == "mlp.down_proj" else 5120), (pn, n)
        return f"layer_{i:02d}.safetensors", MLP[sub]
    assert sub in READERS + WRITERS and n == (6144 if sub in WRITERS else 5120), (pn, n)
    return f"layer_{i:02d}_mixer.safetensors", sub


def cmd_export(a):
    gs = global_signs(a.pack)
    f = safe_open(str(a.pack / "model.safetensors"), framework="np")
    keys = set(f.keys())
    manifest = json.loads(a.manifest.read_text()) if a.manifest else None
    overlay = load_overlay(a.overlay)
    a.out.mkdir(parents=True, exist_ok=True)
    common = {"source": str(a.src), "manifest": str(a.manifest or ""), "overlay": str(a.overlay or ""),
              "basis": "online", "block": "1024", "signs": "rotation_signs.safetensors (Prism's explicit signs)"}
    nmat = nfiles = n_signs = n_lr = 0
    fmt_counts: dict[str, int] = {}
    for _, mats in source_files(a.src, overlay, manifest):
        files: dict[str, dict] = {}
        file_fmts: dict[str, set[str]] = {}
        for pn, lut, idx, scale, lr in mats:
            fdesc = f"{lut.shape[1]}x{lut.shape[0]}"
            fmt_counts[fdesc] = fmt_counts.get(fdesc, 0) + 1
            n = idx.shape[1]
            if f"{pn}.signs" in keys:                       # per-tensor signs must be the shared ones of the width
                assert np.array_equal(f.get_tensor(f"{pn}.signs").astype(np.float32), gs[n]), pn
                n_signs += 1
            name, key = dest(pn, n)
            file_fmts.setdefault(name, set()).add(fdesc)
            files.setdefault(name, {}).update({f"{key}.lut": lut, f"{key}.idx": np.ascontiguousarray(idx, np.uint8),
                                               f"{key}.scale": scale})
            if lr is not None:                              # original basis; the builder folds the rotation into lr_b
                assert pn != HEAD, pn
                files[name].update({f"{key}.lr_a": lr[0], f"{key}.lr_b": lr[1]})
                n_lr += 1
            nmat += 1
        for name, t in files.items():
            fstr = "vector " + "+".join(sorted(file_fmts[name])) + " + pcs"
            if name == "lm_head.safetensors":
                meta = {**common, "format": fstr, "seed_in": str(SIGN_IDS[5120])}
            elif name.endswith("_mixer.safetensors"):
                meta = {**common, "format": fstr, "seed_in": str(SIGN_IDS[5120]), "seed_out": str(SIGN_IDS[6144])}
            else:
                meta = {**common, "format": fstr, "seed_in": str(SIGN_IDS[5120]), "seed_mid": str(SIGN_IDS[17408])}
            save_file(t, str(a.out / name), metadata=meta)
            nfiles += 1
    save_file({f"seed_{SIGN_IDS[w]}": s for w, s in gs.items()}, str(a.out / "rotation_signs.safetensors"),
              metadata={"source": str(a.pack / "hadamard.json")})
    prov = {"source": str(a.src), "manifest": str(a.manifest or ""), "overlay": str(a.overlay or ""),
            "overlay_tensors": len(overlay), "matrices": nmat, "format_counts": fmt_counts,
            "lowrank_matrices": n_lr, "per_tensor_signs_checked": n_signs, "sign_ids": {str(k): v for k, v in SIGN_IDS.items()},
            "overlay_sha256": {p.name: sha256(p) for p in sorted(a.overlay.glob("*.safetensors"))} if a.overlay else {},
            "time": time.strftime("%F %T")}
    if a.manifest:
        prov["manifest_sha256"] = sha256(a.manifest)
    else:
        prov["source_sha256"] = {p.name: sha256(p) for p in sorted(a.src.glob("*.safetensors"))}
    (a.out / "export.json").write_text(json.dumps(prov, indent=1))
    print(f"export {a.out}: {nmat} matrices ({fmt_counts}) in {nfiles} files ({n_lr} with low-rank factors), "
          f"{len(overlay)} overlay tensors, {n_signs} per-tensor sign vectors equal to the shared ones")


# ---- check -------------------------------------------------------------------------------------------------------
def cmd_check(a):
    """Converted export == source (bit-exact), and the builder's QConv / Hadamard / Head == the folded weight."""
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coreai"))
    import qwen38_coreai_build as Bld
    M = Bld.M
    assert M.EXPORT_DIR.resolve() == Path(os.environ["EXPORT_DIR"]).resolve()
    manifest = json.loads(a.manifest.read_text()) if a.manifest else None
    gs = global_signs(a.pack)
    ov = load_overlay(a.overlay)
    nbad = nmat = nlr = 0
    seen = set()
    for _, mats in source_files(a.src, ov, manifest):
        exp = {}
        for pn, lut, idx, scale, lr in mats:
            name, key = dest(pn, idx.shape[1])
            if name not in exp:
                exp[name] = load_file(str(M.EXPORT_DIR / name))
            t = exp[name]
            ok = (np.array_equal(t[key + ".lut"], lut) and np.array_equal(t[key + ".idx"], idx)
                  and np.array_equal(t[key + ".scale"], scale))
            if lr is None:
                ok = ok and key + ".lr_a" not in t
            else:
                ok = ok and np.array_equal(t[key + ".lr_a"], lr[0]) and np.array_equal(t[key + ".lr_b"], lr[1])
                nlr += 1
            nbad += not ok
            nmat += 1
            seen.add((name, key))
        for name, t in exp.items():                          # nothing in the export that the source lacks
            extra = {k[:-4] for k in t if k.endswith(".idx")} - {k for n_, k in seen if n_ == name}
            assert not extra, (name, extra)
    print(f"export == source: {nmat - nbad}/{nmat} matrices bit-exact ({nlr} with low-rank factors)")

    def load_src_mat(fname: str, pn: str):
        if manifest is not None:
            fmt = manifest["formats"][pn]
            t = load_file(str(a.src / fmt / fname))
        else:
            t = load_file(str(a.src / fname))
        lut = ov.get(pn + ".lut", t[pn + ".lut"])
        scale = ov.get(pn + ".scale", t[pn + ".scale"])
        idx = source_idx(t, pn)
        return lut, idx, scale

    rng = np.random.default_rng(0)
    ck = M.Checkpoint()
    worst = 0.0
    for i in a.layers:
        W = Bld.layer_arrays(ck, i)
        kind = Bld.CFG["layer_types"][i]
        layer = Bld.LayerW(W, i).float()
        mix = layer.mix.float()
        tests = [("mlp.gate_proj", layer.rin, layer.gate), ("mlp.up_proj", layer.rin, layer.up),
                 ("mlp.down_proj", layer.rmid, layer.down)]
        if kind == "linear_attention":
            tests += [("linear_attn.in_proj_qkv", mix.rmix, mix.qkv), ("linear_attn.in_proj_z", mix.rmix, mix.z),
                      ("linear_attn.out_proj", mix.rout, mix.out)]
        else:
            tests += [("self_attn.q_proj", mix.rmix, mix.q), ("self_attn.k_proj", mix.rmix, mix.k),
                      ("self_attn.v_proj", mix.rmix, mix.v), ("self_attn.o_proj", mix.rout, mix.o)]
        for sub, rot, conv in tests:
            pn = f"{PRE}layers.{i}.{sub}"
            lut, idx, scale = load_src_mat(f"layer_{i:02d}.safetensors", pn)
            n = idx.shape[1]
            wd = fold(deq(lut, idx, scale), gs[n])                # original basis
            if pn + ".lr_a" in ov:                                # + the factors, also in the original basis
                wd = wd + ov[pn + ".lr_a"].astype(np.float64) @ ov[pn + ".lr_b"].astype(np.float64)
            x = rng.standard_normal((n, 8))
            ref = wd @ x
            xt = torch.from_numpy(x.reshape(1, n, 1, 8).copy()).float()   # (1, C, 1, T) like the chunk graph
            assert rot is not None, f"{pn}: the builder built no rotation"
            y = conv.float()(rot.float()(xt)).double().reshape(-1, 8).numpy()
            rel = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
            worst = max(worst, rel)
            print(f"  L{i:02d} {sub:26s} ({lut.shape[1]}x{lut.shape[0]}) rel err {rel:.2e}")
    head = Bld.Head(ck).float()
    lut, idx, scale = load_src_mat("lm_head.safetensors", HEAD)
    cd = lut.shape[1]
    hid = Bld.hid
    x = rng.standard_normal((1, hid, 1, 8))
    normw = 1 + ck.get("model.language_model.norm.weight").double().numpy()
    xs = x[0, :, 0, :]
    hn = xs / np.sqrt((xs * xs).mean(0, keepdims=True) + Bld.EPS) * normw[:, None]
    rows = rng.choice(idx.shape[0], 512, replace=False)          # 512 row groups (cd head rows each), float64
    sub_idx = idx[rows]
    sub_scale = scale.reshape(-1, cd)[rows].reshape(-1)
    wd = fold(deq(lut, sub_idx, sub_scale), gs[hid])
    ref = (wd @ hn).T                                             # (8, 512 cd)
    logits = head(torch.from_numpy(x).float()).double().numpy()  # (8, vocab)
    cols = np.stack([cd * rows + j for j in range(cd)], 1).reshape(-1)
    rel = float(np.linalg.norm(logits[:, cols] - ref) / np.linalg.norm(ref))
    worst = max(worst, rel)
    print(f"  head ({len(cols)} rows, {cd}x{lut.shape[0]}) rel err {rel:.2e}")
    ok = nbad == 0 and worst < 1e-3
    print(f"check {'PASS' if ok else 'FAIL'}: worst rel err {worst:.2e}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("model", "export", "check"))
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--norms", type=Path, help="Optional G4-2 QAT norms.safetensors overlay for cmd=model")
    ap.add_argument("--src", type=Path)
    ap.add_argument("--manifest", type=Path, help="Optional dual-format allocation manifest JSON (e.g. manifest_B_5.14GiB.json)")
    ap.add_argument("--overlay", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--layers", type=lambda s: [int(x) for x in s.split(",")], default=[0, 3, 31, 63])
    a = ap.parse_args()
    if a.cmd == "model":
        cmd_model(a)
    elif a.cmd == "export":
        cmd_export(a)
    else:
        sys.exit(cmd_check(a))


if __name__ == "__main__":
    main()
