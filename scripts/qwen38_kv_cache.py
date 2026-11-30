"""KV representation metadata and accepted-row writes (no model imports)."""

# cache inputs per attention layer: v8 = FP16 keys + INT8 values; kv8 = INT8 keys and values (scales per token/head)
KV_INPUTS = {"fp16": ("k", "v"), "v8": ("k", "v", "vs"), "kv8": ("k", "v", "ks", "vs")}
INT8_LAYOUTS = {"v8": ("float16", "int8"), "kv8": ("int8", "int8")}  # (keys, values)
# key cache layouts: token_dim (KV head, token, head dim), the default; dim_token (KV head, head dim, token), the
# operand QK reads, so the program transposes no key tile (builder KV_KEYS_T=1). Values are always token_dim.
KEY_LAYOUTS = ("token_dim", "dim_token")


def cache_formats(manifest):
    """Validate cache layouts without importing model or array dependencies."""
    metadata = manifest.get("kv_cache", {})
    if not isinstance(metadata, dict):
        raise ValueError("Invalid kv_cache metadata")
    actual = metadata.get("format", "fp16")
    if actual == "selectable":
        layouts = metadata.get("formats")
        if not isinstance(layouts, dict) or set(layouts) != {"fp16", "v8"}:
            raise ValueError("Selectable KV exports must contain fp16 and v8 layouts")
        for name, layout in layouts.items():
            if not isinstance(layout, dict) or layout.get("format") != name:
                raise ValueError("Invalid selectable KV layout")
            cache_formats({"kv_cache": layout})
            if name == "fp16" and (layout.get("keys") != "float16" or layout.get("values") != "float16"):
                raise ValueError("FP16 layout requires FP16 keys and values")
        if metadata.get("default") not in layouts:
            raise ValueError("Invalid default KV format")
        for chunk in manifest.get("chunks", []):
            for name in layouts:
                cache_entries(manifest, chunk, name)
        return ("fp16", "v8")
    if actual not in KV_INPUTS:
        raise ValueError("KV cache format must be auto, fp16, v8 or kv8")
    if actual in INT8_LAYOUTS and ((metadata.get("keys"), metadata.get("values")) != INT8_LAYOUTS[actual]
                                   or metadata.get("scales") != "float16"
                                   or metadata.get("scale_granularity") != "token_head"):
        raise ValueError("V8 requires FP16 keys and INT8 values, KV8 INT8 keys and values, both with FP16 scales "
                         "per token/head")
    return (actual,)


def prefill_rows(manifest):
    """{context: rows} of the prefill entries the runtime uses, from the manifest's ptp (qwen38_coreai_build.py: TPS, or
    TPS_LONG above PREFILL_LONG_FROM); manifests before ptp prefill with TP rows at every prefill context."""
    if manifest.get("ptp"):
        return {int(c): int(r) for c, r in manifest["ptp"].items()}
    return {int(c): int(manifest["TP"]) for c in manifest.get("pctxs", [])} if manifest.get("TP") else {}


def prefill_groups(manifest):
    """The prefill entries in words, e.g. 'prefill 64-row 8K-64K, 32-row 96K-192K' ('no prefill entries')."""
    groups = {}
    for c, r in sorted(prefill_rows(manifest).items()):
        groups.setdefault(r, []).append(c)
    span = lambda cs: f"{cs[0] // 1024}K" + (f"-{cs[-1] // 1024}K" if len(cs) > 1 else "")  # noqa: E731
    words = [f"{r}-row {span(cs)}" for r, cs in sorted(groups.items(), key=lambda g: g[1][0])]
    return ("prefill " + ", ".join(words)) if words else "no prefill entries"


def target_entry_names(manifest):
    """The canonical entries the runtime calls: v8_<ctx> verify at every context, p<rows>_<ctx> prefill."""
    names = {f"v8_{c // 1024}k" for c in manifest.get("ctxs", [])}
    names.update(f"p{r}_{c // 1024}k" for c, r in prefill_rows(manifest).items())
    return names


def alias_entries(manifest, chunk):
    """Shared-package builds (the V8 hybrid build, research/v8_prefill/v8/dec8_srv_manifest.py): each 8-layer package
    holds two logical 4-layer chunks, and chunk["alias"] maps canonical names onto that group's physical functions
    (v8_16k -> g1_v8_16k). The runtime takes only its target entries; the package's V8 entries (ffn_/mix_/t8_/dv*)
    stay unused, so the same Core AI packages serve ANE-only and hybrid."""
    alias, name = chunk["alias"], chunk.get("file", "chunk")
    if not isinstance(alias, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in alias.items()):
        raise ValueError(f"Invalid alias entry map for {name}")
    required = target_entry_names(manifest)
    missing = sorted(required - set(alias))
    if missing:
        raise ValueError(f"Incomplete alias entry map for {name}: missing {', '.join(missing)}")
    return {k: alias[k] for k in sorted(required)}


def cache_entries(manifest, chunk, mode):
    """Map runtime's canonical names onto a selected format's physical functions."""
    if "alias" in chunk:
        return alias_entries(manifest, chunk)
    if manifest.get("kv_cache", {}).get("format") != "selectable":
        return {name: name for name in chunk["entries"]}
    formats = chunk.get("entries_by_kv", {})
    aliases = formats.get(mode) if isinstance(formats, dict) else None
    if not isinstance(aliases, dict) or not aliases:
        raise ValueError(f"Missing {mode} KV entry map for {chunk.get('file', 'chunk')}")
    required = {f"v8_{c // 1024}k" for c in manifest.get("ctxs", [])}
    required.update(f"p{r}_{c // 1024}k" for c, r in prefill_rows(manifest).items())
    if not required.issubset(aliases):
        raise ValueError(f"Incomplete {mode} KV entry map for {chunk.get('file', 'chunk')}")
    if any(not isinstance(k, str) or not isinstance(v, str) or v not in chunk["entries"]
           for k, v in aliases.items()):
        raise ValueError(f"Invalid {mode} KV physical entry map")
    return dict(aliases)


def cache_format(manifest, requested="auto"):
    """Legacy manifests are FP16; selectable exports share weights for both modes."""
    formats = cache_formats(manifest)
    if requested != "auto" and requested not in KV_INPUTS:
        raise ValueError("KV cache format must be auto, fp16, v8 or kv8")
    actual = manifest.get("kv_cache", {}).get("default", formats[0]) if len(formats) > 1 else formats[0]
    if requested != "auto" and requested not in formats:
        raise ValueError(f"Requested {requested} KV cache, but this bundle contains {actual}. "
                         "Select a matching --build; cache compression requires different ANE entry points.")
    return actual if requested == "auto" else requested


def key_layout(manifest):
    """The key cache layout of a build (KEY_LAYOUTS; manifests without one are token_dim), checked against the chunks'
    KV_KEYS_T numerics so a runtime never writes keys in the other layout."""
    metadata = manifest.get("kv_cache", {})
    layouts = list(metadata.get("formats", {}).values()) if metadata.get("format") == "selectable" else [metadata]
    found = {layout.get("key_layout", "token_dim") for layout in layouts}
    if len(found) != 1 or not found <= set(KEY_LAYOUTS):
        raise ValueError(f"Invalid kv_cache key_layout {sorted(found)}")
    (layout,) = found
    want = "dim_token" if any((c.get("numerics") or {}).get("KV_KEYS_T") for c in manifest.get("chunks", [])) \
        else "token_dim"
    if layout != want:
        raise ValueError(f"kv_cache key_layout {layout} does not match the chunks (KV_KEYS_T: {want})")
    return layout


def put_rows(cache, rows, position, count, transposed=False):
    """rows (KV head, count, last) into cache positions [position, position + count): along axis 1, or along axis 2
    for a dim_token key cache (KV head, head dim, token)."""
    if transposed:
        cache[:, :, position:position + count] = rows.transpose(0, 2, 1)
    else:
        cache[:, position:position + count] = rows


def keep_rows(dst, src, keep, transposed=False):
    """Positions [0, keep) of src into dst (a context resize)."""
    if transposed:
        dst[:, :, :keep] = src[:, :, :keep]
    else:
        dst[:, :keep] = src[:, :keep]


def quantize_values(values):
    """Symmetric signed INT8; round using the scale that is actually stored."""
    import numpy as np
    values = np.asarray(values, dtype=np.float16).astype(np.float32)
    scales = np.maximum(np.max(np.abs(values), axis=-1) / 127, 1e-6).astype(np.float16)
    codes = np.clip(np.rint(values / scales.astype(np.float32)[..., None]), -127, 127).astype(np.int8)
    return codes, scales


def append_rows(kv, outputs, attention_indices, position, count, mode, keys_t=False):
    """Write accepted rows only. New rows arrive as FP16 (KV head, rows, head dim); v8 stores values and kv8 keys and
    values as INT8 codes with FP16 scales per token/head (quantize_values); keys_t: a dim_token key cache."""
    if not count:
        return
    end = position + count
    for j in attention_indices:
        keys = outputs[f"k{j}_new"][:, :count]
        values = outputs[f"v{j}_new"][:, :count]
        if mode == "kv8":
            codes, scales = quantize_values(keys)
            put_rows(kv[f"k{j}"][1], codes, position, count, keys_t)
            kv[f"ks{j}"][1][:, position:end] = scales
        else:
            put_rows(kv[f"k{j}"][1], keys, position, count, keys_t)
        if mode in INT8_LAYOUTS:
            codes, scales = quantize_values(values)
            kv[f"v{j}"][1][:, position:end] = codes
            kv[f"vs{j}"][1][:, position:end] = scales
        else:
            kv[f"v{j}"][1][:, position:end] = values

def seg_starts(seg, n_rows):
    """Segment start rows for a history of n_rows: seg is the manifest's kv_seg (one size, or a list of sizes)."""
    sizes = [seg] * (-(-n_rows // seg)) if isinstance(seg, int) else list(seg)
    starts = [0]
    for sz in sizes:
        if starts[-1] >= n_rows:
            break
        starts.append(starts[-1] + sz)
    return starts


def seg_locate(seg, position):
    """(segment index, row in it, rows left in it) of a history position."""
    if isinstance(seg, int):
        i, r = divmod(position, seg)
        return i, r, seg - r
    start = 0
    for i, sz in enumerate(seg):
        if position < start + sz:
            return i, position - start, start + sz - position
        start += sz
    raise ValueError(f"position {position} is past the last segment of {seg}")


def append_rows_seg(kv, outputs, attention_indices, position, count, mode, seg, keys_t=False):
    """append_rows for a segmented history (build manifest kv_seg: one size or a list of sizes): buffers k<j>_<i>,
    v<j>_<i>, ks<j>_<i>, vs<j>_<i>; seg_locate maps a position to its segment and row. The rows are quantized exactly as
    append_rows does (per token and head, so splitting them at a segment boundary changes nothing)."""
    if not count:
        return
    for j in attention_indices:
        keys = outputs[f"k{j}_new"][:, :count]
        values = outputs[f"v{j}_new"][:, :count]
        kc, ksc = quantize_values(keys) if mode == "kv8" else (keys, None)
        vc, vsc = quantize_values(values) if mode in INT8_LAYOUTS else (values, None)
        off = 0
        while off < count:
            i, r, left = seg_locate(seg, position + off)
            m = min(count - off, left)
            put_rows(kv[f"k{j}_{i}"][1], kc[:, off:off + m], r, m, keys_t)
            if ksc is not None:
                kv[f"ks{j}_{i}"][1][:, r:r + m] = ksc[:, off:off + m]
            kv[f"v{j}_{i}"][1][:, r:r + m] = vc[:, off:off + m]
            if vsc is not None:
                kv[f"vs{j}_{i}"][1][:, r:r + m] = vsc[:, off:off + m]
            off += m
