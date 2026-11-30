"""Shared-package builds (the V8 hybrid build's 8-layer packages, two logical 4-layer chunks each, manifest "alias"):
the runtime's entry map, the compile list and the context-capped manifest."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import ctx_variant  # noqa: E402
from qwen38_kv_cache import cache_entries, target_entry_names  # noqa: E402

CTXS = [8192, 16384, 32768, 65536, 98304]
TARGET = [f"v8_{c // 1024}k" for c in CTXS] + [f"p64_{c // 1024}k" for c in CTXS]
V8_ONLY = ["t8_8k", "t8_16k", "v8s_24k", "t8s_24k", "ffn_L0", "mix_L0", "ffnq2_L2", "offn2_L3"]


def manifest():
    chunks = []
    for k in range(4):
        g, file = k % 2, f"chunk_L{k // 2 * 8:02d}-{k // 2 * 8 + 7:02d}.aimodel"
        alias = {e: f"g{g}_{e}" for e in TARGET + V8_ONLY[:4]}
        alias.update({e: e for e in V8_ONLY[4:]})
        chunks.append({"file": file, "layers": [4 * k, 4 * k + 3], "entries": list(alias), "alias": alias,
                       "gdn_j": [0, 1, 2], "att_j": [3], "taps": []})
    return {"ctxs": CTXS, "pctxs": CTXS, "TP": 64, "ptp": {str(c): 64 for c in CTXS},
            "kv_len": {str(c): c for c in CTXS}, "pkv_len": {str(c): c for c in CTXS},
            "kv_cache": {"format": "kv8"}, "chunks": chunks, "head": {"file": "head_T8.aimodel"},
            "dec8": {"note": "x"}, "v8_shared": {"note": "x"}}


def test_alias_entries_are_the_target_entries_only():
    man = manifest()
    for ch in man["chunks"]:
        got = cache_entries(man, ch, "kv8")
        assert set(got) == set(TARGET) == target_entry_names(man)
        g = ch["layers"][0] // 4 % 2
        assert all(v == f"g{g}_{k}" for k, v in got.items())


def test_alias_missing_target_entry_fails():
    man = manifest()
    del man["chunks"][1]["alias"]["p64_32k"]
    with pytest.raises(ValueError, match="p64_32k"):
        cache_entries(man, man["chunks"][1], "kv8")


def test_plain_manifest_unchanged():
    ch = {"file": "chunk_L00-03.aimodel", "entries": ["v8_8k", "p64_8k"]}
    assert cache_entries({"kv_cache": {"format": "kv8"}}, ch, "kv8") == {"v8_8k": "v8_8k", "p64_8k": "p64_8k"}


def test_capped_shared_build_keeps_target_entries_up_to_the_cap():
    man = manifest()
    m = ctx_variant.capped_manifest(man, 16384)
    assert m["ctxs"] == [8192, 16384] and m["derived_ctx"]["target_only"]
    assert "dec8" not in m and "v8_shared" not in m  # the V8 server refuses a target-only copy
    for ch in m["chunks"]:
        assert sorted(ch["alias"]) == ch["entries"] == sorted(["v8_8k", "v8_16k", "p64_8k", "p64_16k"])
    keep = ctx_variant.physical_entries(m)
    assert list(keep) == ["chunk_L00-07.aimodel", "chunk_L08-15.aimodel"]  # each package once
    assert sorted(keep["chunk_L00-07.aimodel"]) == sorted(f"g{g}_{e}" for g in (0, 1)
                                                         for e in ("v8_8k", "v8_16k", "p64_8k", "p64_16k"))


def test_capped_plain_build_unchanged():
    man = manifest()
    for ch in man["chunks"]:
        ch.pop("alias")
        ch["entries"] = TARGET
    m = ctx_variant.capped_manifest(man, 32768)
    assert not ctx_variant.shared(m) and "dec8" in m
    assert m["chunks"][0]["entries"] == ["v8_8k", "v8_16k", "v8_32k", "p64_8k", "p64_16k", "p64_32k"]


def test_shared_build_is_capped_even_at_its_largest_context(tmp_path):
    man = manifest()
    (tmp_path / "manifest.json").write_text(__import__("json").dumps(man))
    assert ctx_variant.capped_for(tmp_path, 98304) == 98304          # shared: a target-only 96K copy
    assert ctx_variant.capped_for(tmp_path, 20000) == 16384
    m = ctx_variant.capped_manifest(man, 98304)
    assert m["ctxs"] == CTXS and m["derived_ctx"]["target_only"]
    assert all(sorted(c["alias"]) == sorted(TARGET) for c in m["chunks"])
    for ch in man["chunks"]:                                          # a plain build at its largest context: full build
        ch.pop("alias"); ch["entries"] = TARGET
    (tmp_path / "manifest.json").write_text(__import__("json").dumps(man))
    assert ctx_variant.capped_for(tmp_path, 98304) is None
    assert ctx_variant.capped_for(tmp_path, 20000) == 16384
