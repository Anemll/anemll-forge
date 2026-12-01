"""Unit tests for Bonsai 2.5 ANE-only release paths: 8-layer aliased chunks, ctx_variant 64K capping,
and body-only shared-head drafters in hf_release."""
from __future__ import annotations

import argparse
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import ctx_variant  # noqa: E402
import hf_release  # noqa: E402
import qwen38_kv_cache  # noqa: E402


def _make_selector(path: Path, vocab: int = 16, rank: int = 256):
    nbytes = vocab * rank * 2
    hdr = json.dumps({
        "candidate_selector.predecessor_codebook": {"dtype": "F16", "shape": [vocab, rank], "data_offsets": [0, nbytes]},
        "candidate_selector.successor_codebook": {"dtype": "F16", "shape": [vocab, rank], "data_offsets": [nbytes, 2 * nbytes]},
    }).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        f.write(b"\x00" * (2 * nbytes))


def _make_aliased_manifest(ctxs=(8192, 16384, 32768, 65536, 98304)):
    chunks = []
    for i in range(16):
        pkg = f"chunk_L{(i // 2) * 8:02d}-{(i // 2) * 8 + 7:02d}.aimodel"
        g = f"g{i % 2}_"
        base = [f"v8_{c // 1024}k" for c in ctxs] + [f"p64_{c // 1024}k" for c in ctxs]
        base += [f"t8_{c // 1024}k" for c in ctxs if c <= 65536]
        base += ["v8s_24k", "t8s_24k", "v8s_40k", "t8s_40k", "v8s_48k", "t8s_48k", "v8s_56k", "t8s_56k"]
        extra_v8 = [f"ffn_L{i * 4}", f"mix_L{i * 4}"]
        entries = base + extra_v8
        alias = {e: (g + e if e in base else e) for e in entries}
        chunks.append({
            "file": pkg,
            "layers": [i * 4, i * 4 + 3],
            "entries": entries,
            "alias": alias,
            "gdn_j": [0, 1, 2],
            "att_j": [3],
            "taps": [],
        })
    return {
        "version": "coreai1",
        "T": 8,
        "TP": 64,
        "ptp": {str(c): 64 for c in ctxs},
        "pend": 8,
        "taps": [5, 19, 33, 47, 61],
        "ctxs": list(ctxs),
        "pctxs": list(ctxs),
        "kv_len": {str(c): c for c in ctxs},
        "pkv_len": {str(c): c for c in ctxs},
        "kv_seg": [8192, 8192, 16384, 32768, 32768],
        "kv_cache": {"format": "kv8", "keys": "int8", "values": "int8", "key_layout": "dim_token"},
        "export": "bonsai25_g4_8_loftq400_s260",
        "chunks": chunks,
        "head": {"file": "head_T8.aimodel"},
    }


class BonsaiReleaseTests(unittest.TestCase):
    def test_kv_cache_entries_honors_alias(self):
        man = _make_aliased_manifest((8192, 65536))
        m0 = qwen38_kv_cache.cache_entries(man, man["chunks"][0], "kv8")
        m1 = qwen38_kv_cache.cache_entries(man, man["chunks"][1], "kv8")
        self.assertEqual(m0["v8_8k"], "g0_v8_8k")
        self.assertEqual(m1["v8_8k"], "g1_v8_8k")

    def test_ctx_variant_64k_preserves_both_groups_and_rungs(self):
        man = _make_aliased_manifest()
        capped = ctx_variant.capped_manifest(man, 65536)
        self.assertEqual(capped["ctxs"], [8192, 16384, 32768, 65536])
        self.assertEqual(capped["kv_seg"], [8192, 8192, 16384, 32768])
        c0, c1 = capped["chunks"][0], capped["chunks"][1]
        self.assertIn("v8_64k", c0["entries"])
        self.assertIn("t8s_56k", c0["entries"])
        self.assertNotIn("v8_96k", c0["entries"])
        self.assertNotIn("ffn_L0", c0["entries"])
        self.assertEqual(c0["alias"]["v8_64k"], "g0_v8_64k")
        self.assertEqual(c1["alias"]["v8_64k"], "g1_v8_64k")
        self.assertNotIn("v8_96k", c0["alias"])

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            state = Path(td) / "state"
            src.mkdir()
            (src / "manifest.json").write_text(json.dumps(man))
            for fname in dict.fromkeys(c["file"] for c in man["chunks"]):
                (src / fname).mkdir()
                (src / fname / "main.mlirb").write_bytes(b"stub")
            (src / "head_T8.aimodel").mkdir()
            calls = []

            def fake_strip(s, d, keep):
                calls.append((s.name, set(keep.keys())))
                d.mkdir(parents=True, exist_ok=True)
                (d / "main.mlirb").write_bytes(b"stripped")
                return list(keep), []

            fake_mod = mock.MagicMock()
            fake_mod.strip.side_effect = fake_strip
            with mock.patch.dict(sys.modules, {"strip_functions": fake_mod}):
                out = ctx_variant.prepare(src, "64K", log=lambda *_: None, state=state, create=True)
            self.assertEqual(len(calls), 8)
            self.assertIn("g0_v8_64k", calls[0][1])
            self.assertIn("g1_v8_64k", calls[0][1])
            self.assertIn("g0_t8s_56k", calls[0][1])
            self.assertIn("g1_t8s_56k", calls[0][1])
            self.assertNotIn("g0_v8_96k", calls[0][1])
            self.assertTrue((out / "manifest.json").is_file())

    def test_hf_release_body_only_drafter_and_bonsai_source(self):
        vocab = 16
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("README.md", "LICENSE", "NOTICE", "MODIFICATIONS.md", "QWEN_SOURCE.json", "BONSAI_SOURCE.json"):
                (root / name).write_text("ok\n")
            mdir = root / "model"
            mdir.mkdir()
            (mdir / "config.json").write_text(json.dumps({
                "text_config": {"num_hidden_layers": 64, "hidden_size": 5120, "vocab_size": vocab}
            }))
            (mdir / "tokenizer.json").write_text("{}")
            (mdir / "tokenizer_config.json").write_text("{}")
            np.save(mdir / "embed_tokens_fp16.npy", np.zeros((vocab, 5120), dtype=np.float16))

            cdir = root / "coreai"
            cdir.mkdir()
            man = _make_aliased_manifest((8192, 16384, 32768, 65536))
            for ch in man["chunks"]:
                ch["entries"] = [e for e in ch["entries"] if not e.startswith(("ffn_", "mix_"))]
                ch["alias"] = {k: v for k, v in ch["alias"].items() if k in ch["entries"]}
            (cdir / "manifest.json").write_text(json.dumps(man))
            for fname in dict.fromkeys(c["file"] for c in man["chunks"]):
                (cdir / fname).mkdir()
                (cdir / fname / "main.mlirb").write_bytes(b"pkg")
            (cdir / "head_T8.aimodel").mkdir()
            (cdir / "head_T8.aimodel" / "main.mlirb").write_bytes(b"head")

            ddir = root / "drafter"
            ddir.mkdir()
            (ddir / "dflash2_lut4_gptq_nohead.aimodel").mkdir()
            (ddir / "dflash2_lut4_gptq_nohead.aimodel" / "main.mlirb").write_bytes(b"draft")
            (ddir / "dflash2_lut4_gptq_nohead.json").write_text(json.dumps({
                "W": 2048, "T": 8, "R": 8, "RP": 64,
                "target_export": "bonsai25_g4_8_loftq400_s260",
                "head_export": None,
                "entries": {"draft": {"outputs": ["hidden", "hp"]}, "ctx64": {"outputs": []}},
            }))
            (ddir / "config.json").write_text(json.dumps({
                "num_hidden_layers": 5, "num_target_layers": 64, "hidden_size": 5120,
                "vocab_size": vocab, "head_dim": 128, "num_key_value_heads": 8, "sliding_window": 2048,
                "dflash_config": {"block_size": 8, "selector_rank": 256, "target_layer_ids": [5, 19, 33, 47, 61]},
            }))
            np.save(ddir / "head_normw_fp16.npy", np.ones((5120,), dtype=np.float16))
            _make_selector(ddir / "selector.safetensors", vocab=vocab, rank=256)

            args = argparse.Namespace(
                bundle=root,
                model_id="prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit",
                model_revision="aa432fd0e17612f6684e728d4d3c42b6656bcabb",
                plain=False,
            )
            self.assertEqual(hf_release.make_manifest(args), 0)
            m = hf_release.load_manifest(root)
            self.assertIsNone(m["drafter"]["head_export"])
            self.assertEqual(m["drafter"]["model"], "dflash2_lut4_gptq_nohead.aimodel")
            self.assertTrue(any(f["path"] == "BONSAI_SOURCE.json" for f in m["files"]))
            res = hf_release.verify(root, m, "coreai")
            self.assertGreater(res["verified_files"], 10)


if __name__ == "__main__":
    unittest.main()
