"""Bonsai-2 / Bonsai-2.5 builder paths on the host (FP32 torch): explicit rotation signs from an export's
rotation_signs.safetensors (qwen38_ane_model.rotation_signs), the Hadamard module against Prism's transform
(x D) H / 32, and the LM head with a vector LUT along the vocabulary plus an online input rotation, split into
parts that are not a multiple of the vector length. No Core AI, ANE or model weights; skipped without torch or
the model config the builder reads at import."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
    from safetensors.numpy import save_file
except ImportError:  # pragma: no cover
    torch = None

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(os.path.expanduser(os.environ.get("MODEL", "~/Models/Qwen3.8-27B"))) / "config.json"
Bld = None
if torch is not None and CONFIG.exists():
    sys.path.insert(0, str(ROOT / "coreai"))
    sys.path.insert(0, str(ROOT / "scripts"))
    import qwen38_coreai_build as Bld  # noqa: E402
    import bonsai_coreai_prep as Prep  # noqa: E402


class Ck:
    def __init__(self, hid):
        self.hid = hid

    def get(self, name):
        assert name == "model.language_model.norm.weight"
        return torch.from_numpy(np.random.default_rng(1).normal(0, 0.1, self.hid).astype(np.float32))


@unittest.skipIf(Bld is None, "needs torch and the model config")
class BonsaiRotation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = (Bld.M.EXPORT_DIR, Bld.M._SIGNS, Bld.CFG, Bld.hid)
        Bld.M.EXPORT_DIR, Bld.M._SIGNS = Path(self.tmp.name), None

    def tearDown(self):
        Bld.M.EXPORT_DIR, Bld.M._SIGNS, Bld.CFG, Bld.hid = self.saved
        self.tmp.cleanup()

    def signs(self, n, seed=905120):
        s = np.random.default_rng(7).choice([-1.0, 1.0], n).astype(np.float32)
        save_file({f"seed_{seed}": s}, str(Path(self.tmp.name) / "rotation_signs.safetensors"))
        return s

    def test_explicit_and_seeded_signs(self):
        s = self.signs(2048)
        np.testing.assert_array_equal(Bld.M.rotation_signs(905120, 2048), s)
        np.testing.assert_array_equal(Bld.M.rotation_signs(3001, 2048), np.random.default_rng(3001).choice([-1.0, 1.0], 2048))
        with self.assertRaises(ValueError):
            Bld.M.rotation_signs(905120, 1024)

    def test_hadamard_is_prisms_transform(self):
        s = self.signs(2048)
        x = np.random.default_rng(0).normal(size=(2048, 8))
        y = Bld.Hadamard(2048, 905120).float()(torch.from_numpy(x.reshape(1, 2048, 1, 8)).float())
        ref = Prep.wht(x.T * s).T                                   # (x D) H / 32 per 1024 block
        np.testing.assert_allclose(y.double().numpy().reshape(2048, 8), ref, rtol=0, atol=1e-5)

    def test_vector_lut_head_with_rotation(self):
        hid, vocab, T = 2048, 70, 8                                  # 8 parts of 70 rows: steps rounded to whole pairs
        Bld.CFG, Bld.hid = dict(Bld.CFG, vocab_size=vocab), hid
        s = self.signs(hid)
        rng = np.random.default_rng(2)
        lut = rng.normal(0, 1, (16, 2)).astype(np.float16)
        idx = rng.integers(0, 16, (vocab // 2, hid)).astype(np.uint8)
        scale = rng.uniform(0.5, 1.5, vocab).astype(np.float16)
        save_file({"lm_head.lut": lut, "lm_head.idx": idx, "lm_head.scale": scale},
                  str(Path(self.tmp.name) / "lm_head.safetensors"),
                  metadata={"basis": "online", "seed_in": "905120", "block": "1024"})
        ck = Ck(hid)
        head = Bld.Head(ck, T=T).float()
        self.assertEqual(sum(p.conv.weight.shape[0] for p in head.parts), vocab)
        x = rng.normal(size=(hid, T))
        out = head(torch.from_numpy(x.reshape(1, hid, 1, T)).float()).double().numpy()  # (T, vocab)
        w = 1 + ck.get("model.language_model.norm.weight").double().numpy()
        hn = x / np.sqrt((x * x).mean(0, keepdims=True) + Bld.EPS) * w[:, None]
        ref = (Prep.deq(lut, idx, scale) @ Prep.wht(hn.T * s).T).T
        np.testing.assert_allclose(out, ref, rtol=2e-4, atol=2e-3 * np.abs(ref).max())

    def test_drafter_head_matches_target_head(self):
        import dflash2_coreai_build as D
        hid, vocab, T = 2048, 70, 7                                  # the drafter's logits rows 1..7
        s = self.signs(hid)
        rng = np.random.default_rng(3)
        path = Path(self.tmp.name) / "lm_head.safetensors"
        x = rng.normal(size=(hid, T))
        run = lambda rin, parts: torch.cat([p((rin(xt) if rin is not None else xt)).reshape(-1, T).transpose(0, 1)  # noqa: E731
                                            for p in parts.float()], 1).double().numpy()
        xt = torch.from_numpy(x.reshape(1, hid, 1, T)).float()
        for cd, meta in ((2, {"basis": "online", "seed_in": "905120", "block": "1024"}), (1, {})):  # Bonsai, release
            lut = rng.normal(0, 1, (16, cd)).astype(np.float16)
            idx = rng.integers(0, 16, (vocab // cd, hid)).astype(np.uint8)
            scale = rng.uniform(0.5, 1.5, vocab).astype(np.float16)
            save_file({"lm_head.lut": lut, "lm_head.idx": idx, "lm_head.scale": scale}, str(path), metadata=meta)
            rin, parts = D.draft_head(path, parts=8)
            self.assertEqual(rin is not None, cd == 2)
            self.assertEqual(sum(p.conv.weight.shape[0] for p in parts), vocab)
            rin = rin.float() if rin is not None else None
            ref = (Prep.deq(lut, idx, scale) @ (Prep.wht(x.T * s).T if cd == 2 else x)).T
            np.testing.assert_allclose(run(rin, parts), ref, rtol=2e-4, atol=2e-3 * np.abs(ref).max())
        save_file({"lm_head.lut": lut, "lm_head.idx": idx, "lm_head.scale": scale}, str(path),
                  metadata={"basis": "online", "seed_in": "905120"})
        Bld.M.EXPORT_DIR = Path(self.tmp.name) / "elsewhere"         # signs would come from another export
        with self.assertRaises(SystemExit):
            D.draft_head(path, parts=8)


if __name__ == "__main__":
    unittest.main()
