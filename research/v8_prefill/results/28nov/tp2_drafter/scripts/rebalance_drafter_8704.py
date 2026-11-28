#!/usr/bin/env python3
"""Create balanced 8704/8704 TP2 drafter weights from existing 8192/9216 drafter_tp2/{tp0,tp1}.
Verifies bit-exact equivalence (max_diff == 0.0) of the full 17,408-channel FFN matrices!"""
import os
import shutil
from pathlib import Path
import numpy as np

SRC = Path("/Users/anemll/tp2deploy/drafter_tp2")
DST = Path("/Users/anemll/tp2deploy/drafter_tp2_bal")

if DST.exists():
    shutil.rmtree(DST)

for rk in ("tp0", "tp1"):
    (DST / rk).mkdir(parents=True)
    # Copy top-level files
    for p in (SRC / rk).iterdir():
        if p.is_file():
            shutil.copy2(p, DST / rk / p.name)
    for l in range(5):
        (DST / rk / f"L{l}").mkdir()
        for p in (SRC / rk / f"L{l}").iterdir():
            if p.name.startswith(("gate.", "up.", "down.")):
                continue
            shutil.copy2(p, DST / rk / f"L{l}" / p.name)

# Re-shard gate (O x 5120), up (O x 5120), down (5120 x K) from 8192/9216 -> 8704/8704
# Move first 512 channels (= 16 tiles of 32) from tp1 to end of tp0!
# Layout of .lut4t32: shape [O/32, K/32, 32, 16] uint8 (each [32x32] tile = 512 bytes = 32 uint4s!)
MOVE_TILES = 512 // 32  # 16
for l in range(5):
    d0s, d1s = SRC / "tp0" / f"L{l}", SRC / "tp1" / f"L{l}"
    d0d, d1d = DST / "tp0" / f"L{l}", DST / "tp1" / f"L{l}"

    for proj in ("gate", "up"):
        # lut is identical
        shutil.copy2(d0s / f"{proj}.lut", d0d / f"{proj}.lut")
        shutil.copy2(d1s / f"{proj}.lut", d1d / f"{proj}.lut")
        # scale: fp16 [8192] and [9216] -> [8704] and [8704]
        s0 = np.fromfile(d0s / f"{proj}.scale", dtype=np.float16)
        s1 = np.fromfile(d1s / f"{proj}.scale", dtype=np.float16)
        assert s0.size == 8192 and s1.size == 9216
        s_full = np.concatenate([s0, s1])
        s_full[:8704].tofile(d0d / f"{proj}.scale")
        s_full[8704:].tofile(d1d / f"{proj}.scale")
        # idx: [O/32, 5120/32, 512] uint8 -> concat along axis 0 (O/32)
        nK32 = 5120 // 32
        w0 = np.fromfile(d0s / f"{proj}.lut4t32", dtype=np.uint8).reshape(8192 // 32, nK32, 512)
        w1 = np.fromfile(d1s / f"{proj}.lut4t32", dtype=np.uint8).reshape(9216 // 32, nK32, 512)
        w_full = np.concatenate([w0, w1], axis=0)
        assert w_full.shape == (17408 // 32, nK32, 512)
        np.ascontiguousarray(w_full[:8704 // 32]).tofile(d0d / f"{proj}.lut4t32")
        np.ascontiguousarray(w_full[8704 // 32:]).tofile(d1d / f"{proj}.lut4t32")
        # Verify exact round-trip
        r0 = np.fromfile(d0d / f"{proj}.lut4t32", dtype=np.uint8).reshape(8704 // 32, nK32, 512)
        r1 = np.fromfile(d1d / f"{proj}.lut4t32", dtype=np.uint8).reshape(8704 // 32, nK32, 512)
        assert np.array_equal(np.concatenate([r0, r1], axis=0), w_full)

    # down: O=5120 (160 tiles), K=8192/9216 -> concat along axis 1 (K/32)!
    shutil.copy2(d0s / "down.lut", d0d / "down.lut")
    shutil.copy2(d1s / "down.lut", d1d / "down.lut")
    shutil.copy2(d0s / "down.scale", d0d / "down.scale")
    shutil.copy2(d1s / "down.scale", d1d / "down.scale")
    nO32 = 5120 // 32
    d0 = np.fromfile(d0s / "down.lut4t32", dtype=np.uint8).reshape(nO32, 8192 // 32, 512)
    d1 = np.fromfile(d1s / "down.lut4t32", dtype=np.uint8).reshape(nO32, 9216 // 32, 512)
    d_full = np.concatenate([d0, d1], axis=1)
    assert d_full.shape == (nO32, 17408 // 32, 512)
    np.ascontiguousarray(d_full[:, :8704 // 32, :]).tofile(d0d / "down.lut4t32")
    np.ascontiguousarray(d_full[:, 8704 // 32:, :]).tofile(d1d / "down.lut4t32")
    rd0 = np.fromfile(d0d / "down.lut4t32", dtype=np.uint8).reshape(nO32, 8704 // 32, 512)
    rd1 = np.fromfile(d1d / "down.lut4t32", dtype=np.uint8).reshape(nO32, 8704 // 32, 512)
    assert np.array_equal(np.concatenate([rd0, rd1], axis=1), d_full)

shutil.copy2(SRC / "golden_ref.npz", DST / "golden_ref.npz")
print("SUCCESS: Built bit-exact balanced 8704/8704 drafter at", DST)
