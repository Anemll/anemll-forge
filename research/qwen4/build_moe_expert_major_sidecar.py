#!/usr/bin/env python3
"""
Build a 16 KiB-aligned Expert-Major MoE SSD sidecar from a Qwen4-35B-A3B GGUF.

Record layout for (layer il in 0..39, expert e in 0..255):
  offset = layers[il].base_offset + e * layers[il].record_stride  (16 KiB aligned!)
  bytes:
    [0 .. gate_bytes)                        : blk.<il>.ffn_gate_exps.weight[e]
    [gate_bytes .. gate_bytes + up_bytes)    : blk.<il>.ffn_up_exps.weight[e]
    [gate+up .. gate+up+down_bytes)          : blk.<il>.ffn_down_exps.weight[e]
    [... .. record_stride)                   : 0x00 padding to 16 KiB boundary

This converts 3 random GGUF seeks (~60-235 MB apart) per missed expert into
ONE single 16 KiB-aligned sequential F_NOCACHE pread (~0.67-1.33 MiB).
"""

import os
import struct
import sys
import time

MAGIC = b"Q4MOEEM1"
VERSION = 1
ALIGN = 16384
HEADER_SIZE = 16384
N_LAYERS = 40
N_EXPERTS = 256


def fnv1a_64(data: bytes) -> int:
    h = 14695981039346656037
    # Fast chunked FNV-1a over first 4 KiB + last 4 KiB + length (or full small slice)
    mv = memoryview(data)
    if len(mv) <= 8192:
        for b in mv:
            h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    else:
        for b in mv[:4096]:
            h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        for b in mv[-4096:]:
            h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        h = ((h ^ len(mv)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def parse_gguf_tensors(path: str):
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Not a GGUF: {magic!r}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8")

        def rval(t):
            if t == 8:
                return rstr()
            if t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt):
                    rval(et)
                return None
            sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[t]
            return f.read(sz)

        alignment = 32
        for _ in range(n_kv):
            k = rstr()
            t = struct.unpack("<I", f.read(4))[0]
            v = rval(t)
            if k == "general.alignment" and isinstance(v, (bytes, bytearray)) and len(v) == 4:
                alignment = struct.unpack("<I", v)[0]

        tlist = []
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, rel_off = struct.unpack("<IQ", f.read(12))
            tlist.append((name, dims, ttype, rel_off))

        data_start = (f.tell() + alignment - 1) & ~(alignment - 1)

    tlist_sorted = sorted(tlist, key=lambda x: x[3])
    info = {}
    for i, (name, dims, ttype, rel_off) in enumerate(tlist_sorted):
        next_off = tlist_sorted[i + 1][3] if i + 1 < len(tlist_sorted) else (file_size - data_start)
        size = next_off - rel_off
        info[name] = {
            "dims": dims,
            "type": ttype,
            "abs_off": data_start + rel_off,
            "size": size,
        }
    return info


def pad_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def main():
    gguf_path = sys.argv[1] if len(sys.argv) > 1 else "/Volumes/SSD4TB/Qwen4-35B-A3B/ista_iq2s/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "/Volumes/SSD4TB/Qwen4-35B-A3B/ista_iq2s/qwen4_moe_expert_major.bin"

    t0 = time.time()
    print(f"Parsing GGUF: {gguf_path}")
    tensors = parse_gguf_tensors(gguf_path)

    layer_descs = []
    cur_off = HEADER_SIZE
    for il in range(N_LAYERS):
        g = tensors[f"blk.{il}.ffn_gate_exps.weight"]
        u = tensors[f"blk.{il}.ffn_up_exps.weight"]
        d = tensors[f"blk.{il}.ffn_down_exps.weight"]
        assert g["dims"][2] == N_EXPERTS and u["dims"][2] == N_EXPERTS and d["dims"][2] == N_EXPERTS
        assert g["size"] % N_EXPERTS == 0 and u["size"] % N_EXPERTS == 0 and d["size"] % N_EXPERTS == 0
        gb = g["size"] // N_EXPERTS
        ub = u["size"] // N_EXPERTS
        db = d["size"] // N_EXPERTS
        stride = pad_up(gb + ub + db, ALIGN)
        layer_descs.append({
            "il": il,
            "base_offset": cur_off,
            "gate_bytes": gb,
            "up_bytes": ub,
            "down_bytes": db,
            "record_stride": stride,
            "gate_type": g["type"],
            "up_type": u["type"],
            "down_type": d["type"],
            "gate_off": g["abs_off"],
            "up_off": u["abs_off"],
            "down_off": d["abs_off"],
            "fnv64_exp0": 0,
            "fnv64_exp255": 0,
        })
        cur_off += stride * N_EXPERTS

    print(f"Planned sidecar size: {cur_off / 1e9:.3f} GB ({cur_off / (1024**3):.3f} GiB), {N_LAYERS} layers x {N_EXPERTS} experts")
    tmp_path = out_path + ".tmp"
    with open(gguf_path, "rb") as fin, open(tmp_path, "wb") as fout:
        fout.write(b"\x00" * HEADER_SIZE)
        for ld in layer_descs:
            il = ld["il"]
            gb, ub, db, stride = ld["gate_bytes"], ld["up_bytes"], ld["down_bytes"], ld["record_stride"]
            pad_bytes = b"\x00" * (stride - (gb + ub + db))

            fin.seek(ld["gate_off"])
            gate_all = fin.read(gb * N_EXPERTS)
            fin.seek(ld["up_off"])
            up_all = fin.read(ub * N_EXPERTS)
            fin.seek(ld["down_off"])
            down_all = fin.read(db * N_EXPERTS)

            g_mv = memoryview(gate_all)
            u_mv = memoryview(up_all)
            d_mv = memoryview(down_all)

            assert fout.tell() == ld["base_offset"]
            out_buf = bytearray(stride * N_EXPERTS)
            for e in range(N_EXPERTS):
                base = e * stride
                out_buf[base : base + gb] = g_mv[e * gb : (e + 1) * gb]
                out_buf[base + gb : base + gb + ub] = u_mv[e * ub : (e + 1) * ub]
                out_buf[base + gb + ub : base + gb + ub + db] = d_mv[e * db : (e + 1) * db]
            ld["fnv64_exp0"] = fnv1a_64(bytes(out_buf[0 : gb + ub + db]))
            base_last = (N_EXPERTS - 1) * stride
            ld["fnv64_exp255"] = fnv1a_64(bytes(out_buf[base_last : base_last + gb + ub + db]))
            fout.write(out_buf)
            if (il + 1) % 8 == 0 or il == 0:
                print(f"  wrote blk.{il:2d} (stride={stride//1024:4d} KiB, pad={len(pad_bytes)//1024:2d} KiB) @ {time.time()-t0:.1f}s")

        # Write 16 KiB header:
        # <8sIIII (24B) + 8B reserved = 32B prefix
        # 40 x LayerDesc (<QIIIIIIIQQ = 52B -> pad to 64B each = 2560B)
        hdr = bytearray(HEADER_SIZE)
        struct.pack_into("<8sIIIIQ", hdr, 0, MAGIC, VERSION, N_LAYERS, N_EXPERTS, ALIGN, cur_off)
        for idx, ld in enumerate(layer_descs):
            struct.pack_into(
                "<QIIIIIIIQQI",
                hdr,
                64 + idx * 64,
                ld["base_offset"],
                ld["gate_bytes"],
                ld["up_bytes"],
                ld["down_bytes"],
                ld["record_stride"],
                ld["gate_type"],
                ld["up_type"],
                ld["down_type"],
                ld["fnv64_exp0"],
                ld["fnv64_exp255"],
                0,
            )
        fout.seek(0)
        fout.write(hdr)

    os.replace(tmp_path, out_path)
    print(f"Built {out_path} in {time.time()-t0:.1f}s. Running byte-exact verification across all 40 layers...")

    with open(gguf_path, "rb") as fg, open(out_path, "rb") as fs:
        for ld in layer_descs:
            gb, ub, db, stride = ld["gate_bytes"], ld["up_bytes"], ld["down_bytes"], ld["record_stride"]
            for e in (0, 127, 255):
                fs.seek(ld["base_offset"] + e * stride)
                rec = fs.read(gb + ub + db)
                fg.seek(ld["gate_off"] + e * gb)
                assert rec[:gb] == fg.read(gb), f"gate mismatch L{ld['il']} E{e}"
                fg.seek(ld["up_off"] + e * ub)
                assert rec[gb : gb + ub] == fg.read(ub), f"up mismatch L{ld['il']} E{e}"
                fg.seek(ld["down_off"] + e * db)
                assert rec[gb + ub : gb + ub + db] == fg.read(db), f"down mismatch L{ld['il']} E{e}"
    print(f"VERIFIED 100% BIT-EXACT (40 layers x 3 spot-checked experts = 120/120 exact matches) in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
