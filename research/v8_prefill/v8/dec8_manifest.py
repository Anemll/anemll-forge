"""manifest.json for the 8-layer decode-split build (build_dec8_chunk.py) from the served v8_shared2 manifest: one chunk
per 8-layer package (layers, entries, gdn_j / att_j / taps over the 8 layers, numerics), plus "groups" (the two 4-layer
target groups: layers, gdn_j, att_j, taps, canonical -> physical entry names) and "split" (dva / dvba / dvb io).
Only the packages exported so far are listed (the compile runs while the rest export).
    python dec8_manifest.py BUILD_DIR [BASE_BUILD_DIR]"""
import json, os, sys
from pathlib import Path

out = Path(sys.argv[1])
base_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "/Volumes/SSD4TB/anemll-forge-research/v8_shared2")
base = json.loads((base_dir / "manifest.json").read_text())
by_layers = {tuple(c["layers"]): c for c in base["chunks"]}
chunks = []
ctxs_override = None
kv_seg_override = None
for p in sorted(out.glob("chunk_L*.aimodel.info.json")):
    i = json.loads(p.read_text())
    gs = []
    for g in i["groups"]:
        b = by_layers[tuple(g["layers"])]
        assert (g["gdn_j"], g["att_j"], g["taps"]) == (b["gdn_j"], b["att_j"], b["taps"]), (p.name, g, b["file"])
        gs.append(b)
    num = dict(gs[0]["numerics"])
    if "numerics" in i:
        num.update(i["numerics"])
    if "ctxs" in i:
        ctxs_override = i["ctxs"]
    if "kv_seg" in i:
        kv_seg_override = i["kv_seg"]
    ectx = [ctxs_override, ctxs_override] if ctxs_override else gs[0].get("entries_ctx")
    chunks.append({"file": i["file"], "layers": i["layers"], "entries": i["entries"],
                   "gdn_j": gs[0]["gdn_j"] + [j + 4 for j in gs[1]["gdn_j"]], "att_j": [3, 7],
                   "taps": gs[0]["taps"] + gs[1]["taps"], "mb": i["mb"], "numerics": num,
                   "entries_ctx": ectx, "groups": i["groups"], "split": i["split"],
                   "y_prev_tap": i["y_prev_tap"]})
m = dict(base)
m["chunks"] = chunks
if ctxs_override:
    m["ctxs"] = list(ctxs_override)
    m["pctxs"] = list(ctxs_override)
    m["ptp"] = {str(c): m["ptp"].get(str(c), m.get("TP", 64)) for c in ctxs_override}
    m["kv_len"] = {str(c): c for c in ctxs_override}
    m["pkv_len"] = {str(c): c for c in ctxs_override}
if kv_seg_override:
    m["kv_seg"] = list(kv_seg_override)
if os.environ.get("EXPORT_DIR"):
    m["export"] = os.environ["EXPORT_DIR"]
if os.environ.get("HEAD_FILE"):
    hf = Path(os.environ["HEAD_FILE"])
    m["head"] = {"file": str(hf), "mb": round(hf.stat().st_size / 1e6) if hf.exists() else 0}
elif (out / "head_T8.aimodel").exists():
    hf = out / "head_T8.aimodel"
    m["head"] = {"file": "head_T8.aimodel", "mb": round(hf.stat().st_size / 1e6)}
m["dec8"] = {"from": str(base_dir), "note": "8-layer packages: two target groups each (g0_ / g1_ entries) + the V8 "
             "entries + the decode-verify split dva / dvba / dvb (no KV inputs: one program for every context)"}
(out / "manifest.json").write_text(json.dumps(m, indent=1))
print(f"manifest: {len(chunks)} packages ({sum(c['layers'][1] - c['layers'][0] + 1 for c in chunks)} layers), head={m['head']['file']}")
