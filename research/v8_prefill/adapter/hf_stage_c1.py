"""Stage Forge C1 (30 Nov 2026) for the Hugging Face repo anemll/anemll-forge-qwen3.8-27B-96K-C1 (private first).
Local only: no upload. One repo for both runtimes, because both run the SAME Core AI packages: the 8-layer tree build
v8_dec8ts_c1 carries the ANE-only target entries (8-row verify and 64-row prefill, 8K-96K) next to its V8 entries.
  ANE + GPU (hybrid): this branch (v8-gpu-ane-prefill), code/ snapshot + hf/agent_deploy.sh VARIANT=c1.
  ANE only: the main branch's runtime (scripts/qwen38_server.sh; forge.py compile --ctx derives a target-only copy).
Layout like hf_stage_sa.py: real directories with a symlink per file (the upload follows the links), path-stripped
manifests (and the stale "export" label of the tree build set to the C1 export), the GPU-table kit packed
(gpu_tables_kit.py pack), the Job B drafter with the upstream drafter LICENSE / NOTICE / DFLASH2_SOURCE.json, model files,
c1/C1_SOURCE.json (adapter, Job C fusion, Job B drafter, export digests), the card hf/README_c1.md (COMMIT, MAIN_COMMIT
filled in), DEPLOY.md and AGENTS.md from the snapshot, NOTICE and MODIFICATIONS.md with the C1 sections.
    python3 hf_stage_c1.py COMMIT MAIN_COMMIT [--no-kit]"""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

COMMIT, MAIN_COMMIT = sys.argv[1], sys.argv[2]
R = Path("/Volumes/SSD4TB/anemll-forge-research")
S = R / "hf_stage_96k_c1"
BASE = R / "hf_stage_v8_96k"
B = R / "v8_dec8ts_c1"
WT = R / "v8_dec8ts_c1_w"
EXPORT = R / "exports/release_vq3pA_c1"
FACTORS = R / "adapters/c1_bundle/factors_C1.tar"
SA_SOURCE = R / "hf_stage_v8_96k_sa/adapter/ADAPTER_SOURCE.json"
AD = R / "adapters/qwen38-27b-super-adapter"
HEAD = R / "coreai_seg2/release_vq3pA_mixh_s600_k1_mat_kv8/head_T8.aimodel"
M192 = Path("/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K")
DRAFT = M192 / "drafter/c1_jobB_gptq"
DRAFT_BASE = M192 / "drafter/all3"   # same upstream drafter lineage: its LICENSE, NOTICE, DFLASH2_SOURCE.json
REPO = Path(__file__).resolve().parents[3]
OUT = S / "coreai/m6-96k-dec8ts-c1"


def link(dst: Path, src: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def mirror(src: Path, dst: Path):
    n = 0
    for root, _, files in os.walk(src, followlinks=True):
        r = Path(root)
        for f in files:
            link(dst / r.relative_to(src) / f, r / f)
            n += 1
    return n


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


S.mkdir(parents=True, exist_ok=True)
files = 0
for pkg in sorted(B.glob("chunk_L*.aimodel")):
    files += mirror(pkg, OUT / pkg.name)
    info = B / (pkg.name + ".info.json")
    if info.exists():
        link(OUT / info.name, info); files += 1
files += mirror(HEAD, OUT / HEAD.name)
for name in ("manifest.json", "manifest_files.json"):
    m = json.loads((B / name).read_text())
    m["export"] = EXPORT.name   # the tree build's manifest carried the release export's name (copied template)
    m["head"]["file"] = HEAD.name
    for k in ("v8_shared", "dec8"):
        if isinstance(m.get(k), dict) and str(m[k].get("from", "")).startswith("/"):
            m[k]["from"] = Path(m[k]["from"]).name
    s = json.dumps(m, indent=1)
    assert '"/' not in s, f"absolute path left in {name}"
    (OUT / name).write_text(s); files += 1
print(f"build: {files} files in {OUT}", flush=True)

if "--no-kit" not in sys.argv:
    kit = S / "gpu/w_dec8ts_c1"
    if kit.exists():
        shutil.rmtree(kit)
    subprocess.run([sys.executable, str(REPO / "research/v8_prefill/pipe/gpu_tables_kit.py"), "pack", str(WT), str(B), str(kit)],
                   check=True)

dd = S / "drafter/c1_jobB_gptq"
print("drafter", mirror(DRAFT, dd), "files")
for name in ("LICENSE", "NOTICE", "DFLASH2_SOURCE.json"):
    link(dd / name, DRAFT_BASE / name)
print("model", mirror(BASE / "model", S / "model"), "files")
for name in ("LICENSE", "QWEN_SOURCE.json", "config.json"):
    link(S / name, BASE / name)

c1 = S / "c1"
c1.mkdir(exist_ok=True)
shutil.copy(AD / "adapter_config.json", c1 / "adapter_config.json")
up = json.loads(SA_SOURCE.read_text())["upstream_adapter"]
sums = (EXPORT / "SHA256SUMS").read_bytes()
(c1 / "C1_SOURCE.json").write_text(json.dumps({
    "upstream_adapter": up,
    "base_weights": {"export": "release_vq3pA_mixh_s600_k1_mat", "note": "ANEMLL Forge release 0.2: 3-bit vector-LUT MLPs, "
                     "4-bit vector-LUT token mixers with rank-64 fp16 low-rank corrections, online Hadamard rotations"},
    "fusion": {"job": "Job C, arm C1 (Colab G4/A100, 25-26 Nov 2026)",
               "method": "distillation of only the fp16 low-rank correction factors against the BF16 base with the "
                         "unmerged PEFT super-adapter as teacher; the 3-bit codes, LUTs and row scales are frozen and "
                         "byte-identical to release 0.2",
               "ranks": {"attention q/k/v/o": 64, "MLP gate/up/down": 32, "Gated DeltaNet projections": "unchanged (64)"},
               "metric": {"held_out_kl_to_adapter_teacher": 0.360440,
                          "note": "C3 (LUTs and scales also trained) reached 0.349711 but was not exported; C1 is the "
                                  "released arm"},
               "factors_tar_sha256": sha256(FACTORS)},
    "export": {"name": EXPORT.name, "files": len(sums.decode().splitlines()),
               "SHA256SUMS_sha256": hashlib.sha256(sums).hexdigest()},
    "drafter": {"name": "c1_jobB_gptq", "job": "Job B: DFlash2 drafter re-distilled on the super-adapter target's "
                "features (agent traces, mostly SWE-smith tasks), LUT4 with GPTQ",
                "body_only": True, "uses_target_head": True},
    "redistributed": "converted factors only (inside the Core AI packages and the GPU tables); the upstream adapter "
                     "weights are not included"}, indent=1))

code = S / "code/anemll-forge"
if code.exists():
    shutil.rmtree(code)
code.mkdir(parents=True)
arch = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", COMMIT], capture_output=True, check=True).stdout
subprocess.run(["tar", "-x", "-C", str(code)], input=arch, check=True)
H = code / "research/v8_prefill/hf"
card = (H / "README_c1.md").read_text().replace("MAIN_COMMIT", MAIN_COMMIT[:7]).replace("COMMIT", COMMIT[:7])
assert "COMMIT" not in card
(S / "README.md").write_text(card)
for name in ("DEPLOY.md", "AGENTS.md"):
    shutil.copy(H / name, S / name)
A = code / "research/v8_prefill/adapter"
(S / "NOTICE").write_text((BASE / "NOTICE").read_text() + "\n" + (A / "NOTICE_C1.txt").read_text())
(S / "MODIFICATIONS.md").write_text((BASE / "MODIFICATIONS.md").read_text().rstrip() + "\n\n"
                                    + (A / "MODIFICATIONS_C1.md").read_text())
print(f"code snapshot {COMMIT[:7]}: {sum(1 for _ in code.rglob('*') if _.is_file())} files; card, DEPLOY, AGENTS, NOTICE, "
      f"MODIFICATIONS, c1/ written -> {S}")
