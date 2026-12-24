#!/usr/bin/env python3
"""Reproducible A/B pack for the v0.2.6 candidates against released v0.2.5. Start with README.md.

  python3 ab_pack.py selftest                    comparer controls, no app needed
  python3 ab_pack.py preflight                   read-only machine check
  python3 ab_pack.py build    --out DIR          builds both apps into DIR
  python3 ab_pack.py verify   --out DIR          correctness
  python3 ab_pack.py bench    --out DIR          decode timing (add --suite prefill, --rounds N)
  python3 ab_pack.py margins  --out DIR          optional draft stop-margin sweep on the released app
  python3 ab_pack.py report   --out DIR          report.md and results.json, home paths removed
  python3 ab_pack.py short    --out DIR          build, short correctness, 4 decode rounds, report (--minutes limits it)

Python 3.9 standard library only. Installs nothing, never uses sudo, never changes power settings.
"""
import argparse, array, hashlib, itertools, json, math, os, platform, re, shutil, signal, statistics, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
QWEN = HERE.parent
BASE_COMMIT = "2cddd10d9a6866db36ca75c2b5229456f161a89f"   # released v0.2.5
MODEL = {   # size in bytes; checksums are in model.sha256
    "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf": 13386391840, "Qwen4-35B-A3B-engram-IQ4_NL.gguf_file": 11520258240,
    "mtp-Qwen4-35B-A3B-Q4_K.gguf": 1578429920, "small_weights.bin": 513839744, "small_weights_manifest.json": 50707,
    "draft_head_q4_0_73k.bin": 84934656,   # not downloaded: the app writes it the first time it loads the model
}
ROW = 2048                       # values per output-head input row
VOCAB = 248320

# Add a new candidate here. `active` must appear in the log, or the launch counts as failed.
OFF_ENV = {
    "Q4H_CONTEXT_COPY": "0", "Q4H_PF_LAST_TRIM": "0",
    "Q4H_PF_ROUTER_FAST": "0", "Q4H_PF_GDN_FAST": "0",
    "Q4H_PF_SHEXP_GATE_FAST": "0", "Q4H_PF_MHC_FAST": "0",
    "Q4H_DEC_H1_FAST": "0", "Q4H_DEC_H1_SCAN256": "0", "Q4H_DEC_RTG_FAST": "0",
    "Q4H_DEC_SCHED_FAST": "0", "Q4H_DEC_EH_FAST": "0", "Q4H_DEC_HC_HEAD_FAST": "0",
    "Q4H_DEC_SHEXP_FOLD": "0", "Q4H_DEC_MTP_MOE_FAST": "0", "Q4H_DEC_MOE_REG": "0",
    "Q4H_WIDE_SPREAD": "0", "Q4H_QSA_QK_LANES": "0",
}
COPY = {"Q4H_CONTEXT_COPY": "1", "Q4H_CONTEXT_COPY_SHORT_MATCH": "0"}
TRIM = {"Q4H_PF_LAST_TRIM": "3"}
KERNELS = {"Q4H_PF_ROUTER_FAST": "2", "Q4H_PF_GDN_FAST": "1"}
EXACT4 = {**KERNELS, "Q4H_PF_SHEXP_GATE_FAST": "2", "Q4H_PF_MHC_FAST": "1"}
DECODE_OPT = {
    "Q4H_DEC_H1_FAST": "1", "Q4H_DEC_H1_SCAN256": "1", "Q4H_DEC_RTG_FAST": "1",
    "Q4H_DEC_SCHED_FAST": "1", "Q4H_DEC_EH_FAST": "1", "Q4H_DEC_HC_HEAD_FAST": "0",
    "Q4H_DEC_SHEXP_FOLD": "2", "Q4H_DEC_MTP_MOE_FAST": "1", "Q4H_DEC_MOE_REG": "1",
}
WIDE_SPREAD = {"Q4H_WIDE_SPREAD": "1"}
ACTIVE = {
    "copy": r"\[q4h_m4\] context copy: \d+ of \d+ cycles",
    "trim39": r"\[q4h_m4\] layer-39 trim: full layer on \d+ of \d+",
    "kernels": r"\[q4h_m4\] v026 prefill kernels: router=2 norm_gate=1",
    "exact4": r"\[q4h_m4\] v026 exact4 prefill: shexp=2 .*mhc=1",
    "decode_opt": r"\[q4h_m4\] v026 decode_opt .*: h1=1 scan256=1 rtg=1 sched=1 eh=1 hc_head=0 shexp=2 mtpmoe=1 moereg=1",
    "wide_spread": r"\[q4h_m4\] v026 decode_opt .* ws=1 ",
}
ARMS = {
    "release":     dict(app="release",   env={},                                                   active=[]),
    "off":         dict(app="candidate", env=OFF_ENV,                                              active=[]),
    "copy":        dict(app="candidate", env={**OFF_ENV, **COPY},                                  active=["copy"]),
    "decode_opt":  dict(app="candidate", env={**OFF_ENV, **DECODE_OPT},                            active=["decode_opt"]),
    "wide_spread": dict(app="candidate", env={**OFF_ENV, **WIDE_SPREAD},                           active=["wide_spread"]),
    "decode_all":  dict(app="candidate", env={**OFF_ENV, **DECODE_OPT, **WIDE_SPREAD, **COPY},     active=["decode_opt", "wide_spread", "copy"]),
    "trim39":      dict(app="candidate", env={**OFF_ENV, **TRIM},                                  active=["trim39"]),
    "kernels":     dict(app="candidate", env={**OFF_ENV, **KERNELS},                               active=["kernels"]),
    "exact4":      dict(app="candidate", env={**OFF_ENV, **EXACT4},                                active=["kernels", "exact4"]),
    "all":         dict(app="candidate", env={**OFF_ENV, **COPY, **TRIM, **KERNELS},               active=["copy", "trim39", "kernels"]),
}
WORK = {   # name: (prompt argument, context, tokens to generate)
    "c11": ("c11", 16384, 256), "prose": ("prose", 16384, 256), "tetris": ("tetris", 16384, 256),
    "code_edit": ("file:" + str(HERE / "prompts/code_edit.txt"), 16384, 512),
    "echo": ("file:" + str(HERE / "prompts/echo.txt"), 16384, 512),
    "prefill4k": ("prefill4k", 16384, 128), "prefill16k": ("prefill16k", 24576, 128), "prefill32k": ("prefill32k", 40960, 128),
}
SUITES = {"decode": (["release", "off", "copy", "decode_opt", "wide_spread"], ["c11", "prose", "tetris", "code_edit", "echo"]),
          "prefill": (["release", "off", "trim39", "kernels", "exact4", "all"], ["prefill4k", "prefill16k", "prefill32k"])}
MARGINS = ["default", "0.6/1.4", "1.0/2.2", "1.2/2.6", "1.2/2.8", "1.4/2.8", "1.4/3.0", "1.6/3.2"]


def die(msg):
    sys.exit("STOP: " + msg)


def sh(*cmd, check=False, **kw):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, **kw)
    if check and r.returncode:
        die("%s failed:\n%s" % (" ".join(map(str, cmd)), r.stdout[-3000:]))
    return r.stdout.strip()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- machine state
def weights_dir():
    """The folder the installed app uses, including one chosen in its settings. ANEMLL_FORGE_DATA_DIR overrides it."""
    home = Path.home()
    box = home / "Library/Containers/com.anemll.forge/Data/Library"
    tries = [os.environ.get("ANEMLL_FORGE_DATA_DIR")]
    if not tries[0]:
        for domain in ("com.anemll.forge", str(box / "Preferences/com.anemll.forge.plist")):
            d = sh("defaults", "read", domain, "q4_macos_custom_weights_dir")
            tries.append(d if d.startswith("/") else None)
        tries += [home / "Library/Application Support/AnemllForge", box / "Application Support/AnemllForge"]
    for d in tries:
        if d and (Path(d).expanduser() / "small_weights.bin").is_file():
            return Path(d).expanduser()
    die("no installed Qwen4-35B weights found. Set ANEMLL_FORGE_DATA_DIR to the folder with small_weights.bin.")


def swap_mb():
    m = re.search(r"used = ([\d.]+)M", sh("sysctl", "-n", "vm.swapusage"))
    return float(m.group(1)) if m else 0.0


def pressure():
    """macOS memory pressure: 1 normal, 2 warning, 4 critical."""
    v = sh("sysctl", "-n", "kern.memorystatus_vm_pressure_level")
    return int(v) if v.isdigit() else 4


def gpu_busy():
    m = re.search(r'"Device Utilization %"=(\d+)', sh("ioreg", "-r", "-d", "1", "-w", "0", "-c", "AGXAccelerator"))
    return int(m.group(1)) if m else -1


def power_mode():
    return {"source": sh("pmset", "-g", "batt").splitlines()[0:1],
            "mode": re.findall(r"(?:powermode|lowpowermode|highpowermode)\s+\d+", sh("pmset", "-g")),
            "thermal": [l for l in sh("pmset", "-g", "therm").splitlines() if "Note" not in l]}


def host():
    chip = sh("sysctl", "-n", "machdep.cpu.brand_string")
    gpu = re.search(r'"gpu-core-count"\s*=\s*(\d+)', sh("ioreg", "-r", "-d", "1", "-w", "0", "-c", "AGXAccelerator"))
    return {"chip": chip, "model": sh("sysctl", "-n", "hw.model"), "gpu_cores": int(gpu.group(1)) if gpu else None,
            "memory_gib": int(sh("sysctl", "-n", "hw.memsize")) >> 30, "macos": platform.mac_ver()[0],
            "build": sh("sw_vers", "-buildVersion"), "xcode": sh("xcodebuild", "-version").replace("\n", " ")}


SYSTEM = re.compile(r"(WindowServer|kernel_task|launchd|mds\w*|coreaudiod|screensharingd|ScreensharingAgent|sshd\S*|ps)$")


def others(allowed, heavy=True):
    """Forge apps, builds, model servers under load and any process using most of a CPU core.
    Two samples, because a benchmark is briefly absent between launches. One look cannot prove a machine is idle:
    the operator must also confirm that no other session has work queued."""
    found = {}
    for i in range(2):
        for l in sh("ps", "-axo", "pid=,ppid=,pcpu=,comm=").splitlines():
            pid, ppid, cpu, comm = l.split(None, 3)
            name = os.path.basename(comm.strip())
            if int(pid) in allowed or os.getpid() in (int(pid), int(ppid)):
                continue
            if re.search(r"^(AnemllForge\w*|xcodebuild|swift-frontend|swiftc|clang(?!d$)\S*|metal\S*|llama-(server|bench|cli))$", name):
                found[int(pid)] = name
            elif heavy and float(cpu) >= 60 and not SYSTEM.search(name):
                found[int(pid)] = "%s at %s%% CPU" % (name, cpu)
        if i == 0:
            time.sleep(3)
    return found


def large_processes():
    """Processes holding more than 4 GB, such as an idle model server. Recorded, not blocked."""
    rows = [l.split(None, 2) for l in sh("ps", "-axo", "pid=,rss=,comm=").splitlines()]
    return ["%s (%s) %.0f GB" % (os.path.basename(c), p, int(r) / 1048576) for p, r, c in rows if int(r) > 4 << 20]


def gpu_ms(pid):
    """GPU time a process has used so far, from its open GPU clients. None if macOS does not show it."""
    text, total, seen = sh("ioreg", "-r", "-l", "-w", "0", "-c", "AGXDeviceUserClient"), 0, False
    for client in re.split(r"(?=\+-o AGXDeviceUserClient)", text):
        if re.search(r'"IOUserClientCreator" = "pid %d,' % pid, client):
            seen, total = True, total + sum(map(int, re.findall(r'"accumulatedGPUTime"=(\d+)', client)))
    return total / 1e6 if seen else None


def pre_existing(pids):
    """CPU, memory and GPU use of the processes the operator chose to leave open, measured over 2 seconds."""
    first, out = {p: gpu_ms(p) for p in pids}, {}
    if pids:
        time.sleep(2)
    for p in pids:
        row, g = sh("ps", "-o", "pcpu=,rss=,lstart=,comm=", "-p", str(p)).split(None, 2), gpu_ms(p)
        if len(row) == 3:
            out[p] = {"cpu_pct": float(row[0]), "memory_gb": round(int(row[1]) / 1048576, 2), "started_and_path": row[2], "gpu_ms_total": g,
                      "gpu_ms_in_2s": None if None in (g, first[p]) else round(g - first[p], 1)}
    return out


def not_idle(use):
    return {p: "left open but busy: %s" % u for p, u in use.items() if u["cpu_pct"] >= 5 or (u["gpu_ms_in_2s"] or 0) > 20}


def snapshot(weights):
    """Model caches and app records that a guarded run must leave alone."""
    home, out = Path.home(), {}
    lib = [home / "Library", home / "Library/Containers/com.anemll.forge/Data/Library"]
    roots = [l / "Caches" / n for l in lib for n in ("com.anemll.forge", "coreai-cache", "AnemllForge", "AnemllForgeMac")]
    roots += [l / "Preferences/com.anemll.forge.plist" for l in lib] + [weights.resolve()]
    for r in roots:
        if not r.exists():
            out[str(r)] = None
            continue
        files = [r] if r.is_file() else [Path(d) / f for d, _, fs in os.walk(r) for f in fs]
        for f in files:
            try:
                s = f.stat()
                out[str(f)] = [s.st_size, s.st_mtime_ns]
            except OSError:
                pass
    return out


def snapshot_diff(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k, "absent") != b.get(k, "absent"))


def preflight(args, quiet=False):
    h, w = host(), weights_dir()
    if "M5" not in h["chip"] and not args.other_chip:
        die("this pack targets the M5 family, found %s. Use --other-chip only for a labelled test of the pack itself." % h["chip"])
    wrong = [n for n, size in MODEL.items() if not (w / n).is_file() or (w / n).stat().st_size != size]
    head = w / "draft_head_q4_0_73k.bin"
    if wrong or not any(head.open("rb").read(4096)):
        die("model files missing or incomplete: %s. Finish the install and load the model once in the app." % (wrong or head.name))
    if h["memory_gib"] < 24:
        die("this Mac has %s GiB. The comparison needs every expert in memory: 24 GiB or more." % h["memory_gib"])
    busy = others(set(args.allow_pid))
    info = {"host": h, "draft_head_sha256": sha(head), "power": power_mode(), "swap_mb": swap_mb(), "gpu_busy_pct": [], "other_processes": busy, "allowed_pids": args.allow_pid,
            "large_processes": large_processes(), "left_open": pre_existing(args.allow_pid)}
    busy = {**busy, **not_idle(info["left_open"])}
    for _ in range(3):
        info["gpu_busy_pct"].append(gpu_busy())
        time.sleep(1)
    if not quiet:
        print(json.dumps(info, indent=1))
    if busy:
        die("other work is running: %s. Wait for it; do not stop work that is not yours." % busy)
    if min(info["gpu_busy_pct"]) > 5:
        die("the GPU is busy (%s%%). Find out what is using it first." % info["gpu_busy_pct"])
    return info


# ---------------------------------------------------------------- builds
def app_path(out, which):
    return out / which / "dd/Build/Products/Release/AnemllForgeMac.app/Contents/MacOS/AnemllForgeMac"


def shader_header(tree):
    """The embedded shader text must equal its .metal source. v0.2.5's header lacks one blank line build.sh would add."""
    d, r = tree / "research/qwen4/m6_ane", {}
    for metal, head, tag in (("q4_moe_kernels.metal", "q4_moe_kernels_src.h", "Q4MOE"),
                             ("q4_dense_kernels.metal", "q4_dense_kernels_src.h", "Q4DENSE"),
                             ("q4_i8_prefill.metal", "q4_i8_prefill_src.h", "Q4I8")):
        m, h = (d / metal).read_bytes(), (d / head).read_bytes()
        body = h[h.index(b'R"' + tag.encode() + b"(") + len(tag) + 3:h.rindex(b")" + tag.encode() + b'"')]
        r[metal] = {"metal_sha256": hashlib.sha256(m).hexdigest(), "header_sha256": hashlib.sha256(h).hexdigest(),
                    "identical_text": body.strip(b"\n") == m.strip(b"\n"), "newline_difference": body.count(b"\n") - m.count(b"\n") - 2}
        if not r[metal]["identical_text"]:
            die("%s does not match its embedded copy in %s" % (metal, tree))
    return r


def build(args):
    out = args.out
    busy = others(set(args.allow_pid))
    if busy:
        die("other work is running: %s. A build would disturb it." % busy)
    repo = Path(sh("git", "-C", str(QWEN), "rev-parse", "--show-toplevel", check=True))
    dirty = sh("git", "-C", str(repo), "status", "--porcelain", "--", "research/qwen4")
    if dirty:
        die("research/qwen4 has uncommitted changes; the build must match a commit:\n" + dirty)
    prov = {}
    for which, ref in (("release", args.baseline), ("candidate", "HEAD")):
        tree = out / which / "src"
        if tree.exists():
            die("%s already exists. Use a new --out folder." % tree)
        tree.mkdir(parents=True)
        commit = sh("git", "-C", str(repo), "rev-parse", ref + "^{commit}", check=True)
        tar = out / which / "src.tar"
        sh("git", "-C", str(repo), "archive", "-o", str(tar), commit, "research/qwen4", check=True)
        sh("tar", "-xf", str(tar), "-C", str(tree), check=True)
        prov[which] = {"commit": commit, "source_tar_sha256": sha(tar), "shaders": shader_header(tree)}
        tar.unlink()
        if which == "candidate":
            prov[which]["files_changed_from_release"] = sh("git", "-C", str(repo), "diff", "--name-only", prov["release"]["commit"], commit, "--", "research/qwen4").splitlines()
    def compile_app(which):
        tree, t0 = out / which / "src", time.time()
        log = sh("xcodebuild", "-project", str(tree / "research/qwen4/ios_qwen4_verify/AnemllForge.xcodeproj"), "-scheme", "AnemllForgeMac",
                 "-configuration", "Release", "-derivedDataPath", str(out / which / "dd"), "CODE_SIGNING_ALLOWED=NO", "build")
        (out / which / "build.log").write_text(log)
        exe = app_path(out, which)
        if "** BUILD SUCCEEDED **" not in log or not exe.is_file():
            die("%s build failed, see %s" % (which, out / which / "build.log"))
        if b"[NO_CACHE_MUTATIONS]" not in exe.read_bytes():
            die("%s app has no cache guard" % which)
        prov[which].update(app_sha256=sha(exe), build_s=round(time.time() - t0, 1))

    errors = []
    def guarded(which):
        try:
            compile_app(which)
        except SystemExit as e:
            errors.append(str(e))
    threads = [threading.Thread(target=guarded, args=(w,)) for w in ("release", "candidate")]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        sys.exit("\n".join(errors))
    sh("xcrun", "-sdk", "macosx", "clang", "-O2", "-DACCELERATE_NEW_LAPACK", "-o", str(out / "row_scores"), str(HERE / "row_scores.c"), "-framework", "Accelerate", check=True)
    prov["row_scores"] = {"source_sha256": sha(HERE / "row_scores.c"), "app_sha256": sha(out / "row_scores")}
    for which in ("release", "candidate"):
        print("%s: commit %s, app %s, %.0f s" % (which, prov[which]["commit"][:7], prov[which]["app_sha256"][:16], prov[which]["build_s"]))
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))


# ---------------------------------------------------------------- one launch
def parse(log):
    r = {"runs": {}}
    for tag, body in re.findall(r"^\[(RUN\d+_\w+)\] (.*)$", log, re.M):
        d = r["runs"].setdefault(tag, {})
        for key, pat, cast in (("prompt_tokens", r"prefill: (\d+) tok", int), ("prefill_tps", r"prefill: .*?\(([\d.]+) t/s\)", float),
                               ("tokens", r"DECODE \(.*?: (\d+) tok in", int), ("decode_tps", r"DECODE .*?-> ([\d.]+) tok/s", float),
                               ("cycle_ms", r"med_cyc=([\d.]+)", float), ("cycles", r"STATS \| cycles=(\d+)", int),
                               ("drafted", r"STATS .*?drafted=(\d+)", int), ("accepted", r"STATS .*?accepted=(\d+)", int),
                               ("hash", r"token_hash=(\w+)", str), ("top5", r"prefill_top5: (.*)", str), ("head16", r"TOKEN_IDS_HEAD16: (.*)", str),
                               ("passkey", r"PASSKEY (\w+)", str), ("thermal", r"DECODE .*thermal=(\w+)", str)):
            m = re.search(pat, body)
            if m:
                d[key] = cast(m.group(1))
    m = re.search(r"copy: (\d+) of (\d+) cycles copied(?:\s*\([^)]*\))?, (\d+)/(\d+)", log)
    if m:
        r["copied"] = list(map(int, m.groups()))
    return r


class Session:
    def __init__(self, args, phase, extra=None):
        self.args, self.out, self.phase, self.n = args, args.out, phase, 0
        for a in ("release", "candidate"):
            if not app_path(self.out, a).is_file():
                die("no builds in %s; run `build` first" % self.out)
        prov = json.loads((self.out / "provenance.json").read_text())
        for a in ("release", "candidate"):
            if sha(app_path(self.out, a)) != prov[a]["app_sha256"]:
                die("%s app changed since it was built" % a)
        self.app_hashes = {a: prov[a]["app_sha256"] for a in ("release", "candidate")}
        self.arms_env = {k: ARMS[k]["env"] for k in sorted(ARMS)}
        self.chunk = args.chunk
        self.info, self.weights = preflight(args, quiet=True), weights_dir()
        self.dir = self.out / ("%s_%s" % (phase, time.strftime("%Y%m%d_%H%M%S")))
        self.dir.mkdir()
        self.before, self.swap0, self.rows = snapshot(self.weights), swap_mb(), []
        self.extra = dict(extra or {})
        self.save()
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])   # ends with this script

    def launch(self, arm, work, tag="", runs=1, env=None, extra=(), check_active=True, **label):
        a, (prompt, ctx, gen) = ARMS[arm], WORK[work]
        if self.args.end and time.time() + 30 > self.args.end:
            self.finish(stopped="time limit")
            die("time limit reached. Results so far are kept.")
        busy = others(set(self.args.allow_pid))
        for _ in range(6):   # a system task may be busy for a moment; a benchmark or build ends this session at once
            if not busy or not all("CPU" in v for v in busy.values()):
                break
            time.sleep(10)
            busy = others(set(self.args.allow_pid))
        if busy:
            self.finish(stopped="other work: %s" % busy)
            die("other work is running: %s. Results so far are kept." % busy)
        for wait in range(7):   # the GPU must be idle too, for example from a screen-sharing window
            idle = []
            for _ in range(3):
                idle.append(gpu_busy())
                time.sleep(0.4)
            if min(idle) <= 5:
                break
            time.sleep(10)
        else:
            self.finish(stopped="GPU busy before launch: %s%%" % idle)
            die("the GPU stayed busy for a minute (%s%%). Results so far are kept." % idle)
        if pressure() > 1:
            self.finish(stopped="memory pressure before launch")
            die("macOS reports memory pressure. Close other apps and start a new session.")
        left = pre_existing(self.args.allow_pid)
        if not_idle(left):
            self.finish(stopped="an app that was left open became busy: %s" % left)
            die("an app that was left open is using the CPU or GPU, so timings would not be clean: %s" % left)
        name = "%03d_%s_%s%s" % (self.n, work, arm, "_" + tag if tag else "")
        self.n += 1
        e = {k: v for k, v in os.environ.items() if not re.match(r"(Q4H_|ANEMLL_|MTL_|MPS|METAL_)", k)}
        chip = self.info["host"]["chip"]
        e.update({"ANEMLL_FORGE_DATA_DIR": str(self.weights), "Q4H_NO_CACHE_MUTATIONS": "1", "Q4H_SKIP_BOOT_CACHE_VERIFY": "1",
                  "MPSGRAPH_ANE_BONDED_COMPILE_MODE": "2" if "M6" in chip else "1"}, **a["env"], **(env or {}))
        if self.args.chunk:
            e["Q4H_RESIDENT_PF_CAP"] = str(self.args.chunk)
        cache = "24000" if self.info["host"]["memory_gib"] >= 48 else "16000"   # as in profile_mac_gpu.sh
        cmd = [str(app_path(self.out, a["app"])), "-hybrid_full", "-autoexit", "-no_cache_mutations", "-NSAppSleepDisabled", "YES", "-ane_layers", "0",
               "-moe_cache_mib", cache, "-kv_fmt", "fp16", "-max_ctx", str(ctx), "-n_gen", str(gen), "-runs", str(runs), "-prompt", prompt]
        if prompt.startswith("file:"):
            cmd += ["-prompt_tokens", str(ctx - gen - 64)]
        if "-mtp" not in extra:
            cmd += ["-mtp", "7"]
        cmd += list(extra)
        load = os.getloadavg()[0]
        log_path, t0, why, worst = self.dir / (name + ".log"), time.time(), None, 1
        with open(log_path, "w") as f:
            p = subprocess.Popen(cmd, env=e, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            while p.poll() is None:
                time.sleep(0.5)
                if time.time() - t0 > self.args.timeout:
                    why = "timeout after %d s" % self.args.timeout
                worst = max(worst, pressure())
                if worst > 1:
                    why = "macOS memory pressure level %d during the launch" % worst
                elif swap_mb() - self.swap0 > 1024:
                    why = "swap grew by more than 1 GB"
                if why:
                    os.killpg(p.pid, signal.SIGTERM)   # only the app this script started
                    p.wait()
        text = log_path.read_text(errors="replace")
        r = parse(text)
        bad = [why] if why else []
        if p.returncode:
            bad.append("exit code %s" % p.returncode)
        if "=== ANEMLL-FORGE QWEN4-35B-A3B DONE" not in text:
            bad.append("no DONE line")
        if "[NO_CACHE_MUTATIONS] enabled=1" not in text:
            bad.append("cache guard not on")
        if re.search(r"\bERROR\b|command buffer failed|CB failed|chain disabled|compile failed", text):
            bad.append("error in log")
        if any(d.get("passkey") == "MISSING" for d in r["runs"].values()):
            bad.append("passkey missing")
        paths = {}   # which drafting path the app used, from the cycle log or the milliseconds spent drafting on the CPU side
        for kind in re.findall(r"^CYCLE \d+ \d+ \d+ (\S+)", text, re.M):
            paths[kind] = paths.get(kind, 0) + 1
        if not paths and (env or {}).get("Q4H_DRAFT_LOG"):
            margins_logged = re.findall(r"^DLOG \d+ ?(\S*)", text, re.M)
            paths = {"unchained, batched drafts": sum(bool(m) for m in margins_logged), "no margin logged": sum(not m for m in margins_logged)}
        chunk = [int(x) for x in re.findall(r"wide resident prefill chunk cap=(\d+)", text)]
        if self.args.chunk and max([d.get("prompt_tokens", 0) for d in r["runs"].values()], default=0) >= self.args.chunk and chunk != [self.args.chunk]:
            bad.append("the prompt was not processed in chunks of %d" % self.args.chunk)
        config = dict(expert_cache_mib=int(cache), wide_prefill_chunk=chunk, experts_per_layer=re.findall(r"ClassLRU=(\d+\.\.\d+)/layer", text), experts_in_memory=re.findall(r"SLRU=([\d.]+)%", text), ssd_mb_per_cycle=re.findall(r"SSD=[\d.]+ \(([\d.]+) MB", text),
                      cycles_by_path=paths, draft_wait_ms_per_cycle=re.findall(r"PROFILE/CYC.*?\| MTP=([\d.]+)", text),
                      free_memory_mb=re.findall(r"DECODE .*?avail=([\d.]+) MB", text), memory_pressure=worst, flags=cmd[1:])
        drafting = cmd[cmd.index("-mtp") + 1] != "0"
        bad += not_in_memory(text, runs, drafting)
        if len({d.get("hash") for d in r["runs"].values()}) > 1:
            bad.append("the runs in this launch produced different tokens")
        if len([d for d in r["runs"].values() if d.get("hash")]) != runs:
            bad.append("expected %d finished runs" % runs)
        for pid, u in left.items():
            now = gpu_ms(pid)
            u["gpu_ms_during_launch"] = None if None in (now, u["gpu_ms_total"]) else round(now - u["gpu_ms_total"], 1)
            if (u["gpu_ms_during_launch"] or 0) > 10 * (time.time() - t0):   # more than 1% of the launch
                bad.append("process %d, left open, used the GPU during this launch" % pid)
        if check_active:
            bad += ["%s was not active" % c for c in a["active"] if not re.search(ACTIVE[c], text) and (drafting or c != "copy")]   # copy acts on drafts
        r.update(name=name, arm=arm, work=work, tag=tag, **label, seconds=round(time.time() - t0, 1), exit=p.returncode, bad=bad,
                 env={**a["env"], **(env or {})}, extra=list(extra), left_open=left, config=config, gpu_busy_before_pct=idle, load_before=load, power=power_mode()["mode"], swap_mb=swap_mb(), log=str(log_path))
        self.rows.append(r)
        self.save()
        last = r["runs"].get("RUN%d_%s" % (runs, "COLD" if runs == 1 else "WARM"), {})
        print("%-34s %5.1f s  prefill %8s t/s  decode %7s tok/s  %s" % (name, r["seconds"], last.get("prefill_tps"), last.get("decode_tps"), "; ".join(bad) or "ok"), flush=True)
        if self.n == 1:
            self.cache_check()
        return r

    def cache_check(self):
        self.changed = snapshot_diff(self.before, snapshot(self.weights))
        self.save()
        if self.changed:
            die("protected files changed during the run, so nothing more was launched:\n  " + "\n  ".join(self.changed[:20]))

    def save(self, **more):
        self.extra = {**getattr(self, "extra", {}), **more}
        (self.dir / "session.json").write_text(json.dumps(dict(
            phase=self.phase, script_sha256=sha(__file__), app_hashes=self.app_hashes, arms_env=self.arms_env,
            chunk=self.chunk, info=self.info, launches=self.rows, protected_files=len(self.before),
            protected_changes=getattr(self, "changed", None), swap_start_mb=self.swap0, **self.extra), indent=1))

    def finish(self, **more):
        self.save(power_end=power_mode(), **more)
        self.cache_check()
        self.save(finished="stopped" not in more)
        print("protected caches and records: %d checked, unchanged\nresults: %s" % (len(self.before), self.dir))


# ---------------------------------------------------------------- numeric comparison
def signal_check(path, row_bytes, kind):
    """Finite, nonzero, and rows that differ from each other. Returns problems."""
    data = Path(path).read_bytes()
    if not data or len(data) % row_bytes:
        return ["%s: size %d is not a whole number of rows" % (Path(path).name, len(data))]
    rows, bad = len(data) // row_bytes, []
    if rows > 1 and len({data[i * row_bytes:(i + 1) * row_bytes] for i in range(rows)}) < rows:
        bad.append("repeated rows")
    if kind == "f":
        v = array.array("f", data)
        if not all(map(math.isfinite, v)):
            bad.append("non-finite values")
        if any(not any(v[i * ROW:(i + 1) * ROW]) for i in range(rows)):
            bad.append("empty rows")
    return bad


def row_error(a, b):
    d = [x - y for x, y in zip(a, b)]
    return max(map(abs, d)), math.sqrt(math.fsum(x * x for x in d) / max(math.fsum(x * x for x in a), 1e-30))


def schedule(log, run, rows):
    """Rows verified and drafts accepted in every cycle, from the candidate's cycle log or the released app's margin log."""
    cycles = [(int(t), int(a)) for t, a in re.findall(r"^CYCLE \d+ (\d+) (\d+)", log, re.M)]
    at = [int(x) for x in re.findall(r"^CYCLE (\d+) ", log, re.M)]   # position of each cycle's first row
    expect = run.get("prompt_tokens")
    for x, (_, a) in zip(at, cycles):
        if x != expect:
            raise ValueError("a cycle starts at position %d, expected %s" % (x, expect))
        expect = x + a + 1
    if not cycles:
        cycles = [(1 + len(m.split()), int(a)) for a, m in re.findall(r"^DLOG (\d+) ?(.*)$", log, re.M)]
        # With room for a single draft the released app takes its one-draft path, which logs no margin. If that draft
        # was accepted, the cycle had two rows. Only the last cycle can be like this; token_hash() then has to agree.
        if cycles and cycles[-1] == (1, 1):
            cycles[-1] = (2, 1)
    if not cycles and run.get("cycles") is None:
        cycles = [(1, 0)] * (rows - 1)   # no drafting: one row per token
    if not cycles or any(a >= t for t, a in cycles):
        raise ValueError("the log does not give a usable width for every cycle")
    if rows != 1 + sum(t for t, _ in cycles):
        raise ValueError("%d rows, but the log explains %d" % (rows, 1 + sum(t for t, _ in cycles)))
    if run.get("cycles") is not None and (len(cycles) != run["cycles"] or rows != 1 + run["cycles"] + run["drafted"]):
        raise ValueError("%d rows and %d cycles, but the app reports %s cycles and %s drafts" % (rows, len(cycles), run["cycles"], run["drafted"]))
    return cycles


def row_index(cycles, tokens):
    """Row number for every generated token. Rows after a rejected draft predict nothing that was kept."""
    out, row = [0], 1
    for t, acc in cycles:
        out += range(row, row + acc + 1)
        row += t
    if len(out) < tokens:
        raise ValueError("only %d of %d generated tokens have a row" % (len(out), tokens))
    return out[:tokens]


def token_hash(tokens):
    h = 14695981039346656037
    for x in tokens:
        h = ((h ^ (x & 0xffffffff)) * 1099511628211) & (2 ** 64 - 1)
    return "%016x" % h


def match_hash_with_near_ties(table, expected_hash, tol=0.02, max_pos=4, max_combos=64):
    """Match row_scores top-1 tokens to the app's 64-bit hash, allowing bounded near-ties.

    row_scores scores the quantized output head on CPU in FP32 while the app runs the Metal head
    (up to ~0.012 score delta). Flipping top-5 alternatives within `tol` (<= 0.02) is accepted only
    when it reproduces the exact 64-bit FNV-1a hash; fails closed on wider gaps or >max_pos ties.
    """
    best = [int(x[1]) for x in table]
    if token_hash(best) == expected_hash:
        return True, []
    near = []
    for pos, row in enumerate(table):
        top_id = int(row[1])
        pairs = []
        for item in row[2].split(","):
            k, v = item.split(":")
            pairs.append((int(k), float(v)))
        top_scores = [sc for tid, sc in pairs if tid == top_id]
        if not top_scores:
            return False, []
        top_sc = top_scores[0]
        alts = [(tid, round(top_sc - sc, 6)) for tid, sc in pairs if tid != top_id and 0.0 <= (top_sc - sc) <= tol]
        if alts:
            near.append((pos, top_id, alts))
    if not near or len(near) > max_pos:
        return False, []
    combos = 1
    for _, _, alts in near:
        combos *= (1 + len(alts))
        if combos > max_combos:
            return False, []
    choices = [[(top_id, 0.0)] + alts for _, top_id, alts in near]
    for pick in itertools.product(*choices):
        cand = list(best)
        resolved = []
        for (pos, top_id, _), (chosen, gap) in zip(near, pick):
            cand[pos] = chosen
            if chosen != top_id:
                resolved.append(dict(pos=pos, score_top1=top_id, app_token=chosen, gap=gap))
        if resolved and token_hash(cand) == expected_hash:
            return True, resolved
    return False, []


def read_rows(dump, index):
    data = Path(dump).read_bytes()
    return [data[i * 4 * ROW:(i + 1) * 4 * ROW] for i in index]


def compare_rows(a, b, tokens):
    """Byte comparison of the row behind every generated token. Both sides must cover all of them."""
    if len(a) != tokens or len(b) != tokens or any(len(x) != 4 * ROW for x in a + b):
        raise ValueError("unpaired tokens: %d and %d rows for %d tokens" % (len(a), len(b), tokens))
    differ = [i for i in range(tokens) if a[i] != b[i]]
    worst = max((row_error(array.array("f", a[i]), array.array("f", b[i]))[1] for i in differ), default=0.0)
    return {"rows": tokens, "identical": tokens - len(differ), "max_rel": worst, "first_difference": differ[0] if differ else None}


PASSING = {"tool": "AGREES", "rows": "EXACT", "logits": "EXACT", "tokens": "SAME", "scores": "MEASURED"}


def path_verdict(chained, unchained):
    """Do the two verify paths of v0.2.5 agree on this prompt? Taken from two runs of the untouched release."""
    if chained["bad"] or unchained["bad"]:
        return "UNKNOWN"
    key = lambda c: (c["run"]["hash"], draft_stats(c["run"]))
    return "SAME" if key(chained) == key(unchained) else "DIFFERENT"


def verify_plan(short=False):
    """Canonical verification matrix and required comparison list for full vs narrowed short scope."""
    decode = ["code_edit"] if short else ["code_edit", "echo", "c11", "prose", "tetris"]
    prefill = {"prefill16k": ["trim39", "all"]} if short else {
        "prefill4k": ["trim39", "all"], "prefill16k": ["trim39", "all"], "prefill32k": ["trim39", "all"],
    }
    evals = ["prefill4k"] if short else ["prefill4k", "prefill16k", "prefill32k"]
    decode_arms = ["copy", "wide_spread", "decode_opt"]
    works = {**{w: decode_arms for w in decode}, **prefill}
    required = [(c, w, "off") for w in works for c in ("rows", "tokens")] + [("tokens", w, a) for w in works for a in works[w]]
    required += [("scores", w, a) for w in decode for a in decode_arms] + [("rows", w, a) for w in decode for a in decode_arms]
    required += [("rows", w, a) for w in prefill for a in prefill[w]] + [("logits", w, a) for w in evals for a in ("off", "kernels", "exact4")] + [("tool", w, "off") for w in evals]
    return decode, prefill, evals, decode_arms, works, required


def verify_scope(session):
    """Return 'full', 'short', or 'unknown'. Fails closed on legacy sessions lacking explicit scope/provenance."""
    if not isinstance(session, dict):
        return "unknown"
    sc = session.get("scope")
    if sc not in ("full", "short"):
        return "unknown"
    if not isinstance(session.get("app_hashes"), dict) or not isinstance(session.get("arms_env"), dict):
        return "unknown"
    return sc


def gaps(session):
    """Row checks that have no reference because v0.2.5 disagrees with itself: (workload, arm).
    Only `copy` (which intentionally changes draft cycles) can be an UNSUPPORTED split-path gap; never counted as a pass."""
    split = {r["work"] for r in session.get("results", []) if (r["check"], r["arm"], r["verdict"]) == ("paths", "release", "DIFFERENT")}
    return {(r["work"], r["arm"]) for r in session.get("results", [])
            if (r["check"], r["verdict"]) == ("rows", "UNSUPPORTED") and r.get("paths_differ") and r["work"] in split and r["arm"] == "copy"}


def problems(session):
    """Why a correctness session does not qualify. Fails closed on unknown/incomplete scope or missing provenance."""
    need = [tuple(x) for x in session.get("required", [])]
    got = {}
    for r in session.get("results", []):
        got.setdefault((r["check"], r["work"], r["arm"]), []).append(r["verdict"])
    out = [] if need else ["no list of planned comparisons"]
    sc = verify_scope(session)
    if sc == "unknown":
        out.append("unknown or legacy verify scope/provenance (cannot qualify)")
    else:
        canonical = set(verify_plan(sc == "short")[5])
        missing_plan = sorted(canonical - set(need))
        if missing_plan:
            out.append("incomplete %s verify plan (%d canonical checks missing)" % (sc, len(missing_plan)))
    for k in need:
        v = got.get(k, [])
        if k[0] == "rows" and k[1:] in gaps(session) and v == ["UNSUPPORTED"]:
            continue
        if v != [PASSING.get(k[0])]:
            out.append("%s, %s, %s: %s" % (*k, "/".join(v) or "missing"))
    out += ["%s: %s" % (l["name"], "; ".join(l["bad"])) for l in session.get("launches", []) if l["bad"]]
    out += settings_differ(session)
    if not session.get("finished"):
        out.append("the session did not finish")
    if session.get("protected_changes") != []:
        out.append("protected files changed or were not rechecked")
    return out


def gap_note(left):
    return " Not checkable, and not counted: %s, because v0.2.5's own two verify paths differ there." % ", ".join("%s on %s" % (a, w) for w, a in left) if left else ""


def settings_differ(session):
    """Every arm of a workload must run with the same flags and expert cache. Width-5 noise runs are the one planned exception.
    Fails closed if a launch with config is missing required metadata (tag, work, flags, or expert_cache_mib)."""
    seen, out = {}, []
    for l in session.get("launches", []):
        if "config" not in l or session.get("phase") == "margins":
            continue
        c = l.get("config")
        if "tag" not in l or "work" not in l or not isinstance(c, dict) or "flags" not in c or "expert_cache_mib" not in c:
            out.append("%s: missing launch config metadata" % l.get("name", "unknown"))
            continue
        if l["tag"] in ("w5", "one"):
            continue
        key = (l["work"], l["tag"] == "eval")
        now = (c["flags"], c["expert_cache_mib"])
        if seen.setdefault(key, now) != now:
            out.append("%s: settings differ from the first %s launch" % (l.get("name", "unknown"), l["work"]))
    return out


def incomplete(session):
    """Timing cells (workload, arm) without one good launch in every planned round."""
    good = [(l["work"], l["cell"], l["round"]) for l in session["launches"] if not l["bad"]]
    plan = [tuple(x) for x in session.get("plan", [])]
    return {(w, a) for w, a, i in plan if good.count((w, a, i)) != 1}


def draft_stats(run):
    return {k: run.get(k) for k in ("tokens", "cycles", "drafted", "accepted")}


def not_in_memory(text, runs, drafting):
    """Every launch needs room for all 256 experts in every layer. The app prints the share found in memory only when it
    drafts, so with the drafter on that line must also say 100% for every run."""
    if re.findall(r"ClassLRU=(\d+)\.\.(\d+)/layer", text) != [("256", "256")]:
        return ["the expert cache is too small for all experts, so the app used a different path"]
    if drafting and re.findall(r"SLRU=([\d.]+)%", text) != ["100.0"] * runs:
        return ["not every expert was in memory, so the app used a different path"]
    return []


def tool_agrees(lines):
    """row_scores against the app: every score within its limit, and the best token here holds the app's highest saved
    score. The app saves FP16, so two tokens can tie for the highest."""
    return len(lines) == 192 and all(len(g) == 7 and int(g[6]) == 0 and float(g[3]) == float(g[4]) for g in lines)


def compare_eval(a, b):
    """Full-vocabulary FP16 logits at 192 prompt positions."""
    if not (a and b and Path(a).is_file() and Path(b).is_file()):
        return {"verdict": "FAIL", "why": "missing evaluation file"}
    x, y, rec = Path(a).read_bytes(), Path(b).read_bytes(), 4 + 2 * VOCAB
    if len(x) != 192 * rec or len(y) != len(x):
        return {"verdict": "FAIL", "why": "evaluation file has the wrong size"}
    same = sum(x[i * rec:(i + 1) * rec] == y[i * rec:(i + 1) * rec] for i in range(192))
    return {"verdict": "EXACT" if same == 192 else "DIFFERENT", "positions": 192, "identical": same}


def selftest(_=None):
    import random, tempfile
    rnd = random.Random(1)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        rows = [array.array("f", [rnd.gauss(0, 1) for _ in range(ROW)]) for _ in range(12)]
        put = lambda name, rs: ((t / name).write_bytes(b"".join(r.tobytes() for r in rs)), t / name)[1]
        log, run = "CYCLE 9 4 3 chained\nCYCLE 13 4 1 chained\nCYCLE 15 3 2 chained\n", {"cycles": 3, "drafted": 8, "prompt_tokens": 9}
        idx = row_index(schedule(log, run, 12), 10)
        a = read_rows(put("a", rows), idx)
        changed = [array.array("f", r) for r in rows]
        changed[2][7] += 0.001
        b = read_rows(put("b", changed), idx)
        shifted = read_rows(put("c", rows[:1] + rows[2:] + rows[1:2]), idx)
        nan = [array.array("f", r) for r in rows]
        nan[3][0] = float("nan")
        def refused(f, *a):
            try:
                f(*a)
            except ValueError:
                return True
            return False
        last = "DLOG 3 1.0 2.0 3.0\nDLOG 1 \n"
        full_cache = "ClassLRU=256..256/layer (10240 total) "
        full_req = verify_plan(False)[5]
        short_req = verify_plan(True)[5]
        app_h = {"release": "rel_sha", "candidate": "can_sha"}
        arms_e = {k: ARMS[k]["env"] for k in sorted(ARMS)}
        make_res = lambda req, ov=None: [dict(check=c, work=w, arm=a, verdict=(ov or {}).get((c, w, a), PASSING[c])) for c, w, a in req]
        ses = lambda results=None, bad=(), req=None, scope="full", **k: {**dict(
            phase="verify", scope=scope, short=(scope == "short"), chunk=None, app_hashes=app_h, arms_env=arms_e,
            required=req if req is not None else full_req, results=make_res(full_req) if results is None else results,
            launches=[dict(name="n", arm="off", bad=list(bad))], finished=True, protected_changes=[],
            info=dict(host=dict(chip="M5 Ultra", model="Mac", gpu_cores=80, memory_gib=256, macos="27", build="24", xcode="27"),
                      power=dict(mode=["powermode 2"]), allowed_pids=[]), protected_files=10), **k}
        shot = lambda arm, i, bad=(), work="code_edit": dict(name=arm, work=work, cell=arm, round=i, arm=arm, bad=list(bad),
                                           runs={"RUN2_WARM": dict(decode_tps=100.0 + 50 * (arm == "copy"), hash="h", cycles=1, accepted=1, drafted=1, cycle_ms=1)})
        plan = [("code_edit", arm, i) for arm in ("release", "off", "copy") for i in range(4)]
        full = [shot(arm, i) for _, arm, i in plan]
        bench_ses = lambda launches, **k: {**dict(phase="bench_decode", chunk=None, app_hashes=app_h, arms_env=arms_e,
                                                  launches=launches, plan=plan, finished=True, protected_changes=[],
                                                  info=dict(host=dict(chip="M5 Ultra", model="Mac", gpu_cores=80, memory_gib=256, macos="27", build="24", xcode="27"),
                                                            power=dict(mode=["powermode 2"]), allowed_pids=[]), protected_files=10), **k}
        table = lambda launches, checked, **k: "\n".join(timing_table(bench_ses(launches, **k), "release", "decode_tps", "tok/s", checked))
        ok_arms = {"off": "PASS", "copy": "PASS", ("code_edit", "off"): "PASS", ("code_edit", "copy"): "PASS"}
        other = [dict(l, runs={"RUN2_WARM": dict(l["runs"]["RUN2_WARM"], hash="z")}) if l["arm"] == "copy" else l for l in full]
        # Real check order has ("tokens", "code_edit", "copy") BEFORE ("rows", "code_edit", "copy")
        split_copy_res = [dict(r, verdict="UNSUPPORTED", paths_differ=True) if (r["check"], r["work"], r["arm"]) == ("rows", "code_edit", "copy") else r for r in make_res(full_req)] + [dict(check="paths", work="code_edit", arm="release", verdict="DIFFERENT")]
        split_copy_no_paths = [dict(r, verdict="UNSUPPORTED", paths_differ=True) if (r["check"], r["work"], r["arm"]) == ("rows", "code_edit", "copy") else r for r in make_res(full_req)]
        split_copy_tok_fail = [dict(r, verdict="DIFFERENT") if (r["check"], r["work"], r["arm"]) == ("tokens", "code_edit", "copy") else r for r in split_copy_res]
        split_copy_cap_fail = [dict(r, verdict="FAIL") if (r["check"], r["work"], r["arm"]) == ("tokens", "code_edit", "copy") else r for r in split_copy_res]
        split_off_res = [dict(r, verdict="UNSUPPORTED", paths_differ=True) if (r["check"], r["work"], r["arm"]) == ("rows", "code_edit", "off") else r for r in make_res(full_req)] + [dict(check="paths", work="code_edit", arm="release", verdict="DIFFERENT")]
        split_dec_res = [dict(r, verdict="UNSUPPORTED", paths_differ=True) if (r["check"], r["work"], r["arm"]) == ("rows", "code_edit", "decode_opt") else r for r in make_res(full_req)] + [dict(check="paths", work="code_edit", arm="release", verdict="DIFFERENT")]
        split_ws_res = [dict(r, verdict="UNSUPPORTED", paths_differ=True) if (r["check"], r["work"], r["arm"]) == ("rows", "code_edit", "wide_spread") else r for r in make_res(full_req)] + [dict(check="paths", work="code_edit", arm="release", verdict="DIFFERENT")]
        full_unver = [shot(arm, i, work="prefill32k") for _, arm, i in plan]
        plan_unver = [("prefill32k", arm, i) for arm in ("release", "off", "copy") for i in range(4)]
        # Legacy sessions: missing scope, or old 3-prompt full session missing prose/tetris
        legacy_no_scope = {k: v for k, v in ses().items() if k not in ("scope", "short")}
        old_3prompt_req = [k for k in full_req if k[1] not in ("prose", "tetris")]
        legacy_3prompt = ses(results=make_res(old_3prompt_req), req=old_3prompt_req, scope="full")
        # Multi-verify folder checks
        prov_stub = {"release": {"commit": "base", "app_sha256": "rel_sha", "shaders": {}}, "candidate": {"commit": "cand", "app_sha256": "can_sha", "shaders": {}}}
        v_full_ok = ses()
        v_full_fail = ses(results=make_res(full_req, {("rows", "code_edit", "copy"): "FAIL"}))
        v_short_ok = ses(results=make_res(short_req), req=short_req, scope="short")
        v_8192_ok = ses(chunk=8192)
        v_8192_fail = ses(results=make_res(full_req, {("rows", "code_edit", "copy"): "FAIL"}), chunk=8192)
        v_stale_ok = ses(app_hashes={"release": "rel_sha", "candidate": "OLD_SHA"})
        b_def = bench_ses(full)
        import contextlib, io
        def run_report_quiet(d):
            buf = io.StringIO()
            died = False
            with contextlib.redirect_stdout(buf):
                try:
                    report(argparse.Namespace(out=d))
                except SystemExit:
                    died = True
            md = (d / "report.md").read_text() if (d / "report.md").is_file() else ""
            return died, md
        # End-to-end report() smoke 1: failed full + passing short must stay NOT QUALIFIED and count 0 timings
        e2e_dir = t / "e2e_out"
        e2e_dir.mkdir()
        (e2e_dir / "provenance.json").write_text(json.dumps(prov_stub))
        for nm, obj in (("verify_20261224_010000", v_full_fail), ("verify_20261224_020000", v_short_ok), ("bench_decode_20261224_030000", b_def)):
            (e2e_dir / nm).mkdir()
            (e2e_dir / nm / "session.json").write_text(json.dumps(obj))
        e2e_died, e2e_md = run_report_quiet(e2e_dir)
        # End-to-end report() smoke 2: failed full + matching retry full pass -> QUALIFIED and counts timings
        e2e2 = t / "e2e_retry"
        e2e2.mkdir()
        (e2e2 / "provenance.json").write_text(json.dumps(prov_stub))
        for nm, obj in (("verify_20261224_010000", v_full_fail), ("verify_20261224_020000", v_full_ok), ("bench_decode_20261224_030000", b_def)):
            (e2e2 / nm).mkdir()
            (e2e2 / nm / "session.json").write_text(json.dumps(obj))
        e2e2_died, e2e2_md = run_report_quiet(e2e2)
        # End-to-end report() smoke 3: passing short only + code_edit bench -> SHORT QUALIFIED (not full), counts code_edit
        e2e3 = t / "e2e_short"
        e2e3.mkdir()
        (e2e3 / "provenance.json").write_text(json.dumps(prov_stub))
        for nm, obj in (("verify_20261224_010000", v_short_ok), ("bench_decode_20261224_020000", b_def)):
            (e2e3 / nm).mkdir()
            (e2e3 / nm / "session.json").write_text(json.dumps(obj))
        e2e3_died, e2e3_md = run_report_quiet(e2e3)
        # End-to-end report() smoke 4: passing 8192 verify only + default-chunk bench -> 0 timings counted
        e2e4 = t / "e2e_8192"
        e2e4.mkdir()
        (e2e4 / "provenance.json").write_text(json.dumps(prov_stub))
        for nm, obj in (("verify_20261224_010000", v_8192_ok), ("bench_decode_20261224_020000", b_def)):
            (e2e4 / nm).mkdir()
            (e2e4 / nm / "session.json").write_text(json.dumps(obj))
        e2e4_died, e2e4_md = run_report_quiet(e2e4)
        # End-to-end report() smoke 5: passing full + failed 8192 -> NOT QUALIFIED, 0 timings counted
        e2e5 = t / "e2e_8192_fail"
        e2e5.mkdir()
        (e2e5 / "provenance.json").write_text(json.dumps(prov_stub))
        for nm, obj in (("verify_20261224_010000", v_full_ok), ("verify_20261224_020000", v_8192_fail), ("bench_decode_20261224_030000", b_def)):
            (e2e5 / nm).mkdir()
            (e2e5 / nm / "session.json").write_text(json.dumps(obj))
        e2e5_died, e2e5_md = run_report_quiet(e2e5)
        # End-to-end report() smoke 6: full pass then short fail -> NOT QUALIFIED, 0 timings counted
        v_short_fail = ses(results=make_res(short_req, {("rows", "code_edit", "copy"): "FAIL"}), req=short_req, scope="short")
        e2e6 = t / "e2e_full_then_short_fail"
        e2e6.mkdir()
        (e2e6 / "provenance.json").write_text(json.dumps(prov_stub))
        for nm, obj in (("verify_20261224_010000", v_full_ok), ("verify_20261224_020000", v_short_fail), ("bench_decode_20261224_030000", b_def)):
            (e2e6 / nm).mkdir()
            (e2e6 / nm / "session.json").write_text(json.dumps(obj))
        e2e6_died, e2e6_md = run_report_quiet(e2e6)
        # End-to-end report() smoke 7: passing full then interrupted matching retry -> replaces pass, NOT QUALIFIED
        v_full_interrupted = ses(results=[], finished=False)
        e2e7 = t / "e2e_interrupted_retry"
        e2e7.mkdir()
        (e2e7 / "provenance.json").write_text(json.dumps(prov_stub))
        for nm, obj in (("verify_20261224_010000", v_full_ok), ("verify_20261224_020000", v_full_interrupted), ("bench_decode_20261224_030000", b_def)):
            (e2e7 / nm).mkdir()
            (e2e7 / nm / "session.json").write_text(json.dumps(obj))
        e2e7_died, e2e7_md = run_report_quiet(e2e7)
        # End-to-end report() smoke 8: production Session.save()/finish(stopped=...) early stop BEFORE launch 0 -> matching retry qualifies
        e2e8 = t / "e2e_early_stop_retry"
        e2e8.mkdir()
        (e2e8 / "provenance.json").write_text(json.dumps(prov_stub))
        early_s = Session.__new__(Session)
        early_s.phase, early_s.app_hashes, early_s.arms_env, early_s.chunk = "verify", app_h, arms_e, None
        early_s.info, early_s.rows, early_s.before, early_s.swap0 = v_full_ok["info"], [], {}, 0.0
        early_s.dir = e2e8 / "verify_20261224_010000"
        early_s.dir.mkdir()
        early_s.extra = dict(scope="full", short=False, required=full_req, results=[])
        early_s.save()
        # Simulate production early busy-guard stop via finish(stopped=...) with stubbed cache_check/power_mode
        early_s.changed = []
        early_s.cache_check = lambda: None
        with contextlib.redirect_stdout(io.StringIO()):
            early_s.finish(stopped="other work")
        early_saved = json.loads((early_s.dir / "session.json").read_text())
        for nm, obj in (("verify_20261224_020000", v_full_ok), ("bench_decode_20261224_030000", b_def)):
            (e2e8 / nm).mkdir()
            (e2e8 / nm / "session.json").write_text(json.dumps(obj))
        e2e8_died, e2e8_md = run_report_quiet(e2e8)
        # End-to-end report() smoke 9: prefill bench with realistic config metadata (prefill4k/16k/32k verified in full; 32k unverified in short)
        e2e9 = t / "e2e_prefill_meta"
        e2e9.mkdir()
        (e2e9 / "provenance.json").write_text(json.dumps(prov_stub))
        cfg_stub = dict(expert_cache_mib=24000, wide_prefill_chunk=[], experts_per_layer=["256..256"], experts_in_memory=["100.0"],
                        ssd_mb_per_cycle=["0.0"], cycles_by_path={"chained": 12}, draft_wait_ms_per_cycle=["0.4"],
                        free_memory_mb=["18000"], memory_pressure=1, flags=["-hybrid_full"])
        plan_pf = [(w, arm, i) for w in ("prefill4k", "prefill32k") for arm in ("release", "off", "all") for i in range(4)]
        b_pf_meta = bench_ses([dict(name=arm, work=w, tag="r%d" % i, cell=arm, round=i, arm=arm, bad=[], config=cfg_stub,
                                    runs={"RUN2_WARM": dict(prefill_tps=5000.0 + 400.0 * (arm == "all"), hash="h", cycles=1, accepted=1, drafted=1, cycle_ms=1)})
                               for w, arm, i in plan_pf], phase="bench_prefill", plan=plan_pf)
        for nm, obj in (("verify_20261224_010000", v_full_ok), ("bench_prefill_20261224_020000", b_pf_meta)):
            (e2e9 / nm).mkdir()
            (e2e9 / nm / "session.json").write_text(json.dumps(obj))
        e2e9_died, e2e9_md = run_report_quiet(e2e9)
        pf4_row = [l for l in e2e9_md.splitlines() if l.startswith("| prefill4k | all |")]
        pf32_row = [l for l in e2e9_md.splitlines() if l.startswith("| prefill32k | all |")]
        e2e9s = t / "e2e_prefill_short_gate"
        e2e9s.mkdir()
        (e2e9s / "provenance.json").write_text(json.dumps(prov_stub))
        for nm, obj in (("verify_20261224_010000", v_short_ok), ("bench_prefill_20261224_020000", b_pf_meta)):
            (e2e9s / nm).mkdir()
            (e2e9s / nm / "session.json").write_text(json.dumps(obj))
        e2e9s_died, e2e9s_md = run_report_quiet(e2e9s)
        pf32_short_row = [l for l in e2e9s_md.splitlines() if l.startswith("| prefill32k | all |")]
        # Malformed launch missing `tag` (both in verify and in bench) must fail closed without crashing
        v_missing_tag = ses(launches=[dict(name="m", arm="off", work="code_edit", bad=[], config=cfg_stub)])
        b_missing_tag = bench_ses([dict(l, config=cfg_stub) for l in full])   # `shot()` omits `tag`
        e2e10 = t / "e2e_missing_tag"
        e2e10.mkdir()
        (e2e10 / "provenance.json").write_text(json.dumps(prov_stub))
        for nm, obj in (("verify_20261224_010000", v_full_ok), ("bench_decode_20261224_020000", b_missing_tag)):
            (e2e10 / nm).mkdir()
            (e2e10 / nm / "session.json").write_text(json.dumps(obj))
        e2e10_died, e2e10_md = run_report_quiet(e2e10)
        # Custom worklist guard on short()
        short_refused = False
        try:
            short(argparse.Namespace(work=["c11"], arms=None))
        except SystemExit:
            short_refused = True
        short_arms_refused = False
        try:
            short(argparse.Namespace(work=None, arms=["release", "off", "decode_all"]))
        except SystemExit:
            short_arms_refused = True
        tie_tbl = [
            ["0", "10", "10:20.0000,11:18.0000,12:17.0000,13:16.0000,14:15.0000"],
            ["1", "220", "220:24.6991,9:24.6964,715:23.2266,271:22.4237,397:21.5295"],
            ["2", "30", "30:21.0000,31:19.0000,32:18.0000,33:17.0000,34:16.0000"],
        ]
        wide_tie_tbl = [
            tie_tbl[0],
            ["1", "220", "220:24.6991,9:24.6400,715:23.2266,271:22.4237,397:21.5295"],
            tie_tbl[2],
        ]
        many_ties_tbl = [[str(i), str(100 + i), "%d:20.0000,%d:19.9950,%d:18.0000" % (100 + i, 200 + i, 300 + i)] for i in range(5)]
        tie_ok, tie_list = match_hash_with_near_ties(tie_tbl, token_hash([10, 9, 30]))
        wide_ok, _ = match_hash_with_near_ties(wide_tie_tbl, token_hash([10, 9, 30]))
        wrong_ok, _ = match_hash_with_near_ties(tie_tbl, token_hash([10, 11, 30]))
        many_ok, _ = match_hash_with_near_ties(many_ties_tbl, token_hash([200, 201, 202, 203, 204]))
        tests = {
            "token map drops rejected rows": idx == [0, 1, 2, 3, 4, 5, 6, 9, 10, 11],
            "equal rows are identical": compare_rows(a, a, 10)["identical"] == 10,
            "one changed value is found": compare_rows(a, b, 10) ["identical"] == 9 and compare_rows(a, b, 10)["first_difference"] == 2,
            "shifted rows are found": compare_rows(a, shifted, 10)["identical"] < 3,
            "NaN fails": "non-finite values" in signal_check(put("d", nan), 4 * ROW, "f"),
            "empty row fails": "empty rows" in signal_check(put("e", rows[:2] + [array.array("f", [0.0] * ROW)]), 4 * ROW, "f"),
            "repeated row fails": "repeated rows" in signal_check(put("f", rows + rows[:1]), 4 * ROW, "f"),
            "rows that do not line up are refused": refused(schedule, "CYCLE 9 2 1 chained\n", {"cycles": 1, "drafted": 1, "prompt_tokens": 9}, 12),
            "logs without margins are refused": refused(schedule, "DLOG 3 \nDLOG 1 \nDLOG 2 \nDLOG 0 \n", {"cycles": 4, "drafted": 7}, 12),
            "row count must match the app's counters": refused(schedule, log, {**run, "drafted": 9}, 12),
            "cycle count must match the app's counters": refused(schedule, log, {**run, "cycles": 4, "drafted": 7}, 12),
            "a wrong start position is refused": refused(schedule, log, {**run, "prompt_tokens": 8}, 12),
            "a jump in position is refused": refused(schedule, log.replace("CYCLE 13", "CYCLE 14"), run, 12),
            "unlogged last draft gets its row": schedule(last, {"cycles": 2, "drafted": 4}, 7) == [(4, 3), (2, 1)],
            "unlogged draft elsewhere is refused": refused(schedule, "DLOG 1 \nDLOG 3 1.0 2.0 3.0\n", {"cycles": 2, "drafted": 4}, 7),
            "unlogged rejected draft is refused": refused(schedule, "DLOG 3 1.0 2.0 3.0\nDLOG 0 \n", {"cycles": 2, "drafted": 4}, 7),
            "a token without a row is refused": refused(row_index, [(4, 3), (4, 1)], 8),
            "unpaired tokens are refused": refused(compare_rows, a, b[:-1], 10) and refused(compare_rows, a[:-1], b[:-1], 10),
            "token hash sees order": token_hash([1, 2, 3]) != token_hash([1, 3, 2]),
            "all experts in memory passes": not_in_memory(full_cache + "SLRU=100.0%", 1, True) == [] and not_in_memory(full_cache, 1, False) == [],
            "a small expert cache fails": all(not_in_memory("ClassLRU=143..256/layer SLRU=100.0%", 1, d) for d in (True, False)),
            "no expert cache line fails": all(not_in_memory("SLRU=100.0%", 1, d) for d in (True, False)),
            "drafting without the 100% line fails": bool(not_in_memory(full_cache, 1, True)) and bool(not_in_memory(full_cache + "SLRU=100.0%", 2, True)),
            "experts missing in one run fails": bool(not_in_memory(full_cache + "SLRU=100.0% SLRU=64.5%", 2, True)),
            "score tool: agreement passes": tool_agrees([["0", "9", "5", "16.5", "16.5", "0.004", "0"]] * 192),
            "score tool: another best token fails": not tool_agrees([["0", "9", "5", "16.5", "16.5", "0.004", "0"]] * 191 + [["0", "9", "5", "16.4", "16.5", "0.004", "0"]]),
            "score tool: one score off fails": not tool_agrees([["0", "9", "5", "16.5", "16.5", "0.4", "1"]] + [["0", "9", "5", "16.5", "16.5", "0.004", "0"]] * 191),
            "score tool: a missing position fails": not tool_agrees([["0", "9", "5", "16.5", "16.5", "0.004", "0"]] * 191),
            "missing logits file fails": compare_eval(t / "none", t / "none")["verdict"] == "FAIL",
            "complete session qualifies": problems(v_full_ok) == [],
            "legacy session without scope blocks": len(problems(legacy_no_scope)) >= 1 and correctness(legacy_no_scope) == {},
            "legacy 3-prompt full session blocks": len(problems(legacy_3prompt)) >= 1 and correctness(legacy_3prompt) == {},
            "skipped comparison blocks": any("missing" in x for x in problems(ses(results=make_res(full_req)[:-1]))),
            "failed comparison blocks": len(problems(v_full_fail)) == 1,
            "inexact rows block": len(problems(ses(results=make_res(full_req, {("rows", "code_edit", "copy"): "DIFFERENT"})))) == 1,
            "a comparison recorded twice blocks": len(problems(ses(results=make_res(full_req) + make_res(full_req)[:1]))) == 1,
            "empty session blocks": len(problems({})) >= 2,
            "failed launch blocks": len(problems(ses(bad=["exit code 1"]))) == 1,
            "interrupted session blocks": len(problems(ses(finished=False))) == 1,
            "unchecked caches block": len(problems(ses(protected_changes=None))) == 1,
            "different cache size blocks": len(problems(ses(launches=[dict(name=str(c), bad=[], work="code_edit", tag="used", config=dict(flags=[], expert_cache_mib=c)) for c in (16000, 8000)]))) == 1,
            "a gap without split v0.2.5 paths blocks": len(problems(ses(results=split_copy_no_paths))) == 1,
            "a gap with split v0.2.5 paths is listed": problems(ses(results=split_copy_res)) == [] and gaps(ses(results=split_copy_res)) == {("code_edit", "copy")},
            "split-path gap uses WITH GAPS label": "WITH GAPS" in status_label(ses(results=split_copy_res), "v") and "every planned comparison" not in status_label(ses(results=split_copy_res), "v").lower(),
            "short verify is labeled narrowed scope": status_label(v_short_ok, "v").startswith("SHORT QUALIFIED") and "not full pack qualification" in status_label(v_short_ok, "v").lower(),
            "a gap is never counted as faster": "| faster |" not in table(full, correctness(ses(results=split_copy_res))) and "not counted" in table(full, correctness(ses(results=split_copy_res))),
            "a gap cannot excuse `off`": len(problems(ses(results=split_off_res))) == 1,
            "a gap cannot excuse `decode_opt`": len(problems(ses(results=split_dec_res))) == 1,
            "a gap cannot excuse `wide_spread`": len(problems(ses(results=split_ws_res))) == 1,
            "real order: token diff beats copy gap": correctness(ses(results=split_copy_tok_fail)).get(("code_edit", "copy")) == "FAIL" and len(problems(ses(results=split_copy_tok_fail))) == 1,
            "real order: broken capture beats copy gap": correctness(ses(results=split_copy_cap_fail)).get(("code_edit", "copy")) == "FAIL" and len(problems(ses(results=split_copy_cap_fail))) == 1,
            "complete timing can count": "| faster |" in table(full, ok_arms),
            "unverified workload is not counted": "| faster |" not in "\n".join(timing_table(bench_ses(full_unver, plan=plan_unver), "release", "decode_tps", "tok/s", ok_arms)) and "workload not verified" in "\n".join(timing_table(bench_ses(full_unver, plan=plan_unver), "release", "decode_tps", "tok/s", ok_arms)),
            "stopped session discards all timings": "| faster |" not in table(full, ok_arms, finished=False) and "incomplete: not counted" in table(full, ok_arms, finished=False),
            "missing round is not counted": "| faster |" not in table(full[:-1], ok_arms) and "incomplete" in table(full[:-1], ok_arms),
            "failed launch is not counted": "| faster |" not in table(full[:-1] + [shot("copy", 3, ["exit code 1"])], ok_arms),
            "failed baseline blocks its workload": "| faster |" not in table([shot("release", 0, ["x"])] + full[1:], ok_arms),
            "different tokens are not counted": "| faster |" not in table(other, ok_arms),
            "unchecked arm is not counted": "| faster |" not in table(full, {"off": "PASS"}),
            "failed noise arm blocks": "| faster |" not in table(full, {"off": "FAIL", "copy": "PASS"}),
            "short pass cannot override failed full": overall_status([("v1", v_full_fail), ("v2", v_short_ok)], prov_stub)[1] and verify_for_bench(b_def, select_verifies([("v1", v_full_fail), ("v2", v_short_ok)], prov_stub))[0] == "v1",
            "8192 pass cannot override failed full": overall_status([("v1", v_full_fail), ("v2", v_8192_ok)], prov_stub)[1] and verify_for_bench(b_def, select_verifies([("v1", v_full_fail), ("v2", v_8192_ok)], prov_stub))[0] == "v1",
            "failed 8192 blocks overall qualification": bool(overall_status([("v1", v_full_ok), ("v2", v_8192_fail)], prov_stub)[1]),
            "8192 verify cannot gate default bench": verify_for_bench(b_def, select_verifies([("v1", v_8192_ok)], prov_stub)) == (None, None),
            "stale build verify cannot gate bench": verify_for_bench(b_def, select_verifies([("v1", v_stale_ok)], prov_stub)) == (None, None),
            "matching retry supersedes failed full": not overall_status([("v1", v_full_fail), ("v2", v_full_ok)], prov_stub)[1] and verify_for_bench(b_def, select_verifies([("v1", v_full_fail), ("v2", v_full_ok)], prov_stub))[0] == "v2",
            "e2e report: failed full + short blocks": e2e_died and "NOT QUALIFIED" in e2e_md and "| faster |" not in e2e_md,
            "e2e report: matching retry qualifies": not e2e2_died and "QUALIFIED (`verify_20261224_020000`)" in e2e2_md and "| faster |" in e2e2_md,
            "e2e report: short only is SHORT QUALIFIED": not e2e3_died and "SHORT QUALIFIED (`verify_20261224_010000`)" in e2e3_md and "not full pack qualification" in e2e3_md.lower() and "| faster |" in e2e3_md,
            "e2e report: 8192 verify omits def bench": not e2e4_died and "chunk=8192 only" in e2e4_md and "| faster |" not in e2e4_md and "no compatible verify session" in e2e4_md,
            "e2e report: failed 8192 blocks all counts": e2e5_died and "NOT QUALIFIED" in e2e5_md and "| faster |" not in e2e5_md,
            "e2e report: full pass + short fail blocks": e2e6_died and "NOT QUALIFIED" in e2e6_md and "| faster |" not in e2e6_md,
            "e2e report: interrupted retry blocks pass": e2e7_died and "NOT QUALIFIED" in e2e7_md and "| faster |" not in e2e7_md,
            "early-stop saves scope and retry qualifies": verify_scope(early_saved) == "full" and not early_saved["finished"] and not e2e8_died and "QUALIFIED (`verify_20261224_020000`)" in e2e8_md and "| faster |" in e2e8_md,
            "verify --chunk 8192 uses scoped label": "chunk=8192 only" in status_label(v_8192_ok, "v") and "not default-chunk qualification" in status_label(v_8192_ok, "v").lower(),
            "e2e report: prefill meta + 4k/32k gate": not e2e9_died and not e2e9s_died and "| 24000 | 100.0% | 0.0 | 18000 | chained 96 | 0.4 to 0.4 |" in e2e9_md and bool(pf4_row) and "| faster |" in pf4_row[0] and bool(pf32_row) and "| faster |" in pf32_row[0] and bool(pf32_short_row) and "workload not verified" in pf32_short_row[0] and "| faster |" not in pf32_short_row[0],
            "malformed verify lacking tag fails closed": bool(problems(v_missing_tag)) and correctness(v_missing_tag) == {},
            "malformed bench lacking tag not counted": not e2e10_died and "| faster |" not in e2e10_md and "incomplete: not counted" in e2e10_md,
            "short refuses unverified custom --work": short_refused,
            "short refuses unverified custom --arms": short_arms_refused,
            "default prefill suite is 100% verified": all((w, a) in {(x[1], x[2]) for x in full_req} for w in SUITES["prefill"][1] for a in SUITES["prefill"][0] if a != "release"),
            "default decode suite is 100% verified": all((w, a) in {(x[1], x[2]) for x in full_req} for w in SUITES["decode"][1] for a in SUITES["decode"][0] if a != "release"),
            "near-tie within 0.02 matches exact hash": tie_ok and len(tie_list) == 1 and tie_list[0]["pos"] == 1 and tie_list[0]["app_token"] == 9,
            "near-tie wider than 0.02 is refused": not wide_ok,
            "near-tie with wrong hash is refused": not wrong_ok,
            "too many near-ties fail closed": not many_ok,
        }
    for k, v in tests.items():
        print("%-42s %s" % (k, "ok" if v else "FAILED"))
    if not all(tests.values()):
        die("the comparer is not working")


# ---------------------------------------------------------------- correctness
def verify(args):
    selftest()
    decode, prefill, evals, decode_arms, works, required = verify_plan(args.short)
    scope = "short" if args.short else "full"
    s, results = Session(args, "verify", extra=dict(scope=scope, short=bool(args.short), required=required, results=[])), []
    model, tool = s.weights / "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", s.out / "row_scores"
    first = lambda r: r["runs"].get("RUN1_COLD", {})

    def record(check, work, arm, verdict, **more):
        results.append(dict(check=check, work=work, arm=arm, verdict=verdict, **more))
        s.save(scope=scope, short=bool(args.short), required=required, results=results)
        print("   %-7s %-10s %-9s %-10s %s" % (check, work, arm, verdict, more.get("note") or more.get("why") or
              ("%s of %s identical" % (more["identical"], more.get("rows", more.get("positions"))) if "identical" in more else "")), flush=True)

    def scores(a, b=None):
        cmd = [str(tool), str(model)]
        for side in filter(None, (a, b)):
            f = Path(str(side["dump"]) + ".idx")
            f.write_bytes(array.array("i", side["index"]).tobytes())
            cmd += [str(side["dump"]), str(f)]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        lines = [l.split("\t") for l in p.stdout.splitlines()]
        if p.returncode or len(lines) != len(a["index"]):
            raise ValueError("row_scores failed: " + (p.stderr.strip() or "%d lines" % len(lines)))
        return lines

    def capture(arm, work, tag, env, extra=()):
        """One launch with its rows. Usable only if the rows, turned into tokens, reproduce the app's own token hash."""
        path = s.dir / ("rows_%s_%s_%s" % (work, arm, tag))
        r = s.launch(arm, work, tag, env={"Q4H_DUMP_HEAD": str(path), **env}, extra=extra)
        run, c = first(r), dict(launch=r, run=first(r), dump=Path(str(path) + ".verify"), bad=list(r["bad"]))
        try:
            if c["bad"] or not c["dump"].is_file():
                raise ValueError("; ".join(c["bad"]) or "no rows were written")
            c["bad"] = signal_check(c["dump"], 4 * ROW, "f")
            c["cycles"] = schedule(Path(r["log"]).read_text(errors="replace"), run, c["dump"].stat().st_size // (4 * ROW))
            c["tokens"] = run["tokens"] + 1   # the app does not count the first token
            c["index"] = row_index(c["cycles"], c["tokens"])
            c["rows"] = read_rows(c["dump"], c["index"])
            table = scores(c)
            ok_hash, near_ties = match_hash_with_near_ties(table, run["hash"])
            if not ok_hash:
                raise ValueError("the rows do not reproduce the app's token hash, so they cannot be matched to tokens")
            if near_ties:
                c["near_ties"] = near_ties
                r["near_ties"] = near_ties
                print("   note    %-10s %-9s hash matched via %d near-tie(s): %s" % (
                    work, arm, len(near_ties),
                    ", ".join("pos %d (%d->%d, gap=%.4f)" % (x["pos"], x["score_top1"], x["app_token"], x["gap"]) for x in near_ties)
                ), flush=True)
            shown = [(int(i), float(v)) for i, v in re.findall(r"(\d+)\((-?[\d.]+),'", run.get("top5", ""))]
            mine = dict((int(i), float(v)) for i, v in (x.split(":") for x in table[0][2].split(",")))
            if len(shown) != 5 or any(abs(mine.get(i, 1e9) - v) > 0.002 for i, v in shown):
                raise ValueError("the first row does not reproduce the app's own top-five scores")
        except ValueError as e:
            c["bad"] = c["bad"] or [str(e)]
        return c

    def rows(work, arm, ref, c, note):
        bad = ref["bad"] + c["bad"]
        if not bad and c["cycles"] != ref["cycles"]:
            bad = ["the two runs verified different numbers of rows per cycle, so this is not a same-width comparison"]
        if bad:
            return record("rows", work, arm, "FAIL", why=bad)
        cmp = compare_rows(ref["rows"], c["rows"], ref["tokens"])
        record("rows", work, arm, "EXACT" if cmp["identical"] == cmp["rows"] else "DIFFERENT", compared_with=note, **cmp)

    def tokens(work, arm, ref, c):
        bad = ref["bad"] + c["bad"]
        same = not bad and c["run"]["hash"] == ref["run"]["hash"] and c["tokens"] == ref["tokens"]
        record("tokens", work, arm, "FAIL" if bad else "SAME" if same else "DIFFERENT", copied=c["launch"].get("copied"), draft=draft_stats(c["run"]),
               release_draft=draft_stats(ref["run"]), **({"why": bad} if bad else {"note": "%d tokens" % c["tokens"]}))

    def measure(work, arm, ref, c):
        """How far the real token scores move. A measurement next to the release's own movement, with no pass limit."""
        bad = ref["bad"] + c["bad"] + ([] if tool_ok else ["row_scores did not reproduce the app's full-vocabulary scores"])
        if not bad and c["run"]["hash"] != ref["run"]["hash"]:
            bad = ["different tokens, so scores cannot be compared token by token"]
        if bad:
            return record("scores", work, arm, "UNSUPPORTED", why=bad)
        t = scores(ref, c)
        top, kl = sorted(float(x[5]) for x in t), sorted(float(x[7]) for x in t)
        q = lambda v, p: v[min(len(v) - 1, int(p * len(v)))]
        record("scores", work, arm, "MEASURED", tokens=len(t), same_best=sum(x[1] == x[3] for x in t), same_top5=sum([y.split(":")[0] for y in x[2].split(",")] == [y.split(":")[0] for y in x[4].split(",")] for x in t),
               top5_change=[q(top, .5), q(top, .99), top[-1]], kl=[q(kl, .5), q(kl, .99), kl[-1]],
               note="%d tokens, top-five change median %.3f / 99%% %.3f / max %.3f, KL median %.1e / 99%% %.1e / max %.1e" % (len(t), q(top, .5), q(top, .99), top[-1], q(kl, .5), q(kl, .99), kl[-1]))

    # Full-vocabulary logits at 192 prompt positions, for the prefill kernels (this hook turns the trim off). `off` also
    # saves the row behind each position: row_scores must reproduce all of the app's scores from it before anything uses it.
    tool_ok = True
    for work in evals:
        files, dump = {}, s.dir / ("rows_%s_off_eval" % work)
        for arm in ("release", "off", "kernels", "exact4"):
            path = s.dir / ("eval_%s_%s" % (work, arm))
            r = s.launch(arm, work, "eval", env={"Q4H_PF_EVAL": str(path), **({"Q4H_DUMP_HEAD": str(dump)} if arm == "off" else {})})
            files[arm] = None if r["bad"] else path
        for arm in ("off", "kernels", "exact4"):
            record("logits", work, arm, **compare_eval(files["release"], files[arm]))
        kept, index = Path(str(dump) + ".eval"), s.dir / ("index_%s" % work)
        def against_app(order):
            index.write_bytes(array.array("i", order).tobytes())
            p = subprocess.run([str(tool), str(model), str(kept), str(index), str(files["off"])], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
            return p, [l.split("\t") for l in p.stdout.splitlines()]
        shifted = against_app([(i + 1) % 192 for i in range(192)])   # control: rows one position off must not agree
        p, got = against_app(range(192))
        good = p.returncode == 0 and tool_agrees(got) and shifted[0].returncode == 0 and len(shifted[1]) == 192 and all(int(g[6]) > 0 for g in shifted[1])
        tool_ok = tool_ok and good
        record("tool", work, "off", "AGREES" if good else "UNSUPPORTED", **({"note": "192 positions x 248,320 scores, largest difference %.5f, best token holds the app's highest score at all 192; rows shifted by one all refused" % max(float(g[5]) for g in got)} if good else
               {"why": [p.stderr.strip() or "%d positions; %d scores outside the limit; %d best tokens without the app's highest score; %d shifted rows not refused" % (len(got), sum(int(g[6]) for g in got), sum(g[3] != g[4] for g in got), sum(int(g[6]) == 0 for g in shifted[1]))]}))
    LOG, CYC = {"Q4H_DRAFT_LOG": "1"}, {"Q4H_CYCLE_LOG": "1"}
    for work in works:
        # v0.2.5 has two verify paths: chained on the GPU (what people run) and unchained (used while logging drafts, and
        # beyond position 6,144). It can save rows only when unchained, and on some chips the two give different text in
        # v0.2.5 itself. Tokens are compared with the chained release. Rows need the unchained one: where the two paths
        # agree, the candidate's normal run must match its rows; where they do not, the candidate runs unchained as well.
        ref = capture("release", work, "w7", LOG)
        r = s.launch("release", work, "plain")
        plain = dict(launch=r, run=first(r), bad=list(r["bad"]), tokens=first(r).get("tokens", -1) + 1)
        paths = path_verdict(plain, ref)
        record("paths", work, "release", paths, chained=[plain["run"].get("hash"), draft_stats(plain["run"])], unchained=[ref["run"].get("hash"), draft_stats(ref["run"])],
               note={"SAME": "chained and unchained v0.2.5 agree", "DIFFERENT": "chained and unchained v0.2.5 give different text or drafts"}.get(paths, "could not be compared"))
        off = capture("off", work, "used", CYC)
        if paths == "DIFFERENT":
            rows(work, "off", ref, capture("off", work, "unchained", {**LOG, **CYC}), "release, both unchained")
        else:
            rows(work, "off", ref, off, "release")
        if results[-1]["verdict"] != "EXACT" and not ref["bad"]:
            ref["bad"] = ["the release log has no positions, and its rows do not match a position-checked run"]
        tokens(work, "off", plain, off)
        if not off["bad"] and not plain["bad"] and draft_stats(off["run"]) != draft_stats(plain["run"]):
            results[-1].update(verdict="FAIL", why=["draft counts differ from the release with every switch off"])
            s.save(results=results)
        for arm in works[work]:
            c = capture(arm, work, "used", CYC)
            tokens(work, arm, plain, c)
            if work in decode:
                if paths == "DIFFERENT" and (c["bad"] or off["bad"]):
                    record("rows", work, arm, "FAIL", why=c["bad"] + off["bad"])
                elif paths == "DIFFERENT" and c["cycles"] == off["cycles"]:   # same drafts/widths
                    rows(work, arm, off, c, "every switch off, same drafts")
                elif paths == "DIFFERENT" and arm == "copy":
                    record("rows", work, arm, "UNSUPPORTED", paths_differ=True, why="no reference: v0.2.5's own two verify paths differ on this prompt and copy altered draft cycles, so same-width verification is skipped")
                elif paths == "DIFFERENT":
                    record("rows", work, arm, "FAIL", why=["draft cycles differ from off on a split-path prompt"])
                elif arm in ("wide_spread", "decode_opt"):
                    rows(work, arm, ref, c, "release")
                else:   # the same copied drafts and widths, sent through v0.2.5's separate verify step instead of the new chained one
                    rows(work, arm, capture(arm, work, "samewidth", {**LOG, **CYC}), c, "the same drafts through the v0.2.5 verify step")
                results[-1]["copied"] = c["launch"].get("copied")
                measure(work, arm, off, c)
        if work in decode:
            measure(work, "release, 5 drafts instead of 7", ref, capture("release", work, "w5", LOG, ("-mtp", "5")))
        else:   # one token at a time: always the same width, and no drafter
            one = capture("release", work, "one", {}, ("-mtp", "0"))
            for arm in works[work]:
                rows(work, arm, one, capture(arm, work, "one", {}, ("-mtp", "0")), "release, one token at a time")
    s.finish(scope=scope, required=required, results=results, short=bool(args.short))
    ses_data = json.loads((s.dir / "session.json").read_text())
    wrong = problems(ses_data)
    if wrong:
        die("NOT QUALIFIED. Do not report timings from these builds.\n  " + "\n  ".join(wrong))
    left = sorted(gaps(ses_data))
    print("%s [%d of %d planned comparisons ran and passed]" % (status_label(ses_data, s.dir.name), len(required) - len(left), len(required)))


# ---------------------------------------------------------------- timing
def bench(args):
    s = Session(args, "bench_" + args.suite)
    arms, works = SUITES[args.suite]
    arms, works = args.arms or arms, args.work or works
    if "release" not in arms or "off" not in arms:
        die("timing needs both `release` (the baseline) and `off` (the noise check)")
    rounds = args.rounds or 6
    if rounds % 2:
        die("use an even number of rounds, so every order also runs in reverse")
    verified_pairs = {(w, a) for _, w, a in verify_plan(False)[5]}
    unver = [(w, a) for w in works for a in arms if a != "release" and (w, a) not in verified_pairs]
    if unver:
        print("WARNING: these workload/arm pairs are outside `verify` and will be marked unverified/uncounted in report.md: %s" % unver, flush=True)
    s.save(plan=[(w, a, i) for w in works for a in arms for i in range(rounds)])
    for work in works:
        for i in range(rounds):
            k = i // 2 % len(arms)
            order = arms[k:] + arms[:k]
            for arm in order if i % 2 == 0 else order[::-1]:
                s.launch(arm, work, "r%d" % i, runs=2, cell=arm, round=i)
                time.sleep(args.pause)
    s.finish(rounds=rounds)
    left_out = incomplete(json.loads((s.dir / "session.json").read_text()))
    if left_out:
        die("INCOMPLETE: these cells are not counted: %s" % sorted(left_out))


def margins(args):
    s = Session(args, "margins")
    grid, rounds = args.grid or MARGINS, args.rounds or 4
    if rounds % 2:
        die("use an even number of rounds, so every order also runs in reverse")
    works = args.work or ["c11", "prose", "tetris", "code_edit"]
    s.save(plan=[(w, g, i) for w in works for g in grid for i in range(rounds)])
    for work in works:
        for i in range(rounds):
            k = i // 2 * 3 % len(grid)
            order = grid[k:] + grid[:k]
            for g in order if i % 2 == 0 else order[::-1]:
                extra = () if g == "default" else ("-mtp_margin", g.split("/")[0], "-mtp_margin_hi", g.split("/")[1])
                s.launch("release", work, "%s_r%d" % (g.replace("/", "-"), i), runs=2, extra=extra, cell=g, round=i)
                time.sleep(args.pause)
    s.finish(rounds=rounds)
    left_out = incomplete(json.loads((s.dir / "session.json").read_text()))
    if left_out:
        die("INCOMPLETE: these cells are not counted: %s" % sorted(left_out))


# ---------------------------------------------------------------- report
def paired(rows, base, metric):
    """Per-round change against the baseline, in percent."""
    out = [100 * (rows[i][metric] / base[i][metric] - 1) for i in sorted(set(rows) & set(base)) if rows[i].get(metric) and base[i].get(metric)]
    return out


def fmt(ch):
    return "%+.1f%% (%+.1f to %+.1f)" % (statistics.median(ch), min(ch), max(ch)) if ch else "n/a"


def correctness(session):
    """PASS, FAIL, or GAP per arm and per (workload, arm). Fails closed on legacy/incomplete sessions and preserves FAIL over GAP."""
    sc = verify_scope(session)
    if sc == "unknown" or not session.get("finished") or session.get("protected_changes") != [] or settings_differ(session):
        return {}
    if any(l.get("bad") for l in session.get("launches", [])):
        return {}
    need = [tuple(x) for x in session.get("required", [])]
    if set(verify_plan(sc == "short")[5]) - set(need):
        return {}
    out = {}
    split_gaps = gaps(session)
    for check, work, arm in need:
        got = [r["verdict"] for r in session.get("results", []) if (r["check"], r["work"], r["arm"]) == (check, work, arm)]
        if check == "rows" and (work, arm) in split_gaps and got == ["UNSUPPORTED"]:
            if out.get((work, arm)) != "FAIL":
                out[(work, arm)] = "GAP"   # this workload is not counted for this arm; FAIL always takes precedence
            continue
        ok = (got == [PASSING.get(check)])
        out[arm] = "PASS" if ok and out.get(arm, "PASS") == "PASS" else "FAIL"
        if not ok:
            out[(work, arm)] = "FAIL"
        elif out.get((work, arm)) != "GAP":
            out[(work, arm)] = "PASS" if out.get((work, arm), "PASS") == "PASS" else "FAIL"
    return out


def timing_table(sess, baseline, metric, unit, checked=None):
    """`checked` holds the correctness verdict per arm and (work, arm), or None for the released app alone (margins)."""
    data, failed, holes = {}, [], incomplete(sess)
    usable = sess.get("finished") and sess.get("protected_changes") == [] and not settings_differ(sess)
    for l in sess["launches"]:
        if l["bad"]:
            failed.append("%s: %s" % (l["name"], "; ".join(l["bad"])))
            continue
        data.setdefault(l["work"], {}).setdefault(l["cell"], {})[l["round"]] = l["runs"]["RUN2_WARM"]
    lines = ["| Workload | Arm | Median %s | Change vs %s, median (range) | Tokens per cycle | Drafts accepted | ms per cycle | Same tokens | Reading |" % (unit, baseline),
             "|---|---|---|---|---|---|---|---|---|"]
    for work, arms in data.items():
        base = arms.get(baseline, {})
        noise = max(map(abs, paired(arms["off"], base, metric)), default=None) if "off" in arms else None
        hashes = {d.get("hash") for d in base.values()}
        for name, rs in arms.items():
            ch = paired(rs, base, metric)
            same = {d.get("hash") for d in rs.values()} == hashes and len(hashes) == 1
            if name == baseline:
                say = "baseline" if (work, name) not in holes else "baseline incomplete"
            elif name == "off":
                say = "noise check" if (work, name) not in holes and same else "noise check FAILED"
            elif not usable or {(work, name), (work, baseline)} & holes or (checked is not None and (work, "off") in holes):
                say = "incomplete: not counted"
            elif checked is not None and not checked:
                say = "not counted: no compatible verify session"
            elif checked is not None and checked.get("off") != "PASS":
                say = "not counted: `off` is not proven equal to the release"
            elif not same:
                say = "tokens differ: not counted"
            elif checked is not None and (checked.get((work, name)) == "FAIL" or checked.get(name) == "FAIL"):
                say = "not counted: correctness FAIL"
            elif checked is not None and checked.get((work, name)) == "GAP":
                say = "same tokens, but rows could not be checked: not counted"
            elif checked is not None and checked.get((work, name)) is None:
                say = "not counted: workload not verified"
            elif checked is not None and (checked.get((work, name)) != "PASS" or checked.get(name) != "PASS"):
                say = "not counted: correctness %s" % (checked.get((work, name)) if checked.get((work, name)) != "PASS" else checked.get(name, "not checked"))
            elif len(ch) < 4:
                say = "too few rounds"
            elif noise is not None and abs(statistics.median(ch)) > noise and (min(ch) > 0 or max(ch) < 0):
                say = "faster" if min(ch) > 0 else "slower"
            elif noise is None and (min(ch) > 0 or max(ch) < 0):
                say = "same direction every round, no noise check"
            else:
                say = "within noise"
            med = lambda k: statistics.median([d[k] for d in rs.values() if d.get(k) is not None] or [0])
            per = statistics.median([(d["accepted"] + d["cycles"]) / d["cycles"] for d in rs.values() if d.get("cycles")] or [0])
            acc = 100 * med("accepted") / med("drafted") if med("drafted") else 0
            lines.append("| %s | %s | %.1f | %s | %.2f | %.0f%% | %.1f | %s | %s |" % (work, name, med(metric), "" if name == baseline else fmt(ch), per, acc, med("cycle_ms"), "yes" if same else "no", say))
    return lines + [""] + (["Failed launches:"] + ["- " + f for f in failed] + [""] if failed else [])


def _norm_key(d):
    return json.dumps(d, sort_keys=True) if isinstance(d, dict) else None


def select_verifies(sessions, prov):
    """Latest verify session per (scope, chunk, app_hashes, arms_env) matching current build provenance.
    Preserves valid matching retries without letting a narrower scope or different chunk override another group."""
    cur_hashes = {a: prov[a]["app_sha256"] for a in ("release", "candidate")} if prov else None
    latest = {}
    for name, s in sessions:
        if s.get("phase") != "verify":
            continue
        sc = verify_scope(s)
        if cur_hashes and s.get("app_hashes") != cur_hashes:
            continue
        key = (sc, s.get("chunk"), _norm_key(s.get("app_hashes")), _norm_key(s.get("arms_env")))
        latest[key] = (name, s)
    return latest


def verify_for_bench(bench_s, latest_verifies):
    """Find the compatible verify session for a timing session (exact chunk, build hashes, and arm switches).
    If a matching full verify exists (even if FAILED), a narrower short verify can never override it."""
    ah, ae = _norm_key(bench_s.get("app_hashes")), _norm_key(bench_s.get("arms_env"))
    if not ah or not ae:
        return (None, None)
    ch = bench_s.get("chunk")
    full_key = ("full", ch, ah, ae)
    if full_key in latest_verifies:
        return latest_verifies[full_key]
    short_key = ("short", ch, ah, ae)
    if short_key in latest_verifies:
        return latest_verifies[short_key]
    return (None, None)


def status_label(sess, name):
    """Human-readable qualification status for a single verify session."""
    wrong = problems(sess or {})
    if wrong:
        return "NOT QUALIFIED. " + "; ".join(wrong)
    left = sorted(gaps(sess))
    sc = verify_scope(sess)
    ch = (sess or {}).get("chunk")
    prefix = "SHORT QUALIFIED" if sc == "short" else "QUALIFIED"
    ch_note = (" (chunk=%s only — not default-chunk qualification)" % ch) if ch else ""
    if left:
        tail = (" (narrowed short subset — not full pack qualification)." if sc == "short" else ".") + gap_note(left)
        return "%s WITH GAPS (`%s`)%s%s" % (prefix, name, ch_note, tail)
    if sc == "short":
        return "SHORT QUALIFIED (`%s`)%s. Narrowed short subset passed — not full pack qualification." % (name, ch_note)
    return "QUALIFIED (`%s`)%s. Every planned comparison ran and passed." % (name, ch_note)


def overall_status(sessions, prov):
    """Aggregate qualification status across all current-build verify groups in OUT.
    Every present (scope, chunk) group must pass; a narrower short or alternate-chunk pass never masks a failed full run."""
    all_v = [(n, s) for n, s in sessions if s.get("phase") == "verify"]
    if not all_v:
        return "NOT QUALIFIED. no verify session in output folder", ["no verify session"]
    latest = select_verifies(sessions, prov)
    if not latest:
        return "NOT QUALIFIED. no verify session matches current build hashes/provenance", ["no compatible verify session"]
    bad_msgs = []
    for (_, _, _, _), (n, s) in latest.items():
        w = problems(s)
        if w:
            bad_msgs.append("`%s` (%s, chunk=%s): %s" % (n, verify_scope(s), s.get("chunk"), "; ".join(w)))
    if bad_msgs:
        return "NOT QUALIFIED. " + " | ".join(bad_msgs), bad_msgs
    # All present current-build verify groups passed; prefer full default-chunk as headline if present
    cur_keys = list(latest.items())
    full_def = [(n, s) for (sc, ch, _, _), (n, s) in cur_keys if sc == "full" and ch is None]
    if full_def:
        n, s = full_def[-1]
        extra = [("%s (chunk=%s)" % (vn, vs.get("chunk"))) for (sc, ch, _, _), (vn, vs) in cur_keys if vn != n]
        base = status_label(s, n)
        return (base + (" Additional verified sessions: %s." % ", ".join(extra) if extra else "")), []
    n, s = cur_keys[-1][1]
    return status_label(s, n), []


def report(args):
    out, sessions = args.out, []
    for f in sorted(out.glob("*/session.json")):
        if not f.parent.name.startswith("invalid"):
            sessions.append((f.parent.name, json.loads(f.read_text())))
    discarded = sorted(f.parent.name for f in out.glob("invalid*/session.json"))
    if not sessions:
        die("no sessions in %s" % out)
    prov, info = json.loads((out / "provenance.json").read_text()), sessions[0][1]["info"]
    h = info["host"]
    latest_v = select_verifies(sessions, prov)
    headline, wrong = overall_status(sessions, prov)
    L = ["# v0.2.6 candidates vs released v0.2.5: %s" % h["chip"], "",
         "Results are for this machine only: %s, %s GPU cores, %s GiB, macOS %s (%s), %s." % (h["model"], h["gpu_cores"], h["memory_gib"], h["macos"], h["build"], h["xcode"]), "",
         "| Build | Commit | App SHA-256 | Shader text matches header |", "|---|---|---|---|"]
    L[2:2] = ["**Correctness: %s**" % headline, ""]
    if discarded:
        L[4:4] = ["Discarded sessions, kept but not counted: %s." % ", ".join(discarded), ""]
    L += ["| %s | `%s` | `%s` | %s |" % (k, v["commit"], v["app_sha256"], all(x["identical_text"] for x in v["shaders"].values())) for k, v in prov.items() if "commit" in v] + [""]
    for name, s in sessions:
        L += ["## " + name, "", "Power %s to %s. Protected files: %d checked, %s changed. Allowed other processes: %s." % (
            s["info"]["power"]["mode"], s.get("power_end", {}).get("mode", "unknown (session did not finish)"), s["protected_files"],
            "not rechecked" if s["protected_changes"] is None else len(s["protected_changes"]), s["info"]["allowed_pids"] or "none"), ""]
        paths = {}
        for l in s["launches"]:
            c, w = l.get("config"), paths.setdefault(l.get("arm", "unknown"), {"cache": set(), "mem": set(), "ssd": set(), "free": [], "path": {}, "wait": []})
            if isinstance(c, dict):
                if "expert_cache_mib" in c:
                    w["cache"].add(str(c["expert_cache_mib"]))
                w["mem"].update(c.get("experts_in_memory", ()))
                w["ssd"].update(c.get("ssd_mb_per_cycle", ()))
                w["free"] += map(float, c.get("free_memory_mb", ()))
                w["wait"] += map(float, c.get("draft_wait_ms_per_cycle", ()))
                for k, n in c.get("cycles_by_path", {}).items():
                    w["path"][k] = w["path"].get(k, 0) + n
        L += ["| Arm | Expert cache, MiB | Experts in memory | SSD reads per cycle, MB | Least free memory, MB | Cycles by drafting path | Wait for drafts, ms per cycle |", "|---|---|---|---|---|---|---|"]
        for arm, w in paths.items():
            L.append("| %s | %s | %s%% | %s | %.0f | %s | %s |" % (arm, "/".join(sorted(w["cache"])), "/".join(sorted(w["mem"])), "/".join(sorted(w["ssd"])), min(w["free"], default=0),
                     ", ".join("%s %d" % x for x in w["path"].items()) or "not logged in timed runs", "%.1f to %.1f" % (min(w["wait"]), max(w["wait"])) if w["wait"] else ""))
        L.append("")
        if s["phase"] == "verify":
            L += ["| Check | Workload | Arm | Verdict | Identical | Copied cycles, tokens accepted | Drafted / accepted (release) | Note |", "|---|---|---|---|---|---|---|---|"]
            for r in s.get("results", []):
                d, rd, cp = r.get("draft"), r.get("release_draft"), r.get("copied")
                L.append("| %s | %s | %s | **%s** | %s | %s | %s | %s |" % (r["check"], r["work"], r["arm"], r["verdict"], "%s of %s" % (r["identical"], r.get("rows", r.get("positions"))) if "identical" in r else "",
                         "%d of %d, %d/%d" % tuple(cp) if cp else "", "%s/%s (%s/%s)" % (d["drafted"], d["accepted"], rd["drafted"], rd["accepted"]) if d else "",
                         "; ".join(r["why"]) if isinstance(r.get("why"), list) else r.get("why") or r.get("note") or ("compared with " + r["compared_with"] if r.get("compared_with") else "")))
            L.append("")
        elif s["phase"] == "margins":
            L += timing_table(s, "default", "decode_tps", "tok/s")
        elif s["phase"] == "bench_prefill":
            vn, vs = verify_for_bench(s, latest_v)
            checked = {} if not vs else ({k: ("NOT QUALIFIED" if (wrong and v == "PASS") else v) for k, v in correctness(vs).items()} or ({"off": "NOT QUALIFIED"} if wrong else {}))
            L += (["Verified against: `%s` (%s, chunk=%s)." % (vn, verify_scope(vs), vs.get("chunk")), ""] if vn else ["Verified against: none (no compatible verify session).", ""])
            L += timing_table(s, "release", "prefill_tps", "prefill t/s", checked)
        else:
            vn, vs = verify_for_bench(s, latest_v)
            checked = {} if not vs else ({k: ("NOT QUALIFIED" if (wrong and v == "PASS") else v) for k, v in correctness(vs).items()} or ({"off": "NOT QUALIFIED"} if wrong else {}))
            L += (["Verified against: `%s` (%s, chunk=%s)." % (vn, verify_scope(vs), vs.get("chunk")), ""] if vn else ["Verified against: none (no compatible verify session).", ""])
            L += timing_table(s, "release", "decode_tps", "tok/s", checked)
    text = "\n".join(L)
    for _, s in sessions:   # names of a contributor's other apps are nobody's business
        s["info"]["large_processes"] = [re.sub(r"^.*\) ", "", x) for x in s["info"].get("large_processes", [])]
        for use in [s["info"].get("left_open", {})] + [l.get("left_open", {}) for l in s["launches"]]:
            for u in use.values():
                u["started_and_path"] = "removed"
    scrub = lambda t: t.replace(str(out), "OUT").replace(str(Path.home()), "~")
    (out / "report.md").write_text(scrub(text))
    (out / "results.json").write_text(scrub(json.dumps({"provenance": prov, "sessions": dict(sessions)}, indent=1)))
    print(scrub(text))
    print("\nwritten: %s and results.json. Read both before sharing them." % (out / "report.md"))
    if wrong:
        die("NOT QUALIFIED: see the first lines of the report.")


def short(args):
    """One bounded command for a shared machine."""
    if args.work and any(w != "code_edit" for w in args.work):
        die("`short` verifies decode only on `code_edit`; omit `--work` or run full `verify` + `bench` for %s" % [w for w in args.work if w != "code_edit"])
    if args.arms and any(a not in SUITES["decode"][0] for a in args.arms):
        die("`short` verifies decode only on %s; omit `--arms` or run full `verify` + `bench` for %s" % (SUITES["decode"][0], [a for a in args.arms if a not in SUITES["decode"][0]]))
    build(args)
    args.short, args.suite, args.rounds, args.work = True, "decode", args.rounds or 4, ["code_edit"]
    try:
        verify(args)
        bench(args)
    finally:
        report(args)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["selftest", "preflight", "build", "verify", "bench", "margins", "report", "short"])
    p.add_argument("--out", type=Path, help="fresh folder for builds and results")
    p.add_argument("--baseline", default=BASE_COMMIT)
    p.add_argument("--suite", choices=list(SUITES), default="decode")
    p.add_argument("--rounds", type=int, help="even number; default 6, margins 4")
    p.add_argument("--minutes", type=float, help="stop launching after this many minutes")
    p.add_argument("--arms", nargs="+", choices=list(ARMS))
    p.add_argument("--work", nargs="+", choices=list(WORK))
    p.add_argument("--grid", nargs="+", metavar="LO/HI")
    p.add_argument("--short", action="store_true", help="smaller correctness plan")
    p.add_argument("--pause", type=float, default=2, help="seconds between launches")
    p.add_argument("--timeout", type=int, default=300, help="seconds per launch")
    p.add_argument("--allow-pid", type=int, nargs="*", default=[], help="idle Forge processes that may stay open; recorded in the report")
    p.add_argument("--other-chip", action="store_true")
    p.add_argument("--chunk", type=int, choices=[8192], help="verify only: use M5 Ultra's prompt chunk size on another chip")
    a = p.parse_args()
    if a.chunk and a.cmd != "verify":
        die("--chunk is for `verify` only, so its results cannot mix with timings")
    a.end = time.time() + 60 * a.minutes if a.minutes else None
    if a.cmd not in ("selftest", "preflight"):
        if not a.out:
            die("--out DIR is required")
        a.out = a.out.expanduser().resolve()
        if a.cmd in ("build", "short"):
            a.out.mkdir(parents=True, exist_ok=True)
    {"selftest": selftest, "preflight": preflight, "build": build, "verify": verify, "bench": bench, "margins": margins, "report": report, "short": short}[a.cmd](a)


if __name__ == "__main__":
    main()
