"""M6 dual-ANE startup guard before the first bonded-only (mode 2) model load of a boot.

On M6, forge compiles bonded-only ANE programs (MPSGRAPH_ANE_BONDED_COMPILE_MODE=2, scripts/ane_compile_mode.py).
Right after a reboot the ANE driver's load balancer has not switched to bonded dispatch yet; a bonded-only request
then hangs about 100 s and the kernel keeps retrying it until the next reboot. The guard (github.com/Anemll/
ane-bonded-guard) warms the load balancer up with a small dual-variant model, checks that a bonded-only probe runs
quickly with no kernel retry errors, and writes a marker for this boot in /tmp. ensure() reads that marker in about a
millisecond and runs the guard only when it is missing; a failed guard stops the load (fail closed).

Run the guard on every Mac that loads mode-2 models (both Macs of a two-Mac setup).

Where the guard is looked up: $ANE_BONDED_GUARD (its checkout, or ane_bonded_guard.py), then ane-bonded-guard next to
this repository, then ~/.anemll-forge/ane-bonded-guard. Install:
    git clone https://github.com/Anemll/ane-bonded-guard ~/.anemll-forge/ane-bonded-guard
    make -C ~/.anemll-forge/ane-bonded-guard
Env: ANE_BONDED_WARMUP=0 skips the guard (at your own risk), =force re-runs it; ANE_BONDED_GUARD_PYTHON, a Python with
coremltools + coreai_torch, is only needed if the guard's two small test models are not built yet."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER_PREFIX = "/tmp/anemll_ane_bonded_unlocked_"
GUARD_FILE = "ane_bonded_guard.py"
GUARD_TIMEOUT_S = 3600  # the guard bounds its own steps; this is a backstop
_done = False  # one check per process


class GuardError(RuntimeError):
    """The ANE startup guard did not pass: loading a bonded-only model now could hang the ANE until a reboot."""


def boot_id() -> str | None:
    """kern.bootsessionuuid, the key of the guard's marker (fixed for the whole boot)."""
    try:
        sid = subprocess.run(["sysctl", "-n", "kern.bootsessionuuid"], capture_output=True, text=True,
                             timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return sid.upper() if re.fullmatch(r"[0-9A-Fa-f]{8}(-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}", sid) else None


def marker_ok(bid: str | None = None) -> bool:
    """This boot's guard marker exists and records a passed probe."""
    bid = bid or boot_id()
    if not bid:
        return False
    try:
        data = json.loads(Path(f"{MARKER_PREFIX}{bid}").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return data.get("boot_id") == bid and data.get("mode2_probe_ok") is True


def find_guard() -> Path | None:
    env = os.environ.get("ANE_BONDED_GUARD", "").strip()
    places = [Path(env).expanduser()] if env else []
    places += [ROOT.parent / "ane-bonded-guard", Path.home() / ".anemll-forge" / "ane-bonded-guard"]
    for p in places:
        f = p if p.name == GUARD_FILE else p / GUARD_FILE
        if f.is_file():
            return f
    return None


def ensure(mode: int | None, log=print) -> None:
    """Return when a bonded-only load is safe on this boot; raise GuardError otherwise. No-op unless mode == 2."""
    global _done
    if _done or mode != 2:
        return
    setting = os.environ.get("ANE_BONDED_WARMUP", "").strip().lower()
    if setting == "0":
        log("warning: ANE startup guard skipped (ANE_BONDED_WARMUP=0); a bonded-only load right after a reboot "
            "can hang the ANE until the next reboot")
        _done = True
        return
    if setting != "force" and marker_ok():
        _done = True
        return
    guard = find_guard()
    if guard is None:
        raise GuardError(
            "this M6 loads bonded-only ANE programs (compile mode 2), which can hang the ANE right after a reboot; "
            "forge runs the ANE startup guard first, and it is not installed. Install it:\n"
            "  git clone https://github.com/Anemll/ane-bonded-guard ~/.anemll-forge/ane-bonded-guard\n"
            "  make -C ~/.anemll-forge/ane-bonded-guard\n"
            "or point ANE_BONDED_GUARD at a checkout (ANE_BONDED_WARMUP=0 skips it, at your own risk)")
    log(f"[ane-guard] first bonded-only load of this boot: running the ANE startup guard ({guard})")
    cmd = [sys.executable, str(guard)]
    if os.environ.get("ANE_BONDED_GUARD_PYTHON"):
        cmd += ["--python", os.environ["ANE_BONDED_GUARD_PYTHON"]]
    if setting == "force":
        cmd.append("--force")
    try:
        rc = subprocess.run(cmd, timeout=GUARD_TIMEOUT_S).returncode
    except subprocess.TimeoutExpired:
        raise GuardError(f"the ANE startup guard did not finish in {GUARD_TIMEOUT_S} s") from None
    if rc == 3:
        raise GuardError("the ANE is stuck (the startup guard found a kernel retry loop that only a reboot clears): "
                         "reboot this Mac, then start again")
    if rc != 0:
        raise GuardError(f"the ANE startup guard failed (exit {rc}; its output is above); not loading bonded-only "
                         f"models on this boot until it passes")
    _done = True
