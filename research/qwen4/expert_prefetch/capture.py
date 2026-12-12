"""Capture fixed benchmark prompts from a signed diagnostic app on a local Duo."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

TRAIN = ["trace_math", "trace_travel", "trace_data", "trace_story", "trace_science", "trace_sql"]
VALID = ["code", "prose"]
TEST = ["prefill18k"]
BUNDLE = "com.anemll.forge"
BONDED = {"MPSGRAPH_ANE_BONDED_COMPILE_MODE": "2"}


def capture(device, directory, name, n, wide=False, distance=1):
    if distance not in (1, 2):
        raise ValueError("Expected a lookahead of one or two layers")
    out = directory / (name + ".bin")
    log = out.with_suffix(".log")
    if out.exists() or log.exists():
        raise FileExistsError(f"Choose a fresh output path for {name}")
    base = ["xcrun", "devicectl", "device"]
    env = {**os.environ, **BONDED}
    settings = {**BONDED, "Q4H_PROFILE_CYCLES": "1"}
    if wide:
        settings["Q4H_NAX_VERIFY"] = "1"
    cmd = base + ["process", "launch", "--device", device, "--terminate-existing", "--console",
                  "--environment-variables", json.dumps(settings), "--timeout", "180", BUNDLE,
                  "--", "-hybrid_full", "-prompt", name, "-route_capture", "-max_ctx", "32768",
                  "-moe_cache_mib", "4160", "-long_prefill", "duoRetrieval", "-ane_mask", "0x1",
                  "-ane_shexp", "0", "-n_gen", str(n), "-runs", "1", "-autoexit"]
    if wide:
        cmd += ["-route_capture_wide", "-mtp", "11"]
    if distance == 2:
        cmd += ["-route_capture_d2"]
    with log.open("x") as stream:
        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)
    text = log.read_text()
    if ("FALLBACK RECOMPILE" in text or "ERROR" in text or "35B-A3B DONE" not in text
            or not re.search(r"route trace batches=\d+ token_layers=\d+ ok=1", text)):
        raise RuntimeError(f"Missing or invalid trace in {log}. Check mode-2 assets and diagnostic build.")
    subprocess.run(base + ["copy", "from", "--device", device, "--domain-type", "appDataContainer",
                           "--domain-identifier", BUNDLE, "--source", "tmp/q4h_routes.bin",
                           "--destination", str(out), "--timeout", "90"],
                   env=env, check=True, stdout=subprocess.DEVNULL)
    with out.open("rb") as stream:
        if stream.read(8) != (b"Q4DIST02" if distance == 2 else b"Q4ROUTE2" if wide else b"Q4ROUTE1"):
            raise RuntimeError(f"Wrong trace version for {name}")
    if wide and ("MTP11 STATS" not in text or "verification floor=96 slots" not in text
                 or "MTP_SPLIT blocks=" not in text):
        raise RuntimeError(f"Missing wide verification evidence for {name}")
    print(name, out.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--wide", action="store_true", help="Collect MTP11 traces with up to twelve rows")
    parser.add_argument("--distance", type=int, choices=(1, 2), default=1)
    parser.add_argument("--cooldown", type=int, default=20)
    parser.add_argument("names", nargs="+", choices=TRAIN + VALID + TEST)
    args = parser.parse_args()
    if not 2 <= args.tokens <= 192 or args.cooldown < 0:
        parser.error("Use 2 to 192 tokens and a nonnegative cooldown")
    args.out.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(args.names):
        if i:
            time.sleep(args.cooldown)
        capture(args.device, args.out, name, 48 if name in TEST else args.tokens, args.wide, args.distance)
