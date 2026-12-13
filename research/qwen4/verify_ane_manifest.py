"""Verify offline CoreAI placement, including each optimized MPSGraph entry."""
import argparse
import json
from pathlib import Path
import plistlib
import re


def verify_manifest(path: Path, arch: str, expected: int) -> tuple[int, int]:
    """Return the verified function count and mode fields including duplicate records."""
    mode = 1 if (arch.startswith("h17") or arch == "h18p") else 2
    data = path.read_bytes()
    # Check every copy, including the keys for optimized resources. Looking
    # at counts alone would miss a missing descriptor in a single function.
    text = data.decode().replace("\\", "")
    modes = re.findall(r'aneBondedCompileMode"\s*:\s*(\d+)', text)
    if (len(modes) != text.count("aneBondedCompileMode") or len(modes) < expected
            or set(modes) != {str(mode)}):
        raise ValueError(f"{path}: expected only mode {mode}, found {len(modes)} fields "
                         f"with values {sorted(set(modes))}")

    versions = plistlib.loads(data)["Package Version"]
    if not versions or expected < 1:
        raise ValueError(f"{path}: no entries to verify")
    for package in versions.values():
        entries = set()
        for signatures, module in package["Optimized Modules"].items():
            symbols = module["Key to Symbol Name"]
            attributes = module["Entry Function Attributes"]
            if set(json.loads(signatures)) != set(symbols) or set(symbols.values()) != set(attributes):
                raise ValueError(f"{path}: entry signatures, symbols and attributes disagree")
            for key, symbol in symbols.items():
                entry = json.loads(key)
                fn = entry["entryFunctionName"]
                flags = attributes[symbol]
                if (entry["deviceDescriptor"][-1] != arch
                        or entry["compilationDescriptor"].get("aneBondedCompileMode") != mode
                        or "mps.fullyPlacedOnANE" not in flags or "mps.noGPUActivity" not in flags):
                    raise ValueError(f"{path}: {fn} failed {arch} mode {mode} ANE placement")
                if fn in entries:
                    raise ValueError(f"{path}: repeated entry {fn}")
                entries.add(fn)
        if len(entries) != expected:
            raise ValueError(f"{path}: expected {expected} entries, got {len(entries)}")
    return len(entries), len(modes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default="h19p")
    parser.add_argument("--functions", type=int, required=True)
    parser.add_argument("manifests", type=Path, nargs="+")
    args = parser.parse_args()
    for manifest in args.manifests:
        functions, count = verify_manifest(manifest, args.arch, args.functions)
        print(f"{manifest}: {functions} ANE functions, {count} bonded mode fields verified")
