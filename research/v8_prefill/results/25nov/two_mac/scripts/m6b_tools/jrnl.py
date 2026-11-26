"""m6b's Core AI deployment journal: ~/pp2/deployment_journal/m6b.jsonl, same schema and helper as the M6's
(deploy_journal.py sha 63f85bd9, copied to ~/pp2/tools). Write an "attempt" line BEFORE every Core AI load or compile on
m6b and a "result" line after; cleanup = ~/pp2/tools/coreai_cache_delete.py --delete <package>, run with the SAME python
that loaded it (the cache is split per executable name).

  python jrnl.py attempt  <run label> <package> [<package> ...]        -> prints the attempt ids (one per package)
  python jrnl.py result   <run label> <ok|failed> <attempt id> <package> [error]
  python jrnl.py backfill <note> <package> [<package> ...]
  python jrnl.py list                                                  -> one line per package ever journaled here
The loader python goes in the device record: pass it with JRNL_PY=<path> when the load runs under another python
(default: the forge venv's python, the one the dual replica and PP2 stage B use)."""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import deploy_journal as DJ  # noqa: E402

ROOT = Path.home() / "pp2" / "deployment_journal"
DJ.journal_path = lambda device: ROOT / "m6b.jsonl"
PY = os.environ.get("JRNL_PY", "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python")
TOOL = str(HERE / "coreai_cache_delete.py")


def device():
    import subprocess
    build = subprocess.run(["sw_vers", "-buildVersion"], capture_output=True, text=True).stdout.strip()
    return {"kind": "m6b", "host": os.uname().nodename, "os_build": build, "python": PY, "cache_client": Path(PY).name,
            "cleanup": {"how": f"{PY} {TOOL} --delete <package>", "tool": TOOL}}


def pkg(p):
    p = Path(p).expanduser().resolve()
    h = p / "main.hash"
    return {"path": str(p), "label": p.name, "main_hash": h.read_bytes().hex() if h.exists() else "UNKNOWN"}


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    dev = device()
    if cmd == "attempt":
        J = DJ.Journal({"driver": args[0], "plan_sha256": "n/a", "out": "m6b", "mode": "m6b"}, f"m6b-{os.getpid()}-{int(time.time())}")
        for p in args[1:]:
            print(J.attempt(dev, pkg(p), request={"compute": "ane"}))
    elif cmd == "result":
        label, outcome, aid, p = args[:4]
        DJ.append(dev, {"event": "result", "attempt_id": aid, "run": {"driver": label}, "package": pkg(p), "outcome": outcome,
                        "raw_reply": None, "error": args[4] if len(args) > 4 else None})
    elif cmd == "backfill":
        for p in args[1:]:
            DJ.append(dev, {"event": "backfill", "attempt_id": f"backfill-{int(time.time())}", "run": {"driver": "backfill"},
                            "package": pkg(p), "outcome": "ok", "note": args[0], "cache_entry_after": "UNKNOWN"})
    elif cmd == "list":
        seen = {}
        f = ROOT / "m6b.jsonl"
        for line in (f.read_text().splitlines() if f.exists() else []):
            r = json.loads(line)
            seen.setdefault(r["package"]["path"], []).append(f"{r['ts'][:19]} {r['event']} {r.get('outcome', '')}".strip())
        for p, ev in seen.items():
            print(f"{p}  [{len(ev)} lines, last: {ev[-1]}]")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
