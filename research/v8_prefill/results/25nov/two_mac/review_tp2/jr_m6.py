"""Journal a Core AI load on the M6 made by a non-python executable (deploy_journal.py sha 63f85bd9 into C/deployment_journal/m6.jsonl).
  python jr_m6.py attempt <exe> <label> <pkg>...   -> attempt ids
  python jr_m6.py result  <exe> <label> <ok|failed> <id> <pkg>"""
import os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, "/Users/anemll/Documents/Codex/ios-prefill-20261030/claude_full96_prep/freeze_eight_row_v4")
import deploy_journal as DJ
cmd, exe, label = sys.argv[1:4]
build = subprocess.run(["sw_vers", "-buildVersion"], capture_output=True, text=True).stdout.strip()
dev = {"kind": "m6", "host": os.uname().nodename, "os_build": build, "python": exe, "cache_client": Path(exe).name,
       "cleanup": {"how": f"{exe} --delete-cache <libcoreai_del.dylib> <package> (same executable name)", "tool": exe}}
def pkg(p):
    p = Path(p).resolve(); h = p / "main.hash"
    return {"path": str(p), "label": p.name, "main_hash": h.read_bytes().hex() if h.exists() else "UNKNOWN"}
if cmd == "attempt":
    J = DJ.Journal({"driver": label, "plan_sha256": "n/a", "out": "tp2 review", "mode": "tp2"}, f"tp2rev-{os.getpid()}-{int(time.time())}")
    for p in sys.argv[4:]:
        print(J.attempt(dev, pkg(p), request={"compute": "ane", "compile_mode": 2}))
else:
    outcome, aid, p = sys.argv[4:7]
    DJ.append(dev, {"event": "result", "attempt_id": aid, "run": {"driver": label}, "package": pkg(p), "outcome": outcome, "raw_reply": None, "error": None})
