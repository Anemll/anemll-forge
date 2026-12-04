"""scripts/ane_guard.py: when forge runs the ANE startup guard before a bonded-only (mode 2) load, and what stops it."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import ane_guard  # noqa: E402

BID = "11111111-2222-3333-4444-555555555555"


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(ane_guard, "_done", False)
    monkeypatch.setattr(ane_guard, "MARKER_PREFIX", str(tmp_path / "m_"))
    monkeypatch.setattr(ane_guard, "boot_id", lambda: BID)
    monkeypatch.delenv("ANE_BONDED_WARMUP", raising=False)
    monkeypatch.delenv("ANE_BONDED_GUARD_PYTHON", raising=False)
    guard = tmp_path / "guard" / "ane_bonded_guard.py"
    guard.parent.mkdir()
    guard.write_text("# fake\n")
    monkeypatch.setenv("ANE_BONDED_GUARD", str(guard.parent))
    calls = []

    def run(cmd, timeout=None, **k):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, run.rc)
    run.rc = 0
    monkeypatch.setattr(ane_guard.subprocess, "run", run)
    return tmp_path, calls, run


def marker(tmp_path, **kv):
    (tmp_path / f"m_{BID}").write_text(json.dumps({"boot_id": BID, "mode2_probe_ok": True, **kv}))


@pytest.mark.parametrize("mode", [None, 0, 1])
def test_only_mode_2(env, mode):
    _, calls, _ = env
    ane_guard.ensure(mode)
    assert calls == []


def test_marker_for_this_boot_skips_the_guard(env):
    tmp, calls, _ = env
    marker(tmp)
    ane_guard.ensure(2)
    assert calls == []


def test_marker_of_another_boot_or_failed_probe_runs_it(env):
    tmp, calls, _ = env
    marker(tmp, boot_id="OTHER")
    ane_guard.ensure(2)
    assert len(calls) == 1 and calls[0][1].endswith("ane_bonded_guard.py")
    ane_guard._done = False
    marker(tmp, mode2_probe_ok=False)
    ane_guard.ensure(2)
    assert len(calls) == 2


def test_runs_once_per_process(env):
    _, calls, _ = env
    ane_guard.ensure(2)
    ane_guard.ensure(2)
    assert len(calls) == 1


def test_stuck_ane_asks_for_a_reboot(env):
    _, _, run = env
    run.rc = 3
    with pytest.raises(ane_guard.GuardError, match="reboot"):
        ane_guard.ensure(2)
    assert ane_guard._done is False  # the next load checks again


def test_failed_guard_stops_the_load(env):
    _, _, run = env
    run.rc = 1
    with pytest.raises(ane_guard.GuardError, match="exit 1"):
        ane_guard.ensure(2)


def test_missing_guard_says_how_to_install(env, monkeypatch, tmp_path):
    monkeypatch.setenv("ANE_BONDED_GUARD", str(tmp_path / "nowhere"))
    monkeypatch.setattr(ane_guard, "ROOT", tmp_path / "repo")
    monkeypatch.setattr(ane_guard.Path, "home", lambda: tmp_path / "home")
    with pytest.raises(ane_guard.GuardError, match="git clone https://github.com/Anemll/ane-bonded-guard"):
        ane_guard.ensure(2)


def test_opt_out_and_force(env, monkeypatch):
    tmp, calls, _ = env
    monkeypatch.setenv("ANE_BONDED_WARMUP", "0")
    msgs = []
    ane_guard.ensure(2, msgs.append)
    assert calls == [] and "skipped" in msgs[0]
    ane_guard._done = False
    marker(tmp)
    monkeypatch.setenv("ANE_BONDED_WARMUP", "force")
    ane_guard.ensure(2)
    assert calls and calls[0][-1] == "--force"


def test_guard_python_for_building_its_models(env, monkeypatch):
    _, calls, _ = env
    monkeypatch.setenv("ANE_BONDED_GUARD_PYTHON", "/opt/py")
    ane_guard.ensure(2)
    assert calls[0][-2:] == ["--python", "/opt/py"]


def test_boot_id_format(monkeypatch):
    monkeypatch.setattr(ane_guard.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=BID.lower() + "\n"))
    assert ane_guard.boot_id() == BID
    monkeypatch.setattr(ane_guard.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="garbage"))
    assert ane_guard.boot_id() is None
