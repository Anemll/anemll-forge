"""Lightweight AppleSMC cluster power monitor (no root required).

Reads Apple Silicon System Total Power (``PSTR``, Watts) and High-Power SoC rail
(``PHPC``, Watts) directly via IOKit ``AppleSMC`` in <0.1 ms with zero subprocesses
on the local node.  For 2-Mac RDMA TP2, keeps a single persistent lightweight SSH
1 Hz sampler to the peer rank so ``/health`` always returns instant, cached total
cluster Watts without ever blocking HTTP handlers or touching the decode hot path.
"""

from __future__ import annotations

import atexit
import base64
import ctypes
import os
import platform
import socket
import struct
import subprocess
import threading
import time
from typing import Any, Callable


class _SMCKeyDataVers(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_uint8),
        ("minor", ctypes.c_uint8),
        ("build", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("release", ctypes.c_uint16),
    ]


class _SMCKeyDataPLimitData(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint16),
        ("length", ctypes.c_uint16),
        ("cpuPLimit", ctypes.c_uint32),
        ("gpuPLimit", ctypes.c_uint32),
        ("memPLimit", ctypes.c_uint32),
    ]


class _SMCKeyDataKeyInfo(ctypes.Structure):
    _fields_ = [
        ("dataSize", ctypes.c_uint32),
        ("dataType", ctypes.c_uint32),
        ("dataAttributes", ctypes.c_uint8),
    ]


class _SMCKeyData(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_uint32),
        ("vers", _SMCKeyDataVers),
        ("pLimitData", _SMCKeyDataPLimitData),
        ("keyInfo", _SMCKeyDataKeyInfo),
        ("result", ctypes.c_uint8),
        ("status", ctypes.c_uint8),
        ("data8", ctypes.c_uint8),
        ("data32", ctypes.c_uint32),
        ("bytes", ctypes.c_uint8 * 32),
    ]


def _fourcc(key: str) -> int:
    return struct.unpack(">I", key.encode("ascii"))[0]


def _unfourcc(val: int) -> str:
    return struct.pack(">I", val).decode("ascii", "replace")


class SmcPowerReader:
    """Direct IOKit AppleSMC power sensor reader (no root, <0.1 ms/read)."""

    def __init__(self) -> None:
        self._iokit: Any = None
        self._conn = ctypes.c_uint32(0)
        self._key_info: dict[str, tuple[int, str]] = {}
        self._open = False
        if platform.system() != "Darwin":
            return
        try:
            iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
            iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
            iokit.IOServiceMatching.restype = ctypes.c_void_p
            iokit.IOServiceGetMatchingService.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
            iokit.IOServiceGetMatchingService.restype = ctypes.c_uint32
            iokit.IOServiceOpen.argtypes = [
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            iokit.IOServiceOpen.restype = ctypes.c_int
            iokit.IOConnectCallStructMethod.argtypes = [
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            iokit.IOConnectCallStructMethod.restype = ctypes.c_int
            iokit.IOServiceClose.argtypes = [ctypes.c_uint32]
            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            libc.mach_task_self.restype = ctypes.c_uint32
            svc = iokit.IOServiceGetMatchingService(0, iokit.IOServiceMatching(b"AppleSMC"))
            if not svc:
                return
            conn = ctypes.c_uint32(0)
            rc = iokit.IOServiceOpen(svc, libc.mach_task_self(), 0, ctypes.byref(conn))
            if rc != 0:
                return
            self._iokit = iokit
            self._conn = conn
            self._open = True
        except Exception:
            self._open = False

    def read_float(self, key: str) -> float | None:
        if not self._open:
            return None
        info = self._key_info.get(key)
        if info is None:
            inp = _SMCKeyData()
            out = _SMCKeyData()
            inp.key = _fourcc(key)
            inp.data8 = 9  # kSMCGetKeyInfo
            osz = ctypes.c_size_t(ctypes.sizeof(out))
            rc = self._iokit.IOConnectCallStructMethod(
                self._conn.value, 2, ctypes.byref(inp), ctypes.sizeof(inp), ctypes.byref(out), ctypes.byref(osz)
            )
            if rc != 0 or out.result != 0:
                return None
            info = (int(out.keyInfo.dataSize), _unfourcc(int(out.keyInfo.dataType)))
            self._key_info[key] = info
        dsize, dtype = info
        if dtype != "flt " or dsize != 4:
            return None
        inp = _SMCKeyData()
        out = _SMCKeyData()
        inp.key = _fourcc(key)
        inp.keyInfo.dataSize = dsize
        inp.data8 = 5  # kSMCReadKey
        osz = ctypes.c_size_t(ctypes.sizeof(out))
        rc = self._iokit.IOConnectCallStructMethod(
            self._conn.value, 2, ctypes.byref(inp), ctypes.sizeof(inp), ctypes.byref(out), ctypes.byref(osz)
        )
        if rc != 0 or out.result != 0:
            return None
        val = struct.unpack("<f", bytes(out.bytes[:4]))[0]
        if not (0.0 <= val < 2000.0):
            return None
        return float(val)

    def read_power(self) -> tuple[float | None, float | None]:
        """Return ``(system_total_w, soc_w)`` from SMC ``PSTR`` and ``PHPC``."""
        pstr = self.read_float("PSTR")
        if pstr is None:
            pstr = self.read_float("PDTR")
        phpc = self.read_float("PHPC")
        return pstr, phpc

    def close(self) -> None:
        if self._open and self._iokit is not None:
            try:
                self._iokit.IOServiceClose(self._conn.value)
            except Exception:
                pass
            self._open = False


_REMOTE_SMC_SCRIPT = r"""
import ctypes, select, struct, sys, time
iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
iokit.IOServiceMatching.restype = ctypes.c_void_p
iokit.IOServiceGetMatchingService.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
iokit.IOServiceGetMatchingService.restype = ctypes.c_uint32
iokit.IOServiceOpen.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
iokit.IOServiceOpen.restype = ctypes.c_int
iokit.IOConnectCallStructMethod.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
iokit.IOConnectCallStructMethod.restype = ctypes.c_int
libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libc.mach_task_self.restype = ctypes.c_uint32
class V(ctypes.Structure):
    _fields_ = [("a", ctypes.c_uint8), ("b", ctypes.c_uint8), ("c", ctypes.c_uint8), ("d", ctypes.c_uint8), ("e", ctypes.c_uint16)]
class P(ctypes.Structure):
    _fields_ = [("a", ctypes.c_uint16), ("b", ctypes.c_uint16), ("c", ctypes.c_uint32), ("d", ctypes.c_uint32), ("e", ctypes.c_uint32)]
class I(ctypes.Structure):
    _fields_ = [("sz", ctypes.c_uint32), ("ty", ctypes.c_uint32), ("at", ctypes.c_uint8)]
class K(ctypes.Structure):
    _fields_ = [("k", ctypes.c_uint32), ("v", V), ("p", P), ("i", I), ("res", ctypes.c_uint8), ("st", ctypes.c_uint8), ("d8", ctypes.c_uint8), ("d32", ctypes.c_uint32), ("b", ctypes.c_uint8 * 32)]
svc = iokit.IOServiceGetMatchingService(0, iokit.IOServiceMatching(b"AppleSMC"))
conn = ctypes.c_uint32()
if not svc or iokit.IOServiceOpen(svc, libc.mach_task_self(), 0, ctypes.byref(conn)) != 0:
    sys.exit(1)
def rd(ks):
    inp, out = K(), K()
    inp.k = struct.unpack(">I", ks.encode())[0]; inp.d8 = 9
    osz = ctypes.c_size_t(ctypes.sizeof(out))
    if iokit.IOConnectCallStructMethod(conn.value, 2, ctypes.byref(inp), ctypes.sizeof(inp), ctypes.byref(out), ctypes.byref(osz)) != 0 or out.res != 0:
        return -1.0
    if out.i.sz != 4 or struct.pack(">I", out.i.ty) != b"flt ":
        return -1.0
    inp.i.sz = 4; inp.d8 = 5; osz = ctypes.c_size_t(ctypes.sizeof(out))
    if iokit.IOConnectCallStructMethod(conn.value, 2, ctypes.byref(inp), ctypes.sizeof(inp), ctypes.byref(out), ctypes.byref(osz)) != 0 or out.res != 0:
        return -1.0
    return struct.unpack("<f", bytes(out.b[:4]))[0]
iv = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
while True:
    p = rd("PSTR")
    if p < 0: p = rd("PDTR")
    s = rd("PHPC")
    try:
        sys.stdout.write(f"{p:.2f} {s:.2f}\n")
        sys.stdout.flush()
    except BrokenPipeError:
        break
    r, _, _ = select.select([sys.stdin], [], [], iv)
    if r:
        if not sys.stdin.read(1):
            break
""".strip()


class ClusterPowerMonitor:
    """Background 1 Hz power monitor for local node + optional TP2 peer(s)."""

    def __init__(
        self,
        *,
        peer_host: str | None = None,
        peer_alias: str | None = None,
        peer_name: str | None = None,
        local_name: str | None = None,
        interval_s: float = 1.0,
        stale_s: float = 6.0,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self._interval_s = max(0.25, float(interval_s))
        self._stale_s = max(2.0, float(stale_s))
        self._log = log
        self._local_name = local_name or socket.gethostname().split(".")[0]
        self._peer_host = (peer_host or "").strip() or None
        self._peer_alias = (peer_alias or "").strip() or None
        self._peer_name = (peer_name or "").strip() or (self._peer_alias.split(".")[0] if self._peer_alias else None) or self._peer_host
        self._tp_size = 2 if self._peer_host else 1

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._samples: dict[int, dict[str, Any]] = {}
        self._reader = SmcPowerReader()
        self._peer_proc: subprocess.Popen[str] | None = None
        self._threads: list[threading.Thread] = []

    def start(self) -> "ClusterPowerMonitor":
        t_local = threading.Thread(target=self._local_loop, name="power-local", daemon=True)
        t_local.start()
        self._threads.append(t_local)
        if self._peer_host:
            t_peer = threading.Thread(target=self._peer_loop, name="power-peer", daemon=True)
            t_peer.start()
            self._threads.append(t_peer)
        atexit.register(self.stop)
        if self._log:
            if self._peer_host:
                self._log(f"[power] ClusterPowerMonitor started (TP2: {self._local_name} + {self._peer_name}@{self._peer_host})")
            else:
                self._log(f"[power] ClusterPowerMonitor started (single node: {self._local_name})")
        return self

    def stop(self) -> None:
        self._stop.set()
        proc = self._peer_proc
        self._peer_proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._reader.close()

    def _local_loop(self) -> None:
        while not self._stop.is_set():
            pstr, phpc = self._reader.read_power()
            if pstr is not None:
                now = time.monotonic()
                with self._lock:
                    self._samples[0] = {
                        "rank": 0,
                        "host": self._local_name,
                        "watts": round(pstr, 1),
                        "soc_w": round(phpc, 1) if phpc is not None else None,
                        "_ts": now,
                    }
            self._stop.wait(self._interval_s)

    def _peer_loop(self) -> None:
        assert self._peer_host is not None
        cmd = [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=3",
            "-o", "ServerAliveInterval=5",
            "-o", "ServerAliveCountMax=2",
        ]
        if self._peer_alias:
            cmd.extend(["-o", f"HostKeyAlias={self._peer_alias}"])
        b64 = base64.b64encode(_REMOTE_SMC_SCRIPT.encode("utf-8")).decode("ascii")
        remote_cmd = f"python3 -u -c \"import base64,sys;exec(base64.b64decode('{b64}'))\" {self._interval_s:.2f}"
        cmd.extend([self._peer_host, remote_cmd])

        while not self._stop.is_set():
            proc: subprocess.Popen[str] | None = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
                self._peer_proc = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    if self._stop.is_set():
                        break
                    parts = line.strip().split()
                    if not parts:
                        continue
                    try:
                        pstr = float(parts[0])
                        phpc = float(parts[1]) if len(parts) > 1 else -1.0
                    except ValueError:
                        continue
                    if 0.0 <= pstr < 2000.0:
                        now = time.monotonic()
                        with self._lock:
                            self._samples[1] = {
                                "rank": 1,
                                "host": self._peer_name,
                                "watts": round(pstr, 1),
                                "soc_w": round(phpc, 1) if 0.0 <= phpc < 2000.0 else None,
                                "_ts": now,
                            }
            except Exception:
                pass
            finally:
                if self._peer_proc is proc:
                    self._peer_proc = None
                if proc is not None:
                    try:
                        if proc.stdin:
                            proc.stdin.close()
                    except Exception:
                        pass
                    try:
                        proc.terminate()
                        proc.wait(timeout=1.0)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
            if not self._stop.is_set():
                self._stop.wait(5.0)

    def snapshot(self) -> dict[str, Any] | None:
        """Return latest cached cluster power dict (lock-fast, never blocks on I/O)."""
        now = time.monotonic()
        nodes: list[dict[str, Any]] = []
        max_age = 0.0
        with self._lock:
            for rank in sorted(self._samples):
                s = self._samples[rank]
                age = max(0.0, now - float(s["_ts"]))
                if age > self._stale_s:
                    continue
                if age > max_age:
                    max_age = age
                node = {"rank": s["rank"], "host": s["host"], "watts": s["watts"]}
                if s.get("soc_w") is not None:
                    node["soc_w"] = s["soc_w"]
                nodes.append(node)
        if not nodes:
            return None
        total_w = round(sum(float(n["watts"]) for n in nodes), 1)
        soc_vals = [float(n["soc_w"]) for n in nodes if n.get("soc_w") is not None]
        out: dict[str, Any] = {
            "total_w": total_w,
            "tp_size": self._tp_size,
            "complete": len(nodes) >= self._tp_size,
            "nodes": nodes,
            "source": "smc_pstr",
            "age_s": round(max_age, 2),
        }
        if len(soc_vals) == len(nodes):
            out["soc_w"] = round(sum(soc_vals), 1)
        return out
