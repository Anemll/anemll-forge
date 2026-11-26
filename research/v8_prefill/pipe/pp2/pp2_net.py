"""PP2 framing over TCP (the Thunderbolt IP link, 25 Nov 2026). PP2 moves ~1.3 MB per 128-row stage step (~90 ms), so
TCP is enough; RDMA (librdma UC: exact-size receives, 4 MiB receive limit, no retransmission) is kept for decode.
A message: 8-byte little-endian header length, JSON header {"tag", "meta", "arrays": [[name, dtype, shape], ...]},
then the arrays' raw bytes in that order."""
import json
import socket
import struct

import numpy as np


def connect(host, port, timeout=600):
    s = socket.create_connection((host, port), timeout=timeout)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
    s.settimeout(None)
    return s


def listen(port, host="0.0.0.0"):
    ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind((host, port))
    ls.listen(1)
    return ls


def accept(ls):
    s, addr = ls.accept()
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
    return s, addr


def send_msg(s, tag, meta=None, arrays=None):
    arrays = arrays or {}
    names = list(arrays)
    hdr = json.dumps({"tag": tag, "meta": meta or {},
                      "arrays": [[k, str(np.asarray(arrays[k]).dtype), list(np.asarray(arrays[k]).shape)] for k in names]}).encode()
    s.sendall(struct.pack("<Q", len(hdr)) + hdr)
    for k in names:
        a = np.ascontiguousarray(arrays[k])
        if a.nbytes:   # a zero-size array has no bytes on the wire (recv_msg skips it too); memoryview cannot cast it
            s.sendall(memoryview(a).cast("B"))


def _recv_exact(s, n, buf=None):
    out = bytearray(n) if buf is None else buf
    mv = memoryview(out).cast("B")
    got = 0
    while got < n:
        k = s.recv_into(mv[got:], n - got)
        if k == 0:
            raise ConnectionError("peer closed")
        got += k
    return out


def recv_msg(s):
    (hl,) = struct.unpack("<Q", bytes(_recv_exact(s, 8)))
    hdr = json.loads(bytes(_recv_exact(s, hl)))
    arrays = {}
    for name, dt, shape in hdr["arrays"]:
        a = np.empty(shape, dtype=np.dtype(dt))
        if a.nbytes:
            _recv_exact(s, a.nbytes, a)
        arrays[name] = a
    return hdr["tag"], hdr["meta"], arrays
