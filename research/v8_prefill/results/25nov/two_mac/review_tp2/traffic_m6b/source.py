import socket, sys, time
mode, secs = sys.argv[2], float(sys.argv[3])
ls = socket.socket(); ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); ls.bind(("0.0.0.0", int(sys.argv[1]))); ls.listen(1)
s, _ = ls.accept(); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 << 20)
buf = b"\0" * (80 * 1024 if mode == "burst" else 1 << 20); t0 = time.time(); n = 0
while time.time() - t0 < secs:
    s.sendall(buf); n += len(buf)
    if mode == "burst":
        t = time.perf_counter() + 0.00055
        while time.perf_counter() < t: pass
s.close(); print(f"source {mode}: {n / 1e6:.0f} MB in {time.time() - t0:.1f} s = {n / 1e6 / (time.time() - t0):.0f} MB/s", flush=True)
