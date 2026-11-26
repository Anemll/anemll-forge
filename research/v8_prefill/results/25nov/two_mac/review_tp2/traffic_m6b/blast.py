import socket, sys, time
mode, secs = sys.argv[3], float(sys.argv[4])
s = socket.create_connection((sys.argv[1], int(sys.argv[2]))); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 << 20); buf = b"\0" * (80 * 1024 if mode == "burst" else 1 << 20)
t0 = time.time(); n = 0
while time.time() - t0 < secs:
    s.sendall(buf); n += len(buf)
    if mode == "burst":
        t = time.perf_counter() + 0.00055      # 80 KB every ~0.55 ms: two exchanges per ~1.1 ms layer
        while time.perf_counter() < t: pass
s.close(); print(f"blast {mode}: {n / 1e6:.0f} MB in {time.time() - t0:.1f} s = {n / 1e6 / (time.time() - t0):.0f} MB/s", flush=True)
