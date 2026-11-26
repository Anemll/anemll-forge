import socket, sys, time
ls = socket.socket(); ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); ls.bind(("0.0.0.0", int(sys.argv[1]))); ls.listen(1)
s, _ = ls.accept(); s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20); n = 0; t = time.time(); b = bytearray(1 << 20)
while True:
    k = s.recv_into(b)
    if not k: break
    n += k
print(f"sink: {n / 1e6:.0f} MB in {time.time() - t:.1f} s", flush=True)
