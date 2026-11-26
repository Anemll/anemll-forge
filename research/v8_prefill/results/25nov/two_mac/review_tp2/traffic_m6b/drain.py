import socket, sys, time
s = socket.create_connection((sys.argv[1], int(sys.argv[2]))); s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
b = bytearray(1 << 20); n = 0; t = time.time()
while True:
    k = s.recv_into(b)
    if not k: break
    n += k
print(f"drain: {n / 1e6:.0f} MB in {time.time() - t:.1f} s", flush=True)
