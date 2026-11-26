import socket, sys, time
for i in range(60):
    try:
        s = socket.create_connection((sys.argv[1], int(sys.argv[2]))); break
    except OSError: time.sleep(0.25)
time.sleep(float(sys.argv[3])); print("idle client done", flush=True)
