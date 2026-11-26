// Standalone zero-copy RDMA helper process for Arch 3A TP2 (macOS Thunderbolt rdma_en2 <-> rdma_en3).
// Keeps ALL Thunderbolt sockets and ibverbs QPs OUT of the ANE/GPU compute process (avoids macOS 27.3
// per-process Thunderbolt-socket ANE/GPU slowdown diagnosed in review_tp2/DIAGNOSIS.md).
//
// Compute <-> Helper IPC: POSIX shared memory (shm_open + mmap) with cache-line-aligned C11 atomics.
// Helper registers shm->send_buf and shm->recv_buf directly via ibv_reg_mr (ZERO extra memory copies!).
//
// Build:
//   xcrun clang -O3 -Wall -lrdma -o tp2_rdma_helper tp2_rdma_helper.c
// Usage:
//   tp2_rdma_helper <shm_name> <rdma_dev> <listen|peer_ip> <tcp_port> <msg_bytes>
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <mach/mach_time.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdalign.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#define RDMA_RING 4
#define RDMA_SEND_ID 0xffffffffULL
#define SHM_SLOT_BYTES 262144  // 256 KB (16 KB page-aligned; holds up to T=16 160 KB)

typedef struct {
    _Atomic uint64_t cmd_seq;      // compute increments after filling send_buf
    uint8_t pad0[56];
    _Atomic uint64_t ack_seq;      // helper sets = cmd_seq after peer payload lands in recv_buf[recv_slot]
    uint8_t pad1[56];
    _Atomic uint64_t rel_seq;      // compute sets = cmd_seq after finishing reading recv_buf[recv_slot]
    uint8_t pad2[56];
    _Atomic uint32_t cmd_op;       // 1 = exchange, 2 = tcp_barrier, 3 = quit
    _Atomic uint32_t cmd_bytes;
    _Atomic uint32_t recv_slot;
    _Atomic uint32_t ready;        // helper sets 1 when RDMA QP is RTS and initial barrier passed
    uint8_t pad3[16384 - 208];     // align send_buf to 16 KB page boundary for Metal newBufferWithBytesNoCopy
    uint8_t send_buf[SHM_SLOT_BYTES];
    uint8_t recv_buf[RDMA_RING][SHM_SLOT_BYTES];
} Tp2Shm;

static mach_timebase_info_data_t g_tb;
static double now_us(void) { return (double)mach_absolute_time() * g_tb.numer / g_tb.denom / 1e3; }
static void die(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "tp2_rdma_helper: "); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n");
    va_end(ap); exit(1);
}

typedef struct { uint16_t lid; uint32_t qpn, psn; } qpinfo_t;

static void xfer_exact(int fd, void *in, const void *out, size_t n) {
    const uint8_t *w = (const uint8_t *)out; size_t sent = 0;
    while (sent < n) { ssize_t k = send(fd, w + sent, n - sent, 0); if (k <= 0) die("tcp send"); sent += (size_t)k; }
    uint8_t *r = (uint8_t *)in; size_t got = 0;
    while (got < n) { ssize_t k = recv(fd, r + got, n - got, 0); if (k <= 0) die("tcp recv"); got += (size_t)k; }
}
static void tcp_barrier(int fd) { char a = 'B', b = 0; xfer_exact(fd, &b, &a, 1); }

static int tcp_open(const char *peer, int port) {
    int fd, one = 1;
    if (!peer) {
        int l = socket(AF_INET, SOCK_STREAM, 0);
        setsockopt(l, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port), .sin_addr.s_addr = INADDR_ANY};
        if (bind(l, (struct sockaddr *)&a, sizeof a) || listen(l, 1)) die("tcp listen %d: %s", port, strerror(errno));
        printf("HELPER: listening on TCP port %d...\n", port); fflush(stdout);
        if ((fd = accept(l, NULL, NULL)) < 0) die("tcp accept");
        close(l);
    } else {
        struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port)};
        if (inet_pton(AF_INET, peer, &a.sin_addr) != 1) die("bad peer IP: %s", peer);
        for (int i = 0;; i++) {
            fd = socket(AF_INET, SOCK_STREAM, 0);
            if (!connect(fd, (struct sockaddr *)&a, sizeof a)) break;
            close(fd);
            if (i > 300) die("tcp connect %s:%d failed", peer, port);
            usleep(100000);
        }
    }
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    return fd;
}

static void post_recv(struct ibv_qp *qp, struct ibv_mr *rmr, Tp2Shm *shm, int slot, uint32_t msg) {
    struct ibv_sge sge = {.addr = (uintptr_t)shm->recv_buf[slot], .length = msg, .lkey = rmr->lkey};
    struct ibv_recv_wr wr = {.wr_id = (uint64_t)slot, .sg_list = &sge, .num_sge = 1}, *bad;
    if (ibv_post_recv(qp, &wr, &bad)) die("ibv_post_recv: %s", strerror(errno));
}

int main(int argc, char **argv) {
    mach_timebase_info(&g_tb);
    if (argc < 6) die("usage: tp2_rdma_helper <shm_name> <rdma_dev> <listen|peer_ip> <tcp_port> <msg_bytes>");
    const char *shm_name = argv[1];
    const char *devname = argv[2];
    const char *peer = strcmp(argv[3], "listen") ? argv[3] : NULL;
    int port = atoi(argv[4]);
    uint32_t msg = (uint32_t)atoi(argv[5]);
    if (msg > SHM_SLOT_BYTES) die("msg %u > SHM_SLOT_BYTES", msg);

    // Create & map shared memory segment
    shm_unlink(shm_name);
    int sfd = shm_open(shm_name, O_CREAT | O_RDWR, 0600);
    if (sfd < 0) die("shm_open %s: %s", shm_name, strerror(errno));
    if (ftruncate(sfd, sizeof(Tp2Shm)) != 0) die("ftruncate: %s", strerror(errno));
    Tp2Shm *shm = (Tp2Shm *)mmap(NULL, sizeof(Tp2Shm), PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
    if (shm == MAP_FAILED) die("mmap: %s", strerror(errno));
    close(sfd);
    memset(shm, 0, sizeof(Tp2Shm));

    // Open TCP setup & RDMA UC QP
    int tcp_fd = tcp_open(peer, port);
    int ndev = 0;
    struct ibv_device **list = ibv_get_device_list(&ndev);
    struct ibv_device *dev = NULL;
    for (int i = 0; i < ndev; i++) if (!strcmp(ibv_get_device_name(list[i]), devname)) dev = list[i];
    if (!dev) die("RDMA device %s not found", devname);
    struct ibv_context *ctx = ibv_open_device(dev);
    ibv_free_device_list(list);
    if (!ctx) die("ibv_open_device %s failed", devname);
    struct ibv_port_attr pa;
    if (ibv_query_port(ctx, 1, &pa)) die("ibv_query_port");
    struct ibv_pd *pd = ibv_alloc_pd(ctx);
    struct ibv_cq *cq = ibv_create_cq(ctx, 32, NULL, NULL, 0);

    // Zero-copy MR registration directly on POSIX shared memory!
    struct ibv_mr *smr = ibv_reg_mr(pd, shm->send_buf, SHM_SLOT_BYTES, IBV_ACCESS_LOCAL_WRITE);
    struct ibv_mr *rmr = ibv_reg_mr(pd, shm->recv_buf, sizeof(shm->recv_buf), IBV_ACCESS_LOCAL_WRITE);
    if (!smr || !rmr) die("ibv_reg_mr on shm failed: %s", strerror(errno));

    struct ibv_qp_init_attr ia = {.send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_UC,
        .cap = {.max_send_wr = 8, .max_recv_wr = RDMA_RING, .max_send_sge = 1, .max_recv_sge = 1}};
    struct ibv_qp *qp = ibv_create_qp(pd, &ia);
    if (!qp) die("ibv_create_qp: %s", strerror(errno));
    struct ibv_qp_attr a = {.qp_state = IBV_QPS_INIT, .pkey_index = 0, .port_num = 1, .qp_access_flags = 0};
    if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) die("QP->INIT");
    for (int i = 0; i < RDMA_RING; i++) post_recv(qp, rmr, shm, i, msg);

    qpinfo_t me = {.lid = pa.lid, .qpn = qp->qp_num, .psn = (uint32_t)(lrand48() & 0xffffff)}, rem;
    xfer_exact(tcp_fd, &rem, &me, sizeof me);
    a = (struct ibv_qp_attr){.qp_state = IBV_QPS_RTR, .path_mtu = pa.active_mtu, .dest_qp_num = rem.qpn, .rq_psn = rem.psn,
        .ah_attr = {.is_global = 0, .dlid = rem.lid, .sl = 0, .src_path_bits = 0, .port_num = 1}};
    int rc = ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN);
    if (rc) die("QP->RTR: %s", strerror(rc));
    a = (struct ibv_qp_attr){.qp_state = IBV_QPS_RTS, .sq_psn = me.psn};
    if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_SQ_PSN)) die("QP->RTS");
    tcp_barrier(tcp_fd);

    printf("HELPER: RDMA QP RTS OK (dev=%s shm=%s msg=%u B)\n", devname, shm_name, msg); fflush(stdout);
    atomic_store_explicit(&shm->ready, 1, memory_order_release);

    int pend[RDMA_RING], ph = 0, pn = 0;
    uint64_t seen = 0;
    int idle_timeout_s = getenv("TP2_HELPER_TIMEOUT_S") ? atoi(getenv("TP2_HELPER_TIMEOUT_S")) : 180;
    int watch_pid = (argc >= 7) ? atoi(argv[6]) : 0;
    double last_active = now_us();
    for (;;) {
        uint64_t seq = atomic_load_explicit(&shm->cmd_seq, memory_order_acquire);
        if (seq == seen) {
            double idle_us = now_us() - last_active;
            if (idle_us > 50000.0) {
                if (watch_pid > 0 && kill(watch_pid, 0) != 0 && errno == ESRCH) {
                    fprintf(stderr, "HELPER: compute pid %d exited -> shutting down cleanly\n", watch_pid);
                    break;
                }
                if (idle_timeout_s > 0 && idle_us > (double)idle_timeout_s * 1e6) {
                    fprintf(stderr, "HELPER: idle timeout (%ds) -> shutting down cleanly\n", idle_timeout_s);
                    break;
                }
                usleep(1000);  // sleep 1ms when idle >50ms so we don't burn a core between requests
            }
            continue;
        }
        last_active = now_us();
        seen = seq;
        uint32_t op = atomic_load_explicit(&shm->cmd_op, memory_order_relaxed);
        if (op == 3) {
            atomic_store_explicit(&shm->ack_seq, seq, memory_order_release);
            break;
        }
        if (op == 2) {
            tcp_barrier(tcp_fd);
            atomic_store_explicit(&shm->ack_seq, seq, memory_order_release);
            continue;
        }
        uint32_t bytes = atomic_load_explicit(&shm->cmd_bytes, memory_order_relaxed);
        struct ibv_sge sge = {.addr = (uintptr_t)shm->send_buf, .length = bytes, .lkey = smr->lkey};
        struct ibv_send_wr wr = {.wr_id = RDMA_SEND_ID, .sg_list = &sge, .num_sge = 1,
                                 .opcode = IBV_WR_SEND, .send_flags = IBV_SEND_SIGNALED}, *bad;
        if (ibv_post_send(qp, &wr, &bad)) die("ibv_post_send: %s", strerror(errno));
        int sent = 0;
        double t0 = now_us();
        while (!sent || !pn) {
            struct ibv_wc wc[8];
            int n = ibv_poll_cq(cq, 8, wc);
            if (n < 0) die("ibv_poll_cq");
            for (int i = 0; i < n; i++) {
                if (wc[i].status != IBV_WC_SUCCESS) die("RDMA wc err: %s", ibv_wc_status_str(wc[i].status));
                if (wc[i].wr_id == RDMA_SEND_ID) { sent = 1; continue; }
                pend[(ph + pn++) % RDMA_RING] = (int)wc[i].wr_id;
            }
            if (!n && now_us() - t0 > 5e6) die("RDMA exchange timeout (5s)");
        }
        int slot = pend[ph];
        ph = (ph + 1) % RDMA_RING;
        pn--;
        atomic_store_explicit(&shm->recv_slot, (uint32_t)slot, memory_order_relaxed);
        atomic_store_explicit(&shm->ack_seq, seq, memory_order_release);
        // Wait for compute process to finish reading recv_buf[slot] (~2-6 us) before re-posting recv slot
        double tw = now_us();
        while (atomic_load_explicit(&shm->rel_seq, memory_order_acquire) < seq) {
            if (now_us() - tw > 5e6) die("compute rel_seq timeout (5s) -- compute process died?");
        }
        post_recv(qp, rmr, shm, slot, msg);
    }

    ibv_destroy_qp(qp);
    ibv_dereg_mr(smr);
    ibv_dereg_mr(rmr);
    ibv_destroy_cq(cq);
    ibv_dealloc_pd(pd);
    ibv_close_device(ctx);
    close(tcp_fd);
    munmap(shm, sizeof(Tp2Shm));
    shm_unlink(shm_name);
    return 0;
}
