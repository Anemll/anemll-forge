// Standalone zero-copy RDMA helper process for Arch 3A TP2 (macOS Thunderbolt rdma_en2 <-> rdma_en3).
// Keeps ALL Thunderbolt sockets and ibverbs QPs OUT of the ANE/GPU compute process (avoids macOS 27.3
// per-process Thunderbolt-socket ANE/GPU slowdown diagnosed in review_tp2/DIAGNOSIS.md).
//
// Build:
//   xcrun clang -O3 -Wall -lrdma -o tp2_rdma_helper tp2_rdma_helper.c
// Usage:
//   tp2_rdma_helper <shm_name> <rdma_dev|tcp> <listen|peer_ip> <tcp_port> <msg_bytes> [watch_pid]
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <mach/mach_time.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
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
#include <sys/time.h>
#include <unistd.h>

#include "tp2_ipc.h"

static mach_timebase_info_data_t g_tb;
static int g_watch_pid = 0;

static double now_us(void) { return (double)mach_absolute_time() * g_tb.numer / g_tb.denom / 1e3; }
static void die(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "tp2_rdma_helper: "); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n");
    va_end(ap); exit(1);
}

typedef struct { uint16_t lid; uint32_t qpn, psn; } qpinfo_t;

static void check_watch_pid(void) {
    if (g_watch_pid > 0 && kill(g_watch_pid, 0) != 0 && errno == ESRCH) {
        fprintf(stderr, "HELPER: compute pid %d exited -> shutting down cleanly\n", g_watch_pid);
        exit(0);
    }
}

static void send_exact_to(int fd, const void *buf, size_t n, double timeout_s) {
    const uint8_t *w = (const uint8_t *)buf;
    size_t sent = 0;
    double last_prog = now_us();
    while (sent < n) {
        ssize_t k = send(fd, w + sent, n - sent, 0);
        if (k < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
            check_watch_pid();
            if (timeout_s > 0.0 && (now_us() - last_prog) > timeout_s * 1e6) {
                die("tcp send peer-dead timeout (%.1fs, %zu/%zu)", timeout_s, sent, n);
            }
            continue;
        }
        if (k <= 0) die("tcp send (%zu/%zu): %s", sent, n, k < 0 ? strerror(errno) : "EOF");
        sent += (size_t)k;
        last_prog = now_us();
    }
}

static void recv_exact_to(int fd, void *buf, size_t n, double timeout_s) {
    uint8_t *r = (uint8_t *)buf;
    size_t got = 0;
    double last_prog = now_us();
    while (got < n) {
        ssize_t k = recv(fd, r + got, n - got, 0);
        if (k < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
            check_watch_pid();
            if (timeout_s > 0.0 && (now_us() - last_prog) > timeout_s * 1e6) {
                die("tcp recv peer-dead timeout (%.1fs, %zu/%zu)", timeout_s, got, n);
            }
            continue;
        }
        if (k <= 0) die("tcp recv (%zu/%zu): %s", got, n, k < 0 ? strerror(errno) : "EOF");
        got += (size_t)k;
        last_prog = now_us();
    }
}

static void send_exact(int fd, const void *buf, size_t n) { send_exact_to(fd, buf, n, 8.0); }
static void recv_exact(int fd, void *buf, size_t n) { recv_exact_to(fd, buf, n, 8.0); }
static void recv_exact_idle(int fd, void *buf, size_t n) { recv_exact_to(fd, buf, n, 0.0); }

static void xfer_exact(int fd, void *in, const void *out, size_t n) {
    send_exact(fd, out, n);
    recv_exact(fd, in, n);
}

static void tcp_barrier(int fd) { char a = 'B', b = 0; xfer_exact(fd, &b, &a, 1); }

static int tcp_open(const char *peer, int port) {
    int fd, one = 1;
    int buf_sz = 4 * 1024 * 1024;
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
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof buf_sz);
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof buf_sz);
    struct timeval tv = {.tv_sec = 2, .tv_usec = 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    return fd;
}

static void post_recv_buf(struct ibv_qp *qp, struct ibv_mr *rmr, void *addr, int slot, uint32_t msg) {
    struct ibv_sge sge = {.addr = (uintptr_t)addr, .length = msg, .lkey = rmr->lkey};
    struct ibv_recv_wr wr = {.wr_id = (uint64_t)slot, .sg_list = &sge, .num_sge = 1}, *bad;
    if (ibv_post_recv(qp, &wr, &bad)) die("ibv_post_recv: %s", strerror(errno));
}

static void init_uc_qp(struct ibv_pd *pd, struct ibv_cq *cq, const struct ibv_port_attr *pa,
                       int tcp_fd, struct ibv_qp **out_qp,
                       struct ibv_mr *rmr, void *recv_base, size_t slot_stride, uint32_t msg) {
    struct ibv_qp_init_attr ia = {.send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_UC,
        .cap = {.max_send_wr = 8, .max_recv_wr = RDMA_RING, .max_send_sge = 1, .max_recv_sge = 1}};
    struct ibv_qp *qp = ibv_create_qp(pd, &ia);
    if (!qp) die("ibv_create_qp: %s", strerror(errno));
    struct ibv_qp_attr a = {.qp_state = IBV_QPS_INIT, .pkey_index = 0, .port_num = 1, .qp_access_flags = 0};
    if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) die("QP->INIT");
    for (int i = 0; i < RDMA_RING; i++) post_recv_buf(qp, rmr, (uint8_t *)recv_base + (size_t)i * slot_stride, i, msg);

    qpinfo_t me = {.lid = pa->lid, .qpn = qp->qp_num, .psn = (uint32_t)(lrand48() & 0xffffff)}, rem;
    xfer_exact(tcp_fd, &rem, &me, sizeof me);
    a = (struct ibv_qp_attr){.qp_state = IBV_QPS_RTR, .path_mtu = pa->active_mtu, .dest_qp_num = rem.qpn, .rq_psn = rem.psn,
        .ah_attr = {.is_global = 0, .dlid = rem.lid, .sl = 0, .src_path_bits = 0, .port_num = 1}};
    int rc = ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN);
    if (rc) die("QP->RTR: %s", strerror(rc));
    a = (struct ibv_qp_attr){.qp_state = IBV_QPS_RTS, .sq_psn = me.psn};
    if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_SQ_PSN)) die("QP->RTS");
    *out_qp = qp;
}

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
    mach_timebase_info(&g_tb);
    if (argc < 6) die("usage: tp2_rdma_helper <shm_name> <rdma_dev|tcp> <listen|peer_ip> <tcp_port> <msg_bytes> [watch_pid]");
    const char *shm_name = argv[1];
    const char *devname = argv[2];
    const char *peer = strcmp(argv[3], "listen") ? argv[3] : NULL;
    int port = atoi(argv[4]);
    uint32_t msg = (uint32_t)atoi(argv[5]);
    if (msg > SHM_SLOT_BYTES) die("msg %u > SHM_SLOT_BYTES", msg);
    if (argc >= 7) g_watch_pid = atoi(argv[6]);
    int tcp_only = !strcmp(devname, "tcp");

    shm_unlink(shm_name);
    int sfd = shm_open(shm_name, O_CREAT | O_RDWR, 0600);
    if (sfd < 0) die("shm_open %s: %s", shm_name, strerror(errno));
    if (ftruncate(sfd, sizeof(Tp2Shm)) != 0) die("ftruncate: %s", strerror(errno));
    Tp2Shm *shm = (Tp2Shm *)mmap(NULL, sizeof(Tp2Shm), PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
    if (shm == MAP_FAILED) die("mmap: %s", strerror(errno));
    close(sfd);
    memset(shm, 0, sizeof(Tp2Shm));

    int tcp_fd = tcp_open(peer, port);

    struct ibv_context *ctx = NULL;
    struct ibv_pd *pd = NULL;
    struct ibv_cq *cq = NULL, *cq64 = NULL, *cq32 = NULL;
    struct ibv_mr *smr = NULL, *rmr = NULL, *smr64 = NULL, *rmr64 = NULL, *rmr32 = NULL;
    struct ibv_qp *qp = NULL, *qp64 = NULL, *qp32 = NULL;
    uint32_t pf_chunk = SHM_PF_BYTES;
    int t32_qmode = getenv("TP2_RDMA_Q8") ? atoi(getenv("TP2_RDMA_Q8")) : 2;
    uint32_t t32_bytes = (t32_qmode == 3) ? (uint32_t)SHM_T32_Q4_BYTES
                       : (t32_qmode == 2) ? (uint32_t)SHM_T32_Q6_BYTES
                       : (t32_qmode == 1) ? (uint32_t)SHM_T32_Q8_BYTES
                                          : (uint32_t)SHM_T32_BYTES;

    if (!tcp_only) {
        int ndev = 0;
        struct ibv_device **list = ibv_get_device_list(&ndev);
        struct ibv_device *dev = NULL;
        for (int i = 0; i < ndev; i++) if (!strcmp(ibv_get_device_name(list[i]), devname)) dev = list[i];
        if (!dev) die("RDMA device %s not found", devname);
        ctx = ibv_open_device(dev);
        ibv_free_device_list(list);
        if (!ctx) die("ibv_open_device %s failed", devname);
        struct ibv_port_attr pa;
        if (ibv_query_port(ctx, 1, &pa)) die("ibv_query_port");
        pd = ibv_alloc_pd(ctx);
        cq = ibv_create_cq(ctx, 32, NULL, NULL, 0);
        cq64 = ibv_create_cq(ctx, 32, NULL, NULL, 0);
        cq32 = ibv_create_cq(ctx, 32, NULL, NULL, 0);

        smr = ibv_reg_mr(pd, shm->send_buf, SHM_SLOT_BYTES, IBV_ACCESS_LOCAL_WRITE);
        rmr = ibv_reg_mr(pd, shm->recv_buf, sizeof(shm->recv_buf), IBV_ACCESS_LOCAL_WRITE);
        smr64 = ibv_reg_mr(pd, shm->pf_send_buf, SHM_PF256_BYTES, IBV_ACCESS_LOCAL_WRITE);
        rmr64 = ibv_reg_mr(pd, shm->pf_recv_buf, sizeof(shm->pf_recv_buf), IBV_ACCESS_LOCAL_WRITE);
        rmr32 = ibv_reg_mr(pd, shm->t32_recv_buf, sizeof(shm->t32_recv_buf), IBV_ACCESS_LOCAL_WRITE);
        if (!smr || !rmr || !smr64 || !rmr64 || !rmr32) die("ibv_reg_mr on shm failed: %s", strerror(errno));

        init_uc_qp(pd, cq, &pa, tcp_fd, &qp, rmr, shm->recv_buf, SHM_SLOT_BYTES, msg);
        if (pa.max_msg_sz > 0 && SHM_PF_BYTES > pa.max_msg_sz) {
            pf_chunk = 131072u; // 128 KB exact divisor of 655,360 B (5 chunks)
        }
        init_uc_qp(pd, cq64, &pa, tcp_fd, &qp64, rmr64, shm->pf_recv_buf, SHM_PF_BYTES, pf_chunk);
        init_uc_qp(pd, cq32, &pa, tcp_fd, &qp32, rmr32, shm->t32_recv_buf, SHM_T32_BYTES, t32_bytes);
    }
    tcp_barrier(tcp_fd);

    printf("HELPER: %s READY (dev=%s shm=%s msg=%u B t32=%u B pf64=%u B [chunk=%u B] bulk=%u B)\n",
           tcp_only ? "TCP-LOOPBACK" : "RDMA 3xQP RTS", devname, shm_name, msg,
           t32_bytes, (uint32_t)SHM_PF_BYTES, pf_chunk, (uint32_t)SHM_BULK_BYTES);
    fflush(stdout);
    atomic_store_explicit(&shm->ready, 1, memory_order_release);

    int pend[RDMA_RING], ph = 0, pn = 0;
    int pend64[RDMA_RING], ph64 = 0, pn64 = 0;
    int pend32[RDMA_RING], ph32 = 0, pn32 = 0;
    uint64_t seen = 0;
    int idle_timeout_s = getenv("TP2_HELPER_TIMEOUT_S") ? atoi(getenv("TP2_HELPER_TIMEOUT_S")) : 180;
    double last_active = now_us();
    for (;;) {
        uint64_t seq = atomic_load_explicit(&shm->cmd_seq, memory_order_acquire);
        if (seq == seen) {
            double idle_us = now_us() - last_active;
            if (idle_us > 50000.0) {
                check_watch_pid();
                // Start idle timeout only AFTER the first command (seen > 0) so cold ANE compiles never time out
                if (seen > 0 && idle_timeout_s > 0 && idle_us > (double)idle_timeout_s * 1e6) {
                    fprintf(stderr, "HELPER: idle timeout (%ds) -> shutting down cleanly\n", idle_timeout_s);
                    break;
                }
                usleep(1000);
            }
            continue;
        }
        last_active = now_us();
        seen = seq;
        uint32_t op = atomic_load_explicit(&shm->cmd_op, memory_order_relaxed);
        if (op == HELPER_OP_QUIT) {
            atomic_store_explicit(&shm->ack_seq, seq, memory_order_release);
            break;
        }
        if (op == HELPER_OP_BARRIER) {
            tcp_barrier(tcp_fd);
            atomic_store_explicit(&shm->ack_seq, seq, memory_order_release);
            continue;
        }
        if (op == HELPER_OP_TCP_SEND) {
            uint32_t bytes = atomic_load_explicit(&shm->cmd_bytes, memory_order_relaxed);
            if (bytes > SHM_BULK_BYTES) die("op4 bytes %u > SHM_BULK_BYTES", bytes);
            if (bytes > 0) send_exact(tcp_fd, shm->bulk_buf, bytes);
            atomic_store_explicit(&shm->ack_seq, seq, memory_order_release);
            continue;
        }
        if (op == HELPER_OP_TCP_RECV || op == HELPER_OP_TCP_RECV_IDLE) {
            uint32_t bytes = atomic_load_explicit(&shm->cmd_bytes, memory_order_relaxed);
            if (bytes > SHM_BULK_BYTES) die("op5/7 bytes %u > SHM_BULK_BYTES", bytes);
            if (bytes > 0) {
                if (op == HELPER_OP_TCP_RECV_IDLE) recv_exact_idle(tcp_fd, shm->bulk_buf, bytes);
                else recv_exact(tcp_fd, shm->bulk_buf, bytes);
            }
            atomic_store_explicit(&shm->ack_seq, seq, memory_order_release);
            continue;
        }
        if (op == HELPER_OP_RDMA_EXCH256) {
            uint32_t raw_bytes = atomic_load_explicit(&shm->cmd_bytes, memory_order_relaxed);
            uint32_t buf_idx = raw_bytes & 1u;
            uint32_t bytes = raw_bytes & ~1u;
            if (bytes == 0u || bytes > SHM_PF256_BYTES || (bytes % pf_chunk) != 0u) {
                die("RDMA_EXCH256 bytes %u invalid (pf_chunk=%u max=%u)", bytes, pf_chunk, (uint32_t)SHM_PF256_BYTES);
            }
            uint8_t *dst_buf = buf_idx ? shm->pf256_recv_buf2 : shm->pf256_recv_buf;
            if (tcp_only) {
                if (!peer) {
                    send_exact(tcp_fd, shm->pf_send_buf, bytes);
                    recv_exact(tcp_fd, dst_buf, bytes);
                } else {
                    recv_exact(tcp_fd, dst_buf, bytes);
                    send_exact(tcp_fd, shm->pf_send_buf, bytes);
                }
            } else {
                // Continuous back-to-back pipelined streaming (window=3 out of RDMA_RING=4 -> 1 spare RX WR always posted!)
                uint32_t n_chunks = bytes / pf_chunk;
                uint32_t next_send = 0, sent_done = 0, recv_done = 0;
                uint32_t max_inflight = 3u;
                double t0 = now_us();
                while (sent_done < n_chunks || recv_done < n_chunks) {
                    while (next_send < n_chunks && ((int32_t)next_send - (int32_t)recv_done) < (int32_t)max_inflight) {
                        uint32_t off = next_send * pf_chunk;
                        struct ibv_sge sge = {.addr = (uintptr_t)(shm->pf_send_buf + off), .length = pf_chunk, .lkey = smr64->lkey};
                        struct ibv_send_wr wr = {.wr_id = RDMA_SEND_ID, .sg_list = &sge, .num_sge = 1,
                                                 .opcode = IBV_WR_SEND, .send_flags = IBV_SEND_SIGNALED}, *bad;
                        if (ibv_post_send(qp64, &wr, &bad)) die("ibv_post_send(qp64 256): %s", strerror(errno));
                        next_send++;
                    }
                    struct ibv_wc wc[8];
                    int n = ibv_poll_cq(cq64, 8, wc);
                    if (n < 0) die("ibv_poll_cq(cq64 256)");
                    for (int i = 0; i < n; i++) {
                        if (wc[i].status != IBV_WC_SUCCESS) {
                            die("RDMA256 wc err: %s (wr_id=0x%llx opcode=%d byte_len=%u)",
                                ibv_wc_status_str(wc[i].status), (unsigned long long)wc[i].wr_id,
                                (int)wc[i].opcode, wc[i].byte_len);
                        }
                        if (wc[i].wr_id == RDMA_SEND_ID) { sent_done++; continue; }
                        pend64[(ph64 + pn64++) % RDMA_RING] = (int)wc[i].wr_id;
                    }
                    while (pn64 > 0 && recv_done < n_chunks) {
                        int slot = pend64[ph64]; ph64 = (ph64 + 1) % RDMA_RING; pn64--;
                        memcpy(dst_buf + (size_t)recv_done * pf_chunk, shm->pf_recv_buf[slot], pf_chunk);
                        post_recv_buf(qp64, rmr64, shm->pf_recv_buf[slot], slot, pf_chunk);
                        recv_done++;
                    }
                    if (!n && now_us() - t0 > 5e6) die("RDMA256 exchange timeout (5s, sent=%u/%u recv=%u/%u)", sent_done, n_chunks, recv_done, n_chunks);
                }
            }
            atomic_store_explicit(&shm->recv_slot, buf_idx, memory_order_relaxed);
            atomic_store_explicit(&shm->ack_seq, seq, memory_order_release);
            double tw = now_us();
            while (atomic_load_explicit(&shm->rel_seq, memory_order_acquire) < seq) {
                if (now_us() - tw > 5e6) die("compute rel_seq timeout (5s) [pf256]");
            }
            continue;
        }
        if (op == HELPER_OP_RDMA_EXCH32 || op == HELPER_OP_RDMA_EXCH32_Q8) {
            uint32_t bytes = atomic_load_explicit(&shm->cmd_bytes, memory_order_relaxed);
            if (bytes != t32_bytes) die("RDMA_EXCH32 bytes %u != configured t32_bytes %u", bytes, t32_bytes);
            if (tcp_only) {
                if (!peer) {
                    send_exact(tcp_fd, shm->pf_send_buf, bytes);
                    recv_exact(tcp_fd, shm->t32_recv_buf[0], bytes);
                } else {
                    recv_exact(tcp_fd, shm->t32_recv_buf[0], bytes);
                    send_exact(tcp_fd, shm->pf_send_buf, bytes);
                }
                atomic_store_explicit(&shm->recv_slot, 0, memory_order_relaxed);
                atomic_store_explicit(&shm->ack_seq, seq, memory_order_release);
                double tw = now_us();
                while (atomic_load_explicit(&shm->rel_seq, memory_order_acquire) < seq) {
                    if (now_us() - tw > 5e6) die("compute rel_seq timeout (5s) [exch32]");
                }
                continue;
            }
            struct ibv_sge sge = {.addr = (uintptr_t)shm->pf_send_buf, .length = t32_bytes, .lkey = smr64->lkey};
            struct ibv_send_wr wr = {.wr_id = RDMA_SEND_ID, .sg_list = &sge, .num_sge = 1,
                                     .opcode = IBV_WR_SEND, .send_flags = IBV_SEND_SIGNALED}, *bad;
            if (ibv_post_send(qp32, &wr, &bad)) die("ibv_post_send(qp32): %s", strerror(errno));
            int sent = 0;
            double t0 = now_us();
            while (!sent || !pn32) {
                struct ibv_wc wc[8];
                int n = ibv_poll_cq(cq32, 8, wc);
                if (n < 0) die("ibv_poll_cq(qp32)");
                for (int i = 0; i < n; i++) {
                    if (wc[i].status != IBV_WC_SUCCESS) {
                        die("RDMA32 wc err: %s (wr_id=0x%llx opcode=%d byte_len=%u)",
                            ibv_wc_status_str(wc[i].status), (unsigned long long)wc[i].wr_id,
                            (int)wc[i].opcode, wc[i].byte_len);
                    }
                    if (wc[i].wr_id == RDMA_SEND_ID) { sent = 1; continue; }
                    pend32[(ph32 + pn32++) % RDMA_RING] = (int)wc[i].wr_id;
                }
                if (!n && now_us() - t0 > 5e6) die("RDMA32 exchange timeout (5s)");
            }
            int slot = pend32[ph32];
            ph32 = (ph32 + 1) % RDMA_RING;
            pn32--;
            atomic_store_explicit(&shm->recv_slot, (uint32_t)slot, memory_order_relaxed);
            atomic_store_explicit(&shm->ack_seq, seq, memory_order_release);
            double tw = now_us();
            while (atomic_load_explicit(&shm->rel_seq, memory_order_acquire) < seq) {
                if (now_us() - tw > 5e6) die("compute rel_seq timeout (5s) [exch32]");
            }
            post_recv_buf(qp32, rmr32, shm->t32_recv_buf[slot], slot, t32_bytes);
            continue;
        }
        if (op == HELPER_OP_RDMA_EXCH64) {
            uint32_t bytes = atomic_load_explicit(&shm->cmd_bytes, memory_order_relaxed);
            if (bytes != SHM_PF_BYTES) die("RDMA_EXCH64 bytes %u != SHM_PF_BYTES %u", bytes, (uint32_t)SHM_PF_BYTES);
            if (tcp_only) {
                if (!peer) {
                    send_exact(tcp_fd, shm->pf_send_buf, bytes);
                    recv_exact(tcp_fd, shm->pf_recv_buf[0], bytes);
                } else {
                    recv_exact(tcp_fd, shm->pf_recv_buf[0], bytes);
                    send_exact(tcp_fd, shm->pf_send_buf, bytes);
                }
                atomic_store_explicit(&shm->recv_slot, 0, memory_order_relaxed);
                atomic_store_explicit(&shm->ack_seq, seq, memory_order_release);
                double tw = now_us();
                while (atomic_load_explicit(&shm->rel_seq, memory_order_acquire) < seq) {
                    if (now_us() - tw > 5e6) die("compute rel_seq timeout (5s) [pf64]");
                }
                continue;
            }
            if (pf_chunk == SHM_PF_BYTES) {
                struct ibv_sge sge = {.addr = (uintptr_t)shm->pf_send_buf, .length = SHM_PF_BYTES, .lkey = smr64->lkey};
                struct ibv_send_wr wr = {.wr_id = RDMA_SEND_ID, .sg_list = &sge, .num_sge = 1,
                                         .opcode = IBV_WR_SEND, .send_flags = IBV_SEND_SIGNALED}, *bad;
                if (ibv_post_send(qp64, &wr, &bad)) die("ibv_post_send(qp64): %s", strerror(errno));
                int sent = 0;
                double t0 = now_us();
                while (!sent || !pn64) {
                    struct ibv_wc wc[8];
                    int n = ibv_poll_cq(cq64, 8, wc);
                    if (n < 0) die("ibv_poll_cq(cq64)");
                    for (int i = 0; i < n; i++) {
                        if (wc[i].status != IBV_WC_SUCCESS) {
                            die("RDMA64 wc err: %s (wr_id=0x%llx opcode=%d byte_len=%u)",
                                ibv_wc_status_str(wc[i].status), (unsigned long long)wc[i].wr_id,
                                (int)wc[i].opcode, wc[i].byte_len);
                        }
                        if (wc[i].wr_id == RDMA_SEND_ID) { sent = 1; continue; }
                        pend64[(ph64 + pn64++) % RDMA_RING] = (int)wc[i].wr_id;
                    }
                    if (!n && now_us() - t0 > 5e6) die("RDMA64 exchange timeout (5s)");
                }
                int slot = pend64[ph64];
                ph64 = (ph64 + 1) % RDMA_RING;
                pn64--;
                atomic_store_explicit(&shm->recv_slot, (uint32_t)slot, memory_order_relaxed);
                atomic_store_explicit(&shm->ack_seq, seq, memory_order_release);
                double tw = now_us();
                while (atomic_load_explicit(&shm->rel_seq, memory_order_acquire) < seq) {
                    if (now_us() - tw > 5e6) die("compute rel_seq timeout (5s) [pf64]");
                }
                post_recv_buf(qp64, rmr64, shm->pf_recv_buf[slot], slot, SHM_PF_BYTES);
            } else {
                // Pipelined chunked fallback if port max_msg_sz < 640 KB (lands directly into pf_recv_buf[0])
                uint32_t n_chunks = SHM_PF_BYTES / pf_chunk;
                uint32_t next_send = 0, sent_done = 0, recv_done = 0;
                static uint8_t tmp_chunk[SHM_PF_BYTES];
                double t0 = now_us();
                while (sent_done < n_chunks || recv_done < n_chunks) {
                    while (next_send < n_chunks && ((int32_t)next_send - (int32_t)recv_done) < (int32_t)RDMA_RING) {
                        uint32_t off = next_send * pf_chunk;
                        struct ibv_sge sge = {.addr = (uintptr_t)(shm->pf_send_buf + off), .length = pf_chunk, .lkey = smr64->lkey};
                        struct ibv_send_wr wr = {.wr_id = RDMA_SEND_ID, .sg_list = &sge, .num_sge = 1,
                                                 .opcode = IBV_WR_SEND, .send_flags = IBV_SEND_SIGNALED}, *bad;
                        if (ibv_post_send(qp64, &wr, &bad)) die("ibv_post_send(qp64 chunk): %s", strerror(errno));
                        next_send++;
                    }
                    struct ibv_wc wc[8];
                    int n = ibv_poll_cq(cq64, 8, wc);
                    if (n < 0) die("ibv_poll_cq(cq64 chunk)");
                    for (int i = 0; i < n; i++) {
                        if (wc[i].status != IBV_WC_SUCCESS) die("RDMA64 chunk wc err: %s", ibv_wc_status_str(wc[i].status));
                        if (wc[i].wr_id == RDMA_SEND_ID) { sent_done++; continue; }
                        pend64[(ph64 + pn64++) % RDMA_RING] = (int)wc[i].wr_id;
                    }
                    while (pn64 > 0 && recv_done < n_chunks) {
                        int slot = pend64[ph64]; ph64 = (ph64 + 1) % RDMA_RING; pn64--;
                        memcpy(tmp_chunk + recv_done * pf_chunk, shm->pf_recv_buf[slot], pf_chunk);
                        post_recv_buf(qp64, rmr64, shm->pf_recv_buf[slot], slot, pf_chunk);
                        recv_done++;
                    }
                    if (!n && now_us() - t0 > 5e6) die("RDMA64 chunk timeout");
                }
                memcpy(shm->pf_recv_buf[0], tmp_chunk, SHM_PF_BYTES);
                atomic_store_explicit(&shm->recv_slot, 0, memory_order_relaxed);
                atomic_store_explicit(&shm->ack_seq, seq, memory_order_release);
                double tw = now_us();
                while (atomic_load_explicit(&shm->rel_seq, memory_order_acquire) < seq) {
                    if (now_us() - tw > 5e6) die("compute rel_seq timeout (5s) [pf64 chunk]");
                }
            }
            continue;
        }
        if (op == HELPER_OP_RDMA_EXCH16) {
            uint32_t bytes = atomic_load_explicit(&shm->cmd_bytes, memory_order_relaxed);
            if (bytes != 2u * msg || bytes > SHM_SLOT_BYTES) {
                die("RDMA_EXCH16 bytes %u != 2*msg (%u)", bytes, 2u * msg);
            }
            int s_got[2] = {0, 1};
            if (tcp_only) {
                if (!peer) {
                    send_exact(tcp_fd, shm->send_buf, bytes);
                    recv_exact(tcp_fd, shm->recv_buf[0], msg);
                    recv_exact(tcp_fd, shm->recv_buf[1], msg);
                } else {
                    recv_exact(tcp_fd, shm->recv_buf[0], msg);
                    recv_exact(tcp_fd, shm->recv_buf[1], msg);
                    send_exact(tcp_fd, shm->send_buf, bytes);
                }
            } else {
                // Zero-copy 2 x msg (2 x 80 KB = 160 KB) on qp: expose both RX slots directly without 160 KB memcpy!
                for (uint32_t c = 0; c < 2u; c++) {
                    struct ibv_sge sge = {.addr = (uintptr_t)(shm->send_buf + (size_t)c * msg), .length = msg, .lkey = smr->lkey};
                    struct ibv_send_wr wr = {.wr_id = RDMA_SEND_ID, .sg_list = &sge, .num_sge = 1,
                                             .opcode = IBV_WR_SEND, .send_flags = IBV_SEND_SIGNALED}, *bad;
                    if (ibv_post_send(qp, &wr, &bad)) die("ibv_post_send(exch16): %s", strerror(errno));
                }
                uint32_t sent_done = 0, recv_done = 0;
                double t0 = now_us();
                while (sent_done < 2u || recv_done < 2u) {
                    struct ibv_wc wc[8];
                    int n = ibv_poll_cq(cq, 8, wc);
                    if (n < 0) die("ibv_poll_cq(exch16)");
                    for (int i = 0; i < n; i++) {
                        if (wc[i].status != IBV_WC_SUCCESS) {
                            die("RDMA16 wc err: %s (wr_id=0x%llx opcode=%d byte_len=%u)",
                                ibv_wc_status_str(wc[i].status), (unsigned long long)wc[i].wr_id,
                                (int)wc[i].opcode, wc[i].byte_len);
                        }
                        if (wc[i].wr_id == RDMA_SEND_ID) { sent_done++; continue; }
                        pend[(ph + pn++) % RDMA_RING] = (int)wc[i].wr_id;
                    }
                    while (pn > 0 && recv_done < 2u) {
                        int slot = pend[ph]; ph = (ph + 1) % RDMA_RING; pn--;
                        s_got[recv_done++] = slot;
                    }
                    if (!n && now_us() - t0 > 5e6) die("RDMA16 exchange timeout (5s, sent=%u/2 recv=%u/2)", sent_done, recv_done);
                }
            }
            atomic_store_explicit(&shm->recv_slot, (uint32_t)(s_got[0] | (s_got[1] << 8)), memory_order_relaxed);
            atomic_store_explicit(&shm->ack_seq, seq, memory_order_release);
            double tw = now_us();
            while (atomic_load_explicit(&shm->rel_seq, memory_order_acquire) < seq) {
                if (now_us() - tw > 5e6) die("compute rel_seq timeout (5s) [exch16]");
            }
            if (!tcp_only) {
                post_recv_buf(qp, rmr, shm->recv_buf[s_got[0]], s_got[0], msg);
                post_recv_buf(qp, rmr, shm->recv_buf[s_got[1]], s_got[1], msg);
            }
            continue;
        }
        // HELPER_OP_RDMA_EXCH: symmetric exchange (decode hot path!)
        uint32_t bytes = atomic_load_explicit(&shm->cmd_bytes, memory_order_relaxed);
        if (bytes != msg) die("RDMA_EXCH bytes %u != posted recv msg %u (Apple TB4 UC requires exact length match)", bytes, msg);
        if (tcp_only) {
            if (!peer) {
                send_exact(tcp_fd, shm->send_buf, bytes);
                recv_exact(tcp_fd, shm->recv_buf[0], bytes);
            } else {
                recv_exact(tcp_fd, shm->recv_buf[0], bytes);
                send_exact(tcp_fd, shm->send_buf, bytes);
            }
            atomic_store_explicit(&shm->recv_slot, 0, memory_order_relaxed);
            atomic_store_explicit(&shm->ack_seq, seq, memory_order_release);
            double tw = now_us();
            while (atomic_load_explicit(&shm->rel_seq, memory_order_acquire) < seq) {
                if (now_us() - tw > 5e6) die("compute rel_seq timeout (5s)");
            }
            continue;
        }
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
                if (wc[i].status != IBV_WC_SUCCESS) {
                    die("RDMA wc err: %s (wr_id=0x%llx opcode=%d byte_len=%u send_bytes=%u posted_msg=%u)",
                        ibv_wc_status_str(wc[i].status), (unsigned long long)wc[i].wr_id,
                        (int)wc[i].opcode, wc[i].byte_len, bytes, msg);
                }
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
        double tw = now_us();
        while (atomic_load_explicit(&shm->rel_seq, memory_order_acquire) < seq) {
            if (now_us() - tw > 5e6) die("compute rel_seq timeout (5s) -- compute process died?");
        }
        post_recv_buf(qp, rmr, shm->recv_buf[slot], slot, msg);
    }

    if (!tcp_only) {
        ibv_destroy_qp(qp64);
        ibv_destroy_qp(qp);
        ibv_dereg_mr(smr64);
        ibv_dereg_mr(rmr64);
        ibv_dereg_mr(smr);
        ibv_dereg_mr(rmr);
        ibv_destroy_cq(cq64);
        ibv_destroy_cq(cq);
        ibv_dealloc_pd(pd);
        ibv_close_device(ctx);
    }
    close(tcp_fd);
    munmap(shm, sizeof(Tp2Shm));
    shm_unlink(shm_name);
    return 0;
}
