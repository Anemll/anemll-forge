// Turn saved output-head inputs into real token scores, using output.weight from the model file.
//   row_scores MODEL.gguf A.rows A.idx [B.rows B.idx]
//   row_scores MODEL.gguf A.rows A.idx APP.eval      check this tool against the app's own scores (Q4H_PF_EVAL file)
// .rows: 2048 float32 per row. .idx: int32 row numbers, one per generated token (same count in A and B).
// Prints per token: number, best token and top five of A, then for B: best token, top five, largest score
// change among either top five, largest change over the whole vocabulary, KL(A||B) in nats.
// The check prints per position: number, position, best token here, the app's saved score for that token, the app's
// highest saved score, largest difference over the whole vocabulary, scores outside the limit. The limit is fixed in advance: one FP16 step at that value, because
// the app rounds its scores to FP16 when saving, or 0.002 near zero.
#include <Accelerate/Accelerate.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { K = 2048, V = 248320, BLOCK = 176, ROW_BYTES = K / 256 * BLOCK, TYPE_Q5_K = 13, BATCH = 128, SLICE = 4096 };
static void die(const char *m) { fprintf(stderr, "row_scores: %s\n", m); exit(1); }
static const uint8_t *map(const char *path, size_t *n) {
    int fd = open(path, O_RDONLY); struct stat st;
    if (fd < 0 || fstat(fd, &st) || !st.st_size) die(path);
    void *p = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
    if (p == MAP_FAILED) die("mmap"); *n = st.st_size; return p;
}
static const uint8_t *P, *END;
static uint64_t rd(int n) { if (P + n > END) die("model file header ends early"); uint64_t v = 0; memcpy(&v, P, n); P += n; return v; }
static void skip(uint64_t n) { if (n > (uint64_t)(END - P)) die("model file header ends early"); P += n; }
static void skip_value(uint32_t t) {
    static const int size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t == 8) { skip(rd(8)); return; }
    if (t == 9) { uint32_t e = rd(4); uint64_t n = rd(8); if (e == 8) { while (n--) skip(rd(8)); } else if (e < 13 && size[e]) skip(n * size[e]); else die("unknown array type"); return; }
    if (t > 12) die("unknown value type"); skip(size[t]);
}
static const uint8_t *find_head(const uint8_t *f, size_t n) {
    P = f; END = f + n; if (memcmp(f, "GGUF", 4)) die("not a GGUF file"); P += 8;
    uint64_t tensors = rd(8), keys = rd(8), align = 32, off = 0, next = UINT64_MAX; int found = 0;
    while (keys--) { uint64_t l = rd(8); const uint8_t *k = P; skip(l); uint32_t t = rd(4);
        if (l == 17 && !memcmp(k, "general.alignment", 17)) align = rd(4); else skip_value(t); }
    const uint8_t *table = P;
    for (int pass = 0; pass < 2; ++pass) { P = table;
        for (uint64_t i = 0; i < tensors; ++i) { uint64_t l = rd(8); const uint8_t *k = P; skip(l); uint32_t nd = rd(4); uint64_t d[4] = {1, 1, 1, 1};
            if (nd > 4) die("bad tensor"); for (uint32_t j = 0; j < nd; ++j) d[j] = rd(8); uint32_t t = rd(4); uint64_t o = rd(8);
            if (!pass && l == 13 && !memcmp(k, "output.weight", 13)) { found = 1; off = o; if (t != TYPE_Q5_K || nd != 2 || d[0] != K || d[1] != V) die("output.weight is not Q5_K 2048 x 248320"); }
            if (pass && o > off && o < next) next = o; } }
    if (!found) die("output.weight not found");
    uint64_t base = ((uint64_t)(P - f) + align - 1) / align * align, bytes = (uint64_t)V * ROW_BYTES;
    if (next != UINT64_MAX && next - off != (bytes + align - 1) / align * align) die("output.weight has an unexpected size");
    if (base + off + bytes > n) die("model file is too short");
    return f + base + off;
}
static void decode(const uint8_t *b, float *out) {   // one Q5_K block of 256 values
    __fp16 h[2]; uint32_t u[3]; memcpy(h, b, 4); memcpy(u, b + 4, 12);
    uint32_t s[2] = {u[0] & 0x3f3f3f3f, (u[2] & 0x0f0f0f0f) | ((u[0] >> 6 & 0x03030303) << 4)}, m[2] = {u[1] & 0x3f3f3f3f, (u[2] >> 4 & 0x0f0f0f0f) | ((u[1] >> 6 & 0x03030303) << 4)};
    const uint8_t *sc = (const uint8_t *)s, *mn = (const uint8_t *)m, *hi = b + 16, *lo = b + 48;
    for (int g = 0; g < 8; ++g) for (int i = 0; i < 32; ++i) {
        int q = (g & 1 ? lo[g / 2 * 32 + i] >> 4 : lo[g / 2 * 32 + i] & 15) + ((hi[i] >> g & 1) << 4);
        out[g * 32 + i] = (float)h[0] * sc[g] * q - (float)h[1] * mn[g]; }
}
static void top5(const float *l, int *id) {
    for (int r = 0; r < 5; ++r) { int b = -1; for (int v = 0; v < V; ++v) { int used = 0; for (int j = 0; j < r; ++j) used |= id[j] == v; if (!used && (b < 0 || l[v] > l[b])) b = v; } id[r] = b; }
}
static double log_sum(const float *l, float *mx) { vDSP_maxv(l, 1, mx, V); double s = 0; for (int v = 0; v < V; ++v) s += exp((double)l[v] - *mx); return log(s); }
int main(int c, char **a) {
    if (c < 4 || c > 6) die("usage: row_scores MODEL.gguf A.rows A.idx [B.rows B.idx | APP.eval]");
    size_t ne = 0; const uint8_t *app = c == 5 ? map(a[4], &ne) : NULL;
    size_t n, nr[2], ni[2]; const uint8_t *f = map(a[1], &n), *head = find_head(f, n); int two = c == 6;
    const float *rows[2]; const int32_t *idx[2];
    for (int s = 0; s <= two; ++s) { rows[s] = (const float *)map(a[2 + 2 * s], &nr[s]); idx[s] = (const int32_t *)map(a[3 + 2 * s], &ni[s]); if (nr[s] % (K * 4) || ni[s] % 4) die("bad row or index file"); }
    if (two && ni[0] != ni[1]) die("A and B name different numbers of tokens");
    long T = ni[0] / 4; if (app && ne != (size_t)T * (4 + 2 * V)) die("the app's score file has a different number of positions");
    float *W = malloc((size_t)SLICE * K * 4), *X = malloc((size_t)BATCH * K * 4), *L[2] = {malloc((size_t)BATCH * V * 4), malloc((size_t)BATCH * V * 4)};
    if (!W || !X || !L[0] || !L[1]) die("out of memory");
    for (long t0 = 0; t0 < T; t0 += BATCH) { int m = T - t0 < BATCH ? (int)(T - t0) : BATCH;
        for (int v0 = 0; v0 < V; v0 += SLICE) { int nv = V - v0 < SLICE ? V - v0 : SLICE;
            dispatch_apply(nv, DISPATCH_APPLY_AUTO, ^(size_t v) { for (int k = 0; k < K / 256; ++k) decode(head + (size_t)(v0 + v) * ROW_BYTES + k * BLOCK, W + v * K + k * 256); });
            for (int s = 0; s <= two; ++s) {
                for (int i = 0; i < m; ++i) { int32_t r = idx[s][t0 + i]; if (r < 0 || (size_t)(r + 1) * K * 4 > nr[s]) die("row number out of range"); memcpy(X + (size_t)i * K, rows[s] + (size_t)r * K, K * 4); }
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, nv, K, 1, X, K, W, K, 0, L[s] + v0, V); } }
        for (int i = 0; i < m; ++i) { const float *x = L[0] + (size_t)i * V, *y = L[1] + (size_t)i * V; int p[5], q[5]; top5(x, p);
            if (app) { const uint8_t *r = app + (size_t)(t0 + i) * (4 + 2 * V); int32_t pos; memcpy(&pos, r, 4); __fp16 mine; memcpy(&mine, r + 4 + 2 * p[0], 2); int out = 0; float dv = 0, mx = -INFINITY;
                for (int v = 0; v < V; ++v) { __fp16 h; memcpy(&h, r + 4 + 2 * v, 2); float w = h, d = fabsf(w - x[v]); mx = fmaxf(mx, w);
                    float step = w ? ldexpf(1, ilogbf(w) - 10) : 0; dv = fmaxf(dv, d); out += !(d <= fmaxf(step, 0.002f)); }
                printf("%ld\t%d\t%d\t%.7g\t%.7g\t%.5f\t%d\n", t0 + i, pos, p[0], (float)mine, mx, dv, out); continue; }
            printf("%ld\t%d\t", t0 + i, p[0]); for (int j = 0; j < 5; ++j) printf("%d:%.4f%s", p[j], x[p[j]], j < 4 ? "," : "");
            if (two) { top5(y, q); float mx, my, d5 = 0, dv = 0; double zx = log_sum(x, &mx), zy = log_sum(y, &my), kl = 0;
                for (int j = 0; j < 5; ++j) { d5 = fmaxf(d5, fabsf(x[p[j]] - y[p[j]])); d5 = fmaxf(d5, fabsf(x[q[j]] - y[q[j]])); }
                for (int v = 0; v < V; ++v) { dv = fmaxf(dv, fabsf(x[v] - y[v])); double lp = (double)x[v] - mx - zx; if (lp > -40) kl += exp(lp) * (lp - ((double)y[v] - my - zy)); }
                printf("\t%d\t", q[0]); for (int j = 0; j < 5; ++j) printf("%d:%.4f%s", q[j], y[q[j]], j < 4 ? "," : ""); printf("\t%.4f\t%.4f\t%.4e", d5, dv, kl); }
            printf("\n"); } }
    return ferror(stdout) || fflush(stdout) ? 1 : 0;
}
