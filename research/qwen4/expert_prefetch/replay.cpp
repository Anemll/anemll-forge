// Compare every predicted ID with the Python policy on a complete diagnostic trace.
// Build on Apple Silicon with clang++ -O3 -std=c++17 replay.cpp -framework Accelerate -o replay
#define ACCELERATE_NEW_LAPACK
#include "../m6_ane/q4_predict.h"
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <memory>

int main(int argc, char **argv) {
    using namespace q4_predict;
    if (argc < 3 || argc > 5 || (strcmp(argv[2], "tuned") && strcmp(argv[2], "budget"))) return 2;
    if (argc == 5 && strcmp(argv[4], "--fit12") && strcmp(argv[4], "--d2")) return 2;
    if (argc >= 4 && (std::strlen(argv[3]) != 1 || *argv[3] < '1' || *argv[3] > '8')) return 2;
    const int cap = argc >= 4 ? *argv[3] - '0' : 3;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 2;
    auto read = [&](auto &v, size_t bytes) {
        if (fread(&v, 1, bytes, f) != bytes) {
            std::fprintf(stderr, "Incomplete trace\n");
            std::exit(2);
        }
    };
    auto h = std::make_unique<History>();
    h->wide = !strcmp(argv[2], "tuned");
    if (argc == 5) h->model = !strcmp(argv[4], "--fit12") ? &twelve : &distance_two;
    char tag[8];
    read(tag, 8);
    const unsigned distance = !memcmp(tag, "Q4DIST02", 8) ? 2 : 1;
    if (h->model == &distance_two && distance != 2) return 2;
    const bool wide = distance == 2 || !memcmp(tag, "Q4ROUTE2", 8) || !memcmp(tag, "Q4TEST12", 8);
    if (!wide && memcmp(tag, "Q4ROUTE1", 8)) return 2;
    constexpr int T = History::T;
    float source[2][T*2048], early[2][T*256], scores[T*256];
    uint32_t n = 0, width = 0;
    double elapsed = 0;
    for (;;) {
        read(tag, 8);
        if (!memcmp(tag, "Q4END001", 8)) break;
        uint32_t layer, rows, bytes;
        memcpy(&layer, tag, 4);
        memcpy(&rows, tag+4, 4);
        read(bytes, 4);
        if (layer != n % 40 || !rows || rows > (wide ? T : 6) ||
            (layer && rows != width) || !bytes || bytes > (2u << 20)) return 2;
        width = rows;
        ++n;
        uint8_t cached[256];
        int slots[256], ids[T*8];
        read(cached, 256);
        read(ids, rows * 8 * 4);
        read(scores, rows * 256 * 4);
        for (int e = 0; e < 256; ++e) slots[e] = cached[e] ? e : -1;
        const unsigned slot = layer % distance;
        if (layer >= distance) {
            History::Choice out[8];
            const auto start = std::chrono::steady_clock::now();
            int count = h->select(layer, rows, source[slot], early[slot], slots, cap, out);
            elapsed += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            for (int i = 0; i < cap; ++i) {
                if (i < count && (unsigned(out[i].id) >= 256 || cached[out[i].id])) return 2;
                printf("%d%c", i < count ? out[i].id : -1, i + 1 < cap ? ' ' : '\n');
            }
            h->observe(layer, rows, scores);
        }
        if (layer + distance < 40) read(early[slot], rows * 256 * 4);
        __fp16 hidden[T*2048];
        read(hidden, rows * 2048 * 2);
        for (unsigned i = 0; i < rows*2048; ++i) source[slot][i] = hidden[i];
    }
    if (fgetc(f) != EOF || ferror(f)) return 2;
    fclose(f);
    std::fprintf(stderr, "%.4f ms scoring %u forecasts\n", elapsed, h->predicted);
    if (!n || n%40 || h->observed != h->predicted || h->predicted != n/40*(40-distance) ||
        h->with_history != (n/40 - 1)*(40-distance)) return 2;
}
