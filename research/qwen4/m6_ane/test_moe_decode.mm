// Exercise the production grouped decode encoder on synthetic GGUF weights.
// The independent eight-route kernels stage inputs in threadgroup memory.
#include "qwen4_m6_hybrid_engine.mm"
#include <cassert>
#include <memory>
#include <random>

static void test_next_route() {
    layer_class_lru cache;
    cache.init(4);
    cache.slot_of[1] = 0;
    cache.slot_of[2] = 1;
    cache.n_filled = 2;
    cache.last_use[1] = 0;
    cache.last_use[2] = 1;
    M4NextRoute plan;
    plan.limit = 3;
    // Row 0 has an eighth score of 4 and row 1 has 0. Rank by the
    // per-row difference, merge duplicate experts and break ties by ID.
    float x[2][Q4_N_EXP] = {};
    std::fill_n(x[0], 8, 4.f);
    x[0][1] = x[0][2] = 6.f;
    x[0][3] = x[0][4] = 4.3125f;
    x[0][5] = 4.25f;
    x[1][4] = .5f;
    x[1][9] = x[1][10] = .375f;
    auto select = [&](bool cold) {
        plan.select(&x[0][0], 2, cache, 2, .3125f, cold);
    };
    select(true);
    assert(plan.count == 3 && plan.choices[0].id == 4 && plan.choices[0].margin == .5f);
    assert(plan.choices[1].id == 9 && plan.choices[2].id == 10);
    plan.limit = 4;
    select(true);
    assert(plan.count == 4 && plan.choices[3].id == 3);
    select(false);
    assert(plan.count == 1 && plan.choices[0].id == 1);
    plan.queued = 2;
    int32_t actual[Q4_TOP_K] = {0,1,2,3,4,5,6,7};
    plan.observe(2, actual, 1);
    assert(plan.used == 1 && plan.count == 0 && plan.queued == -1);
    x[1][0] = NAN;
    select(true);
    assert(plan.count == 0 && cache.n_filled == 2 && cache.slot_of[4] == -1);
    puts("PASS next-layer margins, row deduplication, cached eligibility and invalid scores");
}

static void test_seed_warm() {
    layer_class_lru cache;
    cache.init(7);
    bool hit;
    for (int k = 0; k < 5; ++k) assert(cache.acquire(k, 1, hit) == k && !hit);
    cache.end_batch(16);
    cache.acquire(0, 4, hit);
    const auto initial = cache;
    layer_exp_info l = {};
    l.slab_byte_off = 16380;
    l.slot_bytes = 32768 + 256;
    // The last occupied slot was admitted after seeding. Do not access
    // that slot or any vacant space past the supplied range.
    std::vector<uint8_t> slab(l.slab_byte_off + 4 * l.slot_bytes, 77);
    float logits[12][Q4_N_EXP] = {};
    for (int i = 0; i < 6; ++i) logits[i][i] = 8 - i;
    int32_t ids[8] = {1,2,5,6,7,8,9,10};
    M4SeedWarm w;
    auto &p = w.plan;
    p.limit = 3;
    auto begin = [&](int il, int count, size_t bytes) {
        w.start(il, logits[0], 12, cache, count, l, slab.data(), bytes);
    };
    begin(40, 4, slab.size());
    begin(1, 4, slab.size() - 1);
    begin(1, 6, slab.size());
    assert(!p.passes && p.queued == -1);
    begin(1, 4, slab.size());
    begin(2, 4, slab.size());
    assert(p.queued == 1 && p.passes == 1 && p.count == 3);
    for (int i = 0; i < 3; ++i) assert(p.choices[i].id == i+1);
    w.finish(1, ids, 1);
    assert(!p.failures && p.queued == -1 && p.requested == 3 && p.used == 2 &&
           w.ready <= 2 && p.bytes == 3*l.slot_bytes && w.elapsed > 0);
    p.limit = 1;
    begin(2, 4, slab.size());
    w.finish(3, ids, 1);
    assert(p.failures == 1 && p.requested == 4 && p.used == 2 && p.batches == 2);
    logits[0][0] = NAN;
    begin(1, 4, slab.size());
    assert(p.queued == -1 && p.passes == 3 && p.batches == 2);
    assert(cache.key_of == initial.key_of && cache.prev == initial.prev &&
           cache.next == initial.next && cache.clock == initial.clock);
    assert(std::all_of(slab.begin(), slab.end(), [](auto x){ return x == 77; }));
    puts("PASS seeded lookahead bounds, first-use eligibility, joins and unchanged cache");
}

static void test_two_layer_reader() {
    auto reader = std::make_unique<M4NextReads>();
    assert(!reader->allocate(9) && !reader->allocate(0) && !reader->allocate(8, 3));
    assert(reader->allocate(8, 2) && reader->distance() == 2);
    assert(&reader->bank(0) == &reader->bank(2) && &reader->bank(1) != &reader->bank(2));
    auto hist = std::make_unique<q4_predict::History>();
    hist->wide = true;
    float state[12][2048] = {}, logits[12][256] = {};
    int slots[256];
    std::fill_n(slots, 256, -1);
    for (int i = 0; i < 12; ++i) logits[i][i] = 3.f;
    q4_predict::History::Choice out[8];
    assert(!hist->select(2, 12, state[0], logits[0], slots, 9, out));
    for (int pass = 0; pass < 2; ++pass) {
        for (int il = 0; il < 40; ++il) {
            if (il >= 2) {
                // Distinct source and error per target, even after a wrap.
                // Per-row constant offsets disappear during centering.
                float actual[12][256];
                for (int t = 0; t < 12; ++t) {
                    for (int e = 0; e < 256; ++e)
                        actual[t][e] = logits[t][e] + t;
                    actual[t][128 + il] += .25f;
                }
                hist->observe(il, 12, actual[0]);
                const auto &stored = hist->layers[il];
                for (int t = 0; t < 12; ++t) {
                    int k = (pass * 12 + t) % 16;
                    assert(stored.h[k][12 * (il - 2) + t] == 1.f);
                    assert(stored.errors[k][128 + il] == .25f * 255 / 256);
                    assert(stored.errors[k][0] == -.25f / 256);
                }
            }
            if (il < 38) {
                memset(state, 0, sizeof(state));
                for (int t = 0; t < 12; ++t) state[t][12 * il + t] = 1.f;
                int n = hist->select(il+2, 12, state[0], logits[0], slots, 8, out);
                assert(n == 8);
                for (int i = 0; i < n; ++i) assert(out[i].id == i);
                assert(!hist->select(il+2, 12, state[0], logits[0], slots, 8, out));
            }
        }
    }
    assert(hist->predicted == 76 && hist->observed == 76 && hist->with_history == 38);
    for (int il = 2; il < 40; ++il)
        assert(hist->layers[il].n == 16 && hist->layers[il].next == 8);

    FILE *f = tmpfile();
    assert(f);
    unsigned char planes[2][3][8];
    for (int i = 0; i < 48; ++i) reinterpret_cast<unsigned char *>(planes)[i] = i;
    assert(fwrite(planes, 1, 48, f) == 48 && !fflush(f));
    layer_exp_info layers[2] = {};
    M4NextRoute plan;
    plan.count = 8;
    for (int i = 0; i < 8; ++i) plan.choices[i].id = i;
    for (int b = 0; b < 2; ++b) {
        auto &l = layers[b];
        l.gate_off = 24*b; l.up_off = 24*b + 8; l.down_off = 24*b + 16;
        l.gate_exp_bytes = l.up_exp_bytes = l.down_exp_bytes = 1;
        l.slot_bytes = 3; l.slot_off_gate = 0; l.slot_off_up = 1; l.slot_off_down = 2;
        assert(reader->bank(b).submit(fileno(f), b+2, l, plan) == 24);
    }
    for (int b : {1,0}) {
        struct Job { int exp_id; const uint8_t *prefetched; } jobs[] = {{7, nullptr}, {0, nullptr}, {8, nullptr}};
        auto &bank = reader->bank(b+2);
        assert(bank.consume(b+2, layers[b], jobs, 3) == 6);
        assert(bank.ready + bank.late == 2 && bank.copied == 2 && !jobs[2].prefetched);
        for (int i = 0; i < 2; ++i)
            for (int p = 0; p < 3; ++p)
                assert(jobs[i].prefetched[p] == planes[b][p][jobs[i].exp_id]);
    }
    fclose(f);
    puts("PASS two-layer forecast history, bounded reads, distinct banks and demand deadlines");
}

static int cold_interior(const void *p, size_t length, char *flags) {
    const size_t page = getpagesize();
    assert(!(uintptr_t(p) % page) && !(length % page));
    memset(flags, MINCORE_PAGED_OUT, length / page);
    flags[0] = MINCORE_INCORE;
    return 0;
}

static void test_hit_pages() {
    const size_t page = getpagesize(), stride = page * 4;
    void *mem = nullptr;
    assert(!posix_memalign(&mem, page, stride * 4 + page));
    memset(mem, 17, stride * 4 + page);
    auto *base = (uint8_t *)mem + 37;
    const uint16_t counts[4] = {3, 2, 0, 1};
    for (int mode : {1, 2}) {
        M4HitPages h(mode, cold_interior);
        bool later[4] = {false, true, false, false};
        h.inspect(7, counts, later, 4, base, 4 * stride, stride);
        auto &s = h.samples[7];
        assert(h.pending == &s && !h.failures && s.slots == 2 && s.cold == 2);
        assert(s.pages == 6 && s.absent == 4 && s.out == 4);
        assert(later[0] == (mode == 2) && later[1] && !later[2] && later[3] == (mode == 2));
        if (mode == 2) {
            assert(h.touches.size() == 4 && h.touches.front() == (uint8_t *)mem + 2 * page);
            assert(h.touches.back() == (uint8_t *)mem + 3 * stride + 3 * page);
        }
        h.finish();
        assert(h.touches.empty() && !memcmp(mem, base, stride * 4));
        h.inspect(2, counts, later, 4, base, 4 * stride - 1, stride);
        assert(h.failures == 1 && !h.samples[2].slots);
        s.attribute({2, 10}, {3, 6}, {4, 7});
        assert(s.before == 1000 && s.inside == 1000 && s.after == 3000);
        s.attribute({4, 5}, {}, {2, 8});
        assert(s.inside == 2000);
        s.attribute({3, 4}, {3, 4}, {5, 6});
        s.attribute({4, 3}, {}, {1, 2});
        assert(s.before == 1000 && s.inside == 2000 && s.after == 3000);
    }
    M4HitPages bad(2, [](const void *, size_t, char *) { return -1; });
    for (int mode : {3, 4, 5, 6}) {
        M4HitPages sample(mode, [](const void *p, size_t len, char *flags) {
            assert(len == size_t(getpagesize()) && !(uintptr_t(p) % len));
            flags[0] = MINCORE_PAGED_OUT;
            return 0;
        });
        bool deferred[4] = {false, true, false, false};
        if (mode >= 5) {
            sample.inspect(0, counts, deferred, 4, base, 4 * stride, stride);
            assert(sample.samples[0].slots == 2 && !sample.samples[0].pages && !sample.scan_ns);
            assert(!deferred[0] && !deferred[3] && sample.touches.empty());
            sample.observe(4.999);
            sample.next_pass();
            assert(!sample.should_probe(0));
            sample.observe(5.0);
            assert(sample.should_probe(17) == (mode == 6));
            sample.next_pass();
            assert(sample.should_probe(0) && sample.should_probe(17) && !sample.should_probe(18));
            sample.inspect(18, counts, deferred, 4, base, 4 * stride, stride);
            assert(sample.samples[18].slots == 2 && !sample.samples[18].pages && !sample.scan_ns);
        }
        sample.inspect(7, counts, deferred, 4, base, 4 * stride, stride);
        auto &s = sample.samples[7];
        assert(s.pages == 2 && s.absent == 2 && s.cold == 2 && s.slots == 2);
        assert(s.touched == (mode >= 4 ? 6 : 0));
        assert(deferred[0] == (mode >= 4) && deferred[1] && !deferred[2] && deferred[3] == (mode >= 4));
        if (mode >= 4) {
            assert(sample.touches.front() == (uint8_t *)mem + page);
            assert(sample.touches.back() == (uint8_t *)mem + 3 * stride + 3 * page);
        }
        sample.finish();
        assert(sample.join_ns == s.join_ns);
        sample.next_pass();
        assert(sample.should_probe(7) == (mode != 6));
    }
    bool later[4] = {false, true, false, false};
    bad.inspect(7, counts, later, 4, base, 4 * stride, stride);
    assert(bad.failures == 2 && !later[0] && !later[3] && bad.touches.empty());
    free(mem);
    puts("PASS pinned hit pages, boundary exclusion, probe fallback, joins and kernel overlap");
}

static void test_read_window() {
    M4NextRoute plan;
    plan.count = plan.limit = 8;
    for (int i = 0; i < 8; ++i) plan.choices[i] = {i, i < 3 ? .3f : -.2f};
    M4ReadWindow w;
    w.cutoff = 40;
    assert(w.admit(2, plan, 1000000) == 4 && w.ordinary == 3);
    assert(w.admit(3, plan, 1000000) == 6 && w.extra == 4);
    assert(w.selected == 16 && w.trimmed == 6 && w.limited == 2 && w.extra_bytes == 4000000);
    w.observe(3, 500, 500, 600);
    w.observe(3, 500, 600, 499);
    assert(!w.samples);
    for (int i = 0; i < 64; ++i) w.observe(3, 10, 510, 30000000);
    assert(w.ns[0] == 1350000 && w.ns[1] >= 500000 && w.ns[1] < 500001 && w.bytes_per_ns >= 1.);
    assert(w.admit(3, plan, 2000000) == 1 && w.ordinary == 1);
    for (int i = 0; i < 64; ++i) w.observe(2, 10, 30000000, 100);
    assert(w.ns[0] <= 2500000 && w.ns[1] < 500001 && w.bytes_per_ns <= 4.5 && w.bytes_per_ns > 4.4);
    assert(w.admit(2, plan, 1000000) == 8);
    plan.count = 1;
    assert(w.admit(2, plan, 1000000) == 1);
    auto rate = w.bytes_per_ns;
    w.observe(2, 10, 50000, 20000000);
    assert(w.bytes_per_ns == rate);
    // Read only candidates within the deadline budget, then intersect with
    // actual routes. Include one candidate below the ordinary threshold.
    M4NextReads bank;
    assert(bank.allocate(8));
    bank.window.cutoff = 40;
    plan.count = 8;
    FILE *f = tmpfile();
    assert(f);
    const size_t len = 1 << 18;
    std::vector<uint8_t> data(len * 24);
    for (int i = 0; i < 24; ++i) std::fill_n(data.data() + i * len, len, i);
    assert(fwrite(data.data(), 1, data.size(), f) == data.size() && !fflush(f));
    layer_exp_info l = {};
    l.gate_exp_bytes = l.up_exp_bytes = l.down_exp_bytes = len;
    l.up_off = len * 8; l.down_off = len * 16;
    l.slot_bytes = len * 3; l.slot_off_up = len; l.slot_off_down = len * 2;
    assert(bank.submit(fileno(f), 1, l, plan) == 15 * len);
    struct Job { int exp_id; const uint8_t *prefetched; };
    Job jobs[] = {{0, nullptr}, {4, nullptr}, {5, nullptr}};
    bank.join();
    assert(bank.consume(1, l, jobs, 3) == 6 * len);
    for (int p = 0; p < 3; ++p) {
        assert(jobs[0].prefetched[p*len] == 8*p);
        assert(jobs[1].prefetched[(p+1)*len-1] == 8*p+4);
    }
    assert(!jobs[2].prefetched && bank.window.samples == 1 && bank.window.trimmed == 3);
    assert(bank.window.extra == 2 && bank.window.extra_used == 1 && bank.window.extra_ready == 1);
    assert(bank.window.extra_saved == 3*len && bank.window.extra_bytes == 6*len);
    assert(!ftruncate(fileno(f), 0));
    assert(bank.submit(fileno(f), 2, l, plan));
    assert(!bank.consume(2, l, jobs, 0) && bank.failures && bank.window.samples == 1);
    fclose(f);
    puts("PASS read window timing, bounds, feedback, relaxed matches, short reads and unused slots");
}

static void test_parallel_reader() {
    // Exercise identical copy, in-place and short-read decisions on the
    // demand worker. Leave one earlier reader blocked across the deadline.
    M4NextReads bank;
    assert(bank.allocate(3));
    bank.demand_group = dispatch_group_create();
    bank.vacant = true;
    layer_exp_info l = {};
    l.slot_bytes = 3;
    l.slot_off_up = 1;
    l.slot_off_down = 2;
    l.gate_exp_bytes = l.up_exp_bytes = l.down_exp_bytes = 1;
    auto q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    for (int trial = 0; trial < 96; ++trial) {
        struct Job { int exp_id, slot; const uint8_t *prefetched; };
        Job jobs[3] = {{9, 0, nullptr}, {12, 1, nullptr}, {13, 2, nullptr}};
        uint8_t slab[9] = {}, scratch[3] = {12, 13, 14};
        const int n = 1 + trial % 3;
        const bool fail = trial % 2 && n == 3;
        const unsigned before = bank.bypassed;
        uint8_t *dst = slab;
        Job *work = jobs;
        auto *plan = &bank;
        bank.layer = 3;
        bank.count = 3;
        bank.borrowed = 1;
        bank.ids[0] = 9;
        bank.ids[1] = 12;
        bank.ids[2] = 13;
        bank.dest[0] = dst;
        bank.dest[1] = scratch;
        bank.dest[2] = bank.storage.get();
        bank.issued_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        const auto deadline = bank.issued_ns + 1;
        auto gate = dispatch_semaphore_create(0);
        dispatch_group_async(bank.reads, q, ^{
            dispatch_semaphore_wait(gate, DISPATCH_TIME_FOREVER);
            for (int i = 0; i < 9; ++i) {
                plan->complete[i] = !(fail && i == 8);
                plan->finished_ns[i] = deadline + 1;
            }
            for (int i = 0; i < 3; ++i) {
                dst[i] = 9+i;
                plan->dest[2][i] = fail ? 0xff : 13+i;
            }
        });
        __block uint64_t reused = 0;
        int fetches = 0;
        int *called = &fetches;
        dispatch_group_async(bank.demand_group, q, ^{
            reused = plan->load(3, l, work, n, dst, [&]{
                ++*called;
                for (int i = 0; i < n; ++i) {
                    const auto &job = work[i];
                    auto target = dst + job.slot * 3;
                    if (job.prefetched == target) continue;
                    for (int p = 0; p < 3; ++p)
                        target[p] = job.prefetched ? job.prefetched[p] : uint8_t(job.exp_id+p);
                }
            }, deadline);
        });
        dispatch_semaphore_signal(gate);
        assert(!dispatch_group_wait(bank.demand_group, dispatch_time(DISPATCH_TIME_NOW, 5*NSEC_PER_SEC)));
        assert(reused == 3 * (n - int(fail)) && !bank.count && bank.layer == -1);
        assert(fetches == (n > 1) && bank.bypassed == before + (n == 1));
        for (int i = 0; i < n; ++i)
            for (int p = 0; p < 3; ++p) assert(slab[3*i+p] == jobs[i].exp_id+p);
    }
    assert(bank.ready == 0 && bank.late == 176 && bank.failures == 16 && bank.in_place == 96);
    puts("PASS 96 joined demand batches including direct placement, copies and failed projections");
}

static void test_vacant_placement() {
    // The allocation may spill into eviction slots. Compare every class
    // queue and later victim with a planner that never moved a destination.
    std::mt19937 rng(35);
    for (int free = 0; free <= 9; ++free)
        for (int actual = 1; actual <= 16; ++actual)
            for (int rep = 0; rep < 8; ++rep) {
                layer_class_lru cache;
                cache.init(24);
                bool hit;
                for (int e = 0; e < 24 - free; ++e)
                    cache.acquire(e, float(1 << (rng() % 4)), hit);
                cache.end_batch(3);
                M4NextReads bank;
                bank.first = cache.n_filled;
                bank.borrowed = std::min(free, 8);
                bank.layer = 2;
                int candidates[20];
                for (int i = 0; i < 20; ++i) candidates[i] = 30 + i;
                std::shuffle(candidates, candidates + 20, rng);
                std::copy_n(candidates, 8, bank.ids);
                int32_t pin[16];
                for (int i = 0; i < 16; ++i) pin[i] = 30 + i % actual;
                cache.begin_batch(2, pin);
                struct Job { int exp_id, slot; } jobs[16];
                int slots[Q4_N_EXP] = {};
                for (int j = 0; j < actual; ++j) {
                    int e = 30 + j;
                    slots[e] = cache.acquire(e, float(1 << (rng() % 4)), hit);
                    jobs[j] = {e, slots[e]};
                    assert(!hit);
                }
                auto control = cache;
                bank.place(2, cache, jobs, actual, slots);
                for (int i = 0; i < std::min(actual, bank.borrowed); ++i)
                    if (bank.ids[i] < 30 + actual) assert(slots[bank.ids[i]] == bank.first + i);
                for (int j = 0; j < actual; ++j) assert(cache.key_of[slots[30+j]] == 30+j);
                for (int round = 0; round < 4; ++round) {
                    for (int c = 0; c < cache.N_CLASS; ++c) {
                        int a = cache.head[c], b = control.head[c], last = -1;
                        for (int k = 0; a >= 0; ++k) {
                            assert(k < cache.n_slots && b >= 0 && cache.key_of[a] == control.key_of[b]);
                            assert(cache.prev[a] == last && cache.slot_of[cache.key_of[a]] == a);
                            last = a; a = cache.next[a]; b = control.next[b];
                        }
                        assert(b == -1 && last == cache.tail[c]);
                    }
                    for (int i = 0; i < 8; ++i) pin[i] = rng() % 64;
                    for (auto *l : {&cache, &control}) {
                        l->end_batch(2);
                        l->begin_batch(1, pin);
                        for (int i = 0; i < 8; ++i) l->acquire(pin[i], 4, hit);
                    }
                }
            }
    puts("PASS 1280 vacant slot permutations, mixed classes and subsequent victims");
}

// Match every codebook entry and sign pattern against the original packed
// bytes. IQ3 uses four magnitudes with either half of the sign byte.
static void test_grid(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    NSError *error = nil;
    auto pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"check_grid"] error:&error];
    assert(pso);
    auto errors = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
    assert(errors);
    *(uint32_t *)errors.contents = 0;
    auto cmd = [queue commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:errors offset:0 atIndex:0];
    [enc dispatchThreads:MTLSizeMake(2560 * 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    assert(!cmd.error && !*(uint32_t *)errors.contents);
    puts("PASS all 256 sign patterns on 2,560 IQ2 and IQ3 entries");
}

static const char grid_test_source[] = R"MSL(
kernel void check_grid(device atomic_uint *errors [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint k = i >> 8, s = i & 255u;
    uint2 raw;
    half4 a, b;
    if (k < 256) {
        raw = as_type<uint2>(iq2xxs_grid[k]);
        a = iq2xxs_values(k)[0]; b = iq2xxs_values(k)[1];
    } else if (k < 768) {
        k -= 256;
        raw = as_type<uint2>(iq2xs_grid[k]);
        a = iq2xs_values(k)[0]; b = iq2xs_values(k)[1];
    } else if (k < 1792) {
        k -= 768;
        raw = as_type<uint2>(iq2s_grid[k]);
        a = iq2s_values(k)[0]; b = iq2s_values(k)[1];
    } else if (k < 2048) {
        k -= 1792;
        raw = uint2(iq3xxs_grid[k]);
        a = b = iq3xxs_values(k);
    } else {
        k -= 2048;
        raw = uint2(iq3s_grid[k]);
        a = b = iq3s_values(k);
    }
    half4 lo = apply_sign4_lo(a, s), hi = apply_sign4_hi(b, s);
    for (int j = 0; j < 8; ++j) {
        int mag = int((raw[j >> 2] >> (8 * (j & 3))) & 255u);
        if ((j >= 4 ? hi[j - 4] : lo[j]) != half((s >> j) & 1u ? -mag : mag))
            atomic_fetch_add_explicit(errors, 1, memory_order_relaxed);
    }
}
)MSL";

int main() {
    test_hit_pages();
    test_read_window();
    test_parallel_reader();
    test_vacant_placement();
    test_next_route();
    test_seed_warm();
    test_two_layer_reader();
    for (size_t page : {4096u, 16384u}) {
        for (size_t offset : {0u, 256u, 8192u, 16383u}) {
            for (size_t bytes : {128u, 16384u, 16768u, 860160u, 966656u}) {
                const uintptr_t slot = page + offset;
                auto [start, len] = M4EvictedPages::interior(slot, bytes, page);
                assert(!(len % page));
                if (len) {
                    assert(!(start % page) && slot <= start && start - slot < page);
                    assert(start + len <= slot + bytes && slot + bytes - start - len < page);
                } else assert((slot + page - 1) / page >= (slot + bytes) / page);
            }
        }
    }
    @autoreleasepool {
        auto owner = std::make_unique<q4h_engine>();
        auto *eng = owner.get();
        auto dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 77;
        eng->dev = dev;
        eng->queue = [dev newCommandQueue];
        auto state = std::make_unique<q4_m4_state>();
        eng->m4_state = state.get();
        const bool indirect = [dev supportsFamily:(MTLGPUFamily)1010] &&
                              dev.argumentBuffersSupport == MTLArgumentBuffersTier2;
        NSError *err = nil;
        auto opts = [MTLCompileOptions new];
        if ([dev supportsFamily:(MTLGPUFamily)1010]) {
            opts.languageVersion = (MTLLanguageVersion)(4 << 16);
            opts.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1};
        }
        auto lib = [dev newLibraryWithSource:@(kQ4MoeMetalSource) options:opts error:&err];
        if (!lib) { NSLog(@"%@", err); return 1; }
        auto reference_lib = lib;
        if (getenv("TEST_MOE_FP_GRID")) {
            opts.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1, @"Q4_IQ_FP16": @1};
            auto source = [@(kQ4MoeMetalSource) stringByAppendingString:@(grid_test_source)];
            lib = [dev newLibraryWithSource:source options:opts error:&err];
            if (!lib) { NSLog(@"%@", err); return 1; }
            test_grid(dev, eng->queue, lib);
        }
        auto pipeline = [&](NSString *name) {
            // The independent eight-route reference always uses the original byte grids.
            auto library = [name containsString:@"_grp8_"] ? reference_lib : lib;
            auto p = [dev newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&err];
            assert(p);
            return p;
        };
        auto buffer = [&](size_t bytes) {
            auto b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            assert(b);
            return b;
        };
        // Exercise one block, the original split and two full blocks.
        const int T = getenv("TEST_TWELVE_ROWS") ? 12 : getenv("TEST_EIGHT_ROWS") ? 8 : 6;
        const int pairs = T * Q4_TOP_K;
        constexpr int start = 3;
        eng->pso_moe_reduce8 = pipeline(@"moe_reduce_8_kernel");
        eng->buf_moe_grp_slots = buffer(pairs * 4);
        eng->buf_moe_grp_offs = buffer((pairs + 1) * 4);
        eng->buf_moe_grp_tk = buffer(pairs * 4);
        eng->buf_cur_f32 = buffer((T + start) * Q4_D * 4);
        eng->buf_r_wts = buffer((T + start) * Q4_TOP_K * 4);
        eng->buf_moe_act = buffer(pairs * Q4_FF * 2);
        eng->buf_moe_down_tmp = buffer(pairs * Q4_D * 4);
        eng->buf_moe_out = buffer((T + start + 1) * Q4_D * 4);
        auto *slots = (int32_t *)eng->buf_moe_grp_slots.contents;
        auto *offsets = (uint32_t *)eng->buf_moe_grp_offs.contents;
        auto *routes = (uint32_t *)eng->buf_moe_grp_tk.contents;
        std::mt19937 rng(571);
        for (int i = 0; i < pairs; ++i) routes[i] = i;
        std::shuffle(routes, routes + pairs, rng);
        const std::vector<uint32_t> shuffled(routes, routes + pairs);
        for (int i = 0; i < (T + start) * Q4_D; ++i)
            ((float *)eng->buf_cur_f32.contents)[i] = (int(rng() % 1024) - 512) / 512.f;
        for (int i = 0; i < (T + start) * Q4_TOP_K; ++i)
            ((float *)eng->buf_r_wts.contents)[i] = float(1 + rng() % 40) / 200.f;

        struct Format { uint32_t type; const char *tag; };
        for (auto [type, tag] : {Format{Q4_TYPE_Q4_K, "q4_K"}, {Q4_TYPE_IQ1_S, "iq1_s"},
                                {Q4_TYPE_IQ1_M, "iq1_m"}, {Q4_TYPE_IQ2_XXS, "iq2_xxs"},
                                {Q4_TYPE_IQ2_XS, "iq2_xs"}, {Q4_TYPE_IQ2_S, "iq2_s"},
                                {Q4_TYPE_IQ3_XXS, "iq3_xxs"}, {Q4_TYPE_IQ3_S, "iq3_s"}}) {
            @autoreleasepool {
                // The I/O case below regroups a prefix of the same route buffer.
                // Restore the full permutation before the next quantization type.
                std::copy(shuffled.begin(), shuffled.end(), routes);
                auto &layer = eng->layers[0];
                layer.gate_type = layer.up_type = layer.down_type = type;
                eng->pso_moe_gu_grp[type] = pipeline([NSString stringWithFormat:@"moe_gu_grp_%s", tag]);
                eng->pso_moe_gu_grp8[type] = pipeline([NSString stringWithFormat:@"moe_gu_grp8_%s", tag]);
                eng->pso_moe_down_grp[type] = pipeline([NSString stringWithFormat:@"moe_down_grp_%s", tag]);
                eng->pso_moe_down_grp8[type] = pipeline([NSString stringWithFormat:@"moe_down_grp8_%s", tag]);
                const size_t block = q4_row_size(type, 256);
                const size_t bytes = q4_row_size(type, Q4_D) * Q4_FF;
                const size_t stride = 3 * bytes;
                // Run from a nonzero layer offset in a page-aligned arena
                // using the same allocation as production.
                eng->slru_bytes = ((pairs + 1) * stride + 16383) & ~size_t(16383);
                assert(!posix_memalign(&eng->slru_mem, 16384, eng->slru_bytes));
                auto slab = [dev newBufferWithBytesNoCopy:eng->slru_mem length:eng->slru_bytes
                                             options:MTLResourceStorageModeShared
                                         deallocator:^(void *ptr, NSUInteger) { free(ptr); }];
                assert(slab);
                layer.slab_byte_off = layer.slot_bytes = stride;
                eng->buf_slru = slab;
                eng->layer_lru[0].init(pairs);
                eng->layer_lru[0].n_filled = pairs;
                auto raw = (uint8_t *)slab.contents;
                for (size_t i = 0; i < slab.length; i += 4) *(uint32_t *)(raw + i) = rng();
                for (size_t i = 0; i < (pairs + 1) * stride; i += block) {
                    __fp16 scale = 0.00024f + (rng() % 20) * 0.00001f;
                    if (type == Q4_TYPE_IQ1_M) {
                        // The fp16 scale is spread across four high nibbles.
                        uint16_t bits;
                        memcpy(&bits, &scale, 2);
                        auto sc = (uint16_t *)(raw + i + 48);
                        for (int j = 0; j < 4; ++j)
                            sc[j] = (sc[j] & 4095) | (((bits >> (4 * j)) & 15) << 12);
                    } else {
                        memcpy(raw + i, &scale, 2);
                        if (type == Q4_TYPE_Q4_K) memcpy(raw + i + 2, &scale, 2);
                    }
                }
                for (int mode : {0, 1, 4}) {
                    int groups = 0;
                    offsets[0] = 0;
                    while (offsets[groups] < pairs) {
                        slots[groups] = pairs - 1 - groups;
                        int width = mode ? mode : groups < 16 ? 1 : groups < 22 ? 2 : groups < 26 ? 3 : 4;
                        offsets[groups + 1] = offsets[groups] + width;
                        ++groups;
                    }
                    assert(offsets[groups] == pairs);
                    MoeArgsHost args = {stride, stride, 0, bytes, 2 * bytes, uint32_t(T), uint32_t(groups)};
                    std::vector<float> ref;
                    for (int width : {-1, 0, 1, 2, 4, 8}) {
                        if (width > 0 && !indirect) continue;
                        const bool reference = width < 0;
                        state->decode_window_slots = std::max(0, width);
                        state->decode_windows[0].clear();
                        const auto before = state->window_slices;
                        auto dst = (float *)eng->buf_moe_out.contents + start * Q4_D;
                        std::fill_n(dst - 1, T * Q4_D + 2, NAN);
                        memset(eng->buf_moe_act.contents, 0xff, eng->buf_moe_act.length);
                        memset(eng->buf_moe_down_tmp.contents, 0xff, eng->buf_moe_down_tmp.length);
                        auto cb = [eng->queue commandBuffer];
                        auto enc = [cb computeCommandEncoder];
                        // The decode path writes hits first, then misses and the final sum.
                        int split = reference ? 0 : groups / 2 + 1;
                        auto encode = [&](int first, int n, bool reduce) {
                            m4_encode_moe_grouped_slice(eng, enc, 0, T, slab, args, first, n,
                                reference, reduce, start * Q4_D * 4, start * Q4_TOP_K * 4, start * Q4_D * 4);
                        };
                        if (split) encode(0, split, false);
                        encode(split, groups - split, true);
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.error) { NSLog(@"%@", cb.error); return 1; }
                        assert(state->window_slices - before == (width > 0 ? 2 : 0));
                        assert(std::isnan(dst[-1]) && std::isnan(dst[T * Q4_D]));
                        if (reference) ref.assign(dst, dst + T * Q4_D);
                        for (size_t i = 0; i < ref.size(); ++i)
                            assert(std::isfinite(dst[i]) && ref[i] == dst[i]);
                    }
                }
                if (indirect) {
                    eng->pso_moe_gu[type] = pipeline([NSString stringWithFormat:@"moe_gu_%s", tag]);
                    eng->pso_moe_down[type] = pipeline([NSString stringWithFormat:@"moe_down_%s", tag]);
                    auto ids = buffer(3 * Q4_TOP_K * sizeof(int32_t));
                    auto chosen = (int32_t *)ids.contents;
                    for (int i = 0; i < 3 * Q4_TOP_K; ++i) chosen[i] = (7 * i + 47) % 48;
                    chosen[10] = chosen[1];
                    for (int rows : {1, 2, 3}) {
                        std::vector<float> ref;
                        for (int width : {0, 1, 4}) {
                            state->decode_window_slots = width;
                            state->decode_windows[0].clear();
                            for (int run = 0; run < 2; ++run) {
                                auto before = state->window_slices;
                                auto cb = [eng->queue commandBuffer];
                                auto enc = [cb computeCommandEncoder];
                                MoeArgsHost args = {stride, stride, 0, bytes, 2 * bytes, uint32_t(rows), 0};
                                int32_t bad[] = {-1, pairs};
                                for (auto slot : bad)
                                    assert(!m4_bind_active_slots(eng, enc, 0, slab, &slot, 1, args));
                                assert(args.slot_bytes == stride);
                                auto dst = (float *)eng->buf_moe_out.contents;
                                std::fill_n(dst, rows * Q4_D + 1, NAN);
                                m4_encode_moe(eng, enc, 0, rows, slab, ids, args, false, false);
                                [enc endEncoding];
                                [cb commit];
                                [cb waitUntilCompleted];
                                assert(!cb.error && std::isnan(dst[rows * Q4_D]));
                                assert(state->window_slices - before == (width > 0));
                                if (ref.empty()) ref.assign(dst, dst + rows * Q4_D);
                                for (size_t i = 0; i < ref.size(); ++i)
                                    assert(std::isfinite(dst[i]) && ref[i] == dst[i]);
                            }
                        }
                    }
                }
                // Compare all I/O schedules against the same already-resident
                // values. Use a different projection plane for each file range.
                if (indirect && type == Q4_TYPE_IQ2_S) {
                    constexpr int experts = 16;
                    layer.gate_exp_bytes = layer.up_exp_bytes = layer.down_exp_bytes = bytes;
                    layer.gate_off = layer.slot_off_gate = 0;
                    layer.slot_off_up = bytes;
                    layer.slot_off_down = 2 * bytes;
                    layer.up_off = experts * bytes;
                    layer.down_off = experts * bytes * 2;
                    char path[] = "/tmp/q4-moe-io-XXXXXX";
                    int fd = mkstemp(path);
                    assert(fd >= 0);
                    auto file = fdopen(fd, "w+b");
                    assert(file);
                    eng->gguf_fd = fileno(file);
                    constexpr size_t header = 5113;
                    layer.gate_off += header;
                    layer.up_off += header;
                    layer.down_off += header;
                    assert(fseek(file, header, SEEK_SET) == 0);
                    auto src = raw + stride;
                    for (int p = 0; p < 3; ++p)
                        for (int e = 0; e < experts; ++e)
                            assert(fwrite(src + e * stride + p * bytes, 1, bytes, file) == bytes);
                    assert(!fflush(file));
                    state->gguf_mmap_size = size_t(ftell(file));
                    state->staging.allocate();
                    auto *tmp = state->staging.data.get();
                    assert(tmp && uintptr_t(tmp) % M4DecodeStaging::page == 0);
                    uint8_t edge[5] = {0x72, 0, 0, 0, 0x33};
                    auto size = state->gguf_mmap_size;
                    assert(m4_stage_projection(eng->gguf_fd, size, size - 3, 3, edge + 1, tmp) >= 3);
                    assert(edge[0] == 0x72 && edge[4] == 0x33);
                    assert(!memcmp(edge + 1, src + (experts - 1) * stride + 3 * bytes - 3, 3));
                    assert(!m4_stage_projection(eng->gguf_fd, size, size - 2, 3, edge + 1, tmp));
                    assert(!m4_stage_projection(eng->gguf_fd, size, UINT64_MAX, 3, edge + 1, tmp));
                    assert(!m4_stage_projection(eng->gguf_fd, size, header, M4DecodeStaging::stride, edge, tmp));
                    assert(!m4_stage_projection(eng->gguf_fd, size + 1, size - 2, 3, edge + 1, tmp));
                    eng->buf_r_ids = buffer(pairs * 4);
                    eng->buf_moe_slot_ids = buffer(pairs * 4);
                    for (int i = 0; i < pairs; ++i)
                        ((int32_t *)eng->buf_r_ids.contents)[i] = (i % Q4_TOP_K + (i / Q4_TOP_K) * 5) % experts;
                    // This test checks routed experts only. Suppress the unrelated
                    // shared-expert dispatch normally issued by the caller.
                    state->ane_shexp_launch = [](void *, int, int) {};
                    state->ane_sh_out_ptr = src;
                    state->decode_window_slots = 1;
                    state->decode_windows[0].clear();
                    auto &cache = eng->layer_lru[0];
                    // Keep the final prefill buffer alive past m4_pf_release.
                    // Deliberately give the down plane an independent stride.
                    auto &ps = state->pf_slots[1];
                    auto &last = eng->layers[39];
                    last = layer;
                    last.down_exp_bytes = bytes + 256;
                    ps.il = 39;
                    ps.off_gate = 512;
                    ps.off_up = ps.off_gate + Q4_N_EXP * bytes + 256;
                    ps.off_down = ps.off_up + Q4_N_EXP * bytes + 512;
                    const auto payload_end = ps.off_down + Q4_N_EXP * last.down_exp_bytes;
                    ps.cap = (payload_end + 16383) & ~size_t(16383);
                    ps.bytes = Q4_N_EXP * (2 * bytes + last.down_exp_bytes);
                    ps.buf = buffer(ps.cap);
                    ps.mem = ps.buf.contents;
                    auto &tail = state->tail_planes[1];
                    assert(!tail.retain_layer(39, ps, last));
                    ps.ok = true;
                    assert(!tail.retain_layer(38, ps, last));
                    ps.cap = payload_end - 1;
                    assert(!tail.retain_layer(39, ps, last));
                    ps.cap = ps.buf.length;
                    for (int e = 0; e < Q4_N_EXP; ++e) {
                        auto dst = static_cast<uint8_t *>(ps.mem);
                        auto w = src + (e % experts) * stride;
                        memcpy(dst + ps.off_gate + e * bytes, w, bytes);
                        memcpy(dst + ps.off_up + e * bytes, w + bytes, bytes);
                        memcpy(dst + ps.off_down + e * last.down_exp_bytes, w + 2 * bytes, bytes);
                    }
                    assert(tail.retain_layer(39, ps, last));
                    state->pf_n_bufs = 2;
                    m4_pf_release(state.get());
                    assert(!ps.buf && !ps.mem && state->has_tail(39) && !state->has_tail(38));
                    eng->layer_lru[39].init(pairs);
                    // Exercise the full verification width without requiring
                    // an unrelated shared-expert model in this unit test.
                    for (int j = 0; j < pairs; ++j) {
                        slots[j] = (Q4_N_EXP - pairs + j) % experts;
                        offsets[j] = j;
                        routes[j] = j;
                    }
                    offsets[pairs] = pairs;
                    std::vector<float> full_reference;
                    for (int layout : {0, 1, 2}) {
                        const bool planar = layout != 0;
                        if (layout == 1)
                            for (int j = 0; j < pairs; ++j) slots[j] = Q4_N_EXP - pairs + j;
                        tail.sliced = layout == 2;
                        auto cb = [eng->queue commandBuffer];
                        auto enc = [cb computeCommandEncoder];
                        auto *out = (float *)eng->buf_moe_out.contents;
                        std::fill_n(out, T * Q4_D, NAN);
                        MoeArgsHost args = {stride, stride, 0, bytes, 2 * bytes, uint32_t(T), uint32_t(pairs)};
                        if (planar) args = {0, bytes, tail.gate, tail.up, tail.down, uint32_t(T), uint32_t(pairs)};
                        m4_encode_moe(eng, enc, 39, T, planar ? tail.buf : slab, nil, args, true, false,
                                      planar ? last.down_exp_bytes : 0);
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        assert(!cb.error);
                        if (!planar) full_reference.assign(out, out + T * Q4_D);
                        for (size_t i = 0; i < full_reference.size(); ++i)
                            assert(std::isfinite(out[i]) && full_reference[i] == out[i]);
                    }
                    assert(tail.binds == 1 && tail.declarations == 3 * pairs);
                    for (int rows : {6, 3, 1}) {
                        std::vector<float> expected;
                        for (int warm : {16, 5, 0, 7}) {
                            if (warm == 7 && rows != 1) continue;
                            const int first_schedule = warm == 7 ? 17 : 0;
                            const int last_schedule = warm == 7 ? 17 : 27;
                            for (int schedule = first_schedule; schedule <= last_schedule; ++schedule) {
                                if (schedule == 17 && warm != 7) continue;
                                const bool fenced = schedule == 19;
                                const bool prepare = schedule >= 18;
                                const bool chain = schedule == 12 || prepare;
                                const bool vacant = schedule >= 13 && !prepare;
                                const bool metal = schedule == 8;
                                const bool ahead = schedule >= 9 && schedule != 12;
                                const bool overlap = metal || (!ahead && (schedule & 1));
                                const bool aligned = !ahead && (schedule & 2);
                                const bool discard = !chain && !ahead && (schedule & 4);
                                state->evicted = {discard};
                                if (aligned) state->staging.allocate();
                                else state->staging.data.reset();
                                const auto staged = state->staging.projections;
                                cache.init(pairs);
                                for (int i = 0; i < warm; ++i) {
                                    bool hit;
                                    assert(cache.acquire(i, 1, hit) == i && !hit);
                                }
                                // Fill unused slots with victims that are absent
                                // from this batch. Every subsequent miss evicts one.
                                if (discard) {
                                    for (int i = warm; i < pairs; ++i) {
                                        bool hit;
                                        assert(cache.acquire(i + experts, 1, hit) == i && !hit);
                                    }
                                }
                                // Each cold run re-poisons all miss destinations.
                                memset(src + warm * stride, 0xff, (experts - warm) * stride);
                                state->decode_reads = overlap ? dispatch_group_create() : nil;
                                state->expert_io = {};
                                if (metal) assert(state->expert_io.open(eng->dev, path));
                                auto before = state->decode_read_batches;
                                auto out = (float *)eng->buf_moe_out.contents;
                                std::fill_n(out, rows * Q4_D, NAN);
                                q4h_m4_reset_stats(eng);
                                state->next_reads.reset();
                                if (ahead) {
                                    auto &reader = state->next_reads;
                                    reader = std::make_unique<M4NextReads>();
                                    assert(reader->allocate());
                                    M4NextRoute plan;
                                    plan.count = 3;
                                    plan.choices[0].id = 0;
                                    plan.choices[1].id = 6;
                                    plan.choices[2].id = 7;
                                    auto info = layer;
                                    if (schedule == 11 || schedule == 14) info.down_off = size + 1;
                                    reader->vacant = vacant;
                                    if (vacant) {
                                        plan.choices[0].id = 7;
                                        plan.choices[1].id = 6;
                                        // Cover both a whole batch in place (16) and one
                                        // copied from beyond the admitted prefix (17).
                                        plan.choices[2].id = schedule >= 16 ? 5 : 0;
                                        if (schedule == 17) std::swap(plan.choices[0], plan.choices[2]);
                                        if (schedule == 15) eng->slru_bytes = 1;
                                    }
                                    const auto issued = reader->submit(eng->gguf_fd, schedule == 10 ? 1 : 0, info, plan, eng);
                                    if (schedule == 15) eng->slru_bytes = slab.length;
                                    assert(issued == 9 * bytes);
                                    assert(!reader->submit(eng->gguf_fd, 0, info, plan));
                                    state->stats.trunk_read_bytes += issued;
                                    eng->stats.ssd_bytes_read += issued;
                                }
                                id<MTLCommandBuffer> next = chain ? [eng->queue commandBuffer] : nil;
                                eng->verify_timing = {};
                                eng->verify_timing.active = chain;
                                const size_t result_bytes = rows * Q4_D * sizeof(float);
                                auto copy = chain ? buffer(result_bytes) : nil;
                                auto *s = state.get();
                                if (prepare) {
                                    s->next_reads->demand_group = dispatch_group_create();
                                    if (schedule == 20) s->next_reads->hit_pages = std::make_unique<M4HitPages>(1);
                                    if (schedule == 21) s->next_reads->hit_pages = std::make_unique<M4HitPages>(2, cold_interior);
                                    if (schedule == 22) s->next_reads->hit_pages = std::make_unique<M4HitPages>(3);
                                    if (schedule >= 23) {
                                        auto &probe = s->next_reads->hit_pages;
                                        int mode = schedule == 23 ? 4 : schedule <= 25 ? 5 : 6;
                                        probe = std::make_unique<M4HitPages>(mode,
                                            [](const void *, size_t, char *flags) { *flags = MINCORE_PAGED_OUT; return 0; });
                                        if (schedule == 25) { probe->next_pass(); probe->next_pass(); }
                                        if (schedule == 27) probe->observe(5.1);
                                    }
                                    if (fenced) {
                                        s->next_reads->fence.event = [dev newSharedEvent];
                                        assert(s->next_reads->fence.event);
                                    }
                                    eng->layer_lru[1].init(pairs);
                                    s->next_route.limit = 3;
                                    s->next_route.layer = 1;
                                    s->next_route.logits = buffer(rows * Q4_N_EXP * sizeof(float));
                                    auto *scores = (float *)s->next_route.logits.contents;
                                    std::fill_n(scores, rows * Q4_N_EXP, 0.f);
                                    scores[7] = 2.f;
                                }
                                M4AppendTrunk append = ^(id<MTLCommandBuffer> cb) {
                                    assert(cb == next && cb.status == MTLCommandBufferStatusNotEnqueued);
                                    if (prepare) {
                                        assert(s->next_route.layer == -1 && s->next_route.count == 1);
                                        assert(s->next_route.choices[0].id == 7);
                                        s->next_route.layer = 2;
                                    }
                                    auto blit = [cb blitCommandEncoder];
                                    [blit copyFromBuffer:eng->buf_moe_out sourceOffset:0 toBuffer:copy
                                       destinationOffset:0 size:result_bytes];
                                    [blit endEncoding];
                                };
                                M4TrunkSubmission submission;
                                m4_run_ffn_shexp_and_moe_async(eng, s, 0, rows, false, false, next, append, &submission);
                                const bool prepared = prepare && warm < experts;
                                assert(submission.submitted == (prepared && fenced));
                                if (prepare) {
                                    assert(s->next_reads->prepared_trunks == prepared);
                                    assert(s->next_reads->demand_batches == prepared);
                                    assert(s->next_route.layer == (prepared ? 2 : -1));
                                    auto &f = s->next_reads->fence;
                                    assert(f.batches == submission.submitted && f.event.signaledValue == f.batches);
                                    assert(f.early <= f.batches && bool(f.lead_ns) == bool(f.early));
                                    if (auto *h = s->next_reads->hit_pages.get()) {
                                        assert(h->touches.empty() && !h->failures);
                                        assert(bool(h->pending) == (prepared && rows >= 4));
                                        if (h->pending) {
                                            // This fixture supplies the shared expert on ANE.
                                            // An empty early GPU slice has no submission.
                                            assert(h->pending->slots == warm);
                                            assert((h->pending->issued > 0) == bool(state->pending_shexp_cb));
                                            if (schedule == 24 || schedule == 26)
                                                assert(!h->pending->pages && !h->pending->touched);
                                            else if (h->mode == 2 || h->mode >= 4) assert(h->pending->cold == warm);
                                        }
                                    }
                                }
                                if (chain) {
                                    // A second encoder must see the expert reduction before
                                    // any CPU readback, including with a CPU-signaled wait.
                                    assert(!state->pending_moe_cb);
                                    if (!submission.submitted) assert(next.status == MTLCommandBufferStatusNotEnqueued);
                                    assert(eng->verify_timing.chained_experts == 1);
                                    assert(eng->verify_timing.split_experts == bool(state->pending_shexp_cb));
                                    assert(eng->verify_timing.submissions == eng->verify_timing.split_experts + submission.submitted);
                                    if (!prepared) append(next);
                                    if (prepare) {
                                        assert(s->next_route.layer == 2);
                                        s->next_route = {};
                                    }
                                    if (submission.submitted) q4h_wait_committed_fast(eng, next, submission.target, 500);
                                    else { q4h_submit(eng, next); [next waitUntilCompleted]; }
                                    assert(!next.error && !memcmp(copy.contents, expected.data(), result_bytes));
                                } else {
                                    [state->pending_moe_cb waitUntilCompleted];
                                    assert(!state->pending_moe_cb.error);
                                }
                                eng->verify_timing.active = false;
                                assert(!state->pending_shexp_cb.error);
                                m4_collect_pending_gpu_times(state.get());
                                assert(state->decode_read_batches == before + (overlap && warm < experts));
                                assert(!state->expert_io.failures);
                                assert(state->expert_io.batches == (metal && warm < experts));
                                assert(state->expert_io.experts == (metal ? eng->stats.slru_misses : 0));
                                assert(state->expert_io.bytes == (metal ? state->stats.trunk_read_bytes : 0));
                                int reused = 0;
                                if (schedule == 17) reused = 1;
                                else if (schedule == 16 && warm < 16) reused = 3;
                                else if ((schedule == 9 || schedule == 13 || schedule == 15 || prepare) && warm < 16)
                                    reused = warm == 5 ? 2 : 3;
                                if (ahead) {
                                    auto &reader = state->next_reads;
                                    assert(!reader->count && reader->copied == reused);
                                    assert(reader->failures == (schedule == 11 || schedule == 14 ? 3 : 0));
                                    assert(reader->vacant_reads == (vacant && schedule != 15 ? 3 : 0));
                                    assert(reader->in_place == (schedule == 13 || schedule == 16 ? reused : 0));
                                    assert(reader->bypassed == (schedule == 16 && warm == 5 && rows == 1));
                                    assert(reader->in_place_bytes == reader->in_place * 3 * bytes);
                                    assert(reader->saved_bytes == reused * 3 * bytes);
                                }
                                assert(state->stats.trunk_read_bytes ==
                                       (eng->stats.slru_misses + (ahead ? 3 : 0) - reused) * (3 * bytes));
                                assert(eng->stats.ssd_bytes_read == state->stats.trunk_read_bytes);
                                assert(eng->stats.ms_ssd_io == state->stats.ms_moe_io);
                                assert(!state->stats.mtp_read_bytes && !state->stats.ms_mtp_io);
                                assert(state->staging.projections == staged + (aligned ? 3 * eng->stats.slru_misses : 0));
                                assert(!state->staging.fallbacks);
                                assert(!state->evicted.failures);
                                assert(state->evicted.slots == (discard ? eng->stats.slru_misses : 0));
                                assert(state->evicted.bytes <= state->evicted.slots * stride);
                                assert(state->evicted.bytes >= state->evicted.slots * (stride - 2 * vm_page_size));
                                if (expected.empty()) expected.assign(out, out + rows * Q4_D);
                                for (size_t i = 0; i < expected.size(); ++i)
                                    assert(std::isfinite(out[i]) && expected[i] == out[i]);
                                // Restore every source row for the next preload.
                                for (int e = 0; e < experts; ++e)
                                    for (int plane = 0; plane < 3; ++plane)
                                        assert(pread(eng->gguf_fd, src + e * stride + plane * bytes, bytes,
                                                     header + (plane * experts + e) * bytes) == ssize_t(bytes));
                            }
                        }
                        state->next_reads.reset();
                        for (bool sliced : {false, true}) {
                            const auto before = tail.binds;
                            tail.sliced = sliced;
                            q4h_m4_reset_stats(eng);
                            auto *out = (float *)eng->buf_moe_out.contents;
                            std::fill_n(out, rows * Q4_D, NAN);
                            m4_run_ffn_shexp_and_moe_async(eng, state.get(), 39, rows);
                            [state->pending_moe_cb waitUntilCompleted];
                            assert(!state->pending_moe_cb.error && !state->pending_shexp_cb);
                            m4_collect_pending_gpu_times(state.get());
                            assert(!eng->stats.slru_misses && !eng->stats.ssd_bytes_read &&
                                   !eng->layer_lru[39].n_filled && eng->stats.slru_hits);
                            assert(tail.binds == before + sliced);
                            for (size_t i = 0; i < expected.size(); ++i)
                                assert(std::isfinite(out[i]) && expected[i] == out[i]);
                        }
                    }
                    assert(tail.calls == 6 && tail.rows == 20);
                    q4h_m4_hybrid_end_decode(eng);
                    assert(!state->has_tail(39) && !tail.calls);
                    puts("PASS prefill planes retained through decode, mixed strides and release");
                    state->decode_reads = nil;
                    state->next_reads.reset();
                    puts("PASS chained expert output matches separate submissions for hot, mixed and cold routes");
                    puts("PASS next-layer staging, unused predictions, layer mismatch, short reads and byte accounting");
                    state->expert_io = {};
                    state->evicted = {};
                    puts("PASS page-aligned victim discard with pinned hits and complete refills");
                    assert(state->staging.projections && state->staging.extra);
                    state->staging.data.reset();
                    state->ane_shexp_launch = nullptr;
                    state->ane_sh_out_ptr = nullptr;
                    state->ane_shexp_pending = false;
                    fclose(file);
                    assert(!unlink(path));
                    eng->gguf_fd = -1;
                    puts("PASS Metal IO, aligned and direct reads match resident experts for hot, mixed and cold routes");
                }
                state->decode_windows[0].clear();
                eng->buf_slru = nil;
                eng->slru_mem = nullptr;
                printf("PASS grouped decode %s mixed, singleton and full groups\n", tag);
            }
        }
        if (indirect) printf("PASS active slot binding, grouped and direct, %llu slices\n", state->window_slices);
    }
}
