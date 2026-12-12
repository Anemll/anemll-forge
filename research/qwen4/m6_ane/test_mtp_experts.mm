// Exercise the production draft loader on a sparse synthetic Q4_K file.
// Run this on macOS as a standalone translation unit, without a model.
#include "qwen4_m6_hybrid_engine.mm"
#include <cassert>
#include <memory>
#include <random>

static void test_command_completion(id<MTLDevice> device) {
    Q4HVerifyTiming split;
    split.split_wait(2, 5, 3, 4);
    split.split_wait(2, 5, 1, 3);
    split.split_wait(2, 5, 1, 1.5);
    split.split_wait(2, 5, 3, 6); // GPU end after host completion
    split.split_wait(2, 5, 0, 1);
    assert(split.timed_waits == 3 && split.before_gpu == 1000 && split.inside_gpu == 2000 &&
           split.after_gpu == 6000);
    split.prefix({2, 6}, {1, 4}, {3, 5}, {4, 8});
    assert(split.prior_gpu_ms == 3000 && split.kernel_ms == 2000 && split.overlap_ms == 1000);
    split.prefix({2, 6}, {0, 3}, {3, NAN}, {8, 9});
    assert(split.prior_gpu_ms == 3000 && split.kernel_ms == 2000 && split.overlap_ms == 1000);
    split.prefix({2, 6}, {2, 3}, {5, 6}, {2, 6});
    assert(split.prior_gpu_ms == 5000 && split.kernel_ms == 6000 && split.overlap_ms == 3000);
    assert(split.max_gap_ms == 4000 && !split.before_first_ms && !split.between_ms);
    Q4HVerifyTiming gaps;
    gaps.layer = 13;
    gaps.prefix({2, 10}, {7, 8}, {4, 5}, {3, 6});
    assert(gaps.before_first_ms == 1000 && gaps.between_ms == 1000);
    assert(gaps.max_gap_layer == 13 && gaps.max_gap_ms == 4000);
    gaps.prefix({2, 6}, {}, {3, 5}, {});
    assert(gaps.before_first_ms == 2000 && gaps.between_ms == 1000);
    gaps.prefix({4, 5}, {1, 2}, {7, 8}, {4.5, 5});
    assert(gaps.before_first_ms == 2000 && gaps.between_ms == 1500);
    setenv("Q4H_SPIN_US", "1500", 1);
    const bool delayed = getenv("TEST_DELAYED_POLLS") != nullptr;
    setenv("Q4H_WAIT_EVENT", delayed ? "0" : "1", 1);
    setenv("Q4H_POLL_LEAD_US", "250", 1);
    auto eng = std::make_unique<q4h_engine>();
    auto queue = [device newCommandQueue];
    auto buffer = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    assert(queue && buffer);
    auto fill = [&](uint8_t value) {
        auto cb = [queue commandBuffer];
        auto blit = [cb blitCommandEncoder];
        [blit fillBuffer:buffer range:NSMakeRange(0, buffer.length) value:value];
        [blit endEncoding];
        return cb;
    };
    auto check = [&](uint8_t value) {
        auto bytes = static_cast<const uint8_t *>(buffer.contents);
        assert(std::all_of(bytes, bytes + buffer.length, [=](uint8_t b) { return b == value; }));
    };
    auto &timings = eng->verify_timing;
    // A blocked expert must see data published after submission. Repeat on
    // one timeline with both orders, including a zero event-poll target.
    auto data = [device newBufferWithLength:buffer.length options:MTLResourceStorageModeShared];
    auto ready = [device newSharedEvent];
    assert(data && ready);
    for (uint64_t ticket = 1; ticket <= 32; ++ticket) {
        const uint8_t value = uint8_t(80 + ticket);
        memset(data.contents, ~value, data.length);
        auto publish = [&]() {
            memset(data.contents, value, data.length);
            ready.signaledValue = ticket;
        };
        auto gated = [queue commandBuffer];
        [gated encodeWaitForEvent:ready value:ticket];
        auto blit = [gated blitCommandEncoder];
        [blit copyFromBuffer:data sourceOffset:0 toBuffer:buffer destinationOffset:0 size:data.length];
        [blit endEncoding];
        if (ticket % 2) publish();
        const auto target = q4h_submit_for_wait(eng.get(), gated, 500);
        assert(!target);
        if (!(ticket % 2)) {
            usleep(1000);
            assert(gated.status != MTLCommandBufferStatusCompleted);
            publish();
        }
        q4h_wait_committed_fast(eng.get(), gated, target, 500);
        assert(!gated.error && ready.signaledValue == ticket);
        check(value);
    }
    puts("PASS 32 demand fence values with early and late publication");
    timings.active = true;
    timings.layer = 17;
    q4h_commit_and_wait_fast(eng.get(), fill(1));
    check(1);
    eng->spin_ev = [device newSharedEvent];
    assert(eng->spin_ev);
    for (int i = 2; i <= 4; ++i) {
        q4h_commit_and_wait_fast(eng.get(), fill(i));
        check(i);
        assert(eng->spin_ev.signaledValue == i - 1);
    }
    // No command signals this value. The timeout must fall back to the
    // committed buffer and leave the event usable.
    auto cb = fill(5);
    [cb commit];
    int beforeTimeout = timings.fallbacks;
    const int beforeSamples = timings.gpu_samples;
    const double beforeGpu = timings.gpu_ms;
    q4h_wait_committed_fast(eng.get(), cb, eng->spin_val + 1, 200);
    assert(timings.fallbacks == beforeTimeout + 1);
    assert(cb.status == MTLCommandBufferStatusCompleted);
    if (cb.GPUStartTime > 0 && cb.GPUEndTime > cb.GPUStartTime) {
        assert(timings.gpu_samples == beforeSamples + 1);
        assert(fabs(timings.gpu_ms - beforeGpu - (cb.GPUEndTime - cb.GPUStartTime) * 1000) < 1e-6);
        assert(timings.max_gpu_layer == 17 && timings.max_gpu > 0 && timings.max_gpu <= timings.gpu_ms);
    } else {
        assert(timings.gpu_samples == beforeSamples && timings.gpu_ms == beforeGpu);
    }
    check(5);
    q4h_commit_and_wait_fast(eng.get(), fill(6), -2);
    check(6);
    assert(eng->spin_val == 3);
    q4h_commit_and_wait_fast(eng.get(), fill(7));
    check(7);
    assert(eng->spin_ev.signaledValue == 4);
    assert(eng->delayed_polls.load() == uint64_t(delayed));
    q4h_wait_committed_fast(eng.get(), cb, 4, 200);
    assert(eng->delayed_polls.load() == uint64_t(delayed));
    assert(timings.submissions == 6 && timings.waits == 8);
    assert(timings.max_submit_layer == 17 && timings.max_wait_layer == 17);
    assert(timings.wait >= timings.max_wait && timings.wait >= timings.fallback);
    assert(timings.timed_waits == timings.gpu_samples);
    if (timings.gpu_samples == timings.fallbacks)
        assert(fabs(timings.before_gpu + timings.inside_gpu + timings.after_gpu - timings.fallback) < 1e-6);
    assert(timings.inside_gpu <= timings.gpu_ms + 1e-6);
    assert(timings.submit >= timings.max_submit && timings.max_wait >= 1.4);
    timings.active = false;
    q4h_commit_and_wait_fast(eng.get(), fill(8));
    check(8);
    assert(timings.submissions == 6 && timings.waits == 8);
    puts("PASS shared event completion, missing event, timeout and reuse");
}

static void test_attention_warmup(id<MTLDevice> device) {
    auto s = std::make_unique<q4_m4_state>();
    s->max_ctx = 32;
    s->duo_long = s->pf_duo_two_pass = true;
    s->pf_seed_reserve = 4096;
    // Give the draft the first index to catch assumptions about allocation order.
    s->layers[40].is_qsa = true;
    s->layers[40].qsa_idx = 0;
    auto make = [&](size_t len) {
        auto buf = [device newBufferWithLength:len options:MTLResourceStorageModeShared];
        assert(buf);
        memset(buf.contents, 31, len);
        return buf;
    };
    for (int i = 1; i <= 10; ++i) {
        auto &l = s->layers[i * 4 - 1];
        l.is_qsa = true;
        l.qsa_idx = i;
        s->qsa_k[i] = make(32768);
        s->qsa_v[i] = make(32768);
    }
    auto warm = [&](int pos = 9, int n = 8, size_t avail = 4096) {
        return m4_warm_attention_pages(s.get(), pos, n, avail);
    };
    assert(warm() == 17 * 1024 * 20 && warm(0, 32) == 32 * 1024 * 20);
    assert(!warm(-1) && !warm(0, 0) && !warm(32, 1) && !warm(INT_MAX, INT_MAX));
    assert(!warm(0, 1, 4095));
    s->pf_borrowed_slru = true;
    assert(!warm());
    s->pf_borrowed_slru = false;
    s->pf_duo_two_pass = false;
    assert(!warm());
    s->pf_duo_two_pass = true;
    s->duo_long = false;
    assert(!warm());
    s->duo_long = true;
    for (int bad : {-1, 0, 1, 11}) {
        s->layers[39].qsa_idx = bad;
        assert(!warm());
    }
    s->layers[39].qsa_idx = 10;
    s->qsa_k[0] = s->qsa_v[10];
    assert(!warm());
    s->qsa_k[0] = nil;
    for (int i = 1; i <= 10; ++i) {
        for (id<MTLBuffer> b : {s->qsa_k[i], s->qsa_v[i]}) {
            auto *data = static_cast<const uint8_t *>(b.contents);
            assert(std::all_of(data, data + b.length, [](auto c) { return c == 31; }));
        }
    }
    s->qsa_v[10] = nil;
    assert(!warm());
    s->qsa_v[10] = make(16384);
    assert(!warm() && warm(0, 16) == 16 * 1024 * 20);
    puts("PASS warm attention prefix, buffer bounds and draft isolation");
}

static void test_decode_residency(id<MTLDevice> device) {
    if (@available(iOS 18.0, macOS 15.0, *)) {
        if (![device respondsToSelector:@selector(newResidencySetWithDescriptor:error:)]) return;
        auto s = std::make_unique<q4_m4_state>();
        constexpr size_t MiB = 1ULL << 20;
        for (int i = 0; i < 4; ++i) {
            auto buf = [device newBufferWithLength:MiB options:MTLResourceStorageModeShared];
            assert(buf);
            s->dense_bufs.push_back(buf);
        }
        auto ref = [](uint16_t index) {
            M4TensorRef r;
            r.valid = true;
            r.buf_idx = index;
            return r;
        };
        s->layers[0].attn_qkv_gate = s->layers[0].ssm_out = ref(0);
        s->layers[1].is_qsa = true;
        s->layers[1].attn_q = ref(1);
        s->layers[1].attn_k = ref(2);
        s->layers[1].attn_v = ref(9);  // out of bounds
        s->lm_head = s->layers[1].sh_gate = ref(3);
        m4_begin_decode_residency(device, s.get(), 0, 4096 * MiB);
        assert(!s->decode_residency);
        m4_begin_decode_residency(device, s.get(), 512, 1536 * MiB);
        assert(!s->decode_residency);
        m4_begin_decode_residency(device, s.get(), 512, 1538 * MiB);
        auto set = s->decode_residency;
        assert(set && set.allocationCount == 2);
        for (int i = 0; i < 4; ++i)
            assert(bool([set containsAllocation:s->dense_bufs[i]]) == (i < 2));
        m4_begin_decode_residency(device, s.get(), 1, 4096 * MiB);
        assert(s->decode_residency == set);
        m4_end_decode_residency(s.get());
        assert(!s->decode_residency);
        m4_begin_decode_residency(device, s.get(), 1, 4096 * MiB);
        assert(s->decode_residency.allocationCount == 1);
        m4_end_decode_residency(s.get());
        m4_end_decode_residency(s.get());
        puts("PASS bounded decode residency, shared views, head exclusion and release");
        auto engine = std::make_unique<q4h_engine>();
        auto *eng = engine.get();
        constexpr size_t page = 16384;
        eng->dev = device;
        eng->slru_bytes = 40 * 4 * page;
        assert(!posix_memalign(&eng->slru_mem, page, eng->slru_bytes));
        for (int il = 0; il < 40; ++il) {
            auto &lru = eng->layer_lru[il];
            lru.init(4);
            lru.n_filled = s->pf_seeded_slots[il] = 3;
            eng->layers[il].slot_bytes = page;
            eng->layers[il].slab_byte_off = 4 * il * page;
        }
        s->pf_duo_two_pass = true;
        s->pf_seeded_bytes = 40 * 3 * page;
        auto request = [&](int n, int cap=512) {
            m4_begin_decode_residency(device, s.get(), cap, 4096 * MiB, eng, n);
        };
        s->decode_window_slots = 2;
        request(2);
        assert(!s->decode_residency);
        s->decode_window_slots = 1;
        s->pf_borrowed_slru = true;
        request(2);
        assert(!s->decode_residency);
        s->pf_borrowed_slru = false;
        request(4);
        request(2, 1);
        assert(!s->decode_residency);
        s->pf_seeded_slots[39] = 2;
        request(2);
        assert(!s->decode_residency);
        s->pf_seeded_slots[39] = 3;
        for (bool reverse : {false, true}) {
            s->rank_seed_evictions = reverse;
            request(2);
            assert(s->hot_slots == 2 && s->decode_residency.allocationCount == 80);
            for (int il = 0; il < 40; ++il) {
                for (int w = 0; w < 4; ++w) {
                    auto view = m4_expert_window(eng, s.get(), il, w);
                    assert(view && bool([s->decode_residency containsAllocation:view]) ==
                           (reverse ? w == 1 || w == 2 : w < 2));
                }
            }
            m4_end_decode_residency(s.get());
            assert(!s->decode_residency && !s->hot_slots);
        }
        for (int n : {0, 41}) {
            m4_begin_decode_residency(device, s.get(), 512, 4096 * MiB, eng, 2, n);
            assert(!s->decode_residency);
        }
        m4_begin_decode_residency(device, s.get(), 512, 4096 * MiB, eng, 2, 12);
        assert(s->hot_layers == 12 && s->decode_residency.allocationCount == 24);
        assert([s->decode_residency containsAllocation:s->decode_windows[11][2]]);
        assert(![s->decode_residency containsAllocation:s->decode_windows[12][2]]);
        m4_end_decode_residency(s.get());
        assert(!s->hot_layers);
        for (auto &views : s->decode_windows) views.clear();
        free(eng->slru_mem);
        eng->slru_mem = nullptr;
        puts("PASS bounded expert residency, both insertion orders, all layers, guards and release");
    }
}

static void test_passage_seed() {
    auto engine = std::make_unique<q4h_engine>();
    auto state = std::make_unique<q4_m4_state>();
    auto *s = state.get();
    auto *eng = engine.get();
    eng->m4_state = s;
    s->duo_long = s->pf_duo_two_pass = true;
    s->pf_seed_limit = 96;
    s->pf_n_bufs = 2;
    s->pf_remaining = 256;
    std::vector<int32_t> toks(256, 2);
    setenv("Q4H_PREFILL_PASSAGE", "1", 1);
    auto plan = [&] { q4h_m4_hybrid_plan_passage(eng, toks.data(), int(toks.size())); };
    plan();
    assert(!s->pf_passage);
    // Two equally strong spans. Prefer the most recent one even when
    // the older one has many more repetitions of one query term.
    for (int i = 0; i < 4; ++i) toks[240+i] = toks[30+i] = toks[118+i] = 70 + i;
    for (int i = 0; i < 5; ++i) toks[34+i] = 70;
    s->pf_borrowed_slru = true;
    plan();
    assert(!s->pf_passage);
    s->pf_borrowed_slru = false;
    unsetenv("Q4H_PREFILL_PASSAGE");
    plan();
    assert(!s->pf_passage);
    s->retrieval_drafts = true;
    plan();
    assert(s->pf_passage && s->pf_passage->rerank_only);
    s->pf_passage.reset();
    setenv("Q4H_PREFILL_PASSAGE", "0", 1);
    plan();
    assert(!s->pf_passage);
    setenv("Q4H_PREFILL_PASSAGE", "1", 1);
    s->retrieval_drafts = false;
    plan();
    assert(s->pf_passage && !s->pf_passage->rerank_only);
    auto *p = s->pf_passage.get();
    assert(p->matches == 4 && p->start == 96);
    int32_t rows[64 * Q4_TOP_K];
    for (int i = 0; i < 64 * Q4_TOP_K; ++i) rows[i] = 100 + i % Q4_TOP_K;
    // The matched region spans adjacent tiles and two passes.
    p->record(1, 64, rows, 48);
    assert(p->captured[1] == 16 && p->counts[1][100] == 16);
    p->record(1, 64, rows, 48);
    p->record(1, 112, rows, 16);
    p->step_start = 128;
    p->record(1, 0, rows, 64);
    assert(p->captured[1] == 48 && p->counts[1][100] == 48 && !p->counts[1][108]);
    p->record(12, 0, rows, 64);
    p->step_start = 0;
    rows[1] = Q4_N_EXP;
    p->record(2, 96, rows, 48);
    assert(p->captured[2] < 0);
    auto &L = eng->layers[1];
    auto &lru = eng->layer_lru[1];
    L.gate_exp_bytes = L.up_exp_bytes = L.down_exp_bytes = 1;
    L.slot_off_gate = 0; L.slot_off_up = 1; L.slot_off_down = 2;
    L.slot_bytes = 3;
    uint8_t src[3 * Q4_N_EXP], slots[16*3+1] = {};
    auto &ps = s->pf_slots[1];
    ps.mem = src;
    ps.off_gate = 0; ps.off_up = Q4_N_EXP; ps.off_down = 2*Q4_N_EXP;
    ps.il = 1;
    ps.ok = true;
    for (int i = 0; i < 3*Q4_N_EXP; ++i) src[i] = uint8_t(i);
    eng->slru_mem = slots;
    s->pf_borrow_start = 48;
    s->pf_remaining = 0;
    for (int i = 0; i < 8 * Q4_TOP_K; ++i) rows[i] = 10 + i % Q4_TOP_K;
    auto seed = [&] {
        lru.init(16);
        m4_seed_decode_cache(eng, s, 1, rows, 8);
    };
    p->rerank_only = true;
    seed();
    assert(lru.n_filled == 8 && lru.slot_of[100] == 0 && slots[0] == 100 && !p->extra_slots);
    p->rerank_only = false;
    seed();
    assert(lru.n_filled == 16 && p->extra_slots == 8 && !slots[48]);
    p->captured[1] = 47;
    seed();
    assert(lru.n_filled == 8 && lru.slot_of[10] == 0 && lru.slot_of[100] == -1);
    // The first two rows are outside the window. Tied ranks 9 to 16
    // must follow the GPU's ascending expert-ID tie break.
    auto &router = s->pf_router_seed;
    assert(!M4RouterSeed::parse_limit(nullptr));
    for (int i = 1; i <= 16; ++i)
        assert(M4RouterSeed::parse_limit(std::to_string(i).c_str()) == i);
    for (const char *bad : {"", "0", " 4", "+1", "-1", "04", "17", "16x", "1.0", "100"})
        assert(!M4RouterSeed::parse_limit(bad));
    router.extra_limit = 4;
    s->pf_seed_window = 6;
    float scores[8 * Q4_N_EXP] = {};
    scores[0] = NAN;
    for (int t = 2; t < 8; ++t)
        for (int k = 0; k < Q4_TOP_K; ++k)
            scores[t * Q4_N_EXP + 10 + k] = 9.f - k;
    auto capture = [&] { return router.capture(1, 8, 6, scores, rows); };
    assert(!router.capture(40, 8, 6, scores, rows));
    assert(!router.capture(1, 8, 9, scores, rows));
    assert(capture());
    for (int e = 0; e < Q4_N_EXP; ++e) assert(router.near_count[e] == (e < 8 ? 6 : 0));
    seed();
    assert(lru.n_filled == 12 && router.layers == 1 && router.extra_slots == 4);
    assert(lru.slot_of[10] == 0 && lru.slot_of[0] == 8 && lru.slot_of[3] == 11 && lru.slot_of[4] == -1);
    seed();
    assert(lru.n_filled == 8 && router.layers == 1); // No stale histogram.
    assert(capture());
    scores[7 * Q4_N_EXP] = NAN;
    assert(!capture());
    seed();
    assert(lru.n_filled == 8);
    scores[7 * Q4_N_EXP] = 50;
    assert(!capture()); // Stale logits must not affect a different set of routing decisions.
    scores[7 * Q4_N_EXP] = 0;
    assert(capture());
    p->captured[1] = M4PassageSeed::span;
    p->rerank_only = true;
    seed();
    assert(lru.n_filled == 12 && lru.slot_of[100] >= 0);
    assert(capture());
    s->pf_borrow_start = 29;
    seed();
    assert(lru.n_filled == 9 && router.extra_slots == 9 && !slots[48]);
    // Two disjoint groups at ranks 9..16 supply all 16 extra candidates.
    // Verify the plane copies and the exact end of the allowed range.
    router = {};
    router.extra_limit = 16;
    p->captured[1] = 0;
    uint8_t larger[24*3+1] = {};
    larger[72] = 0xad;
    eng->slru_mem = larger;
    s->pf_borrow_start = 72;
    for (int t = 2; t < 8; ++t)
        for (int k = 0; k < Q4_TOP_K; ++k)
            scores[t * Q4_N_EXP + 32 + (t % 2)*8 + k] = 1;
    for (int limit : {24, 20}) {
        lru.init(24);
        s->pf_seed_limit = limit;
        assert(capture());
        m4_seed_decode_cache(eng, s, 1, rows, 8);
        assert(lru.n_filled == limit && larger[72] == 0xad);
        for (int i = 0; i < limit; ++i) {
            int expert = i < 8 ? 10 + i : 32 + i - 8;
            assert(lru.slot_of[expert] == i);
            for (int j = 0; j < 3; ++j) assert(larger[3*i+j] == expert);
        }
    }
    assert(router.layers == 2 && router.extra_slots == 28);
    assert(router.initial_limit(138, 128) == 128);
    router.fill_percent = 80;
    assert(router.initial_limit(138, 128) == 110 && router.initial_limit(74, 128) == 59);
    assert(router.initial_limit(138, 96) == 96);
    assert(router.initial_limit(74, 0) == 0);
    lru.init(24);
    memset(larger, 0xad, sizeof(larger));
    assert(capture());
    m4_seed_decode_cache(eng, s, 1, rows, 8);
    assert(lru.n_filled == 19 && router.layers == 3 && router.extra_slots == 39);
    for (int j = 19*3; j < sizeof(larger); ++j) assert(larger[j] == 0xad);
    assert(M4RouterSeed::parse_limit("100", 100) == 100 && !M4RouterSeed::parse_limit("101", 100));
    puts("PASS proportional seed limits, layer capacities, rounding and copy bounds");
    puts("PASS router cutoff, ties, stale logits, nonfinite input, passage composition and cap");
    eng->m4_state = nullptr;
    unsetenv("Q4H_PREFILL_PASSAGE");
    puts("PASS passage selection, split tiles, bounded fills, rerank and incomplete coverage");
}

static void test_deferred_seeds() {
    auto eng = std::make_unique<q4h_engine>();
    auto s = std::make_unique<q4_m4_state>();
    uint8_t src[2][3 * Q4_N_EXP], cache[97] = {};
    cache[96] = 0xad;
    eng->slru_mem = cache;
    s->pf_borrow_start = 96;
    s->pf_n_bufs = 2;
    s->pf_seed_window = 4;
    s->pf_seed_limit = 16;
    s->pf_duo_two_pass = s->pf_warm_decode = s->rank_seed_evictions = true;
    auto plan = [&](int i) {
        s->pf_seed_reserve = m4_avail_memory_bytes();
        s->scratch_cap_T = 8960;
        auto &L = eng->layers[38 + i];
        eng->layer_lru[38 + i].init(16);
        L.slab_byte_off = i * 48;
        L.slot_bytes = 3;
        L.gate_exp_bytes = L.up_exp_bytes = L.down_exp_bytes = 1;
        L.slot_off_up = 1; L.slot_off_down = 2;
        auto &slot = s->pf_slots[i];
        slot.il = 38 + i; slot.ok = true;
        slot.mem = src[i]; slot.off_up = Q4_N_EXP; slot.off_down = 2 * Q4_N_EXP;
        for (int j = 0; j < 3 * Q4_N_EXP; ++j) src[i][j] = uint8_t(j + 32 * i);
        int32_t ids[4 * Q4_TOP_K];
        for (int j = 0; j < 4 * Q4_TOP_K; ++j) ids[j] = j % 8;
        auto &r = s->pf_router_seed;
        r.layer = 38 + i; r.rows = 4; r.extra_limit = 16;
        for (int k = 8; k < 16; ++k) r.near_count[k] = 4;
        m4_seed_decode_cache(eng.get(), s.get(), 38 + i, ids, 4);
        assert(!eng->layer_lru[38 + i].n_filled);
    };
    auto finish = [&](int room) {
        s->scratch_cap_T = M4_MAX_T;
        s->pf_seed_reserve = m4_avail_memory_bytes() - room;
        m4_finish_tail_seed(eng.get(), s.get());
    };
    plan(0); plan(1);
    assert(s->pf_tail_seed[0].count == 16 && s->pf_tail_seed[1].count == 16);
    assert(!s->pf_router_seed.layers && !s->pf_seeded_bytes);
    finish(96);
    finish(96); // No second admission.
    assert(s->pf_router_seed.layers == 2 && s->pf_router_seed.extra_slots == 16);
    assert(s->pf_seeded_bytes == 96 && cache[96] == 0xad);
    for (int i = 0; i < 2; ++i) {
        auto &lru = eng->layer_lru[38 + i];
        assert(lru.n_filled == 16 && lru.clock == 4);
        for (int j = 0; j < 48; ++j) assert(cache[48*i+j] == 32*i+15-j/3);
    }
    plan(0); finish(31);
    assert(eng->layer_lru[38].n_filled == 10 && eng->layer_lru[38].key_of[0] == 9);
    assert(s->pf_router_seed.extra_slots == 18);
    plan(0); plan(1);
    s->pf_slots[1].il = 37;
    s->pf_slots[0].ok = false;
    finish(96);
    assert(!eng->layer_lru[38].n_filled && !eng->layer_lru[39].n_filled);
    plan(0); finish(0);
    assert(!eng->layer_lru[38].n_filled);
    plan(0); m4_pf_release(s.get());
    assert(!s->pf_tail_seed[0].count && !s->pf_n_bufs);
    puts("PASS deferred seeds, ranked copies, partial budget, stale buffers and cancellation");
}

static void test_seeded_experts() {
    auto eng = std::make_unique<q4h_engine>();
    auto s = std::make_unique<q4_m4_state>();
    auto &L = eng->layers[1];
    auto &lru = eng->layer_lru[1];
    lru.init(6);
    L.gate_exp_bytes = L.up_exp_bytes = L.down_exp_bytes = 1;
    L.slot_off_gate = 2;
    L.slot_off_up = 0;
    L.slot_off_down = 1;
    L.slot_bytes = 3;
    L.slab_byte_off = 1;
    uint8_t src[3 * Q4_N_EXP], slots[20] = {};
    for (int i = 0; i < Q4_N_EXP; ++i) {
        src[i] = i;
        src[i + Q4_N_EXP] = i + 1;
        src[i + 2 * Q4_N_EXP] = i + 2;
    }
    eng->slru_mem = slots;
    auto &ps = s->pf_slots[1];
    ps.mem = src;
    ps.off_gate = Q4_N_EXP;
    ps.off_up = 2 * Q4_N_EXP;
    ps.off_down = 0;
    ps.il = 1;
    ps.ok = true;
    s->pf_n_bufs = 2;
    s->pf_seed_limit = 6;
    s->pf_borrow_start = 12; // Three complete slots, plus two bytes.
    int32_t ids[41 * Q4_TOP_K];
    for (int t = 0; t < 41; ++t)
        for (int k = 0; k < Q4_TOP_K; ++k)
            ids[t * Q4_TOP_K + k] = (t ? 10 : 1) + k;
    ids[Q4_TOP_K] = 1;
    auto seed = [&](int T) { m4_seed_decode_cache(eng.get(), s.get(), 1, ids, T); };
    s->pf_remaining = 1;
    seed(41);
    s->pf_remaining = 0;
    s->pf_seed_reserve = m4_avail_memory_bytes();
    seed(41);
    assert(!lru.n_filled);
    s->pf_seed_reserve -= 8;
    ids[40 * Q4_TOP_K] = -1;
    seed(41);
    assert(!lru.n_filled);
    ids[40 * Q4_TOP_K] = 10;
    seed(41);
    assert(lru.n_filled == 2 && lru.key_of[0] == 11 && lru.key_of[1] == 12);
    assert(slots[0] == 0 && slots[1] == 13 && slots[2] == 11 && slots[3] == 12);
    s->pf_seed_reserve = 2048ULL << 20;
    seed(1);
    assert(lru.n_filled == 2 && s->pf_seeded_bytes == 6);
    lru.init(6);
    seed(1);
    assert(lru.n_filled == 3 && lru.key_of[0] == 1 && lru.key_of[2] == 3);
    for (int i = 10; i < sizeof(slots); ++i) assert(!slots[i]);
    // A full three-slot cache must evict the least frequent unpinned
    // seed, independently of the numerical order of the expert IDs.
    lru.init(3);
    s->rank_seed_evictions = true;
    int32_t ranked[3 * Q4_TOP_K] = {42, 15, 99, 1, 2, 3, 4, 5,
                                   42, 15, 99, 6, 7, 8, 9, 10,
                                   42, 15, 21, 22, 23, 24, 25, 26};
    m4_seed_decode_cache(eng.get(), s.get(), 1, ranked, 3);
    assert(lru.n_filled == 3 && lru.key_of[0] == 99);
    assert(slots[2] == 99 && slots[5] == 42 && slots[8] == 15);
    assert(s->pf_seeded_slots[1] == 3);
    eng->slru_bytes = sizeof(slots);
    auto range = [&](int n) { return m4_warm_seed_range(eng.get(), s.get(), 1, n); };
    assert(range(2) == std::make_pair(size_t(4), size_t(6)));
    assert(range(10) == std::make_pair(size_t(1), size_t(9)));
    s->rank_seed_evictions = false;
    assert(range(2) == std::make_pair(size_t(1), size_t(6)));
    s->rank_seed_evictions = true;
    assert(!m4_warm_seed_pages(eng.get(), s.get(), 2));
    s->pf_duo_two_pass = true;
    assert(m4_warm_seed_pages(eng.get(), s.get(), 2) == 6);
    assert(slots[2] == 99 && slots[5] == 42 && slots[8] == 15);
    s->pf_borrowed_slru = true;
    assert(!range(1).second);
    s->pf_borrowed_slru = false;
    eng->slru_bytes = 9;
    assert(!range(1).second);
    eng->slru_bytes = sizeof(slots);
    s->pf_seeded_slots[1] = 2;
    assert(!range(1).second);
    assert(!m4_warm_seed_range(eng.get(), s.get(), 40, 3).second);
    puts("PASS hot seed ranges, insertion order, page warmup and borrowed boundary");
    bool hit = true;
    int32_t next[Q4_TOP_K] = {42, 53, 54, 55, 56, 57, 58, 59};
    lru.begin_batch(1, next);
    assert(lru.acquire(53, 4, hit) == 0 && !hit && lru.slot_of[99] == -1);
    assert(lru.slot_of[42] == 1 && lru.slot_of[15] == 2);
    puts("PASS recent expert ranking, eviction, short tile, invalid IDs, warm cache, reserve and borrowed boundary");
}

static void test_draft_budget(id<MTLDevice> device) {
    auto eng = std::make_unique<q4h_engine>();
    auto s = std::make_unique<q4_m4_state>();
    constexpr size_t mib = 1 << 20;
    eng->slru_bytes = 4096 * mib;
    s->pf_seeded_bytes = 3131 * mib;
    s->pf_seed_reserve = 1280 * mib;
    s->duo_long = s->pf_duo_two_pass = s->pf_warm_decode = true;
    auto fits = [&](size_t avail) { return m4_draft_budget(eng.get(), s.get(), avail * mib); };
    assert(!fits(3071) && fits(3072));
    s->pf_saved_h = [device newBufferWithLength:16384 options:MTLResourceStorageModeShared];
    assert(fits(2253) && !fits(2164) && fits(2165));
    s->pf_borrowed_slru = true;
    assert(!fits(2253));
    s->pf_borrowed_slru = false;
    s->pf_n_bufs = 1;
    assert(!fits(2253));
    s->pf_n_bufs = 0;
    s->pf_seeded_bytes = eng->slru_bytes;
    assert(!fits(1711) && fits(1712) && !fits(0));
    s->pf_seeded_bytes++;
    assert(!fits(2253));
    puts("PASS late draft budget, prefill reserve and full trunk cache headroom");
}

static void test_draft_logits(q4h_engine *eng, q4_m4_state *s) {
    auto dev = eng->dev;
    auto options = [MTLCompileOptions new];
    options.languageVersion = (MTLLanguageVersion)(4 << 16);
    options.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1};
    NSError *error = nil;
    auto lib = [dev newLibraryWithSource:@(kQ4DenseMetalSource) options:options error:&error];
    if (!lib) NSLog(@"%@", error);
    assert(lib);
    auto make = [&](NSString *name) {
        auto fn = [lib newFunctionWithName:name];
        return [dev newComputePipelineStateWithFunction:fn error:nil];
    };
    s->pso_mv_t1[Q4_TYPE_Q5_K] = make(@"dense_mv_q5_K_t1");
    s->pso_mv_q40_soa_t1 = make(@"dense_mv_q4_0_soa_t1");
    auto buf = [&](size_t bytes) {
        auto b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        assert(b && b.contents);
        return b;
    };
    // Only touch the five rows used in the test. The view has a nonzero
    // offset and the output shares storage with a synthetic Q4 prefix.
    constexpr size_t off = 256, prefix = 32768;
    const size_t stride = q4_row_size(Q4_TYPE_Q5_K, Q4_D);
    assert(stride == 1408);
    auto full = buf(off + M4_FULL_VOCAB * stride);
    s->lm_head = {off, Q4_TYPE_Q5_K, Q4_D, M4_FULL_VOCAB, 0, true};
    s->dense_bufs.push_back(full);
    s->buf_draft_q40 = buf(prefix * 1152);
    s->draft_q40_vocab = prefix;
    s->duo_long = true;
    auto prepare = [&](const char *setting, size_t mib) {
        m4_prepare_draft_vocab(eng, s, setting, mib << 20);
        return bool(s->draft_vocab.weights);
    };
    assert(!prepare("32768", 1536));
    s->pf_duo_two_pass = true;
    assert(!prepare("32768", 1535) && !prepare("32768x", 1600) && !prepare("73728", 1600));
    ++s->lm_head.off;
    assert(!prepare("32768", 1536));
    --s->lm_head.off;
    const int ids[] = {32771, 99999, 32768, 32769, 32770};
    for (int i = 0; i < 5; ++i) {
        auto *row = static_cast<uint8_t *>(full.contents) + off + ids[i] * stride;
        memset(row, 1, stride);
        for (int k = 0; k < Q4_D / 256; ++k) {
            auto *block = reinterpret_cast<__fp16 *>(row + 176 * k);
            block[0] = __fp16(i + 1);
            block[1] = 0;
        }
    }
    assert(prepare("32768", 1536));
    const auto &v = s->draft_vocab;
    assert(v.weights.length == stride * 5 && v.rows() == prefix + 5);
    auto x = buf(Q4_D * sizeof(float)), y = buf((v.rows() + 1) * sizeof(float)), ref = buf(5 * sizeof(float));
    std::fill_n(static_cast<float *>(x.contents), Q4_D, 1.f);
    auto *logits = static_cast<float *>(y.contents);
    std::fill_n(logits, v.rows() + 1, -123.f);
    auto queue = [dev newCommandQueue];
    auto cb = [queue commandBuffer];
    auto enc = [cb computeCommandEncoder];
    m4_encode_raw_mm(enc, s, dev, Q4_TYPE_Q5_K, v.weights, 0, Q4_D, 5, x, 0, y, prefix * sizeof(float), 1);
    for (int i = 0; i < 5; ++i)
        m4_encode_raw_mm(enc, s, dev, Q4_TYPE_Q5_K, full, off + ids[i] * stride,
                         Q4_D, 1, x, 0, ref, i * sizeof(float), 1);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(!cb.error && !memcmp(logits + prefix, ref.contents, 5 * sizeof(float)));
    assert(logits[prefix - 1] == -123.f && logits[v.rows()] == -123.f);
    assert(logits[prefix] > 0 && logits[prefix + 4] > logits[prefix]);
    puts("PASS draft Q5_K rows match original Metal logits, odd count, guards and memory fallback");

    // The spaced form is in the cached prefix and the unspaced form
    // must be gathered from the original Q5_K head.
    auto &tok = eng->tok;
    tok.init_tables();
    tok.id_to_token.resize(tok.id_to_bytes.size());
    tok.id_to_token[1] = tok.byte_to_u8[' '] + "abc";
    tok.id_to_bytes[1] = " abc";
    tok.id_to_token[ids[0]] = "abc";
    tok.tok_to_id["abc"] = ids[0];
    eng->token_history = {ids[1], 1, 1};
    const auto *old = getenv("Q4H_DRAFT_FORMS");
    const std::string saved = old ? old : "";
    const bool was_set = old != nullptr;
    setenv("Q4H_DRAFT_FORMS", "1", 1);
    assert(prepare("16384", 1536));
    if (was_set) setenv("Q4H_DRAFT_FORMS", saved.c_str(), 1);
    else unsetenv("Q4H_DRAFT_FORMS");
    auto &compact = s->draft_vocab;
    assert(compact.spacing_forms && compact.variants == 1 && compact.prompt == 2);
    assert(compact.ids[0] == ids[1] && compact.ids[1] == ids[0]);
    assert(compact.resolve(16385) == ids[0]);
    assert(!memcmp(static_cast<const uint8_t *>(compact.weights.contents) + stride,
                   static_cast<const uint8_t *>(full.contents) + off + ids[0]*stride, stride));
    std::fill_n(logits, compact.rows()+1, -123.f);
    cb = [queue commandBuffer];
    enc = [cb computeCommandEncoder];
    m4_encode_raw_mm(enc, s, dev, Q4_TYPE_Q5_K, compact.weights, 0, Q4_D, uint32_t(compact.ids.size()),
                     x, 0, y, 16384 * sizeof(float), 1);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(!cb.error && logits[16385] == static_cast<const float *>(ref.contents)[0]);
    assert(logits[16383] == -123.f && logits[compact.rows()] == -123.f);
    puts("PASS alternate draft row matches full Q5_K projection and original token ID");
}

static void test_split_verification() {
    auto engine = std::make_unique<q4h_engine>();
    auto state = std::make_unique<q4_m4_state>();
    auto *eng = engine.get();
    eng->m4_state = state.get();
    state->has_nax = true;
    state->ane_layer_mask = 1;
    for (int i = 0; i < 40; ++i) eng->layer_lru[i].init(64);
    assert(q4h_m4_hybrid_split_verify(eng, 7));
    assert(q4h_m4_hybrid_split_verify(eng, 8));
    assert(!q4h_m4_hybrid_split_verify(eng, 9));
    assert(!q4h_m4_hybrid_split_verify(eng, 6));
    assert(q4h_slot_floor(12, 960, 10) == 96 && q4h_slot_floor(12, 959, 10) == 32);
    assert(q4h_slot_floor(0, 960, 10) == 32 && q4h_slot_floor(13, 1200, 10) == 32);
    for (int i = 0; i < 40; ++i) eng->layer_lru[i].init(96);
    assert(q4h_m4_hybrid_split_verify(eng, 12));
    assert(!q4h_m4_hybrid_split_verify(eng, 13));
    auto &lru = eng->layer_lru[0];
    int32_t ids[96];
    bool hit = false;
    for (int i = 0; i < 96; ++i) {
        lru.acquire(i, 1, hit);
        ids[i] = 2*i;
    }
    lru.begin_batch(12, ids);
    for (int e : ids) lru.acquire(e, 4, hit);
    lru.end_batch(12, true);
    assert(lru.clock == 12);
    for (int e : ids) assert(lru.slot_of[e] >= 0 && lru.key_of[lru.slot_of[e]] == e);
    eng->layer_lru[39].init(95);
    assert(!q4h_m4_hybrid_split_verify(eng, 12));
    assert(q4h_m4_hybrid_split_verify(eng, 11));
    eng->layer_lru[39].init(63);
    assert(!q4h_m4_hybrid_split_verify(eng, 8));
    assert(q4h_m4_hybrid_split_verify(eng, 7));
    state->ane_layer_mask = 7;
    assert(!q4h_m4_hybrid_split_verify(eng, 7));
    state->ane_layer_mask = 1;
    state->has_nax = false;
    assert(!q4h_m4_hybrid_split_verify(eng, 7));
    eng->token_history = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    int32_t query[] = {1,2,3}, out[12] = {};
    assert(q4h_lookup_continuation(eng, query, 3, 3, out, 11, false));
    for (int i = 0; i < 11; ++i) assert(out[i] == i+4);
    assert(!q4h_lookup_continuation(eng, query, 3, 3, out, 12, false));
    assert(out[11] == 0);
    puts("PASS split ANE mask, 96 pinned slots, NAX and eleven-token lookup bounds");
}

static void test_draft_forms() {
    q4_bpe_tokenizer tok;
    tok.init_tables();
    constexpr int limit = 16384;
    tok.id_to_bytes.resize(limit + 5000);
    tok.id_to_token.resize(tok.id_to_bytes.size());
    tok.token_type.assign(tok.id_to_bytes.size(), 1);
    auto add = [&](int id, std::string raw) {
        tok.id_to_bytes[id] = raw;
        auto &encoded = tok.id_to_token[id];
        for (unsigned char c : raw) encoded += tok.byte_to_u8[c];
        tok.tok_to_id[encoded] = id;
    };
    add(1, " Alpha"); add(limit, "Alpha");
    add(2, "beta"); add(limit + 1, " beta");
    add(3, " Maple"); add(limit + 2, "Maple");
    add(4, "palm"); add(limit + 3, " palm");
    tok.token_type[limit + 3] = 3;
    add(5, " 東京"); add(limit + 4, "東京");
    add(6, "Moss"); add(limit + 5, " Moss");
    tok.token_type[6] = 3;
    add(7, " fig"); add(limit + 6, "fig");
    tok.eos_id = limit + 6;
    for (int i = limit + 7; i < limit + 5000; ++i) tok.id_to_bytes[i] = "!?";
    std::vector<int32_t> history = {-1, 30000, 1, 2, 3, 4, 1, 5, 6, 7, limit + 2};
    M4DraftVocabulary ordinary, expanded;
    ordinary.select(tok, history, limit);
    expanded.select(tok, history, limit, true);
    assert(!ordinary.spacing_forms && ordinary.prompt == 1 && ordinary.ids.size() == 2049);
    assert(expanded.spacing_forms && expanded.variants == 3 && expanded.prompt == 4);
    assert(expanded.ids.size() == 4096);
    assert((std::vector<int32_t>(expanded.ids.begin(), expanded.ids.begin()+4) ==
            std::vector<int32_t>{limit+2,limit+4,limit,limit+1}));
    assert(expanded.ids.back() == limit + 7 + 4091);
    puts("PASS compact draft spacing variants, exact priority, specials and punctuation budget");
}

static void test_draft_vocab(id<MTLDevice> dev) {
    auto engine = std::make_unique<q4h_engine>();
    auto state = std::make_unique<q4_m4_state>();
    auto *eng = engine.get();
    auto *s = state.get();
    eng->dev = dev;
    eng->m4_state = s;
    auto &tok = eng->tok;
    constexpr int prefix = 32768, n = 100000;
    tok.id_to_bytes.resize(n);
    tok.token_type.assign(n, 1);
    tok.id_to_bytes[prefix - 1] = "!";
    tok.id_to_bytes[prefix] = "?!";
    tok.id_to_bytes[prefix + 1] = "\n";
    tok.id_to_bytes[prefix + 2] = "...\n";
    tok.id_to_bytes[prefix + 3] = "abc";
    tok.id_to_bytes[prefix + 4] = "+++++";
    tok.id_to_bytes[prefix + 5] = "1";
    tok.id_to_bytes[prefix + 6] = "[]";
    tok.token_type[prefix + 6] = 3;
    tok.id_to_bytes[tok.eos_id = prefix + 7] = "!!";
    tok.id_to_bytes[n - 1] = "東京";
    eng->token_history = {n - 1, prefix, -1, prefix + 6, prefix + 7, n, n - 1, prefix - 1, prefix + 3};
    M4DraftVocabulary v;
    v.select(tok, eng->token_history, prefix);
    assert(v.prompt == 3 && v.rows() == prefix + 5);
    assert(v.ids == std::vector<int32_t>({prefix + 3, n - 1, prefix, prefix + 1, prefix + 2}));
    v.weights = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    assert(v.resolve(12) == 12 && v.resolve(prefix + 1) == n - 1);
    assert(v.resolve(prefix) == prefix + 3);
    v.commit(3);
    assert(v.resolve(prefix + 4) == prefix + 2);
    v.commit(1);
    assert(v.calls == 4 && v.wins == 3 && v.accepted == 1 && !v.pending);
    {
        auto verbs = v;
        tok.id_to_bytes[10] = " did";
        tok.id_to_bytes[11] = " it";
        tok.id_to_bytes[12] = " work";
        tok.id_to_bytes[13] = "?";
        tok.id_to_bytes[14] = " works";
        tok.id_to_bytes[15] = " worked";
        tok.id_to_bytes[16] = " does";
        tok.id_to_bytes[17] = " would";
        std::vector<int32_t> query = {10,11,12,13};
        verbs.prepare_recent(tok, query);
        std::vector<float> scores(verbs.rows(), -100.f);
        scores[14] = 10;
        scores[15] = 9.875f;
        float gap;
        auto draft = [&](uint32_t best) {
            gap = .125f;
            return verbs.propose_verb(tok, query, best, scores.data(), &gap);
        };
        assert(draft(14) == 14);
        verbs.verb_hint = true;
        assert(draft(14) == 15 && gap == .375f);
        verbs.commit(2);
        assert(verbs.verb_kept == 1 && verbs.verb_changed == 1);
        // Ignore a later copied question and any uncommitted draft suffix.
        query.insert(query.end(), {16,11,12,13});
        assert(draft(14) == 15);
        verbs.commit(1);
        assert(verbs.verb_kept == 1 && verbs.verb_changed == 2);
        query[0] = 17;
        assert(draft(14) == 14);
        query[0] = 16;
        assert(draft(14) == 14);
        std::swap(scores[14], scores[15]);
        assert(draft(15) == 14);
        scores[17] = 9.9f;
        assert(draft(15) == 15);
        scores[17] = -100;
        scores[14] = 9.5f;
        assert(draft(15) == 15);
        scores[14] = 9.875f;
        query[3] = -1;
        assert(draft(15) == 15);
        puts("PASS English verb ties, question scope, disabled path and rejection accounting");
    }
    {
        auto recent = v;
        tok.id_to_bytes[4] = " text";
        tok.id_to_bytes[5] = " term";
        tok.id_to_bytes[6] = "77";
        tok.id_to_bytes[prefix + 6] = "special";
        tok.id_to_bytes[prefix + 7] = "end";
        auto history = eng->token_history;
        history.insert(history.end(), {6, 5, 5});
        recent.prepare_recent(tok, history);
        assert(recent.recent_rows == std::vector<uint32_t>({prefix + 1, prefix, 5}));
        std::vector<float> logits(recent.rows(), -100.f);
        float confidence = 7;
        auto draft = [&](uint32_t row) {
            return recent.resolve(recent.propose_recent(tok, row, logits.data(), &confidence));
        };
        logits[4] = 10;
        logits[prefix + 1] = 8;
        logits[5] = 7.75f;
        const auto original = logits;
        assert(draft(4) == n - 1 && confidence == .25f && original == logits);
        logits[prefix + 1] = 6;
        assert(draft(4) == 5 && confidence == .75f);
        recent.commit(2);
        assert(recent.retained == 1 && recent.replacements == 2 && !recent.recent_pending);
        logits[5] = 7;
        confidence = 3;
        assert(draft(4) == 4 && confidence == 3); // tie keeps the original
        logits[prefix - 1] = logits[6] = 8;
        assert(draft(6) == 6 && draft(prefix - 1) == prefix - 1);
        assert(draft(5) == 5 && recent.replacements == 2);
        recent.commit(5);
        assert(recent.retained == 1);
        const auto prior = recent.recent_rows;
        tok.id_to_bytes[7] = " ";
        tok.id_to_bytes[8] = " **";
        history.insert(history.end(), {6, 6, 7, 7, 8, prefix + 2, prefix + 2, prefix, prefix, 8});
        recent.refresh_formatting(tok, history);
        assert(recent.recent_rows.size() == prior.size() + 2);
        assert(recent.recent_rows[prior.size()] == prefix + 2 && recent.recent_rows.back() == 8);
        logits[8] = 9.5f;
        assert(draft(4) == 8 && confidence == 2.5f);
        recent.commit(1);
        history.resize(recent.prompt_length);
        recent.refresh_formatting(tok, history);
        assert(recent.recent_rows == prior && recent.retained == 1);
        history.insert(history.end(), 64, 4);
        recent.prepare_recent(tok, history);
        assert(recent.recent_rows == std::vector<uint32_t>({4}));
        recent.prepare_recent(tok, {});
        assert(recent.recent_rows.empty());
        puts("PASS recent prompt draft IDs, margins, lexical filters, window and rollback");
    }
    for (uint32_t limit : {16384u, 32768u, 73728u}) {
        v.prefix = limit;
        std::vector<float> logits(v.rows() + 1, -1.f);
        float maxima[256] = {};
        uint32_t winner = v.rows() - 1, same = limit % 65536;
        maxima[same >> 8] = logits[winner] = 10.f;
        logits[same] = 9.f;
        logits[v.rows()] = 100.f;
        assert(v.margin(winner, logits.data(), maxima) == 1.f);
        maxima[0] = logits[0] = 9.5f;
        assert(v.margin(winner, logits.data(), maxima) == .5f);
        logits[limit + 2] = 10.f;
        assert(v.margin(winner, logits.data(), maxima) == 0.f);
    }
    v.prefix = prefix;
    assert(!q4h_m4_hybrid_retrieval_drafts(nullptr));
    s->retrieval_drafts = true;
    assert(!q4h_m4_hybrid_retrieval_drafts(eng));
    s->draft_vocab = std::move(v);
    assert(q4h_m4_hybrid_retrieval_drafts(eng));
    q4h_m4_hybrid_end_decode(eng);
    assert(!q4h_m4_hybrid_retrieval_drafts(eng));
    s->retrieval_drafts = false;
    assert(!s->draft_vocab.weights && s->draft_vocab.rows() == M4_DRAFT_VOCAB);
    test_draft_logits(eng, s);
    assert(!q4h_m4_hybrid_retrieval_drafts(eng));
    eng->token_history.clear();
    for (int i = prefix; i < prefix + 6000; ++i) {
        tok.id_to_bytes[i] = "--";
        eng->token_history.push_back(i);
    }
    M4DraftVocabulary bounded;
    bounded.select(tok, eng->token_history, prefix);
    assert(bounded.prompt == 2048 && bounded.ids.front() == prefix + 5999 && bounded.ids.size() == 4096);
    puts("PASS draft vocabulary ordering, bounds, specials, compact IDs, prefix commit and teardown");
}

static void test_diverse_layout() {
    auto engine = std::make_unique<q4h_engine>();
    auto state = std::make_unique<q4_m4_state>();
    auto *eng = engine.get();
    auto *s = state.get();
    const int units[40] = {93,83,89,121,91,83,111,103,121,103,129,103,107,103,107,129,147,
        129,97,137,165,129,103,107,121,129,123,111,123,121,121,107,159,165,107,137,147,129,151,165};
    const int base[40] = {137,115,124,102,115,107,96,97,107,107,100,107,119,119,127,96,103,117,
        122,96,96,115,115,120,96,108,122,103,112,110,107,96,98,112,112,117,120,119,124,129};
    int slots[40];
    const size_t budget = 4160ULL << 20;
    for (int i = 0; i < 40; ++i) eng->layers[i].slot_bytes = 8192 * units[i];
    for (int target : {144,160,192}) {
        std::copy_n(base, 40, slots);
        assert(!q4h_diverse_layout(eng->layers, slots, target, budget, 32));
        assert(!q4h_diverse_layout(eng->layers, slots, target, budget / 2, 96));
        assert(!q4h_diverse_layout(eng->layers, slots, 0, budget, 96));
        assert(std::equal(base, base + 40, slots));
        assert(q4h_diverse_layout(eng->layers, slots, target, budget, 96));
        size_t bytes = 0;
        int total = 0;
        for (int i = 0; i < 40; ++i) {
            assert(slots[i] >= 96);
            if (i == 0 || i == 14 || i == 39) assert(slots[i] == target);
            else assert(slots[i] <= base[i]);
            bytes += slots[i] * eng->layers[i].slot_bytes;
            total += slots[i];
        }
        bytes = (bytes + 16383) & ~size_t(16383);
        assert(bytes <= budget);
        printf("PASS diverse cache %d slots, total=%d bytes=%zu\n", target, total, bytes);
    }
    uint8_t src[3*Q4_N_EXP], dst[3*192+1];
    for (int i = 0; i < 3 * Q4_N_EXP; ++i) src[i] = i % Q4_N_EXP;
    int32_t routes[40 * 8];
    for (int i = 0; i < 40 * 8; ++i) routes[i] = i % 128;
    eng->diverse_slots = 192;
    eng->slru_mem = dst;
    s->pf_seed_limit = 84;
    s->pf_n_bufs = 2;
    s->pf_seed_window = 40;
    s->pf_duo_two_pass = true;
    s->rank_seed_evictions = true;
    for (int il : {0, 1, 14, 39}) {
        auto &lru = eng->layer_lru[il];
        auto &L = eng->layers[il];
        L.slot_bytes = 3; L.gate_exp_bytes = L.up_exp_bytes = L.down_exp_bytes = 1;
        L.slot_off_up = 1; L.slot_off_down = 2;
        auto &ps = s->pf_slots[il & 1];
        ps.mem = src; ps.il = il; ps.ok = true;
        ps.off_gate = 0; ps.off_up = Q4_N_EXP; ps.off_down = 2 * Q4_N_EXP;
        for (int limit : {159, 192}) {
            lru.init(192);
            s->pf_borrow_start = limit * 3;
            memset(dst, 0xfe, sizeof(dst));
            auto &plan = s->pf_router_seed;
            plan = {}; plan.layer = il; plan.rows = 40; plan.extra_limit = 4;
            for (int i = 128; i < 166; ++i) plan.near_count[i] = 1;
            m4_seed_decode_cache(eng, s, il, routes, 40);
            const int want = il == 1 ? 84 : std::min(166, limit);
            assert(lru.n_filled == want && s->pf_seeded_slots[il] == want);
            for (int i = 0; i < want; ++i) {
                int e = want - 1 - i;
                assert(lru.slot_of[e] == i);
                for (int j = 0; j < 3; ++j) assert(dst[3*i+j] == e);
            }
            assert(dst[3*want] == 0xfe);
            m4_seed_decode_cache(eng, s, il, routes, 40);
            assert(lru.n_filled == want && plan.layers == 1);
        }
        ps.mem = nullptr;
    }
    eng->slru_mem = nullptr;
    puts("PASS diverse seeding, ranked candidates, byte bounds, ordinary and warm layers");
}

static void test_draft_mass() {
    float logits[Q4_N_EXP];
    // Powers of two fractions give exact ties at 25% and 50%.
    const float mass[] = {.25f, .1875f, .125f, .125f, .125f, .09375f, .0625f, .03125f};
    for (int i = 0; i < Q4_N_EXP; ++i) logits[i] = i < 8 ? logf(mass[i]) : -6.f;
    for (int mask = 0; mask < 256; ++mask) {
        layer_class_lru cache;
        cache.init(128);
        for (int e = 0; e < 16; ++e) {
            if (e < 8 && !(mask & (1 << e))) continue;
            bool hit = false;
            cache.acquire(e, 1, hit);
        }
        for (int pct = 1; pct <= 50; ++pct) {
            M4DraftRouter r;
            r.drop_pct = pct;
            int32_t ids[] = {0,1,2,3,4,5,6,7};
            float weights[8];
            std::copy_n(mass, 8, weights);
            r.select(cache, logits, ids, weights);
            assert(ids[0] == 0 && r.steps == 1 && r.cold == 8 - __builtin_popcount(mask));
            assert(!r.failures && !r.startup);
            bool kept[16] = {};
            int reads = 0, replacements = 0;
            float sum = 0;
            for (int i = 0; i < 8; ++i) {
                int id = ids[i];
                assert(unsigned(id) < 16 && !kept[id]);
                if (id >= 8) { assert(id == 8 + replacements); ++replacements; }
                kept[id] = true;
                reads += cache.slot_of[id] < 0;
                sum += weights[i];
                if (r.reduced) assert(fabs(weights[i]/weights[0] - exp(logits[id]-logits[0])) < 1e-6);
                else assert(weights[i] == mass[i] && i == id);
            }
            assert(fabs(sum - 1) < 1e-6 && reads == r.fetched && reads + replacements == r.cold);
            assert(r.reduced == (replacements > 0));
            double omitted = 0;
            for (int i = 0; i < 8; ++i) {
                if (mask & (1 << i)) assert(kept[i]);
                if (!kept[i]) omitted += mass[i];
            }
            assert(omitted * 100 <= pct && r.peak_ppm == std::lround(omitted * 1e6));
            assert(r.total_ppm == unsigned(r.peak_ppm));
            for (int i = 1; i < 8; ++i)
                if (kept[i] && !(mask & (1 << i))) assert((omitted + mass[i]) * 100 > pct);
        }
    }
    layer_class_lru empty;
    empty.init(128);
    int32_t ids[] = {0,1,2,3,4,5,6,7};
    float weights[8];
    std::copy_n(mass, 8, weights);
    M4DraftRouter r;
    r.drop_pct = 50;
    r.select(empty, logits, ids, weights);
    assert(r.fetched == 8 && !r.reduced && !r.failures);
    for (float bad : {NAN, -1.f, 0.f, 1.f}) {
        weights[7] = bad;
        r.select(empty, logits, ids, weights);
    }
    assert(r.failures == 4 && !r.reduced && ids[7] == 7);
    puts("PASS draft mass, 12800 rank/cache cases, exact thresholds, cold fill and invalid inputs");

    // Exercise successive decisions against a real, evicting draft cache.
    // The substitute chosen today might be absent in a later batch.
    std::mt19937 rng(811);
    for (int pct : {5, 15, 25, 50}) {
        M4DraftRouter router;
        router.drop_pct = pct;
        layer_class_lru live;
        live.init(128);
        int reads = 0, cold = 0;
        for (int step = 0; step < 512; ++step) {
            int ranking[Q4_N_EXP];
            for (int e = 0; e < Q4_N_EXP; ++e) {
                ranking[e] = e;
                logits[e] = float(rng() % 8192) / 1024.f;
            }
            std::sort(ranking, ranking + Q4_N_EXP, [&](int a, int b) {
                return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
            });
            float sum = 0;
            for (int i = 0; i < 8; ++i) {
                ids[i] = ranking[i];
                sum += weights[i] = std::exp(logits[ids[i]] - logits[ids[0]]);
                cold += live.slot_of[ids[i]] < 0;
            }
            float original[8];
            for (int i = 0; i < 8; ++i) original[i] = weights[i] /= sum;
            router.select(live, logits, ids, weights);
            assert(!router.failures && router.cold == cold && ids[0] == ranking[0]);
            double lost = 0;
            int candidate = 8;
            for (int i = 0; i < 8; ++i) {
                if (std::find(ids, ids + 8, ranking[i]) == ids + 8) {
                    assert(live.slot_of[ranking[i]] < 0);
                    lost += original[i];
                }
                if (std::find(ranking, ranking + 8, ids[i]) == ranking + 8) {
                    while (candidate < Q4_N_EXP && live.slot_of[ranking[candidate]] < 0) ++candidate;
                    assert(candidate < Q4_N_EXP && ranking[candidate] == ids[i]);
                    ++candidate;
                }
            }
            assert(lost <= pct / 100. + 1e-6);
            live.begin_batch(1, ids);
            for (int pass = 0; pass < 2; ++pass) {
                for (int e : ids) {
                    if ((live.slot_of[e] < 0) != (pass == 1)) continue;
                    bool hit = false;
                    live.acquire(e, 4.f, hit);
                    assert(hit == (pass == 0));
                    reads += !hit;
                }
            }
            live.end_batch(1);
            assert(reads == router.fetched);
            for (int e : ids) assert(live.slot_of[e] >= 0 && live.key_of[live.slot_of[e]] == e);
        }
        assert(live.n_filled == 128 && router.steps == 512);
    }
    puts("PASS 2048 successive draft routing decisions including evictions and pinned hits");
}

static void test_draft_router() {
    layer_class_lru cache;
    cache.init(128);
    M4DraftRouter r;
    int32_t ids[] = {0,1,2,3,4,5,6,7};
    float weights[8] = {}, logits[Q4_N_EXP];
    for (int e = 0; e < Q4_N_EXP; ++e) logits[e] = 1000.f - e;
    logits[9] = logits[8];
    r.select(cache, logits, ids, weights);
    assert(!r.steps && weights[0] == 0);
    r.cap = 2;
    r.select(cache, logits, ids, weights);
    assert(r.cold == 8 && r.fetched == 8 && r.startup == 6 && !r.reduced);
    auto add = [&](int e) {
        bool hit = false;
        cache.acquire(e, 1, hit);
        assert(!hit);
    };
    for (int e : {9,4,8,6}) add(e);
    r = {2};
    r.select(cache, logits, ids, weights);
    assert(r.cold == 6 && r.fetched == 4 && r.startup == 2 && r.reduced == 1);
    int32_t partial[] = {0,1,2,3,4,6,8,9};
    assert(std::equal(ids, ids + 8, partial));
    for (int e : {12,11,10,13}) add(e);
    r = {2};
    for (int i = 0; i < 8; ++i) ids[i] = i;
    r.select(cache, logits, ids, weights);
    int32_t expected[] = {0,1,4,6,8,9,10,11};
    assert(std::equal(ids, ids + 8, expected));
    assert(r.cold == 6 && r.fetched == 2 && !r.startup && r.reduced == 1);
    float sum = 0;
    for (int i = 0; i < 8; ++i) {
        assert(fabs(weights[i] / weights[0] - exp(logits[ids[i]] - logits[0])) < 1e-6);
        sum += weights[i];
    }
    assert(fabs(sum - 1) < 1e-6);
    weights[0] = 0.1234f;
    r.select(cache, logits, ids, weights);
    assert(weights[0] == 0.1234f && r.reduced == 1 && !r.failures);
    add(0); add(1);
    r.select(cache, logits, ids, weights);
    assert(r.fetched == 4 && r.cold == 8 && r.steps == 3);
    ids[7] = 0;
    r.select(cache, logits, ids, weights);
    ids[7] = -1;
    r.select(cache, logits, ids, weights);
    ids[7] = 11;
    logits[0] = NAN;
    r.select(cache, logits, ids, weights);
    assert(r.failures == 3 && weights[0] == 0.1234f && std::equal(ids, ids + 8, expected));
    puts("PASS draft-only cold budget, cache hits, ties, softmax and fallback");
}

int main() {
    @autoreleasepool {
        test_draft_router();
        test_diverse_layout();
        test_draft_mass();
        test_seeded_experts();
        test_passage_seed();
        test_deferred_seeds();
        auto engine = std::make_unique<q4h_engine>();
        auto state = std::make_unique<q4_m4_state>();
        auto *eng = engine.get();
        auto *s = state.get();
        int32_t suffix[] = {3, 4}, continuation[] = {-1, -1, -1};
        auto lookup = [&](int minimum, bool consensus = false) {
            return q4h_lookup_continuation(eng, suffix, 2, minimum, continuation, 3, consensus);
        };
        assert(!lookup(3) && continuation[0] == -1);
        // Longest matching continuation wins, most recent breaks ties.
        eng->token_history = {9, 1, 2, 3, 4, 10, 11, 12, 8, 1, 2, 3, 4, 20, 21, 22, 9, 1, 2};
        assert(lookup(4) && continuation[0] == 10 && continuation[2] == 12);
        eng->token_history[16] = 7;
        assert(lookup(4) && continuation[0] == 20 && continuation[2] == 22);
        assert(!lookup(5) && continuation[0] == 20);
        eng->tok.id_to_bytes.assign(23, " word");
        eng->tok.token_type.assign(23, 1);
        assert(!lookup(4, true) && continuation[0] == 20);
        // An earlier, longer match supersedes conflicting shorter ones.
        eng->token_history = {9,1,2,3,4,10,11,12, 8,1,2,3,4,20,21,22, 7,1,2,3,4,12,21,22, 9,1,2};
        assert(lookup(4, true) && continuation[0] == 10);
        // A tied match starting at index zero must participate too.
        eng->token_history = {1,2,3,4,10,11,12, 8,1,2,3,4,20,21,22, 9,1,2};
        assert(!lookup(4, true) && continuation[0] == 10);
        eng->token_history = {1,2,3,4,20,21,22, 8,1,2,3,4,20,21,22, 9,1,2};
        eng->tok.id_to_bytes[20] = " 東京";
        eng->tok.id_to_bytes[21] = "-";
        eng->tok.id_to_bytes[22] = "1";
        assert(lookup(4, true) && continuation[0] == 20 && continuation[2] == 22);
        for (const char *unsafe : {"", " ", ",", "one.", "\n", "**", " word\t"}) {
            eng->tok.id_to_bytes[21] = unsafe;
            assert(!lookup(4, true));
        }
        eng->tok.id_to_bytes[21] = "okay";
        eng->tok.token_type[21] = 3;
        assert(!lookup(4, true) && lookup(4));
        eng->tok.token_type[21] = 1;
        eng->tok.id_to_bytes.resize(22);
        assert(!lookup(4, true));
        puts("PASS history consensus, tied and longer matches, invalid IDs and span boundaries");
        // A match without a full continuation cannot read past history.
        eng->token_history = {1, 2, 3, 4, 1, 2};
        assert(!lookup(4));
        eng->token_history = {1, 2};
        eng->ple_conv_hist.resize(9 * Q4_HC_DIM);
        eng->snap_ple_padded.resize(17 * Q4_HC_DIM);
        q4h_snapshot_seq(eng);
        eng->token_history.insert(eng->token_history.end(), {3, 4, 5, 6, 7, 8});
        q4h_commit_prefix_seq(eng, 1);
        assert(eng->token_history.size() == 3 && !lookup(3));
        puts("PASS longest and recent history, short continuation and rollback");
        eng->dev = MTLCreateSystemDefaultDevice();
        assert(eng->dev);
        test_split_verification();
        test_draft_forms();
        test_draft_vocab(eng->dev);
        test_draft_budget(eng->dev);
        test_command_completion(eng->dev);
        test_attention_warmup(eng->dev);
        test_decode_residency(eng->dev);
        // A layer can start inside a page. Its view must expose the same
        // byte as the full arena across multiple rounds of slot growth.
        {
            constexpr size_t page = 16384;
            auto &layer = eng->layers[7];
            layer.slot_bytes = 2 * page + 256;
            layer.slab_byte_off = page + 768;
            auto &cache = eng->layer_lru[7];
            cache.init(37);
            eng->slru_bytes = 80 * page;
            assert(!posix_memalign(&eng->slru_mem, page, eng->slru_bytes));
            size_t off = layer.slab_byte_off;
            assert(!m4_decode_layer_view(eng, s, 7, off) && off == layer.slab_byte_off);
            for (int n = 1; n <= cache.n_slots; ++n) {
                bool hit = false;
                assert(cache.acquire(n, 1, hit) == n - 1 && !hit);
                off = layer.slab_byte_off;
                auto old = s->decode_slabs[7];
                auto view = m4_decode_layer_view(eng, s, 7, off);
                assert(view && off == 768 && view.length >= off + n * layer.slot_bytes);
                if (n != 1 && n != 17 && n != 33) assert(view == old);
                assert((uint8_t *)view.contents + off == (uint8_t *)eng->slru_mem + layer.slab_byte_off);
            }
            // Test adjoining windows whose endpoints fall inside a page,
            // and the partial last window in a 37-slot layer.
            s->decode_window_slots = 4;
            for (int w = 0; w < 10; ++w) {
                auto v = m4_expert_window(eng, s, 7, w);
                const size_t first = layer.slab_byte_off + 4 * w * layer.slot_bytes;
                const size_t end = layer.slab_byte_off + std::min(37, 4 * (w + 1)) * layer.slot_bytes;
                const size_t base = first & ~(page - 1);
                assert(v && v == m4_expert_window(eng, s, 7, w));
                assert(v.contents == (uint8_t *)eng->slru_mem + base);
                assert(v.length + base == ((end + page - 1) & ~(page - 1)));
            }
            assert(!m4_expert_window(eng, s, 7, -1) && !m4_expert_window(eng, s, 7, 10));
            s->decode_windows[7].clear();
            s->decode_slabs[7] = nil;
            eng->slru_bytes = 2 * page;
            assert(!m4_expert_window(eng, s, 7, 0));
            s->decode_window_slots = 0;
            off = layer.slab_byte_off;
            assert(!m4_decode_layer_view(eng, s, 7, off) && off == layer.slab_byte_off);
            free(eng->slru_mem);
            eng->slru_mem = nullptr;
            puts("PASS layer and slot views, page alignment, reuse, growth and full-arena fallback");
        }
        // Alternate the two prefill buffers across a partial final pass.
        // Catch-up may overwrite its entire scratch buffer immediately.
        constexpr size_t row = Q4_HC_DIM * sizeof(float);
        eng->buf_res_hc = [eng->dev newBufferWithLength:512 * row options:MTLResourceStorageModeShared];
        eng->buf_ple_key = [eng->dev newBufferWithLength:512 * row options:MTLResourceStorageModeShared];
        assert(eng->buf_res_hc && eng->buf_ple_key);
        for (int n : {512, 512, 369}) {
            auto before = eng->buf_res_hc;
            auto *ptr = static_cast<float *>(before.contents);
            for (int i = 0; i < n; ++i) ptr[i * Q4_HC_DIM] = float(i + 1);
            m4_save_prefill_h(eng, s, n);
            assert(eng->buf_ple_key == before && eng->buf_res_hc != before);
            memset(eng->buf_res_hc.contents, 0, n * row);
            for (int i = 0; i < n; ++i) assert(ptr[i * Q4_HC_DIM] == float(i + 1));
        }
        assert(s->pf_handoff_bytes == (512 + 512 + 369) * row);
        s->wf_active = true;
        auto original = eng->buf_res_hc;
        memset(original.contents, 7, 256 * row);
        m4_save_prefill_h(eng, s, 256);
        assert(eng->buf_res_hc == original);
        assert(!memcmp(original.contents, eng->buf_ple_key.contents, 256 * row));
        s->wf_active = false;
        puts("PASS prefill buffer handoff and wavefront fallback");

        eng->buf_ple_val = [eng->dev newBufferWithLength:512 * Q4_D * sizeof(float)
                                               options:MTLResourceStorageModeShared];
        s->scratch_cap_T = 512;
        s->pf_remaining = 1;
        m4_trim_final_ple(eng, s);
        assert(!s->pf_ple_trimmed);
        s->pf_remaining = 0;
        s->pf_borrowed_slru = true;
        m4_trim_final_ple(eng, s);
        assert(!s->pf_ple_trimmed);
        s->pf_borrowed_slru = false;
        s->ple_pending = true;
        m4_trim_final_ple(eng, s);
        assert(!s->pf_ple_trimmed);
        s->ple_pending = false;
        original = eng->buf_res_hc;
        memset(original.contents, 13, 512 * row);
        m4_trim_final_ple(eng, s);
        assert(s->pf_ple_trimmed && !eng->buf_ple_val && eng->buf_ple_key.length == Q4_MAX_T * row);
        m4_save_prefill_h(eng, s, 512);
        assert(eng->buf_res_hc.length == Q4_MAX_T * row && eng->buf_ple_key == original);
        memset(eng->buf_res_hc.contents, 0, Q4_MAX_T * row);
        assert(((const uint8_t *)eng->buf_ple_key.contents)[512 * row - 1] == 13);
        eng->m4_state = s;
        eng->pending_h.resize(Q4_HC_DIM);
        s->pf_saved_h = eng->buf_ple_key;
        eng->buf_ple_key = nil;
        m4_set_scratch_cap(eng, s, M4_MAX_T);
        assert(eng->buf_ple_key.length == M4_MAX_T * row && s->pf_saved_h.length == 512 * row);
        memset(eng->buf_ple_key.contents, 0, M4_MAX_T * row);
        q4h_m4_hybrid_set_pending_h_prefill(eng, 512);
        assert(!s->pf_saved_h && !memcmp(eng->pending_h.data(),
                                         (const uint8_t *)original.contents + 511 * row, row));
        puts("PASS final PLE release, hidden-state ownership and draft batch bounds");

        FILE *file = tmpfile();
        assert(file);
        eng->mtp_fd = fileno(file);
        constexpr size_t stride = MTP_SLOT_BYTES / 3;
        constexpr size_t plane = stride * Q4_N_EXP;
        constexpr size_t bytes = 3 * plane;
        // Deliberately reorder the three planes and use a non-page-aligned base.
        constexpr size_t lead = 16384 + 64;
        auto &L = eng->layers[40];
        L.gate_exp_bytes = L.up_exp_bytes = L.down_exp_bytes = stride;
        L.slot_bytes = MTP_SLOT_BYTES;
        L.down_off = lead;
        L.gate_off = lead + plane;
        L.up_off = lead + 2 * plane;
        const uint64_t offsets[] = { L.gate_off, L.up_off, L.down_off };
        assert(ftruncate(eng->mtp_fd, bytes + lead) == 0);
        for (unsigned e = 0; e < Q4_N_EXP; ++e) {
            for (unsigned p = 0; p < 3; ++p) {
                const uint32_t tag = 1 + 3 * e + p;
                assert(pwrite(eng->mtp_fd, &tag, sizeof(tag), offsets[p] + e * stride) == sizeof(tag));
            }
        }
        eng->buf_mtp_slru = [eng->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        assert(eng->buf_mtp_slru);
        eng->mtp_slru_mem = eng->buf_mtp_slru.contents;
        auto &lru = eng->layer_lru[40];
        auto verify = [&]() {
            assert(s->mtp_experts);
            const auto &a = s->mtp_args;
            const uint64_t src[] = {a.off_gate, a.off_up, a.off_down};
            const auto *ptr = (const uint8_t *)s->mtp_experts.contents;
            for (unsigned e = 0; e < Q4_N_EXP; ++e)
                for (unsigned p = 0; p < 3; ++p)
                    assert(*(const uint32_t *)(ptr + e * a.slot_bytes + src[p]) == 1 + 3 * e + p);
        };
        setenv("Q4H_MTP_DIRECT", "1", 1);
        s->mtp_mmap_size = bytes + lead;
        s->mtp_mmap_ptr = mmap(nullptr, s->mtp_mmap_size, PROT_READ, MAP_SHARED, eng->mtp_fd, 0);
        assert(s->mtp_mmap_ptr != MAP_FAILED);
        m4_bind_mtp_experts(eng, s);
        verify();
        s->mtp_experts = nil;
        munmap(s->mtp_mmap_ptr, s->mtp_mmap_size);
        s->mtp_mmap_ptr = nullptr;

        setenv("Q4H_MTP_DIRECT", "2", 1);
        lru.init(128);
        m4_bind_mtp_experts(eng, s);
        assert(!s->mtp_load && !s->mtp_experts);
        lru.init(Q4_N_EXP);
        m4_bind_mtp_experts(eng, s);
        m4_prime_mtp(eng, s);
        m4_join_mtp(eng, s);
        verify();
        assert(lru.n_filled == Q4_N_EXP);
        for (int e = 0; e < Q4_N_EXP; ++e) assert(lru.slot_of[e] == e);
        m4_prime_mtp(eng, s);
        m4_join_mtp(eng, s);
        assert(eng->stats.ssd_bytes_read == bytes);

        // One missing byte must keep the entire cache unpublished.
        s->mtp_experts = nil;
        lru.init(Q4_N_EXP);
        assert(ftruncate(eng->mtp_fd, bytes + lead - 1) == 0);
        m4_bind_mtp_experts(eng, s);
        m4_prime_mtp(eng, s);
        m4_join_mtp(eng, s);
        assert(!s->mtp_experts && lru.n_filled == 0 && s->mtp_loaded < bytes);
        puts("PASS mapped and resident draft weights, 128-slot fallback, reuse and short read");

        // The ranked path uses a normal, partially filled ClassLRU. The
        // shortest file above is missing the last byte of expert 255.
        auto cold = std::make_unique<q4_m4_state>();
        auto *draft = cold.get();
        constexpr size_t mib = 1 << 20;
        draft->pf_saved_h = [eng->dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
        draft->duo_long = draft->pf_duo_two_pass = draft->pf_warm_decode = true;
        draft->pf_seeded_bytes = 3200 * mib;
        draft->pf_seed_reserve = 1280 * mib;
        eng->slru_bytes = 4160 * mib;
        lru.init(128);
        L.slot_off_gate = MTP_SLOT_OFF_GATE;
        L.slot_off_up = MTP_SLOT_OFF_UP;
        L.slot_off_down = MTP_SLOT_OFF_DOWN;
        int32_t routes[] = {255, 41, 7, 8, 9, 10, 11, 12, 255, 41, 6, 5, 4, 3, 2, 1};
        auto seed = [&](int limit, size_t avail=1944) {
            return m4_seed_mtp_routes(eng, draft, limit, routes, 2, avail * mib);
        };
        const auto before = eng->stats.ssd_bytes_read;
        assert(!seed(0) && !seed(129) && !seed(4, 1943));
        assert(M4RouterSeed::parse_limit("128", 128) == 128);
        assert(!M4RouterSeed::parse_limit("129", 128) && !M4RouterSeed::parse_limit("64x", 128));
        draft->mtp_load = dispatch_group_create();
        assert(!seed(4));
        draft->mtp_load = nil;
        draft->pf_borrowed_slru = true;
        assert(!seed(4));
        draft->pf_borrowed_slru = false;
        routes[0] = -1;
        assert(!seed(4));
        routes[0] = Q4_N_EXP;
        assert(!seed(4) && !lru.n_filled && before == eng->stats.ssd_bytes_read);
        routes[0] = 255;
        assert(!seed(4) && !draft->mtp_seed_slots && !lru.n_filled);
        assert(eng->stats.ssd_bytes_read > before && eng->stats.ssd_bytes_read < before + 4 * MTP_SLOT_BYTES);
        const auto retry = eng->stats.ssd_bytes_read;
        assert(ftruncate(eng->mtp_fd, bytes + lead) == 0);
        assert(seed(4) == 4 && draft->mtp_seed_slots == 4 && lru.n_filled == 4);
        assert(!draft->mtp_experts && !seed(4) && eng->stats.ssd_bytes_read == retry + 4 * MTP_SLOT_BYTES);
        const int expected[] = {2, 1, 255, 41};
        for (int i = 0; i < 4; ++i) {
            const int e = expected[i];
            assert(lru.slot_of[e] == i && draft->mtp_seed_unused[e]);
            const auto *ptr = static_cast<const uint8_t *>(eng->mtp_slru_mem) + i * MTP_SLOT_BYTES;
            for (int p = 0; p < 3; ++p)
                assert(*(const uint32_t *)(ptr + p * stride) == 1u + 3 * e + p);
        }
        assert(lru.slot_of[3] == -1);
        fclose(file);
        puts("PASS ranked draft cache, exact reserve, validation, three planes, retry and cold-only fill");
    }
}
