// Compiled only into the opt-in benchmark collector. Binary schema and
// readers live in ../expert_prefetch. Hidden states can encode prompt data.
struct M4RouteTrace {
    FILE *stream = nullptr;
    id<MTLBuffer> forecast = nil;
    uint32_t records = 0, rows = 0;
    int max_rows = 6, distance = 1;
    bool valid = false;
    ~M4RouteTrace() { if (stream) fclose(stream); }

    void put(const void *p, size_t n) {
        if (valid && fwrite(p, 1, n, stream) != n) valid = false;
    }

    void begin(q4h_engine_t *eng) {
        auto args = NSProcessInfo.processInfo.arguments;
        if (stream || ![args containsObject:@"-route_capture"] ||
            ![args containsObject:@"-hybrid_full"] || ![args containsObject:@"-autoexit"]) return;
        NSString *path = [NSTemporaryDirectory() stringByAppendingPathComponent:@"q4h_routes.bin"];
        max_rows = [args containsObject:@"-route_capture_wide"] ? M4_MAX_VERIFY_T : 6;
        distance = [args containsObject:@"-route_capture_d2"] ? 2 : 1;
        forecast = [eng->dev newBufferWithLength:max_rows * Q4_N_EXP * sizeof(float)
                                         options:MTLResourceStorageModeShared];
        if (!forecast) return;
        stream = fopen(path.fileSystemRepresentation, "wb");
        if (!stream) { forecast = nil; return; }
        rows = records = 0;
        valid = true;
        put(distance == 2 ? "Q4DIST02" : max_rows > 6 ? "Q4ROUTE2" : "Q4ROUTE1", 8);
    }

    // Called after the real router's fence, before touching this layer's
    // cache. Projected logits belong to layer il + distance.
    void record(q4h_engine_t *eng, int il, int t) {
        if (!stream || !valid) return;
        if (t < 1 || t > max_rows || records % 40 != unsigned(il) || rows + t > 512 * 40) {
            valid = false;
            return;
        }
        const auto &L = eng->layers[il];
        const auto &cache = eng->layer_lru[il];
        const uint32_t header[] = {uint32_t(il), uint32_t(t),
            uint32_t(L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes)};
        put(header, sizeof(header));
        uint8_t cached[Q4_N_EXP];
        for (int i = 0; i < Q4_N_EXP; ++i) cached[i] = cache.slot_of[i] >= 0;
        put(cached, sizeof(cached));
        put(eng->buf_r_ids.contents, t * Q4_TOP_K * sizeof(int32_t));
        put(eng->buf_router_logits.contents, t * Q4_N_EXP * sizeof(float));
        if (il + distance < 40) put(forecast.contents, t * Q4_N_EXP * sizeof(float));
        const float *x = (const float *)eng->buf_cur_f32.contents;
        __fp16 h[Q4_D];
        for (int r = 0; r < t; ++r) {
            for (int i = 0; i < Q4_D; ++i) h[i] = x[r * Q4_D + i];
            put(h, sizeof(h));
        }
        ++records;
        rows += t;
    }

    void finish() {
        if (!stream) return;
        valid = valid && records > 0 && records % 40 == 0;
        put("Q4END001", 8);
        if (fclose(stream) != 0) valid = false;
        printf("[q4h_m4] route trace batches=%u token_layers=%u ok=%d\n", records / 40, rows, int(valid));
        stream = nullptr;
        forecast = nil;
    }
};
