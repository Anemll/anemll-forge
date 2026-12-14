// Cross-layer expert prefetch. Never changes a router decision or cache entry.
// Feature order mirrors ../expert_prefetch/routes.py. Instantiate per response
// on the heap. Only the preceding 16 completed rows of each layer are retained.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <Accelerate/Accelerate.h>
#include "q4_predict_weights.h"
#include "q4_predict_weights12.h"
#include "q4_predict_weights_d2.h"

namespace q4_predict {
struct Network {
    const float (&w)[17][16], (&b)[16], (&out)[16];
    float intercept, strict_cutoff, wide_cutoff;
    const char *label;
};
inline constexpr Network original{weights, bias, output, offset, budget, tuned, "fit_rows=6"};
inline constexpr Network twelve{fit12::weights, fit12::bias, fit12::output, fit12::offset,
                                fit12::budget, fit12::tuned, "fit_rows=12"};
inline constexpr Network distance_two{d2::weights, d2::bias, d2::output, d2::offset,
                                      d2::budget, d2::tuned, "fit=d2_all18_mlp17"};

struct History {
    static constexpr int D = 2048, E = 256, N = 16, T = 12, P = 12;
    struct Layer {
        float h[N][D], errors[N][E];
        int n = 0, next = 0;
    } layers[40];
    struct Choice { int id; float value; };
    // Two consecutive targets may be pending when projecting two layers
    // ahead. Keep their sources paired without duplicating the history.
    struct Pending {
        float x[T][D], forecast[T][E];
        int layer = -1, rows = 0;
    } pending[2];
    bool wide = false;
    bool has_custom_cutoff = false;
    float custom_cutoff = 0.f;
    const Network *model = &original;
    uint32_t predicted = 0, observed = 0, with_history = 0;
    double observe_ms = 0;

    float score(const float (&features)[17]) const {
        float a[16];
        std::memcpy(a, model->b, sizeof(a));
        for (int i = 0; i < 17; ++i)
            for (int j = 0; j < 16; ++j)
                a[j] += features[i] * model->w[i][j];
        float y = model->intercept;
        for (int j = 0; j < 16; ++j) y += std::max(a[j], 0.f) * model->out[j];
        return y;
    }

    // Observe only once the real next-layer router has completed. Keep the
    // features paired with the exact source rows, including rejected drafts.
    void observe(int layer, int rows, const float *actual) {
        if (layer < 1 || layer >= 40) return;
        auto &slot = pending[layer & 1];
        if (slot.layer != layer) return;
        slot.layer = -1;
        if (rows != slot.rows || !actual) return;
        auto &past = layers[layer];
        for (int t = 0; t < rows; ++t) {
            float *error = past.errors[past.next];
            float sum = 0.f;
            for (int e = 0; e < E; ++e)
                sum += error[e] = actual[t * E + e] - slot.forecast[t][e];
            if (!std::isfinite(sum)) { past.n = past.next = 0; return; }
            for (int e = 0; e < E; ++e) error[e] -= sum / E;
            std::memcpy(past.h[past.next], slot.x[t], sizeof(slot.x[t]));
            past.next = (past.next + 1) % N;
            past.n = std::min(N, past.n + 1);
        }
        ++observed;
    }

    // Return the eighth and ninth logit. If competing scores tie, selection
    // and candidate ranking use ascending expert ID, as in the offline replay.
    static void cutoff(const float *v, float &boundary, float &gap) {
        float top[9];
        std::fill_n(top, 9, -INFINITY);
        for (int i = 0; i < E; ++i) {
            if (v[i] <= top[8]) continue;
            int k = 8;
            while (k && v[i] > top[k-1]) { top[k] = top[k-1]; --k; }
            top[k] = v[i];
        }
        boundary = top[7];
        gap = top[7] - top[8];
    }

    template<typename Slot, int Capacity>
    int select(int layer, int rows, const float *state, const float *early,
               const Slot *slots, int limit, Choice (&out)[Capacity]) {
        if (layer < 1 || layer >= 40 || rows < 1 || rows > T || !state || !early ||
            !slots || limit < 1 || limit > Capacity || limit > P) return 0;
        auto &slot = pending[layer & 1];
        if (slot.layer != -1) return 0;
        const auto &past = layers[layer];
        float base[T], sep[T];
        for (int t = 0; t < rows; ++t) {
            auto *src = early + t*E;
            for (int e = 0; e < E; ++e)
                if (!std::isfinite(src[e])) return 0;
            cutoff(src, base[t], sep[t]);
        }
        Choice pool[P];
        int n = 0, cached = 0, result = 0;
        for (int e = 0; e < E; ++e) {
            if (slots[e] >= 0) { ++cached; continue; }
            float best = -INFINITY;
            for (int t = 0; t < rows; ++t) best = std::max(best, early[t*E+e]-base[t]);
            if (n == P && best <= pool[P-1].value) continue;
            int i = std::min(n, P-1);
            while (i && best > pool[i-1].value) { pool[i] = pool[i-1]; --i; }
            pool[i] = {e, best};
            if (n < P) ++n;
        }
        // Fast-path short-circuit once history ring is populated: if every expert is cached
        // or the strongest uncached candidate is >2.5 logits below the top-8 boundary, skip
        // the 2048-dim fp16 cast and both Accelerate SGEMMs completely (zero change to hits).
        if (past.n >= N && (n == 0 || pool[0].value < -2.5f)) {
            return 0;
        }
        auto &x = slot.x;
        auto &forecast = slot.forecast;
        float corrected[T][E], alt[T], cosine[T] = {};
        for (int t = 0; t < rows; ++t) {
            for (int d = 0; d < D; ++d) x[t][d] = float(__fp16(state[t*D+d]));
            float norm;
            vDSP_svesq(x[t], 1, &norm, D);
            if (!std::isfinite(norm)) return 0;
            float scale = 1.f / std::max(1e-6f, std::sqrt(norm));
            vDSP_vsmul(x[t], 1, &scale, x[t], 1, D);
            auto *src = early + t*E;
            std::memcpy(forecast[t], src, E*sizeof(float));
            std::memcpy(corrected[t], src, E*sizeof(float));
            alt[t] = base[t];
        }
        if (past.n) {
            // Reuse each of the last 16 activation vectors across the entire
            // verification batch. The physical order of the ring does not
            // affect the softmax because the errors use the same row order.
            float sim[T][N];
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, past.n, D,
                        1.f, x[0], D, past.h[0], D, 0.f, sim[0], N);
            for (int t = 0; t < rows; ++t) {
                cosine[t] = *std::max_element(sim[t], sim[t]+past.n);
                float total = 0;
                for (int i = 0; i < past.n; ++i)
                    total += sim[t][i] = std::exp(8.f*(sim[t][i]-cosine[t]));
                for (int i = 0; i < past.n; ++i) sim[t][i] /= total;
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, E, past.n,
                        1.f, sim[0], N, past.errors[0], E, 1.f, corrected[0], E);
            for (int t = 0; t < rows; ++t) {
                float unused;
                cutoff(corrected[t], alt[t], unused);
            }
        }
        slot.rows = rows;
        slot.layer = layer;
        ++predicted;
        with_history += past.n != 0;
        for (int i = 0; i < n; ++i) {
            const int e = pool[i].id;
            float best = -INFINITY, second = -INFINITY, sum = 0, high = -INFINITY;
            int winner = 0, votes = 0, near = 0, extra = 0;
            for (int t = 0; t < rows; ++t) {
                const float g = forecast[t][e] - base[t], c = corrected[t][e] - alt[t];
                if (g > best) { second = best; best = g; winner = t; }
                else second = std::max(second, g);
                sum += g;
                votes += g >= 0;
                near += g >= -.25f;
                high = std::max(high, c);
                extra += c >= 0;
            }
            const float features[17] = {best, rows == 1 ? best : second, sum/rows, float(votes),
                float(near), base[winner], sep[winner], layer/39.f, float(layer%4==3),
                float(rows), cached/float(E), float(past.n != 0),
                past.n ? past.errors[(past.next+N-1)%N][e] : 0.f, cosine[winner],
                corrected[winner][e] - forecast[winner][e], high, float(extra)};
            float y = score(features);
            const float threshold = has_custom_cutoff ? custom_cutoff
                                  : (wide ? model->wide_cutoff : model->strict_cutoff);
            if (!std::isfinite(y) || y < threshold ||
                (result == limit && y <= out[limit-1].value)) continue;
            int k = std::min(result, limit-1);
            while (k && y > out[k-1].value) { out[k] = out[k-1]; --k; }
            out[k] = {e, y};
            if (result < limit) ++result;
        }
        return result;
    }
};
}
