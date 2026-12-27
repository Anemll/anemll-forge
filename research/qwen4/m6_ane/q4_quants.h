#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>

// Standalone GGML-compatible GGUF quant type IDs & CPU dequant helpers
enum q4_quant_type : uint32_t {
    Q4_TYPE_F32     = 0,
    Q4_TYPE_F16     = 1,
    Q4_TYPE_Q4_0    = 2,
    Q4_TYPE_Q8_0    = 8,
    Q4_TYPE_Q2_K    = 10,
    Q4_TYPE_Q3_K    = 11,
    Q4_TYPE_Q4_K    = 12,
    Q4_TYPE_Q5_K    = 13,
    Q4_TYPE_Q6_K    = 14,
    Q4_TYPE_IQ2_XXS = 16,
    Q4_TYPE_IQ2_XS  = 17,
    Q4_TYPE_IQ3_XXS = 18,
    Q4_TYPE_IQ1_S   = 19,
    Q4_TYPE_IQ4_NL  = 20,
    Q4_TYPE_IQ3_S   = 21,
    Q4_TYPE_IQ2_S   = 22,
    Q4_TYPE_IQ4_XS  = 23,
    Q4_TYPE_IQ1_M   = 29,
    Q4_TYPE_BF16    = 30,
};

static inline size_t q4_blck_size(uint32_t t) {
    switch (t) {
        case Q4_TYPE_F32:
        case Q4_TYPE_F16:
        case Q4_TYPE_BF16:    return 1;
        case Q4_TYPE_Q4_0:
        case Q4_TYPE_Q8_0:
        case Q4_TYPE_IQ4_NL:  return 32;
        case Q4_TYPE_Q2_K:
        case Q4_TYPE_Q3_K:
        case Q4_TYPE_Q4_K:
        case Q4_TYPE_Q5_K:
        case Q4_TYPE_Q6_K:
        case Q4_TYPE_IQ2_XXS:
        case Q4_TYPE_IQ2_XS:
        case Q4_TYPE_IQ3_XXS:
        case Q4_TYPE_IQ1_S:
        case Q4_TYPE_IQ3_S:
        case Q4_TYPE_IQ2_S:
        case Q4_TYPE_IQ4_XS:
        case Q4_TYPE_IQ1_M:   return 256;
        default:              return 1;
    }
}

static inline size_t q4_type_size(uint32_t t) {
    switch (t) {
        case Q4_TYPE_F32:     return 4;
        case Q4_TYPE_F16:
        case Q4_TYPE_BF16:    return 2;
        case Q4_TYPE_Q4_0:    return 18;
        case Q4_TYPE_Q8_0:    return 34;
        case Q4_TYPE_Q2_K:    return 84;
        case Q4_TYPE_Q3_K:    return 110;
        case Q4_TYPE_Q4_K:    return 144;
        case Q4_TYPE_Q5_K:    return 176;
        case Q4_TYPE_Q6_K:    return 210;
        case Q4_TYPE_IQ2_XXS: return 66;
        case Q4_TYPE_IQ2_XS:  return 74;
        case Q4_TYPE_IQ3_XXS: return 98;
        case Q4_TYPE_IQ1_S:   return 50;
        case Q4_TYPE_IQ4_NL:  return 18;
        case Q4_TYPE_IQ3_S:   return 110;
        case Q4_TYPE_IQ2_S:   return 82;
        case Q4_TYPE_IQ4_XS:  return 136;
        case Q4_TYPE_IQ1_M:   return 56;
        default:              return 0;
    }
}

static inline size_t q4_row_size(uint32_t t, int64_t ne) {
    size_t bs = q4_blck_size(t);
    return ((size_t)ne / bs) * q4_type_size(t);
}

static inline void q4_dequant_iq4_nl(const void *src, float *dst, int n) {
    static constexpr int8_t kvalues_iq4nl[16] = {
        -127, -104, -83, -65,
        -49,  -35,  -22, -10,
          1,   13,   25,  38,
         53,   69,   89, 113
    };
    const uint8_t *p = (const uint8_t *)src;
    const int nb = n / 32;
    for (int i = 0; i < nb; i++) {
        __fp16 dh;
        memcpy(&dh, p, 2);
        const float d = (float)dh;
        const uint8_t *qs = p + 2;
        for (int j = 0; j < 16; j++) {
            dst[j]      = d * (float)kvalues_iq4nl[qs[j] & 0x0F];
            dst[j + 16] = d * (float)kvalues_iq4nl[qs[j] >> 4];
        }
        p   += 18;
        dst += 32;
    }
}
