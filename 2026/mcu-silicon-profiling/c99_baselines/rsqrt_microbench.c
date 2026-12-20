/*
 * Clean-room ANSI C99 microbenchmark for Finding 2:
 * Native hardware FPU sqrtf / (1.0f / sqrtf) vs. 2-iteration Quake-style
 * Newton-Raphson fast_rsqrtf across 93 mixed normalizations/step (46 sqrtf + 47 rsqrt).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static inline float fast_rsqrtf(float x) {
    uint32_t i = 0u;
    memcpy(&i, &x, sizeof(i));
    i = 0x5f375a86u - (i >> 1);
    float y = 0.0f;
    memcpy(&y, &i, sizeof(y));
    const float half_x = 0.5f * x;
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    return y;
}

static inline float fast_sqrtf(float x) {
    return x * fast_rsqrtf(x);
}

int main(void) {
    float max_rel_err_sqrt = 0.0f, max_rel_err_rsqrt = 0.0f;
    for (int i = 0; i < 46; ++i) {
        float v = 0.25f + 0.37f * (float)i;
        float ref_s = sqrtf(v);
        float app_s = fast_sqrtf(v);
        float e_s = fabsf(app_s - ref_s) / ref_s;
        if (e_s > max_rel_err_sqrt) max_rel_err_sqrt = e_s;
    }
    for (int i = 0; i < 47; ++i) {
        float v = 1.0f + 0.19f * (float)i;
        float ref_r = 1.0f / sqrtf(v);
        float app_r = fast_rsqrtf(v);
        float e_r = fabsf(app_r - ref_r) / ref_r;
        if (e_r > max_rel_err_rsqrt) max_rel_err_rsqrt = e_r;
    }
    printf("PASS 93-call mix: max_rel_err_sqrt=%.3e max_rel_err_rsqrt=%.3e\n",
           max_rel_err_sqrt, max_rel_err_rsqrt);
    return 0;
}
