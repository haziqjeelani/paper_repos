/*
 * Clean-room ANSI C99 reference: compiler double-promotion trap and
 * strict-aliasing-safe IEEE-754 ingress guard for a stateful IIR + NLMS filter.
 * Zero dynamic allocation, zero libm calls in the FP32 clean path.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

float bad_fp64_step(float x, float y) {
    return (float)(sqrt(x * x + y * y) + log(1.0 + fabs(x)));
}

float bad_lit_step(float x) {
    return (float)(1.0 + x);
}

static float clean_f32(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u)); /* Strict-aliasing-safe C99 bit-cast */
    if ((u & 0x7F800000u) == 0x7F800000u) return 0.0f; /* NaN or +/-Inf -> 0 */
    if (x > 1e4f) return 1e4f;
    if (x < -1e4f) return -1e4f;
    return x;
}

typedef struct {
    float y1;
    float w0;
    float w1;
} iir_nlms_t;

void iir_nlms_step(iir_nlms_t *st, float x_in, float ref_in, int32_t use_clamp, float *out_y) {
    float x = use_clamp ? clean_f32(x_in) : x_in;
    float r = use_clamp ? clean_f32(ref_in) : ref_in;
    float lp = 0.9f * st->y1 + 0.1f * x;
    st->y1 = lp;
    float est = st->w0 * r + st->w1 * lp;
    float err = lp - est;
    float denom = 1e-3f + r * r + lp * lp;
    st->w0 += 0.05f * err * r / denom;
    st->w1 += 0.05f * err * lp / denom;
    *out_y = err;
}
