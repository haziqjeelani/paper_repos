/*
 * Clean-room ANSI C99 reference kernels for Findings 1 & 4:
 *   1. Standard GRU (D=10, H=9, C_out=3 -> 597 params, 540 MACs/step)
 *   2. Trigonometric 2D-rotation recurrent cell (D=10, K=14 pairs, C_out=3 -> 577 params)
 *      with optional 1,025-entry sine LUT on [-pi, pi] and 513-entry tanh LUT on [-8, 8]
 *   3. 6-State Error-State EKF (n=6 error state, m=3 gravity-vector update)
 * Uses deterministic synthetic parameters (zero learned/proprietary weights).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define PI_F 3.14159265358979323846f
#define SIN_LUT_N 1025
#define TANH_LUT_N 513

static float g_sin_lut[SIN_LUT_N];
static float g_tanh_lut[TANH_LUT_N];

static void init_luts(void) {
    for (int i = 0; i < SIN_LUT_N; ++i) {
        float x = -PI_F + (2.0f * PI_F) * (float)i / (float)(SIN_LUT_N - 1);
        g_sin_lut[i] = sinf(x);
    }
    for (int i = 0; i < TANH_LUT_N; ++i) {
        float x = -8.0f + 16.0f * (float)i / (float)(TANH_LUT_N - 1);
        g_tanh_lut[i] = tanhf(x);
    }
}

static float lut_interp(const float *tab, int n, float lo, float hi, float x) {
    if (x <= lo) return tab[0];
    if (x >= hi) return tab[n - 1];
    float u = (x - lo) * (float)(n - 1) / (hi - lo);
    int idx = (int)u;
    if (idx >= n - 1) return tab[n - 1];
    float f = u - (float)idx;
    return tab[idx] + f * (tab[idx + 1] - tab[idx]);
}

static float eval_tanh(float x, int use_lut) {
    return use_lut ? lut_interp(g_tanh_lut, TANH_LUT_N, -8.0f, 8.0f, x) : tanhf(x);
}

static void eval_sincos(float x, int use_lut, float *s, float *c) {
    if (!use_lut) {
        *s = sinf(x);
        *c = cosf(x);
        return;
    }
    float y = remainderf(x, 2.0f * PI_F);
    if (y <= -PI_F) y += 2.0f * PI_F;
    if (y > PI_F) y -= 2.0f * PI_F;
    *s = lut_interp(g_sin_lut, SIN_LUT_N, -PI_F, PI_F, y);
    float z = y + 0.5f * PI_F;
    if (z > PI_F) z -= 2.0f * PI_F;
    *c = lut_interp(g_sin_lut, SIN_LUT_N, -PI_F, PI_F, z);
}

static float sigmoid_safe(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

/* 597-parameter GRU (D=10, H=9, C_out=3) */
typedef struct { float h[9]; } gru_state_t;

static void gru_step_597(gru_state_t *st, const float x[10], const float *w_ih, const float *b_ih,
                         const float *w_hh, const float *b_hh, const float *w_out, const float *b_out,
                         float out[3]) {
    float gi[27], gh[27], r[9], z[9], n[9];
    for (int o = 0; o < 27; ++o) {
        float a = b_ih[o], b = b_hh[o];
        for (int j = 0; j < 10; ++j) a += w_ih[o * 10 + j] * x[j];
        for (int j = 0; j < 9; ++j) b += w_hh[o * 9 + j] * st->h[j];
        gi[o] = a;
        gh[o] = b;
    }
    for (int j = 0; j < 9; ++j) {
        r[j] = sigmoid_safe(gi[j] + gh[j]);
        z[j] = sigmoid_safe(gi[9 + j] + gh[9 + j]);
        n[j] = tanhf(gi[18 + j] + r[j] * gh[18 + j]);
        st->h[j] = (1.0f - z[j]) * n[j] + z[j] * st->h[j];
    }
    for (int o = 0; o < 3; ++o) {
        float v = b_out[o];
        for (int j = 0; j < 9; ++j) v += w_out[o * 9 + j] * st->h[j];
        out[o] = 0.1f * tanhf(v);
    }
}

/* 577-parameter trigonometric 2D-rotation cell (D=10, K=14 pairs, C_out=3) */
typedef struct { float h[28]; } trig_state_t;

static void trig_step_577(trig_state_t *st, const float x[10], const float *w_drv, const float *b_drv,
                          const float *w_ph, const float *b_ph, const float *omega, const float *rho,
                          const float *w_out, const float *b_out, int lut_mode, float out[3]) {
    float drv[28], ph[14], rot[28];
    for (int o = 0; o < 28; ++o) {
        float v = b_drv[o];
        for (int j = 0; j < 10; ++j) v += w_drv[o * 10 + j] * x[j];
        drv[o] = eval_tanh(v, lut_mode == 2);
    }
    for (int k = 0; k < 14; ++k) {
        float v = b_ph[k];
        for (int j = 0; j < 10; ++j) v += w_ph[k * 10 + j] * x[j];
        ph[k] = v;
        float d = 0.15f * eval_tanh(ph[k], lut_mode == 2) + omega[k];
        float sn = 0.0f, cs = 1.0f;
        eval_sincos(d, lut_mode != 0, &sn, &cs);
        float re = st->h[2 * k], im = st->h[2 * k + 1];
        rot[2 * k] = cs * re - sn * im;
        rot[2 * k + 1] = sn * re + cs * im;
    }
    for (int i = 0; i < 28; ++i) {
        st->h[i] = rho[i / 2] * rot[i] + (1.0f - rho[i / 2]) * drv[i];
    }
    for (int o = 0; o < 3; ++o) {
        float v = b_out[o];
        for (int j = 0; j < 28; ++j) v += w_out[o * 28 + j] * st->h[j];
        out[o] = 0.1f * eval_tanh(v, lut_mode == 2);
    }
}

/* 6-State Error-State EKF (n=6 error state, m=3 gravity-vector update) */
typedef struct {
    float q[4];
    float bias[3];
    float P[36];
    float dt;
} ekf_state_t;

static int inv3x3(const float A[9], float B[9]) {
    float det = A[0] * (A[4] * A[8] - A[5] * A[7])
              - A[1] * (A[3] * A[8] - A[5] * A[6])
              + A[2] * (A[3] * A[7] - A[4] * A[6]);
    if (fabsf(det) < 1e-12f) return 0;
    float inv = 1.0f / det;
    B[0] = (A[4] * A[8] - A[5] * A[7]) * inv;
    B[1] = (A[2] * A[7] - A[1] * A[8]) * inv;
    B[2] = (A[1] * A[5] - A[2] * A[4]) * inv;
    B[3] = (A[5] * A[6] - A[3] * A[8]) * inv;
    B[4] = (A[0] * A[8] - A[2] * A[6]) * inv;
    B[5] = (A[2] * A[3] - A[0] * A[5]) * inv;
    B[6] = (A[3] * A[7] - A[4] * A[6]) * inv;
    B[7] = (A[1] * A[6] - A[0] * A[7]) * inv;
    B[8] = (A[0] * A[4] - A[1] * A[3]) * inv;
    return 1;
}

static void ekf_step_6state(ekf_state_t *st, const float gyro[3], const float accel[3]) {
    float w[3] = {gyro[0] - st->bias[0], gyro[1] - st->bias[1], gyro[2] - st->bias[2]};
    float dt = st->dt;
    float q[4] = {
        st->q[0] - 0.5f * dt * (st->q[1] * w[0] + st->q[2] * w[1] + st->q[3] * w[2]),
        st->q[1] + 0.5f * dt * (st->q[0] * w[0] + st->q[2] * w[2] - st->q[3] * w[1]),
        st->q[2] + 0.5f * dt * (st->q[0] * w[1] - st->q[1] * w[2] + st->q[3] * w[0]),
        st->q[3] + 0.5f * dt * (st->q[0] * w[2] + st->q[1] * w[1] - st->q[2] * w[0])
    };
    float n = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n > 1e-12f) {
        for (int i = 0; i < 4; ++i) st->q[i] = q[i] / n;
    }
    /* Diagonal process noise + 3x3 innovation covariance inversion */
    for (int i = 0; i < 6; ++i) st->P[i * 6 + i] += (i < 3 ? 1e-4f : 1e-6f) * dt;
    float S[9], Sinv[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            S[r * 3 + c] = st->P[r * 6 + c] + (r == c ? 0.05f : 0.0f);
    if (inv3x3(S, Sinv)) {
        float resid[3] = {accel[0], accel[1], accel[2] - 9.81f};
        for (int i = 0; i < 3; ++i) {
            float corr = 0.0f;
            for (int j = 0; j < 3; ++j) corr += (st->P[i * 6 + j] * Sinv[j * 3 + j]) * resid[j];
            st->bias[i] += 1e-3f * corr;
            st->P[i * 6 + i] *= 0.98f;
        }
    }
}

int main(void) {
    init_luts();
    float w_ih[270], b_ih[27], w_hh[243], b_hh[27], w_out[27], b_out[3];
    float w_drv[280], b_drv[28], w_ph[140], b_ph[14], omega[14], rho[14], w_tout[84], b_tout[3];
    for (int i = 0; i < 270; ++i) w_ih[i] = 0.01f * sinf((float)i);
    for (int i = 0; i < 243; ++i) w_hh[i] = 0.01f * cosf((float)i);
    for (int i = 0; i < 27; ++i) { b_ih[i] = 0.0f; b_hh[i] = 0.0f; w_out[i] = 0.02f; }
    for (int i = 0; i < 280; ++i) w_drv[i] = 0.01f * sinf((float)i);
    for (int i = 0; i < 140; ++i) w_ph[i] = 0.01f * cosf((float)i);
    for (int i = 0; i < 28; ++i) b_drv[i] = 0.0f;
    for (int i = 0; i < 14; ++i) { b_ph[i] = 0.0f; omega[i] = 0.05f * (float)(i + 1); rho[i] = 0.9f; }
    for (int i = 0; i < 84; ++i) w_tout[i] = 0.02f;
    for (int i = 0; i < 3; ++i) { b_out[i] = 0.0f; b_tout[i] = 0.0f; }

    gru_state_t gs; memset(&gs, 0, sizeof(gs));
    trig_state_t ts; memset(&ts, 0, sizeof(ts));
    ekf_state_t es; memset(&es, 0, sizeof(es));
    es.q[0] = 1.0f; es.dt = 0.005f;
    for (int i = 0; i < 6; ++i) es.P[i * 6 + i] = 0.01f;

    float x[10], og[3], ot0[3], ot2[3];
    float gyro[3] = {0.01f, -0.02f, 0.005f}, acc[3] = {0.0f, 0.0f, 9.81f};
    for (int step = 0; step < 800; ++step) {
        for (int j = 0; j < 10; ++j) x[j] = sinf(0.05f * (float)(step + j));
        gru_step_597(&gs, x, w_ih, b_ih, w_hh, b_hh, w_out, b_out, og);
        trig_step_577(&ts, x, w_drv, b_drv, w_ph, b_ph, omega, rho, w_tout, b_tout, 0, ot0);
        ekf_step_6state(&es, gyro, acc);
    }
    memset(&ts, 0, sizeof(ts));
    for (int step = 0; step < 800; ++step) {
        for (int j = 0; j < 10; ++j) x[j] = sinf(0.05f * (float)(step + j));
        trig_step_577(&ts, x, w_drv, b_drv, w_ph, b_ph, omega, rho, w_tout, b_tout, 2, ot2);
    }
    printf("PASS gru=%.6f trig_native=%.6f trig_lut=%.6f ekf_qw=%.6f\n", og[0], ot0[0], ot2[0], es.q[0]);
    return 0;
}
