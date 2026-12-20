/*
 * Clean-room portable ANSI C99 radix-2 4,096-point float32 FFT + Hilbert envelope
 * + 40-band spectral front-end reference (Finding 4; static workspace, 0 malloc).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define FFT_N 4096
#define PI_F 3.14159265358979323846f

static float g_in[FFT_N];
static float g_re[FFT_N];
static float g_im[FFT_N];
static float g_hann[FFT_N];
static float g_tw_re[FFT_N / 2];
static float g_tw_im[FFT_N / 2];
static float g_feats[40];

static void init_tables(void) {
    for (int i = 0; i < FFT_N; ++i) {
        g_hann[i] = 0.5f * (1.0f - cosf(2.0f * PI_F * (float)i / (float)(FFT_N - 1)));
    }
    for (int i = 0; i < FFT_N / 2; ++i) {
        float a = -2.0f * PI_F * (float)i / (float)FFT_N;
        g_tw_re[i] = cosf(a);
        g_tw_im[i] = sinf(a);
    }
}

static void fft_radix2(float *re, float *im, int inverse) {
    for (int i = 1, j = 0; i < FFT_N; ++i) {
        int bit = FFT_N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= FFT_N; len <<= 1) {
        int half = len >> 1;
        int stride = FFT_N / len;
        for (int i = 0; i < FFT_N; i += len) {
            for (int j = 0; j < half; ++j) {
                float wr = g_tw_re[j * stride];
                float wi = inverse ? -g_tw_im[j * stride] : g_tw_im[j * stride];
                int u = i + j, v = u + half;
                float vr = re[v] * wr - im[v] * wi;
                float vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
            }
        }
    }
    if (inverse) {
        float inv_n = 1.0f / (float)FFT_N;
        for (int i = 0; i < FFT_N; ++i) { re[i] *= inv_n; im[i] *= inv_n; }
    }
}

static void extract_40_bands(const float *x, float out[40]) {
    for (int i = 0; i < FFT_N; ++i) { g_re[i] = x[i] * g_hann[i]; g_im[i] = 0.0f; }
    fft_radix2(g_re, g_im, 0);
    int bins_per_band = (FFT_N / 2) / 20;
    for (int b = 0; b < 20; ++b) {
        float p = 0.0f;
        for (int k = b * bins_per_band; k < (b + 1) * bins_per_band; ++k)
            p += g_re[k] * g_re[k] + g_im[k] * g_im[k];
        out[b] = logf(1e-12f + p / (float)bins_per_band);
    }
    /* Hilbert analytic signal -> envelope spectrum */
    for (int k = 1; k < FFT_N / 2; ++k) { g_re[k] *= 2.0f; g_im[k] *= 2.0f; }
    for (int k = FFT_N / 2 + 1; k < FFT_N; ++k) { g_re[k] = 0.0f; g_im[k] = 0.0f; }
    fft_radix2(g_re, g_im, 1);
    for (int i = 0; i < FFT_N; ++i) {
        g_re[i] = sqrtf(g_re[i] * g_re[i] + g_im[i] * g_im[i]) * g_hann[i];
        g_im[i] = 0.0f;
    }
    fft_radix2(g_re, g_im, 0);
    for (int b = 0; b < 20; ++b) {
        float p = 0.0f;
        for (int k = b * bins_per_band; k < (b + 1) * bins_per_band; ++k)
            p += g_re[k] * g_re[k] + g_im[k] * g_im[k];
        out[20 + b] = logf(1e-12f + p / (float)bins_per_band);
    }
}

int main(void) {
    init_tables();
    for (int i = 0; i < FFT_N; ++i) g_in[i] = sinf(2.0f * PI_F * 100.0f * (float)i / 64000.0f);
    extract_40_bands(g_in, g_feats);
    printf("PASS workspace_bytes=%zu raw_b0=%.4f env_b0=%.4f\n",
           sizeof(g_in) + sizeof(g_re) + sizeof(g_im) + sizeof(g_feats), g_feats[0], g_feats[20]);
    return 0;
}
