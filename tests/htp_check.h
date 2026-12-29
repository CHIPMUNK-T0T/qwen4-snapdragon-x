// 自作カーネルの照合。シミュレーター (tests/htp_sim.c) と実機 (tools/htp/device) で同じものを使う
#pragma once
#include "delta.h"
#include <stdio.h>
#include <stdlib.h>
typedef struct {
    const uint8_t *p, *end;   // 読む位置
    char * log;
    size_t cap, len;
    int bad;
} Check;
static void result(Check * k, int ok, const char * what) {
    const int n = snprintf(k->log + k->len, k->cap - k->len, "%s %s\n", ok ? "ok  " : "FAIL", what);
    k->len += n > 0 && (size_t) n < k->cap - k->len ? (size_t) n : 0;
    k->bad |= !ok;
}
static const void * take(Check * k, size_t n) {
    static const uint32_t none[N_EXPERT];
    const void * p = k->p;
    if ((size_t) (k->end - k->p) < n) return result(k, 0, "short file"), none;
    k->p += n;
    return p;
}
// 正解 want と比べたときの相対誤差 (全体)。worst: 行ごとに見たときの最大
static double relative(const float * x, const float * want, int rows, int n, double * worst) {
    double d = 0, a = 0;
    if (worst) *worst = 0;
    for (int r = 0; r < rows; r++) {
        double rd = 0, ra = 0;
        for (int i = r * n; i < (r + 1) * n; i++) rd += ((double) x[i] - want[i]) * ((double) x[i] - want[i]), ra += (double) want[i] * want[i];
        d += rd, a += ra;
        if (worst && sqrt(rd / ra) > *worst) *worst = sqrt(rd / ra);
    }
    return sqrt(d / a);
}
static int check_moe(const uint8_t * file, size_t size, uint8_t * vtcm, char * log, size_t cap) {
    static Route r;
    Check k = { file, file + size, log, cap, 0, 0 };
    const int32_t * h = take(&k, 12);
    const int T = h[0], G = groups_of(T);
    if (T < 1 || T > 256) return result(&k, 0, "unexpected number of tokens"), 1;
    enum { M4 = KD * KF * Q4T_BYTES, M8 = KD * KF * Q8T_BYTES };
    const float * xf = take(&k, 4 * D * T);
    Moe m;
    m.router = take(&k, 2 * D * N_EXPERT);
    m.shared_gate = take(&k, 4 * D);
    const int32_t * used = take(&k, 4 * N_EXPERT);
    const uint8_t * s = take(&k, 3 * M8);
    m.shared = (Expert) { s, s + M8, s + 2 * M8, D, FF, 1 };
    int first = -1, count = 0;
    for (int e = 0; e < N_EXPERT; e++) {
        m.expert[e] = used[e] ? take(&k, 3 * M4) : 0;
        if (used[e]) first = first < 0 ? e : first, count++;
    }
    const int32_t * id = take(&k, 4 * T * N_USED);
    const float *w = take(&k, 4 * T * (N_USED + 1)), *want = take(&k, 4 * D * T), *cpu = take(&k, 4 * D * T);
    if (k.bad) return 1;
    uint8_t *unit = vtcm, *act = unit + HTP_TILE, *work = act + (size_t) G * KD * HTP_TILE;
    hmx_unit_scale(unit);
    Q6_bias_mxmem2_A(unit);
    char line[200];

    // 重みを開く: 1つずつの計算と比べる
    float e4 = 0, e8 = 0, eb = 0;
    q4t_to_tiles(m.expert[first], work, KD);
    for (int i = 0; i < 32 * D; i += 7) {
        const int c = i / 32, o = i % 32;
        const uint8_t * p = m.expert[first] + c / 32 * Q4T_BYTES;
        const int q = p[c % 32 / 8 * 128 + o * 4 + c % 4];
        const hf * d = (const hf *) (p + 512 + o * 4);
        const float a = (float) d[0] * (c & 4 ? q >> 4 : q & 15) + (float) d[1], b = ((hf *) (work + c / 32 * HTP_TILE))[c % 32 / 2 * 64 + o * 2 + (c & 1)];
        e4 = fmaxf(e4, fabsf(a - b) / (fabsf((float) d[0]) + 1e-9f));
    }
    q8t_to_tiles(s, work, KD);
    for (int i = 0; i < 32 * D; i += 7) {
        const int c = i / 32, o = i % 32;
        const uint8_t * p = s + c / 32 * Q8T_BYTES;
        const float d = ((const hf *) (p + 1024))[o], a = d * (int8_t) p[c % 32 / 4 * 128 + o * 4 + c % 4];
        e8 = fmaxf(e8, fabsf(a - ((hf *) (work + c / 32 * HTP_TILE))[c % 32 / 2 * 64 + o * 2 + (c & 1)]) / (fabsf(d) + 1e-9f));
    }
    bf16_to_tiles(m.router + 96 * D, D, work, KD);
    for (int i = 0; i < 32 * D; i += 7) {
        const int c = i / 32, o = i % 32;
        union {
            uint32_t u;
            float f;
        } a = { (uint32_t) m.router[(96 + o) * D + c] << 16 };
        eb = fmaxf(eb, fabsf(a.f - ((hf *) (work + c / 32 * HTP_TILE))[c % 32 / 2 * 64 + o * 2 + (c & 1)]) / (fabsf(a.f) + 1e-4f));
    }
    snprintf(line, sizeof line, "weights: 4bit %.4f of a step, 8bit %.4f of a step, router %.5f relative, at most", e4, e8, eb);
    result(&k, e4 < 0.05f && e8 < 0.15f && eb < 0.002f, line);

    // silu: -40〜40
    const SiluTable silu = silu_table();
    float se = 0, sx = 0;
    for (int i = 0; i < 200; i++) {
        hf a[64] __attribute__((aligned(128))), b[64] __attribute__((aligned(128)));
        for (int j = 0; j < 64; j++) a[j] = (float) (i * 64 + j) / 160.0f - 40.0f;
        *(HVX_Vector *) b = Q6_Vhf_equals_Vqf16(silu_qf16(*(HVX_Vector *) a, &silu));
        for (int j = 0; j < 64; j++) {
            const float x = a[j], d = fabsf((float) b[j] - x / (1 + expf(-x))) / fmaxf(1, fabsf(x));
            if (d > se) se = d, sx = x;
        }
    }
    snprintf(line, sizeof line, "silu: at most %.6f off (relative above 1; at %.2f)", se, sx);
    result(&k, se < 0.003f, line);

    // 振り分け: 選んだ Expert と重み
    hf *x = memalign(128, 2 * D * T), *y = memalign(128, 2 * D * T);
    to_hf(xf, x, D * T);
    for (int g = 0; g < G; g++) gather_tiles(x + g * 32 * D, D, 0, min_i(32, T - g * 32), act + g * KD * HTP_TILE, KD);
    route(&m, x, act, T, &r, work);
    int other = 0, most = 0;
    float we = 0;
    int per[N_EXPERT] = { 0 };
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < N_USED; i++) {
            const int e = r.id[t * N_USED + i];
            int j = 0;
            while (j < N_USED && id[t * N_USED + j] != e) j++;
            if (++per[e] > most) most = per[e];
            if (j == N_USED) other++;
            else we = fmaxf(we, fabsf((float) r.w[t * N_USED + i] - w[t * (N_USED + 1) + j]));
            if (!m.expert[e] && e >= h[1] && e < h[2])
                m.expert[e] = m.expert[first];   // 僅差で違うものを選んだとき。重みが無いので別のもので代える (誤差に出る)
        }
        we = fmaxf(we, fabsf((float) r.shared[t] - w[t * (N_USED + 1) + N_USED]));
    }
    snprintf(line, sizeof line, "route: %d of %d choices differ, weights at most %.5f off", other, T * N_USED, we);
    result(&k, other <= T * N_USED / 100 && we < 0.005f, line);

    // 1層分の合算
    memset(y, 0, 2 * D * T);
    experts(&m, x, act, T, &r, h[1], h[2], y, work, &silu);
    float * out = memalign(128, 4 * D * T);
    if (!x || !y || !out) return result(&k, 0, "no memory"), 1;
    to_sf(y, out, D * T);
    double worst;
    const double n = relative(out, want, T, D, &worst), c = relative(cpu, want, T, D, 0);
    snprintf(line, sizeof line, "moe: %d tokens, %d experts (at most %d tokens each): relative error %.5f, worst token %.5f (the CPU kernels %.5f)", T, count,
        most, n, worst, c);
    result(&k, n <= c, line);
    free(x), free(y), free(out);
    return k.bad;
}
static int check_delta(const uint8_t * file, size_t size, uint8_t * vtcm, char * log, size_t cap) {
    static DeltaGate gate;
    Check k = { file, file + size, log, cap, 0, 0 };
    const int32_t * h = take(&k, 20);
    const int T = h[0], h0 = h[1], h1 = h[2], s0 = h[3], s1 = h[4], G = groups_of(T), W = (s1 - s0) * 32, H = 2 * (h1 - h0);
    if (T < 1 || T > DELTA_T) return result(&k, 0, "unexpected number of tokens"), 1;
    const float * xf = take(&k, 4 * D * T);
    Delta m;
    m.qkvz = take(&k, (GC + GVAL) / 32 * KD * Q4T_BYTES);
    m.out = take(&k, KD * KO * Q4T_BYTES);
    m.ba = take(&k, 2 * 2 * GV * D);
    m.conv = take(&k, 2 * 4 * GC);
    m.gnorm = take(&k, 4 * GD), m.dt = take(&k, 4 * GV), m.a = take(&k, 4 * GV);
    const hf *s = take(&k, 2 * GV * GD * GD), *hist = take(&k, 2 * 3 * GC);
    const float *beta = take(&k, 4 * T * GV), *dm = take(&k, 4 * T * GV);
    const float *want = take(&k, 4 * T * W), *cpu = take(&k, 4 * T * W), *want_s = take(&k, 4 * H * GD * GD), *cpu_s = take(&k, 4 * H * GD * GD);
    if (k.bad) return 1;
    uint8_t *unit = vtcm, *act = unit + HTP_TILE, *work = act + (size_t) G * KD * HTP_TILE;
    hf *x = memalign(128, 2 * D * T), *y = memalign(128, 2 * D * T), *state = memalign(128, 2 * GV * GD * GD), *past = memalign(128, 2 * 3 * GC);
    float * out = memalign(128, 4 * (T * W > H * GD * GD ? T * W : H * GD * GD));
    if (!x || !y || !state || !past || !out) return result(&k, 0, "no memory"), 1;
    memcpy(state, s, 2 * GV * GD * GD), memcpy(past, hist, 2 * 3 * GC);
    hmx_unit_scale(unit);
    Q6_bias_mxmem2_A(unit);
    to_hf(xf, x, D * T);
    for (int g = 0; g < G; g++) gather_tiles(x + g * 32 * D, D, 0, min_i(32, T - g * 32), act + g * KD * HTP_TILE, KD);
    const DeltaTable tab = delta_table();
    char line[200];

    float be = 0;   // sigmoid: -20〜20
    for (int i = 0; i < 100; i++) {
        hf a[64] __attribute__((aligned(128))), b[64] __attribute__((aligned(128)));
        for (int j = 0; j < 64; j++) a[j] = (float) (i * 64 + j) / 160.0f - 20.0f;
        *(HVX_Vector *) b = sigmoid_hf(*(HVX_Vector *) a, &tab.sig);
        for (int j = 0; j < 64; j++) be = fmaxf(be, fabsf((float) b[j] - 1 / (1 + expf(-(float) a[j]))));
    }
    snprintf(line, sizeof line, "sigmoid: at most %.6f off", be);
    result(&k, be < 0.001f, line);

    delta_net(&m, act, T, state, past, h0, h1, s0, s1, y, &gate, work, &tab);
    float bw = 0;
    double dd = 0, da = 0;
    for (int t = 0; t < T; t++)
        for (int v = 0; v < GV; v++) {
            bw = fmaxf(bw, fabsf(gate.beta[t / 32][v][t % 32] - beta[t * GV + v]));
            dd += ((double) gate.dm[t / 32][v][t % 32] - dm[t * GV + v]) * ((double) gate.dm[t / 32][v][t % 32] - dm[t * GV + v]),
                da += (double) dm[t * GV + v] * dm[t * GV + v];
        }
    snprintf(line, sizeof line, "gates: beta at most %.5f off, decay relative error %.5f", bw, sqrt(dd / da));
    result(&k, bw < 0.003f && sqrt(dd / da) < 0.005, line);
    double worst;
    for (int t = 0; t < T; t++) to_sf(y + t * D + s0 * 32, out + t * W, W);
    double n = relative(out, want, T, W, &worst), c = relative(cpu, want, T, W, 0);
    snprintf(line, sizeof line, "delta: %d tokens, %d of %d heads: relative error %.5f, worst token %.5f (the CPU kernels %.5f)", T, H, GV, n, worst, c);
    result(&k, n <= c, line);
    for (int i = 0; i < H; i++) to_sf(state + (size_t) (h0 + i / 2 + (i & 1) * GK) * GD * GD, out + (size_t) i * GD * GD, GD * GD);
    n = relative(out, want_s, H, GD * GD, &worst), c = relative(cpu_s, want_s, H, GD * GD, 0);
    snprintf(line, sizeof line, "delta: the state afterwards: relative error %.5f, worst head %.5f (the CPU kernels %.5f)", n, worst, c);
    result(&k, n <= c, line);
    free(x), free(y), free(state), free(past), free(out);
    return k.bad;
}
// file: htp_vectors や htp_vectors_delta が作ったファイルの中身。先頭の整数が種類。vtcm: 8MB。HMX を使えるようにしてから呼ぶ。合わなければ 1 を返す
static int htp_check(const uint8_t * file, size_t size, uint8_t * vtcm, char * log, size_t cap) {
    const int kind = size > 4 ? *(const int32_t *) file : -1;
    return kind == 0 ? check_moe(file + 4, size - 4, vtcm, log, cap) : kind == 1 ? check_delta(file + 4, size - 4, vtcm, log, cap) : 1;
}
