// 自作カーネルの照合。シミュレーター (tests/htp_sim.c) と実機 (tools/htp/device) で同じものを使う
#pragma once
#include "moe.h"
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
// file: htp_vectors が作ったファイルの中身。vtcm: 8MB。HMX を使えるようにしてから呼ぶ。合わなければ 1 を返す
static int htp_check(const uint8_t * file, size_t size, uint8_t * vtcm, char * log, size_t cap) {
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
    double n = 0, c = 0, a = 0, worst = 0;
    for (int t = 0; t < T; t++) {
        double tn = 0, ta = 0;
        for (int i = t * D; i < (t + 1) * D; i++) {
            const double e = out[i] - want[i], k = cpu[i] - want[i];
            tn += e * e, c += k * k, ta += (double) want[i] * want[i];
        }
        n += tn, a += ta;
        if (sqrt(tn / ta) > worst) worst = sqrt(tn / ta);
    }
    n = sqrt(n / a), c = sqrt(c / a);
    snprintf(line, sizeof line, "moe: %d tokens, %d experts (at most %d tokens each): relative error %.5f, worst token %.5f (the CPU kernels %.5f)", T, count,
        most, n, worst, c);
    result(&k, n <= c, line);
    free(x), free(y), free(out);
    return k.bad;
}
