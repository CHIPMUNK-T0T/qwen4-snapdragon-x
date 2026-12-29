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
typedef struct {   // htp_vectors の作ったファイル (種類 0) の中身
    int T, e0, e1, first, count;   // first: 重みがある最初の Expert、count: その数
    const float *x, *w, *want, *cpu;
    const int32_t * id;
    Moe m;
} MoeFile;
static void moe_file(Check * k, MoeFile * f) {
    enum { M4 = KD * KF * Q4T_BYTES, M8 = KD * KF * Q8T_BYTES };
    const int32_t * h = take(k, 12);
    f->T = h[0], f->e0 = h[1], f->e1 = h[2], f->first = -1, f->count = 0;
    const int T = f->T;
    if (T < 1 || T > T_MAX) {
        result(k, 0, "unexpected number of tokens");
        return;
    }
    f->x = take(k, 4 * D * T);
    f->m.router = take(k, 2 * D * N_EXPERT);
    f->m.shared_gate = take(k, 4 * D);
    const int32_t * used = take(k, 4 * N_EXPERT);
    const uint8_t * s = take(k, 3 * M8);
    f->m.shared = (Expert) { s, s + M8, s + 2 * M8, D, FF, 1 };
    for (int e = 0; e < N_EXPERT; e++) {
        f->m.expert[e] = used[e] ? take(k, 3 * M4) : 0;
        if (used[e]) f->first = f->first < 0 ? e : f->first, f->count++;
    }
    for (int e = f->e0; e < f->e1; e++)
        if (!used[e]) f->m.expert[e] = f->m.expert[f->first < 0 ? 0 : f->first];   // 僅差で違うものを選んだとき。重みが無いので別のもので代える (誤差に出る)
    f->id = take(k, 4 * T * N_USED);
    f->w = take(k, 4 * T * (N_USED + 1)), f->want = take(k, 4 * D * T), f->cpu = take(k, 4 * D * T);
}
static void route_result(Check * k, const MoeFile * f, const Route * r) {   // 振り分け: 選んだ Expert と重み
    int other = 0;
    float we = 0;
    for (int t = 0; t < f->T; t++) {
        const float * w = f->w + t * (N_USED + 1);
        for (int i = 0; i < N_USED; i++) {
            int j = 0;
            while (j < N_USED && f->id[t * N_USED + j] != r->id[t * N_USED + i]) j++;
            if (j == N_USED) other++;
            else we = fmaxf(we, fabsf((float) r->w[t * N_USED + i] - w[j]));
        }
        we = fmaxf(we, fabsf((float) r->shared[t] - w[N_USED]));
    }
    char line[200];
    snprintf(line, sizeof line, "route: %d of %d choices differ, weights at most %.5f off", other, f->T * N_USED, we);
    result(k, other <= f->T * N_USED / 100 && we < 0.005f, line);
}
static int check_moe(const uint8_t * file, size_t size, uint8_t * vtcm, char * log, size_t cap) {
    static MoeWork r;
    static MoeFile f;
    Check k = { file, file + size, log, cap, 0, 0 };
    moe_file(&k, &f);
    if (k.bad) return 1;
    const int T = f.T, first = f.first;
    const uint8_t * s = f.m.shared.gate;
    uint8_t *unit = vtcm, *work = unit + HTP_TILE;
    hmx_unit_scale(unit);
    Q6_bias_mxmem2_A(unit);
    char line[200];

    // 重みを開く: 1つずつの計算と比べる
    float e4 = 0, e8 = 0, eb = 0;
    q4t_to_tiles(f.m.expert[first], work, KD);
    for (int i = 0; i < 32 * D; i += 7) {
        const int c = i / 32, o = i % 32;
        const uint8_t * p = f.m.expert[first] + c / 32 * Q4T_BYTES;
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
    bf16_to_tiles(f.m.router + 96 * D, D, work, KD);
    for (int i = 0; i < 32 * D; i += 7) {
        const int c = i / 32, o = i % 32;
        union {
            uint32_t u;
            float f;
        } a = { (uint32_t) f.m.router[(96 + o) * D + c] << 16 };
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

    // 1層分
    hf *x = memalign(128, 2 * D * T), *y = memalign(128, 2 * D * T);
    static Team team;
    memset(&team, 0, sizeof team);
    team.n = 1;
    to_hf(f.x, x, D * T);
    moe_net(&f.m, x, T, f.e0, f.e1, y, work, &r, &silu, &team, 0);
    route_result(&k, &f, &r.r);
    float * out = memalign(128, 4 * D * T);
    if (!x || !y || !out) return result(&k, 0, "no memory"), 1;
    to_sf(y, out, D * T);
    double worst;
    const double n = relative(out, f.want, T, D, &worst), c = relative(f.cpu, f.want, T, D, 0);
    snprintf(line, sizeof line, "moe: %d tokens, %d experts: relative error %.5f, worst token %.5f (the CPU kernels %.5f)", T, f.count, n, worst, c);
    result(&k, n <= c, line);
    free(x), free(y), free(out);
    return k.bad;
}
typedef struct {   // htp_vectors_delta の作ったファイル (種類 1) の中身
    int T, h0, h1, s0, s1;
    const float *x, *beta, *dm, *want, *cpu, *want_s, *cpu_s;
    const hf *state, *hist;
    Delta m;
} DeltaFile;
static void delta_file(Check * k, DeltaFile * f) {
    const int32_t * h = take(k, 20);
    f->T = h[0], f->h0 = h[1], f->h1 = h[2], f->s0 = h[3], f->s1 = h[4];
    if (f->T < 1 || f->T > DELTA_T) {
        result(k, 0, "unexpected number of tokens");
        return;
    }
    const int T = f->T, W = (f->s1 - f->s0) * 32, H = 2 * (f->h1 - f->h0);
    f->x = take(k, 4 * D * T);
    f->m.qkvz = take(k, (GC + GVAL) / 32 * STRIP), f->m.out = take(k, KD * KO * Q4T_BYTES), f->m.ba = take(k, 2 * 2 * GV * D), f->m.conv = take(k, 2 * 4 * GC);
    f->m.gnorm = take(k, 4 * GD), f->m.dt = take(k, 4 * GV), f->m.a = take(k, 4 * GV);
    f->state = take(k, 2 * GV * GD * GD), f->hist = take(k, 2 * 3 * GC);
    f->beta = take(k, 4 * T * GV), f->dm = take(k, 4 * T * GV);
    f->want = take(k, 4 * T * W), f->cpu = take(k, 4 * T * W), f->want_s = take(k, 4 * H * GD * GD), f->cpu_s = take(k, 4 * H * GD * GD);
}
static void delta_result(Check * k, const DeltaFile * f, const DeltaGate * gate, const hf * y, const hf * state) {
    const int T = f->T, W = (f->s1 - f->s0) * 32, H = 2 * (f->h1 - f->h0);
    char line[200];
    float bw = 0;
    double dd = 0, da = 0;
    for (int t = 0; t < T; t++)
        for (int v = 0; v < GV; v++) {
            const double want = f->dm[t * GV + v], d = gate->dm[t / 32][v][t % 32] - want;
            bw = fmaxf(bw, fabsf(gate->beta[t / 32][v][t % 32] - f->beta[t * GV + v]));
            dd += d * d, da += want * want;
        }
    snprintf(line, sizeof line, "gates: beta at most %.5f off, decay relative error %.5f", bw, sqrt(dd / da));
    result(k, bw < 0.003f && sqrt(dd / da) < 0.005, line);
    float * out = memalign(128, 4 * (T * W > H * GD * GD ? T * W : H * GD * GD));
    if (!out) {
        result(k, 0, "no memory");
        return;
    }
    double worst;
    for (int t = 0; t < T; t++) to_sf(y + t * D + f->s0 * 32, out + t * W, W);
    double n = relative(out, f->want, T, W, &worst), c = relative(f->cpu, f->want, T, W, 0);
    snprintf(line, sizeof line, "delta: %d tokens, %d of %d heads: relative error %.5f, worst token %.5f (the CPU kernels %.5f)", T, H, GV, n, worst, c);
    result(k, n <= c, line);
    for (int i = 0; i < H; i++) to_sf(state + (size_t) (f->h0 + i / 2 + (i & 1) * GK) * GD * GD, out + (size_t) i * GD * GD, GD * GD);
    n = relative(out, f->want_s, H, GD * GD, &worst), c = relative(f->cpu_s, f->want_s, H, GD * GD, 0);
    snprintf(line, sizeof line, "delta: the state afterwards: relative error %.5f, worst head %.5f (the CPU kernels %.5f)", n, worst, c);
    result(k, n <= c, line);
    free(out);
}
static int check_delta(const uint8_t * file, size_t size, uint8_t * vtcm, char * log, size_t cap) {
    static DeltaGate gate;
    static DeltaFile f;
    static Team team;
    Check k = { file, file + size, log, cap, 0, 0 };
    delta_file(&k, &f);
    if (k.bad) return 1;
    hf *x = memalign(128, 2 * D * f.T), *y = memalign(128, 2 * D * f.T), *state = memalign(128, 2 * GV * GD * GD), *past = memalign(128, 2 * 3 * GC);
    if (!x || !y || !state || !past) return result(&k, 0, "no memory"), 1;
    memcpy(state, f.state, 2 * GV * GD * GD), memcpy(past, f.hist, 2 * 3 * GC);
    hmx_unit_scale(vtcm);
    Q6_bias_mxmem2_A(vtcm);
    to_hf(f.x, x, D * f.T);
    const DeltaTable tab = delta_table();
    float be = 0;   // sigmoid: -20〜20
    for (int i = 0; i < 100; i++) {
        hf a[64] __attribute__((aligned(128))), b[64] __attribute__((aligned(128)));
        for (int j = 0; j < 64; j++) a[j] = (float) (i * 64 + j) / 160.0f - 20.0f;
        *(HVX_Vector *) b = sigmoid_hf(*(HVX_Vector *) a, &tab.sig);
        for (int j = 0; j < 64; j++) be = fmaxf(be, fabsf((float) b[j] - 1 / (1 + expf(-(float) a[j]))));
    }
    char line[200];
    snprintf(line, sizeof line, "sigmoid: at most %.6f off", be);
    result(&k, be < 0.001f, line);
    memset(&team, 0, sizeof team);
    team.n = 1;
    delta_net(&f.m, x, f.T, state, past, f.h0, f.h1, f.s0, f.s1, y, &gate, vtcm + HTP_TILE, &tab, &team, 0);
    delta_result(&k, &f, &gate, y, state);
    free(x), free(y), free(state), free(past);
    return k.bad;
}
// file: htp_vectors や htp_vectors_delta が作ったファイルの中身。先頭の整数が種類。vtcm: 8MB。HMX を使えるようにしてから呼ぶ。合わなければ 1 を返す
static int htp_check(const uint8_t * file, size_t size, uint8_t * vtcm, char * log, size_t cap) {
    const int kind = size > 4 ? *(const int32_t *) file : -1;
    return kind == 0 ? check_moe(file + 4, size - 4, vtcm, log, cap) : kind == 1 ? check_delta(file + 4, size - 4, vtcm, log, cap) : 1;
}
