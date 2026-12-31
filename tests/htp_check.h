// 自作カーネルの照合。シミュレーター (tests/htp_sim.c) と実機 (tools/htp/device) で同じものを使う
#pragma once
#include "htp_files.h"
#include "ngram.h"
#include "qsa.h"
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
typedef struct {   // htp_vectors の作ったファイル (FILE_MOE) の中身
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
    f->m.shared = (Expert) { s, s + M8, s + 2 * M8, D, 1 };
    for (int e = 0; e < N_EXPERT; e++) {
        f->m.expert[e] = used[e] ? take(k, 3 * M4) : 0;
        if (used[e]) f->first = f->first < 0 ? e : f->first, f->count++;
    }
    for (int e = f->e0; e < f->e1; e++)
        if (!used[e]) f->m.expert[e] = f->m.expert[f->first < 0 ? 0 : f->first];   // 僅差で違うものを選んだとき。重みが無いので別のもので代える (誤差に出る)
    f->id = take(k, 4 * T * N_USED);
    f->w = take(k, 4 * T * (N_USED + 1)), f->want = take(k, 4 * D * T), f->cpu = take(k, 4 * D * T);
}
// 大きいほうの誤差。fmaxf と違い、NaN が 1 つでもあれば NaN になり、上限との比較で不合格になる
static float worse(float worst, float d) { return worst != worst || d <= worst ? worst : d; }
static void route_result(Check * k, const MoeFile * f, const Route * r) {   // 振り分け: 選んだ Expert と重み
    int other = 0;
    float we = 0;
    for (int t = 0; t < f->T; t++) {
        const float * w = f->w + t * (N_USED + 1);
        for (int i = 0; i < N_USED; i++) {
            int j = 0;
            while (j < N_USED && f->id[t * N_USED + j] != r->id[t * N_USED + i]) j++;
            if (j == N_USED) other++;
            else we = worse(we, fabsf((float) r->w[t * N_USED + i] - w[j]));
        }
        we = worse(we, fabsf((float) r->shared[t] - w[N_USED]));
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
    uint8_t * raw = work + (KD + 2) * HTP_TILE;   // 下駄は、タイル2つおきに1ベクトルずつ、KD タイルの後ろに並ぶ
    memcpy(raw, f.m.expert[first], KD * Q4T_BYTES);
    q4t_scaled(raw, work, KD);
    for (int i = 0; i < 32 * D; i += 7) {
        const int c = i / 32, o = i % 32;
        const uint8_t * p = f.m.expert[first] + c / 32 * Q4T_BYTES;
        const int q = p[c % 32 / 8 * 128 + o * 4 + c % 4];
        const hf * d = (const hf *) (p + 512 + o * 4);
        const float a = (float) d[0] * (c & 4 ? q >> 4 : q & 15) + (float) d[1],
                    b = (float) ((hf *) (work + c / 32 * HTP_TILE))[c % 32 / 2 * 64 + o * 2 + (c & 1)]
            + (float) ((hf *) (work + KD * HTP_TILE))[c / 64 * 64 + o * 2 + (c / 32 & 1)];
        e4 = worse(e4, fabsf(a - b) / (fabsf((float) d[0]) + 1e-9f));
    }
    q8t_to_tiles(s, work, KD);
    for (int i = 0; i < 32 * D; i += 7) {
        const int c = i / 32, o = i % 32;
        const uint8_t * p = s + c / 32 * Q8T_BYTES;
        const float d = ((const hf *) (p + 1024))[o], a = d * (int8_t) p[c % 32 / 4 * 128 + o * 4 + c % 4];
        e8 = worse(e8, fabsf(a - ((hf *) (work + c / 32 * HTP_TILE))[c % 32 / 2 * 64 + o * 2 + (c & 1)]) / (fabsf(d) + 1e-9f));
    }
    bf16_to_tiles(f.m.router + 96 * D, D, work, KD);
    for (int i = 0; i < 32 * D; i += 7) {
        const int c = i / 32, o = i % 32;
        union {
            uint32_t u;
            float f;
        } a = { (uint32_t) f.m.router[(96 + o) * D + c] << 16 };
        eb = worse(eb, fabsf(a.f - ((hf *) (work + c / 32 * HTP_TILE))[c % 32 / 2 * 64 + o * 2 + (c & 1)]) / (fabsf(a.f) + 1e-4f));
    }
    snprintf(line, sizeof line, "weights: 4bit %.4f of a step, 8bit %.4f of a step, router %.5f relative, at most", e4, e8, eb);
    result(&k, e4 < 0.05f && e8 < 0.15f && eb < 0.002f, line);

    // silu: -40〜40
    const CurveTable silu = gate_table();
    float se = 0, sx = 0;
    for (int i = 0; i < 200; i++) {
        hf a[64] __attribute__((aligned(128))), b[64] __attribute__((aligned(128)));
        for (int j = 0; j < 64; j++) a[j] = (float) (i * 64 + j) / 160.0f - 40.0f;
        *(HVX_Vector *) b = Q6_Vhf_equals_Vqf16(silu_qf16(*(HVX_Vector *) a, &silu));
        for (int j = 0; j < 64; j++) {
            const float x = a[j], d = fabsf((float) b[j] - x / (1 + expf(-x))) / fmaxf(1, fabsf(x));
            if (!(d <= se) && se == se) se = d, sx = x;
        }
    }
    snprintf(line, sizeof line, "silu: at most %.6f off (relative above 1; at %.2f)", se, sx);
    result(&k, se < 0.003f, line);

    // 1層分
    hf *x = memalign(128, 2 * D * T), *y = memalign(128, 2 * D * T);
    float * out = memalign(128, 4 * D * T);
    if (!x || !y || !out) return result(&k, 0, "no memory"), 1;
    static Team team;
    memset(&team, 0, sizeof team);
    team.n = 1;
    to_hf(f.x, x, D * T);
    moe_net(&f.m, x, T, f.e0, f.e1, y, work, &r, &silu, &team, 0);
    route_result(&k, &f, &r.r);
    to_sf(y, out, D * T);
    double worst;
    const double n = relative(out, f.want, T, D, &worst), c = relative(f.cpu, f.want, T, D, 0);
    snprintf(line, sizeof line, "moe: %d tokens, %d experts: relative error %.5f, worst token %.5f (the CPU kernels %.5f)", T, f.count, n, worst, c);
    result(&k, n <= c, line);
    free(x), free(y), free(out);
    return k.bad;
}
typedef struct {   // htp_vectors_delta の作ったファイル (FILE_DELTA) の中身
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
            bw = worse(bw, fabsf(gate->beta[t / 32][v][t % 32] - f->beta[t * GV + v]));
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
    const Curves tab = curves();
    float be = 0, bg = 0;   // sigmoid: -20〜20
    for (int i = 0; i < 100; i++) {
        hf a[64] __attribute__((aligned(128))), b[64] __attribute__((aligned(128)));
        for (int j = 0; j < 64; j++) a[j] = (float) (i * 64 + j) / 160.0f - 20.0f;
        *(HVX_Vector *) b = sigmoid_hf(*(HVX_Vector *) a, &tab.sigmoid);
        for (int j = 0; j < 64; j++) be = worse(be, fabsf((float) b[j] - 1 / (1 + expf(-(float) a[j]))));
        *(HVX_Vector *) b = gate_hf(*(HVX_Vector *) a, &tab.gate);
        for (int j = 0; j < 64; j++) bg = worse(bg, fabsf((float) b[j] - 1 / (1 + expf(-(float) a[j]))));
    }
    char line[200];
    snprintf(line, sizeof line, "sigmoid: at most %.6f off, in integers %.6f", be, bg);
    result(&k, be < 0.001f && bg < 0.001f, line);
    memset(&team, 0, sizeof team);
    team.n = 1;
    delta_net(&f.m, x, f.T, state, past, f.h0, f.h1, f.s0, f.s1, y, &gate, vtcm + HTP_TILE, &tab, &team, 0);
    delta_result(&k, &f, &gate, y, state);
    free(x), free(y), free(state), free(past);
    return k.bad;
}
typedef struct {   // htp_vectors_qsa の作ったファイル (FILE_QSA) の中身
    int P, T, h0, h1, s0, s1;
    const float *x, *rot, *ip, *ring, *want, *cpu, *right[2];   // right: K、V、検索キーの正解と CPU の値
    const uint8_t *k, *v;
    const uint32_t * sel;
    Qsa m;
} QsaFile;
static void qsa_file(Check * k, QsaFile * f) {
    const int32_t * h = take(k, 28);
    f->P = h[0], f->T = h[1], f->h0 = h[2], f->h1 = h[3], f->s0 = h[4], f->s1 = h[5];
    const int T = f->T, N = f->P + T, W = (f->s1 - f->s0) * 32, blocks = N / 4 - f->P / 4;
    if (T < 1 || T > QT || f->P < 0) {
        result(k, 0, "unexpected number of tokens");
        return;
    }
    enum { S8 = KD * Q8T_BYTES };
    f->x = take(k, 4 * D * T);
    f->m.q = take(k, 256 * S8), f->m.o = take(k, KD * QH * QB * Q8T_BYTES), f->m.k = take(k, 16 * S8), f->m.v = take(k, 16 * S8);
    f->m.ik = take(k, 2 * QID * D), f->m.iq = take(k, 2 * QIH * QID * D);
    f->m.kn = take(k, 1024), f->m.qn = take(k, 1024), f->m.ikn = take(k, 512), f->m.iqn = take(k, 512);
    f->rot = take(k, 4 * 64 * (3 + T));
    f->k = take(k, 2 * (size_t) N * QROW), f->v = take(k, 2 * (size_t) N * QROW), f->ip = take(k, N / 4 * 4 * QID), f->ring = take(k, QRING * 4 * QID);
    f->want = take(k, 4 * T * W), f->cpu = take(k, 4 * T * W);
    for (int i = 0; i < 2; i++) f->right[i] = take(k, 4 * (4 * T * 256 + blocks * QID));
    f->sel = take(k, 4 * T * ((N / 4 + 31) / 32));
}
static void qsa_free(QsaState * s) {
    for (int i = 0; s->seg && s->seg[i]; i++) free(s->seg[i]);
    free((void *) s->seg), free(s->ring);
    *s = (QsaState) { 0, 0 };
}
static QsaState qsa_state(const QsaFile * f) {   // 書き込む先の写し。メモリが足りなければ seg は 0
    const int N = f->P + f->T, segs = (N + QSEG - 1) / QSEG;
    uint8_t ** seg = calloc(segs + 1, sizeof *seg);
    QsaState s = { seg, memalign(128, QRING * 4 * QID) };
    int ok = seg && s.ring;
    for (int i = 0; ok && i < segs; i++) ok = (seg[i] = memalign(128, (size_t) QSEG * (4 * QROW + 128))) != 0;
    if (!ok) return qsa_free(&s), s;
    for (int a = 0, n; a < N; a += n) {
        n = min_i(QSEG, N - a);
        for (int k = 0; k < 2 * QKV; k++)
            memcpy(kv_at(&s, k / QKV, k % QKV, a), (k < QKV ? f->k : f->v) + ((size_t) (k % QKV) * N + a) * QROW, (size_t) n * QROW);
        memcpy(ip_at(&s, a / 4), f->ip + (size_t) (a / 4) * QID, (size_t) (n / 4) * 4 * QID);
    }
    memcpy(s.ring, f->ring, QRING * 4 * QID);
    return s;
}
static void qsa_result(Check * k, const QsaFile * f, const QsaWork * w, const hf * y, const QsaState * st) {
    const int T = f->T, P = f->P, W = (f->s1 - f->s0) * 32, blocks = (P + T) / 4 - P / 4, words = ((P + T) / 4 + 31) / 32;
    char line[200];
    static float r[QT * 256];
    const char * name[3] = { "K", "V", "search keys" };
    for (int i = 0; i < 3; i++) {
        double d = 0, a = 0, c = 0;
        for (int h = 0; h < (i < 2 ? 2 : 1); h++) {
            const int rows = i < 2 ? T : blocks, n = i < 2 ? 256 : QID;
            const float *want = f->right[0] + (i < 2 ? (i * 2 + h) * T * 256 : 4 * T * 256), *cpu = f->right[1] + (want - f->right[0]);
            for (int t = 0; t < rows; t++)
                for (int j = 0; j < n; j++) {
                    const uint8_t * p = kv_at(st, i == 1, h, P + t);
                    hf s = 0;
                    if (i < 2) memcpy(&s, p + 256 + j / 32 * 2, 2);
                    const double x = i < 2 ? (float) s * (int8_t) p[j] : ip_at(st, P / 4 + t)[j], y0 = want[t * n + j], z = cpu[t * n + j];
                    d += (x - y0) * (x - y0), a += y0 * y0, c += (z - y0) * (z - y0);
                }
        }
        if (a == 0) continue;
        snprintf(line, sizeof line, "%s: relative error %.5f (the CPU kernels %.5f)", name[i], sqrt(d / a), sqrt(c / a));
        result(k, sqrt(d / a) <= (i < 2 ? 1.02 * sqrt(c / a) : 0.002), line);
    }
    int other = 0, chosen = 0;
    for (int t = 0; t < T; t++) {
        const int n = (P + t + 1) / 4;
        if (n <= QTOP) continue;
        for (int b = 0; b < n; b++) {
            const int want = f->sel[t * words + b / 32] >> b % 32 & 1, have = w->sel[(size_t) t * w->stride + b / 32] >> b % 32 & 1;
            other += want && !have, chosen += have;
        }
        if (chosen % QTOP) break;
    }
    snprintf(line, sizeof line, "selection: %d of %d blocks differ, %d in all", other, chosen, w->n_cells);
    result(k, chosen % QTOP == 0 && other <= chosen / 100, line);
    float * out = r;
    if (T * W > QT * 256 && !(out = memalign(128, 4 * T * W))) return result(k, 0, "no memory");
    double worst;
    for (int t = 0; t < T; t++) to_sf(y + t * D + f->s0 * 32, out + t * W, W);
    const double n = relative(out, f->want, T, W, &worst), c = relative(f->cpu, f->want, T, W, 0);
    snprintf(
        line, sizeof line, "qsa: %d tokens after %d, %d heads: relative error %.5f, worst token %.5f (the CPU kernels %.5f)", T, P, f->h1 - f->h0, n, worst, c);
    result(k, n <= 1.5 * c, line);
    if (out != r) free(out);
}
static int check_qsa(const uint8_t * file, size_t size, uint8_t * vtcm, char * log, size_t cap) {
    static QsaFile f;
    static QsaWork w;
    static Team team;
    Check k = { file, file + size, log, cap, 0, 0 };
    qsa_file(&k, &f);
    if (k.bad) return 1;
    QsaState s = qsa_state(&f);
    hf *x = memalign(128, 2 * D * f.T), *y = memalign(128, 2 * D * f.T);
    void * room = memalign(128, qsa_room(f.P + f.T));
    if (!x || !y || !room || !s.seg) return result(&k, 0, "no memory"), 1;
    qsa_work(&w, room, f.P + f.T);
    hmx_unit_scale(vtcm);
    Q6_bias_mxmem2_A(vtcm);
    to_hf(f.x, x, D * f.T);
    float worst = 0;   // exp64: -12〜0
    for (int i = 0; i < 100; i++) {
        hf a[64] __attribute__((aligned(128))), b[64] __attribute__((aligned(128)));
        for (int j = 0; j < 64; j++) a[j] = (hf) (-(float) (i * 64 + j) / 533.0f);
        *(HVX_Vector *) b = exp64(*(HVX_Vector *) a);
        for (int j = 0; j < 64; j++) worst = worse(worst, fabsf((float) b[j] / 64 / expf(a[j]) - 1));
    }
    char line[200];
    snprintf(line, sizeof line, "exp: relative error at most %.5f", worst);
    result(&k, worst < 0.02f, line);
    const Curves tab = curves();
    memset(&team, 0, sizeof team);
    team.n = 1;
    qsa_net(&f.m, x, f.rot, f.P, f.T, &s, f.h0, f.h1, f.s0, f.s1, y, &w, vtcm + HTP_TILE, &tab, &team, 0);
    qsa_result(&k, &f, &w, y, &s);
    qsa_free(&s), free(x), free(y), free(room);
    return k.bad;
}
typedef struct {   // htp_vectors_hc の作ったファイル (FILE_HC) の中身
    int T, c0, c1;
    const float *res, *y, *add, *after, *want, *cpu, *inj, *cpu_inj;
    Hc m;
} HcFile;
static void hc_file(Check * k, HcFile * f) {
    const int32_t * h = take(k, 28);
    f->T = h[0], f->c0 = h[1], f->c1 = h[2];
    const int T = f->T, W = (f->c1 - f->c0) * 64;
    if (T < 1 || T > HT) {
        result(k, 0, "unexpected number of tokens");
        return;
    }
    f->res = take(k, 4 * HS * D * T), f->y = take(k, 4 * D * T), f->add = take(k, 4 * HS * T), f->m.norm = take(k, 4 * HS * D);
    f->m.down = take(k, HR * HS * HC_STRIP), f->m.inj = take(k, HN * 136), f->m.up = take(k, HN * HR * Q8T_BYTES);
    f->after = take(k, 4 * HS * D * T), f->want = take(k, 4 * T * W), f->cpu = take(k, 4 * T * W), f->inj = take(k, 4 * HS * T),
    f->cpu_inj = take(k, 4 * HS * T);
}
static void hc_result(Check * k, const HcFile * f, const hf * res, const hf * x, const hf * inj) {
    const int T = f->T, W = (f->c1 - f->c0) * 64;
    char line[200];
    static float r[HT * D] __attribute__((aligned(128)));
    double d = 0, a = 0, worst;
    for (int t = 0; t < T * HS; t++) {
        to_sf(res + t * D, r, D);
        for (int i = 0; i < D; i++) {
            const double w = f->after[t * D + i];
            d += (r[i] - w) * (r[i] - w), a += w * w;
        }
    }
    snprintf(line, sizeof line, "residual after adding: relative error %.5f", sqrt(d / a));
    result(k, sqrt(d / a) < 0.0005, line);
    for (int t = 0; t < T * HS; t++) r[t] = (float) inj[t];
    double n = relative(r, f->inj, T, HS, 0), c = relative(f->cpu_inj, f->inj, T, HS, 0);
    snprintf(line, sizeof line, "strengths: relative error %.5f (the CPU kernels %.5f)", n, c);
    result(k, n <= c, line);
    for (int t = 0; t < T; t++) to_sf(x + t * D + f->c0 * 64, r + t * W, W);
    n = relative(r, f->want, T, W, &worst), c = relative(f->cpu, f->want, T, W, 0);
    snprintf(line, sizeof line, "hc: %d tokens, columns %d to %d: relative error %.5f, worst token %.5f (the CPU kernels %.5f)", T, f->c0 * 64, f->c1 * 64, n,
        worst, c);
    result(k, n <= c, line);
}
static int check_hc(const uint8_t * file, size_t size, uint8_t * vtcm, char * log, size_t cap) {
    static HcFile f;
    static Team team;
    Check k = { file, file + size, log, cap, 0, 0 };
    hc_file(&k, &f);
    if (k.bad) return 1;
    const int T = f.T;
    hf *res = memalign(128, 2 * HS * D * T), *y = memalign(128, 2 * D * T), *x = memalign(128, 2 * D * T), *inj = memalign(128, 2 * HS * T);
    if (!res || !y || !x || !inj) return result(&k, 0, "no memory"), 1;
    hmx_unit_scale(vtcm);
    Q6_bias_mxmem2_A(vtcm);
    to_hf(f.res, res, HS * D * T), to_hf(f.y, y, D * T);
    for (int i = 0; i < HS * T; i++) inj[i] = (hf) f.add[i];
    const Curves tab = curves();
    memset(&team, 0, sizeof team);
    team.n = 1;
    hc_net(&f.m, res, T, y, inj, f.c0, f.c1, x, vtcm + HTP_TILE, &tab, &team, 0);
    hc_result(&k, &f, res, x, inj);
    free(res), free(y), free(x), free(inj);
    return k.bad;
}
static int check_ngram(const uint8_t * file, size_t size, uint8_t * vtcm, char * log, size_t cap) {   // htp_vectors_ngram の作ったファイル (FILE_NGRAM)
    static Team team;
    Check k = { file, file + size, log, cap, 0, 0 };
    enum { N = HS * D };
    const int32_t * h = take(&k, 28);
    const int P = h[0], T = h[1], s0 = h[2], s1 = h[3];
    const float *e = take(&k, 4 * D * T), *res = take(&k, 4 * N * T);
    Ngram m;
    m.key = take(&k, NK * HC_STRIP), m.value = take(&k, KD * HC_STRIP), m.nk = take(&k, 4 * N), m.nq = take(&k, 4 * N), m.nc = take(&k, 4 * N),
    m.conv = take(&k, 8 * N);
    const float *ring = take(&k, NRING * 4 * N), *want = take(&k, 4 * N * T), *cpu = take(&k, 4 * N * T), *last = take(&k, 4 * N);
    if (k.bad) return 1;
    hf *x = memalign(128, 2 * D * T), *r = memalign(128, 2 * N * T), *past = memalign(128, 2 * N * (NBACK + T)), *inj = memalign(128, 2 * HS * T);
    float *now = memalign(128, NRING * 4 * N), *o = memalign(128, 4 * N);
    if (!x || !r || !past || !inj || !now || !o) return result(&k, 0, "no memory"), 1;
    memcpy(now, ring, NRING * 4 * N);
    to_hf(e, x, D * T);
    // 先に足す y には e を、強さは 1/4 を使い、足すと本物の残差になる値を渡す
    for (int t = 0; t < T * HS; t++) {
        inj[t] = (hf) 0.25f;
        for (int i = 0; i < D; i++) o[i] = res[t * D + i] - 0.25f * (float) x[t / HS * D + i];
        to_hf(o, r + t * D, D);
    }
    hmx_unit_scale(vtcm);
    Q6_bias_mxmem2_A(vtcm);
    const Curves tab = curves();
    memset(&team, 0, sizeof team);
    team.n = 1;
    ngram_net(&m, x, r, P, T, x, inj, now, s0, s1, past, vtcm + HTP_TILE, &tab, &team, 0);
    double d = 0, c = 0, a = 0, l = 0, la = 0;
    for (int t = 0; t < T; t++)
        for (int s = s0; s < s1; s++) {
            const size_t at = ((size_t) t * HS + s) * D;
            to_sf(r + at, o, D);
            for (int i = 0; i < D; i++) {   // 足した分に対する誤差
                const double w = want[at + i], added = w - res[at + i];
                d += (o[i] - w) * (o[i] - w), c += (cpu[at + i] - w) * (cpu[at + i] - w), a += added * added;
                if (t == T - 1) l += pow(now[(size_t) ((P + t) % NRING) * N + s * D + i] - last[s * D + i], 2), la += pow(last[s * D + i], 2);
            }
        }
    char line[200];
    snprintf(line, sizeof line, "n-gram history: relative error %.5f", sqrt(l / la));
    result(&k, sqrt(l / la) < 0.005, line);
    snprintf(line, sizeof line, "n-gram: %d tokens after %d, residuals %d to %d: error relative to what is added %.5f (the CPU kernels %.5f)", T, P, s0, s1,
        sqrt(d / a), sqrt(c / a));
    result(&k, sqrt(d / a) < 0.005, line);   // 入力が 4bit の表の値なので、CPU の 8bit の計算にはほとんど誤差が無い。CPU とは比べない
    free(x), free(r), free(past), free(inj), free(now), free(o);
    return k.bad;
}
// file: htp_vectors と htp_vectors_* が作ったファイルの中身。先頭の整数が種類。vtcm: 8MB。HMX を使えるようにしてから呼ぶ。合わなければ 1 を返す
static int htp_check(const uint8_t * file, size_t size, uint8_t * vtcm, char * log, size_t cap) {
    const int kind = size > 4 ? *(const int32_t *) file : -1;
    return kind == FILE_MOE  ? check_moe(file + 4, size - 4, vtcm, log, cap)
        : kind == FILE_DELTA ? check_delta(file + 4, size - 4, vtcm, log, cap)
        : kind == FILE_QSA   ? check_qsa(file + 4, size - 4, vtcm, log, cap)
        : kind == FILE_HC    ? check_hc(file + 4, size - 4, vtcm, log, cap)
        : kind == FILE_NGRAM ? check_ngram(file + 4, size - 4, vtcm, log, cap)
                             : 1;
}
