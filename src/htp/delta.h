// NPU の Gated DeltaNet 1層分。状態は CPU と同じ並び (ヘッドごとに [値の番号 128][鍵の番号 128]、fp16) のまま読み書きする
// 1組のヘッドについて、重みを開いて HMX で全トークン分を計算し、畳み込みと正規化をしてから、状態を 32トークンずつまとめて進める
//
// 式は、トークン t ごとに  e = (val - (1+dm) S k) beta、S = (1+dm) S + e k'、出力 = S q。32トークンの初めの状態を S0、減衰の積を D[t]、
// R[t][u] = D[t] / D[u] とすると、途中の状態を作らずに済む:
//   e[t] = (val[t] - D[t] S0 k[t] - Σ(u<t) R[t][u] (k[u]・k[t]) e[u]) beta[t]
//   出力[t] = D[t] S0 q[t] + Σ(u<=t) R[t][u] (k[u]・q[t]) e[u]
//   S = S0 + (S0 (D-1) + Σ R[31][u] e[u] k[u]')
// S0 k、S0 q、k・k、k・q、出力の Σ、S の Σ は HMX、e だけを HVX で順に解く。S を書き換えるのは 32トークンに1回なので、丸めも1回で済む
#pragma once
#include "moe.h"

// DELTA_T: 一度に計算するトークン数の上限。GC: 畳み込む値 (q、k、v) の数。その後ろに、出力に掛ける z が続く
enum { GD = 128, GK = 16, GV = 32, GQ = GD * GK, GVAL = GD * GV, GC = 2 * GQ + GVAL, GT = GD / 32, KO = GVAL / 32, DELTA_T = 256 };
typedef struct {
    const uint8_t *qkvz, *out;   // Q4_T。D → GC + GVAL、GVAL → D
    const uint16_t * ba;   // BF16 [2 * GV][D]
    const hf * conv;   // [4][GC]。古い順
    const float *gnorm, *dt, *a;
} Delta;
typedef struct {
    float beta[DELTA_T / 32][GV][32], dm[DELTA_T / 32][GV][32];   // [32トークンの組][ヘッド][トークン]。dm = 減衰 - 1
} DeltaGate;
typedef struct {
    SiluTable silu, sig, soft;
} DeltaTable;

// sigmoid(-a) の近似。区切り方は silu_coef と同じ
static const uint16_t sigmoid_coef[3][32] = {
    { 0x3800, 0x360a, 0x344e, 0x31d6, 0x2fa1, 0x2cdb, 0x2a12, 0x2781, 0x249b, 0x21a0, 0x1edb, 0x1c2b, 0x1911, 0x1626, 0x1377, 0x1087, 0x0d7f, 0x0aab, 0x080b,
        0x04e8, 0x02fa, 0x01ce, 0x0118, 0x00aa, 0x0067, 0x003f, 0x0026, 0x0017, 0x000e, 0x0008, 0x0005, 0x0003 },
    { 0xb004, 0xaf7f, 0xae48, 0xacc7, 0xaabd, 0xa882, 0xa5d1, 0xa355, 0xa08e, 0x9d9b, 0x9adc, 0x982f, 0x9517, 0x9230, 0x8f84, 0x8c90, 0x8989, 0x86b7, 0x8413,
        0x8279, 0x8180, 0x80e9, 0x808d, 0x8056, 0x8034, 0x8020, 0x8013, 0x800c, 0x8007, 0x8004, 0x8003, 0x8002 },
    { 0x1859, 0x1f61, 0x21ca, 0x2208, 0x2117, 0x1f91, 0x1d34, 0x1ad2, 0x1856, 0x156a, 0x12ae, 0x1018, 0x0d00, 0x0a17, 0x0767, 0x047f, 0x02bb, 0x01a8, 0x0101,
        0x009c, 0x005f, 0x0039, 0x0023, 0x0015, 0x000d, 0x0008, 0x0005, 0x0003, 0x0002, 0x0001, 0x0001, 0x0000 },
};
// log(1 + exp(-a)) の近似
static const uint16_t softplus_coef[3][32] = {
    { 0x398c, 0x3796, 0x3503, 0x3272, 0x3010, 0x2d0d, 0x2a38, 0x279e, 0x24a6, 0x21a8, 0x1ee1, 0x1c2d, 0x1912, 0x1628, 0x1378, 0x1088, 0x0d7f, 0x0aab, 0x080b,
        0x04e8, 0x02fa, 0x01ce, 0x0118, 0x00aa, 0x0067, 0x003f, 0x0026, 0x0017, 0x000e, 0x0008, 0x0005, 0x0003 },
    { 0xb400, 0xb20c, 0xb050, 0xaddc, 0xabab, 0xa8e2, 0xa61c, 0xa38f, 0xa0a3, 0x9dab, 0x9ae8, 0x9833, 0x951a, 0x9232, 0x8f85, 0x8c90, 0x8989, 0x86b8, 0x8413,
        0x8279, 0x8180, 0x80e9, 0x808d, 0x8056, 0x8034, 0x8020, 0x8013, 0x800c, 0x8007, 0x8004, 0x8003, 0x8002 },
    { 0x27f5, 0x277d, 0x2643, 0x24bf, 0x22af, 0x2076, 0x1dc0, 0x1b3f, 0x187f, 0x1589, 0x12c6, 0x1021, 0x0d06, 0x0a1c, 0x076b, 0x0481, 0x02bb, 0x01a8, 0x0101,
        0x009c, 0x005f, 0x0039, 0x0023, 0x0015, 0x000d, 0x0008, 0x0005, 0x0003, 0x0002, 0x0001, 0x0001, 0x0000 },
};
static inline DeltaTable delta_table(void) { return (DeltaTable) { silu_table(), curve_table(sigmoid_coef, 0), curve_table(softplus_coef, 0) }; }
// ---- 合計と型の変換 ----
#define SF(q) Q6_Vsf_equals_Vqf32(q)
#define ADDQ(a, b) Q6_Vqf32_vadd_Vqf32Vqf32(a, b)
static inline HVX_Vector splat_sf(float x) {
    int32_t i;
    memcpy(&i, &x, 4);
    return Q6_V_vsplat_R(i);
}
static inline HVX_Vector splat_hf(float f) {
    const hf x = (hf) f;
    int16_t i;
    memcpy(&i, &x, 2);
    return Q6_Vh_vsplat_R(i);
}
static inline HVX_Vector pair_sum(HVX_Vector a, HVX_Vector b) {   // qf32。a の隣どうしの和 16個、b の 16個
    const HVX_VectorPair p = Q6_W_vdeal_VVR(b, a, -4);
    return ADDQ(Q6_V_lo_W(p), Q6_V_hi_W(p));
}
static inline HVX_Vector rows_sum(HVX_Vector * v) {   // qf32 の 32本を、1本ずつの合計 32個に (v は壊れる)
    for (int n = 32; n > 1; n /= 2)
        for (int i = 0; i < n / 2; i++) v[i] = pair_sum(v[2 * i], v[2 * i + 1]);
    return SF(v[0]);
}
#define MULS(a, b) SF(Q6_Vqf32_vmpy_VsfVsf(a, b))
#define ADDS(a, b) SF(Q6_Vqf32_vadd_VsfVsf(a, b))
static inline HVX_Vector rsqrt_sf(HVX_Vector x) {   // 1 / sqrt(x)。x > 0。ビットの並びから作った初めの値を、ニュートン法で2回直す
    HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x5f3759df), Q6_Vw_vasr_VwR(x, 1));
    const HVX_Vector h = MULS(x, splat_sf(-0.5f)), c = splat_sf(1.5f);
    for (int i = 0; i < 2; i++) y = MULS(y, ADDS(c, MULS(h, MULS(y, y))));
    return y;
}
static inline HVX_Vector poly(HVX_Vector x, const float * c, int n) {   // c[0] + x (c[1] + x (...))
    HVX_Vector y = splat_sf(c[n - 1]);
    for (int i = n - 2; i >= 0; i--) y = ADDS(MULS(y, x), splat_sf(c[i]));
    return y;
}
static inline HVX_Vector exp_sf(HVX_Vector x) {   // x は -80〜0
    static const float c[6] = { 1, 0.69314718f, 0.24022651f, 0.05550411f, 0.00961813f, 0.00133336f };
    const HVX_Vector k = MULS(x, splat_sf(1.44269504f)), n = Q6_Vw_equals_Vsf(ADDS(k, splat_sf(-0.5f)));   // 0 の方へ切り捨てるので、四捨五入になる
    return Q6_Vw_vadd_VwVw(poly(SF(Q6_Vqf32_vsub_VsfVsf(k, Q6_Vsf_equals_Vw(n))), c, 6), Q6_Vw_vasl_VwR(n, 23));
}
static inline HVX_Vector expm1_sf(HVX_Vector x) {   // x <= 0。x/32 で求めてから、exp(2x)-1 = p (2+p) を5回
    static const float c[5] = { 1, 1.0f / 2, 1.0f / 6, 1.0f / 24, 1.0f / 120 };
    const HVX_Vector z = MULS(Q6_Vsf_vmax_VsfVsf(x, splat_sf(-16)), splat_sf(1.0f / 32)), two = splat_sf(2);
    HVX_Vector p = MULS(z, poly(z, c, 5));
    for (int i = 0; i < 5; i++) p = MULS(p, ADDS(p, two));
    return p;
}
static inline HVX_Vector dot2(const HVX_Vector * a, const HVX_Vector * b) {   // 128個ずつの積和の途中 (qf32 の 32個)
    const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(a[0], b[0]), q = Q6_Wqf32_vmpy_VhfVhf(a[1], b[1]);
    return ADDQ(ADDQ(Q6_V_lo_W(p), Q6_V_hi_W(p)), ADDQ(Q6_V_lo_W(q), Q6_V_hi_W(q)));
}

static inline HVX_VectorPair mulw(HVX_Vector a, HVX_Vector b) { return Q6_Wqf32_vmpy_VhfVhf(a, b); }   // fp16 の積を、丸めずに qf32 で
static inline HVX_VectorPair addw(HVX_VectorPair a, HVX_VectorPair b) {
    return Q6_W_vcombine_VV(ADDQ(Q6_V_hi_W(a), Q6_V_hi_W(b)), ADDQ(Q6_V_lo_W(a), Q6_V_lo_W(b)));
}
static inline HVX_Vector sigmoid_hf(HVX_Vector x, const SiluTable * s) {
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00), minus = Q6_Vh_vsplat_R(0xbc00);
    const HVX_Vector p = Q6_Vhf_equals_Vqf16(curve_qf16(Q6_V_vand_VV(x, Q6_Vh_vsplat_R(0x7fff)), s));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(x, Q6_V_vzero()), Q6_Vhf_equals_Wqf32(addw(mulw(p, minus), mulw(one, one))), p);
}

// ---- 並べ替え ----
// 128列 (タイル GT 個。隣のタイルまで gap 個分) の T 行を、行ごとの [T][GD] に。T を偶数に切り上げた行まで書く
static inline void tiles_to_rows(const uint8_t * tiles, int gap, int T, hf * rows) {
    for (int c = 0; c < GT; c += 2)
        for (int t = 0; t < T; t += 2) {
            const uint8_t * a = tiles + (size_t) (c * gap + t / 32) * HTP_TILE + t % 32 * 64;
            const HVX_VectorPair p = Q6_W_vdeal_VVR(*(const HVX_Vector *) (a + gap * HTP_TILE), *(const HVX_Vector *) a, -2);
            STORE(rows + t * GD + c * 32) = Q6_V_lo_W(p), STORE(rows + (t + 1) * GD + c * 32) = Q6_V_hi_W(p);
        }
}

// ---- 1ヘッド ----
// h [3 + T][GD]: 先頭の3行は前回までの値。w: 畳み込みの重み [4][GC] の、このヘッドの先頭
static inline void delta_conv(const hf * h, const hf * w, int T, hf * y, const SiluTable * silu) {
    HVX_Vector k[4][2], a[3][2];
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 4; j++) k[j][i] = LOAD(w + j * GC + i * 64);
        for (int j = 0; j < 3; j++) a[j][i] = LOAD(h + j * GD + i * 64);
    }
    for (int t = 0; t < T; t++) {
        HVX_Vector d[2], s[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {   // 互いに待たない2本を、同時に進める
            d[i] = LOAD(h + (3 + t) * GD + i * 64);
            s[i] = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(a[0][i], k[0][i]), Q6_Vqf16_vmpy_VhfVhf(a[1][i], k[1][i])),
                Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(a[2][i], k[2][i]), Q6_Vqf16_vmpy_VhfVhf(d[i], k[3][i])));
            s[i] = Q6_Vhf_equals_Vqf16(silu_qf16(Q6_Vhf_equals_Vqf16(s[i]), silu));
            a[0][i] = a[1][i], a[1][i] = a[2][i], a[2][i] = d[i];
        }
        STORE(y + t * GD) = s[0], STORE(y + t * GD + 64) = s[1];
    }
}
static inline void delta_unit(hf * x, int T) {   // 行ごとに長さを 1 にそろえる
    for (int from = 0; from < T; from += 32, x += 32 * GD) {
        const int n = min_i(32, T - from);
        HVX_Vector v[32];
        int32_t s[32] __attribute__((aligned(128)));   // 倍率。fp16 の同じ値を2つ並べて持つ
        for (int t = 0; t < 32; t++) {
            const HVX_Vector a[2] = { LOAD(x + min_i(t, n - 1) * GD), LOAD(x + min_i(t, n - 1) * GD + 64) };
            v[t] = dot2(a, a);
        }
        const HVX_Vector r = rsqrt_sf(ADDS(rows_sum(v), splat_sf(1e-6f)));
        *(HVX_Vector *) s = narrow(r, r);
        for (int t = 0; t < n; t++) {
            hf * p = x + t * GD;
            const HVX_Vector c = Q6_V_vsplat_R(s[t]);
            STORE(p) = mul_hf(LOAD(p), c), STORE(p + 64) = mul_hf(LOAD(p + 64), c);
        }
    }
}
enum { GS = GT * GT, STEP = 8 };   // 状態1つのタイルの数。[値の番号 GT][鍵の番号 GT]。行 = 鍵の番号、列 = 値の番号
static inline void state_in(const hf * s, uint8_t * tiles) {   // 1つずつの並び [値][鍵] から
    for (int j = 0; j < GT; j++)
        for (int c = 0; c < GT; c += 2) {
            HVX_Vector a[32], *o = (HVX_Vector *) (tiles + (j * GT + c) * HTP_TILE);
            for (int i = 0; i < 32; i++) a[i] = LOAD(s + (j * 32 + i) * GD + c * 32);
            transpose(a);
            for (int i = 0; i < 32; i++) o[i] = a[i];
        }
}
static inline void state_out(const uint8_t * tiles, hf * s) {
    for (int j = 0; j < GT; j++)
        for (int c = 0; c < GT; c += 2) {
            HVX_Vector a[32];
            for (int i = 0; i < 32; i++) a[i] = ((const HVX_Vector *) (tiles + (j * GT + c) * HTP_TILE))[i];
            transpose(a);
            for (int i = 0; i < 32; i++) STORE(s + (j * 32 + i) * GD + c * 32) = a[i];
        }
}
typedef struct {   // 32トークン分の q と k。タイルが VTCM に続けて並ぶ
    uint8_t q[GT * HTP_TILE], k[GT * HTP_TILE], kt[GT * HTP_TILE], kk[HTP_TILE], qk[HTP_TILE];   // kt: k の行と列を入れ替えたもの。kk: k・k、qk: q・k
} DeltaKeys;
static inline void delta_keys(const hf * q, const hf * k, int T, DeltaKeys * o) {   // T は 32 まで
    gather_tiles(q, GD, 0, T, o->q, GT);
    gather_tiles(k, GD, 0, T, o->k, GT);
    for (int c = 0; c < GT; c += 2) {
        HVX_Vector a[32];
        for (int i = 0; i < 32; i++) a[i] = i < T ? LOAD(k + i * GD + c * 32) : Q6_V_vzero();
        transpose(a);
        for (int i = 0; i < 32; i++) ((HVX_Vector *) (o->kt + c * HTP_TILE))[i] = a[i];
    }
    hmx_mul(o->k, o->kt, GT, o->kk);
    hmx_mul(o->q, o->kt, GT, o->qk);
}
typedef struct {   // delta_block の作業場所。VTCM
    uint8_t sk[GT * HTP_TILE], sq[GT * HTP_TILE], ce[GT * HTP_TILE], e[GT * HTP_TILE], last[GT * HTP_TILE], c[HTP_TILE], cn[HTP_TILE], up[HTP_TILE];
    hf row[2][32 * GD], er[32 * GD];
    HVX_Vector o[32][4];
} DeltaWork;
// 状態 S (state_in のタイル) を T (32 まで) トークン分進め、読み出した値 (正規化と z の sigmoid を済ませたもの) を y [T][GD] に書く
// 最後は必ず S + (S*dm + 積) の順。(S + S*dm) + 積 だと、1 に近い減衰が fp16 の丸めで消える。途中も qf32 で持つ (qf16 は fp16 より粗い)
static inline void delta_block(uint8_t * S, const DeltaKeys * g, const hf * val, const hf * z, const float * beta, const float * dm, const float * gnorm, int T,
    hf * y, DeltaWork * w, const SiluTable * sig) {
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00), minus = Q6_V_vsplat_R(0x80000000), zero = Q6_V_vzero();
    for (int j = 0; j < GT; j++) {
        hmx_mul(g->k, S + j * GT * HTP_TILE, GT, w->sk + j * HTP_TILE);
        hmx_mul(g->q, S + j * GT * HTP_TILE, GT, w->sq + j * HTP_TILE);
    }
    // R の行を順に作り、k・k と q・k に掛ける。cn: e を解くときの係数 (符号は反対)、c: 出力の係数
    float D[32], m = 0;
    hf cn[32 * 32] __attribute__((aligned(128)));   // 1つずつ読む方の写し (VTCM は1つずつ読むと遅い)
    HVX_Vector R[32], last = zero;
    for (int t = 0; t < 32; t++) {
        if (t < T) {
            m = m + dm[t] + m * dm[t], D[t] = 1 + m;   // m = D - 1
            const HVX_VectorPred on = Q6_Q_vsetq2_R(4 * t + 4), before = Q6_Q_vsetq_R(4 * t);
            last = Q6_V_vmux_QVV(before, SF(Q6_Vqf32_vmpy_VsfVsf(last, splat_sf(1 + dm[t]))), Q6_V_vmux_QVV(on, splat_sf(1), zero));
        }
        R[t] = t < T ? last : zero;
    }
    for (int t = 0; t < 32; t += 2) {
        const HVX_VectorPair a = mulw(((const HVX_Vector *) g->kk)[t / 2], one), b = mulw(((const HVX_Vector *) g->qk)[t / 2], one);
        ((HVX_Vector *) w->c)[t / 2] =
            Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(SF(Q6_V_hi_W(b)), R[t + 1]), Q6_Vqf32_vmpy_VsfVsf(SF(Q6_V_lo_W(b)), R[t])));
        const HVX_VectorPair c = Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(SF(Q6_V_hi_W(a)), Q6_V_vxor_VV(R[t + 1], minus)), Q6_Vqf32_vmpy_VsfVsf(SF(Q6_V_lo_W(a)), Q6_V_vxor_VV(R[t], minus)));
        ((HVX_Vector *) w->cn)[t / 2] = ((HVX_Vector *) cn)[t / 2] = Q6_Vhf_equals_Wqf32(c);
    }
    tiles_to_rows(w->sk, 1, T, w->row[0]);
    for (int from = 0; from < T; from += STEP) {   // STEP トークンより前の e の分は、HMX でまとめて引く
        if (from) {
            gather_tiles(w->er, GD, 0, from, w->e, GT);
            for (int j = 0; j < GT; j++) hmx_mul(w->cn, w->e + j * HTP_TILE, 1, w->ce + j * HTP_TILE);
            tiles_to_rows(w->ce, 1, min_i(T, from + STEP), w->row[1]);
        }
        for (int t = from; t < min_i(T, from + STEP); t++) {
            const HVX_Vector d = splat_hf(-D[t]), b = splat_sf(beta[t]);
            const hf *p = w->row[0] + t * GD, *l = w->row[1] + t * GD;
            HVX_VectorPair x0 = addw(mulw(LOAD(val + t * GD), one), mulw(LOAD(p), d)), x1 = addw(mulw(LOAD(val + t * GD + 64), one), mulw(LOAD(p + 64), d));
            if (from) x0 = addw(x0, mulw(LOAD(l), one)), x1 = addw(x1, mulw(LOAD(l + 64), one));
            for (int u = from; u < t; u++) {
                const HVX_Vector c = Q6_Vh_vsplat_R(((const int16_t *) cn)[t / 2 * 64 + u * 2 + (t & 1)]);
                const HVX_Vector * e = (const HVX_Vector *) (w->er + u * GD);
                x0 = addw(x0, mulw(e[0], c)), x1 = addw(x1, mulw(e[1], c));
            }
            HVX_Vector * e = (HVX_Vector *) (w->er + t * GD);
            e[0] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(SF(Q6_V_hi_W(x0)), b), Q6_Vqf32_vmpy_VsfVsf(SF(Q6_V_lo_W(x0)), b)));
            e[1] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(SF(Q6_V_hi_W(x1)), b), Q6_Vqf32_vmpy_VsfVsf(SF(Q6_V_lo_W(x1)), b)));
        }
    }
    // 出力
    gather_tiles(w->er, GD, 0, T, w->e, GT);
    for (int j = 0; j < GT; j++) hmx_mul(w->c, w->e + j * HTP_TILE, 1, w->ce + j * HTP_TILE);
    tiles_to_rows(w->sq, 1, T, w->row[0]);
    tiles_to_rows(w->ce, 1, T, w->row[1]);
    HVX_VectorPair gn[2];
    for (int i = 0; i < 2; i++) gn[i] = Q6_W_vdeal_VVR(LOAD(gnorm + i * 64 + 32), LOAD(gnorm + i * 64), -4);
    // o = 内積 / sqrt(GD)。o / rms(o) * gnorm * sigmoid(z)
    HVX_Vector sq[32];
    float scale[32] __attribute__((aligned(128)));
    for (int t = 0; t < 32; t++) {
        if (t >= T) {
            sq[t] = zero;
            continue;
        }
        const HVX_Vector d = splat_hf(D[t]);
        const HVX_VectorPair x0 = addw(mulw(LOAD(w->row[0] + t * GD), d), mulw(LOAD(w->row[1] + t * GD), one)),
                             x1 = addw(mulw(LOAD(w->row[0] + t * GD + 64), d), mulw(LOAD(w->row[1] + t * GD + 64), one));
        HVX_Vector * o = w->o[t];
        o[0] = SF(Q6_V_lo_W(x0)), o[1] = SF(Q6_V_hi_W(x0)), o[2] = SF(Q6_V_lo_W(x1)), o[3] = SF(Q6_V_hi_W(x1));
        sq[t] = ADDQ(
            ADDQ(Q6_Vqf32_vmpy_VsfVsf(o[0], o[0]), Q6_Vqf32_vmpy_VsfVsf(o[1], o[1])), ADDQ(Q6_Vqf32_vmpy_VsfVsf(o[2], o[2]), Q6_Vqf32_vmpy_VsfVsf(o[3], o[3])));
    }
    *(HVX_Vector *) scale = rsqrt_sf(ADDS(MULS(rows_sum(sq), splat_sf(1.0f / GD)), splat_sf(1e-6f * GD)));
    for (int t = 0; t < T; t++) {
        const HVX_Vector *o = w->o[t], c = splat_sf(scale[t]);
        HVX_Vector y0[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const HVX_Vector a = Q6_Vqf32_vmpy_VsfVsf(MULS(o[2 * i], c), Q6_V_lo_W(gn[i])), b = Q6_Vqf32_vmpy_VsfVsf(MULS(o[2 * i + 1], c), Q6_V_hi_W(gn[i]));
            y0[i] = mul_hf(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(b, a)), sigmoid_hf(LOAD(z + t * GD + i * 64), sig));
        }
        STORE(y + t * GD) = y0[0], STORE(y + t * GD + 64) = y0[1];
    }
    // 状態
    float r[32] __attribute__((aligned(128)));
    *(HVX_Vector *) r = last;
    for (int t = 0; t < T; t++) {
        HVX_Vector * e = (HVX_Vector *) (w->er + t * GD);
        const HVX_Vector c = splat_hf(r[t]);
        e[0] = Q6_Vhf_equals_Wqf32(mulw(e[0], c)), e[1] = Q6_Vhf_equals_Wqf32(mulw(e[1], c));
    }
    gather_tiles(w->er, GD, 0, T, w->last, GT);
    const HVX_Vector d = splat_hf(m);
    for (int j = 0; j < GT; j++)
        for (int c = 0; c < GT; c++) {
            hmx_mul(g->kt + c * HTP_TILE, w->last + j * HTP_TILE, 1, w->up);
            HVX_Vector *s = (HVX_Vector *) (S + (j * GT + c) * HTP_TILE), *u = (HVX_Vector *) w->up;
            for (int i = 0; i < 16; i++) s[i] = Q6_Vhf_equals_Wqf32(addw(addw(mulw(s[i], d), mulw(u[i], one)), mulw(s[i], one)));
        }
}

// ---- 1層 ----
// トークンごと、ヘッドごとの beta (書き込みの強さ) と dm (減衰 - 1)。vtcm: KD + 2 * 組の数 タイル
static inline void delta_gates(const Delta * m, const uint8_t * act, int T, DeltaGate * g, const DeltaTable * tab, uint8_t * vtcm) {
    const int G = groups_of(T);
    uint8_t *wgt = vtcm, *p = wgt + KD * HTP_TILE;
    for (int s = 0; s < 2; s++) {
        bf16_to_tiles(m->ba + s * 32 * D, D, wgt, KD);
        for (int i = 0; i < G; i++) hmx_mul(act + i * KD * HTP_TILE, wgt, KD, p + (s * G + i) * HTP_TILE);
    }
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00), dt = LOAD(m->dt), a = LOAD(m->a), far = splat_sf(-4);
    static const float c[4] = { 1, -1.0f / 2, 1.0f / 3, -1.0f / 4 };
    for (int i = 0; i < G; i++) {
        HVX_Vector b[32], d[32];
        for (int t = 0; t < 32; t += 2) {
            const HVX_VectorPair be = mulw(sigmoid_hf(((const HVX_Vector *) (p + i * HTP_TILE))[t / 2], &tab->sig), one);
            const HVX_VectorPair al = mulw(((const HVX_Vector *) (p + (G + i) * HTP_TILE))[t / 2], one);
            const HVX_Vector x[2] = { ADDS(SF(Q6_V_lo_W(al)), dt), ADDS(SF(Q6_V_hi_W(al)), dt) };
            // softplus(x) = max(x, 0) + log(1 + exp(-|x|))。x < -4 では、相対誤差を保つために exp(x) の級数で求める
            const HVX_Vector h = narrow(x[0], x[1]), near = Q6_Vhf_equals_Vqf16(curve_qf16(Q6_V_vand_VV(h, Q6_Vh_vsplat_R(0x7fff)), &tab->soft));
            const HVX_VectorPair n = mulw(near, one);
            b[t] = SF(Q6_V_lo_W(be)), b[t + 1] = SF(Q6_V_hi_W(be));
            for (int k = 0; k < 2; k++) {
                const HVX_Vector e = exp_sf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x[k], splat_sf(-80)), Q6_V_vzero()));
                const HVX_Vector s = ADDS(SF(k ? Q6_V_hi_W(n) : Q6_V_lo_W(n)), Q6_Vsf_vmax_VsfVsf(x[k], Q6_V_vzero()));
                d[t + k] = expm1_sf(MULS(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(far, x[k]), MULS(e, poly(e, c, 4)), s), a));
            }
        }
        transpose(b), transpose(d);
        for (int v = 0; v < 32; v++) STORE(g->beta[i][v]) = b[v], STORE(g->dm[i][v]) = d[v];
    }
}
// VTCM の作業場所の大きさ (タイルの数)。入力のタイルは含まない
static inline int delta_tiles(int T) {
    return KO + groups_of(T) * (KO + 24 + 32 + (int) (sizeof(DeltaKeys) / HTP_TILE)) + GS + (int) (sizeof(DeltaWork) / HTP_TILE) + 8;
}
// act: 入力のタイル。state [GV][GD][GD]、hist [3][GC] (畳み込む前の値。古い順) を T トークン分進め、y [T][D] に書く
// 照合を短く済ませるため、ヘッドの組 h0〜h1-1 (GK 個のうち) と、出力の 32列ごとの組 s0〜s1-1 (KD 個のうち。偶数) だけを計算できる
static inline void delta_net(const Delta * m, const uint8_t * act, int T, hf * state, hf * hist, int h0, int h1, int s0, int s1, hf * y, DeltaGate * gate,
    uint8_t * vtcm, const DeltaTable * tab) {
    const int G = groups_of(T), pad = T + (T & 1), in = KD * Q4T_BYTES;
    uint8_t *core = vtcm, *wgt = core + (size_t) G * KO * HTP_TILE, *tiles = wgt + KO * HTP_TILE;   // core [組][KO]
    hf * room = (hf *) (tiles + (size_t) G * 24 * HTP_TILE);
    uint8_t * S = (uint8_t *) room;
    DeltaWork * block = (DeltaWork *) (S + GS * HTP_TILE);
    DeltaKeys * keys = (DeltaKeys *) (block + 1);
    hf *raw = (hf *) (keys + G), *q = raw + (3 + pad) * GD, *k = q + pad * GD, *val = k + pad * GD, *z = val + pad * GD, *o = z + pad * GD;
    delta_gates(m, act, T, gate, tab, wgt);
    if (h1 - h0 < GK) memset(core, 0, (size_t) G * KO * HTP_TILE);
    for (int h = h0; h < h1; h++) {
        // このヘッドの組が使う列: q、k、v が2つ、z が2つ
        const int from[6] = { h * GD, GQ + h * GD, 2 * GQ + h * GD, 2 * GQ + (h + GK) * GD, GC + h * GD, GC + (h + GK) * GD };
        fetch(m->qkvz + from[0] / 32 * in, in);
        for (int s = 0; s < 6 * GT; s++) {
            if (s + 1 < 6 * GT) fetch(m->qkvz + (size_t) (from[(s + 1) / GT] / 32 + (s + 1) % GT) * in, in);
            q4t_to_tiles(m->qkvz + (size_t) (from[s / GT] / 32 + s % GT) * in, wgt, KD);
            for (int i = 0; i < G; i++) hmx_mul(act + i * KD * HTP_TILE, wgt, KD, tiles + (size_t) (s * G + i) * HTP_TILE);
        }
        for (int c = 0; c < 4; c++) {
            const int v = h + (c == 3 ? GK : 0);
            for (int t = 0; t < 3; t++) memcpy(raw + t * GD, hist + t * GC + from[c], GD * sizeof(hf));
            tiles_to_rows(tiles + (size_t) c * GT * G * HTP_TILE, G, T, raw + 3 * GD);
            for (int t = 0; t < 3; t++) memcpy(hist + t * GC + from[c], raw + (T + t) * GD, GD * sizeof(hf));
            hf * x = c == 0 ? q : c == 1 ? k : val;
            delta_conv(raw, m->conv + from[c], T, x, &tab->silu);
            if (c < 2) {
                delta_unit(x, T);
                if (c == 1)
                    for (int i = 0; i < G; i++) delta_keys(q + i * 32 * GD, k + i * 32 * GD, min_i(32, T - i * 32), keys + i);
                continue;
            }
            tiles_to_rows(tiles + (size_t) (c + 2) * GT * G * HTP_TILE, G, T, z);
            hf * s = state + (size_t) v * GD * GD;
            state_in(s, S);
            for (int i = 0; i < G; i++) {
                const int t = i * 32, at = t * GD;
                delta_block(S, keys + i, val + at, z + at, gate->beta[i][v], gate->dm[i][v], m->gnorm, min_i(32, T - t), o + at, block, &tab->sig);
            }
            state_out(S, s);
            for (int i = 0; i < G; i++) gather_tiles(o + i * 32 * GD, GD, 0, min_i(32, T - i * 32), core + (size_t) (i * KO + v * GT) * HTP_TILE, GT);
        }
    }
    const int half = KO / 2 * Q4T_BYTES;
    for (int s = s0; s < s1; s += 2) {
        for (int c = 0; c < 2; c++) {
            for (int i = 0; i < 2; i++) {
                const uint8_t * w = m->out + (size_t) ((s + c) * 2 + i) * half;
                if (s + 2 < s1 || c + i < 2) fetch(w + half, half);
                q4t_to_tiles(w, wgt + i * KO / 2 * HTP_TILE, KO / 2);
            }
            for (int i = 0; i < G; i++) hmx_mul(core + (size_t) i * KO * HTP_TILE, wgt, KO, tiles + (c * G + i) * HTP_TILE);
        }
        for (int t = 0; t < T; t += 2) {
            const uint8_t * a = tiles + t / 32 * HTP_TILE + t % 32 * 64;
            const HVX_VectorPair p = Q6_W_vdeal_VVR(*(const HVX_Vector *) (a + G * HTP_TILE), *(const HVX_Vector *) a, -2);
            STORE(y + t * D + s * 32) = Q6_V_lo_W(p);
            if (t + 1 < T) STORE(y + (t + 1) * D + s * 32) = Q6_V_hi_W(p);
        }
    }
}
