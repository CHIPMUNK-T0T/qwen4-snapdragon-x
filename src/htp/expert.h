// NPU の Expert: y += 重み * down(silu(gate(x)) * up(x))
// 途中の値は fp16 のタイルのまま渡す。HMX の出力のタイルは、次の行列積の入力のタイルと同じ並び
#pragma once
#include "team.h"

typedef struct {
    HVX_Vector c[3];
} CurveTable;
static inline CurveTable curve_table(const uint16_t c[3][32]) {   // 表引きの命令は、番号の位置の 32bit の下半分を読む
    CurveTable s;
    for (int j = 0; j < 3; j++) {
        uint32_t w[32] __attribute__((aligned(128)));
        for (int i = 0; i < 32; i++) w[i] = c[j][i];
        s.c[j] = *(HVX_Vector *) w;
    }
    return s;
}
static inline HVX_Vector lut32_hf(HVX_Vector i, HVX_Vector table) {   // i は 16bit ごとに 0〜31
    return Q6_V_lo_W(Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(i, table, 0), i, table, 1));
}
// 区切りごとの2次式で、a (0 以上) の値を求める。qf16 で返す
static inline HVX_Vector curve_qf16(HVX_Vector a, const CurveTable * s) {
    const HVX_Vector a2 = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a, a)), Q6_Vh_vsplat_R(0x4fd8));   // 31.375 まで
    const HVX_Vector i = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a2, Q6_Vh_vsplat_R(0x3800))));   // 0.5 を足して切り捨てる
    const HVX_Vector t = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(a2, Q6_Vhf_equals_Vh(i)));
    const HVX_Vector h1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(t, lut32_hf(i, s->c[2])), lut32_hf(i, s->c[1]));
    return Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(h1, t), lut32_hf(i, s->c[0]));
}
// gate_hf の係数。|x| を 0.5 ごとに区切り、番号 i = round(2|x|) と残り t (-1〜1) から、sigmoid(|x|) - 0.5 = c0 + t * (c1 + t * c2)。係数は 32768 倍
static const int16_t gate_coef[3][16] = {
    { 0, 4013, 7571, 10406, 12478, 13898, 14830, 15423, 15795, 16024, 16165, 16251, 16303, 16335, 16354, 16366 },
    { 2054, 1919, 1608, 1223, 863, 577, 372, 235, 146, 90, 55, 33, 20, 12, 8, 5 },
    { -16, -59, -93, -97, -82, -61, -42, -27, -17, -11, -7, -4, -3, -2, -1, -1 },
};
static inline CurveTable gate_table(void) {
    uint16_t c[3][32] = { 0 };
    for (int j = 0; j < 3; j++) memcpy(c[j], gate_coef[j], sizeof gate_coef[j]);
    return curve_table(c);
}
// sigmoid(x) を 16bit の整数で求め、fp16 で返す (誤差は最大 0.0005。|x| は 7.74 で打ち切る)。小数の足し算、型の変換、表引きは同じ演算器を使い、
// 1サイクルに1つしか出せない。整数の計算は別の演算器なので、sigmoid_hf の約4分の1の数で済む
static inline HVX_Vector gate_hf(HVX_Vector x, const CurveTable * s) {
    const HVX_Vector a = Q6_Vh_vmin_VhVh(Q6_V_vand_VV(x, Q6_Vh_vsplat_R(0x7fff)), Q6_Vh_vsplat_R(0x47bd));   // fp16 のまま比べる
    const HVX_Vector q = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(a, Q6_Vh_vsplat_R(12 << 10)));   // 指数に 12 を足して 4096 倍
    const HVX_Vector i = Q6_Vh_vmpy_VhRh_s1_rnd_sat(q, 16 << 16 | 16), t = Q6_Vh_vmpyi_VhRb(q, 0x20202020);
#define PICK(j) Q6_V_lo_W(Q6_Wh_vlut16_VbVhR(i, s->c[j], 0))
    HVX_Vector h = Q6_Vh_vadd_VhVh(PICK(1), Q6_Vh_vmpy_VhVh_s1_rnd_sat(t, PICK(2)));
    h = Q6_Vh_vadd_VhVh(PICK(0), Q6_Vh_vmpy_VhVh_s1_rnd_sat(t, h));
#undef PICK
    const HVX_Vector half = Q6_Vh_vsplat_R(16384);
    h = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(Q6_V_vzero(), x), Q6_Vh_vsub_VhVh(half, h), Q6_Vh_vadd_VhVh(half, h));
    return Q6_Vh_vsub_VhVh(Q6_Vhf_equals_Vh(h), Q6_Vh_vsplat_R(15 << 10));   // 1/32768 倍。h は 16 以上なので、指数は足りる
}
static inline HVX_Vector silu_qf16(HVX_Vector x, const CurveTable * s) {   // x * sigmoid(x) を qf16 で。x < -7.74 は 0 とする (本当の値は -0.0034〜0)
    const HVX_Vector a = Q6_V_vand_QnV(Q6_Q_vcmp_gt_VhfVhf(Q6_Vh_vsplat_R(0xc7bd), x), x);
    return Q6_Vqf16_vmpy_VhfVhf(a, gate_hf(a, s));
}
static inline void glu_tiles(uint8_t * g, const uint8_t * u, int n, const CurveTable * s) {   // g = silu(g) * u
    for (int i = 0; i < n * HTP_TILE; i += 128)
        *(HVX_Vector *) (g + i) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(silu_qf16(*(HVX_Vector *) (g + i), s), *(const HVX_Vector *) (u + i)));
}

typedef struct {
    const uint8_t *gate, *up, *down;
    int n, wide;   // n: 入力 (= 出力) の次元。wide: 0 なら Q4_T、1 なら Q8_T
} Expert;
// 続きの bytes バイトを L2 に先に頼んでおく (待たない)。次に使う 40KB を頼むと、重みを開く速さが約10倍になる。80KB 以上先だと、4スレッドでは L2 からあふれて遅くなる。
// CPU と共有していない番地を頼むと、NPU 側のプログラムごと落ちる (2026-12-29)
static inline void fetch(const uint8_t * p, int bytes) { Q6_l2fetch_AP((void *) p, (uint64_t) 128 << 32 | 128u << 16 | (unsigned) bytes / 128); }
// Q8_T の n タイル (32 の倍数) を、次の 32タイル (35KB) を先に頼みながら開く。next: 続けて開く重み。0 なら無い
static inline void q8t_ahead(const uint8_t * w, uint8_t * dst, int n, const uint8_t * next) {
    enum { STEP = 32 };
    for (int t = 0; t < n; t += STEP) {
        const uint8_t * p = t + STEP < n ? w + (size_t) (t + STEP) * Q8T_BYTES : next;
        if (p) fetch(p, STEP * Q8T_BYTES);
        q8t_to_tiles(w + (size_t) t * Q8T_BYTES, dst + t * HTP_TILE, STEP);
    }
}
// n バイト (128 の倍数) を、次の 32KB を先に頼みながら写す。next: 続けて写す、同じ大きさの場所。0 なら無い
static inline void copy_ahead(uint8_t * to, const uint8_t * from, int n, const uint8_t * next) {
    enum { STEP = 32 << 10 };
    for (int a = 0; a < n; a += STEP) {
        if (a + STEP < n) fetch(from + a + STEP, min_i(STEP, n - a - STEP));
        else if (next) fetch(next, min_i(STEP, n));
        for (int i = a; i < min_i(a + STEP, n); i += 128) *(HVX_Vector *) (to + i) = *(const HVX_Vector *) (from + i);
    }
}
static inline int groups_of(int T) { return (T + 31) / 32; }

// Expert 1個を、最大 PIECE_T トークンで計算する仕事。重みを 64タイルずつ、メモリの並びの順に 48 に切る: gate 16、up 16、down 16 (32列の帯を4本ずつ)
enum {
    PART_IN = 32,
    PARTS = 48,
    PIECE_T = 128,
    PART_TILES = 64,
    KD = 64,
    KF = 16,
    ACT_TILES = KD + 2,
    MID_TILES = KF + 1
};   // ACT、MID: 入力と、その 32個ずつの合計のタイル
typedef struct {
    Expert e;
    int from;   // 入力のタイルが始まる所 (32トークンの組の番号)
    const int16_t * at;   // 足し込む先の行
    const hf * w;   // トークンごとの重み
    int T;
} Piece;
static inline int part_bytes(const Piece * p) { return PART_TILES * (p->e.wide ? Q8T_BYTES : Q4T_BYTES); }
static inline const uint8_t * part_weight(const Piece * p, int k) {
    const size_t size = part_bytes(p);
    return k < 16 ? p->e.gate + k * size : k < PART_IN ? p->e.up + (k - 16) * size : p->e.down + (k - PART_IN) * size;
}
// 32列分の重み n タイルを開く。戻り値: 行列積に使うタイルの数 (4bit は、下駄の分が増える)
static inline int open_strip(const uint8_t * w, int wide, int n, uint8_t * dst) {
    if (wide) return q8t_to_tiles(w, dst, n), n;
    return q4t_scaled(w, dst, n), n + (n + 31) / 32;
}
// 途中の値 gu の並び: gate [32トークンの組][MID_TILES]、up [組][KF]
static inline uint8_t * mid_up(uint8_t * gu, int G) { return gu + G * MID_TILES * HTP_TILE; }
typedef struct {   // 1層の計算で、全スレッドが使うもの
    uint8_t *act, *mid[2], *ones;   // mid: 途中の値の置き場所。仕事ごとに交互に使う、ones: sum_weights
    hf * y;
    const CurveTable * silu;
    const Piece * piece;
    int pair[2][16], strips[2];   // 置き場所ごとに、gate と up が済んだ数と、SiLU まで済んだ帯の数
} Shared;
// 帯 s->k の gate と up のうち、後に済んだ方が SiLU をする。最後の帯を済ませたら、続けて 32個ずつの合計を頼む
static inline void then_glu(Slot * s, Team * t) {
    Shared * h = s->h;
    const Piece * p = s->p;
    const int m = (p - h->piece) & 1, b = s->k, G = groups_of(p->T);
    uint8_t * gu = h->mid[m];
    if (__atomic_add_fetch(&h->pair[m][b], 1, __ATOMIC_ACQ_REL) < 2) return;
    h->pair[m][b] = 0;
    for (int i = 0; i < G; i++) glu_tiles(gu + (i * MID_TILES + b) * HTP_TILE, mid_up(gu, G) + (i * KF + b) * HTP_TILE, 1, h->silu);
    if (__atomic_add_fetch(&h->strips[m], 1, __ATOMIC_ACQ_REL) < KF) return;
    h->strips[m] = 0;
    s->mul = (Mul) { gu, h->ones, gu + KF * HTP_TILE, KF, MID_TILES, G, 1, MID_TILES };
    slot_post(t, s);
}
static inline void then_add(Slot * s, Team * t) {   // 結果を、重みを掛けて出力の行に足す
    const Shared * h = s->h;
    const Piece * p = s->p;
    for (int i = 0; i < s->mul.G; i++)
        scatter_tiles(s->mul.out + i * 2 * HTP_TILE, p->at + i * 32, p->w + i * 32, min_i(32, p->T - i * 32), h->y + s->k * 32, p->e.n);
}
// w: 重み (4bit は VTCM に届いたもの)、wgt: このスレッドの枠 (SLOTS * SLOT_TILES タイル)
// down の仕事は、書き込む列が互いに重ならない。何本のスレッドで分けても、足す順は同じ
static inline void part_run(const Piece * p, int k, const uint8_t * w, Shared * h, uint8_t * wgt, Team * team, int id) {
    const int G = groups_of(p->T), wide = p->e.wide;
    uint8_t * gu = h->mid[(p - h->piece) & 1];
    if (k < PART_IN) {
        uint8_t *d = wgt, *out = k < 16 ? gu + k * HTP_TILE : mid_up(gu, G) + (k - 16) * HTP_TILE;
        Slot * s = slot_next(team, id, &d, SLOT_TILES);
        const int n = open_strip(w, wide, KD, d);
        s->mul = (Mul) { h->act + p->from * ACT_TILES * HTP_TILE, d, out, n, ACT_TILES, G, 1, k < 16 ? MID_TILES : KF };
        s->then = then_glu, s->h = h, s->p = p, s->k = k % 16;
        slot_post(team, s);
        return;
    }
    for (int b = 0; b < 4; b += 2) {
        uint8_t * d = wgt;
        Slot * s = slot_next(team, id, &d, SLOT_TILES);
        const size_t band = KF * (wide ? Q8T_BYTES : Q4T_BYTES);
        const int n = open_strip(w + b * band, wide, KF, d);
        open_strip(w + (b + 1) * band, wide, KF, d + n * HTP_TILE);
        s->mul = (Mul) { gu, d, d + 2 * n * HTP_TILE, n, MID_TILES, G, 2, 2 };   // 結果は、枠の中の重みの後ろに書く
        s->then = then_add, s->h = h, s->p = p, s->k = (k - PART_IN) * 4 + b;
        slot_post(team, s);
    }
}
