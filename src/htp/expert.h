// NPU の Expert: y += 重み * down(silu(gate(x)) * up(x))
// 途中の値は fp16 のタイルのまま渡す。HMX の出力のタイルは、次の行列積の入力のタイルと同じ並び
#pragma once
#include "matmul.h"

// h(a) = a * sigmoid(-a) の近似。a を 0.5 ごとに区切り、番号 i = round(2a) と残り t = 2a - i から、c0 + t * (c1 + t * c2)
static const uint16_t silu_coef[3][32] = {
    { 0x0000, 0x320a, 0x344e, 0x3461, 0x33a1, 0x3212, 0x308e, 0x2e91, 0x2c9b, 0x2a54, 0x2849, 0x25bb, 0x2399, 0x20ff, 0x1e88, 0x1c3f, 0x197f, 0x1715, 0x148c,
        0x11d3, 0x0f70, 0x0cbd, 0x0a05, 0x07a2, 0x04d5, 0x030e, 0x01ed, 0x0137, 0x00c3, 0x007b, 0x004d, 0x0030 },
    { 0x3400, 0x3030, 0x28c8, 0xa507, 0xa9bb, 0xaa53, 0xa9a0, 0xa880, 0xa6c1, 0xa4de, 0xa2d2, 0xa0af, 0x9e57, 0x9c3e, 0x999f, 0x9765, 0x94d5, 0x9249, 0x9011,
        0x8d3e, 0x8abc, 0x8850, 0x8582, 0x8382, 0x823b, 0x816a, 0x80e5, 0x8091, 0x805b, 0x8039, 0x8024, 0x8017 },
    { 0xabf8, 0xab0a, 0xa8d6, 0xa505, 0x9e82, 0x140e, 0x1c19, 0x1cb3, 0x1c31, 0x1aae, 0x18ff, 0x172e, 0x1506, 0x12e4, 0x10a9, 0x0e3b, 0x0c20, 0x096d, 0x0718,
        0x049c, 0x02fc, 0x01ec, 0x013c, 0x00ca, 0x0081, 0x0052, 0x0034, 0x0021, 0x0015, 0x000d, 0x0008, 0x0005 },
};
typedef struct {
    HVX_Vector c[3];
} SiluTable;
static inline SiluTable curve_table(const uint16_t c[3][32], uint16_t flip) {   // 表引きの命令は、番号の位置の 32bit の下半分を読む
    SiluTable s;
    for (int j = 0; j < 3; j++) {
        uint32_t w[32] __attribute__((aligned(128)));
        for (int i = 0; i < 32; i++) w[i] = c[j][i] ^ flip;
        s.c[j] = *(HVX_Vector *) w;
    }
    return s;
}
static inline SiluTable silu_table(void) { return curve_table(silu_coef, 0x8000); }   // 引き算を減らすため、符号を反対にして持つ
static inline HVX_Vector lut32_hf(HVX_Vector i, HVX_Vector table) {   // i は 16bit ごとに 0〜31
    return Q6_V_lo_W(Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(i, table, 0), i, table, 1));
}
// 区切りごとの2次式で、a (0 以上) の値を求める。qf16 で返す
static inline HVX_Vector curve_qf16(HVX_Vector a, const SiluTable * s) {
    const HVX_Vector a2 = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a, a)), Q6_Vh_vsplat_R(0x4fd8));   // 31.375 まで
    const HVX_Vector i = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a2, Q6_Vh_vsplat_R(0x3800))));   // 0.5 を足して切り捨てる
    const HVX_Vector t = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(a2, Q6_Vhf_equals_Vh(i)));
    const HVX_Vector h1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(t, lut32_hf(i, s->c[2])), lut32_hf(i, s->c[1]));
    return Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(h1, t), lut32_hf(i, s->c[0]));
}
// silu(x) = max(x, 0) - h(|x|)。qf16 で返す
static inline HVX_Vector silu_qf16(HVX_Vector x, const SiluTable * s) {
    return Q6_Vqf16_vadd_Vqf16Vhf(curve_qf16(Q6_V_vand_VV(x, Q6_Vh_vsplat_R(0x7fff)), s), Q6_Vhf_vmax_VhfVhf(x, Q6_V_vzero()));
}
static inline void glu_tiles(uint8_t * g, const uint8_t * u, int n, const SiluTable * s) {   // g = silu(g) * u
    for (int i = 0; i < n * HTP_TILE; i += 128)
        *(HVX_Vector *) (g + i) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(silu_qf16(*(HVX_Vector *) (g + i), s), *(const HVX_Vector *) (u + i)));
}

typedef struct {
    const uint8_t *gate, *up, *down;
    int n, ff, wide;   // 入力 (= 出力) と中間の次元。wide: 0 なら Q4_T、1 なら Q8_T
} Expert;
static inline void open_strip(const uint8_t * w, int wide, int strip, int k, uint8_t * dst) {   // 出力 32個分 (k タイル) の重み
    if (wide) q8t_to_tiles(w + (size_t) strip * k * Q8T_BYTES, dst, k);
    else q4t_to_tiles(w + (size_t) strip * k * Q4T_BYTES, dst, k);
}
// 続きの bytes バイトを L2 に先に頼んでおく (待たない)。次に使う 40KB を頼むと、重みを開く速さが約10倍になる。80KB 以上先だと、4スレッドでは L2 からあふれて遅くなる。
// CPU と共有していない番地を頼むと、NPU 側のプログラムごと落ちる (2026-12-29)
static inline void fetch(const uint8_t * p, int bytes) { Q6_l2fetch_AP((void *) p, (uint64_t) 128 << 32 | 128u << 16 | (unsigned) bytes / 128); }
static inline int groups_of(int T) { return (T + 31) / 32; }
// expert が作業に使うタイルの数
static inline int expert_tiles(int n, int ff, int T) { return n / 32 + groups_of(T) * (2 * ff / 32 + 2); }
// act: T トークンの入力のタイル (32トークンごとに n/32 個)、at: 足し込む先の行の番号、w: トークンごとの重み
// 重みを開くのは重いので、開いた 32列分で全トークンを計算してから次へ進む
static inline void expert(const Expert * e, const uint8_t * act, const int16_t * at, const hf * w, int T, hf * y, uint8_t * vtcm, const SiluTable * silu) {
    const int kn = e->n / 32, kf = e->ff / 32, G = groups_of(T);
    uint8_t *wgt = vtcm, *g = wgt + kn * HTP_TILE, *u = g + G * kf * HTP_TILE, *out = u + G * kf * HTP_TILE;
    const int tile = e->wide ? Q8T_BYTES : Q4T_BYTES, in = kn * tile, back = kf * tile, far = kn / kf;   // far 本の down が、gate や up の1本と同じ大きさ
    fetch(e->gate, in);
    fetch(e->up, in);
    for (int s = 0; s < kf; s++) {
        if (s + 1 < kf) {
            fetch(e->gate + (s + 1) * in, in);
            fetch(e->up + (s + 1) * in, in);
        } else fetch(e->down, far * back);
        open_strip(e->gate, e->wide, s, kn, wgt);
        for (int i = 0; i < G; i++) hmx_mul(act + i * kn * HTP_TILE, wgt, kn, g + (i * kf + s) * HTP_TILE);
        open_strip(e->up, e->wide, s, kn, wgt);
        for (int i = 0; i < G; i++) hmx_mul(act + i * kn * HTP_TILE, wgt, kn, u + (i * kf + s) * HTP_TILE);
    }
    glu_tiles(g, u, G * kf, silu);
    for (int s = 0; s < kn; s += 2) {
        if (s + far + 2 <= kn) fetch(e->down + (s + far) * back, 2 * back);
        for (int k = 0; k < 2; k++) {
            open_strip(e->down, e->wide, s + k, kf, wgt);
            for (int i = 0; i < G; i++) hmx_mul(g + i * kf * HTP_TILE, wgt, kf, out + (i * 2 + k) * HTP_TILE);
        }
        for (int i = 0; i < G; i++) scatter_tiles(out + i * 2 * HTP_TILE, at + i * 32, w + i * 32, min_i(32, T - i * 32), y + s * 32, e->n);
    }
}
