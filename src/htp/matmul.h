// NPU (Hexagon v73) の行列積。重みは CPU と同じ並び (src/pack.hpp の Q4_T と Q8_T、振り分け用の BF16) をそのまま読む。
// 計算の単位は 32x32 の fp16 のタイル (2048バイト)。2行ずつを組にして、列ごとに交互に並べる。
//   入力のタイル: 行 = トークン、列 = 入力の番号。重みのタイル: 行 = 入力の番号、列 = 出力の番号
// HVX の小数は qfloat の命令だけを使う (IEEE 形式の演算の命令は、実機にあるかを確かめていない)
#pragma once
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hmx_hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include <stddef.h>
#include <stdint.h>

typedef __fp16 hf;
enum { HTP_TILE = 2048, HTP_DEEP = 32, Q4T_BYTES = 640, Q8T_BYTES = 1088 };   // HTP_DEEP: 1つの命令で続けて足すタイルの数
#define LOAD(p) (*(const HVX_UVector *) (p))
#define STORE(p) (*(HVX_UVector *) (p))
static inline int min_i(int a, int b) { return a < b ? a : b; }
static inline HVX_Vector mul_hf(HVX_Vector a, HVX_Vector b) { return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a, b)); }
static inline HVX_Vector mul_add_hf(HVX_Vector a, HVX_Vector b, HVX_Vector c) {
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(a, b), c));
}
// fp32 の 32個ずつを fp16 にして、a を偶数番目、b を奇数番目に置く
static inline HVX_Vector narrow(HVX_Vector a, HVX_Vector b) {
    const HVX_Vector z = Q6_V_vzero();
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(b, z), Q6_Vqf32_vadd_VsfVsf(a, z)));
}

// ---- 重みをタイルに開く ----
// 4bit の値 0〜15 を fp16 にする表。命令は、番号の位置の 32bit の下半分を読む
static const uint32_t q4_table[32] __attribute__((aligned(128))) = { 0x0000, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800, 0x4880, 0x4900,
    0x4980, 0x4a00, 0x4a80, 0x4b00, 0x4b80 };
// Q4_T の n タイル (32行 x 32n 列)。値 = 4bit * 倍率 + 下駄
static inline void q4t_to_tiles(const uint8_t * src, uint8_t * dst, int n) {
    const HVX_Vector table = *(const HVX_Vector *) q4_table, low = Q6_Vb_vsplat_R(15);
    HVX_Vector * o = (HVX_Vector *) dst;
    for (int t = 0; t < n; t++, src += Q4T_BYTES) {
        const HVX_Vector meta = LOAD(src + 512), scale = Q6_Vh_vshuffe_VhVh(meta, meta), offset = Q6_Vh_vshuffo_VhVh(meta, meta);
        for (int p = 0; p < 4; p++) {
            const HVX_Vector v = LOAD(src + p * 128), half[2] = { Q6_V_vand_VV(v, low), Q6_Vub_vlsr_VubR(v, 4) };
            for (int h = 0; h < 2; h++) {
                const HVX_VectorPair q = Q6_Wh_vlut16_VbVhR(half[h], table, 0);   // 下: 列 0 と 2、上: 列 1 と 3
                *o++ = mul_add_hf(Q6_Vh_vshuffe_VhVh(Q6_V_hi_W(q), Q6_V_lo_W(q)), scale, offset);
                *o++ = mul_add_hf(Q6_Vh_vshuffo_VhVh(Q6_V_hi_W(q), Q6_V_lo_W(q)), scale, offset);
            }
        }
    }
}
// Q8_T の n タイル。値 = 8bit * 倍率
static inline void q8t_to_tiles(const uint8_t * src, uint8_t * dst, int n) {
    HVX_Vector * o = (HVX_Vector *) dst;
    for (int t = 0; t < n; t++, src += Q8T_BYTES) {
        const HVX_Vector m = LOAD(src + 960);   // 後ろの 64バイトが倍率
        const HVX_Vector scale = Q6_V_hi_W(Q6_W_vshuff_VVR(m, m, -2));
        for (int p = 0; p < 8; p++) {
            const HVX_VectorPair q = Q6_Wh_vsxt_Vb(LOAD(src + p * 128));
            *o++ = mul_hf(Q6_Vhf_equals_Vh(Q6_Vh_vshuffe_VhVh(Q6_V_hi_W(q), Q6_V_lo_W(q))), scale);
            *o++ = mul_hf(Q6_Vhf_equals_Vh(Q6_Vh_vshuffo_VhVh(Q6_V_hi_W(q), Q6_V_lo_W(q))), scale);
        }
    }
}
// BF16 の32行 (行の間隔 ld 個) の n タイル。n は偶数。行と列を入れ替える
static inline void bf16_to_tiles(const uint16_t * w, int ld, uint8_t * dst, int n) {
    const HVX_Vector top = Q6_V_vsplat_R(0xffff0000);
    for (int t = 0; t < n; t += 2, w += 64) {
        HVX_Vector a[2][16];
        for (int i = 0; i < 16; i++) {
            HVX_Vector r[2];
            for (int k = 0; k < 2; k++) {
                const HVX_Vector v = LOAD(w + (size_t) (2 * i + k) * ld);
                r[k] = narrow(Q6_Vw_vasl_VwR(v, 16), Q6_V_vand_VV(v, top));
            }
            const HVX_VectorPair p = Q6_W_vshuff_VVR(r[1], r[0], -64);
            a[0][i] = Q6_V_lo_W(p), a[1][i] = Q6_V_hi_W(p);
        }
        // 2列ずつの組 (32bit) を単位に、行の番号の上の桁から順に入れ替える
        for (int k = 0; k < 2; k++) {
            for (int s = 8, left = 5; left; left--, s = s > 1 ? s / 2 : 8)
                for (int i = 0; i < 16; i++)
                    if (!(i & s)) {
                        const HVX_VectorPair p = Q6_W_vshuff_VVR(a[k][i | s], a[k][i], -4);
                        a[k][i] = Q6_V_lo_W(p), a[k][i | s] = Q6_V_hi_W(p);
                    }
            for (int i = 0; i < 16; i++) ((HVX_Vector *) (dst + (t + k) * HTP_TILE))[(i & 7) << 1 | i >> 3] = a[k][i];
        }
    }
}

// ---- 入力と出力の並べ替え ----
static inline void to_hf(const float * x, hf * y, int n) {
    for (int i = 0; i < n; i += 64) {
        const HVX_VectorPair p = Q6_W_vdeal_VVR(LOAD(x + i + 32), LOAD(x + i), -4);
        STORE(y + i) = narrow(Q6_V_lo_W(p), Q6_V_hi_W(p));
    }
}
static inline void to_sf(const hf * x, float * y, int n) {
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
    for (int i = 0; i < n; i += 64) {
        const HVX_VectorPair q = Q6_Wqf32_vmpy_VhfVhf(LOAD(x + i), one);
        const HVX_VectorPair p = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(q)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(q)), -4);
        STORE(y + i) = Q6_V_lo_W(p), STORE(y + i + 32) = Q6_V_hi_W(p);
    }
}
// 行 at[0..T-1] (T は 32まで。at が 0 なら 0..T-1) を集めて、入力のタイル n 個にする。n は偶数。足りない行は 0
static inline void gather_tiles(const hf * x, int ld, const int16_t * at, int T, uint8_t * dst, int n) {
    for (int r = 0; r < 32; r += 2) {
        const hf *a = x + (size_t) (r < T ? (at ? at[r] : r) : 0) * ld, *b = x + (size_t) (r + 1 < T ? (at ? at[r + 1] : r + 1) : 0) * ld;
        for (int t = 0; t < n; t += 2) {
            const HVX_Vector u = r < T ? LOAD(a + t * 32) : Q6_V_vzero(), v = r + 1 < T ? LOAD(b + t * 32) : Q6_V_vzero();
            const HVX_VectorPair p = Q6_W_vshuff_VVR(v, u, -2);
            *(HVX_Vector *) (dst + t * HTP_TILE + r * 64) = Q6_V_lo_W(p);
            *(HVX_Vector *) (dst + (t + 1) * HTP_TILE + r * 64) = Q6_V_hi_W(p);
        }
    }
}
// 出力のタイル2つ (64列) の T 行を、重み w を掛けて、行 at[] に足す
static inline void scatter_tiles(const uint8_t * tiles, const int16_t * at, const hf * w, int T, hf * y, int ld) {
    for (int r = 0; r < T; r += 2) {
        const HVX_VectorPair p = Q6_W_vdeal_VVR(*(const HVX_Vector *) (tiles + HTP_TILE + r * 64), *(const HVX_Vector *) (tiles + r * 64), -2);
        for (int k = 0; k < 2 && r + k < T; k++) {
            hf * d = y + (size_t) at[r + k] * ld;
            STORE(d) = mul_add_hf(k ? Q6_V_hi_W(p) : Q6_V_lo_W(p), Q6_Vh_vsplat_R(((const int16_t *) w)[r + k]), LOAD(d));
        }
    }
}

// ---- HMX ----
// 列ごとの倍率 1 と下駄 0。256バイト
static inline void hmx_unit_scale(uint8_t * p) {
    ((HVX_Vector *) p)[0] = Q6_V_vsplat_R(0x3c00);
    ((HVX_Vector *) p)[1] = Q6_V_vzero();
}
// 入力 [32 x 32n] と重み [32n x 32] の積を、出力のタイル1つに書く。どれも VTCM の中
static inline void hmx_mul(const uint8_t * act, const uint8_t * wgt, int n, uint8_t * out) {
    Q6_mxclracc_hf();
    for (int t = 0; t < n; t += HTP_DEEP) {
        const int k = min_i(n - t, HTP_DEEP);
        // 入力と重みの読み込みは、必ず同じパケットに入れる (2つで1つの行列積の命令になる)
        asm volatile(
            "{ activation.hf = mxmem(%0, %2):deep\n weight.hf = mxmem(%1, %2) }" ::"r"(act + t * HTP_TILE), "r"(wgt + t * HTP_TILE), "r"(k * HTP_TILE - 1)
            : "memory");
    }
    Q6_mxmem_AR_after_hf(out, 0);
}
