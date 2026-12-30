// NPU (Hexagon v73) の行列積。重みは CPU と同じ並び (src/pack.hpp の Q4_T と Q8_T、振り分け用の BF16) をそのまま読む。
// 計算の単位は 32x32 の fp16 のタイル (2048バイト)。2行ずつを組にして、列ごとに交互に並べる。
//   入力のタイル: 行 = トークン、列 = 入力の番号。重みのタイル: 行 = 入力の番号、列 = 出力の番号
// HVX の小数は qfloat の命令だけを使う (IEEE 形式の演算の命令は、この実機ではエラーなしで 0 を返す)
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
// Q4_T の n タイル (32行 x 32n 列)。値 = 4bit * 倍率 + 下駄 のうち、4bit * 倍率 だけを開く。下駄は、n / 32 タイル (n が 16 なら 1) にまとめて後ろに置く。
// 入力の後ろに 32個ずつの合計 (sum_weights との積) を足しておけば、同じ行列積の中で下駄の分も足される。足し算と、混んでいる演算器の仕事が減り、2倍以上速い。
// src と dst は VTCM の中で、src は 128 の倍数から。n は偶数。src の終わりから 640 バイト先までを読む (値は捨てる) ので、VTCM の端に置かない
//
// 命令は手で並べてある。表引き (vlut16)、型の変換 (hf = qf16)、シフトは同じ演算器を使い、1パケットに1つしか出せない。元の 128バイトごとに表引き 2 と変換 4 が
// 要るので 6パケットが下限で、このループはちょうどそれで回る (1タイル 48 サイクル。コンパイラーに任せると 56〜92。2026-12-30 に実測)。
// 掛け算、変換、表引きの入力は、2つ前までのパケットで作っておく (直前だと 2 サイクル待つ)。そのため、前の 2本の残りと重ねて進める。
//   1本分: 表引き(下) 1、並べ替え 2・3、上の 4bit 3、倍率を掛ける 4・5、表引き(上) 5、並べ替え 6・10、倍率を掛ける 8・12、変換と書き込み 6・8・10・15
//   v0 元、v3:2 と v7:6 表引き、v4 上の 4bit、v8〜v11 並べ替えた 4本、v12〜v15 倍率との積、v17 v18 倍率 (偶数と奇数のタイル)、v19 v20 その元、v21 下駄、v22 表
// 上の 4bit は、シフトの代わりに 4096 / 65536 倍の掛け算で下ろす。表引きは下の 4bit だけを見る
// k: この本の倍率、b: 前の本の倍率、if1 if2: 1本前と 2本前の書き込みの条件、x: 空いた所に入れる仕事。Q4_TURN はタイルの最後の本で、次の倍率 next も読む
#define Q4_VEC(k, b, if1, if2, x)                                                                                                 \
    "{ v0.cur = vmem(%[s]++#1)\n v3:2.h = vlut16(v0.b, v22.h, r7):nomatch\n" x "}\n"                                              \
    "{ v16.hf = v13.qf16\n " if1 " vmem(%[o]+#-3) = v16.new\n v14.qf16 = vmpy(v10.hf, " b ".hf)\n v8.h = vshuffe(v3.h, v2.h) }\n" \
    "{ v16.hf = v15.qf16\n " if2 " vmem(%[o]+#-5) = v16.new\n v4.h = vmpy(v0.h, r6.h):<<1:sat\n v9.h = vshuffo(v3.h, v2.h) }\n"   \
    "{ v16.hf = v14.qf16\n " if1 " vmem(%[o]+#-2) = v16.new\n v12.qf16 = vmpy(v8.hf, " k ".hf)\n v11.h = vshuffo(v7.h, v6.h) }\n" \
    "{ v7:6.h = vlut16(v4.b, v22.h, r7):nomatch\n v13.qf16 = vmpy(v9.hf, " k ".hf)\n %[o] = add(%[o], #512) }\n"                  \
    "{ v16.hf = v12.qf16\n vmem(%[o]+#-4) = v16.new\n v15.qf16 = vmpy(v11.hf, " b ".hf)\n v10.h = vshuffe(v7.h, v6.h) }\n"
#define Q4_TURN(k, next)                                                                                                  \
    "{ v0.cur = vmem(%[s]++#2)\n v3:2.h = vlut16(v0.b, v22.h, r7):nomatch\n v11.h = vshuffo(v7.h, v6.h) }\n"              \
    "{ v16.hf = v13.qf16\n vmem(%[o]+#-3) = v16.new\n v14.qf16 = vmpy(v10.hf, " k ".hf)\n v8.h = vshuffe(v3.h, v2.h) }\n" \
    "{ v16.hf = v15.qf16\n vmem(%[o]+#-5) = v16.new\n v4.h = vmpy(v0.h, r6.h):<<1:sat\n " next " = vmem(%[s]+#4) }\n"     \
    "{ v16.hf = v14.qf16\n vmem(%[o]+#-2) = v16.new\n v12.qf16 = vmpy(v8.hf, " k ".hf)\n v9.h = vshuffo(v3.h, v2.h) }\n"  \
    "{ v7:6.h = vlut16(v4.b, v22.h, r7):nomatch\n v15.qf16 = vmpy(v11.hf, " k ".hf)\n %[o] = add(%[o], #512) }\n"         \
    "{ v16.hf = v12.qf16\n vmem(%[o]+#-4) = v16.new\n v13.qf16 = vmpy(v9.hf, " k ".hf)\n v10.h = vshuffe(v7.h, v6.h) }\n"
static inline void q4t_scaled(const uint8_t * src, uint8_t * dst, int n) {
    uint8_t *o = dst, *last = dst + n * HTP_TILE;
    // clang-format off
    asm volatile(
        "r7 = #0\n r6 = ##0x08000800\n p0 = cmp.gt(r7, #0)\n v22 = vmem(%[table]+#0)\n v19 = vmem(%[s]+#4)\n"
        "loop0(1f, %[count])\n .falign\n 1:\n"   // 1周が2タイル。最初の周だけは、前の本の書き込みを止める (p0)
        Q4_VEC("v17", "v18", "if (p0)", "if (p0)", "v17.h = vshuffe(v19.h, v19.h)\n")
        Q4_VEC("v17", "v17", "", "if (p0)", "")
        Q4_VEC("v17", "v17", "", "", "p0 = cmp.eq(r7, #0)\n")
        Q4_TURN("v17", "v20")
        Q4_VEC("v18", "v17", "", "", "v18.h = vshuffe(v20.h, v20.h)\n")
        Q4_VEC("v18", "v18", "", "", "v21.h = vshuffo(v20.h, v19.h)\n")
        Q4_VEC("v18", "v18", "", "", "vmem(%[last]++#1) = v21\n")
        Q4_TURN("v18", "v19")
        "{ nop }:endloop0\n"
        "v16.hf = v13.qf16\n { vmem(%[o]+#-3) = v16\n v14.qf16 = vmpy(v10.hf, v18.hf) }\n"   // 最後の2本の残り
        "v16.hf = v15.qf16\n { vmem(%[o]+#-5) = v16\n v11.h = vshuffo(v7.h, v6.h) }\n"
        "v16.hf = v14.qf16\n { vmem(%[o]+#-2) = v16\n v15.qf16 = vmpy(v11.hf, v18.hf) }\n"
        "v16.hf = v15.qf16\n vmem(%[o]+#-1) = v16\n"
        : [s] "+r"(src), [o] "+r"(o), [last] "+r"(last)
        : [table] "r"(q4_table), [count] "r"(n / 2)
        : "memory", "r6", "r7", "p0", "lc0", "sa0", "v0", "v2", "v3", "v4", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22");
    // clang-format on
    for (int t = n; t % 32; t += 2, last += 128) *(HVX_Vector *) last = Q6_V_vzero();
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
// 32bit を単位に 32 x 32 の行と列を入れ替える。fp16 の 32行 x 64列は、これで列 (= 入力の番号) を行に持つタイル2つになる。逆も同じ
static inline void transpose(HVX_Vector * a) {
    for (int k = 0; k < 5; k++) {
        HVX_Vector b[32];
        for (int i = 0; i < 16; i++) {
            const HVX_VectorPair p = Q6_W_vshuff_VVR(a[i + 16], a[i], -4);
            b[2 * i] = Q6_V_lo_W(p), b[2 * i + 1] = Q6_V_hi_W(p);
        }
        for (int i = 0; i < 32; i++) a[i] = b[i];
    }
}
// BF16 の32行 (行の間隔 ld 個) の n タイル。n は偶数。行と列を入れ替える
static inline void bf16_to_tiles(const uint16_t * w, int ld, uint8_t * dst, int n) {
    const HVX_Vector top = Q6_V_vsplat_R(0xffff0000);
    for (int t = 0; t < n; t += 2, w += 64) {
        HVX_Vector a[32];
        for (int i = 0; i < 32; i++) {
            const HVX_Vector v = LOAD(w + (size_t) i * ld);
            a[i] = narrow(Q6_Vw_vasl_VwR(v, 16), Q6_V_vand_VV(v, top));
        }
        transpose(a);
        for (int i = 0; i < 32; i++) ((HVX_Vector *) (dst + t * HTP_TILE))[i] = a[i];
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
// 列ごとの倍率 1 と下駄 0。その後ろに、結果を 1/64 にするもの。256バイトずつ
static inline void hmx_unit_scale(uint8_t * p) {
    ((HVX_Vector *) p)[0] = Q6_V_vsplat_R(0x3c00);
    ((HVX_Vector *) p)[1] = Q6_V_vzero();
    ((HVX_Vector *) p)[2] = Q6_V_vsplat_R(0x2400);
    ((HVX_Vector *) p)[3] = Q6_V_vzero();
}
// 入力の 32個ずつの合計を、行列積で作るための重み 32タイル: タイル t は、列 t だけが 1
static inline void sum_weights(uint8_t * p) {
    for (int t = 0; t < 32; t++) {
        const HVX_Vector v = Q6_V_vmux_QVV(Q6_Q_vsetq_R(4), Q6_V_vsplat_R(0x3c003c00), Q6_V_vzero());
        const HVX_Vector at = Q6_V_vror_VR(v, 128 - 4 * t);
        for (int i = 0; i < 16; i++) ((HVX_Vector *) (p + t * HTP_TILE))[i] = at;
    }
}
static inline void hmx_add(const uint8_t * act, const uint8_t * wgt, int n) {   // n: 32 まで
    // 入力と重みの読み込みは、必ず同じパケットに入れる (2つで1つの行列積の命令になる)
    asm volatile("{ activation.hf = mxmem(%0, %2):deep\n weight.hf = mxmem(%1, %2) }" ::"r"(act), "r"(wgt), "r"(n * HTP_TILE - 1) : "memory");
}
// 入力 [32 x 32n] と重み [32n x 32] の積を、出力のタイル1つに書く。どれも VTCM の中
static inline void hmx_mul(const uint8_t * act, const uint8_t * wgt, int n, uint8_t * out) {
    Q6_mxclracc_hf();
    for (int t = 0; t < n; t += HTP_DEEP) hmx_add(act + t * HTP_TILE, wgt + t * HTP_TILE, min_i(n - t, HTP_DEEP));
    Q6_mxmem_AR_after_hf(out, 0);
}
static inline void hmx_mul_some(const uint8_t * act, const uint8_t * wgt, uint32_t on, uint8_t * out) {   // on の立っているタイルだけを足す
    Q6_mxclracc_hf();
    for (int t = 0; on >> t;) {
        t += __builtin_ctz(on >> t);
        const int n = __builtin_ctz(~(on >> t));
        hmx_add(act + t * HTP_TILE, wgt + t * HTP_TILE, n), t += n;
    }
    Q6_mxmem_AR_after_hf(out, 0);
}
