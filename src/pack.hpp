// 重みを4行ずつまとめた並びに変換し、4行の内積を同時に求める。8要素ごとに [行0|行1] [行2|行3] と並べるので、
// 1本の入力では sdot、複数の入力では smmla がそのまま使える。
#pragma once
#include "quant.hpp"
#include <algorithm>

struct Mat {
    Type type = F32;
    int n = 0, m = 0;
    const uint8_t * p = nullptr;
    size_t stride = 0;   // n: 入力数, m: 出力数, stride: 1組 (4行。Q4_T と Q8_T は32行) のバイト数
    bool tiled() const { return type == Q4_T || type == Q8_T; }
    int rows() const { return tiled() ? 32 : 4; }
    int groups() const { return m / rows(); }
};
// 4行分のバイト数。Q4_K は 256列ごとに { scale[8][4], min[8][4], d[4], dmin[4] (f16), 4bit 512バイト }、Q8_0 は 32列ごとに { d[4] (f16), 128バイト }
inline size_t pack_stride(Type t, int n) { return t == Q4_K ? (size_t) n / 256 * 592 : t == Q8_0 ? (size_t) n / 32 * 136 : 4 * row_bytes(t, n); }

inline void pack4(Type t, int n, const uint8_t * src, uint8_t * dst) {   // src は連続した4行
    const size_t rb = row_bytes(t, n);
    if (t == Q4_K)
        for (int b = 0; b < n / 256; b++, dst += 592) {
            for (int r = 0; r < 4; r++) {
                const uint8_t *w = src + rb * r + (size_t) b * 144, *s = w + 4, *q = w + 16;
                for (int i = 0; i < 8; i++) {
                    dst[i * 4 + r] = i < 4 ? s[i] & 63 : (s[i + 4] & 15) | ((s[i - 4] >> 6) << 4);
                    dst[32 + i * 4 + r] = i < 4 ? s[i + 4] & 63 : (s[i + 4] >> 4) | ((s[i] >> 6) << 4);
                    // 小区画 i の j 番目 (0..31)
                    auto at = [&](int j) {
                        uint8_t v = q[i / 2 * 32 + j];
                        return (uint8_t) (i & 1 ? v >> 4 : v & 15);
                    };
                    uint8_t * o = dst + 80 + i * 64 + (r / 2) * 16 + (r & 1) * 8;
                    for (int j = 0; j < 8; j++) {
                        o[j] = at(j) | at(8 + j) << 4;
                        o[32 + j] = at(16 + j) | at(24 + j) << 4;
                    }
                }
                memcpy(dst + 64 + r * 2, w, 2);
                memcpy(dst + 72 + r * 2, w + 2, 2);
            }
        }
    else if (t == Q8_0)
        for (int b = 0; b < n / 32; b++, dst += 136) {
            for (int r = 0; r < 4; r++) {
                const uint8_t * w = src + rb * r + (size_t) b * 34;
                memcpy(dst + r * 2, w, 2);
                for (int g = 0; g < 4; g++) memcpy(dst + 8 + g * 32 + (r / 2) * 16 + (r & 1) * 8, w + 2 + g * 8, 8);
            }
        }
    else memcpy(dst, src, rb * 4);
}

inline void mul4_q4k(const uint8_t * w, const Input & in, float * y) {
    const uint8x16_t lo = vdupq_n_u8(15);
    float32x4_t sum = vdupq_n_f32(0);
    const int8_t * x = in.qk.data();
    for (int b = 0; b < in.n / 256; b++, w += 592) {
        const uint8_t * q = w + 80;
        int32x4_t acc = vdupq_n_s32(0), mins = acc;
        const int16_t * bs = &in.bs[b * 8];
        for (int i = 0; i < 8; i++, q += 64, x += 32) {
            const int8x16_t x0 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) x)), x1 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (x + 8)));
            const int8x16_t x2 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (x + 16))),
                            x3 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (x + 24)));
            const uint8x16_t a = vld1q_u8(q), c = vld1q_u8(q + 16), d = vld1q_u8(q + 32), e = vld1q_u8(q + 48);
            auto L = [&](uint8x16_t v) { return vreinterpretq_s8_u8(vandq_u8(v, lo)); };
            auto H = [](uint8x16_t v) { return vreinterpretq_s8_u8(vshrq_n_u8(v, 4)); };
            int32x4_t r01 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), L(a), x0), H(a), x1), r23 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), L(c), x0), H(c), x1);
            r01 = vdotq_s32(vdotq_s32(r01, L(d), x2), H(d), x3);
            r23 = vdotq_s32(vdotq_s32(r23, L(e), x2), H(e), x3);
            uint32_t s4, m4;
            memcpy(&s4, w + i * 4, 4);
            memcpy(&m4, w + 32 + i * 4, 4);
            const int16x4_t sc = vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(s4)))),
                            mn = vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(m4))));
            acc = vmlaq_s32(acc, vpaddq_s32(r01, r23), vmovl_s16(sc));
            mins = vmlal_n_s16(mins, mn, bs[i]);
        }
        const float32x4_t d = vcvt_f32_f16(vld1_f16((const float16_t *) (w + 64))), dm = vcvt_f32_f16(vld1_f16((const float16_t *) (w + 72)));
        sum = vfmaq_n_f32(sum, vfmsq_f32(vmulq_f32(d, vcvtq_f32_s32(acc)), dm, vcvtq_f32_s32(mins)), in.dk[b]);
    }
    vst1q_f32(y, sum);
}
inline void mul4_q8(const uint8_t * w, const Input & in, float * y) {
    float32x4_t sum = vdupq_n_f32(0);
    const int8_t * x = in.q8.data();
    for (int b = 0; b < in.n / 32; b++, w += 136) {
        int32x4_t r01 = vdupq_n_s32(0), r23 = r01;
        for (int g = 0; g < 4; g++, x += 8) {
            const int8x16_t v = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) x));
            r01 = vdotq_s32(r01, vld1q_s8((const int8_t *) w + 8 + g * 32), v);
            r23 = vdotq_s32(r23, vld1q_s8((const int8_t *) w + 24 + g * 32), v);
        }
        sum = vfmaq_f32(sum, vcvtq_f32_s32(vpaddq_s32(r01, r23)), vmulq_n_f32(vcvt_f32_f16(vld1_f16((const float16_t *) w)), in.d8[b]));
    }
    vst1q_f32(y, sum);
}
// NPU 用の並び (Q4_T)。32行×32列のタイルが列方向に続く。タイルは { 4bit 512バイト = [4][32行][4列]、下位が列 p*8+j、上位が列 p*8+4+j } と { 倍率, 下駄 (f16) } × 32行
constexpr size_t TILE_BYTES = 640;
// Q8_T も同じく32行×32列のタイル。{ 8bit 1024バイト = [8][32行][4列] } と { 倍率 (f16) } × 32行。値も倍率も Q8_0 と同じで、mul4_q8 と同じ順に足すので結果もビット単位で同じになる
constexpr size_t TILE8_BYTES = 1088;
inline size_t tile_stride(Type t, int n) { return (size_t) n / 32 * (t == Q8_T ? TILE8_BYTES : TILE_BYTES); }
inline void mul32_q8t(const uint8_t * w, const int8_t * x, const float * d, int n, float * y) {
    float32x4_t sum[8];
    for (auto & s : sum) s = vdupq_n_f32(0);
    for (int k = 0; k < n / 32; k++, w += TILE8_BYTES, x += 32) {
        int32x4_t a[8];
        for (auto & v : a) v = vdupq_n_s32(0);
        const int8x16_t x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16);
        const int8_t * q = (const int8_t *) w;
#define PLANE(p, X, L) \
    for (int r = 0; r < 8; r++) a[r] = vdotq_laneq_s32(a[r], vld1q_s8(q + (p) * 128 + r * 16), X, L);
        PLANE(0, x0, 0);
        PLANE(1, x0, 1);
        PLANE(2, x0, 2);
        PLANE(3, x0, 3);
        PLANE(4, x1, 0);
        PLANE(5, x1, 1);
        PLANE(6, x1, 2);
        PLANE(7, x1, 3);
#undef PLANE
        for (int r = 0; r < 8; r++)
            sum[r] = vfmaq_f32(sum[r], vcvtq_f32_s32(a[r]), vmulq_n_f32(vcvt_f32_f16(vld1_f16((const float16_t *) (w + 1024) + r * 4)), d[k]));
    }
    for (int r = 0; r < 8; r++) vst1q_f32(y + r * 4, sum[r]);
}
inline void mul32_q4t(const uint8_t * w, const Input & in, float * y) {
    const uint8x16_t lo = vdupq_n_u8(15);
    float32x4_t sum[8];
    for (auto & s : sum) s = vdupq_n_f32(0);
    const int8_t * x = in.qk.data();
    for (int k = 0; k < in.n / 32; k++, w += TILE_BYTES, x += 32) {
        int32x4_t a[8];
        for (auto & v : a) v = vdupq_n_s32(0);
        const int8x16_t x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16);
#define PLANE(p, X, L0, L1)                                                                                                                       \
    for (int r = 0; r < 8; r++) {                                                                                                                 \
        const uint8x16_t v = vld1q_u8(w + (p) * 128 + r * 16);                                                                                    \
        a[r] = vdotq_laneq_s32(vdotq_laneq_s32(a[r], vreinterpretq_s8_u8(vandq_u8(v, lo)), X, L0), vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), X, L1); \
    }
        PLANE(0, x0, 0, 1);
        PLANE(1, x0, 2, 3);
        PLANE(2, x1, 0, 1);
        PLANE(3, x1, 2, 3);
#undef PLANE
        const float d = in.dk[k / 8], b = d * in.bs[k];
        for (int r = 0; r < 8; r += 2) {
            const float16x8x2_t s = vld2q_f16((const float16_t *) (w + 512) + r * 8);
            sum[r] = vfmaq_n_f32(
                vfmaq_f32(sum[r], vcvt_f32_f16(vget_low_f16(s.val[0])), vmulq_n_f32(vcvtq_f32_s32(a[r]), d)), vcvt_f32_f16(vget_low_f16(s.val[1])), b);
            sum[r + 1] = vfmaq_n_f32(vfmaq_f32(sum[r + 1], vcvt_f32_f16(vget_high_f16(s.val[0])), vmulq_n_f32(vcvtq_f32_s32(a[r + 1]), d)),
                vcvt_f32_f16(vget_high_f16(s.val[1])), b);
        }
    }
    for (int r = 0; r < 8; r++) vst1q_f32(y + r * 4, sum[r]);
}
// Q4_0 (32個ごとに { 倍率 f16, 4bit 16バイト }、値 = 倍率 * (q - 8)) を、値を変えずに他の形式へ移す
inline void q40_to_q4t(int n, const uint8_t * src, uint8_t * dst) {   // 連続した32行
    memset(dst, 0, (size_t) n / 32 * TILE_BYTES);
    for (int r = 0; r < 32; r++)
        for (int b = 0; b < n / 32; b++, src += 18) {
            uint8_t * t = dst + (size_t) b * TILE_BYTES;
            float16_t d[2];
            memcpy(d, src, 2);
            d[1] = (float16_t) (-8.0f * (float) d[0]);
            memcpy(t + 512 + r * 4, d, 4);
            for (int j = 0; j < 32; j++) t[j / 8 * 128 + r * 4 + j % 4] |= (j < 16 ? src[2 + j] & 15 : src[2 + j - 16] >> 4) << (j & 4 ? 4 : 0);
        }
}
inline void q40_to_q8(int n, const uint8_t * src, uint8_t * dst) {   // 1行
    for (int b = 0; b < n / 32; b++, src += 18, dst += 34) {
        memcpy(dst, src, 2);
        for (int j = 0; j < 16; j++) {
            dst[2 + j] = (uint8_t) ((src[2 + j] & 15) - 8);
            dst[18 + j] = (uint8_t) ((src[2 + j] >> 4) - 8);
        }
    }
}
// Q4_T の1行の4bit値が、元の Q4_K の行と同じかを調べる
inline bool same_q4t_row(const uint8_t * strip, int r, const uint8_t * row, int n) {
    for (int c = 0; c < n; c++) {
        const int i = c % 256 / 32, j = c % 32;
        const uint8_t o = row[c / 256 * 144 + 16 + i / 2 * 32 + j], t = strip[(size_t) (c / 32) * TILE_BYTES + j / 8 * 128 + r * 4 + j % 4];
        if ((i & 1 ? o >> 4 : o & 15) != (j & 4 ? t >> 4 : t & 15)) return false;
    }
    return true;
}
inline bool same_q8t_row(const uint8_t * strip, int r, const uint8_t * row, int n) {
    for (int b = 0; b < n / 32; b++) {
        const uint8_t *t = strip + (size_t) b * TILE8_BYTES, *o = row + (size_t) b * 34;
        if (memcmp(t + 1024 + r * 2, o, 2)) return false;
        for (int p = 0; p < 8; p++)
            if (memcmp(t + p * 128 + r * 4, o + 2 + p * 4, 4)) return false;
    }
    return true;
}
// BF16 の4行と入力 N 本。行と入力ごとの足す順序は dot_bf16 と同じで、独立した和を並べて待ち時間を埋める
template <int N> inline void mul4_bf16(const uint8_t * w, size_t rb, const float * const * x, int n, float32x4_t * out) {
    float32x4_t s[N][4];
    for (auto & r : s)
        for (auto & v : r) v = vdupq_n_f32(0);
    for (int i = 0; i < n; i += 8)
        for (int r = 0; r < 4; r++) {
            const uint16x8_t h = vld1q_u16((const uint16_t *) (w + rb * r + i * 2));
            const float32x4_t a = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)), b = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16));
            for (int k = 0; k < N; k++) s[k][r] = vfmaq_f32(vfmaq_f32(s[k][r], a, vld1q_f32(x[k] + i)), b, vld1q_f32(x[k] + i + 4));
        }
    for (int k = 0; k < N; k++) out[k] = vpaddq_f32(vpaddq_f32(s[k][0], s[k][1]), vpaddq_f32(s[k][2], s[k][3]));
}
// 行 4g..4g+3 の出力を求める
inline void mul4(const Mat & a, int g, const Input & in, float * y) {
    const uint8_t * w = a.p + a.stride * g;
    if (a.type == Q4_K) mul4_q4k(w, in, y);
    else if (a.type == Q8_0) mul4_q8(w, in, y);
    else if (a.type == BF16) {
        float32x4_t o;
        mul4_bf16<1>(w, a.stride / 4, &in.f, in.n, &o);
        vst1q_f32(y, o);
    } else
        for (int r = 0; r < 4; r++) y[r] = dot_row(a.type, w + a.stride / 4 * r, in);
}

// 1組分 (rows() 行) の出力を求める
inline void mul_group(const Mat & a, int g, const Input & in, float * y) {
    if (a.type == Q4_T) mul32_q4t(a.p + a.stride * g, in, y);
    else if (a.type == Q8_T) mul32_q8t(a.p + a.stride * g, in.q8.data(), in.d8.data(), in.n, y);
    else mul4(a, g, in, y);
}

// ---- 複数の入力をまとめて計算する (smmla)。整数の和は厳密で、浮動小数の足す順序も mul4 と同じなので、結果は mul4 とビット単位で一致する ----
// 入力2本ずつを8要素ごとに [a|b] と並べる。奇数のときの相手は 0
inline void pair_up(const int8_t * a, const int8_t * b, int n, int8_t * o) {
    for (int c = 0; c < n; c += 16, o += 32) {
        const int64x2_t x = vreinterpretq_s64_s8(vld1q_s8(a + c)), y = b ? vreinterpretq_s64_s8(vld1q_s8(b + c)) : vdupq_n_s64(0);
        vst1q_s8(o, vreinterpretq_s8_s64(vzip1q_s64(x, y)));
        vst1q_s8(o + 16, vreinterpretq_s8_s64(vzip2q_s64(x, y)));
    }
}
// xk/x8: [組][n*2]
struct View {
    int n, T;
    const Input * const * in;
    const int8_t *xk, *x8;
};

inline void mulp_q4k(const uint8_t * w, const View & v, int t0, int t1, float32x4_t * sum) {
    const uint8x16_t lo = vdupq_n_u8(15);
    alignas(64) int8_t u[1024];
    for (int b = 0; b < v.n / 256; b++, w += 592) {
        int32x4_t sc[8][2];
        int16x4_t mn[8];
        const uint8_t * q = w + 80;
        for (int i = 0; i < 8; i++, q += 64) {
            for (int k = 0; k < 4; k++) {
                const uint8x16_t a = vld1q_u8(q + k * 16);
                int8_t * o = u + i * 128 + (k & 1) * 64 + (k >> 1) * 32;
                vst1q_s8(o, vreinterpretq_s8_u8(vandq_u8(a, lo)));
                vst1q_s8(o + 16, vreinterpretq_s8_u8(vshrq_n_u8(a, 4)));
            }
            uint32_t s4, m4;
            memcpy(&s4, w + i * 4, 4);
            memcpy(&m4, w + 32 + i * 4, 4);
            const int32x4_t s = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(s4)))));
            sc[i][0] = vzip1q_s32(s, s);
            sc[i][1] = vzip2q_s32(s, s);
            mn[i] = vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(m4))));
        }
        const float32x4_t d = vcvt_f32_f16(vld1_f16((const float16_t *) (w + 64))), dm = vcvt_f32_f16(vld1_f16((const float16_t *) (w + 72)));
        for (int t = t0; t < t1; t += 2) {
            const int8_t *x = v.xk + (size_t) t * v.n + b * 512, *p = u;
            int32x4_t a01 = vdupq_n_s32(0), a23 = a01;
            for (int i = 0; i < 8; i++, x += 64, p += 128) {
                const int8x16_t x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
                int32x4_t r = vdupq_n_s32(0), s = r;
                r = vmmlaq_s32(r, vld1q_s8(p), x0);
                r = vmmlaq_s32(r, vld1q_s8(p + 16), x1);
                r = vmmlaq_s32(r, vld1q_s8(p + 32), x2);
                r = vmmlaq_s32(r, vld1q_s8(p + 48), x3);
                s = vmmlaq_s32(s, vld1q_s8(p + 64), x0);
                s = vmmlaq_s32(s, vld1q_s8(p + 80), x1);
                s = vmmlaq_s32(s, vld1q_s8(p + 96), x2);
                s = vmmlaq_s32(s, vld1q_s8(p + 112), x3);
                a01 = vmlaq_s32(a01, r, sc[i][0]);
                a23 = vmlaq_s32(a23, s, sc[i][1]);
            }
            const int32x4_t acc[2] = { vuzp1q_s32(a01, a23), vuzp2q_s32(a01, a23) };
            for (int k = 0; k < 2 && t + k < v.T; k++) {
                const int16_t * bs = &v.in[t + k]->bs[b * 8];
                const int16x8_t s8 = vld1q_s16(bs);
                int32x4_t m = vmull_laneq_s16(mn[0], s8, 0);
                m = vmlal_laneq_s16(m, mn[1], s8, 1);
                m = vmlal_laneq_s16(m, mn[2], s8, 2);
                m = vmlal_laneq_s16(m, mn[3], s8, 3);
                m = vmlal_laneq_s16(m, mn[4], s8, 4);
                m = vmlal_laneq_s16(m, mn[5], s8, 5);
                m = vmlal_laneq_s16(m, mn[6], s8, 6);
                m = vmlal_laneq_s16(m, mn[7], s8, 7);
                sum[t - t0 + k] = vfmaq_n_f32(sum[t - t0 + k], vfmsq_f32(vmulq_f32(d, vcvtq_f32_s32(acc[k])), dm, vcvtq_f32_s32(m)), v.in[t + k]->dk[b]);
            }
        }
    }
}
inline void mulp_q8(const uint8_t * w, const View & v, int t0, int t1, float32x4_t * sum) {
    for (int B = 0; B * 256 < v.n; B++, w += 8 * 136)
        for (int t = t0; t < t1; t += 2) {   // 幅は 32 の倍数
            const int8_t * x = v.x8 + (size_t) t * v.n + B * 512;
            const uint8_t * p = w;
            const bool two = t + 1 < v.T;
            const float *d0 = &v.in[t]->d8[B * 8], *d1 = two ? &v.in[t + 1]->d8[B * 8] : nullptr;
            float32x4_t s0 = sum[t - t0], s1 = vdupq_n_f32(0);
            if (two) s1 = sum[t - t0 + 1];
            for (int i = 0, e = std::min(8, v.n / 32 - B * 8); i < e; i++, x += 64, p += 136) {
                int32x4_t r = vdupq_n_s32(0), s = r;
                for (int g = 0; g < 4; g++) {
                    const int8x16_t y = vld1q_s8(x + g * 16);
                    r = vmmlaq_s32(r, vld1q_s8((const int8_t *) p + 8 + g * 32), y);
                    s = vmmlaq_s32(s, vld1q_s8((const int8_t *) p + 24 + g * 32), y);
                }
                const float32x4_t d = vcvt_f32_f16(vld1_f16((const float16_t *) p));
                s0 = vfmaq_f32(s0, vcvtq_f32_s32(vuzp1q_s32(r, s)), vmulq_n_f32(d, d0[i]));
                if (two) s1 = vfmaq_f32(s1, vcvtq_f32_s32(vuzp2q_s32(r, s)), vmulq_n_f32(d, d1[i]));
            }
            sum[t - t0] = s0;
            if (two) sum[t - t0 + 1] = s1;
        }
}
// NPU 用の並びの1組 (32行) と入力 N 本 (3本まで) の積。重みの読み出しと 4bit の取り出しを共有し、足す順序は mul32_q4t / mul32_q8t と同じ。
// smmla 用に並べ直す方式は、並べ直しの手間が大きくて半分以下の速さだった。列は c0 から n 列だけを使う (w はその先頭のタイル)
template <bool Q8, int N> inline void muln_tiled(const uint8_t * w, const Input * const * in, int c0, int n, float * y, size_t ld) {
    const uint8x16_t lo = vdupq_n_u8(15);
    float32x4_t sum[N][8];
    for (auto & q : sum)
        for (auto & v : q) v = vdupq_n_f32(0);
    for (int k = c0 / 32; k < (c0 + n) / 32; k++, w += Q8 ? TILE8_BYTES : TILE_BYTES) {
        int32x4_t a[N][8];
        int8x16_t x0[N], x1[N];
        float d[N], b[N];
        for (int t = 0; t < N; t++) {
            const int8_t * x = (Q8 ? in[t]->q8 : in[t]->qk).data() + k * 32;
            x0[t] = vld1q_s8(x);
            x1[t] = vld1q_s8(x + 16);
            if (Q8) d[t] = in[t]->d8[k];
            else {
                d[t] = in[t]->dk[k / 8];
                b[t] = d[t] * in[t]->bs[k];
            }
        }
#define PLANE(p, X, L0, L1)                                                                                        \
    for (int r = 0; r < 4; r++) {                                                                                  \
        int8x16_t l, h;                                                                                            \
        if (Q8) {                                                                                                  \
            l = vld1q_s8((const int8_t *) w + (p) * 256 + (R + r) * 16);                                           \
            h = vld1q_s8((const int8_t *) w + (p) * 256 + 128 + (R + r) * 16);                                     \
        } else {                                                                                                   \
            const uint8x16_t v = vld1q_u8(w + (p) * 128 + (R + r) * 16);                                           \
            l = vreinterpretq_s8_u8(vandq_u8(v, lo));                                                              \
            h = vreinterpretq_s8_u8(vshrq_n_u8(v, 4));                                                             \
        }                                                                                                          \
        for (int t = 0; t < N; t++) c[t][r] = vdotq_laneq_s32(vdotq_laneq_s32(c[t][r], l, X[t], L0), h, X[t], L1); \
    }
        for (int R = 0; R < 8; R += 4) {
            int32x4_t c[N][4];
            for (auto & q : c)
                for (auto & v : q) v = vdupq_n_s32(0);
            PLANE(0, x0, 0, 1)
            PLANE(1, x0, 2, 3) PLANE(2, x1, 0, 1) PLANE(3, x1, 2, 3) for (int t = 0; t < N; t++) for (int r = 0; r < 4; r++) a[t][R + r] = c[t][r];
        }
#undef PLANE
        for (int r = 0; r < 8; r += 2) {
            float16x8_t s, m = vdupq_n_f16(0);
            if (Q8) s = vld1q_f16((const float16_t *) (w + 1024) + r * 4);
            else {
                const float16x8x2_t v = vld2q_f16((const float16_t *) (w + 512) + r * 8);
                s = v.val[0];
                m = v.val[1];
            }
            const float32x4_t sc[2] = { vcvt_f32_f16(vget_low_f16(s)), vcvt_f32_f16(vget_high_f16(s)) },
                              mn[2] = { vcvt_f32_f16(vget_low_f16(m)), vcvt_f32_f16(vget_high_f16(m)) };
            for (int t = 0; t < N; t++)
                for (int i = 0; i < 2; i++) {
                    float32x4_t & o = sum[t][r + i];
                    const float32x4_t f = vcvtq_f32_s32(a[t][r + i]);
                    if (Q8) o = vfmaq_f32(o, f, vmulq_n_f32(sc[i], d[t]));
                    else o = vfmaq_n_f32(vfmaq_f32(o, sc[i], vmulq_n_f32(f, d[t])), mn[i], b[t]);
                }
        }
    }
    for (int t = 0; t < N; t++)
        for (int r = 0; r < 8; r++) vst1q_f32(y + t * ld + r * 4, sum[t][r]);
}
// y[t*ld + r]
template <bool Q8> inline void mul_strip_(const uint8_t * w, const View & v, int c0, int n, float * y, size_t ld) {
    for (int t = 0, k; t < v.T; t += k) {
        const int left = v.T - t;
        k = left == 4 ? 2 : std::min(left, 3);
        if (k == 3) muln_tiled<Q8, 3>(w, v.in + t, c0, n, y + t * ld, ld);
        else if (k == 2) muln_tiled<Q8, 2>(w, v.in + t, c0, n, y + t * ld, ld);
        else if (Q8) mul32_q8t(w, v.in[t]->q8.data() + c0, v.in[t]->d8.data() + c0 / 32, n, y + t * ld);
        else muln_tiled<Q8, 1>(w, v.in + t, c0, n, y + t * ld, ld);
    }
}
inline void mul_strip(Type type, const uint8_t * w, const View & v, int c0, int n, float * y, size_t ld) {
    if (type == Q8_T) mul_strip_<true>(w, v, c0, n, y, ld);
    else mul_strip_<false>(w, v, c0, n, y, ld);
}
// 行の組 g0..g1-1 と全入力の積。y[t*ld + (g-g0)*rows + r]。入力が L1 (96KB) に収まる本数ずつ処理する
inline void mul_tile(const Mat & a, int g0, int g1, const View & v, float * y, size_t ld) {
    if (a.type == BF16) {
        for (int g = g0; g < g1; g++)
            for (int t = 0; t < v.T; t += 4) {
                const float * x[4];
                float32x4_t o[4];
                const int k = std::min(4, v.T - t);
                for (int i = 0; i < 4; i++) x[i] = v.in[t + std::min(i, k - 1)]->f;
                if (k > 1) mul4_bf16<4>(a.p + a.stride * g, a.stride / 4, x, a.n, o);
                else mul4_bf16<1>(a.p + a.stride * g, a.stride / 4, x, a.n, o);
                for (int i = 0; i < k; i++) vst1q_f32(y + (t + i) * ld + (g - g0) * 4, o[i]);
            }
        return;
    }
    if (a.tiled()) {
        for (int g = g0; g < g1; g++) mul_strip(a.type, a.p + a.stride * g, v, 0, a.n, y + (g - g0) * 32, ld);
        return;
    }
    if (a.type != Q4_K && a.type != Q8_0) {
        for (int t = 0; t < v.T; t++)
            for (int g = g0; g < g1; g++) mul4(a, g, *v.in[t], y + t * ld + (g - g0) * 4);
        return;
    }
    const int step = std::max(2, std::min(32, 65536 / v.n) / 2 * 2);
    float32x4_t sum[32];   // 2本ずつの組を分けないよう、偶数にする
    for (int t0 = 0; t0 < v.T; t0 += step) {
        const int t1 = std::min(v.T, t0 + step);
        for (int g = g0; g < g1; g++) {
            for (auto & s : sum) s = vdupq_n_f32(0);
            const uint8_t * w = a.p + a.stride * g;
            if (a.type == Q4_K) mulp_q4k(w, v, t0, t1, sum);
            else mulp_q8(w, v, t0, t1, sum);
            for (int t = t0; t < t1; t++) vst1q_f32(y + t * ld + (g - g0) * 4, sum[t - t0]);
        }
    }
}
// 入力 T 本分の量子化と並べ替え
struct BatchInput {
    int n = 0, T = 0;
    std::vector<Input> in;
    std::vector<const Input *> ptr;
    std::vector<int8_t> xk, x8;
    void size(int n_, int T_) {
        n = n_;
        T = T_;
        const size_t c = (size_t) (T + 1) / 2 * n * 2;
        if ((int) in.size() < T) in.resize(T);
        if (xk.size() < c) {
            xk.resize(c);
            x8.resize(c);
        }
        ptr.resize(T);
        for (int t = 0; t < T; t++) ptr[t] = &in[t];
    }
    void pair(int t, Type type) {   // t, t+1 本目は量子化済みであること
        pair(t, type, 0, n);
    }
    void pair(int t, Type type, int a, int b) {   // 範囲 [a,b) だけ
        const Input &x = *ptr[t], *y = t + 1 < T ? ptr[t + 1] : nullptr;
        if (type == Q4_K) pair_up(x.qk.data() + a, y ? y->qk.data() + a : nullptr, b - a, &xk[(size_t) t * n + 2 * a]);
        else if (type == Q8_0) pair_up(x.q8.data() + a, y ? y->q8.data() + a : nullptr, b - a, &x8[(size_t) t * n + 2 * a]);
    }
    View view() const { return { n, T, ptr.data(), xk.data(), x8.data() }; }
};

// ---- 要素ごとの関数 (4要素ずつ) ----
inline float32x4_t vexp(float32x4_t x) {   // 相対誤差 約1e-7。範囲外は端に丸める
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-87.0f));
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.442695041f));
    float32x4_t r = vfmsq_n_f32(x, n, 0.693145752f);
    r = vfmsq_n_f32(r, n, 1.42860677e-6f);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(1.0f / 120), r, vdupq_n_f32(1.0f / 720));
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
}
inline float32x4_t vsigmoid(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1);
    return vdivq_f32(one, vaddq_f32(one, vexp(vnegq_f32(x))));
}
inline float32x4_t vsilu(float32x4_t x) { return vmulq_f32(x, vsigmoid(x)); }
