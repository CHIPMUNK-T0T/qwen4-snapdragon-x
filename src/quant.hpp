// 入力ベクトルの量子化、量子化された行との内積 (照合用の基準)、行の float への復元。形式は ggml (Q8_0 / Q4_K / IQ4_NL / BF16) に合わせる。
#pragma once
#include "gguf.hpp"
#include <arm_neon.h>
#include <cmath>
#include <vector>

inline float f16(const uint8_t * p) {
    float16_t h;
    memcpy(&h, p, 2);
    return (float) h;
}
inline float hsum(float32x4_t v) { return vaddvq_f32(v); }

// 行列の入力ベクトル。重みの型に応じて必要な表現だけを作る
struct Input {
    int n = 0;
    const float * f = nullptr;
    std::vector<int8_t> q8, qk;   // Q8_0 用 (32要素ごと) と Q4_K 用 (256要素ごと)。倍率は d8 と dk
    std::vector<float> d8, dk;
    std::vector<int16_t> bs;   // qk の 32要素ごとの和
    void set(const float * x, int len) {
        f = x;
        n = len;
        d8.clear();
        dk.clear();
    }
    void prepare(Type t) {
        if ((t == Q8_0 || t == Q8_T) && d8.empty()) {
            q8.resize(n);
            d8.resize(n / 32);
            part(t, 0, n);
        } else if ((t == Q4_K || t == Q4_T) && dk.empty()) {
            qk.resize(n);
            dk.resize(n / 256);
            bs.resize(n / 32);
            part(t, 0, n);
        }
    }
    // 複数のスレッドで分担するとき: begin の後、part を重ならない範囲 (256 の倍数) ごとに呼ぶ
    void begin(const float * x, int len, Type t) {
        set(x, len);
        if (t == Q8_0 || t == Q8_T) {
            q8.resize(n);
            d8.resize(n / 32);
        } else if (t == Q4_K || t == Q4_T) {
            qk.resize(n);
            dk.resize(n / 256);
            bs.resize(n / 32);
        }
    }
    void part(Type t, int from, int to) {
        if (t == Q8_0 || t == Q8_T) {
            for (int b = from / 32; b < to / 32; b++) {
                const float * x = f + b * 32;
                float32x4_t m = vdupq_n_f32(0);
                for (int i = 0; i < 32; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(x + i)));
                float a = vmaxvq_f32(m), d = a / 127.0f, id = d > 0 ? 1.0f / d : 0;
                d8[b] = d;
                pack(x, 32, id, &q8[b * 32]);
            }
        } else if (t == Q4_K || t == Q4_T) {
            for (int b = from / 256; b < to / 256; b++) {
                const float * x = f + b * 256;
                float32x4_t m = vdupq_n_f32(0);
                for (int i = 0; i < 256; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(x + i)));
                float a = vmaxvq_f32(m), d = a / 127.0f, id = d > 0 ? 1.0f / d : 0;
                dk[b] = d;
                pack(x, 256, id, &qk[b * 256]);
                for (int s = 0; s < 8; s++) {
                    const int8_t * q = &qk[b * 256 + s * 32];
                    bs[b * 8 + s] = (int16_t) (vaddlvq_s8(vld1q_s8(q)) + vaddlvq_s8(vld1q_s8(q + 16)));
                }
            }
        }
    }

private:
    static void pack(const float * x, int n, float id, int8_t * o) {
        for (int i = 0; i < n; i += 16) {
            int32x4_t a = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i), id)), b = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 4), id));
            int32x4_t c = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 8), id)), d = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 12), id));
            vst1q_s8(o + i, vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b))), vqmovn_s16(vcombine_s16(vqmovn_s32(c), vqmovn_s32(d)))));
        }
    }
};

inline float dot_f32(const float * a, const float * b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float s = hsum(vaddq_f32(s0, s1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}
inline float dot_bf16(const uint8_t * w, const float * x, int n) {
    float32x4_t s = vdupq_n_f32(0);
    for (int i = 0; i < n; i += 8) {
        uint16x8_t h = vld1q_u16((const uint16_t *) (w + i * 2));
        s = vfmaq_f32(s, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)), vld1q_f32(x + i));
        s = vfmaq_f32(s, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16)), vld1q_f32(x + i + 4));
    }
    return hsum(s);
}
inline float dot_q8_0(const uint8_t * w, const Input & in) {
    float s = 0;
    const int8_t * x = in.q8.data();
    for (int b = 0; b < in.n / 32; b++, w += 34, x += 32) {
        int32x4_t v = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *) w + 2), vld1q_s8(x)), vld1q_s8((const int8_t *) w + 18), vld1q_s8(x + 16));
        s += (float) vaddvq_s32(v) * f16(w) * in.d8[b];
    }
    return s;
}
// Q4_K: { f16 d, f16 dmin, 12バイト (6bit の scale と min が8個ずつ), 4bit×256 }
inline float dot_q4_k(const uint8_t * w, const Input & in) {
    const uint8x16_t lo = vdupq_n_u8(15);
    float sum = 0;
    const int8_t * x = in.qk.data();
    for (int b = 0; b < in.n / 256; b++, w += 144) {
        const uint8_t *s = w + 4, *q = w + 16;
        int32_t acc = 0, mins = 0;
        for (int i = 0; i < 8; i++, x += 32) {
            int sc = i < 4 ? s[i] & 63 : (s[i + 4] & 15) | ((s[i - 4] >> 6) << 4);
            int mn = i < 4 ? s[i + 4] & 63 : (s[i + 4] >> 4) | ((s[i] >> 6) << 4);
            uint8x16_t a = vld1q_u8(q + (i / 2) * 32), c = vld1q_u8(q + (i / 2) * 32 + 16);   // 64要素で32バイト。下位4bitが前半、上位が後半
            a = i & 1 ? vshrq_n_u8(a, 4) : vandq_u8(a, lo);
            c = i & 1 ? vshrq_n_u8(c, 4) : vandq_u8(c, lo);
            int32x4_t v = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(a), vld1q_s8(x)), vreinterpretq_s8_u8(c), vld1q_s8(x + 16));
            acc += sc * vaddvq_s32(v);
            mins += mn * in.bs[b * 8 + i];
        }
        sum += in.dk[b] * (f16(w) * (float) acc - f16(w + 2) * (float) mins);
    }
    return sum;
}
inline float dot_row(Type t, const uint8_t * row, const Input & in) {
    switch (t) {
    case Q4_K: return dot_q4_k(row, in);
    case Q8_0: return dot_q8_0(row, in);
    case BF16: return dot_bf16(row, in.f, in.n);
    case F32: return dot_f32((const float *) row, in.f, in.n);
    default: abort();
    }
}
// 1行を float に戻す (埋め込み表用)
inline void decode_row(Type t, const uint8_t * p, float * o, int n) {
    static const int8_t nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    if (t == Q8_0)
        for (int b = 0; b < n / 32; b++, p += 34) {
            float d = f16(p);
            for (int i = 0; i < 32; i++) o[b * 32 + i] = d * ((const int8_t *) p)[2 + i];
        }
    else if (t == IQ4_NL)
        for (int b = 0; b < n / 32; b++, p += 18) {
            float d = f16(p);
            for (int i = 0; i < 16; i++) {
                o[b * 32 + i] = d * nl[p[2 + i] & 15];
                o[b * 32 + 16 + i] = d * nl[p[2 + i] >> 4];
            }
        }
    else abort();
}
