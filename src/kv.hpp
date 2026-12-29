// QSA の KV キャッシュ。1行 = 1トークン・1ヘッド分の256個を、16 / 8 / 4 bit のどれかで持つ。
//   16: F16 ×256
//    8: int8 ×256、倍率 (f16) ×8     値 = 倍率 * c           (32個ごと)
//    4: 4bit ×256、倍率 ×8、下駄 ×8  値 = 倍率 * c + 下駄    (32個ごと)。16バイトの下位が前半16個、上位が後半16個
// step と prefill は同じ attend を使うので、結果はビット単位で一致する。
#pragma once
#include "pack.hpp"
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

constexpr int KV_DIM = 256, KV_BLOCK = 32, KV_NB = KV_DIM / KV_BLOCK;
constexpr size_t kv_row_bytes(int bits) { return bits == 16 ? 512 : bits == 8 ? 256 + 16 : 128 + 32; }

// 会話の KV は、KV_SEG トークンごとの小分けで伸ばす。置き場所は差し替えられる (NPU を使うときは、NPU と共有するメモリ。src/npu.cpp)
constexpr int KV_SEG = 5120;   // src/htp/layout.h の LAY_SEG
struct KvMemory {
    virtual ~KvMemory() = default;
    virtual uint8_t * get(size_t n) {
        auto * p = (uint8_t *) VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!p) throw std::bad_alloc();
        return p;
    }
    virtual void put(uint8_t * p) { VirtualFree(p, 0, MEM_RELEASE); }
};
inline KvMemory plain_memory;
inline KvMemory * kv_memory = &plain_memory;
class KvSegments {   // 層の数 × 小分けの数の表。NPU の番地には1層分ずつ張るので、層ごとに別に取る
    std::unique_ptr<uint8_t *[]> p_;
    KvMemory * from_ = kv_memory;
    size_t size_ = 0;
    int layers_ = 1, wide_ = 0, n_ = 0;   // wide_: 小分けの数の上限、n_: 取った数。小分けごとに、全部の層の分を取る
    uint8_t *& slot(int i) { return p_[(size_t) (i % layers_) * wide_ + i / layers_]; }

public:
    KvSegments(int n_ctx, size_t size, int layers) : size_(size), layers_(layers), wide_((n_ctx + KV_SEG - 1) / KV_SEG) {   // size: 1層・小分け1つ分
        p_.reset(new uint8_t *[(size_t) wide_ * layers]());
    }
    KvSegments(KvSegments && o) noexcept
        : p_(std::move(o.p_)), from_(o.from_), size_(o.size_), layers_(o.layers_), wide_(o.wide_), n_(std::exchange(o.n_, 0)) {}
    ~KvSegments() {
        while (n_) from_->put(slot(--n_));
    }
    int room(int tokens) {   // 書ける長さを返す。中身は変わらず、増えた分は 0
        for (; n_ / layers_ * KV_SEG < tokens; n_++) slot(n_) = from_->get(size_);
        return n_ / layers_ * KV_SEG;
    }
    uint8_t * const * layer(int i) const { return &p_[(size_t) i * wide_]; }   // KvSegments を移しても、この番地は変わらない
};
// [0, n) を、小分けの境目で分ける
template <class F> void each_part(int n, F && f) {
    for (int a = 0; a < n; a += KV_SEG) f(a, std::min(KV_SEG, n - a));
}
// 小分けの中の from バイト目からが、1層分の K か V: [ヘッド][KV_SEG][row]。ヘッドごとに連続させ、1ヘッドの計算で余分な行を読まない
struct KvCache {
    int bits = 0;
    size_t row = 0, from = 0;
    uint8_t * const * seg = nullptr;
    void init(int bits_, uint8_t * const * s, size_t from_) {
        if (bits_ != 16 && bits_ != 8 && bits_ != 4) throw std::runtime_error("KV bits must be 16, 8 or 4");
        bits = bits_;
        row = kv_row_bytes(bits);
        from = from_;
        seg = s;
    }
    uint8_t * at(int h, int pos) { return seg[(unsigned) pos / KV_SEG] + from + row * ((size_t) h * KV_SEG + (unsigned) pos % KV_SEG); }
    const uint8_t * at(int h, int pos) const { return const_cast<KvCache *>(this)->at(h, pos); }
};

inline void kv_put(int bits, const float * x, uint8_t * o) {
    if (bits == 16) {
        for (int i = 0; i < KV_DIM; i += 8) vst1q_f16((float16_t *) o + i, vcvt_high_f16_f32(vcvt_f16_f32(vld1q_f32(x + i)), vld1q_f32(x + i + 4)));
        return;
    }
    float16_t * s = (float16_t *) (o + (bits == 8 ? 256 : 128));
    for (int b = 0; b < KV_NB; b++, x += KV_BLOCK) {
        float32x4_t lo = vld1q_f32(x), hi = lo;
        for (int i = 4; i < KV_BLOCK; i += 4) {
            const float32x4_t v = vld1q_f32(x + i);
            lo = vminq_f32(lo, v);
            hi = vmaxq_f32(hi, v);
        }
        const float a = vminvq_f32(lo), z = vmaxvq_f32(hi);
        if (bits == 8) {   // 倍率は f16 に丸めた後の値で割る。丸めで127を超えないよう飽和させる
            s[b] = (float16_t) (std::max(-a, z) / 127.0f);
            const float d = s[b], id = d > 0 ? 1.0f / d : 0;
            for (int i = 0; i < KV_BLOCK; i++) o[b * KV_BLOCK + i] = (uint8_t) (int8_t) std::clamp((int) std::nearbyint(x[i] * id), -127, 127);
        } else {
            s[b] = (float16_t) ((z - a) / 15.0f);
            s[KV_NB + b] = (float16_t) a;
            const float d = s[b], m = s[KV_NB + b], id = d > 0 ? 1.0f / d : 0;
            for (int i = 0; i < 16; i++) {
                auto q = [&](float v) { return (uint8_t) std::clamp((int) std::nearbyint((v - m) * id), 0, 15); };
                o[b * 16 + i] = (uint8_t) (q(x[i]) | q(x[16 + i]) << 4);
            }
        }
    }
}
inline void kv_get(int bits, const uint8_t * p, float * y) {   // 照合用
    if (bits == 16) {
        for (int i = 0; i < KV_DIM; i++) y[i] = ((const float16_t *) p)[i];
        return;
    }
    const float16_t * s = (const float16_t *) (p + (bits == 8 ? 256 : 128));
    for (int i = 0; i < KV_DIM; i++) {
        const int b = i / KV_BLOCK, j = i % KV_BLOCK;
        y[i] = bits == 8 ? (float) s[b] * (int8_t) p[i] : (float) s[b] * (j < 16 ? p[b * 16 + j] & 15 : p[b * 16 + j - 16] >> 4) + (float) s[KV_NB + b];
    }
}

// 1行の整数を int8 で取り出す。4bit は 0..15
template <int BITS> inline int8x16x2_t kv_codes(const uint8_t * p, int b) {
    if constexpr (BITS == 8) return { { vld1q_s8((const int8_t *) p + b * 32), vld1q_s8((const int8_t *) p + b * 32 + 16) } };
    const uint8x16_t v = vld1q_u8(p + b * 16);
    return { { vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(15))), vreinterpretq_s8_u8(vshrq_n_u8(v, 4)) } };
}

// 問い合わせ側。15bit の整数を上位・下位の int8 に分けて持つ (値 = d * (128*hi + lo))。sum は32個ごとの和
struct KvQuery {
    const float * f;
    float d;
    int8_t hi[KV_DIM], lo[KV_DIM];
    int32_t sum[KV_NB];
    void set(int bits, const float * q) {
        f = q;
        if (bits == 16) return;
        float m = 0;
        for (int i = 0; i < KV_DIM; i++) m = std::max(m, std::fabs(q[i]));
        d = m / 16256.0f;
        const float id = d > 0 ? 1.0f / d : 0;
        for (int b = 0; b < KV_NB; b++) {
            sum[b] = 0;
            for (int i = b * KV_BLOCK; i < (b + 1) * KV_BLOCK; i++) {
                const int v = (int) std::nearbyint(q[i] * id), h = (v + 64) >> 7;
                hi[i] = (int8_t) h;
                lo[i] = (int8_t) (v - h * 128);
                sum[b] += v;
            }
        }
    }
};
template <int BITS> inline float kv_dot(const KvQuery & q, const uint8_t * p) {
    if constexpr (BITS == 16) {
        float32x4_t s[4];
        for (auto & v : s) v = vdupq_n_f32(0);
        const float16_t * k = (const float16_t *) p;
        for (int i = 0; i < KV_DIM; i += 16) {
            const float16x8_t a = vld1q_f16(k + i), b = vld1q_f16(k + i + 8);
            s[0] = vfmaq_f32(s[0], vcvt_f32_f16(vget_low_f16(a)), vld1q_f32(q.f + i));
            s[1] = vfmaq_f32(s[1], vcvt_high_f32_f16(a), vld1q_f32(q.f + i + 4));
            s[2] = vfmaq_f32(s[2], vcvt_f32_f16(vget_low_f16(b)), vld1q_f32(q.f + i + 8));
            s[3] = vfmaq_f32(s[3], vcvt_high_f32_f16(b), vld1q_f32(q.f + i + 12));
        }
        return vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
    } else {
        int32x4_t r[KV_NB];
        for (int b = 0; b < KV_NB; b++) {
            const int8x16x2_t c = kv_codes<BITS>(p, b);
            const int8_t *h = q.hi + b * 32, *l = q.lo + b * 32;
            const int32x4_t z = vdupq_n_s32(0);
            const int32x4_t u = vdotq_s32(vdotq_s32(z, c.val[0], vld1q_s8(h)), c.val[1], vld1q_s8(h + 16)),
                            v = vdotq_s32(vdotq_s32(z, c.val[0], vld1q_s8(l)), c.val[1], vld1q_s8(l + 16));
            r[b] = vaddq_s32(vshlq_n_s32(u, 7), v);
        }
        const float32x4_t a = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(r[0], r[1]), vpaddq_s32(r[2], r[3]))),
                          b = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(r[4], r[5]), vpaddq_s32(r[6], r[7])));
        const float16x8_t s = vld1q_f16((const float16_t *) (p + (BITS == 8 ? 256 : 128)));
        float32x4_t t = vfmaq_f32(vmulq_f32(a, vcvt_f32_f16(vget_low_f16(s))), b, vcvt_high_f32_f16(s));
        if constexpr (BITS == 4) {
            const float16x8_t m = vld1q_f16((const float16_t *) (p + 144));
            t = vfmaq_f32(
                vfmaq_f32(t, vcvtq_f32_s32(vld1q_s32(q.sum)), vcvt_f32_f16(vget_low_f16(m))), vcvtq_f32_s32(vld1q_s32(q.sum + 4)), vcvt_high_f32_f16(m));
        }
        return vaddvq_f32(t) * q.d;
    }
}
// out += Σ w[i] * 行[i]。最大64行ずつ。整数版は、重み×倍率を区画ごとに int16 へ直して足す (64 * 32767 * 127 < 2^31)
template <int BITS> inline void kv_accumulate(const uint8_t * const * rows, const float * w, int n, float * out) {
    if constexpr (BITS == 16) {
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            const float16_t * a[4];
            for (int r = 0; r < 4; r++) a[r] = (const float16_t *) rows[i + r];
            const float32x4_t e = vld1q_f32(w + i);
            for (int j = 0; j < KV_DIM; j += 8) {
                float32x4_t x = vld1q_f32(out + j), y = vld1q_f32(out + j + 4);
#define ROW(r)                                                       \
    {                                                                \
        const float16x8_t v = vld1q_f16(a[r] + j);                   \
        x = vfmaq_laneq_f32(x, vcvt_f32_f16(vget_low_f16(v)), e, r); \
        y = vfmaq_laneq_f32(y, vcvt_high_f32_f16(v), e, r);          \
    }
                ROW(0);
                ROW(1);
                ROW(2);
                ROW(3);
#undef ROW
                vst1q_f32(out + j, x);
                vst1q_f32(out + j + 4, y);
            }
        }
        for (; i < n; i++)
            for (int j = 0; j < KV_DIM; j += 8) {
                const float16x8_t v = vld1q_f16((const float16_t *) rows[i] + j);
                vst1q_f32(out + j, vfmaq_n_f32(vld1q_f32(out + j), vcvt_f32_f16(vget_low_f16(v)), w[i]));
                vst1q_f32(out + j + 4, vfmaq_n_f32(vld1q_f32(out + j + 4), vcvt_high_f32_f16(v), w[i]));
            }
    } else {
        constexpr int S = BITS == 8 ? 256 : 128;
        float e[64][KV_NB];
        float32x4_t m0 = vdupq_n_f32(0), m1 = m0, o0 = m0, o1 = m0;
        int16_t c[64][KV_NB];
        for (int i = 0; i < n; i++) {
            const float16x8_t s = vld1q_f16((const float16_t *) (rows[i] + S));
            const float32x4_t a = vmulq_n_f32(vcvt_f32_f16(vget_low_f16(s)), w[i]), b = vmulq_n_f32(vcvt_high_f32_f16(s), w[i]);
            vst1q_f32(e[i], a);
            vst1q_f32(e[i] + 4, b);
            m0 = vmaxq_f32(m0, a);
            m1 = vmaxq_f32(m1, b);
            if constexpr (BITS == 4) {
                const float16x8_t z = vld1q_f16((const float16_t *) (rows[i] + 144));
                o0 = vfmaq_n_f32(o0, vcvt_f32_f16(vget_low_f16(z)), w[i]);
                o1 = vfmaq_n_f32(o1, vcvt_high_f32_f16(z), w[i]);
            }
        }
        float back[KV_NB], base[KV_NB];
        const float32x4_t tiny = vdupq_n_f32(1e-30f), top = vdupq_n_f32(32767.0f);
        m0 = vmaxq_f32(m0, tiny);
        m1 = vmaxq_f32(m1, tiny);
        const float32x4_t f0 = vdivq_f32(top, m0), f1 = vdivq_f32(top, m1);
        vst1q_f32(back, vdivq_f32(m0, top));
        vst1q_f32(back + 4, vdivq_f32(m1, top));
        vst1q_f32(base, o0);
        vst1q_f32(base + 4, o1);
        for (int i = 0; i < n; i++)
            vst1q_s16(
                c[i], vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(e[i]), f0))), vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(e[i] + 4), f1)))));
        for (int b = 0; b < KV_NB; b++) {
            int32x4_t a[8];
            for (auto & v : a) v = vdupq_n_s32(0);
            for (int i = 0; i < n; i++) {
                const int8x16x2_t v = kv_codes<BITS>(rows[i], b);
                const int16_t k = c[i][b];
                for (int h = 0; h < 2; h++) {
                    const int16x8_t x = vmovl_s8(vget_low_s8(v.val[h])), y = vmovl_high_s8(v.val[h]);
                    a[h * 4] = vmlal_n_s16(a[h * 4], vget_low_s16(x), k);
                    a[h * 4 + 1] = vmlal_high_n_s16(a[h * 4 + 1], x, k);
                    a[h * 4 + 2] = vmlal_n_s16(a[h * 4 + 2], vget_low_s16(y), k);
                    a[h * 4 + 3] = vmlal_high_n_s16(a[h * 4 + 3], y, k);
                }
            }
            float * o = out + b * KV_BLOCK;
            for (int j = 0; j < 8; j++) {
                float32x4_t r = vfmaq_n_f32(vld1q_f32(o + j * 4), vcvtq_f32_s32(a[j]), back[b]);
                if constexpr (BITS == 4) r = vaddq_f32(r, vdupq_n_f32(base[b]));
                vst1q_f32(o + j * 4, r);
            }
        }
    }
}
// 1ヘッド分の attention。cells は参照する位置 (昇順)。out[256] を書く
template <int BITS>
inline void kv_attend(const KvCache & K, const KvCache & V, int h, const int * cells, int n, const float * query, float * out, std::vector<float> & w) {
    KvQuery q;
    q.set(BITS, query);
    w.resize((size_t) n + 4);
    float32x4_t top = vdupq_n_f32(-INFINITY);
    // 長い会話では参照する行が飛び飛びで、CPU の自動の先読みが効かない。先の行を読み始めておくと3割前後速い
    const bool sparse = cells[n - 1] - cells[0] >= 2 * n;
    auto fetch = [&](const KvCache & c, int i) {
        if (!sparse || i >= n) return;
        const uint8_t * p = c.at(h, cells[i]);
        for (size_t o = 0; o < kv_row_bytes(BITS); o += 64) __builtin_prefetch(p + o);
    };
    for (int i = 0; i < n; i++) {
        fetch(K, i + 16);
        w[i] = kv_dot<BITS>(q, K.at(h, cells[i])) * (1.0f / 16);   // 1/sqrt(256)
    }
    for (int i = n; i < n + 4; i++) w[i] = -INFINITY;
    for (int i = 0; i < n; i += 4) top = vmaxq_f32(top, vld1q_f32(&w[i]));
    const float32x4_t mx = vdupq_n_f32(vmaxvq_f32(top));
    for (int i = 0; i < n; i += 4) vst1q_f32(&w[i], vexp(vsubq_f32(vld1q_f32(&w[i]), mx)));
    float sum = 0;
    for (int i = 0; i < n; i++) sum += w[i];
    const float r = 1.0f / sum;
    for (int i = 0; i < n; i++) w[i] *= r;
    std::fill(out, out + KV_DIM, 0.0f);
    const uint8_t * rows[64];
    for (int j = 0; j < 64; j++) fetch(V, j);
    for (int i = 0; i < n; i += 64) {
        const int c = std::min(64, n - i);
        for (int j = 0; j < c; j++) {
            rows[j] = V.at(h, cells[i + j]);
            fetch(V, i + 64 + j);
        }
        kv_accumulate<BITS>(rows, &w[i], c, out);
    }
}
inline void attend(const KvCache & K, const KvCache & V, int h, const int * cells, int n, const float * q, float * out, std::vector<float> & w) {
    if (K.bits == 16) kv_attend<16>(K, V, h, cells, n, q, out, w);
    else if (K.bits == 8) kv_attend<8>(K, V, h, cells, n, q, out, w);
    else kv_attend<4>(K, V, h, cells, n, q, out, w);
}
