// step (1トークンずつ) と prefill (まとめ計算) の両方で使う小さな関数
#pragma once
#include "qwen4.hpp"
#include <algorithm>
#include <array>
#include <functional>
#include <vector>

namespace qwen4 {
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
// y = x / rms(x) * w
inline void rms_norm(const float * x, const float * w, float * y, int n) {
    const float k = 1.0f / std::sqrt(dot_f32(x, x, n) / n + EPS);
    for (int i = 0; i < n; i++) y[i] = x[i] * k * w[i];
}
// 先頭 ROT 次元だけ回す。i 番目と i+ROT/2 番目が組で、周波数は 時間・縦・横 の順に割り当てる (11, 11, 10 個)。文章では3つが同じ位置なので通常の RoPE と一致する
inline void rope(float * x, const Pos & p) {
    const int at[3] = { p.t, p.h, p.w };
    static const auto freq = [] {
        std::array<float, ROT / 2> f;
        for (int i = 0; i < ROT / 2; i++) f[i] = std::pow(ROPE_BASE, -2.0f * i / ROT);
        return f;
    }();
    for (int i = 0; i < ROT / 2; i++) {
        float t = at[i % 3] * freq[i], c = std::cos(t), s = std::sin(t), a = x[i], b = x[i + ROT / 2];
        x[i] = a * c - b * s;
        x[i + ROT / 2] = a * s + b * c;
    }
}
// x *= sigmoid(z)
inline void gate(float * x, const float * z, int n) {
    for (int i = 0; i < n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vsigmoid(vld1q_f32(z + i))));
}
// x = silu(x) * y
inline void glu(float * x, const float * y, int n) {
    for (int i = 0; i < n; i += 4) vst1q_f32(x + i, vmulq_f32(vsilu(vld1q_f32(x + i)), vld1q_f32(y + i)));
}
// 4点の畳み込みと SiLU を4次元分。w [4次元][4点]、a が一番古く、d が今
inline float32x4_t conv4(const float * w, const float * a, const float * b, const float * c, const float * d) {
    const float32x4x4_t k = vld4q_f32(w);
    return vsilu(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(k.val[0], vld1q_f32(a)), k.val[1], vld1q_f32(b)), k.val[2], vld1q_f32(c)), k.val[3], vld1q_f32(d)));
}
// 点数 p から、使う Expert の番号と重み。上位 N_USED 個で割り直すので、全体の softmax は要らない
inline void route(const float * p, int * id, float * w) {
    float mx = -INFINITY, sum = 0;
    int e[N_EXPERT];
    for (int i = 0; i < N_EXPERT; i++) {
        mx = std::max(mx, p[i]);
        e[i] = i;
    }
    std::partial_sort(e, e + N_USED, e + N_EXPERT, [&](int a, int b) { return p[a] > p[b]; });
    for (int i = 0; i < N_USED; i++) {
        id[i] = e[i];
        sum += w[i] = std::exp(p[e[i]] - mx);
    }
    for (int i = 0; i < N_USED; i++) w[i] /= sum;
}
// 4トークンの塊の検索キー dst。raw(t): 塊の終わりから t 個前のトークンの値。回転は、塊の先頭の列の位置 p で行う
template <class F> inline void block_key(F && raw, const float * w, const Pos & p, float * dst) {
    float mean[IDX_DIM] = {};
    for (int t = 0; t < POOL; t++) {
        const float * x = raw(t);
        for (int i = 0; i < IDX_DIM; i++) mean[i] += x[i] / POOL;
    }
    rms_norm(mean, w, dst, IDX_DIM);
    rope(dst, p);
}
// 検索キーの採点。問い合わせ q [IDX_HEADS][IDX_DIM] と、塊 n 個のキーの内積から、負を 0 にして足す。2塊ずつ計算する。足す順は dot_f32 と同じ
template <int N> inline void score_keys(const float * q, const float * key, float * s) {
    const float32x4_t zero = vdupq_n_f32(0);
    float32x4_t a[N][IDX_HEADS], b[N][IDX_HEADS];
    for (int i = 0; i < N; i++)
        for (int h = 0; h < IDX_HEADS; h++) a[i][h] = b[i][h] = zero;
    for (int j = 0; j < IDX_DIM; j += 8) {
        float32x4_t x[N], y[N];
        for (int i = 0; i < N; i++) {
            x[i] = vld1q_f32(key + i * IDX_DIM + j);
            y[i] = vld1q_f32(key + i * IDX_DIM + j + 4);
        }
        for (int h = 0; h < IDX_HEADS; h++) {
            const float32x4_t u = vld1q_f32(q + h * IDX_DIM + j), v = vld1q_f32(q + h * IDX_DIM + j + 4);
            for (int i = 0; i < N; i++) {
                a[i][h] = vfmaq_f32(a[i][h], u, x[i]);
                b[i][h] = vfmaq_f32(b[i][h], v, y[i]);
            }
        }
    }
    for (int i = 0; i < N; i++) {
        for (int h = 0; h < IDX_HEADS; h++) a[i][h] = vaddq_f32(a[i][h], b[i][h]);
        const float32x4_t d = vmaxq_f32(vpaddq_f32(vpaddq_f32(a[i][0], a[i][1]), vpaddq_f32(a[i][2], a[i][3])), zero);
        s[i] = vgetq_lane_f32(d, 0) + vgetq_lane_f32(d, 1) + vgetq_lane_f32(d, 2) + vgetq_lane_f32(d, 3);
    }
}
inline void score_blocks(const float * q, const float * key, int n, float * s) {
    static_assert(IDX_HEADS == 4);
    int i = 0;
    for (; i + 2 <= n; i += 2) score_keys<2>(q, key + (size_t) i * IDX_DIM, s + i);
    if (i < n) score_keys<1>(q, key + (size_t) i * IDX_DIM, s + i);
}
inline void score_blocks(const float * q, const BlockKeys & key, int b, int n, float * s) {   // 塊 b から n 個。小分けの境目で分ける
    for (int c; n; b += c, s += c, n -= c) {
        c = std::min(n, BlockKeys::PER - b % BlockKeys::PER);
        score_blocks(q, key.at(b), c, s);
    }
}
// 点数の上位 TOP_BLOCKS 個 (同点は番号の小さいほう) の塊の位置を、昇順で cells に足す。s[0] は塊 b0 の点数で、n > TOP_BLOCKS
inline void top_blocks(const float * s, int n, int b0, std::vector<int> & cells) {
    thread_local std::vector<float> v;
    thread_local std::vector<int> id;
    v.resize(n);
    id.resize(n);
    auto last = [&](int m) {   // v の先頭 m 個のうち、TOP_BLOCKS 番目に大きい値
        std::nth_element(v.begin(), v.begin() + TOP_BLOCKS - 1, v.begin() + m, std::greater<float>());
        return v[TOP_BLOCKS - 1];
    };
    // 飛び飛びに選んだ約4096個での TOP_BLOCKS 番目は、全体での TOP_BLOCKS 番目以下。それより小さいものを先に落とす
    float th = -1;
    int m = 0;
    if (const int step = n / 4096; step > 1) {
        for (int i = 0; i < n; i += step) v[m++] = s[i];
        th = last(m);
        m = 0;
    }
    for (int i = 0; i < n; i++) {
        v[m] = s[i];
        id[m] = i;
        m += s[i] >= th;
    }
    th = last(m);
    int same = TOP_BLOCKS;   // 境目と同じ点数から採る数
    for (int i = 0; i < TOP_BLOCKS; i++) same -= v[i] > th;
    for (int i = 0; i < m; i++) {
        const float x = s[id[i]];
        if (x > th || (x == th && same-- > 0))
            for (int u = 0; u < POOL; u++) cells.push_back((b0 + id[i]) * POOL + u);
    }
}
// DeltaNet の状態は fp16 で持ち、型を変えずに計算する。掛け算の合計だけ fp32 で受ける。
// 減衰 d は 1 に近いので、dm = d - 1 を渡して r + (r*dm + k*e) とする。(r + r*dm) + k*e の順だと、|dm| < 2^-12 (実際の約2割) の減衰が丸めで消える
inline float16x8_t gdn_next(float16x8_t r, float16x8_t k, float16_t e, float16_t dm) { return vaddq_f16(r, vfmaq_n_f16(vmulq_n_f16(r, dm), k, e)); }
struct GdnSum {   // 4行分の内積
    float32x4_t lo[4], hi[4];
    GdnSum() {
        for (int c = 0; c < 4; c++) lo[c] = hi[c] = vdupq_n_f32(0);
    }
    void add(int c, float16x8_t a, float16x8_t b) {
        lo[c] = vfmlalq_low_f16(lo[c], a, b);
        hi[c] = vfmlalq_high_f16(hi[c], a, b);
    }
    float32x4_t get() const {
        return vpaddq_f32(vpaddq_f32(vaddq_f32(lo[0], hi[0]), vaddq_f32(lo[1], hi[1])), vpaddq_f32(vaddq_f32(lo[2], hi[2]), vaddq_f32(lo[3], hi[3])));
    }
};
// 状態4行 r [4][GDN_DIM] に反映待ちの P トークン分を書き、作業用の w へ写し (w == r なら写さない)、k との内積を返す。読むのは1回
inline float32x4_t gdn_begin(float16_t * r, float16_t * w, int P, const float16_t * pk, const float16_t * pe, const float16_t * pd, const float16_t * k) {
    GdnSum s;
    for (int i = 0; i < GDN_DIM; i += 8) {
        const float16x8_t kk = vld1q_f16(k + i);
        for (int c = 0; c < 4; c++) {
            float16_t * p = r + c * GDN_DIM + i;
            float16x8_t x = vld1q_f16(p);
            for (int t = 0; t < P; t++) x = gdn_next(x, vld1q_f16(pk + (size_t) t * GDN_DIM + i), pe[t * 4 + c], pd[t]);
            if (P) vst1q_f16(p, x);
            if (w != r) vst1q_f16(w + c * GDN_DIM + i, x);
            s.add(c, x, kk);
        }
    }
    return s.get();
}
// 1トークン分進める: w を更新し、q との内積を返す。NEXT なら、次のトークンの鍵 kn との内積も同じ読み込みで求める
template <bool NEXT>
inline float32x4_t gdn_step(float16_t * w, const float16_t * k, const float16_t * q, const float16_t * kn, float16x4_t e, float16_t dm, float32x4_t & next) {
    GdnSum out, nx;
    float16_t ev[4];
    vst1_f16(ev, e);
    for (int i = 0; i < GDN_DIM; i += 8) {
        const float16x8_t kk = vld1q_f16(k + i), qq = vld1q_f16(q + i), nn = NEXT ? vld1q_f16(kn + i) : kk;
        for (int c = 0; c < 4; c++) {
            float16_t * p = w + c * GDN_DIM + i;
            const float16x8_t x = gdn_next(vld1q_f16(p), kk, ev[c], dm);
            vst1q_f16(p, x);
            out.add(c, x, qq);
            if (NEXT) nx.add(c, x, nn);
        }
    }
    if (NEXT) next = nx.get();
    return out.get();
}
inline void gdn_apply(float16_t * r, int P, const float16_t * k, const float16_t * e, const float16_t * dm) {   // 反映だけ
    for (int c = 0; c < 4; c++)
        for (int i = 0; i < GDN_DIM; i += 8) {
            float16x8_t x = vld1q_f16(r + c * GDN_DIM + i);
            for (int t = 0; t < P; t++) x = gdn_next(x, vld1q_f16(k + (size_t) t * GDN_DIM + i), e[t * 4 + c], dm[t]);
            vst1q_f16(r + c * GDN_DIM + i, x);
        }
}
inline float gdn_decay(float x, float a) { return std::expm1(std::log1p(std::exp(x)) * a); }   // 減衰 - 1
// 書き込む値: (val - 減衰 * 内積) * beta
inline float32x4_t gdn_error(const float * val, float32x4_t dot, float dm, float beta) { return vmulq_n_f32(vfmsq_n_f32(vld1q_f32(val), dot, 1 + dm), beta); }
// 長さを 1 にそろえる
inline void gdn_unit(const float * x, float16_t * y) {
    const float s = 1.0f / std::sqrt(dot_f32(x, x, GDN_DIM) + EPS);
    for (int i = 0; i < GDN_DIM; i += 8)
        vst1q_f16(y + i, vcombine_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(x + i), s)), vcvt_f16_f32(vmulq_n_f32(vld1q_f32(x + i + 4), s))));
}
// 入力 T 本を並列に量子化する。before(t) で直前の計算 (正規化など) も同じ区間で済ませる
template <class F> void Model::bprep(BatchInput & in, const float * f, int n, size_t ld, int T, std::initializer_list<Type> types, F && before) {
    in.size(n, T);
    pool_.chunks((T + 1) / 2, 1, [&](int a, int b) {
        for (int p = a; p < b; p++) {
            for (int t = p * 2; t < std::min(T, p * 2 + 2); t++) {
                before(t);
                in.in[t].set(f + t * ld, n);
                for (Type y : types) in.in[t].prepare(y);
            }
            bool q4 = false, q8 = false;
            for (Type y : types) {
                q4 |= y == Q4_K;
                q8 |= y == Q8_0;
            }
            if (q4) in.pair(p * 2, Q4_K);
            if (q8) in.pair(p * 2, Q8_0);
        }
    });
}
}
