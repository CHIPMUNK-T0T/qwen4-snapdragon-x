// 温度、top_k、top_p による語の選び方。1語につき乱数を1個だけ使うので、同じ seed なら先読みの有無で結果は変わらない。
// 順は公式の設定に合わせる: 温度で割る → 上位 top_k 個 → 残りの中で確率の合計が top_p に届くまで
#pragma once
#include "pack.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace qwen4 {
// 制限なし。文法で縛るときは、代わりに grammar.hpp の Allowed を渡す
struct AnyWord {
    constexpr bool operator()(int) const { return true; }
    constexpr bool block(int) const { return true; }
};
class Sampler {
public:
    float temperature = 1.0f, top_p = 0.95f;
    int top_k = 20;
    uint64_t seed = 0;   // top_k = 0: 制限なし
    // n は16の倍数。ok: 選んでよい語。選べない語の logits を -∞ にしてから選ぶのと同じ結果になる
    template <class Ok = AnyWord> int operator()(const float * x, int n, Ok ok = {}) {
        const double u = uniform();
        if (top_k > 0) pick_top(x, n, top_k, ok);
        else {
            if constexpr (!std::is_same_v<Ok, AnyWord>) {
                masked_.assign((size_t) n, -INFINITY);
                for (int i = 0; i < n; i += 16)
                    if (ok.block(i))
                        for (int j = i; j < i + 16; j++)
                            if (ok(j)) masked_[(size_t) j] = x[j];
                x = masked_.data();
            }
            if (top_p < 1) pick_near(x, n);
            else {
                const int id = whole(x, n, u);
                return ok(id) ? id : best(x, n, ok);   // 端数の誤差で、確率 0 の語に当たることがある
            }
        }
        std::sort(c_.begin(), c_.end(), before);
        double sum = 0;
        const float m = c_[0].v;
        p_.clear();
        for (const C & c : c_) {
            p_.push_back(std::exp(((double) c.v - m) / temperature));
            sum += p_.back();
        }
        if (top_k <= 0) sum = z_;
        double cut = 0;
        size_t k = 0;
        while (k < p_.size()) {
            cut += p_[k++];
            if (cut >= top_p * sum) break;
        }
        double at = u * cut;
        for (size_t i = 0; i < k; i++)
            if ((at -= p_[i]) < 0) return c_[i].id;
        return c_[k - 1].id;
    }
    // 許可された中で一番大きいもの
    template <class Ok> int best(const float * x, int n, Ok & ok) {
        pick_top(x, n, 1, ok);
        return c_[0].id;
    }

private:
    std::vector<float> masked_;
    struct C {
        float v;
        int id;
    };
    static bool before(const C & a, const C & b) { return a.v != b.v ? a.v > b.v : a.id < b.id; }
    std::vector<C> c_;
    std::vector<double> p_;
    double z_ = 0;
    // splitmix64
    double uniform() {
        uint64_t z = seed += 0x9E3779B97F4A7C15ull;
        z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ z >> 27) * 0x94D049BB133111EBull;
        return (double) ((z ^ z >> 31) >> 11) * 0x1p-53;
    }
    static float block_max(const float * x) {
        return vmaxvq_f32(vmaxq_f32(vmaxq_f32(vld1q_f32(x), vld1q_f32(x + 4)), vmaxq_f32(vld1q_f32(x + 8), vld1q_f32(x + 12))));
    }
    // 上位 k 個。16個ずつまとめて、今の k 番目より小さければ読み飛ばす
    template <class Ok> void pick_top(const float * x, int n, int k, Ok & ok) {
        c_.clear();
        for (int i = 0; i < n; i += 16) {
            if (!ok.block(i) || ((int) c_.size() == k && block_max(x + i) < c_[0].v)) continue;
            for (int j = i; j < i + 16; j++) {
                const C c{ x[j], j };
                if ((int) c_.size() < k) {
                    if (!ok(j)) continue;
                    c_.push_back(c);
                    std::push_heap(c_.begin(), c_.end(), before);
                } else if (before(c, c_[0]) && ok(j)) {
                    std::pop_heap(c_.begin(), c_.end(), before);
                    c_.back() = c;
                    std::push_heap(c_.begin(), c_.end(), before);
                }
            }
        }
    }
    double total(const float * x, int n, float m) const {
        double z = 0;
        const float32x4_t vm = vdupq_n_f32(m);
        for (int i = 0; i < n; i += 1024) {
            float32x4_t s = vdupq_n_f32(0);
            for (int j = i; j < std::min(n, i + 1024); j += 4) s = vaddq_f32(s, vexp(vmulq_n_f32(vsubq_f32(vld1q_f32(x + j), vm), 1 / temperature)));
            z += vaddvq_f32(s);
        }
        return z;
    }
    static float max(const float * x, int n) {
        float m = x[0];
        for (int i = 0; i < n; i += 16) m = std::max(m, block_max(x + i));
        return m;
    }
    // top_k なしの top_p: 確率の高いものだけを集める。足りなければ範囲を広げる
    void pick_near(const float * x, int n) {
        const float m = max(x, n);
        z_ = total(x, n, m);
        for (float r = 8;; r *= 2) {
            c_.clear();
            double got = 0;
            const float low = m - r * temperature;
            for (int i = 0; i < n; i += 16)
                if (block_max(x + i) >= low)
                    for (int j = i; j < i + 16; j++)
                        if (x[j] >= low) {
                            c_.push_back({ x[j], j });
                            got += std::exp(((double) x[j] - m) / temperature);
                        }
            if (got >= top_p * z_ * (1 + 1e-6) || r > 64) return;
        }
    }
    int whole(const float * x, int n, double u) const {
        const float m = max(x, n);
        double at = u * total(x, n, m);
        int last = 0;
        for (int i = 0; i < n; i += 4) {
            float e[4];
            vst1q_f32(e, vexp(vmulq_n_f32(vsubq_f32(vld1q_f32(x + i), vdupq_n_f32(m)), 1 / temperature)));
            for (int j = 0; j < 4; j++) {
                if (e[j] > 0) last = i + j;
                if ((at -= e[j]) < 0) return i + j;
            }
        }
        return last;
    }
};
}
