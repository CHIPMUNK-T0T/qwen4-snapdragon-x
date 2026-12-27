// まとめ計算 (mul_tile) の速さを GMAC/s で測る。raw は smmla だけを並べた上限
#include "../../src/pack.hpp"
#include "../../src/pool.hpp"
#include <chrono>
#include <cstdio>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    for (int th : { 1, 4, 8, 12 }) { Pool pool(th);
        { std::atomic<int> sink{ 0 }; double t0 = now(); const int R = 20000000; pool.run([&](int id) { int32x4_t a[16]; for (auto & v : a) v = vdupq_n_s32(id); int8x16_t x = vdupq_n_s8((int8_t) (id + 1)), y = vdupq_n_s8(3); for (int i = 0; i < R; i++) { for (int k = 0; k < 16; k++) a[k] = vmmlaq_s32(a[k], x, y); __asm__ volatile("" : "+w"(x)); } int s = 0; for (auto & v : a) s += vaddvq_s32(v); sink += s; }); printf("threads %2d raw smmla          %6.0f GMAC/s\n", th, 32.0 * 16 * R * th / (now() - t0) / 1e9); }
        for (Type ty : { Q4_K, Q8_0, BF16 }) for (int n : { 2048, 8192 }) for (int T : { 2, 32, 128 }) {
            const int m = 1024; const size_t st = pack_stride(ty, n); std::vector<uint8_t> w(st * m / 4, 1); std::vector<float> x((size_t) n * T, 0.5f), y((size_t) T * m); for (size_t i = 0; i < x.size(); i++) x[i] = (float) ((i * 37) % 101) - 50;
            BatchInput in; in.size(n, T); for (int t = 0; t < T; t++) { in.in[t].set(&x[(size_t) t * n], n); in.in[t].prepare(ty); } if (ty != BF16) for (int t = 0; t < T; t += 2) in.pair(t, ty);
            Mat a{ ty, n, m, w.data(), st }; const int step = std::max(1, (int) (65536 / st)); double best = 0;
            for (int rep = 0; rep < 6; rep++) { const double t0 = now(); int it = 0; do { pool.chunks(m / 4, step, [&](int g0, int g1) { mul_tile(a, g0, g1, in.view(), y.data() + g0 * 4, m); }); it++; } while (now() - t0 < 0.03); best = std::max(best, (double) n * m * T * it / (now() - t0) / 1e9); }
            printf("threads %2d %s n %4d T %3d  %6.0f GMAC/s\n", th, ty == Q4_K ? "q4_k" : ty == Q8_0 ? "q8_0" : "bf16", n, T, best);
        } }
}
