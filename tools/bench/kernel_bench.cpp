// src/pack.hpp の4行カーネルの速さを、L2 に載る大きさ (計算だけ) と 1GB (メモリ律速) で比べる
#include "../../src/pack.hpp"
#include "../../src/pool.hpp"
#include <chrono>
#include <cstdio>
int main(int argc, char ** argv) {
    (void) argc;
    (void) argv;
    const int n = 2048;
    std::vector<float> x(n, 0.5f);
    for (int i = 0; i < n; i++) x[i] = (float) ((i * 37) % 101) - 50;
    Input in;
    in.set(x.data(), n);
    in.prepare(Q4_K);
    in.prepare(Q8_0);
    const size_t big = 1ull << 30;
    auto * m = (uint8_t *) VirtualAlloc(nullptr, big, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    for (size_t i = 0; i < big; i += 64) memset(m + i, (int) (i / 64 % 7) + 1, 64);
    for (int t : { 1, 4, 8, 10, 12 }) {
        Pool pool(t);
        for (Type ty : { Q4_K, Q8_0 })
            for (int mode = 0; mode < 2; mode++) {
                const size_t st = pack_stride(ty, n), per = mode ? 65536 / st : 256 * 1024 / st;
                const int parts = (int) (big / (per * st));
                std::atomic<float> sink{ 0 };
                double best = 0;
                for (int rep = 0; rep < 5; rep++) {
                    auto t0 = std::chrono::steady_clock::now();
                    auto work = [&](const uint8_t * p) {
                        float y[4], s = 0;
                        Mat a{ ty, n, (int) per * 4, p, st };
                        for (int g = 0; g < (int) per; g++) {
                            mul4(a, g, in, y);
                            s += y[0];
                        }
                        return s;
                    };
                    if (mode)
                        pool.chunks(parts, 1, [&](int a, int b) {
                            for (int i = a; i < b; i++) sink = work(m + i * per * st);
                        });
                    else
                        pool.run([&](int id) {
                            for (int i = 0; i < parts / t / 2; i++) sink = work(m + (size_t) id * (4 << 20));
                        });
                    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                                 bytes = (double) per * st * (mode ? parts : parts / t / 2 * t);
                    best = std::max(best, bytes / s / 1e9);
                }
                printf("threads %2d %s %s %7.1f GB/s\n", t, ty == Q4_K ? "q4_k" : "q8_0", mode ? "memory" : "L2    ", best);
                fflush(stdout);
            }
    }
}
