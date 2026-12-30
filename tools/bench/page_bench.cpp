// メモリのページの大きさ (4KB / 64KB) による読み出し速度の差と、並列区間1回の開始・終了にかかる時間を測る
#include "pool.hpp"
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <random>
using clk = std::chrono::steady_clock;
static double sec(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }
int main() {
    const size_t N = (size_t) 6 << 30, C = 128 << 10;
    Pool p(8);
    std::atomic<uint64_t> sink{ 0 };
    using VA2 = void *(WINAPI *) (HANDLE, void *, SIZE_T, ULONG, ULONG, void *, ULONG);
    auto va2 = (VA2) (void *) GetProcAddress(GetModuleHandleW(L"kernelbase.dll"), "VirtualAlloc2");
    uint8_t * m[2] = { (uint8_t *) VirtualAlloc(nullptr, N, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE),
        (uint8_t *) va2(nullptr, nullptr, N, MEM_RESERVE | MEM_COMMIT | 0x20400000, PAGE_READWRITE, nullptr, 0) };
    printf("4K %p, 64K %p (error %lu)\n", (void *) m[0], (void *) m[1], m[1] ? 0 : GetLastError());
    const int n = (int) (N / C);
    std::vector<int> seq(n), rnd(n);
    for (int i = 0; i < n; i++) seq[i] = rnd[i] = i;
    std::shuffle(rnd.begin(), rnd.end(), std::mt19937(1));
    for (int k = 0; k < 2; k++)
        if (m[k]) {
            auto t = clk::now();
            p.chunks(n, 8, [&](int a, int b) { memset(m[k] + a * C, a, (b - a) * C); });
            printf("%s first touch %.2f s\n", k ? "64K" : " 4K", sec(t));
        }
    auto read = [&](const uint8_t * b, const std::vector<int> & o) {
        auto t = clk::now();
        p.chunks(n, 1, [&](int a, int e) {
            uint64x2_t s = vdupq_n_u64(0);
            for (int i = a; i < e; i++) {
                const uint8_t * q = b + (size_t) o[i] * C;
                for (size_t j = 0; j < C; j += 64) {
                    const uint8x16x4_t v = vld1q_u8_x4(q + j);
                    s = veorq_u64(s, vreinterpretq_u64_u8(veorq_u8(veorq_u8(v.val[0], v.val[1]), veorq_u8(v.val[2], v.val[3]))));
                }
            }
            sink += vaddvq_u64(s);
        });
        return N / sec(t) * 1e-9;
    };
    for (int r = 0; r < 4; r++) {
        for (int k = 0; k < 2; k++)
            if (m[k]) printf("%s seq %5.1f random %5.1f GB/s   ", k ? "64K" : " 4K", read(m[k], seq), read(m[k], rnd));
        printf("\n");
    }
    for (int T : { 4, 6, 8 }) {
        Pool q(T);
        auto t = clk::now();
        for (int i = 0; i < 200000; i++) q.run([](int) {});
        printf("empty parallel region, %d threads: %.2f us\n", T, sec(t) / 200000 * 1e6);
    }
    return (int) (sink & 1) * 0;
}
