// 実機の上限測定: (1) 純読み出し帯域 (2) W4A8 GEMV/GEMM の実効速度
// 重みは 4bit nibble 詰め。K = 同時に処理するトークン数 (投機Verify相当)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <arm_neon.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include <algorithm>

static double now() {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return double(c.QuadPart) / double(f.QuadPart);
}
static volatile int64_t g_sink;

static int64_t read_only(const uint8_t * p, size_t n) {
    uint8x16_t a = vdupq_n_u8(0), b = a, c = a, d = a;
    for (size_t i = 0; i + 128 <= n; i += 128) {
        uint8x16x4_t x = vld1q_u8_x4(p + i), y = vld1q_u8_x4(p + i + 64);
        a = veorq_u8(a, veorq_u8(x.val[0], y.val[0]));
        b = veorq_u8(b, veorq_u8(x.val[1], y.val[1]));
        c = veorq_u8(c, veorq_u8(x.val[2], y.val[2]));
        d = veorq_u8(d, veorq_u8(x.val[3], y.val[3]));
    }
    a = veorq_u8(veorq_u8(a, b), veorq_u8(c, d));
    return vaddvq_u8(a);
}

// K=1: 4x4 インターリーブ + sdot lane。64B = 128 重み = 16行 x 8列
static int64_t gemv1(const uint8_t * w, size_t n, const int8_t * act, float * out) {
    const int8x16_t m = vdupq_n_s8(0x0f), z = vdupq_n_s8(8);
    float32x4_t f0 = vdupq_n_f32(0), f1 = f0, f2 = f0, f3 = f0;
    const float32x4_t sc = vdupq_n_f32(1e-6f);
    // 2048B ブロック = 16行 x 256列 (group 256)
    for (size_t o = 0; o + 2048 <= n; o += 2048) {
        int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
        const uint8_t * p = w + o;
        for (int c = 0; c < 256; c += 32) {
            int8x16_t A = vld1q_s8(act + c), B = vld1q_s8(act + c + 16);
#define STEP(V, LA, LB)                                                                                                  \
    {                                                                                                                    \
        int8x16x4_t q = vld1q_s8_x4((const int8_t *) p);                                                                 \
        p += 64;                                                                                                         \
        s0 = vdotq_laneq_s32(s0, vsubq_s8(vandq_s8(q.val[0], m), z), V, LA);                                             \
        s1 = vdotq_laneq_s32(s1, vsubq_s8(vandq_s8(q.val[1], m), z), V, LA);                                             \
        s2 = vdotq_laneq_s32(s2, vsubq_s8(vandq_s8(q.val[2], m), z), V, LA);                                             \
        s3 = vdotq_laneq_s32(s3, vsubq_s8(vandq_s8(q.val[3], m), z), V, LA);                                             \
        s0 = vdotq_laneq_s32(s0, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(vreinterpretq_u8_s8(q.val[0]), 4)), z), V, LB); \
        s1 = vdotq_laneq_s32(s1, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(vreinterpretq_u8_s8(q.val[1]), 4)), z), V, LB); \
        s2 = vdotq_laneq_s32(s2, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(vreinterpretq_u8_s8(q.val[2]), 4)), z), V, LB); \
        s3 = vdotq_laneq_s32(s3, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(vreinterpretq_u8_s8(q.val[3]), 4)), z), V, LB); \
    }
            STEP(A, 0, 1) STEP(A, 2, 3) STEP(B, 0, 1) STEP(B, 2, 3)
        }
        f0 = vfmaq_f32(f0, vcvtq_f32_s32(s0), sc);
        f1 = vfmaq_f32(f1, vcvtq_f32_s32(s1), sc);
        f2 = vfmaq_f32(f2, vcvtq_f32_s32(s2), sc);
        f3 = vfmaq_f32(f3, vcvtq_f32_s32(s3), sc);
    }
    vst1q_f32(out, vaddq_f32(vaddq_f32(f0, f1), vaddq_f32(f2, f3)));
    return (int64_t) out[0];
}

// K=2の倍数: smmla。32B(下位/上位nibble) = 8行x8列。タイル 8行 x 256列 = 1024B を L1 に置き K トークンで再利用
static int64_t gemmK(const uint8_t * w, size_t n, const int8_t * act2, int K, float * out) {
    const int8x16_t m = vdupq_n_s8(0x0f), z = vdupq_n_s8(8);
    const float32x4_t sc = vdupq_n_f32(1e-6f);
    float32x4_t acc = vdupq_n_f32(0);
    for (size_t o = 0; o + 1024 <= n; o += 1024) {
        const uint8_t * base = w + o;
        for (int k = 0; k < K; k += 4) {
            const int8_t * a0 = act2 + (size_t) k * 256;   // トークン対 (k, k+1): [8B|8B] 交互
            const int8_t * a1 = act2 + (size_t) (k + 2) * 256;
            int32x4_t r[8];
            for (auto & x : r) x = vdupq_n_s32(0);
            const uint8_t * p = base;
            for (int c = 0; c < 256; c += 16) {
                int8x16x4_t q = vld1q_s8_x4((const int8_t *) p);
                p += 64;
                int8x16_t A0 = vld1q_s8(a0 + 2 * c), A1 = vld1q_s8(a0 + 2 * c + 16);
                int8x16_t B0 = vld1q_s8(a1 + 2 * c), B1 = vld1q_s8(a1 + 2 * c + 16);
                for (int j = 0; j < 4; j++) {
                    int8x16_t lo = vsubq_s8(vandq_s8(q.val[j], m), z);
                    int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(vreinterpretq_u8_s8(q.val[j]), 4)), z);
                    r[j] = vmmlaq_s32(vmmlaq_s32(r[j], lo, A0), hi, A1);
                    r[j + 4] = vmmlaq_s32(vmmlaq_s32(r[j + 4], lo, B0), hi, B1);
                }
            }
            for (int j = 0; j < 8; j++) acc = vfmaq_f32(acc, vcvtq_f32_s32(r[j]), sc);
        }
    }
    vst1q_f32(out, acc);
    return (int64_t) out[0];
}

struct Res {
    double gbps;
};
static double run(const std::vector<int> & cores, uint8_t * buf, size_t total, int mode, double secs) {
    int T = (int) cores.size();
    std::atomic<int> ready{ 0 };
    std::atomic<bool> go{ false };
    std::atomic<bool> stop{ false };
    std::atomic<uint64_t> bytes{ 0 };
    std::vector<std::thread> th;
    for (int t = 0; t < T; t++)
        th.emplace_back([&, t] {
            SetThreadAffinityMask(GetCurrentThread(), 1ull << cores[t]);
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
            alignas(64) static thread_local int8_t act[256 * 64];
            for (int i = 0; i < 256 * 64; i++) act[i] = (int8_t) (i * 37);
            float out[4];
            const size_t chunk = 1 << 20;
            size_t span = total / T / chunk * chunk;
            uint8_t * p = buf + span * t;
            ready++;
            while (!go) YieldProcessor();
            uint64_t local = 0;
            int64_t s = 0;
            size_t off = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                if (mode == 0) s += read_only(p + off, chunk);
                else if (mode == 1) s += gemv1(p + off, chunk, act, out);
                else s += gemmK(p + off, chunk, act, mode, out);
                local += chunk;
                off += chunk;
                if (off >= span) off = 0;
            }
            bytes += local;
            g_sink += s;
        });
    while (ready < T) YieldProcessor();
    double t0 = now();
    go = true;
    Sleep((DWORD) (secs * 1000));
    stop = true;
    double t1 = now();
    for (auto & x : th) x.join();
    return bytes.load() / (t1 - t0) / 1e9;
}

int main(int argc, char ** argv) {
    double secs = argc > 1 ? atof(argv[1]) : 1.5;
    SYSTEM_POWER_STATUS ps;
    GetSystemPowerStatus(&ps);
    printf("AC=%d battery=%d%%  dotprod=%d\n", ps.ACLineStatus, ps.BatteryLifePercent, (int) IsProcessorFeaturePresent(43));
    // L2 共有関係
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationCache, nullptr, &len);
    std::vector<uint8_t> b(len);
    GetLogicalProcessorInformationEx(RelationCache, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) b.data(), &len);
    for (size_t o = 0; o < len;) {
        auto * e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (b.data() + o);
        if (e->Cache.Level >= 2) printf("L%d %lu KB mask=0x%llx\n", e->Cache.Level, e->Cache.CacheSize / 1024, (unsigned long long) e->Cache.GroupMask.Mask);
        o += e->Size;
    }
    size_t total = 3ull << 30;
    uint8_t * buf = (uint8_t *) VirtualAlloc(nullptr, total, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!buf) {
        puts("alloc failed");
        return 1;
    }
    std::vector<std::thread> init;
    for (int t = 0; t < 12; t++)
        init.emplace_back([&, t] {
            uint64_t x = 88172645463325252ull + t;
            for (size_t i = total / 12 / 8 * t; i < total / 12 / 8 * (t + 1); i++) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((uint64_t *) buf)[i] = x;
            }
        });
    for (auto & x : init) x.join();
    struct C {
        const char * name;
        std::vector<int> c;
    };
    std::vector<C> cs = { { "1T", { 0 } }, { "2T c0", { 0, 1 } }, { "4T c0", { 0, 1, 2, 3 } }, { "4T c1", { 4, 5, 6, 7 } }, { "4T c2", { 8, 9, 10, 11 } },
        { "3T 1/cluster", { 0, 4, 8 } }, { "6T 2/cluster", { 0, 1, 4, 5, 8, 9 } }, { "8T c0+c1", { 0, 1, 2, 3, 4, 5, 6, 7 } },
        { "9T 3/cluster", { 0, 1, 2, 4, 5, 6, 8, 9, 10 } }, { "12T", { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 } } };
    printf("%-14s %9s %9s %9s %9s %9s %9s   (GB/s of 4bit weights traversed)\n", "threads", "read", "K=1", "K=4", "K=8", "K=16", "K=32");
    for (auto & c : cs) {
        printf("%-14s", c.name);
        for (int mode : { 0, 1, 4, 8, 16, 32 }) {
            printf(" %9.1f", run(c.c, buf, total, mode, secs));
            fflush(stdout);
        }
        puts("");
    }
    // 持続性能: 12T K=1 を 20 秒
    std::vector<int> all = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    printf("sustained 12T K=1 :");
    for (int i = 0; i < 6; i++) {
        printf(" %.1f", run(all, buf, total, 1, 4));
        fflush(stdout);
    }
    puts("");
    printf("sustained 12T K=16:");
    for (int i = 0; i < 6; i++) {
        printf(" %.1f", run(all, buf, total, 16, 4));
        fflush(stdout);
    }
    puts("");
}
