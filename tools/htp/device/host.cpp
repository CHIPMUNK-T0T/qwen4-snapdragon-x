// CPU 側: host <libcdsprpc.dll> <NPU のプログラムのフォルダー> [htp_vectors が作ったファイル]...
// 自作のプログラムを開き、照合し、部品ごとの速さと電力を測る。署名したカタログ (.cat) が無いと、open が 0x80000406 で断られる
#include "meter.hpp"
#include "q4npu.h"
#include "work_kinds.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
static HMODULE drv;
template <class F> static F sym(const char * n, F) { return (F) (void *) GetProcAddress(drv, n); }
extern "C" {
int remote_handle64_open(const char * n, remote_handle64 * h) { return sym("remote_handle64_open", remote_handle64_open)(n, h); }
int remote_handle64_invoke(remote_handle64 h, uint32_t s, remote_arg * a) { return sym("remote_handle64_invoke", remote_handle64_invoke)(h, s, a); }
int remote_handle64_close(remote_handle64 h) { return sym("remote_handle64_close", remote_handle64_close)(h); }
int remote_session_control(uint32_t r, void * d, uint32_t n) { return sym("remote_session_control", remote_session_control)(r, d, n); }
}
struct Kind {
    int what, threads;
    const char *name, *unit;
    double scale;   // 1秒あたりの量をこの単位にする
    int power;   // 電力も測る (約5秒。電力計の更新は1秒ごと)
};
static const Kind kinds[] = {
    { W_READ, 1, "read memory, 1 thread", "GB/s", 1024e-9, 0 },
    { W_READ, 4, "read memory, 4 threads", "GB/s", 1024e-9, 1 },
    { W_OPEN4_NEAR, 1, "open 4-bit weights from L2, 1 thread", "M tiles/s", 1e-6, 0 },
    { W_OPEN4, 1, "open 4-bit weights, 1 thread", "M tiles/s", 1e-6, 0 },
    { W_OPEN4, 4, "open 4-bit weights, 4 threads", "M tiles/s", 1e-6, 1 },
    { W_OPEN8, 4, "open 8-bit weights, 4 threads", "M tiles/s", 1e-6, 0 },
    { W_HMX_FP16, 1, "HMX fp16", "GMAC/s", 1024e-9, 1 },
    { W_HMX_INT8, 1, "HMX int8", "GMAC/s", 1024e-9, 1 },
    { W_GATHER, 1, "gather inputs, 1 thread", "M tiles/s", 1e-6, 0 },
    { W_GLU, 1, "SiLU and multiply, 1 thread", "M tiles/s", 1e-6, 0 },
    { W_SCATTER, 1, "add outputs, 1 thread", "M tiles/s", 1e-6, 0 },
    { W_DELTA_CORE, 1, "DeltaNet state update, 1 thread", "k token heads/s", 1e-3, 0 },
    { W_DELTA, 1, "DeltaNet, one layer, 1 thread", "k tokens/s", 1e-3, 1 },
    { W_EXPERT16, 1, "expert, 16 tokens, 1 thread", "GMAC/s", 1024e-9, 0 },
    { W_EXPERT32, 1, "expert, 32 tokens, 1 thread", "GMAC/s", 1024e-9, 0 },
    { W_EXPERT64, 1, "expert, 64 tokens, 1 thread", "GMAC/s", 1024e-9, 1 },
    { W_EXPERT128, 1, "expert, 128 tokens, 1 thread", "GMAC/s", 1024e-9, 0 },
};
int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) return 1;
    SetEnvironmentVariableA("ADSP_LIBRARY_PATH", argv[2]);
    _putenv_s("ADSP_LIBRARY_PATH", argv[2]);
    if (!(drv = LoadLibraryA(argv[1]))) return printf("no driver\n"), 1;
    remote_rpc_control_unsigned_module u{ 3, 1 };
    printf("unsigned request: 0x%x\n", remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof u));
    remote_handle64 h = 0;
    int r = q4npu_open("file:///libq4npu_skel.so?q4npu_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h);
    printf("open: 0x%x\n", r);
    if (r) return 2;
    static char text[4096];
    q4npu_info(h, text, sizeof text);
    printf("%s", text);
    // NPU と共有するメモリ。ここに置くと、呼び出しのときに写しが作られない
    auto alloc = (void * (*)(int, uint32_t, int) )(void *) GetProcAddress(drv, "rpcmem_alloc");
    auto release = (void (*)(void *))(void *) GetProcAddress(drv, "rpcmem_free");
    if (!alloc || !release) return printf("no shared memory\n"), 1;
    int bad = strstr(text, "FAIL") != nullptr;
    for (int i = 3; i < argc; i++) {
        FILE * f = fopen(argv[i], "rb");
        if (!f) return printf("cannot open %s\n", argv[i]), 1;
        fseek(f, 0, SEEK_END);
        const int n = ftell(f);
        fseek(f, 0, SEEK_SET);
        auto * p = (unsigned char *) alloc(25, 1, n);
        if (!p || (int) fread(p, 1, n, f) != n) return printf("cannot read %s\n", argv[i]), 1;
        fclose(f);
        r = q4npu_check(h, p, n, text, sizeof text);
        printf("== %s: 0x%x\n%s", argv[i], r, text);
        bad |= r;
        release(p);
    }
    // L2 (1MB) や、システムのキャッシュに収まらない大きさ。1回に 64MB 以上を渡すと、計算は終わるのに
    // 戻り値が (エラーなしで) 0 になる (2026-12-29、32MB までは正しい)
    const int size = 32 << 20;
    auto * data = (unsigned char *) alloc(25, 1, size);
    if (!data) return printf("no shared memory\n"), 1;
    for (int i = 0; i < size; i++) data[i] = (unsigned char) (i * 2654435761u >> 24);
    Meter m;
    Meter::Snap a, b;
    auto watts = [&] { return b.t[0] > a.t[0] ? (b.e[0] - a.e[0]) * 3.6e-9 / ((b.t[0] - a.t[0]) * 1e-3) : 0; };
    double low = 1e9;
    printf("%-40s %10s %-10s %8s %8s %8s\n", "", "speed", "", "MHz", "watts", "extra");
    for (const Kind & k : kinds) {
        int64 done = 0;
        uint64 cyc = 0, us = 0;
        int reps = 16;
        double idle = 0;
        if (k.power) {   // 他の作業の影響を減らすため、待っているときの電力を毎回すぐ前で測る
            a = m.snap();
            Sleep(3000);
            b = m.snap();
            low = std::min(low, idle = watts());
        }
        const double want = k.power ? 5e6 : 5e5;
        for (;; reps = (int) std::min(1e9, reps * std::max(2.0, want / (double) std::max<uint64>(us, 1)))) {   // 決めた長さになる回数を探す
            a = m.snap();
            if ((r = q4npu_time(h, k.what, k.threads, reps, data, size, &done, &cyc, &us))) break;
            if (done <= 0 || !us) {   // 値が返っていない。続けると回数が際限なく増える
                r = -1;
                break;
            }
            b = m.snap();
            if ((double) us > want * 0.7) break;
        }
        if (r) {
            printf("%-40s FAIL 0x%x\n", k.name, r);
            bad = 1;
            continue;
        }
        printf("%-40s %10.2f %-10s %8.0f", k.name, (double) done / (double) us * 1e6 * k.scale, k.unit, (double) cyc / (double) us);
        k.power ? printf(" %8.1f %8.1f\n", watts(), watts() - idle) : printf("\n");
    }
    release(data);
    q4npu_close(h);
    printf("idle %.1f W\n", low);
    return bad;
}
