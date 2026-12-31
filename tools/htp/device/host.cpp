// CPU 側: host <libcdsprpc.dll> <NPU のプログラムのフォルダー> [htp_vectors が作ったファイル]...
//         host <libcdsprpc.dll> <NPU のプログラムのフォルダー> --layer <1層分の全部の重みが入ったファイル>   (MoE、DeltaNet、QSA、Hyper-Connections の1層分の速さ、電力、精度)
// 自作のプログラムを開き、照合し、部品ごとの速さと電力を測る。署名したカタログ (.cat) が無いと、open が 0x80000406 で断られる
#include "meter.hpp"
#include "htp_files.h"
#include "q4npu.h"
#include "work_kinds.h"
#include <algorithm>
#include <bit>
#include <cmath>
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
    { W_OPEN4, 1, "open 4-bit weights in VTCM, 1 thread", "M tiles/s", 1e-6, 0 },
    { W_OPEN4, 4, "open 4-bit weights in VTCM, 4 threads", "M tiles/s", 1e-6, 1 },
    { W_OPEN8, 4, "open 8-bit weights, 4 threads", "M tiles/s", 1e-6, 0 },
    { W_HMX_FP16, 1, "HMX fp16", "GMAC/s", 1024e-9, 1 },
    { W_HMX_INT8, 1, "HMX int8", "GMAC/s", 1024e-9, 1 },
    { W_GATHER, 1, "gather inputs, 1 thread", "M tiles/s", 1e-6, 0 },
    { W_GLU, 1, "SiLU and multiply, 1 thread", "M tiles/s", 1e-6, 0 },
    { W_SCATTER, 1, "add outputs, 1 thread", "M tiles/s", 1e-6, 0 },
    { W_DELTA_CORE, 1, "DeltaNet state update, 1 thread", "k token heads/s", 1e-3, 0 },
};
typedef void * (*Alloc)(int, uint32_t, int);
typedef void (*Release)(void *);
// MoE の出力を正解と比べる。正解と違う Expert を選んだトークンは分けて見る。CPU の値は、正解の Expert と重みを使って計算したもの
static int moe_error(const __fp16 * y, const float * x, const float * want, const float * cpu, int T) {
    const int N = T * 2048;
    const auto * id = (const int *) want - 17 * T;
    std::vector<bool> other(T);
    int count = 0;
    double gap = 0;   // 代わりに選んだ Expert との点数の差 (重みの比は e^差)
    const auto * router = (const unsigned short *) (x + N);
    auto score = [&](int t, int e) {
        double q = 0;
        for (int i = 0; i < 2048; i++) q += (double) x[t * 2048 + i] * std::bit_cast<float>((unsigned) router[e * 2048 + i] << 16);
        return q;
    };
    for (int t = 0; t < T; t++) {
        const auto * mine = (const short *) (y + N) + 8 * t;
        const int * right = id + 8 * t;
        double low = 1e9, high = -1e9;
        for (int i = 0; i < 8; i++) {
            if (std::find(mine, mine + 8, right[i]) == mine + 8) other[t] = true, count++, high = std::max(high, score(t, right[i]));
            if (std::find(right, right + 8, mine[i]) == right + 8) low = std::min(low, score(t, mine[i]));
        }
        if (other[t]) gap = std::max(gap, high - low);
    }
    auto error = [&](auto * v, int kind) {   // kind 0: 全部、1: 選んだ Expert が同じトークン、2: 違うトークン
        double d = 0, a = 0;
        for (int i = 0; i < N; i++)
            if (!kind || other[i / 2048] == (kind == 2)) d += ((double) v[i] - want[i]) * ((double) v[i] - want[i]), a += (double) want[i] * want[i];
        return std::sqrt(d / a);
    };
    printf("relative error, all tokens:                NPU %.5f, the CPU kernels %.5f\n", error(y, 0), error(cpu, 0));
    printf("relative error, same experts (%3d tokens): NPU %.5f, the CPU kernels %.5f\n", T - (int) std::count(other.begin(), other.end(), true), error(y, 1),
        error(cpu, 1));
    printf("relative error, a different one:           NPU %.5f, the CPU kernels %.5f; %d choices, scores at most %.4f apart\n", error(y, 2), error(cpu, 2),
        count, gap);
    return error(y, 1) > error(cpu, 1);
}
// ファイルを、NPU と共有するメモリの at バイト目から読む。呼び出しの引数で渡すと、32MB を超えたときに、エラーなしで結果が欠ける
struct SharedFile {
    unsigned char * base = nullptr;
    int fd = -1, n = 0, room = 0;
    SharedFile(const char * path, int at, Alloc alloc) {
        FILE * f = fopen(path, "rb");
        if (!f) return;
        fseek(f, 0, SEEK_END);
        n = ftell(f), room = (n + at + 4095) / 4096 * 4096;
        fseek(f, 0, SEEK_SET);
        base = (unsigned char *) alloc(25, 1, room);
        const bool ok = base && (int) fread(base + at, 1, n, f) == n;
        fclose(f);
        if (ok) fd = ((int (*)(void *))(void *) GetProcAddress(drv, "rpcmem_to_fd"))(base);
        if (fd >= 0 && sym("fastrpc_mmap", fastrpc_mmap)(3, fd, base, 0, room, FASTRPC_MAP_FD)) fd = -1;
    }
};
// 1層分を、本物の重みと入力で計算する
static int layer(remote_handle64 h, const char * path, Alloc alloc) {
    FILE * f = fopen(path, "rb");
    if (!f) return printf("cannot open %s\n", path), 1;
    int kind = -1;
    fread(&kind, 4, 1, f);
    fclose(f);
    const int AT = 128 - (kind == FILE_MOE ? 16 : kind == FILE_DELTA ? 24 : 32);   // 先頭の番号と大きさの後が 128 の倍数に来るようにする
    const auto [base, fd, n, room] = SharedFile(path, AT, alloc);
    if (fd < 0) return printf("cannot share %s\n", path), 1;
    int r = 0;
    const int T = ((const int *) (base + AT))[kind == FILE_QSA ? 2 : 1], N = T * 2048;
    const int more = kind == FILE_HC ? 4 * 2049 * T : kind == FILE_QSA ? 2 * T * 272 : kind == FILE_DELTA ? 32 * 128 * 128 : 8 * T;   // q4npu.idl の layer の y
    const int SIZE = 2 * (N + more);
    auto *y = (__fp16 *) alloc(25, 1, SIZE), *first = (__fp16 *) alloc(25, 1, SIZE);
    static char text[4096];
    uint64 cyc = 0, us = 0;
    int bad = 0;
    auto run = [&](int threads, int reps, __fp16 * o) {
        r = q4npu_layer(h, fd, AT, n, threads, reps, (unsigned char *) o, SIZE, text, sizeof text, &cyc, &us);
        const bool ok = !r && us && !strstr(text, "FAIL");   // 照合の失敗は、番号が 0 で届くことがあるので、文でも見る
        if (!ok) printf("FAIL layer 0x%x\n%s", r, text);
        return ok;
    };
    if (!run(1, 1, first)) return 1;
    printf("%s", text);
    if (const auto * cpu = (const float *) (base + AT + n) - N; kind == FILE_MOE) bad |= moe_error(first, (const float *) (base + AT + 16), cpu - N, cpu, T);
    for (int k = 1; k <= 4; k++) {
        if (!run(k, 1, y)) return 1;
        const bool same = !memcmp(first, y, SIZE);
        bad |= !same;
        if (!run(k, 20, y)) return 1;
        printf("%d threads: %s, %.2f ms, %.0f tokens/s for this layer, %.0f MHz\n", k, same ? "ok   same bits" : "FAIL different", us / 20e3, T * 20e6 / us,
            (double) cyc / us);
    }
    Meter m;
    printf("%8s %10s %8s %8s %12s %12s %6s\n", "MHz", "tokens/s", "watts", "before", "mJ/token", "extra", "other");
    const int reps = (int) (20 * 6e6 / us);
    for (int round = 0; round < 3; round++) {
        auto a = m.snap();
        Sleep(3000);
        auto b = m.snap();
        auto watts = [&] { return (b.e[0] - a.e[0]) * 3.6e-9 / ((b.t[0] - a.t[0]) * 1e-3); };
        const double idle = watts();
        a = m.snap();
        if (!run(4, reps, y)) return 1;
        b = m.snap();
        const double w = watts(), s = us * 1e-6, wall = b.wall - a.wall, other = (b.total - a.total - (b.idle - a.idle) - (b.own - a.own)) / wall;
        printf("%8.0f %10.0f %8.1f %8.1f %12.3f %12.3f %6.1f%s\n", (double) cyc / us, reps * T / s, w, idle, w * s / (reps * (double) T) * 1e3,
            (w - idle) * s / (reps * (double) T) * 1e3, other, other > 1 ? " *" : "");
        bad |= memcmp(first, y, SIZE) != 0;
    }
    printf("%s\n", bad ? "FAIL" : "ok   every run gave the same bits");
    return bad;
}
// 正解のファイル1つを、NPU の上で照合する
static int check_file(remote_handle64 h, const char * path, Alloc alloc, Release release) {
    const SharedFile f(path, 0, alloc);
    if (f.fd < 0) return printf("cannot share %s\n", path), 1;
    static char text[4096];
    text[0] = 0;
    const int r = q4npu_check(h, f.fd, f.n, text, sizeof text);
    const std::string all = text;
    const bool whole = all.ends_with("end\n");
    printf("== %s: 0x%x\n%s", path, r, all.substr(0, all.size() - (whole ? 4 : 0)).c_str());
    if (!whole) printf("FAIL the checks did not run to the end\n");
    const bool bad = r || !whole || strstr(text, "FAIL");
    sym("fastrpc_munmap", fastrpc_munmap)(3, f.fd, f.base, f.room);
    release(f.base);
    return bad;
}
// 部品ごとの速さと電力
static int measure_parts(remote_handle64 h, Alloc alloc, Release release) {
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
    int r = 0, bad = 0;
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
    printf("idle %.1f W\n", low);
    return bad;
}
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
    auto alloc = (Alloc) (void *) GetProcAddress(drv, "rpcmem_alloc");
    auto release = (Release) (void *) GetProcAddress(drv, "rpcmem_free");
    if (!alloc || !release) return printf("no shared memory\n"), 1;
    int bad = strstr(text, "FAIL") != nullptr;
    if (argc == 5 && !strcmp(argv[3], "--layer")) {
        bad |= layer(h, argv[4], alloc);
        q4npu_close(h);
        return bad;
    }
    for (int i = 3; i < argc; i++) bad |= check_file(h, argv[i], alloc, release);
    bad |= measure_parts(h, alloc, release);
    q4npu_close(h);
    return bad;
}
