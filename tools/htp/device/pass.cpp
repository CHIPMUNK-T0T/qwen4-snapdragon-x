// 自作の NPU プログラムで、モデルの先頭の数層か全体を通しで計算し、CPU の残差と比べる
//   pass <libcdsprpc.dll> <NPU のプログラムのフォルダー> <model.gguf> <文章 (.tok)> <層の数> <CPU の l_last-<最後の層> (fp32 [行][4][2048])> [plain (1: DMA を使わない)] [一度に読む数] [出力の名前] [位置]
// 全体を計算したときは、電力も測る (約30秒)
// 出力の名前を渡すと、位置から後ろの logits を、NPU の残差 (<名前>.npu) と CPU の残差 (<名前>.cpu) の両方から計算して書く (tools/ref/kl.py で読む)。出力層は fp32
#include "htp_weights.hpp"
#include "meter.hpp"
#include "ops.hpp"
#include "q4npu.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <thread>
using namespace qwen4;
static HMODULE drv;
template <class F> static F sym(const char * n, F) { return (F) (void *) GetProcAddress(drv, n); }
extern "C" {
int remote_handle64_open(const char * n, remote_handle64 * h) { return sym("remote_handle64_open", remote_handle64_open)(n, h); }
int remote_handle64_invoke(remote_handle64 h, uint32_t s, remote_arg * a) { return sym("remote_handle64_invoke", remote_handle64_invoke)(h, s, a); }
int remote_session_control(uint32_t r, void * d, uint32_t n) { return sym("remote_session_control", remote_session_control)(r, d, n); }
int remote_handle64_close(remote_handle64 h) { return sym("remote_handle64_close", remote_handle64_close)(h); }
}
static void open_row(const Tensor & t, int64_t r, float * o) {
    const int n = (int) t.ne[0];
    const uint8_t * b = t.data + row_bytes(t.type, n) * r;
    if (t.type == F32) memcpy(o, b, (size_t) n * 4);
    else if (t.type != Q4_K) decode_row(t.type, b, o, n);
    else
        for (; o && b < t.data + row_bytes(t.type, n) * (r + 1); b += 144, o += 256)
            for (int i = 0; i < 8; i++) {
                const uint8_t * s = b + 4;
                const int ls = i < 4 ? s[i] & 63 : (s[i + 4] & 15) | (s[i - 4] >> 6) << 4, lm = i < 4 ? s[i + 4] & 63 : (s[i + 4] >> 4) | (s[i] >> 6) << 4;
                const float d = f16(b) * ls, m = f16(b + 2) * lm;
                for (int j = 0; j < 32; j++) o[i * 32 + j] = d * (i & 1 ? b[16 + i / 2 * 32 + j] >> 4 : b[16 + i / 2 * 32 + j] & 15) - m;
            }
}
// 最後の残差 [n][HCD] から logits を求め、dump_ref と同じ形式で書く
static void write_logits(const Gguf & g, const std::string & path, const float * res, int n) {
    auto open = [&](const char * name, int a, int b) {
        const Tensor & t = g.get(name, a, b);
        std::vector<float> f((size_t) a * b);
        for (int i = 0; i < b; i++) open_row(t, i, &f[(size_t) i * a]);
        return f;
    };
    const auto down = open("output_hc_down.weight", HCD, HC_RANK), up = open("output_hc_up.weight", HC_RANK, HCD), norm = open("output_hc_norm.weight", HCD, 1);
    const Tensor & out = g.get("output.weight", D, N_VOCAB);
    std::vector<float> x((size_t) n * D), lg((size_t) n * N_VOCAB);
    auto split = [](int count, auto && f) {
        std::vector<std::jthread> team;
        for (int k = 0; k < 8; k++) team.emplace_back([=] { f(count * k / 8, count * (k + 1) / 8); });
    };
    split(n, [&](int a, int b) {
        for (int t = a; t < b; t++) {
            float xn[HCD], z[HC_RANK];
            for (int s = 0; s < HC; s++) rms_norm(res + ((size_t) t * HC + s) * D, &norm[(size_t) s * D], xn + s * D, D);
            for (int i = 0; i < HC_RANK; i++) {
                const float v = dot_f32(&down[(size_t) i * HCD], xn, HCD) / HC;
                z[i] = v * sigmoid(v);
            }
            for (int i = 0; i < HCD; i++) x[(size_t) t * D + i % D] += xn[i] * sigmoid(dot_f32(&up[(size_t) i * HC_RANK], z, HC_RANK)) / HC;
        }
    });
    split(N_VOCAB, [&, n](int a, int b) {
        float w[D];
        for (int v = a; v < b; v++) {
            open_row(out, v, w);
            for (int t = 0; t < n; t++) lg[(size_t) t * N_VOCAB + v] = dot_f32(w, &x[(size_t) t * D], D);
        }
    });
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    const char name[] = "result_output";
    const uint32_t len = sizeof name - 1, type = 0;
    const int64_t ne[4] = { N_VOCAB, n, 1, 1 };
    fwrite(&len, 4, 1, f), fwrite(name, 1, len, f), fwrite(&type, 4, 1, f), fwrite(ne, 8, 4, f), fwrite(lg.data(), 4, lg.size(), f);
    fclose(f);
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int run(int argc, char ** argv) {
    if (argc < 7) return printf("too few arguments\n"), 1;
    const int layers = atoi(argv[5]), plain = argc > 7 ? atoi(argv[7]) : 1, step = argc > 8 ? atoi(argv[8]) : LAY_T;
    const Gguf g(argv[3]);
    std::vector<int32_t> tok;
    FILE * f = fopen(argv[4], "r");
    for (int v; f && fscanf(f, "%d", &v) == 1;) tok.push_back(v);
    if (f) fclose(f);
    std::vector<float> want;
    if ((f = fopen(argv[6], "rb"))) {
        fseek(f, 0, SEEK_END);
        want.resize(ftell(f) / 4);
        fseek(f, 0, SEEK_SET);
        if (fread(want.data(), 4, want.size(), f) != want.size()) return 1;
        fclose(f);
    }
    const int N = (int) std::min(tok.size(), want.size() / HCD), n_ctx = std::max(8, (N + 7) / 8 * 8);
    if (!N || layers < 1 || layers > N_LAYER || step < 1 || step > LAY_T) return printf("bad input\n"), 1;

    SetEnvironmentVariableA("ADSP_LIBRARY_PATH", argv[2]);
    _putenv_s("ADSP_LIBRARY_PATH", argv[2]);
    if (!(drv = LoadLibraryA(argv[1]))) return printf("no driver\n"), 1;
    remote_rpc_control_unsigned_module u{ 3, 1 };
    if (const int e = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof u)) return printf("FAIL session: 0x%x\n", e), 2;
    remote_handle64 h = 0;
    int r = q4npu_open("file:///libq4npu_skel.so?q4npu_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h);
    if (r) return printf("FAIL open: 0x%x\n", r), 2;
    const auto alloc = (void * (*)(int, uint32_t, int) )(void *) GetProcAddress(drv, "rpcmem_alloc");
    const auto to_fd = (int (*)(void *))(void *) GetProcAddress(drv, "rpcmem_to_fd");
    const auto map = sym("fastrpc_mmap", fastrpc_mmap);
    if (!alloc || !to_fd || !map) return printf("no shared memory\n"), 1;
    auto get = [&](size_t n) {
        auto * p = (uint8_t *) alloc(25, 1, (int) ((n + 4095) / 4096 * 4096));
        if (!p) throw std::runtime_error("out of shared memory");
        return p;
    };
    // 重みを書いてから共有する。NPU の番地に張るのは、NPU 側が使う直前
    std::vector<int> fd(LAY_LAYERS + LAY_LAYERS / 4 + 1, -1);
    std::vector<std::pair<uint8_t *, size_t>> mem(fd.size());
    std::vector<Strip> strips;
    HtpWeights weights(g, strips);
    double t = now();
    for (int il = 0; il < layers; il++) mem[il] = { get(lay_layer_size(il)), lay_layer_size(il) }, weights.layer(il, mem[il].first);
    for (int k = 0; k < layers / 4; k++)
        mem[LAY_LAYERS + k] = { get(lay_kv_size(n_ctx)), lay_kv_size(n_ctx) }, memset(mem[LAY_LAYERS + k].first, 0, lay_kv_size(n_ctx));
    mem.back() = { get(LAY_N_END), LAY_N_END };
    weights.ngram(mem.back().first);
    {
        std::atomic<size_t> next{ 0 };
        std::vector<std::jthread> team;
        for (int i = 0; i < 8; i++)
            team.emplace_back([&] {
                for (size_t a; (a = next.fetch_add(64)) < strips.size();)
                    for (size_t k = a; k < std::min(a + 64, strips.size()); k++) strips[k].run();
            });
    }
    const double t1 = now();
    size_t total = 0;
    for (size_t i = 0; i < fd.size(); i++) {
        if (!mem[i].first) continue;
        fd[i] = to_fd(mem[i].first);
        if ((r = map(3, fd[i], mem[i].first, 0, (mem[i].second + 4095) / 4096 * 4096, FASTRPC_MAP_FD_DELAYED)))
            return printf("FAIL share %zu: 0x%x\n", i, r), 2;
        total += mem[i].second;
    }
    printf("%d layers: weights ready in %.2f s, %.2f GB shared in %.3f s\n", layers, t1 - t, (double) total / 1073741824.0, now() - t1);
    if ((r = q4npu_start(h, fd.data(), (int) fd.size(), n_ctx))) return printf("FAIL start: 0x%x\n", r), 2;
    int bad = 0;
    for (int il : { 0, layers - 1 }) {   // CPU が書いた値が、そのまま NPU から見えるか
        uint64_t mine = 0;
        uint64 its = 0;
        for (int i = 0; i < lay_layer_size(il) / 4; i++) mine += ((const uint32_t *) mem[il].first)[i];
        t = now();
        r = q4npu_sum(h, il, &its);
        const bool same = !r && mine == its;
        printf("%s layer %d as the NPU sees it: 0x%x, %.0f ms\n", same ? "ok  " : "FAIL", il, r, (now() - t) * 1e3);
        bad |= !same;
    }
    if (bad) return q4npu_close(h), 1;

    auto *emb = (float16_t *) get(2 * D * LAY_T), *words = (float16_t *) get(2 * D * LAY_T), *res = (float16_t *) get(2 * HCD * LAY_T);
    auto * rot = (float *) get((3 + LAY_T) * ROT * 4);
    const auto mult = g.ints("qwen4exp.ple.layer_multipliers"), off = g.ints("qwen4exp.ple.head_offsets"), size = g.ints("qwen4exp.ple.head_vocab_sizes");
    const int64_t eos = g.ints("qwen4exp.ple.eos_token_id")[0];
    const Tensor &table = g.get("per_layer_token_embd.weight", PLE_DIM, 160003584), &embd = g.get("token_embd.weight", D, N_VOCAB);
    auto half = [](const float * x, float16_t * y, int n) {
        for (int i = 0; i < n; i++) y[i] = (float16_t) x[i];
    };
    std::vector<double> err(N), all(N);
    std::vector<float> mine((size_t) N * HCD);
    double took = 0;
    uint64_t hash = 14695981039346656037ull;   // 分け方やスレッドの数を変えても同じかを見る
    uint64 us[6], sum[6] = {};
    for (int P = 0; P < N; P += step) {
        const int T = std::min(step, N - P);
        for (int i = 0; i < T; i++) {
            float x[D];
            const int p = P + i;
            decode_row(embd.type, embd.data + row_bytes(embd.type, D) * tok[p], x, D);
            half(x, emb + (size_t) i * D, D);
            int64_t ctx[PLE_NGRAM] = { tok[p] };   // Model::ngram と同じ
            bool cut = false;
            for (int s = 1; s < PLE_NGRAM; s++) cut = cut || p < s || tok[p - s] == eos, ctx[s] = cut ? eos : tok[p - s];
            for (int n = 2, k = 0; n <= PLE_NGRAM; n++) {
                uint64_t mixed = 0;
                for (int j = 0; j < n; j++) mixed ^= (uint64_t) ctx[j] * (uint64_t) mult[j];
                for (int j = 0; j < PLE_HEADS / (PLE_NGRAM - 1); j++, k++)
                    decode_row(table.type, table.data + row_bytes(table.type, PLE_DIM) * (mixed % (uint64_t) size[k] + off[k]), x + k * PLE_DIM, PLE_DIM);
            }
            half(x, words + (size_t) i * D, D);
        }
        for (int i = 0; i < 3 + T; i++) {   // 1 と 0 を回して、cos と sin を取り出す
            float one[HEAD_DIM] = {};
            const int p = std::max(0, P - 3 + i);
            std::fill(one, one + ROT / 2, 1.0f);
            rope(one, Pos{ p, p, p });
            memcpy(rot + (size_t) i * ROT, one, ROT * 4);
        }
        t = now();
        r = q4npu_pass(h, P, T, layers, 4, plain, (const uint8_t *) emb, 2 * D * T, (const uint8_t *) words, 2 * D * T, (const uint8_t *) rot,
            (3 + T) * ROT * 4, (uint8_t *) res, 2 * HCD * T, us, 6);
        took += now() - t;
        if (r) return printf("FAIL pass at %d: 0x%x\n", P, r), q4npu_close(h), 1;
        for (int k = 0; k < 6; k++) sum[k] += us[k];
        for (size_t i = 0; i < (size_t) T * HCD / 4; i++) hash = (hash ^ ((const uint64_t *) res)[i]) * 1099511628211ull, hash ^= hash >> 29;
        for (int i = 0; i < T; i++)
            for (int k = 0; k < HCD; k++) {
                const double w = want[(size_t) (P + i) * HCD + k], d = (mine[(size_t) (P + i) * HCD + k] = res[(size_t) i * HCD + k]) - w;
                err[P + i] += d * d, all[P + i] += w * w;
            }
    }
    std::string power;
    for (int round = 0; layers == N_LAYER && round < 3; round++) {   // 直前に読んだ所を繰り返す。中身は変わるが、計算の量は同じ
        Meter m;
        const int T = std::min(step, N), reps = std::max(1, (int) (6.0 * N / took / T));
        auto a = m.snap();
        Sleep(3000);
        auto b = m.snap();
        const double idle = (b.e[0] - a.e[0]) * 3.6e-9 / ((b.t[0] - a.t[0]) * 1e-3);
        a = m.snap();
        t = now();
        for (int i = 0; i < reps && !r; i++)
            r = q4npu_pass(h, 0, T, layers, 4, plain, (const uint8_t *) emb, 2 * D * T, (const uint8_t *) words, 2 * D * T, (const uint8_t *) rot,
                (3 + T) * ROT * 4, (uint8_t *) res, 2 * HCD * T, us, 6);
        const double s = now() - t;
        b = m.snap();
        const double w = (b.e[0] - a.e[0]) * 3.6e-9 / ((b.t[0] - a.t[0]) * 1e-3),
                     other = (b.total - a.total - (b.idle - a.idle) - (b.own - a.own)) / (b.wall - a.wall);
        char line[200];
        snprintf(line, sizeof line, "%.0f tokens/s, %.1f W (%.1f W before), %.1f mJ/token, cores other %.1f%s\n", reps * T / s, w, idle,
            w * s / (reps * (double) T) * 1e3, other, other > 1 ? " *" : "");
        power += r ? "FAIL power\n" : line;
    }
    q4npu_close(h);
    double e = 0, a = 0;
    std::vector<double> each(N);
    for (int i = 0; i < N; i++) e += err[i], a += all[i], each[i] = std::sqrt(err[i] / all[i]);
    printf("first tokens:");
    for (int i = 0; i < std::min(N, 6); i++) printf(" %.4f", each[i]);
    std::sort(each.begin(), each.end());
    const double rel = std::sqrt(e / a);
    const bool fine = rel < 0.2;   // 途中の振り分けの違いで増えるので、桁の間違いだけを見る。質は KLD で見る
    printf("\n%s residual after layer %d against the CPU: relative error %.4f; per token median %.4f, 90%% %.4f, worst %.4f\n", fine ? "ok  " : "FAIL",
        layers - 1, rel, each[N / 2], each[N * 9 / 10], each[N - 1]);
    const double ms = 1e-3;
    printf("hash %016llx\n", (unsigned long long) hash);
    printf("%d tokens, %d at a time, %s: %.1f ms (%.0f tokens/s for these layers)\n", N, step, plain ? "without DMA" : "with DMA", took * 1e3, N / took);
    printf("ms: hyper-connections %.2f, DeltaNet %.2f, QSA %.2f, MoE %.2f, n-gram %.2f, the rest %.2f\n", sum[0] * ms, sum[1] * ms, sum[2] * ms, sum[3] * ms,
        sum[4] * ms, sum[5] * ms);
    printf("%s", power.c_str());
    if (argc > 9 && layers == N_LAYER) {
        const int from = argc > 10 ? atoi(argv[10]) : 0;
        write_logits(g, std::string(argv[9]) + ".npu", &mine[(size_t) from * HCD], N - from);
        write_logits(g, std::string(argv[9]) + ".cpu", &want[(size_t) from * HCD], N - from);
    }
    return !fine;
}
int main(int argc, char ** argv) try {
    setvbuf(stdout, nullptr, _IONBF, 0);
    return run(argc, argv);
} catch (const std::exception & e) {
    printf("FAIL %s\n", e.what());
    return 1;
}
