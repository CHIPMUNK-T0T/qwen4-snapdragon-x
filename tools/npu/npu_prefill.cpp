// llama.cpp (GenieX 同梱版) で Prefill の速さを測り、末尾64トークンの logits を dump_ref と同じ形式で書き出す
// 使い方: npu_prefill <DLLのフォルダー> <model.gguf> <tokens.txt> <cpu|npu> [ubatch=512] [繰り返し=3] [logits の出力先]
// 環境変数 STATE=名前 を付けると、繰り返しごとに計算後の状態を「名前.回数」へ書き出す
// 環境変数 MMAP=1 を付けると、NPU に載せない N-gram 表 (11GB) を mmap で読む
// 環境変数 BENCH=512,2048 を付けると、先頭から指定の長さだけ Prefill する測定を順に行い、速度・電力・他のプログラムの負荷を出す
#include "../../src/meter.hpp"
#include "llama.h"
#include <psapi.h>
#include "ggml-backend.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
// ub トークンずつ渡し、毎回終わるのを待つ。まとめて渡すと、NPU が前の分を計算している間に次の分の入力 (KV の書き込み先など) が上書きされ、KV が ub 個ずれた位置に入る
static int decode(llama_context * c, llama_batch b, int ub) {
    const int n = b.n_tokens;
    for (int at = 0; at < n; at += ub) {
        llama_batch p = b;
        p.n_tokens = n - at < ub ? n - at : ub;
        p.token += at;
        p.pos += at;
        p.n_seq_id += at;
        p.seq_id += at;
        p.logits += at;
        if (int e = llama_decode(c, p)) return e;
        llama_synchronize(c);
    }
    return 0;
}
static void mem(const char * what) {
    PROCESS_MEMORY_COUNTERS_EX p{};
    p.cb = sizeof p;
    GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *) &p, sizeof p);
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    GlobalMemoryStatusEx(&m);
    printf("memory %s: working set %.1f GB, private %.1f GB, PC free %.1f GB\n", what, p.WorkingSetSize / 1073741824.0, p.PrivateUsage / 1073741824.0,
        m.ullAvailPhys / 1073741824.0);
    fflush(stdout);
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char ** argv) {
    if (argc < 5) return 1;
    const bool npu = !strcmp(argv[4], "npu");
    const int ub = argc > 5 ? atoi(argv[5]) : 512, reps = argc > 6 ? atoi(argv[6]) : 3;
    std::vector<llama_token> tok;
    {
        FILE * f = fopen(argv[3], "r");
        if (!f) return 1;
        int v;
        while (fscanf(f, "%d", &v) == 1) tok.push_back(v);
        fclose(f);
    }
    ggml_backend_load_all_from_path(argv[1]);
    llama_backend_init();
    auto mp = llama_model_default_params();
    std::vector<ggml_backend_dev_t> dev;
    if (npu)
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            auto d = ggml_backend_dev_get(i);
            if (!strncmp(ggml_backend_dev_name(d), "HTP", 3)) dev.push_back(d);
        }
    printf("devices used: %zu\n", dev.size());
    if (npu && dev.empty()) return 2;
    dev.push_back(nullptr);
    mp.devices = dev.data();
    mp.n_gpu_layers = npu ? 999 : 0;
    if (getenv("MMAP")) mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    double t0 = now();
    llama_model * m = llama_model_load_from_file(argv[2], mp);
    if (!m) {
        printf("model load failed\n");
        return 3;
    }
    printf("load %.1f s\n", now() - t0);
    fflush(stdout);
    auto cp = llama_context_default_params();
    const int n = (int) tok.size();
    cp.n_ctx = n + 64;
    cp.n_batch = n;
    cp.n_ubatch = ub;
    cp.n_threads = cp.n_threads_batch = getenv("THREADS") ? atoi(getenv("THREADS")) : 8;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    llama_context * c = llama_init_from_model(m, cp);
    if (!c) {
        printf("context failed\n");
        return 4;
    }
    llama_batch b = llama_batch_init(n, 0, 1);
    mem("after load");
    const char * state = getenv("STATE");
    if (const char * p = getenv("BENCH")) {
        Meter mt;
        mt.idle("idle", 8000);
        while (*p) {
            char * e;
            const int k = (int) strtol(p, &e, 10);
            if (e == p || k < 1 || k > n) return 6;
            p = *e ? e + 1 : e;
            llama_memory_clear(llama_get_memory(c), true);
            b.n_tokens = k;
            for (int i = 0; i < k; i++) {
                b.token[i] = tok[i];
                b.pos[i] = i;
                b.n_seq_id[i] = 1;
                b.seq_id[i][0] = 0;
                b.logits[i] = i + 1 == k;
            }
            mt.start();
            if (decode(c, b, ub)) return 5;
            volatile float z = llama_get_logits_ith(c, -1)[0];
            (void) z;
            mt.stop(npu ? "NPU" : "LCPU", k);
            mem("after run");
        }
        return 0;
    }
    const char * path = argc > 7 ? argv[7] : nullptr;
    for (int r = 0; r < reps + (path ? 1 : 0); r++) {
        const bool dump = r == reps;
        llama_memory_clear(llama_get_memory(c), true);
        b.n_tokens = n;
        for (int i = 0; i < n; i++) {
            b.token[i] = tok[i];
            b.pos[i] = i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = i + 1 == n || (dump && i >= n - 64);
        }
        t0 = now();
        if (int e = decode(c, b, ub)) {
            printf("decode failed %d\n", e);
            return 5;
        }
        const float * lg = llama_get_logits_ith(c, -1);
        const double d = now() - t0;
        if (!dump) {
            printf("prefill %d tokens: %.1f tok/s, first logit %.4f\n", n, n / d, lg[0]);
            fflush(stdout);
            if (state) {
                const double t1 = now();
                std::vector<uint8_t> buf(llama_state_seq_get_size(c, 0));
                const size_t z = llama_state_seq_get_data(c, buf.data(), buf.size(), 0);
                printf("state %.1f MB in %.3f s\n", z / 1e6, now() - t1);
                FILE * f = fopen((std::string(state) + "." + std::to_string(r)).c_str(), "wb");
                if (!f) return 7;
                fwrite(buf.data(), 1, z, f);
                fclose(f);
                mem("after run");
            }
            continue;
        }
        FILE * f = fopen(path, "wb");
        const int V = llama_vocab_n_tokens(llama_model_get_vocab(m));
        for (int i = n - 64; i < n; i++) {
            uint32_t len = 13, ty = 0;
            int64_t ne[4] = { V, 1, 1, 1 };
            fwrite(&len, 4, 1, f);
            fwrite("result_output", 1, 13, f);
            fwrite(&ty, 4, 1, f);
            fwrite(ne, 8, 4, f);
            fwrite(llama_get_logits_ith(c, i - (n - 1) / ub * ub), 4, V, f);
        }
        fclose(f);
    }
    fflush(stdout);
    return 0;
}
