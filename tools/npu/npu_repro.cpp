// 同じ入力を NPU で繰り返し計算し、結果が1回目と違ったとき、最初に違った段階・トークン・要素の位置を出す
// 使い方: npu_repro <DLLのフォルダー> <model.gguf> <tokens.txt> [トークン数=512] [秒数=240] [調べる名前 (正規表現)]
// 名前の例: "^(linear_attn_out|attn_output|ffn_out|l_last)-"。環境変数 GGML_HEXAGON_* はそのまま NPU 側に伝わる。NPU_LOG=1 と GGML_HEXAGON_PROFILE=1 で、演算ごとの時間を stderr に出す
#include "llama.h"
#include "ggml-backend.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <string>
#include <unordered_map>
#include <vector>
struct Tap {
    std::regex want;
    std::unordered_map<std::string, bool> known;
    std::vector<std::vector<uint8_t>> ref;
    std::vector<std::string> names;
    size_t at = 0;
    bool first = true, bad = false;
    int pass = 0, n = 0;
};
static bool cb(ggml_tensor * t, bool ask, void * p) {
    Tap & s = *(Tap *) p;
    auto k = s.known.find(t->name);
    if (k == s.known.end()) k = s.known.emplace(t->name, std::regex_search(t->name, s.want)).first;
    if (ask) return k->second;
    if (!k->second) return true;
    std::vector<uint8_t> b(ggml_nbytes(t));
    ggml_backend_tensor_get(t, b.data(), 0, b.size());
    const size_t i = s.at++;
    if (!ggml_is_contiguous(t)) {
        if (t->ne[2] != 1 || t->ne[3] != 1) return true;
        const size_t w = ggml_row_size(t->type, t->ne[0]);
        std::vector<uint8_t> d(w * t->ne[1]);
        for (int64_t r = 0; r < t->ne[1]; r++) memcpy(&d[w * r], &b[t->nb[1] * r], w);
        b.swap(d);
    }   // 上位8個の番号は、並べ替え結果の一部を指すだけの行列 const size_t i = s.at++;
    if (s.first) {
        s.ref.push_back(std::move(b));
        s.names.push_back(t->name);
        return true;
    }
    if (s.bad || !memcmp(b.data(), s.ref[i].data(), b.size())) return true;
    s.bad = true;
    const size_t row = b.size() / s.n;
    printf("pass %d: %s [%lld %lld %lld] %s\n", s.pass, t->name, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], ggml_type_name(t->type));
    int shown = 0;
    for (int r = 0; r < s.n; r++)
        if (memcmp(&b[row * r], &s.ref[i][row * r], row) && shown++ < 6) {
            auto val = [&](const std::vector<uint8_t> & v, size_t j) {
                return t->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((const ggml_fp16_t *) &v[row * r])[j])
                    : t->type == GGML_TYPE_I32  ? (float) ((const int32_t *) &v[row * r])[j]
                                                : ((const float *) &v[row * r])[j];
            };
            const size_t m = row / ggml_type_size(t->type);
            double e = 0, q = 0, mx = 0;
            std::string where;
            int cnt = 0, runs = 0;
            long long last = -99;
            for (size_t j = 0; j < m; j++) {
                const double x = val(s.ref[i], j), d = val(b, j) - x;
                q += x * x;
                e += d * d;
                if (d != 0) {
                    cnt++;
                    mx = std::max(mx, std::fabs(d));
                    const long long bl = (long long) j / 32;
                    if (bl != last && runs++ < 24) where += " " + std::to_string(bl);
                    last = bl;
                }
            }
            printf("  token %d: rel err %.2e, %d of %zu values, max diff %.3g (rms %.3g), %d blocks of 32:%s\n", r, std::sqrt(e / q), cnt, m, mx,
                std::sqrt(q / m), runs, where.c_str());
        }
    // Expert ごとの出力 [幅, 8, トークン] なら、どの Expert か、間違った値がほかの行の正しい値と同じかも調べる
    if (t->ne[1] == 8 && t->ne[2] == s.n && t->type != GGML_TYPE_I32) {
        const size_t w = b.size() / s.n / 8, e = ggml_type_size(t->type), W = w / e;
        const uint8_t * R = s.ref[i].data();
        const std::string il = strrchr(t->name, '-');
        const std::vector<uint8_t> * top = nullptr;
        for (size_t k = 0; k < s.names.size(); k++)
            if (s.names[k] == "ffn_moe_topk" + il) top = &s.ref[k];
        auto id = [&](size_t q) { return top ? ((const int32_t *) top->data())[q] : -1; };
        int out = 0;
        for (size_t q = 0; q < (size_t) s.n * 8; q++)
            if (memcmp(&b[w * q], R + w * q, w) && out++ < 12) {
                int users = 0;
                std::string who;
                for (size_t z = 0; z < (size_t) s.n * 8; z++)
                    if (id(z) == id(q)) {
                        if (users++ < 10) who += " " + std::to_string(z / 8);
                    }
                std::string dif;
                int nb = 0;
                for (size_t c = 0; c < W; c += 32)
                    if (memcmp(&b[w * q + c * e], R + w * q + c * e, 32 * e)) {
                        if (nb++ < 70) dif += " " + std::to_string(c / 32);
                    }
                std::string from;
                for (size_t z = 0; z < (size_t) s.n * 8 && from.size() < 80; z++) {
                    size_t c = 0;
                    while (c < W && !memcmp(&b[w * q + c * e], R + w * q + c * e, 32 * e)) c += 32;
                    if (c < W && z != q && !memcmp(&b[w * q + c * e], R + w * z + c * e, 32 * e))
                        from += " token " + std::to_string(z / 8) + " expert " + std::to_string(id(z));
                }
                bool zero = true;
                for (size_t c = 0; c < w; c++) zero &= !b[w * q + c];
                printf("  token %zu slot %zu expert %d (used by %d tokens:%s) wrong blocks %d of %zu:%s%s%s\n", q / 8, q % 8, id(q), users, who.c_str(), nb,
                    W / 32, dif.c_str(), from.empty() ? "" : " | equals the correct row of", (from + (zero ? " | all zero" : "")).c_str());
            }
    }
    printf("  tokens that differ here: %d\n", shown);
    fflush(stdout);
    return true;
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char ** argv) {
    if (argc < 4) return 1;
    const int n = argc > 4 ? atoi(argv[4]) : 512;
    const double secs = argc > 5 ? atof(argv[5]) : 240;
    Tap s;
    s.n = n;
    s.want = std::regex(argc > 6 ? argv[6] : "^(linear_attn_out|attn_output|ffn_out|l_last)-");
    std::vector<llama_token> tok;
    {
        FILE * f = fopen(argv[3], "r");
        if (!f) return 1;
        int v;
        while (fscanf(f, "%d%*[, ]", &v) >= 1) tok.push_back(v);
        fclose(f);
    }
    if ((int) tok.size() < n || n > 512) {
        printf("need %d tokens (512 at most)\n", n);
        return 1;
    }
    llama_log_set(
        [](ggml_log_level l, const char * t, void *) {
            static const bool all = getenv("NPU_LOG") != nullptr;
            if (all || l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr);
        },
        nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    llama_backend_init();
    std::vector<ggml_backend_dev_t> dev;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        auto d = ggml_backend_dev_get(i);
        if (!strncmp(ggml_backend_dev_name(d), "HTP", 3)) dev.push_back(d);
    }
    if (dev.empty()) return 2;
    dev.push_back(nullptr);
    const llama_model_tensor_buft_override off[] = {
        { getenv("PLE_CPU") ? "^(output|blk\\.1\\.ple_conv1d)\\.weight$" : "^output\\.weight$", ggml_backend_cpu_buffer_type() }, { nullptr, nullptr }
    };
    auto mp = llama_model_default_params();
    mp.devices = dev.data();
    mp.n_gpu_layers = 999;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.tensor_buft_overrides = off;
    mp.use_extra_bufts = false;
    llama_model * m = llama_model_load_from_file(argv[2], mp);
    if (!m) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = getenv("THREADS") ? atoi(getenv("THREADS")) : 4;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    if (!(argc > 6 && !strcmp(argv[6], "none"))) {
        cp.cb_eval = cb;
        cp.cb_eval_user_data = &s;
    }
    llama_context * c = llama_init_from_model(m, cp);
    if (!c) return 4;
    llama_set_embeddings_nextn(c, true, false);
    llama_batch b = llama_batch_init(n, 0, 1);
    b.n_tokens = n;
    for (int i = 0; i < n; i++) {
        b.token[i] = tok[i];
        b.pos[i] = i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 0;
    }
    std::vector<float> h0;
    int bad = 0, seen = 0;
    double t0 = now();
    auto pass = [&](int i) {
        s.pass = i;
        s.at = 0;
        s.bad = false;
        llama_memory_clear(llama_get_memory(c), true);
        if (llama_decode(c, b)) {
            printf("decode failed\n");
            exit(5);
        }
        llama_synchronize(c);
    };
    pass(0);
    pass(0);   // 最初の計算で重みの並べ替えが済む。基準は3回目に取り直す
    s.ref.clear();
    s.names.clear();
    pass(0);
    s.first = false;
    const float * h = llama_get_embeddings_nextn(c);
    h0.assign(h, h + (size_t) n * 8192);
    t0 = now();
    int i = 1;
    bool warned = false;
    for (; now() - t0 < secs; i++) {
        pass(i);
        h = llama_get_embeddings_nextn(c);
        const bool d = memcmp(h, h0.data(), h0.size() * 4) != 0;
        bad += d;
        seen += s.bad;
        if (d && !s.bad) {
            size_t j = 0;
            while (!memcmp(&h[j], &h0[j], 4)) j++;
            printf("pass %d: final residual differs from token %zu\n", i, j / 8192);
            fflush(stdout);
        }
        if (i >= 4 && bad == i && !warned) {
            warned = true;
            printf("every pass differs from the reference: the reference itself was off\n");
            break;
        }
    }
    printf(
        "RESULT %zu outputs watched, %d of %d passes differ (%.2f s per pass)\n", s.ref.size(), bad, warned ? i : i - 1, (now() - t0) / (warned ? i : i - 1));
    fflush(stdout);
    return 0;
}
