// llama.cpp (b13689) で固定のトークン列を評価し、層ごとの途中結果をファイルへ書き出す。自作エンジンの照合用。
// 使い方: dump_ref <model.gguf> <tokens.txt> <out.bin> [threads=8] [repack=1] [ubatch=512] [per_token=0] [dump_from=0]
// dump_from より前のトークンは評価だけして書き出さない
// 形式: 繰り返し { u32 名前長, 名前, u32 型(0=f32,1=i32), i64 ne[4], データ }
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
static FILE * g_out;
static bool g_on = true;
static bool wanted(const char * n) {
    static const char * pre[] = { "model.input_embed", "ple_embd", "ple_gate-", "ple_conv_out-", "hc_mixed-", "hc_combine-", "linear_attn_out-", "attn_output-",
        "ffn_moe_topk-", "ffn_moe_out-", "ffn_out-", "l_last-", "result_norm", "result_output", "indexer_score-" };
    for (auto p : pre)
        if (!strncmp(n, p, strlen(p)) && !strstr(n, "(")) return true;
    return false;
}
static bool cb(ggml_tensor * t, bool ask, void *) {
    if (ask) return g_on && wanted(t->name);
    if (!g_on || !wanted(t->name) || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32)) return true;
    uint32_t len = (uint32_t) strlen(t->name), ty = t->type == GGML_TYPE_I32;
    fwrite(&len, 4, 1, g_out);
    fwrite(t->name, 1, len, g_out);
    fwrite(&ty, 4, 1, g_out);
    fwrite(t->ne, 8, 4, g_out);
    std::vector<char> row(t->ne[0] * 4);
    for (int64_t k = 0; k < t->ne[3]; k++)
        for (int64_t j = 0; j < t->ne[2]; j++)
            for (int64_t i = 0; i < t->ne[1]; i++) {
                ggml_backend_tensor_get(t, row.data(), k * t->nb[3] + j * t->nb[2] + i * t->nb[1], row.size());
                fwrite(row.data(), 1, row.size(), g_out);
            }
    return true;
}
int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: dump_ref model tokens.txt out.bin [threads] [repack] [ubatch] [per_token]\n");
        return 1;
    }
    auto arg = [&](int i, int d) { return argc > i ? atoi(argv[i]) : d; };
    std::vector<llama_token> tok;
    {
        FILE * f = fopen(argv[2], "r");
        if (!f) return 1;
        int v;
        while (fscanf(f, "%d", &v) == 1) tok.push_back(v);
        fclose(f);
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.use_extra_bufts = arg(5, 1) != 0;
    mp.load_mtp = false;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) tok.size() + 64;
    cp.n_batch = cp.n_ctx;
    cp.n_ubatch = arg(6, 512);
    cp.n_threads = cp.n_threads_batch = arg(4, 8);
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.cb_eval = cb;
    llama_context * c = llama_init_from_model(m, cp);
    if (!c) return 3;
    g_out = fopen(argv[3], "wb");
    if (!g_out) return 4;
    const int n = (int) tok.size(), from = arg(8, 0);
    const bool single = arg(7, 0) != 0;
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int p = 0, step; p < n; p += step) {
        step = single ? 1 : p < from ? from - p : n - p;
        g_on = p >= from;
        b.n_tokens = step;
        for (int i = 0; i < step; i++) {
            b.token[i] = tok[p + i];
            b.pos[i] = p + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = g_on;
        }
        if (int r = llama_decode(c, b)) {
            fprintf(stderr, "decode failed %d\n", r);
            return 5;
        }
    }
    fclose(g_out);
    fprintf(stderr, "ok: %zu tokens\n", tok.size());
    return 0;
}
