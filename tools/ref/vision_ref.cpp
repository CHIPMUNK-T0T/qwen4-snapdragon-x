// llama.cpp (b13689) で画像の計算を照合する。
//   vision_ref vit <本体.gguf> <mmproj.gguf> <vision_tool の出力>... : 同じ画素から ViT を計算し、層ごとの出力と埋め込みを比べる。本体は語彙だけを読む
//   vision_ref lm <本体.gguf> <qwen4 --image-dump の出力> <logits.bin> [何番目のトークンから書き出すか] [repack=1] [ubatch=2048] [wrong=0]: 同じ埋め込みを使って本体を計算し、logits を dump_ref と同じ形式で書く
// wrong は対照用にわざと位置を間違える: 1 = 画像の縦と横を逆にする、2 = 画像も文章と同じく1つずつ進める
//   logits と一緒に、浅い QSA 層の出力 (attn_output-3,7,11) と選別の点数 (indexer_score-3,7) を <logits.bin>.qsa に書く。位置の間違いは logits の KLD では見えず、ここに出る (vision_cmp.py)
// --image-dump の形式: i32 トークン数, 画像の数, トークン列, 画像ごとに { i32 列, 行数, 列数, 埋め込み [行数*列数][2048] }
#include "llama.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
static std::vector<std::vector<float>> g_layers(27);   // 番号の付いた名前で受け取る
static bool keep(ggml_tensor * t, bool ask, void *) {
    const bool want = !strncmp(t->name, "layer_out-", 10) && !strchr(t->name, ' ');
    if (ask) return want;
    if (!want) return true;
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
    if (const size_t l = (size_t) atoi(t->name + 10); l < g_layers.size()) g_layers[l] = std::move(v);
    return true;
}
static FILE * g_qsa;
static bool keep_qsa(ggml_tensor * t, bool ask, void *) {
    bool want = false;
    for (const char * n : { "attn_output-3", "attn_output-7", "attn_output-11", "indexer_score-3", "indexer_score-7" }) want = want || !strcmp(t->name, n);
    if (ask) return want;
    if (!want || t->type != GGML_TYPE_F32) return true;
    const uint32_t len = (uint32_t) strlen(t->name), ty = 0;
    fwrite(&len, 4, 1, g_qsa);
    fwrite(t->name, 1, len, g_qsa);
    fwrite(&ty, 4, 1, g_qsa);
    fwrite(t->ne, 8, 4, g_qsa);
    std::vector<char> row(t->ne[0] * 4);
    for (int64_t k = 0; k < t->ne[3]; k++)
        for (int64_t j = 0; j < t->ne[2]; j++)
            for (int64_t i = 0; i < t->ne[1]; i++) {
                ggml_backend_tensor_get(t, row.data(), k * t->nb[3] + j * t->nb[2] + i * t->nb[1], row.size());
                fwrite(row.data(), 1, row.size(), g_qsa);
            }
    return true;
}
static void compare(const char * name, const float * a, const float * b, size_t n, int width) {
    double d = 0, s = 0, ab = 0, bb = 0, worst = 1;
    for (size_t i = 0; i < n; i += width) {
        double x = 0, y = 0, z = 0;
        for (int j = 0; j < width; j++) {
            const double p = a[i + j], q = b[i + j];
            d += (p - q) * (p - q);
            x += p * p;
            y += q * q;
            z += p * q;
        }
        s += x;
        ab += z;
        bb += y;
        worst = std::min(worst, z / std::sqrt(x * y));
    }
    printf("  %-12s relative error %.4f, cosine %.6f, worst row %.6f\n", name, std::sqrt(d / s), ab / std::sqrt(s * bb), worst);
}
static std::vector<char> slurp(const char * p) {
    std::vector<char> v;
    FILE * f = fopen(p, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", p);
        exit(1);
    }
    char b[65536];
    for (size_t k; (k = fread(b, 1, sizeof b, f)) > 0;) v.insert(v.end(), b, b + k);
    fclose(f);
    return v;
}
int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: see the source\n");
        return 1;
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto quiet = [](ggml_log_level l, const char * s, void *) {
        if (l >= GGML_LOG_LEVEL_WARN && l != GGML_LOG_LEVEL_CONT) fputs(s, stderr);
    };
    llama_log_set(quiet, nullptr);
    mtmd_log_set(quiet, nullptr);
    auto mp = llama_model_default_params();
    mp.load_mtp = false;
    if (!strcmp(argv[1], "vit")) {
        mp.vocab_only = true;
        llama_model * m = llama_model_load_from_file(argv[2], mp);
        if (!m) return 2;
        auto cp = mtmd_context_params_default();
        cp.use_gpu = false;
        cp.n_threads = 12;
        cp.warmup = false;
        cp.image_min_tokens = 1;
        cp.image_max_tokens = 16384;
        for (int i = 4; i < argc; i++) {
            const auto f = slurp(argv[i]);
            int h[3];
            memcpy(h, f.data(), 12);
            const char * p = f.data() + 12;
            const size_t px = (size_t) h[0] * h[1] * 3, T = (size_t) h[0] * h[1] / 256;
            const float * own = nullptr;
            std::vector<float> all((f.size() - 12 - px) / 4);
            memcpy(all.data(), p + px, all.size() * 4);
            own = all.data();
            mtmd_bitmap * b = mtmd_bitmap_init(h[0], h[1], (const unsigned char *) p);
            printf("%s %dx%d\n", argv[i], h[0], h[1]);
            for (int pass = 0; pass < 2; pass++) {   // 途中を取り出すと遅くなるので、時間は別に測る
                cp.cb_eval = pass ? nullptr : keep;
                mtmd_context * c = mtmd_init_from_file(argv[3], m, cp);
                if (!c) return 3;
                mtmd_input_chunks * ch = mtmd_input_chunks_init();
                mtmd_input_text txt{};
                txt.text = mtmd_default_marker();
                txt.text_len = strlen(txt.text);
                txt.add_special = false;
                txt.parse_special = true;
                const mtmd_bitmap * bs[1] = { b };
                if (mtmd_tokenize(c, ch, &txt, bs, 1)) return 4;
                for (size_t k = 0; k < mtmd_input_chunks_size(ch); k++) {
                    const auto * x = mtmd_input_chunks_get(ch, k);
                    if (mtmd_input_chunk_get_type(x) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
                    const size_t n = mtmd_input_chunk_get_n_tokens(x);
                    if (n != T / 4) {
                        printf("token count differs: %zu\n", n);
                        return 5;
                    }
                    const auto t = std::chrono::steady_clock::now();
                    if (mtmd_encode_chunk(c, x)) return 6;
                    if (pass) {
                        printf("  llama.cpp encode %.0f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
                        continue;
                    }
                    for (int l = 0; l < h[2] && l < (int) g_layers.size(); l++) {
                        char nm[32];
                        snprintf(nm, sizeof nm, "layer %d", l);
                        if (!g_layers[l].empty() && (l < 2 || l % 5 == 0 || l + 1 == h[2]))
                            compare(nm, g_layers[l].data(), own + (size_t) l * T * 1152, T * 1152, 1152);
                    }
                    compare("embeddings", mtmd_get_output_embd(c), own + (size_t) h[2] * T * 1152, n * 2048, 2048);
                }
                mtmd_input_chunks_free(ch);
                mtmd_free(c);
            }
        }
        return 0;
    }
    const auto f = slurp(argv[3]);
    const char * p = f.data();
    int n, k;
    memcpy(&n, p, 4);
    memcpy(&k, p + 4, 4);
    p += 8;
    std::vector<llama_token> tok(n);
    memcpy(tok.data(), p, (size_t) n * 4);
    p += (size_t) n * 4;
    const int from = argc > 5 ? atoi(argv[5]) : 0;
    mp.use_extra_bufts = argc > 6 ? atoi(argv[6]) != 0 : true;
    llama_model * m = llama_model_load_from_file(argv[2], mp);
    if (!m) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n + 64;
    cp.n_batch = cp.n_ctx;
    cp.n_ubatch = argc > 7 ? atoi(argv[7]) : 2048;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    g_qsa = fopen((std::string(argv[4]) + ".qsa").c_str(), "wb");
    if (!g_qsa) return 4;
    cp.cb_eval = keep_qsa;
    llama_context * c = llama_init_from_model(m, cp);
    if (!c) return 3;
    FILE * o = fopen(argv[4], "wb");
    if (!o) return 4;
    llama_pos pos = 0;
    int at = 0;
    const int wrong = argc > 8 ? atoi(argv[8]) : 0;
    llama_seq_id zero = 0;
    auto run = [&](int T, float * embd, int rows, int cols) {
        std::vector<llama_pos> ps((size_t) T * 4, 0);
        std::vector<int32_t> one(T, 1);
        std::vector<llama_seq_id *> sq(T, &zero);
        std::vector<int8_t> lg(T);
        for (int i = 0; i < T; i++) {
            lg[i] = !embd && at + i >= from;
            if (embd) {
                ps[i] = pos;
                ps[T + i] = pos + i / cols;
                ps[T * 2 + i] = pos + i % cols;
                if (wrong == 1) std::swap(ps[T + i], ps[T * 2 + i]);
                if (wrong == 2) ps[i] = ps[T + i] = ps[T * 2 + i] = pos + i;
            } else ps[i] = pos + i;
        }
        llama_batch b{};
        b.n_tokens = T;
        if (embd) b.embd = embd;
        else b.token = &tok[at];
        b.pos = ps.data();
        b.n_seq_id = one.data();
        b.seq_id = sq.data();
        b.logits = lg.data();
        if (int e = llama_decode(c, b)) {
            fprintf(stderr, "decode failed %d\n", e);
            exit(5);
        }
        const int V = llama_vocab_n_tokens(llama_model_get_vocab(m));
        for (int i = 0; i < T; i++)
            if (lg[i]) {
                const char * nm = "result_output";
                uint32_t len = 13, ty = 0;
                int64_t ne[4] = { V, 1, 1, 1 };
                fwrite(&len, 4, 1, o);
                fwrite(nm, 1, len, o);
                fwrite(&ty, 4, 1, o);
                fwrite(ne, 8, 4, o);
                fwrite(llama_get_logits_ith(c, i), 4, V, o);
            }
        at += T;
        pos += embd && wrong != 2 ? std::max(rows, cols) : T;
    };
    for (int i = 0; i < k; i++) {
        int h[3];
        memcpy(h, p, 12);
        p += 12;
        std::vector<float> e((size_t) h[1] * h[2] * 2048);
        memcpy(e.data(), p, e.size() * 4);
        p += e.size() * 4;
        if (h[0] > at) run(h[0] - at, nullptr, 0, 0);
        run(h[1] * h[2], e.data(), h[1], h[2]);
    }
    if (at < n) run(n - at, nullptr, 0, 0);
    fclose(o);
    fclose(g_qsa);
    fprintf(stderr, "ok: %d tokens, %d images, next position %d\n", n, k, pos);
    return 0;
}
