// MTP 層の照合: qwen4.exe --mtp-dump が書いた入力 (埋め込みと本体の残差) を llama.cpp (b13689) の MTP 層にも渡し、出力の残差と logits を比べる。
// 使い方: mtp_ref <mtp.gguf> <dump.bin> [ubatch=512] [repack=1] [own_embd=1] [wrong=0]   (own_embd=0 なら MTP ファイルの埋め込み表を使う)
// wrong は対照用にわざと位置を間違える: 1 = 画像の縦と横を逆にする、2 = 画像も文章と同じく1つずつ進める。画像の位置とそれ以外を分けて表示する
// 出力層と埋め込み表は llama.cpp 側が MTP ファイルの Q4_0、自作側が本体の Q4_K / Q8_0。埋め込みは自作側の値を渡すので、logits だけに出力層の量子化の差が出る
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: mtp_ref mtp.gguf dump.bin [ubatch] [repack]\n");
        return 1;
    }
    auto arg = [&](int i, int d) { return argc > i ? atoi(argv[i]) : d; };
    int n, tail;
    std::vector<float> emb, in, own, lg;
    std::vector<int> tok, place;
    const int D = 2048, H = 8192, V = 248320;
    {
        FILE * f = fopen(argv[2], "rb");
        if (!f) return 1;
        size_t ok = fread(&n, 4, 1, f) + fread(&tail, 4, 1, f);
        tok.resize(n);
        place.resize((size_t) n * 3);
        emb.resize((size_t) n * D);
        in.resize((size_t) n * H);
        own.resize((size_t) n * H);
        lg.resize((size_t) tail * V);
        ok += fread(tok.data(), 4, n, f) + fread(place.data(), 4, place.size(), f);
        for (auto * v : { &emb, &in, &own, &lg }) ok += fread(v->data(), 4, v->size(), f);
        fclose(f);
        if (ok != 2 + n + place.size() + emb.size() + in.size() + own.size() + lg.size()) {
            fprintf(stderr, "truncated dump\n");
            return 1;
        }
    }
    llama_log_set(
        [](ggml_log_level l, const char * t, void *) {
            if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr);
        },
        nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.load_mtp = true;
    mp.use_extra_bufts = arg(4, 1) != 0;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 2;
    auto cp = llama_context_default_params();
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.n_ctx = (uint32_t) (n + 255) / 256 * 256;
    cp.n_batch = cp.n_ctx;
    cp.n_ubatch = (uint32_t) arg(3, 512);
    cp.n_threads = cp.n_threads_batch = 8;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    llama_context * c = llama_init_from_model(m, cp);
    if (!c || llama_model_n_embd_nextn(m) != H) return 3;
    llama_set_embeddings_nextn(c, true, false);
    const bool own_embd = arg(5, 1) != 0;
    const int wrong = arg(6, 0);
    double isum = 0;
    int in_image = 0, after = 0;
    double asum = 0;
    bool seen = false;
    double worst = 0, sum = 0, kl = 0;
    int top = 0;
    std::vector<double> kls, rels;
    llama_batch_ext * b = llama_batch_ext_init(c);
    for (int at = 0; at < n; at += 512) {
        const int T = std::min(512, n - at);
        llama_batch_ext_clear(b);
        for (int i = 0; i < T; i++) {
            const int p = at + i,
                      k = own_embd ? llama_batch_ext_add_embd(b, 0, { &emb[(size_t) p * D], 1, (size_t) D }) : llama_batch_ext_add_token(b, 0, tok[p]);
            if (k != i) {
                fprintf(stderr, "batch add failed %d\n", k);
                return 4;
            }
            const int * w = &place[(size_t) p * 3];
            const bool im = tok[p] == 248056;
            llama_pos pos[4] = { w[0], w[1], w[2], im ? 0 : w[0] };
            if (im && wrong == 1) std::swap(pos[1], pos[2]);
            if (wrong == 2) pos[0] = pos[1] = pos[2] = pos[3] = p;
            if (!llama_batch_ext_set_pos(b, k, pos) || !llama_batch_ext_set_embd_state(b, k, { &in[(size_t) p * H], 1, (size_t) H })
                || !llama_batch_ext_set_output_logits(b, k, p >= n - tail)) {
                fprintf(stderr, "batch set failed\n");
                return 4;
            }
        }
        if (int r = llama_process(c, LLAMA_PROCESS_TYPE_DECODE, b)) {
            fprintf(stderr, "decode failed %d\n", r);
            return 5;
        }
        llama_synchronize(c);
        const float * h = llama_get_embeddings_nextn(c);
        for (int i = 0; i < T; i++) {
            double e = 0, s = 0;
            const float *x = h + (size_t) i * H, *y = &own[(size_t) (at + i) * H];
            for (int j = 0; j < H; j++) {
                e += (x[j] - y[j]) * (double) (x[j] - y[j]);
                s += x[j] * (double) x[j];
            }
            const double r = std::sqrt(e / s);
            rels.push_back(r);
            sum += r;
            if (tok[at + i] == 248056) {
                isum += r;
                in_image++;
                seen = true;
            } else if (seen) {
                asum += r;
                after++;
            }
            worst = std::max(worst, r);
        }
        for (int i = 0; i < T; i++)
            if (at + i >= n - tail) {
                const float *x = llama_get_logits_ith(c, i), *y = &lg[(size_t) (at + i - n + tail) * V];
                auto lse = [&](const float * z) {
                    const float mx = *std::max_element(z, z + V);
                    double s = 0;
                    for (int j = 0; j < V; j++) s += std::exp((double) z[j] - mx);
                    return std::log(s) + mx;
                };
                const double a = lse(x), d = lse(y);
                double k = 0;
                for (int j = 0; j < V; j++) k += std::exp(x[j] - a) * ((x[j] - a) - (y[j] - d));
                kls.push_back(k);
                kl += k;
                top += std::max_element(x, x + V) - x == std::max_element(y, y + V) - y;
            }
    }
    std::sort(rels.begin(), rels.end());
    std::sort(kls.begin(), kls.end());
    printf("%d tokens: residual relative difference mean %.4f median %.4f max %.4f | logits (last %d) KLD mean %.4f median %.4f, top1 agreement %.1f%%\n", n,
        sum / n, rels[n / 2], worst, tail, kl / tail, kls[tail / 2], 100.0 * top / tail);
    if (in_image)
        printf("  inside images: %d tokens, mean %.4f | text after the first image: %d tokens, mean %.4f\n", in_image, isum / in_image, after,
            asum / std::max(after, 1));
    fflush(stdout);
    _Exit(0);
}
