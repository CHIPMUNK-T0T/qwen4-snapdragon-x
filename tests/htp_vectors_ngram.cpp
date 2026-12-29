// NPU の N-gram の試験に使う値を、実際のモデルの重みと、実際の残差から作る
//   htp_vectors_ngram <model.gguf> <文章 (.tok)> <層 0 の後の残差 (fp32 [行][4][2048])> <先頭の位置 P> <トークン数 T> <s0> <s1> <出力ファイル>
// 正解は倍精度。比べるために、今の CPU のカーネルの値も入れる。畳み込みの履歴は、手前の9トークンを同じ式で計算して作る
#include "htp_vectors.hpp"
using namespace qwen4;
using Vec = std::vector<double>;
static int run(char ** argv, int argc) {
    if (argc != 9) return 1;
    const Gguf g(argv[1]);
    const int P = atoi(argv[4]), T = atoi(argv[5]), s0 = atoi(argv[6]), s1 = atoi(argv[7]), N = P + T;
    if (P < PLE_HIST) return printf("the first position is too small\n"), 1;
    std::vector<float> res((size_t) HCD * N), e((size_t) D * N);
    std::vector<int32_t> tok(N);
    FILE * f = fopen(argv[3], "rb");
    if (!f || fread(res.data(), 4, res.size(), f) != res.size()) return printf("cannot read %s\n", argv[3]), 1;
    fclose(f);
    if (!(f = fopen(argv[2], "r"))) return 1;
    for (auto & t : tok)
        if (fscanf(f, "%d", &t) != 1) return printf("too few tokens\n"), 1;
    fclose(f);
    const auto mult = g.ints("qwen4exp.ple.layer_multipliers"), off = g.ints("qwen4exp.ple.head_offsets"), size = g.ints("qwen4exp.ple.head_vocab_sizes");
    const int64_t eos = g.ints("qwen4exp.ple.eos_token_id")[0];
    const Tensor & table = g.get("per_layer_token_embd.weight", PLE_DIM, 160003584);
    for (int t = 0; t < N; t++) {   // Model::ngram と同じ
        int64_t ctx[PLE_NGRAM] = { tok[t] };
        bool cut = false;
        for (int s = 1; s < PLE_NGRAM; s++) cut = cut || t < s || tok[t - s] == eos, ctx[s] = cut ? eos : tok[t - s];
        for (int n = 2, h = 0; n <= PLE_NGRAM; n++) {
            uint64_t mixed = 0;
            for (int j = 0; j < n; j++) mixed ^= (uint64_t) ctx[j] * (uint64_t) mult[j];
            for (int k = 0; k < PLE_HEADS / (PLE_NGRAM - 1); k++, h++)
                decode_row(
                    table.type, table.data + row_bytes(table.type, PLE_DIM) * (mixed % (uint64_t) size[h] + off[h]), &e[(size_t) t * D + h * PLE_DIM], PLE_DIM);
        }
    }
    const Tensor &tk = g.get("blk.1.ple_key.weight", D, HCD), &tv = g.get("blk.1.ple_value.weight", D, D),
                 &tc = g.get("blk.1.ple_conv1d.weight", PLE_CONV, HCD);
    if (tk.type != Q8_0 || tv.type != Q8_0 || tc.type != BF16) return printf("unexpected weight type\n"), 1;
    const Weights wk = open(tk, 0), wv = open(tv, 0);
    const float *nk = (const float *) g.get("blk.1.ple_norm_key.weight", HCD).data, *nq = (const float *) g.get("blk.1.ple_norm_query.weight", HCD).data,
                *nc = (const float *) g.get("blk.1.ple_norm_conv.weight", HCD).data;
    std::vector<float> conv(PLE_CONV * HCD);
    for (size_t i = 0; i < conv.size(); i++) conv[i] = std::bit_cast<float>((uint32_t) ((const uint16_t *) tc.data)[i] << 16);
    const int R = PLE_HIST + T;
    std::vector<double> now((size_t) R * HCD), v((size_t) R * HCD);
    std::vector<float> cnow(now.size()), cv(now.size()), want((size_t) T * HCD), cpu = want;
    auto unit = [&](const double * x, const float * w, double * y) {
        double s = 0;
        for (int i = 0; i < D; i++) s += x[i] * x[i];
        for (int i = 0; i < D; i++) y[i] = x[i] / std::sqrt(s / D + EPS) * w[i];
    };
    for (int r = 0; r < R; r++) {
        const int t = P - PLE_HIST + r;
        const Vec in(&e[(size_t) t * D], &e[(size_t) t * D] + D), val = mul(wv.f.data(), D, D, in), key = mul(wk.f.data(), D, HCD, in);
        const auto cval = mul_cpu(wv, &e[(size_t) t * D]);
        auto ckey = mul_cpu(wk, &e[(size_t) t * D]);
        for (int s = 0; s < HC; s++) {
            const float * x = &res[((size_t) t * HC + s) * D];
            const size_t at = ((size_t) r * HC + s) * D;
            Vec k(D), q(D);
            unit(&key[s * D], nk + s * D, k.data()), unit(Vec(x, x + D).data(), nq + s * D, q.data());
            double dot = 0;
            for (int i = 0; i < D; i++) dot += k[i] * q[i];
            dot /= std::sqrt((double) D);
            const double m = std::sqrt(std::max(std::fabs(dot), 1e-6)), a = 1 / (1 + std::exp(dot > 0 ? -m : m));
            for (int i = 0; i < D; i++) v[at + i] = val[i] * a;
            unit(&v[at], nc + s * D, &now[at]);
            float cq[D];   // Model::ple_gate と同じ
            rms_norm(&ckey[s * D], nk + s * D, &ckey[s * D], D), rms_norm(x, nq + s * D, cq, D);
            const float cd = dot_f32(&ckey[s * D], cq, D) / std::sqrt((float) D), cm = std::sqrt(std::max(std::fabs(cd), 1e-6f)),
                        ca = sigmoid(cd > 0 ? cm : -cm);
            for (int i = 0; i < D; i++) cv[at + i] = cval[i] * ca;
            rms_norm(&cv[at], nc + s * D, &cnow[at], D);
        }
    }
    for (int t = 0; t < T; t++)
        for (int i = 0; i < HCD; i++) {
            const size_t at = (size_t) (PLE_HIST + t) * HCD + i;
            double a = 0;
            for (int k = 0; k < 4; k++) a += conv[(size_t) i * 4 + k] * now[at - (size_t) (3 - k) * 3 * HCD];
            const float x = res[(size_t) (P + t) * HCD + i];
            want[(size_t) t * HCD + i] = (float) (x + v[at] + a / (1 + std::exp(-a)));
            if (i % 4) continue;
            float b[4];
            vst1q_f32(b, conv4(&conv[(size_t) i * 4], &cnow[at - 9 * HCD], &cnow[at - 6 * HCD], &cnow[at - 3 * HCD], &cnow[at]));
            for (int j = 0; j < 4; j++) cpu[(size_t) t * HCD + i + j] = res[(size_t) (P + t) * HCD + i + j] + (cv[at + j] + b[j]);
        }
    std::vector<float> ring((size_t) PLE_RING * HCD);
    for (int r = 0; r < PLE_HIST; r++)
        for (int i = 0; i < HCD; i++) ring[(size_t) ((P - PLE_HIST + r) % PLE_RING) * HCD + i] = (float) now[(size_t) r * HCD + i];
    std::vector<float> last(HCD);
    for (int i = 0; i < HCD; i++) last[i] = (float) now[(size_t) (R - 1) * HCD + i];
    std::vector<float16_t> hc(4 * HCD);   // [4][4 * D]
    for (int i = 0; i < HCD; i++)
        for (int k = 0; k < 4; k++) hc[(size_t) k * HCD + i] = (float16_t) conv[(size_t) i * 4 + k];
    f = fopen(argv[8], "wb");
    if (!f) return 1;
    const int32_t head[8] = { 4, P, T, s0, s1 };
    auto put = [&](const auto * p, size_t n) { fwrite(p, sizeof *p, n, f); };
    put(head, 8), put(&e[(size_t) P * D], (size_t) T * D), put(&res[(size_t) P * HCD], (size_t) T * HCD);
    put(wk.q.data(), wk.q.size()), put(wv.q.data(), wv.q.size()), put(nk, HCD), put(nq, HCD), put(nc, HCD), put(hc.data(), hc.size()),
        put(ring.data(), ring.size());
    put(want.data(), want.size()), put(cpu.data(), cpu.size()), put(last.data(), last.size());
    fclose(f);
    return 0;
}
int main(int argc, char ** argv) try { return run(argv, argc); } catch (const std::exception & e) {
    printf("%s\n", e.what());
    return 1;
}
