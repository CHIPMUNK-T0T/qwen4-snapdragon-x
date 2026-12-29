// NPU の Hyper-Connections の試験に使う値を、実際のモデルの重みと、実際の残差から作る
//   htp_vectors_hc <model.gguf> <層> <attn か ffn> <残差 (fp32 [行][4][2048])> <トークン数 T> <c0> <c1> <出力ファイル>
// 渡す残差は、「前の層の出力 y を足すと、本物の残差になるもの」にする。計算するのは、x の 64列ごとの組 c0〜c1-1。正解は倍精度。比べるために、今の CPU のカーネルの値も入れる
#include "htp_vectors.hpp"
using namespace qwen4;
using Vec = std::vector<double>;
static double sigmoid_d(double x) { return 1 / (1 + std::exp(-x)); }
static int run(char ** argv, int argc) {
    if (argc != 9) return 1;
    const Gguf g(argv[1]);
    const std::string p = "blk." + std::string(argv[2]) + ".hc_" + argv[3];
    const int T = atoi(argv[5]), c0 = atoi(argv[6]), c1 = atoi(argv[7]), W = (c1 - c0) * 64;
    constexpr int S = HC, N = HCD, R = HC_RANK;
    std::vector<float> real((size_t) N * T), res = real, y((size_t) D * T), add((size_t) S * T);
    FILE * f = fopen(argv[4], "rb");
    if (!f || fread(real.data(), 4, real.size(), f) != real.size()) return printf("cannot read %s\n", argv[4]), 1;
    fclose(f);
    const Tensor &td = g.get(p + "_down_inject.weight", N, R + S), &tu = g.get(p + "_up.weight", R, N);
    if (td.type != Q8_0 || tu.type != Q8_0) return printf("unexpected weight type\n"), 1;
    const float * norm = (const float *) g.get(p + "_norm.weight", N).data;
    Tensor a = td, b = td;
    a.ne[1] = R, b.ne[1] = S;
    b.data = td.data + row_bytes(Q8_0, N) * R;
    const Weights down = open(a, 0), up = open(tu, 0);
    Bytes inj(pack_stride(Q8_0, N));
    pack4(Q8_0, N, b.data, inj.data());
    std::vector<float> wi((size_t) S * N);
    for (int r = 0; r < S; r++)
        for (int i = 0; i < N; i++) {
            const uint8_t * q = b.data + row_bytes(Q8_0, N) * r + i / 32 * 34;
            wi[(size_t) r * N + i] = f16(q) * (float) (int8_t) q[2 + i % 32];
        }
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> u(0, 2);
    for (auto & v : add) v = (float) (float16_t) u(rng);
    std::vector<float> want((size_t) T * W), cpu = want, wa((size_t) T * S), ca = wa;
    double other = 0, all = 0;
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < D; i++) y[(size_t) t * D + i] = (float) (float16_t) (0.3f * real[(size_t) ((t + 1) % T) * N + D + i]);
        Vec x(N);
        for (int s = 0; s < S; s++) {
            double sq = 0;
            for (int i = 0; i < D; i++) {
                const size_t k = ((size_t) t * S + s) * D + i;
                res[k] = (float) (float16_t) (real[k] - add[t * S + s] * y[(size_t) t * D + i]);
                const double v = (double) res[k] + (double) add[t * S + s] * y[(size_t) t * D + i];
                real[k] = (float) v, x[s * D + i] = v, sq += v * v;
            }
            for (int i = 0; i < D; i++) x[s * D + i] *= norm[s * D + i] / std::sqrt(sq / D + 1e-6) / S;
        }
        Vec z = mul(down.f.data(), N, R, x);
        const Vec e = mul(wi.data(), N, S, x);
        for (auto & v : z) v = v * sigmoid_d(v);
        std::vector<float> xn(N), lo(R), last(S), gate;
        for (int s = 0; s < S; s++) rms_norm(&real[((size_t) t * S + s) * D], norm + s * D, &xn[s * D], D), wa[t * S + s] = (float) (2 * sigmoid_d(e[s]));
        lo = mul_cpu(down, xn.data());
        Input in;
        in.set(xn.data(), N);
        in.prepare(Q8_0);
        mul4_q8(inj.data(), in, last.data());
        for (int s = 0; s < S; s++) ca[t * S + s] = 2.0f * sigmoid(last[s] / S);
        for (int i = 0; i < R; i += 4) vst1q_f32(&lo[i], vsilu(vmulq_n_f32(vld1q_f32(&lo[i]), 1.0f / S)));
        gate = mul_cpu(up, lo.data());
        for (int j = 0; j < W; j++) {
            const int i = c0 * 64 + j;
            double v = 0;
            float c = 0;
            for (int s = 0; s < S; s++) {
                double d = 0;
                for (int k = 0; k < R; k++) d += (double) up.f[(size_t) (s * D + i) * R + k] * z[k];
                v += x[s * D + i] * sigmoid_d(d), c += xn[s * D + i] * sigmoid(gate[s * D + i]) / S;
            }
            want[(size_t) t * W + j] = (float) v, cpu[(size_t) t * W + j] = c;
            other += (c - v) * (c - v), all += v * v;
        }
    }
    f = fopen(argv[8], "wb");
    if (!f) return 1;
    const int32_t head[8] = { 3, T, c0, c1 };
    auto put = [&](const auto & v) { fwrite(v.data(), sizeof v[0], v.size(), f); };
    fwrite(head, 4, 8, f);
    put(res), put(y), put(add);
    fwrite(norm, 4, N, f);
    put(down.q), put(inj), put(up.q), put(real), put(want), put(cpu), put(wa), put(ca);
    fclose(f);
    printf("%d tokens; relative error of the CPU kernels %.5f\n", T, std::sqrt(other / all));
    return 0;
}
int main(int argc, char ** argv) try { return run(argv, argc); } catch (const std::exception & e) {
    printf("%s\n", e.what());
    return 1;
}
