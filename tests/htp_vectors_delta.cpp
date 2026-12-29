// NPU の DeltaNet の試験に使う値を、実際のモデルの重みと、実際の入力から作る
//   htp_vectors_delta <model.gguf> <層> <入力 (fp32 [行][2048])> <行> <トークン数 T> <h0> <h1> <s0> <s1> <出力ファイル>
// T が行数を超えたら、入力を少し揺らしてくり返す。最初の状態は、同じ入力を揺らしながら 10 周分進めて作る (空の状態だと、減衰の誤差が見えない)
// 正解は倍精度。計算するのは、ヘッドの組 h0〜h1-1 (16個のうち) だけを足した、出力の 32列ごとの組 s0〜s1-1。比べるために、今の CPU のカーネルの値も入れる
#include "htp_vectors.hpp"
using namespace qwen4;
using Vec = std::vector<double>;
static double silu_d(double x) { return x / (1 + std::exp(-x)); }
static double sigmoid_d(double x) { return 1 / (1 + std::exp(-x)); }
struct Head {   // 1トークン分の、1つのヘッドへの入力
    const double *q, *k, *val, *z;
    double beta, dm;
};
static void unit(double * x) {
    double s = EPS;
    for (int i = 0; i < GDN_DIM; i++) s += x[i] * x[i];
    for (int i = 0; i < GDN_DIM; i++) x[i] /= std::sqrt(s);
}
static void step(double * s, const Head & h, const float * gnorm, double * y) {
    double sq = 0;
    for (int j = 0; j < GDN_DIM; j++) {
        double *r = s + j * GDN_DIM, dot = 0, o = 0;
        for (int i = 0; i < GDN_DIM; i++) dot += r[i] * h.k[i];
        const double e = (h.val[j] - (1 + h.dm) * dot) * h.beta;
        for (int i = 0; i < GDN_DIM; i++) o += (r[i] += r[i] * h.dm + h.k[i] * e) * h.q[i];
        y[j] = o / std::sqrt((double) GDN_DIM);
        sq += y[j] * y[j];
    }
    for (int j = 0; j < GDN_DIM; j++) y[j] = y[j] / std::sqrt(sq / GDN_DIM + EPS) * gnorm[j] * sigmoid_d(h.z[j]);
}
int main(int argc, char ** argv) {
    if (argc != 11) return 1;
    const Gguf g(argv[1]);
    const std::string p = "blk." + std::string(argv[2]) + ".";
    const int rows = atoi(argv[4]), T = atoi(argv[5]), h0 = atoi(argv[6]), h1 = atoi(argv[7]), s0 = atoi(argv[8]), s1 = atoi(argv[9]);
    constexpr int W = GDN_CH + GDN_VAL, WARM = 10;
    std::vector<float> x((size_t) D * T), real((size_t) D * rows);
    FILE * f = fopen(argv[3], "rb");
    if (!f || fread(real.data(), 4, real.size(), f) != real.size()) return printf("cannot read %s\n", argv[3]), 1;
    fclose(f);
    std::mt19937 rng(1);
    std::normal_distribution<float> dist;
    for (int i = 0; i < D * T; i++) x[i] = real[(size_t) (i / D % rows) * D + i % D] * (i / D < rows ? 1 : 1 + 0.1f * dist(rng));
    const Tensor &tq = g.get(p + "attn_qkv_gate.weight", D, W), &tba = g.get(p + "ssm_beta_alpha.weight", D, 2 * GDN_V),
                 &to = g.get(p + "ssm_out.weight", GDN_VAL, D);
    if (tq.type != Q4_K || to.type != Q4_K || tba.type != BF16) return printf("unexpected weight type\n"), 1;
    const Weights wq = open(tq, 0), wo = open(to, 0);
    const auto * bf = (const uint16_t *) tba.data;
    std::vector<float> wba((size_t) 2 * GDN_V * D);
    for (size_t i = 0; i < wba.size(); i++) {
        const uint32_t u = (uint32_t) bf[i] << 16;
        memcpy(&wba[i], &u, 4);
    }
    const float *cw = (const float *) g.get(p + "ssm_conv1d.weight", GDN_CONV, GDN_CH).data, *dt = (const float *) g.get(p + "ssm_dt.bias", GDN_V).data,
                *la = (const float *) g.get(p + "ssm_a", GDN_V).data, *gnorm = (const float *) g.get(p + "ssm_norm.weight", GDN_DIM).data;
    std::vector<int> ch;   // 使うヘッドの列
    for (int h = h0; h < h1; h++)
        for (int from : { h * GDN_DIM, GDN_QK + h * GDN_DIM, 2 * GDN_QK + h * GDN_DIM, 2 * GDN_QK + (h + GDN_K) * GDN_DIM, GDN_CH + h * GDN_DIM,
                 GDN_CH + (h + GDN_K) * GDN_DIM })
            for (int i = 0; i < GDN_DIM; i++) ch.push_back(from + i);
    // 畳み込む前の値 [T][W] と、beta と減衰のもと
    std::vector<Vec> raw(T), ba(T);
    std::vector<std::vector<float>> raw_cpu(T);
    for (int t = 0; t < T; t++) {
        const Vec xd(&x[(size_t) t * D], &x[(size_t) t * D] + D);
        raw[t].assign(W, 0);
        for (int c : ch)
            for (int i = 0; i < D; i++) raw[t][c] += (double) wq.f[(size_t) c * D + i] * xd[i];
        ba[t] = mul(wba.data(), D, 2 * GDN_V, xd);
        raw_cpu[t] = mul_cpu(wq, &x[(size_t) t * D]);
    }
    std::vector<float> beta((size_t) T * GDN_V), dm(beta.size());
    Vec betad(beta.size()), dmd(beta.size());
    for (int t = 0; t < T; t++)
        for (int v = 0; v < GDN_V; v++) {
            const size_t i = (size_t) t * GDN_V + v;
            beta[i] = (float) (betad[i] = sigmoid_d(ba[t][v]));
            dm[i] = (float) (dmd[i] = std::expm1(std::log1p(std::exp(ba[t][GDN_V + v] + dt[v])) * la[v]));
        }
    // now [3 + n][W] の h ヘッド目を n トークン分進める
    auto run = [&](const std::vector<Vec> & now, int n, int v, double * s, const std::vector<int> & at, std::vector<Vec> * y) {
        const int h = v % GDN_K;
        for (int t = 0; t < n; t++) {
            Vec q(GDN_DIM), k(GDN_DIM), val(GDN_DIM), o(GDN_DIM);
            for (int i = 0; i < GDN_DIM; i++) {
                double * d[3] = { &q[i], &k[i], &val[i] };
                const int c[3] = { h * GDN_DIM + i, GDN_QK + h * GDN_DIM + i, 2 * GDN_QK + v * GDN_DIM + i };
                for (int j = 0; j < 3; j++) {
                    double a = 0;
                    for (int u = 0; u < 4; u++) a += now[t + u][c[j]] * cw[c[j] * GDN_CONV + u];
                    *d[j] = silu_d(a);
                }
            }
            unit(q.data()), unit(k.data());
            const size_t i = (size_t) at[t] * GDN_V + v;
            step(s, { q.data(), k.data(), val.data(), &now[t + 3][GDN_CH + v * GDN_DIM], betad[i], dmd[i] }, gnorm, o.data());
            if (y) std::copy(o.begin(), o.end(), (*y)[t].begin() + v * GDN_DIM);
        }
    };
    const int WT = std::min(T, rows) * WARM;
    std::vector<Vec> warm(3 + WT, Vec(W, 0)), now(3 + T);
    std::vector<int> at(WT), id(T);
    for (int t = 0; t < WT; t++) {
        at[t] = t % std::min(T, rows);
        for (int c : ch) warm[3 + t][c] = raw[at[t]][c] * (1 + 0.1 * dist(rng));
    }
    std::vector<float16_t> state((size_t) GDN_V * GDN_DIM * GDN_DIM, 0), hist((size_t) 3 * GDN_CH), conv((size_t) 4 * GDN_CH);
    std::vector<Vec> core(T, Vec(GDN_VAL, 0));
    std::vector<std::vector<float>> core_cpu(T, std::vector<float>(GDN_VAL, 0));
    std::vector<float> want_s, cpu_s, want((size_t) T * (s1 - s0) * 32), cpu(want.size());
    for (int t = 0; t < 3; t++) {
        now[t].assign(W, 0);
        for (int c = 0; c < GDN_CH; c++) now[t][c] = hist[(size_t) t * GDN_CH + c] = (float16_t) warm[WT + t][c];
    }
    for (int t = 0; t < T; t++) now[3 + t] = raw[t], id[t] = t;
    for (int c = 0; c < GDN_CH; c++)
        for (int u = 0; u < 4; u++) conv[(size_t) u * GDN_CH + c] = (float16_t) cw[c * GDN_CONV + u];
    for (int h = h0; h < h1; h++)
        for (int v = h; v < GDN_V; v += GDN_K) {
            Vec s((size_t) GDN_DIM * GDN_DIM, 0);
            run(warm, WT, v, s.data(), at, nullptr);
            float16_t * sf = &state[(size_t) v * GDN_DIM * GDN_DIM];
            for (size_t i = 0; i < s.size(); i++) s[i] = sf[i] = (float16_t) s[i];
            // 今の CPU のカーネル (src/prefill.cpp の bdelta と同じ順)
            std::vector<float16_t> r(sf, sf + s.size());
            auto row = [&](int t, int c) -> const float * {   // t は -3 から
                static float past[3][GDN_DIM];
                if (t >= 0) return &raw_cpu[t][c];
                for (int i = 0; i < GDN_DIM; i++) past[t + 3][i] = hist[(size_t) (t + 3) * GDN_CH + c + i];
                return past[t + 3];
            };
            for (int t = 0; t < T; t++) {
                float a[3][GDN_DIM], o[GDN_DIM];
                const int c[3] = { h * GDN_DIM, GDN_QK + h * GDN_DIM, 2 * GDN_QK + v * GDN_DIM };
                for (int j = 0; j < 3; j++) {
                    const float * u[4] = { row(t - 3, c[j]), row(t - 2, c[j]), row(t - 1, c[j]), row(t, c[j]) };
                    for (int i = 0; i < GDN_DIM; i += 4) vst1q_f32(a[j] + i, conv4(cw + (c[j] + i) * GDN_CONV, u[0] + i, u[1] + i, u[2] + i, u[3] + i));
                }
                float16_t q[GDN_DIM], k[GDN_DIM];
                gdn_unit(a[0], q), gdn_unit(a[1], k);
                const float d = dm[(size_t) t * GDN_V + v];
                for (int j = 0; j < GDN_DIM; j += 4) {
                    float32x4_t dot = gdn_begin(&r[(size_t) j * GDN_DIM], &r[(size_t) j * GDN_DIM], 0, nullptr, nullptr, nullptr, k);
                    const float16x4_t e = vcvt_f16_f32(gdn_error(a[2] + j, dot, d, beta[(size_t) t * GDN_V + v]));
                    vst1q_f32(o + j,
                        vdivq_f32(gdn_step<false>(&r[(size_t) j * GDN_DIM], k, q, nullptr, e, (float16_t) d, dot), vdupq_n_f32(std::sqrt((float) GDN_DIM))));
                }
                rms_norm(o, gnorm, o, GDN_DIM);
                gate(o, &raw_cpu[t][GDN_CH + v * GDN_DIM], GDN_DIM);
                std::copy(o, o + GDN_DIM, core_cpu[t].begin() + v * GDN_DIM);
            }
            run(now, T, v, s.data(), id, &core);
            want_s.insert(want_s.end(), s.begin(), s.end());
            cpu_s.insert(cpu_s.end(), r.begin(), r.end());
        }
    const int from = s0 * 32, n = (s1 - s0) * 32;
    for (int t = 0; t < T; t++) {
        const Vec y = mul(&wo.f[(size_t) from * GDN_VAL], GDN_VAL, n, core[t]);
        const std::vector<float> yc = mul_cpu(wo, core_cpu[t].data());
        for (int i = 0; i < n; i++) want[(size_t) t * n + i] = (float) y[i], cpu[(size_t) t * n + i] = yc[from + i];
    }
    f = fopen(argv[10], "wb");
    if (!f) return 1;
    auto put = [&](const auto & v) { fwrite(v.data(), sizeof(v[0]), v.size(), f); };
    const int32_t head[6] = { 1, T, h0, h1, s0, s1 };
    fwrite(head, 4, 6, f);
    put(x), put(wq.q), put(wo.q);
    fwrite(bf, 2, (size_t) 2 * GDN_V * D, f);
    put(conv);
    fwrite(gnorm, 4, GDN_DIM, f), fwrite(dt, 4, GDN_V, f), fwrite(la, 4, GDN_V, f);
    put(state), put(hist), put(beta), put(dm), put(want), put(cpu), put(want_s), put(cpu_s);
    return fclose(f);
}
