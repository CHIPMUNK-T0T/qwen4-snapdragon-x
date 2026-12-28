// NPU のカーネルの試験に使う値を、実際のモデルの重みと、実際の MoE の入力から作る
//   htp_vectors <model.gguf> <層> <入力 (fp32 [行][2048])> <トークン数 T> <種類> <e0> <e1> <出力ファイル>
// 行 i の入力には、ファイルの行 i % 種類 を使う (2巡目からは少し揺らす)。種類を少なくすると、1つの Expert に多くのトークンが集まる
// 正解は倍精度で計算する。Expert は e0 から e1-1 までと共有 Expert だけを足す。比べるために、今の CPU のカーネル (入力を 8bit にする) の値も入れる
#include "gguf.hpp"
#include "ops.hpp"
#include "pack.hpp"
#include <cstdio>
#include <random>
using Bytes = std::vector<uint8_t>;
struct Weights {   // 行列1つ。q: NPU と CPU で共有する並び、f: 1つずつの値 [m][n]
    int n, m;
    Type type;
    Bytes q;
    std::vector<float> f;
};
static Weights open(const Tensor & w, int e) {   // Q4_K → Q4_T、Q8_0 → Q8_T
    Weights o{ (int) w.ne[0], (int) w.ne[1], w.type == Q4_K ? Q4_T : Q8_T, {}, {} };
    const size_t rb = row_bytes(w.type, o.n), tile = o.type == Q4_T ? TILE_BYTES : TILE8_BYTES;
    o.q.resize(tile_stride(o.type, o.n) * o.m / 32);
    o.f.resize((size_t) o.n * o.m);
    for (int r = 0; r < o.m; r++)
        for (int c = 0; c < o.n; c++) {
            const int j = c % 32;
            uint8_t * t = o.q.data() + tile_stride(o.type, o.n) * (r / 32) + (size_t) (c / 32) * tile;
            const uint8_t * row = w.data + rb * ((size_t) o.m * e + r);
            float & v = o.f[(size_t) r * o.n + c];
            if (o.type == Q8_T) {
                const uint8_t * b = row + c / 32 * 34;
                t[j / 4 * 128 + r % 32 * 4 + j % 4] = b[2 + j];
                memcpy(t + 1024 + r % 32 * 2, b, 2);
                v = f16(b) * (float) (int8_t) b[2 + j];
                continue;
            }
            const uint8_t *b = row + c / 256 * 144, *s = b + 4;
            const int i = c % 256 / 32, q = b[16 + i / 2 * 32 + j], x = i & 1 ? q >> 4 : q & 15;
            t[j / 8 * 128 + r % 32 * 4 + j % 4] |= x << (j & 4 ? 4 : 0);
            const int ls = i < 4 ? s[i] & 63 : (s[i + 4] & 15) | ((s[i - 4] >> 6) << 4), lm = i < 4 ? s[i + 4] & 63 : (s[i + 4] >> 4) | ((s[i] >> 6) << 4);
            const float16_t d[2] = { (float16_t) (f16(b) * ls), (float16_t) (-f16(b + 2) * lm) };
            memcpy(t + 512 + r % 32 * 4, d, 4);
            v = (float) d[0] * x + (float) d[1];
        }
    return o;
}
static std::vector<double> mul(const float * w, int n, int m, const std::vector<double> & x) {
    std::vector<double> y(m, 0);
    for (int r = 0; r < m; r++)
        for (int c = 0; c < n; c++) y[r] += (double) w[(size_t) r * n + c] * x[c];
    return y;
}
static std::vector<float> mul_cpu(const Weights & w, const float * x) {
    std::vector<float> y(w.m);
    Input in;
    in.set(x, w.n);
    in.prepare(w.type);
    for (int s = 0; s < w.m / 32; s++) mul_group({ w.type, w.n, w.m, w.q.data(), tile_stride(w.type, w.n) }, s, in, &y[s * 32]);
    return y;
}
int main(int argc, char ** argv) {
    if (argc != 9) return 1;
    using namespace qwen4;
    const Gguf g(argv[1]);
    const std::string p = "blk." + std::string(argv[2]) + ".ffn_";
    const int T = atoi(argv[4]), kinds = atoi(argv[5]), e0 = atoi(argv[6]), e1 = atoi(argv[7]);
    std::vector<float> x((size_t) D * T), real((size_t) D * kinds);
    FILE * f = fopen(argv[3], "rb");
    if (!f || fread(real.data(), 4, real.size(), f) != real.size()) return printf("cannot read %s\n", argv[3]), 1;
    fclose(f);
    std::mt19937 rng(1);
    std::normal_distribution<float> dist;
    for (int i = 0; i < D * T; i++) x[i] = real[(size_t) (i / D % kinds) * D + i % D] * (i / D < kinds ? 1 : 1 + 0.1f * dist(rng));

    const Tensor *ex[3], *sh[3];
    const char * names[3] = { "gate", "up", "down" };
    for (int i = 0; i < 3; i++) {
        const int a = i < 2 ? D : FF, b = i < 2 ? FF : D;
        ex[i] = &g.get(p + names[i] + "_exps.weight", a, b, N_EXPERT);
        sh[i] = &g.get(p + names[i] + "_shexp.weight", a, b);
        if (ex[i]->type != Q4_K || sh[i]->type != Q8_0) return printf("unexpected weight type\n"), 1;
    }
    const float *router = (const float *) g.get(p + "gate_inp.weight", D, N_EXPERT).data, *sg = (const float *) g.get(p + "gate_inp_shexp.weight", D).data;
    std::vector<uint16_t> bf((size_t) D * N_EXPERT);
    for (size_t i = 0; i < bf.size(); i++) {
        uint32_t u;
        memcpy(&u, router + i, 4);
        if (u & 0xffff) return printf("the router is not BF16\n"), 1;
        bf[i] = (uint16_t) (u >> 16);
    }
    std::vector<int32_t> id((size_t) T * N_USED), used(N_EXPERT, 0);
    std::vector<float> w((size_t) T * (N_USED + 1)), want((size_t) D * T), cpu(want.size());
    std::vector<std::vector<double>> xd(T), yd(T, std::vector<double>(D, 0));
    std::vector<double> wd(w.size());
    for (int t = 0; t < T; t++) {
        xd[t].assign(&x[(size_t) t * D], &x[(size_t) t * D] + D);
        const std::vector<double> q = mul(router, D, N_EXPERT, xd[t]);
        std::vector<int> e(N_EXPERT);
        for (int i = 0; i < N_EXPERT; i++) e[i] = i;
        std::stable_sort(e.begin(), e.end(), [&](int a, int b) { return q[a] > q[b]; });
        double sum = 0;
        for (int i = 0; i < N_USED; i++) sum += std::exp(q[e[i]] - q[e[0]]);
        for (int i = 0; i < N_USED; i++) {
            id[(size_t) t * N_USED + i] = e[i];
            wd[(size_t) t * (N_USED + 1) + i] = std::exp(q[e[i]] - q[e[0]]) / sum;
            if (e[i] >= e0 && e[i] < e1) used[e[i]] = 1;
        }
        wd[(size_t) t * (N_USED + 1) + N_USED] = 1 / (1 + std::exp(-mul(sg, D, 1, xd[t])[0]));
    }
    std::copy(wd.begin(), wd.end(), w.begin());
    f = fopen(argv[8], "wb");
    if (!f) return 1;
    auto put = [&](const auto & v) { fwrite(v.data(), sizeof(v[0]), v.size(), f); };
    const int32_t head[3] = { T, e0, e1 };
    fwrite(head, 4, 3, f);
    put(x), put(bf), fwrite(sg, 4, D, f), put(used);
    for (int e = -1; e < N_EXPERT; e++) {   // -1: 共有 Expert
        if (e >= 0 && !used[e]) continue;
        const Weights a[3] = { open(e < 0 ? *sh[0] : *ex[0], std::max(e, 0)), open(e < 0 ? *sh[1] : *ex[1], std::max(e, 0)),
            open(e < 0 ? *sh[2] : *ex[2], std::max(e, 0)) };
        for (auto & m : a) put(m.q);
        for (int t = 0; t < T; t++) {
            int i = N_USED;
            if (e >= 0)
                for (i = 0; i < N_USED && id[(size_t) t * N_USED + i] != e; i++) {}
            if (e >= 0 && i == N_USED) continue;
            const double c = wd[(size_t) t * (N_USED + 1) + i];
            std::vector<double> gd = mul(a[0].f.data(), D, FF, xd[t]), ud = mul(a[1].f.data(), D, FF, xd[t]);
            for (int j = 0; j < FF; j++) gd[j] = gd[j] / (1 + std::exp(-gd[j])) * ud[j];
            const std::vector<double> y = mul(a[2].f.data(), FF, D, gd);
            std::vector<float> gc = mul_cpu(a[0], &x[(size_t) t * D]), uc = mul_cpu(a[1], &x[(size_t) t * D]);
            glu(gc.data(), uc.data(), FF);
            const std::vector<float> yc = mul_cpu(a[2], gc.data());
            for (int j = 0; j < D; j++) yd[t][j] += c * y[j], cpu[(size_t) t * D + j] += (float) c * yc[j];
        }
    }
    for (int t = 0; t < T; t++) std::copy(yd[t].begin(), yd[t].end(), &want[(size_t) t * D]);
    put(id), put(w), put(want), put(cpu);
    return fclose(f);
}
