// NPU のカーネルの試験に使う値を、実際のモデルの重みと、実際の MoE の入力から作る
//   htp_vectors <model.gguf> <層> <入力 (fp32 [行][2048])> <トークン数 T> <種類> <e0> <e1> <出力ファイル>
// 行 i の入力には、ファイルの行 i % 種類 を使う (2巡目からは少し揺らす)。種類を少なくすると、1つの Expert に多くのトークンが集まる
// 正解は倍精度で計算する。Expert は e0 から e1-1 までと共有 Expert だけを足す。比べるために、今の CPU のカーネル (入力を 8bit にする) の値も入れる
#include "htp_vectors.hpp"
#include <thread>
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
    const int32_t head[4] = { 0, T, e0, e1 };
    fwrite(head, 4, 4, f);
    put(x), put(bf), fwrite(sg, 4, D, f), put(used);
    struct Part {   // Expert 1個分の結果
        Bytes q;
        std::vector<int> t;
        std::vector<double> y;
        std::vector<float> c;
    };
    std::vector<int> list{ -1 };   // -1: 共有 Expert
    for (int e = 0; e < N_EXPERT; e++)
        if (used[e]) list.push_back(e);
    auto run = [&](int e, Part & o) {
        const Weights a[3] = { open(e < 0 ? *sh[0] : *ex[0], std::max(e, 0)), open(e < 0 ? *sh[1] : *ex[1], std::max(e, 0)),
            open(e < 0 ? *sh[2] : *ex[2], std::max(e, 0)) };
        for (auto & m : a) o.q.insert(o.q.end(), m.q.begin(), m.q.end());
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
            o.t.push_back(t);
            for (int j = 0; j < D; j++) o.y.push_back(c * y[j]), o.c.push_back((float) c * yc[j]);
        }
    };
    constexpr size_t N = 8;
    for (size_t at = 0; at < list.size(); at += N) {   // N 個ずつ並べて計算し、番号の順に足して書く
        const size_t n = std::min(N, list.size() - at);
        std::vector<Part> o(n);
        std::vector<std::thread> th;
        for (size_t i = 0; i < n; i++) th.emplace_back([&, i] { run(list[at + i], o[i]); });
        for (auto & h : th) h.join();
        for (const Part & p : o) {
            put(p.q);
            for (size_t i = 0; i < p.t.size() * D; i++) yd[p.t[i / D]][i % D] += p.y[i], cpu[(size_t) p.t[i / D] * D + i % D] += p.c[i];
        }
    }
    for (int t = 0; t < T; t++) std::copy(yd[t].begin(), yd[t].end(), &want[(size_t) t * D]);
    put(id), put(w), put(want), put(cpu);
    return fclose(f);
}
