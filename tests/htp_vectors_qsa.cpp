// NPU の QSA の試験に使う値を、実際のモデルの重みと、実際の入力から作る
//   htp_vectors_qsa <model.gguf> <層> <入力 (fp32 [行][2048]。位置 0 から)> <位置 P> <トークン数 T> <h0> <h1> <s0> <s1> <出力ファイル>
// 位置 P より前の KV (8bit) と検索キーは、同じ入力から今の CPU のカーネルで作り、正解の計算でもそのまま使う。P から先の T トークンの正解は倍精度で、KV に丸めない
// 計算するのは、ヘッド h0〜h1-1 (16個のうち) だけを足した、出力の 32列ごとの組 s0〜s1-1。比べるために、今の CPU のカーネルの値も入れる
#include "htp_vectors.hpp"
#include "kv.hpp"
#include <atomic>
#include <bit>
#include <thread>
using namespace qwen4;
using Vec = std::vector<double>;
// BF16 の重み (検索キー) は、CPU の値も倍精度で掛ける (今の CPU のカーネルより正確)
static std::vector<float> mul_bf16(const Weights & w, const float * x) {
    const Vec y = mul(w.f.data(), w.n, w.m, Vec(x, x + w.n));
    return { y.begin(), y.end() };
}
static void norm(double * x, const float * w, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += x[i] * x[i];
    for (int i = 0; i < n; i++) x[i] *= w[i] / std::sqrt(s / n + EPS);
}
static void turn(double * x, const float * r) {   // r: cos [32]、sin [32]
    for (int i = 0; i < ROT / 2; i++) {
        const double a = x[i], b = x[i + ROT / 2], c = r[i], s = r[i + ROT / 2];
        x[i] = a * c - b * s, x[i + ROT / 2] = a * s + b * c;
    }
}
template <class F> static void parallel(int from, int to, F f) {
    std::atomic<int> next = from;
    std::vector<std::jthread> all;
    for (int i = 0; i < 10; i++)
        all.emplace_back([&] {
            for (int t; (t = next++) < to;) f(t);
        });
}
static int run(char ** argv, int argc) {
    if (argc != 11) return 1;
    const Gguf g(argv[1]);
    const std::string p = "blk." + std::string(argv[2]) + ".";
    const int P = atoi(argv[4]), T = atoi(argv[5]), h0 = atoi(argv[6]), h1 = atoi(argv[7]), s0 = atoi(argv[8]), s1 = atoi(argv[9]), N = P + T;
    constexpr int KVD = KV_HEADS * HEAD_DIM, O = HEADS * HEAD_DIM, RING = IK_RING, IQ = IDX_HEADS * IDX_DIM;
    std::vector<float> x((size_t) D * N);
    FILE * f = fopen(argv[3], "rb");
    if (!f || fread(x.data(), 4, x.size(), f) != x.size()) return printf("cannot read %s\n", argv[3]), 1;
    fclose(f);
    auto weights = [&](const char * n, int in, int out) {
        const Tensor & t = g.get(p + n, in, out);
        if (t.type == Q8_0) return open(t, 0);
        if (t.type != BF16) throw std::runtime_error(std::string("unexpected type of ") + n);
        Weights o{ in, out, BF16, Bytes(t.data, t.data + 2 * (size_t) in * out), std::vector<float>((size_t) in * out) };
        for (size_t i = 0; i < o.f.size(); i++) o.f[i] = std::bit_cast<float>((uint32_t) ((const uint16_t *) t.data)[i] << 16);
        return o;
    };
    const Weights wq = weights("attn_q.weight", D, 2 * O), wk = weights("attn_k.weight", D, KVD), wv = weights("attn_v.weight", D, KVD),
                  wo = weights("attn_output.weight", O, D), wik = weights("indexer.k_proj.weight", D, IDX_DIM), wiq = weights("indexer.q_proj.weight", D, IQ);
    auto norms = [&](const char * n, int d) { return (const float *) g.get(p + n, d).data; };
    const float *kn = norms("attn_k_norm.weight", HEAD_DIM), *qn = norms("attn_q_norm.weight", HEAD_DIM), *ikn = norms("indexer.k_norm.weight", IDX_DIM),
                *iqn = norms("indexer.q_norm.weight", IDX_DIM);
    // 回転は、CPU の rope と同じ値を、位置 P-3 から並べる
    std::vector<float> rot((size_t) (3 + T) * ROT, 0);
    for (int i = 0; i < 3 + T; i++)
        for (int j = 0; j < ROT / 2 && P - 3 + i >= 0; j++) {
            float one[ROT] = {};
            one[j] = 1;
            rope(one, Pos(P - 3 + i));
            rot[(size_t) i * ROT + j] = one[j], rot[(size_t) i * ROT + ROT / 2 + j] = one[j + ROT / 2];
        }
    // CPU
    KvCache K, V;
    const size_t half = KV_HEADS * KV_SEG * kv_row_bytes(8);
    KvSegments seg(N, 2 * half, 1);
    seg.room(N);
    K.init(8, seg.layer(0), 0), V.init(8, seg.layer(0), half);
    std::vector<float> ik((size_t) N * IDX_DIM), ip((size_t) N / POOL * IDX_DIM + 1), cpu((size_t) T * (s1 - s0) * 32), qg, iq;
    std::vector<std::vector<float>> kr(N), vr(N), ir(N);
    parallel(0, N, [&](int t) {
        const float * in = &x[(size_t) t * D];
        kr[t] = mul_cpu(wk, in), vr[t] = mul_cpu(wv, in), ir[t] = mul_bf16(wik, in);
    });
    std::vector<std::vector<int>> cells(T), right(T);
    std::vector<float> w;
    for (int t = 0; t < N; t++) {
        for (int h = 0; h < KV_HEADS; h++) {
            rms_norm(&kr[t][h * HEAD_DIM], kn, &kr[t][h * HEAD_DIM], HEAD_DIM);
            rope(&kr[t][h * HEAD_DIM], Pos(t));
            kv_put(8, &kr[t][h * HEAD_DIM], K.at(h, t)), kv_put(8, &vr[t][h * HEAD_DIM], V.at(h, t));
        }
        if ((t + 1) % POOL == 0) block_key([&](int u) { return ir[t - u].data(); }, ikn, Pos(t - POOL + 1), &ip[(size_t) (t / POOL) * IDX_DIM]);
        if (t < P) continue;
        const float * in = &x[(size_t) t * D];
        const int n = (t + 1) / POOL > TOP_BLOCKS ? (t + 1) / POOL : 0;
        std::vector<int> & c = cells[t - P];
        if (n) {
            iq = mul_bf16(wiq, in);
            for (int h = 0; h < IDX_HEADS; h++) rms_norm(&iq[h * IDX_DIM], iqn, &iq[h * IDX_DIM], IDX_DIM), rope(&iq[h * IDX_DIM], Pos(t));
            std::vector<float> s(n);
            score_blocks(iq.data(), ip.data(), n, s.data());
            top_blocks(s.data(), n, 0, c);
        }
        for (int u = n * POOL; u <= t; u++) c.push_back(u);
        qg = mul_cpu(wq, in);
        std::vector<float> o(O, 0.0f);
        for (int h = h0; h < h1; h++) {
            float q[HEAD_DIM], *a = &qg[(size_t) h * 2 * HEAD_DIM];
            rms_norm(a, qn, q, HEAD_DIM);
            rope(q, Pos(t));
            attend(K, V, h / (HEADS / KV_HEADS), c.data(), (int) c.size(), q, &o[(size_t) h * HEAD_DIM], w);
            gate(&o[(size_t) h * HEAD_DIM], a + HEAD_DIM, HEAD_DIM);
        }
        const std::vector<float> y = mul_cpu(wo, o.data());
        std::copy(&y[s0 * 32], &y[s0 * 32] + (s1 - s0) * 32, &cpu[(size_t) (t - P) * (s1 - s0) * 32]);
    }
    // 正解。K と V は、位置 P より前は 8bit の値そのもの、P からは丸めない値
    std::vector<Vec> kd(N), vd(N), id(N), ipd(N / POOL);
    parallel(0, N, [&](int t) {
        const Vec in(&x[(size_t) t * D], &x[(size_t) t * D] + D);
        if (t >= P) {
            kd[t] = mul(wk.f.data(), D, KVD, in), vd[t] = mul(wv.f.data(), D, KVD, in), id[t] = mul(wik.f.data(), D, IDX_DIM, in);
            for (int h = 0; h < KV_HEADS; h++) norm(&kd[t][h * HEAD_DIM], kn, HEAD_DIM), turn(&kd[t][h * HEAD_DIM], &rot[(size_t) (t - P + 3) * ROT]);
            return;
        }
        id[t] = Vec(ir[t].begin(), ir[t].end());
        for (auto [c, d] : { std::pair{ &K, &kd[t] }, std::pair{ &V, &vd[t] } }) {
            float r[KVD];
            for (int h = 0; h < KV_HEADS; h++) kv_get(8, c->at(h, t), r + h * HEAD_DIM);
            d->assign(r, r + KVD);
        }
    });
    for (int b = 0; b < N / POOL; b++) {
        ipd[b].assign(&ip[(size_t) b * IDX_DIM], &ip[(size_t) b * IDX_DIM] + IDX_DIM);
        if ((b + 1) * POOL <= P) continue;
        std::fill(ipd[b].begin(), ipd[b].end(), 0);
        for (int u = 0; u < POOL; u++)
            for (int i = 0; i < IDX_DIM; i++) ipd[b][i] += id[b * POOL + u][i] / POOL;
        norm(ipd[b].data(), ikn, IDX_DIM), turn(ipd[b].data(), &rot[(size_t) (b * POOL - P + 3) * ROT]);
    }
    std::vector<float> want(cpu.size());
    parallel(P, N, [&](int t) {
        const Vec in(&x[(size_t) t * D], &x[(size_t) t * D] + D);
        const float * r = &rot[(size_t) (t - P + 3) * ROT];
        const int n = (t + 1) / POOL > TOP_BLOCKS ? (t + 1) / POOL : 0;
        std::vector<int> & c = right[t - P];
        if (n) {
            Vec q = mul(wiq.f.data(), D, IQ, in), s(n, 0);
            for (int h = 0; h < IDX_HEADS; h++) {
                double * a = &q[(size_t) h * IDX_DIM];
                norm(a, iqn, IDX_DIM), turn(a, r);
                for (int b = 0; b < n; b++) {
                    double d = 0;
                    for (int i = 0; i < IDX_DIM; i++) d += a[i] * ipd[b][i];
                    s[b] += std::max(d, 0.0);
                }
            }
            std::vector<int> o(n);
            for (int b = 0; b < n; b++) o[b] = b;
            std::partial_sort(o.begin(), o.begin() + TOP_BLOCKS, o.end(), [&](int a, int b) { return s[a] != s[b] ? s[a] > s[b] : a < b; });
            std::sort(o.begin(), o.begin() + TOP_BLOCKS);
            for (int i = 0; i < TOP_BLOCKS * POOL; i++) c.push_back(o[i / POOL] * POOL + i % POOL);
        }
        for (int u = n * POOL; u <= t; u++) c.push_back(u);
        Vec o(O, 0);
        for (int h = h0; h < h1; h++) {
            Vec q = mul(&wq.f[(size_t) h * 2 * HEAD_DIM * D], D, 2 * HEAD_DIM, in), a(c.size());
            norm(q.data(), qn, HEAD_DIM), turn(q.data(), r);
            const int at = h / (HEADS / KV_HEADS) * HEAD_DIM;
            double top = -1e30, sum = 0;
            for (size_t i = 0; i < c.size(); i++) {
                for (int j = 0; j < HEAD_DIM; j++) a[i] += q[j] * kd[c[i]][at + j] / 16;
                top = std::max(top, a[i]);
            }
            for (double & v : a) sum += v = std::exp(v - top);
            for (size_t i = 0; i < c.size(); i++)
                for (int j = 0; j < HEAD_DIM; j++) o[(size_t) h * HEAD_DIM + j] += a[i] / sum * vd[c[i]][at + j];
            for (int j = 0; j < HEAD_DIM; j++) o[(size_t) h * HEAD_DIM + j] /= 1 + std::exp(-q[HEAD_DIM + j]);
        }
        const Vec y = mul(&wo.f[(size_t) s0 * 32 * O], O, (s1 - s0) * 32, o);
        std::copy(y.begin(), y.end(), &want[(size_t) (t - P) * (s1 - s0) * 32]);
    });
    int other = 0, chosen = 0;
    for (int t = 0; t < T; t++)
        if (right[t].size() >= TOP_BLOCKS * POOL && (P + t + 1) / POOL > TOP_BLOCKS) {
            std::vector<int> same;
            std::set_intersection(right[t].begin(), right[t].end(), cells[t].begin(), cells[t].end(), std::back_inserter(same));
            other += (int) (right[t].size() - same.size()) / POOL, chosen += TOP_BLOCKS;
        }
    // 書き出し
    f = fopen(argv[10], "wb");
    if (!f) return 1;
    auto put = [&](const void * d, size_t n) { fwrite(d, 1, n, f); };
    const int32_t head[8] = { 2, P, T, h0, h1, s0, s1, 0 };
    put(head, sizeof head), put(&x[(size_t) P * D], 4 * (size_t) T * D);
    for (const Weights * m : { &wq, &wo, &wk, &wv, &wik, &wiq }) put(m->q.data(), m->q.size());
    put(kn, 4 * HEAD_DIM), put(qn, 4 * HEAD_DIM), put(ikn, 4 * IDX_DIM), put(iqn, 4 * IDX_DIM), put(rot.data(), 4 * rot.size());
    // 状態。P からの分は 0 にしておく
    const Bytes zero(K.row * T, 0);
    for (const KvCache * c : { &K, &V })
        for (int h = 0; h < KV_HEADS; h++) {
            each_part(P, [&](int a, int n) { put(c->at(h, a), c->row * n); });
            put(zero.data(), zero.size());
        }
    std::vector<float> start((size_t) N / POOL * IDX_DIM, 0), ring((size_t) RING * IDX_DIM, 0);
    std::copy(ip.begin(), ip.begin() + (size_t) (P / POOL) * IDX_DIM, start.begin());
    for (int t = std::max(0, P - RING); t < P; t++) std::copy(ir[t].begin(), ir[t].end(), &ring[(size_t) (t % RING) * IDX_DIM]);
    put(start.data(), 4 * start.size()), put(ring.data(), 4 * ring.size());
    // 正解と、CPU の値。出力、K、V、検索キー
    put(want.data(), 4 * want.size()), put(cpu.data(), 4 * cpu.size());
    for (int cpu_side = 0; cpu_side < 2; cpu_side++) {
        for (int m = 0; m < 2; m++)
            for (int h = 0; h < KV_HEADS; h++)
                for (int t = P; t < N; t++) {
                    float r[HEAD_DIM];
                    if (cpu_side) kv_get(8, (m ? V : K).at(h, t), r);
                    else std::copy_n((m ? vd : kd)[t].begin() + h * HEAD_DIM, HEAD_DIM, r);
                    put(r, sizeof r);
                }
        for (int b = P / POOL; b < N / POOL; b++) {
            float r[IDX_DIM];
            std::copy_n(ipd[b].begin(), IDX_DIM, r);
            put(cpu_side ? &ip[(size_t) b * IDX_DIM] : r, sizeof r);
        }
    }
    // 正解の選択 [T][(N / 4 + 31) / 32]。塊ごとに 1bit。選別しないトークンは 0
    const int words = (N / POOL + 31) / 32;
    std::vector<uint32_t> bits((size_t) T * words, 0);
    for (int t = 0; t < T; t++)
        if ((P + t + 1) / POOL > TOP_BLOCKS)
            for (int i = 0; i < TOP_BLOCKS; i++) bits[(size_t) t * words + right[t][i * POOL] / POOL / 32] |= 1u << (right[t][i * POOL] / POOL % 32);
    put(bits.data(), 4 * bits.size());
    fclose(f);
    printf("from %d, %d tokens; the CPU kernels chose %d of %d blocks differently\n", P, T, other, chosen);
    return 0;
}
int main(int argc, char ** argv) try { return run(argv, argc); } catch (const std::exception & e) {
    printf("%s\n", e.what());
    return 1;
}
