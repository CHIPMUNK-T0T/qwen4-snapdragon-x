// pack.hpp の計算を、照合済みの1行ずつの計算 (quant.hpp) と標準の数学関数に対して確かめる
#include "../src/kv.hpp"
#include "../src/pack.hpp"
#include "../src/pool.hpp"
#include "../src/ops.hpp"
#include "../src/sampler.hpp"
#include "../src/json.hpp"
#include <algorithm>
#include <numeric>
#include <optional>
#include <psapi.h>
using namespace qwen4;
#include <cstdio>
#include <random>
// NPU 用の並び (Q4_T) を元の Q4_K から作り、4行ずつの並びと同じ結果になるかを調べる
static bool tile_test(int n) {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    const size_t rb = row_bytes(Q4_K, n);
    std::vector<uint8_t> src(rb * 32), a(pack_stride(Q4_K, n) * 8), b((size_t) n / 32 * TILE_BYTES);
    for (auto & v : src) v = (uint8_t) rng();
    for (int r = 0; r < 32; r++)
        for (int s = 0; s < n / 256; s++) {
            uint8_t * w = &src[rb * r + s * 144];
            const float16_t d = 0.001f + 0.0001f * (r + s), m = 0.002f + 0.0001f * r;
            memcpy(w, &d, 2);
            memcpy(w + 2, &m, 2);
            for (int i = 0; i < 8; i++) {
                uint8_t * t = &b[(size_t) (s * 8 + i) * TILE_BYTES];
                const uint8_t *q = w + 16 + i / 2 * 32, *z = w + 4;
                for (int j = 0; j < 32; j++) t[j / 8 * 128 + r * 4 + j % 4] |= (i & 1 ? q[j] >> 4 : q[j] & 15) << (j & 4 ? 4 : 0);
                const int sc = i < 4 ? z[i] & 63 : (z[i + 4] & 15) | ((z[i - 4] >> 6) << 4), mn = i < 4 ? z[i + 4] & 63 : (z[i + 4] >> 4) | ((z[i] >> 6) << 4);
                const float16_t v[2] = { (float16_t) ((float) d * sc), (float16_t) (-(float) m * mn) };
                memcpy(t + 512 + r * 4, v, 4);
            }
        }
    for (int g = 0; g < 8; g++) pack4(Q4_K, n, &src[rb * 4 * g], &a[pack_stride(Q4_K, n) * g]);
    std::vector<float> x(n);
    for (float & v : x) v = nd(rng);
    Input in;
    in.set(x.data(), n);
    in.prepare(Q4_T);
    float y[32], z[32];
    Mat ma{ Q4_K, n, 32, a.data(), pack_stride(Q4_K, n) }, mb{ Q4_T, n, 32, b.data(), b.size() };
    for (int g = 0; g < 8; g++) mul_group(ma, g, in, y + g * 4);
    mul_group(mb, 0, in, z);
    double e = 0, s = 0;
    for (int i = 0; i < 32; i++) {
        e += (y[i] - z[i]) * (double) (y[i] - z[i]);
        s += y[i] * (double) y[i];
    }
    bool same = mb.groups() == 1;
    for (int r = 0; r < 32; r++) same &= same_q4t_row(b.data(), r, &src[rb * r], n);
    b[n / 32 * TILE_BYTES - 200] ^= 1;
    bool caught = false;
    for (int r = 0; r < 32; r++) caught |= !same_q4t_row(b.data(), r, &src[rb * r], n);
    const double rel = std::sqrt(e / s);
    const bool ok = rel < 2e-3 && same && caught;
    printf("%s NPU layout n %d rel %.1e, layout check %s\n", ok ? "ok  " : "FAIL", n, rel, same && caught ? "works" : "broken");
    return ok;
}
// NPU 用の並び: Q8_T は Q8_0 と、まとめ計算は1本ずつの計算と、ビット単位で一致すること。列を分けた計算も調べる
static bool tile_batch_test(Type type, int n, int T) {
    std::mt19937 rng(n + T);
    std::normal_distribution<float> nd;
    constexpr int M = 64;
    const size_t st = tile_stride(type, n), rb = row_bytes(Q8_0, n);
    std::vector<uint8_t> b(st * 2), src(rb * M);
    std::vector<float> x((size_t) n * T), y((size_t) T * M), z(M), c((size_t) T * 32);
    for (float & v : x) v = nd(rng) * 3;
    bool ok = true;
    if (type == Q4_T)
        for (int k = 0; k < n / 32 * 2; k++) {
            uint8_t * t = &b[k * TILE_BYTES];
            for (int i = 0; i < 512; i++) t[i] = (uint8_t) rng();
            for (int i = 0; i < 64; i++) {
                const float16_t d = nd(rng) * 0.01f;
                memcpy(t + 512 + i * 2, &d, 2);
            }
        }
    else
        for (int r = 0; r < M; r++)
            for (int k = 0; k < n / 32; k++) {
                uint8_t *s = &src[rb * r + k * 34], *t = &b[st * (r / 32) + k * TILE8_BYTES];
                const float16_t d = nd(rng) * 0.01f;
                memcpy(s, &d, 2);
                for (int i = 0; i < 32; i++) s[2 + i] = (uint8_t) ((int) (rng() % 255) - 127);
                memcpy(t + 1024 + r % 32 * 2, s, 2);
                for (int p = 0; p < 8; p++) memcpy(t + p * 128 + r % 32 * 4, s + 2 + p * 4, 4);
            }
    Mat a{ type, n, M, b.data(), st };
    BatchInput in;
    in.size(n, T);
    for (int i = 0; i < T; i++) {
        in.in[i].set(&x[(size_t) i * n], n);
        in.in[i].prepare(type);
    }
    for (int i = 0; i < T; i += 2) in.pair(i, type);
    mul_tile(a, 0, 2, in.view(), y.data(), M);
    for (int i = 0; i < T; i++) {
        for (int g = 0; g < 2; g++) mul_group(a, g, in.in[i], &z[g * 32]);
        ok &= !memcmp(z.data(), &y[(size_t) i * M], M * 4);
    }
    if (type == Q8_T) {
        for (int i = 0; i < T; i++)
            for (int g = 0; g < M / 4; g++) {
                std::vector<uint8_t> p(pack_stride(Q8_0, n));
                pack4(Q8_0, n, &src[rb * g * 4], p.data());
                mul4_q8(p.data(), in.in[i], z.data());
                ok &= !memcmp(z.data(), &y[(size_t) i * M + g * 4], 16);
            }
        const int h = n / 2;
        mul_strip(type, b.data() + tile_stride(type, h), in.view(), h, h, c.data(), 32);
        for (int i = 0; i < T; i++) {
            mul32_q8t(b.data() + tile_stride(type, h), in.in[i].q8.data() + h, in.in[i].d8.data() + h / 32, h, z.data());
            ok &= !memcmp(z.data(), &c[(size_t) i * 32], 128);
        }
        for (int r = 0; r < M; r++) ok &= same_q8t_row(&b[st * (r / 32)], r % 32, &src[rb * r], n);
        b[70] ^= 1;
        bool caught = false;
        for (int r = 0; r < 32; r++) caught |= !same_q8t_row(b.data(), r, &src[rb * r], n);
        ok &= caught;
    }
    if (!ok || T == 40) printf("%s NPU layout batch %s n %d T %d bit-exact\n", ok ? "ok  " : "FAIL", type == Q8_T ? "8bit" : "4bit", n, T);
    return ok;
}
// 256K の長さで作っても、伸ばした分しかコミットが減らず、伸ばしても前の行が残り、新しい行は 0 で始まるか
static bool kv_room_test() {
    auto used = [] {
        PROCESS_MEMORY_COUNTERS_EX p{};
        p.cb = sizeof p;
        K32GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *) &p, sizeof p);
        return (double) p.PrivateUsage / (1 << 20);
    };
    const double a = used();
    constexpr size_t SIZE = (size_t) 2 * KV_SEG * 272;
    KvSegments seg(1 << 18, SIZE, 1);
    KvCache K;
    K.init(8, seg.layer(0), 0);
    const double b = used();
    bool ok = seg.room(1) == KV_SEG;
    const double c = used();
    for (int h = 0; h < 2; h++) memset(K.at(h, 0), 7, K.row * KV_SEG);
    KvSegments moved(std::move(seg));
    ok &= moved.room(KV_SEG + 1) == 2 * KV_SEG && b - a < 1 && c - b > 2 && c - b < 3;
    for (int h = 0; h < 2; h++)
        for (int i = 0; i < 2 * KV_SEG; i++)
            for (size_t j = 0; j < K.row; j++) ok &= K.at(h, i)[j] == (i < KV_SEG ? 7 : 0);
    bool threw = false;
    try {
        KvSegments(1, (size_t) 1 << 50, 1).room(1);
    } catch (const std::bad_alloc &) { threw = true; }
    ok &= threw;
    printf("%s kv room: 256K rows take %.1f MB, 5,120 of them %.1f MB\n", ok ? "ok  " : "FAIL", b - a, c - b);
    return ok;
}
// KV キャッシュの1ヘッド分の計算を、展開した値で素直に計算した結果と比べる
static bool kv_test(int bits, int n) {
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    const size_t half = 2 * KV_SEG * kv_row_bytes(bits);
    KvSegments seg(n + 3, 2 * half, 1);
    seg.room(n + 3);
    KvCache K, V;
    K.init(bits, seg.layer(0), 0);
    V.init(bits, seg.layer(0), half);
    std::vector<float> k((size_t) n * KV_DIM), v(k.size());
    std::vector<int> cells(n);
    double eq = 0, sq = 0;
    for (int i = 0; i < n; i++) {
        cells[i] = i + 3;
        float x[KV_DIM], y[KV_DIM];
        for (float & f : x) f = nd(rng);
        kv_put(bits, x, K.at(1, i + 3));
        kv_get(bits, K.at(1, i + 3), &k[(size_t) i * KV_DIM]);
        for (float & f : y) f = nd(rng) * 0.3f + 0.1f;
        kv_put(bits, y, V.at(1, i + 3));
        kv_get(bits, V.at(1, i + 3), &v[(size_t) i * KV_DIM]);
        for (int j = 0; j < KV_DIM; j++) {
            eq += (y[j] - v[(size_t) i * KV_DIM + j]) * (y[j] - v[(size_t) i * KV_DIM + j]);
            sq += y[j] * y[j];
        }
    }
    float q[KV_DIM], out[KV_DIM];
    for (float & f : q) f = nd(rng) * 1.5f;
    std::vector<float> w;
    attend(K, V, 1, cells.data(), n, q, out, w);
    std::vector<double> e(n);
    double mx = -1e30, sum = 0, d = 0, s = 0;
    for (int i = 0; i < n; i++) {
        e[i] = 0;
        for (int j = 0; j < KV_DIM; j++) e[i] += (double) q[j] * k[(size_t) i * KV_DIM + j] / 16;
        mx = std::max(mx, e[i]);
    }
    for (double & x : e) sum += x = std::exp(x - mx);
    for (int j = 0; j < KV_DIM; j++) {
        double z = 0;
        for (int i = 0; i < n; i++) z += e[i] / sum * v[(size_t) i * KV_DIM + j];
        d += (out[j] - z) * (out[j] - z);
        s += z * z;
    }
    const double calc = std::sqrt(d / s), quant = std::sqrt(eq / sq);
    const bool ok = calc < 1e-3 && quant < (bits == 16 ? 1e-3 : bits == 8 ? 0.01 : 0.12);
    printf("%s kv %2d bit n %4d arithmetic error %.1e, quantization error %.1e\n", ok ? "ok  " : "FAIL", bits, n, calc, quant);
    return ok;
}
// DeltaNet の状態4行を fp16 で n トークン進め、倍精度の計算と比べる。先読みの経路 (作業用に写して計算し、材料だけ残して後で反映) とはビット単位で一致すること
static bool gdn_test(float dm, int n, float beta) {
    constexpr int W = GDN_DIM;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd;
    std::vector<float16_t> r(4 * W), r2(4 * W);
    std::vector<double> d(4 * W);
    double e2 = 0, s2 = 0;
    bool same = true;
    for (int t = 0; t < n;) {
        const int T = std::min(n - t, t / 3 % 4 + 1);
        std::vector<float16_t> k(T * W), q(T * W), pe(T * 4), pd(T);
        std::vector<float> val(T * 4), out(T * 4);
        float x[W];
        for (int i = 0; i < T; i++) {
            for (float & f : x) f = nd(rng);
            gdn_unit(x, &k[i * W]);
            for (float & f : x) f = nd(rng);
            gdn_unit(x, &q[i * W]);
            for (int c = 0; c < 4; c++) val[i * 4 + c] = nd(rng);
            pd[i] = (float16_t) dm;
        }
        for (int i = 0; i < T; i++) {   // 1トークンずつ
            float32x4_t dot = gdn_begin(r.data(), r.data(), 0, nullptr, nullptr, nullptr, &k[i * W]);
            const float16x4_t e = vcvt_f16_f32(gdn_error(&val[i * 4], dot, dm, beta));
            vst1q_f32(&out[i * 4], gdn_step<false>(r.data(), &k[i * W], &q[i * W], nullptr, e, (float16_t) dm, dot));
            for (int c = 0; c < 4; c++) {
                double p = 0, o = 0;
                for (int j = 0; j < W; j++) p += d[c * W + j] * k[i * W + j];
                const double er = (val[i * 4 + c] - (1 + (double) dm) * p) * beta;
                for (int j = 0; j < W; j++) {
                    double & y = d[c * W + j];
                    y += y * dm + er * k[i * W + j];
                    o += y * q[i * W + j];
                }
                if (t + i >= n / 2) {
                    e2 += (out[i * 4 + c] - o) * (out[i * 4 + c] - o);
                    s2 += o * o;
                }
            }
        }
        std::vector<float16_t> w(4 * W);
        float32x4_t dot = gdn_begin(r2.data(), w.data(), 0, nullptr, nullptr, nullptr, k.data());
        for (int i = 0; i < T; i++) {
            const float16x4_t e = vcvt_f16_f32(gdn_error(&val[i * 4], dot, dm, beta));
            vst1_f16(&pe[i * 4], e);
            float y[4];
            vst1q_f32(y,
                i + 1 < T ? gdn_step<true>(w.data(), &k[i * W], &q[i * W], &k[(i + 1) * W], e, (float16_t) dm, dot)
                          : gdn_step<false>(w.data(), &k[i * W], &q[i * W], nullptr, e, (float16_t) dm, dot));
            same &= !memcmp(y, &out[i * 4], 16);
        }
        gdn_apply(r2.data(), T, k.data(), pe.data(), pd.data());
        same &= !memcmp(r.data(), r2.data(), r.size() * 2) && !memcmp(w.data(), r.data(), r.size() * 2);
        t += T;
    }
    // 前の計算の順 (r + r*dm を先に丸める) は 0.024 で不合格になる
    const double err = std::sqrt(e2 / s2);
    const bool ok = same && err < (beta < 0.1f && n > 10000 ? 0.015 : 0.006);
    printf("%s deltanet fp16 state, decay - 1 = %.0e, beta %.2f, %d tokens: error %.1e, %s\n", ok ? "ok  " : "FAIL", dm, beta, n, err,
        same ? "speculative path bit-exact" : "speculative path differs");
    return ok;
}
// 乱数で選んだ回数が、定義どおりに求めた確率と合うか (カイ二乗)。JSON は、正しい文章の往復と、壊れた文章を断ること
static int sampler_test(float temp, int top_k, float top_p) {
    constexpr int N = 1024, R = 50000;
    std::vector<float> x(N);
    std::mt19937 g(7);
    std::normal_distribution<float> d(0, 2);
    for (float & v : x) v = d(g);
    x[5] = x[9] = 7.5f;
    std::vector<int> id(N);
    std::iota(id.begin(), id.end(), 0);
    std::sort(id.begin(), id.end(), [&](int a, int b) { return x[a] != x[b] ? x[a] > x[b] : a < b; });
    std::vector<double> p(N);
    double z = 0;
    const int k = top_k ? top_k : N;
    for (int i = 0; i < k; i++) z += p[id[i]] = std::exp((x[id[i]] - x[id[0]]) / (double) temp);
    double c = 0;
    int m = 0;
    while (m < k) {
        c += p[id[m++]];
        if (c >= (double) top_p * z) break;
    }
    for (int i = m; i < k; i++) p[id[i]] = 0;
    for (double & v : p) v /= c;
    qwen4::Sampler s;
    s.temperature = temp;
    s.top_k = top_k;
    s.top_p = top_p;
    s.seed = 3;
    std::vector<int> n(N);
    int out = 0;
    for (int i = 0; i < R; i++) n[s(x.data(), N)]++;
    double chi = 0, rest_p = 0, rest_n = 0;
    int f = -1;
    for (int i = 0; i < N; i++) {
        if (p[i] == 0) {
            out += n[i];
            continue;
        }
        if (p[i] * R < 10) {
            rest_p += p[i];
            rest_n += n[i];
            continue;
        }
        chi += (n[i] - p[i] * R) * (n[i] - p[i] * R) / (p[i] * R);
        f++;
    }
    if (rest_p * R >= 10) {
        chi += (rest_n - rest_p * R) * (rest_n - rest_p * R) / (rest_p * R);
        f++;
    }
    const bool ok = !out && chi < f + 5 * std::sqrt(2.0 * std::max(f, 1));
    printf("%s sampler T %.1f top_k %d top_p %.2f: %d choices, chi2 %.1f for %d, outside %d\n", ok ? "ok  " : "FAIL", temp, top_k, top_p, m, chi, f, out);
    return !ok;
}
static int json_test() {
    using qwen4::Json;
    int bad = 0;
    const Json j = Json::parse(R"( {"a":[1,-2.5e3,true,null],"b":{"c":"\u3042\ud83d\ude00\n\"\\"},"a2":""} )");
    bad += j.find("a")->a[1].n != -2500 || j.find("b")->find("c")->s != "\xE3\x81\x82\xF0\x9F\x98\x80\n\"\\" || j.find("x");
    const std::string s = "\x01\x7F\t\xE3\x81\x82\"\\";
    bad += Json::parse(Json::quote(s)).s != s;
    bad += Json::quote("\xFF"
                       "a\xE3\x81")
        != "\"\xEF\xBF\xBD"
           "a\xEF\xBF\xBD\xEF\xBF\xBD\"";
    for (const char * t : { "", "{", "[1,]", "{\"a\" 1}", "\"\x01\"", "01x", "tru", "[1] 2", "\"\\u12\"", "nan", "+1", "{a:1}" }) {
        try {
            Json::parse(t);
            printf("FAIL json accepted: %s\n", t);
            bad++;
        } catch (const std::runtime_error &) {}
    }
    printf("%s json\n", bad ? "FAIL" : "ok  ");
    return bad;
}

// 検索キーの採点と上位の選択は、1個ずつの内積と、全体の並べ替えに一致すること。同点 (0 点が並ぶ場合も) は番号の小さいほう
static bool top_test(int n, bool ties) {
    std::mt19937 rng(n);
    std::normal_distribution<float> nd;
    constexpr int B0 = 3;
    std::vector<float> q(IDX_HEADS * IDX_DIM), key((size_t) n * IDX_DIM), s(n), z(n);
    for (float & x : q) x = nd(rng);
    for (float & x : key) x = nd(rng);
    score_blocks(q.data(), key.data(), n, s.data());
    for (int i = 0; i < n; i++)
        for (int h = 0; h < IDX_HEADS; h++) z[i] += std::max(dot_f32(&q[h * IDX_DIM], &key[(size_t) i * IDX_DIM], IDX_DIM), 0.0f);
    bool ok = !memcmp(s.data(), z.data(), n * sizeof(float));
    if (ties)
        for (float & x : s) x = (float) (rng() % 50 < 49 ? 0 : rng() % 7);
    std::vector<int> order(n), want, got;
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a] > s[b]; });
    order.resize(TOP_BLOCKS);
    std::sort(order.begin(), order.end());
    for (int i : order)
        for (int u = 0; u < POOL; u++) want.push_back((B0 + i) * POOL + u);
    top_blocks(s.data(), n, B0, got);
    ok &= got == want;
    printf("%s top blocks of %d%s\n", ok ? "ok  " : "FAIL", n, ties ? " with ties" : "");
    return ok;
}
// 計算中の例外が呼び出し側に届き、その後も使えるか
static bool pool_test() {
    Pool pool(4, 2);
    bool ok = true;
    for (int i = 0; i < 200; i++) {
        std::optional<Pool::Wide> wide;
        if (i & 1) wide.emplace(pool);
        std::atomic<int> sum{ 0 };
        int caught = 0;
        try {
            pool.chunks(100, 1, [&](int a, int) {
                if (a % 30 == i % 30) throw std::runtime_error("x");
                sum += a;
            });
        } catch (const std::runtime_error &) { caught++; }
        sum = 0;
        pool.chunks(100, 1, [&](int a, int) { sum += a; });
        ok = ok && caught == 1 && sum == 4950;
    }
    printf("%s an exception in a worker reaches the caller\n", ok ? "ok  " : "FAIL");
    return ok;
}
int main() {
    std::mt19937 rng(1);
    std::normal_distribution<float> nd;
    int fail = 0;
    for (Type t : { Q4_K, Q8_0, BF16, F32 })
        for (int n : { 256, 512, 1152, 2048, 4352, 4608, 8192 }) {
            if (t != Q8_0 && (n == 1152 || n == 4352 || n == 4608)) continue;   // 画像の計算の幅。Q8_0 だけで、256 の倍数とは限らない
            const size_t rb = row_bytes(t, n);
            std::vector<uint8_t> src(rb * 4), dst(pack_stride(t, n));
            double worst = 0;
            for (int rep = 0; rep < 50; rep++) {
                for (auto & b : src) b = (uint8_t) rng();
                auto put = [&](uint8_t * p) {
                    float16_t h = (float16_t) (std::fabs(nd(rng)) * 0.01f + 1e-3f);
                    memcpy(p, &h, 2);
                };
                for (int r = 0; r < 4; r++) {
                    uint8_t * w = &src[rb * r];
                    if (t == Q4_K)
                        for (int b = 0; b < n / 256; b++) {
                            put(w + b * 144);
                            put(w + b * 144 + 2);
                        }
                    if (t == Q8_0)
                        for (int b = 0; b < n / 32; b++) put(w + b * 34);
                    if (t == F32)
                        for (int i = 0; i < n; i++) ((float *) w)[i] = nd(rng);
                    if (t == BF16)
                        for (int i = 0; i < n; i++) {
                            float f = nd(rng);
                            memcpy(w + i * 2, (uint8_t *) &f + 2, 2);
                        }
                }
                std::vector<float> x(n);
                for (float & v : x) v = nd(rng);
                pack4(t, n, src.data(), dst.data());
                Input in;
                in.set(x.data(), n);
                in.prepare(t);
                Mat a{ t, n, 4, dst.data(), dst.size() };
                float y[4];
                mul4(a, 0, in, y);
                double scale = 0;
                float ref[4];
                for (int r = 0; r < 4; r++) {
                    ref[r] = dot_row(t, &src[rb * r], in);
                    scale = std::max(scale, (double) std::fabs(ref[r]));
                }
                for (int r = 0; r < 4; r++) worst = std::max(worst, std::fabs(y[r] - ref[r]) / scale);
            }
            const bool ok = worst < 2e-5;
            fail += !ok;
            printf("%s type %2d n %4d  max rel diff %.1e\n", ok ? "ok  " : "FAIL", (int) t, n, worst);
        }
    // まとめ計算は mul4 とビット単位で一致すること
    for (Type t : { Q4_K, Q8_0, BF16 })
        for (int n : { 256, 1152, 2048, 4352, 4608, 8192 })
            for (int T : { 1, 2, 7, 40 }) {
                if (t != Q8_0 && (n == 1152 || n == 4352 || n == 4608)) continue;
                const int m = 12;
                std::vector<uint8_t> src(row_bytes(t, n) * m), dst(pack_stride(t, n) * m / 4);
                for (auto & b : src) b = (uint8_t) (rng() % 120);   // f16 が異常値にならない範囲
                for (int g = 0; g < m / 4; g++) pack4(t, n, &src[row_bytes(t, n) * 4 * g], &dst[pack_stride(t, n) * g]);
                Mat a{ t, n, m, dst.data(), pack_stride(t, n) };
                std::vector<float> x((size_t) n * T), y((size_t) T * m), z(m);
                for (float & v : x) v = nd(rng) * 3;
                BatchInput in;
                in.size(n, T);
                for (int i = 0; i < T; i++) {
                    in.in[i].set(&x[(size_t) i * n], n);
                    in.in[i].prepare(t);
                }
                for (int i = 0; i < T; i += 2) in.pair(i, t);
                mul_tile(a, 0, m / 4, in.view(), y.data(), m);
                bool ok = true;
                for (int i = 0; i < T; i++) {
                    for (int g = 0; g < m / 4; g++) mul4(a, g, in.in[i], &z[g * 4]);
                    ok &= !memcmp(z.data(), &y[(size_t) i * m], m * 4);
                }
                fail += !ok;
                if (!ok || T == 40) printf("%s batch type %2d n %4d T %d bit-exact\n", ok ? "ok  " : "FAIL", (int) t, n, T);
            }
    double e1 = 0, e2 = 0;
    for (float x = -86; x < 86; x += 0.0137f) {
        float y = vgetq_lane_f32(vexp(vdupq_n_f32(x)), 0), s = vgetq_lane_f32(vsigmoid(vdupq_n_f32(x)), 0);
        e1 = std::max(e1, std::fabs(y / std::exp((double) x) - 1));
        e2 = std::max(e2, std::fabs(s - 1 / (1 + std::exp(-(double) x))));
    }
    for (int n : { 512, 2048 }) fail += !tile_test(n);
    for (Type t : { Q4_T, Q8_T })
        for (int n : { 256, 512, 2048, 8192 })
            for (int T : { 1, 2, 3, 7, 40 }) fail += !tile_batch_test(t, n, T);
    for (int bits : { 16, 8, 4 })
        for (int n : { 1, 67, 2048 }) fail += !kv_test(bits, n);
    fail += !kv_room_test();
    for (float dm : { -1e-1f, -1e-2f, -1e-3f, -1e-4f, -1e-5f })
        for (int n : { 2000, 20000 })
            for (float beta : { 0.5f, 0.01f }) fail += !gdn_test(dm, n, beta);
    for (int n : { TOP_BLOCKS + 1, 8191, 8192, 62501 })
        for (bool ties : { false, true }) fail += !top_test(n, ties);
    const bool ok = e1 < 1e-6 && e2 < 1e-6;
    fail += !ok;
    printf("%s exp rel %.1e  sigmoid abs %.1e\n", ok ? "ok  " : "FAIL", e1, e2);
    for (float temp : { 1.0f, 0.5f, 1.7f })
        for (auto [k, p] : { std::pair{ 20, 0.95f }, std::pair{ 0, 0.9f }, std::pair{ 0, 1.0f }, std::pair{ 50, 1.0f }, std::pair{ 0, 0.3f } })
            fail += sampler_test(temp, k, p);
    fail += json_test();
    fail += !pool_test();
    return fail != 0;
}
