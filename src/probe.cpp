// 調査用の機能。<tokens.txt> か -p などと一緒に、次のどれか1つを付ける
//   --check 1            : step と prefill、先読みの検証と巻き戻しが、ビット単位で同じか。計算を変えたら必ず行う
//   --npu-check 位置     : NPU と CPU の間で状態を往復させ、途中から NPU に戻す計算を確かめる。画像があれば、画像の後の文章の位置を確かめる
//   --npu-repeat 回数    : NPU の結果が毎回同じか (NPU_REPEAT_DIR を指定すると、違った回の出力を残す)
//   --both 生成数        : NPU が別の会話を読んでいる間に CPU で生成し、速さと、出力が単独のときと同じかを見る
//   --deep 65536,131072  : 長い会話の速度とメモリ
//   --bench 512,2048     : 先頭から指定の長さだけ読む速度と電力。他のプログラムの負荷も出す
//   --multi 2,1[@4]      : 複数の会話 (a.tok,b.tok,...) をまとめて生成する速さ。値は先読み数で、@4 なら4本だけ
//   --mtp-bench 0,1,2    : 各文章 (a.tok,b.tok,...) で先読み数を変えて生成し、速度・受理率・出力が先頭の設定と同じかを出す。生成した番号は <文章>.out に書く
//   --mtp-dump 出力      : 先読み層の入力と出力を書き出す (tools/ref/mtp_ref.cpp で llama.cpp と比べる)。--mtp も付けること
//   --kv-compare 位置    : 位置から先の実際の文章を 16/8/4bit の KV で読み、16bit との差と予測の正確さを出す
#include "cli.hpp"
#include "memory.hpp"
#include "meter.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <thread>

namespace qwen4 {
static std::vector<int> int_list(const std::string & s, const char * option) {
    std::vector<int> v;
    for (const char * p = s.c_str(); *p; p += *p == ',') {
        char * e;
        v.push_back((int) strtol(p, &e, 10));
        if (e == p) throw std::runtime_error(std::string("bad ") + option);
        p = e;
    }
    return v;
}
static double free_gb() { return (double) free_memory().physical / 1073741824.0; }
static int best(const std::vector<double> & v) { return (int) (std::max_element(v.begin(), v.end()) - v.begin()); }
static std::vector<double> log_softmax(const float * x) {
    const double top = *std::max_element(x, x + N_VOCAB);
    std::vector<double> o(N_VOCAB);
    double z = 0;
    for (int i = 0; i < N_VOCAB; i++) z += std::exp(x[i] - top);
    for (int i = 0; i < N_VOCAB; i++) o[i] = x[i] - top - std::log(z);
    return o;
}
static double kl(const std::vector<double> & p, const std::vector<double> & q) {
    double k = 0;
    for (int i = 0; i < N_VOCAB; i++) k += std::exp(p[i]) * (p[i] - q[i]);
    return k;
}
static size_t differing(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    size_t n = std::max(a.size(), b.size()) - std::min(a.size(), b.size());
    for (size_t i = 0; i < std::min(a.size(), b.size()); i++) n += a[i] != b[i];
    return n;
}
static int accepted(const Model::SpecStats & s) { return std::accumulate(s.hit, s.hit + SPEC_MAX, 0); }

// ---- 正しさ ----
static int check(Session & s) {
    Model & m = s.m;
    const std::vector<int> & tok = s.tok;
    const int n = (int) tok.size();
    int bad = 0, compared = 0;
    // 区切り方を変えながら prefill し、区切りごとの logits と最後の状態を比べる
    State a = s.state(1), b = s.state(1);
    const int sizes[] = { s.o.batch, 1, 7, s.o.batch, 2, 33 };
    for (int at = 0, k = 0; at < n; k++) {
        const int c = std::min(n - at, sizes[k % 6]);
        const float * x = nullptr;
        for (int i = 0; i < c; i++) x = m.step(a, tok[at + i], i + 1 == c);
        const std::vector<float> want(x, x + N_VOCAB);
        x = m.prefill(b, &tok[at], c, s.o.batch);
        at += c;
        compared++;
        if (!memcmp(want.data(), x, N_VOCAB * 4)) continue;
        float d = 0;
        for (int i = 0; i < N_VOCAB; i++) d = std::max(d, std::fabs(want[i] - x[i]));
        if (bad++ < 5) printf("differs at token %d (batch %d): max |diff| %g\n", at - 1, c, d);
    }
    // 先読みの検証: 途中から誤ったトークンを混ぜて verify し、正しい先頭だけ受理して戻す。logits と最後の状態が step と一致するか
    const int tail = std::min(n - 1, 100);
    State c = s.state(1 + SPEC_MAX), e = s.state(1 + SPEC_MAX);
    m.prefill(c, tok.data(), n - tail, s.o.batch, false);
    m.prefill(e, tok.data(), n - tail, s.o.batch, false);
    int rounds = 0, back = 0;
    for (int at = n - tail; at < n; rounds++) {
        const int T = rounds % SPEC_MAX + 1, good = std::min({ n - at, T, rounds * 5 % T + 1 });
        int32_t t[SPEC_MAX];
        for (int i = 0; i < T; i++) t[i] = i < good ? tok[at + i] : (tok[(at + i) % n] + 1000 + rounds) % 200000;
        back += T - good;
        if (rounds % 9 == 8) {   // 反映待ちが残ったまま prefill へ移る場合
            m.prefill(c, t, good, s.o.batch, false);
            for (int i = 0; i < good; i++) m.step(e, t[i], false);
            at += good;
            continue;
        }
        const float * v = m.verify(c, t, T);
        const std::vector<float> got(v, v + (size_t) T * N_VOCAB);
        m.accept(c, good);
        for (int i = 0; i < good; i++, compared++)
            if (memcmp(m.step(e, t[i]), &got[(size_t) i * N_VOCAB], N_VOCAB * 4) && bad++ < 5) printf("verify differs at token %d (size %d)\n", at + i, T);
        at += good;
    }
    m.commit(c);
    auto same = [](const KvCache & x, const KvCache & y, int rows) {
        return !memcmp(x.at(0, 0), y.at(0, 0), x.row * rows) && !memcmp(x.at(1, 0), y.at(1, 0), x.row * rows);
    };
    for (int il = 0; il < N_LAYER; il++)
        if (c.s[il] != e.s[il] || (is_attn(il) && (!same(c.k[il], e.k[il], n) || !same(c.v[il], e.v[il], n)))) {
            bad++;
            printf("state after rollback differs in layer %d\n", il);
        }
    printf("speculative: %d rounds, %d wrong drafts rolled back\n", rounds, back);
    for (int il = 0; il < N_LAYER; il++)
        if (a.s[il] != b.s[il] || a.conv[il] != b.conv[il]
            || (is_attn(il)
                && (!same(a.k[il], b.k[il], a.have) || !same(a.v[il], b.v[il], a.have)
                    || memcmp(a.ip[il].data(), b.ip[il].data(), (size_t) (a.have / POOL + 1) * IDX_DIM * 4)))) {
            bad++;
            printf("state differs in layer %d\n", il);
        }
    bad += a.ple != b.ple || a.have != b.have;
    printf("%s: %d logits compared, %d tokens\n", bad ? "MISMATCH" : "bit-exact", compared, n);
    return bad != 0;
}

// 画像の後の文章を NPU で読んだ KV を、CPU だけの KV と比べる。V は位置によらないので、K と検索キーのずれが V と同じ程度なら、位置は正しい
static int npu_check_images(Session & s) {
    Model & m = s.m;
    const int n = (int) s.tok.size(), at = s.images.back().end();
    auto state = [&] {
        State x(n + 1, 16);
        x.images = s.images;
        return x;
    };
    State a = state(), b = state(), c = state();
    m.prefill(a, s.tok.data(), n, 128, false);
    m.prefill(b, s.tok.data(), at, 128, false);
    s.read_npu(b, &s.tok[at], n - at);
    for (int il : { 3, 7, 11, 39 }) {
        double e[3] = {}, t[3] = {};   // K、V、検索キー
        auto add = [&](int k, const float * x, const float * y, int w) {
            for (int i = 0; i < w; i++) {
                e[k] += (x[i] - y[i]) * (x[i] - y[i]);
                t[k] += x[i] * x[i];
            }
        };
        for (int i = at; i < n; i++)
            for (int h = 0; h < KV_HEADS; h++) {
                float x[HEAD_DIM], y[HEAD_DIM];
                kv_get(16, a.k[il].at(h, i), x);
                kv_get(16, b.k[il].at(h, i), y);
                add(0, x, y, HEAD_DIM);
                kv_get(16, a.v[il].at(h, i), x);
                kv_get(16, b.v[il].at(h, i), y);
                add(1, x, y, HEAD_DIM);
            }
        for (int p = (at + POOL - 1) / POOL; p < n / POOL; p++) add(2, &a.ip[il][(size_t) p * IDX_DIM], &b.ip[il][(size_t) p * IDX_DIM], IDX_DIM);
        printf("layer %d, %d rows after the picture: K %.4f, V %.4f, pooled key %.4f relative error\n", il, n - at, std::sqrt(e[0] / t[0]),
            std::sqrt(e[1] / t[1]), std::sqrt(e[2] / t[2]));
    }
    // 全体を書き出させ、画像の行も含めて位置と番号が残っているかを見る (違えば import_llama が例外にする)
    m.prefill(c, s.tok.data(), at, 128, false);
    std::vector<int32_t> pos(n);
    for (int i = 0; i < n; i++) pos[i] = c.place(i).t;
    const auto full = s.npu->prefill(s.tok.data(), n, nullptr, at, [&](int x, int y) { return m.export_llama(c, x, y); }, {}, pos.data());
    m.import_llama(c, full.data(), full.size(), s.tok.data(), n);
    printf("full copy from the NPU: positions of all %d rows match\n", c.pos);
    return 0;
}
static int npu_check(Session & s) {
    if (!s.images.empty()) return npu_check_images(s);
    Model & m = s.m;
    const std::vector<int> & tok = s.tok;
    constexpr int TAIL = 64;
    const int n = (int) tok.size() - TAIL - 1, room = n + TAIL + 6;
    auto blob = s.npu->prefill(tok.data(), n);
    State a(room, 16);
    m.import_llama(a, blob.data(), blob.size(), tok.data(), n);
    blob = m.export_llama(a);   // DeltaNet の状態は読み込み時に fp16 へ丸めるので、丸めた後の往復で比べる
    m.import_llama(a, blob.data(), blob.size(), tok.data(), n);
    const auto back = m.export_llama(a);
    printf("size %zu / %zu\n", blob.size(), back.size());
    const size_t first =
        (size_t) (std::mismatch(blob.begin(), blob.begin() + (ptrdiff_t) std::min(blob.size(), back.size()), back.begin()).first - blob.begin());
    if (blob == back) printf("round trip: every byte is the same\n");
    else printf("bytes that differ %zu, first at %zu (search keys start near %zu)\n", differing(blob, back), first, blob.size() - (size_t) n * (10 * 512 + 24));
    bool fine = blob == back;
    for (int bits : { 16, 8 }) {   // 直接読む方式と、全体のコピー。NPU で2回読むので、まれな揺らぎでも違いが出る
        State x(room, bits), y(room, bits);
        const auto t = Clock::now();
        m.read_npu(x, *s.npu, tok.data(), n);
        const double took = seconds(t);
        const auto full = s.npu->prefill(tok.data(), n);
        m.import_llama(y, full.data(), full.size(), tok.data(), n);
        size_t bad = differing(m.export_llama(x), m.export_llama(y));
        for (int il = 3; il < N_LAYER; il += 4) bad += x.ik[il] != y.ik[il] || memcmp(x.ip[il].data(), y.ip[il].data(), (size_t) (n / POOL) * IDX_DIM * 4);
        fine = fine && !bad;
        printf("read directly in %.2f s, %d bit: %zu bytes differ from the full copy\n", took, bits, bad);
        fflush(stdout);
    }
    struct Way {
        const char * name;
        State st;
        double kl = 0;
        int top = 0;
    };
    Way ways[] = { { "NPU, 8bit KV", State(room, 8) }, { "NPU resumed, 16bit KV", State(room, 16) }, { "NPU resumed, 8bit KV", State(room, 8) },
        { "CPU only, 16bit KV", State(room, 16) } };
    auto resume = [&](State & st, int mid) {
        m.read_npu(st, *s.npu, tok.data(), mid);
        const auto t = Clock::now();
        m.read_npu(st, *s.npu, tok.data() + mid, n - mid);
        printf("resumed at %d: %d tokens on the NPU %.2f s\n", mid, n - mid, seconds(t));
        fflush(stdout);
    };
    m.import_llama(ways[0].st, blob.data(), blob.size(), tok.data(), n);
    resume(ways[1].st, s.o.npu_check);
    resume(ways[2].st, s.o.npu_check + 1);
    m.prefill(ways[3].st, tok.data(), n, 128, false);
    for (int i = 0; i < TAIL; i++) {
        const auto p = log_softmax(m.step(a, tok[n + i]));
        for (Way & w : ways) {
            const auto q = log_softmax(m.step(w.st, tok[n + i]));
            w.kl += kl(p, q);
            w.top += best(p) == best(q);
        }
    }
    for (const Way & w : ways) printf("%-24s KLD against one NPU pass %.4f, top1 %d/%d\n", w.name, w.kl / TAIL, w.top, TAIL);
    return !fine;
}

static unsigned hash(const void * p, size_t bytes) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i + 8 <= bytes; i += 8) {
        uint64_t v;
        memcpy(&v, (const char *) p + i, 8);
        h = (h ^ v) * 1099511628211ull;
        h ^= h >> 29;
    }
    return (unsigned) (h ^ h >> 32);
}
static int npu_repeat(Session & s) {
    Model & m = s.m;
    const std::vector<int> & tok = s.tok;
    const int n = (int) tok.size() - 1;
    std::vector<uint8_t> state, state0;
    std::vector<float> hidden, hidden0;
    const char * dir = getenv("NPU_REPEAT_DIR");   // 指定したときは NPU だけを繰り返し、違った回の出力を残す
    auto save = [&](int i) {
        const std::string p = std::string(dir) + "/" + std::to_string(i);
        for (const auto & [name, data, size] :
            { std::tuple{ p + ".state", (const void *) state.data(), state.size() }, { p + ".hidden", (const void *) hidden.data(), hidden.size() * 4 } }) {
            FILE * f = fopen(name.c_str(), "wb");
            if (!f) throw std::runtime_error("cannot write " + name);
            fwrite(data, 1, size, f);
            fclose(f);
        }
    };
    for (int i = 0; i < s.o.npu_repeat; i++) {
        state = s.npu->prefill(tok.data(), n, &hidden);
        if (!i) {
            state0 = state;
            hidden0 = hidden;
        }
        size_t d = 0, first = 0;
        for (size_t j = 0; j < hidden.size(); j++)
            if (memcmp(&hidden[j], &hidden0[j], 4) && !d++) first = j;
        printf("NPU %d: state %08x hidden %08x, %zu hidden values differ (first token %zu)\n", i, hash(state.data(), state.size()),
            hash(hidden.data(), hidden.size() * 4), d, first / HCD);
        fflush(stdout);
        if (dir && (!i || d || state != state0)) save(i);
    }
    for (int i = 0; i < (dir ? 0 : s.o.npu_repeat); i++) {   // 同じ NPU の出力を使って、CPU の生成だけを繰り返す
        State st(n + s.o.n_gen + 16, s.o.kv);
        m.import_llama(st, state0.data(), state0.size(), tok.data(), n);
        m.warm_mtp(st, hidden0.data(), (int) (hidden0.size() / HCD));
        const float * v = m.prefill(st, &tok[n], 1, s.o.batch);
        const KvCache & k = st.k[MTP_LAYER];
        const unsigned logits = hash(v, N_VOCAB * 4), cache = hash(k.at(0, 0), (size_t) (k.at(0, n) - k.at(0, 0)));
        Model::SpecStats ss;
        std::vector<int> out;
        m.generate(
            st, v, s.o.n_gen, s.o.draft,
            [&](int x) {
                out.push_back(x);
                return true;
            },
            ss);
        printf("CPU %d: logits %08x mtp cache %08x output %08x accepted %d/%d\n", i, logits, cache, hash(out.data(), out.size() * 4), accepted(ss), ss.drafted);
        fflush(stdout);
    }
    return 0;
}

// ---- 速度と電力 ----
static int both(Session & s) {
    Model & m = s.m;
    const int n = std::min((int) s.tok.size() - 1, 2048), count = s.o.both;
    Meter mt;
    mt.idle("idle", 4000);
    auto generate = [&](std::vector<int> & out) {
        constexpr int HEAD = 256;
        State st(HEAD + count + 16, s.o.kv);
        const float * v = m.prefill(st, s.tok.data() + 512, HEAD, 128);
        const auto t = Clock::now();
        for (int i = 0; i < count; i++) {
            out.push_back((int) (std::max_element(v, v + N_VOCAB) - v));
            v = m.step(st, out.back());
        }
        return count / seconds(t);
    };
    auto read = [&](State & st) {
        const auto t = Clock::now();
        m.read_npu(st, *s.npu, s.tok.data(), n);
        return n / seconds(t);
    };
    std::vector<int> out1, out2;
    State a(n + 1, s.o.kv), b(n + 1, s.o.kv);
    mt.start();
    const double g1 = generate(out1);
    mt.stop("generate alone", count);
    mt.start();
    const double r1 = read(a);
    mt.stop("read alone", n);
    double r2 = 0;
    mt.start();
    std::thread reader([&] { r2 = read(b); });
    const double g2 = generate(out2);
    reader.join();
    mt.stop("both", n + count);
    printf("alone: generates %.1f, reads %.1f tok/s | together: %.1f, %.1f tok/s | same output %d, state bytes that differ %zu\n", g1, r1, g2, r2, out1 == out2,
        differing(m.export_llama(a), m.export_llama(b)));
    return out1 != out2;   // NPU の結果はまれに変わるので、読んだ側の違いは表示だけにする
}
// 先頭 2,048 トークン分の KV を複製して長さだけを作るので、出力の中身に意味はない。
// 同じ行が並ぶと NPU の計算が約2割速く出るので、行の順と検索キーをばらばらにする
static void shuffle_rows(State & st, int n) {
    std::minstd_rand r(1);
    for (int il = 0; il <= MTP_LAYER; il++) {
        if (!is_attn(il)) continue;
        for (size_t i = 0; i < (size_t) (n / POOL) * IDX_DIM; i++) st.ip[il][i] *= 0.5f + (float) r() / (float) r.max();
        for (int h = 0; h < KV_HEADS; h++)
            for (int a = n - 1; a > 0; a--) {
                const int c = (int) (r() % (uint32_t) (a + 1));
                for (auto * kv : { &st.k[il], &st.v[il] }) std::swap_ranges(kv->at(h, a), kv->at(h, a) + kv->row, kv->at(h, c));
            }
    }
}
static int deep(Session & s) {
    Model & m = s.m;
    constexpr int B = 2048, ADD = 2048;
    if ((int) s.tok.size() < B + 1) throw std::runtime_error("--deep needs more than 2048 tokens");
    State b(B + 1, s.o.kv);
    m.prefill(b, s.tok.data(), B, 128, false);
    m.commit(b);
    Meter mt;
    for (int n : int_list(s.o.deep, "--deep")) {
        n = n / B * B;
        if (n < B) throw std::runtime_error("bad --deep");
        const double before = free_gb();
        State st(n + 2 * ADD + 64, s.o.kv);
        st.room(n);
        for (int il = 0; il < N_LAYER; il++) {
            st.s[il] = b.s[il];
            st.conv[il] = b.conv[il];
        }
        for (int il = 0; il <= MTP_LAYER; il++) {
            if (!is_attn(il)) continue;
            for (int a = 0; a < n; a += B) {
                for (int h = 0; h < KV_HEADS; h++) {
                    memcpy(st.k[il].at(h, a), b.k[il].at(h, 0), b.k[il].row * B);
                    memcpy(st.v[il].at(h, a), b.v[il].at(h, 0), b.v[il].row * B);
                }
                memcpy(&st.ip[il][(size_t) (a / POOL) * IDX_DIM], &b.ip[il][0], (size_t) (B / POOL) * IDX_DIM * 4);
            }
            st.ik[il] = b.ik[il];
        }
        st.ple = b.ple;
        for (int a = 0; a < n; a += B) st.tokens.insert(st.tokens.end(), s.tok.begin(), s.tok.begin() + B);
        st.pos = st.mtp_pos = n;
        st.h = b.h;
        st.h_ok = b.h_ok;
        shuffle_rows(st, n);
        const double after = free_gb();
        printf("depth %d: CPU state %.2f GB\n", n, before - after);
        if (s.npu) {
            const Npu & npu = *s.npu;
            double low = 1e9;
            std::atomic<bool> stop{ false };
            std::thread watch([&] {
                while (!stop) {
                    low = std::min(low, free_gb());
                    Sleep(20);
                }
            });
            std::string error;
            const auto t = Clock::now();
            try {
                m.read_npu(st, *s.npu, s.tok.data(), ADD);
            } catch (const std::exception & e) { error = e.what(); }
            const double all = seconds(t), work = all - npu.feed_s - npu.take_s - npu.open_s;
            stop = true;
            watch.join();
            printf("  NPU: %d tokens in %.2f s = to NPU %.2f + from NPU %.3f + setup %.2f + compute %.2f (%.1f tok/s), work memory %.2f GB %s\n", ADD, all,
                npu.feed_s, npu.take_s, npu.open_s, work, ADD / work, after - low, error.c_str());
            printf("  each 512:");
            for (double x : npu.step_s) printf(" %.2f", x);
            printf(" s\n");
            fflush(stdout);
        }
        auto t = Clock::now();
        m.prefill(st, s.tok.data(), 512, 128);
        printf("  CPU: reads %.1f tok/s, ", 512 / seconds(t));
        t = Clock::now();
        for (int i = 0; i < 32; i++) m.step(st, s.tok[512 + i]);
        const double g = seconds(t);
        printf("generates %.1f tok/s (%.1f ms)\n", 32 / g, g / 32 * 1000);
        constexpr int ROUNDS = 40;
        double verify = 0, draft = 0;
        const double limit = mt.cool(3000, 20000);
        mt.start();
        unsigned out = 0;
        m.prof.reset();
        m.prof.start();
        for (int i = 0; i < ROUNDS; i++) {   // 先読み2個の1回分に近い: 3個を検証して1個だけ受理し、先読み層に1個入れる
            const int32_t * x = &s.tok[1024 + i];
            t = Clock::now();
            m.verify(st, x, 3);
            m.accept(st, 1);
            verify += seconds(t);
            out = out * 31 + hash(m.hidden(), (size_t) 3 * HCD * 4);
            if (!st.h_ok || !s.o.draft) continue;
            if (!i) st.mtp_pos = st.pos - 1;
            t = Clock::now();
            m.mtp(st, x, m.hidden(), 1, 0);
            draft += seconds(t);
        }
        printf("  CPU: verifies 3 tokens in %.1f ms, drafts one in %.1f ms (output %08x)\n", verify / ROUNDS * 1e3, draft / ROUNDS * 1e3, out);
        mt.stop("deep", 3 * ROUNDS);
        fprintf(stderr, "LIMIT before %.0f after %.0f\n", limit, mt.limit());
        if (m.prof.on) m.prof.print(ROUNDS);
        fflush(stdout);
    }
    return 0;
}
static int bench(Session & s) {
    Meter mt;
    mt.idle("idle", 8000);
    for (const int n : int_list(s.o.bench, "--bench")) {
        if (n < 1 || n > (int) s.tok.size()) throw std::runtime_error("bad --bench");
        {
            State st(n + 1, s.o.kv);
            mt.start();
            s.m.prefill(st, s.tok.data(), n, s.o.batch);
            mt.stop("OWN", n);
        }
        if (s.npu) {
            State st(n + 1, s.o.kv);
            mt.start();
            s.m.read_npu(st, *s.npu, s.tok.data(), n);
            mt.stop("NPU", n);
        }
    }
    return 0;
}
static int multi(Session & s) {
    Model & m = s.m;
    const std::string & arg = s.o.multi;
    const size_t mark = arg.find('@'), only = mark == arg.npos ? 0 : (size_t) atoi(&arg[mark + 1]);
    Meter mt;
    std::vector<std::vector<int>> in, solo;   // solo: 1本ずつ、先読みなしで生成した出力
    for (const auto & f : s.o.files) in.push_back(read_tokens(f));
    if (only > in.size()) throw std::runtime_error("--multi needs more prompts");
    solo.resize(in.size());
    auto state = [&](size_t i) { return std::make_unique<State>((int) in[i].size() + s.o.n_gen + 1 + SPEC_MAX, s.o.kv); };
    auto read = [&](State & st, size_t i) { return m.prefill(st, in[i].data(), (int) in[i].size(), 128); };
    int bad = 0;
    auto measure = [&](int draft, size_t n, bool late) {   // late: 会話を途中から1本ずつ足す
        std::vector<std::unique_ptr<State>> st;
        std::vector<std::vector<int>> out(n);
        std::vector<Model::Gen> g;
        std::vector<Model::Gen *> now;
        std::vector<std::vector<float>> logits;
        for (size_t i = 0; i < n; i++) {
            st.push_back(state(i));
            const float * v = read(*st[i], i);
            logits.emplace_back(v, v + N_VOCAB);
        }
        for (size_t i = 0; i < n; i++)
            g.push_back(m.start(*st[i], logits[i].data(), s.o.n_gen, draft, [&out, i](int x) {
                out[i].push_back(x);
                return true;
            }));
        if (!late) mt.cool(3000, 25000);
        m.prof.reset();
        mt.start();
        const auto t = Clock::now();
        int rounds = 0;
        for (;; rounds++) {
            now.clear();
            bool more = false;
            for (size_t i = 0; i < n; i++)
                if (!g[i].done) {
                    more = true;
                    if (!late || rounds >= (int) i * 5) now.push_back(&g[i]);
                }
            if (!more) break;
            if (!now.empty()) m.round(now.data(), (int) now.size());
        }
        const double took = seconds(t);
        size_t total = 0;
        for (const auto & o : out) total += o.size();
        if (!late) {
            mt.stop("multi", (int) total);
            if (m.prof.on) m.prof.print((int) total);
        }
        bool same = true;
        for (size_t i = 0; i < n; i++) {
            if (solo[i].empty()) {
                const auto one = state(i);
                Model::SpecStats ss;
                m.generate(
                    *one, read(*one, i), s.o.n_gen, 0,
                    [&](int x) {
                        solo[i].push_back(x);
                        return true;
                    },
                    ss);
            }
            same &= out[i] == solo[i];
        }
        bad += !same;
        printf("draft %d, %zu conversations%s: total %.1f tok/s, each %.1f, %.1f ms per round, %s\n", draft, n, late ? " joining late" : "", total / took,
            total / took / n, took * 1e3 / rounds, same ? "same output" : "DIFFERENT OUTPUT");
        fflush(stdout);
    };
    for (const int draft : int_list(arg.substr(0, mark), "--multi")) {
        if (only) {
            measure(draft, only, false);
            continue;
        }
        for (size_t n = 1; n <= in.size(); n++) measure(draft, n, false);
        if (in.size() > 1) measure(draft, in.size(), true);
    }
    return bad != 0;
}
static int mtp_bench(Session & s) {
    Model & m = s.m;
    Meter mt;
    for (const std::string & file : s.o.files) {
        const std::vector<int> in = read_tokens(file);
        if (in.empty()) throw std::runtime_error("empty prompt");
        std::vector<int> first;
        for (const int draft : int_list(s.o.mtp_bench, "--mtp-bench")) {
            State st((int) in.size() + s.o.n_gen + 1 + SPEC_MAX, s.o.kv);
            const float * v = m.prefill(st, in.data(), (int) in.size(), 128);
            std::vector<int> out;
            Model::SpecStats ss;
            m.prof.reset();
            const double before = mt.cool(4000, 25000);
            mt.start();
            const auto t = Clock::now();
            m.generate(
                st, v, s.o.n_gen, draft,
                [&](int x) {
                    out.push_back(x);
                    return !is_end(x);
                },
                ss);
            const double took = seconds(t);
            const int n = (int) out.size();
            if (first.empty()) {
                first = out;
                FILE * f = fopen((file + ".out").c_str(), "w");
                if (!f) throw std::runtime_error("cannot write output");
                for (int x : out) fprintf(f, "%d\n", x);
                fclose(f);
            }
            printf("%s draft %d: %.2f tok/s, %d tokens, %s, accepted %.2f per round, hit", file.c_str(), draft, n / took, n,
                out == first ? "same output" : "DIFFERENT OUTPUT", ss.rounds ? (double) accepted(ss) / ss.rounds : 0);
            for (int i = 0; i < draft; i++) printf(" %.0f%%", 100.0 * ss.hit[i] / std::max(1, i ? ss.hit[i - 1] : ss.rounds));
            printf(" [%d/%d]\n", accepted(ss), ss.drafted);
            fflush(stdout);
            mt.stop(("d" + std::to_string(draft)).c_str(), n);
            fprintf(stderr, "LIMIT before %.0f after %.0f\n", before, mt.limit());
            if (m.prof.on) m.prof.print(n);
        }
    }
    return 0;
}

// ---- llama.cpp や、精度の違う KV との比較 ----
// 形式: i32 n, i32 logits を持つ末尾のトークン数, トークン [n], 位置 [n][3] (時間、縦、横), 埋め込み [n][2048], 入力の残差 [n][8192], 出力の残差 [n][8192], logits
static int mtp_dump(Session & s) {
    Model & m = s.m;
    const std::vector<int> & tok = s.tok;
    const int n = (int) tok.size(), tail = std::min(n, 128);
    std::vector<float> in((size_t) n * HCD, 0.0f), emb((size_t) n * D), res((size_t) n * HCD), logits((size_t) tail * N_VOCAB);
    std::vector<int32_t> place;
    State a = s.state(1 + SPEC_MAX), b = s.state(1);
    for (int at = 0; at < n; at += SPEC_MAX) {
        const int T = std::min(SPEC_MAX, n - at);
        m.verify(a, &tok[at], T);
        for (int t = 0; t < T; t++)
            if (at + t + 1 < n) memcpy(&in[(size_t) (at + t + 1) * HCD], m.hidden() + (size_t) t * HCD, HCD * 4);
        m.accept(a, T);
    }
    for (int p = 0; p < n; p++) {
        m.embed(a, p, tok[p], &emb[(size_t) p * D]);
        const Pos w = a.place(p);
        place.insert(place.end(), { w.t, w.h, w.w });
        const float * v = m.mtp(a, &tok[p], &in[(size_t) p * HCD], 1, p >= n - tail);
        memcpy(&res[(size_t) p * HCD], m.draft_hidden(), HCD * 4);
        if (v) memcpy(&logits[(size_t) (p - n + tail) * N_VOCAB], v, N_VOCAB * 4);
    }
    int bad = 0;   // まとめて計算しても同じか
    for (int at = 0, k = 0; at < n; k++) {
        const int T = std::min(n - at, k % SPEC_MAX + 1), c = std::min(T, std::max(0, at + T - (n - tail)));
        const float * v = m.mtp(b, &tok[at], &in[(size_t) at * HCD], T, c);
        at += T;
        bad += memcmp(m.draft_hidden(), &res[(size_t) (at - 1) * HCD], HCD * 4) != 0;
        for (int i = 0; i < c; i++) bad += memcmp(v + (size_t) i * N_VOCAB, &logits[(size_t) (at - c + i - n + tail) * N_VOCAB], N_VOCAB * 4) != 0;
    }
    printf("mtp one by one vs batched: %s\n", bad ? "MISMATCH" : "bit-exact");
    FILE * f = fopen(s.o.mtp_dump.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot open mtp dump");
    fwrite(&n, 4, 1, f);
    fwrite(&tail, 4, 1, f);
    fwrite(tok.data(), 4, (size_t) n, f);
    fwrite(place.data(), 4, place.size(), f);
    for (const auto * v : { &emb, &in, &res, &logits }) fwrite(v->data(), 4, v->size(), f);
    fclose(f);
    return bad != 0;
}
static int kv_compare(Session & s) {
    struct Way {
        const char * name;
        State st;
        std::vector<double> kl = {};
        double nll = 0, d2 = 0;
        int top = 0;
    };
    const int from = s.o.kv_from, n = (int) s.tok.size(), count = n - 1 - from;
    Way ways[] = { { "16bit", State(n + 1, 16) }, { "16bit+1e-6", State(n + 1, 16) }, { "8bit", State(n + 1, 8) }, { "4bit", State(n + 1, 4) } };
    if (count < 1) throw std::runtime_error("bad --kv-compare");
    for (Way & w : ways) {
        w.st.images = s.images;
        s.m.prefill(w.st, s.tok.data(), from, 128, false);
    }
    for (auto & v : ways[1].st.conv)
        for (float & x : v) x *= 1 + 1e-6f;   // 比較の物差し: 16bit のまま、DeltaNet の畳み込みの履歴を100万分の1だけ動かした版
    for (int t = from; t + 1 < n; t++) {
        const int next = s.tok[t + 1];
        std::vector<double> ref;
        for (Way & w : ways) {
            const auto p = log_softmax(s.m.step(w.st, s.tok[t]));
            w.nll -= p[next];
            if (ref.empty()) {
                ref = p;
                continue;
            }
            w.kl.push_back(kl(ref, p));
            w.top += best(p) == best(ref);
            w.d2 += (p[next] - ref[next]) * (p[next] - ref[next]);
        }
    }
    for (Way & w : ways) {
        printf("%-11s NLL %.4f", w.name, w.nll / count);
        if (!w.kl.empty()) {
            const double mean = std::accumulate(w.kl.begin(), w.kl.end(), 0.0) / count;
            double v = 0;
            for (double k : w.kl) v += (k - mean) * (k - mean);
            std::sort(w.kl.begin(), w.kl.end());
            printf(" (diff %+.4f se %.4f) | KLD vs 16bit mean %.4f se %.4f median %.4f | top1 %.1f%%", (w.nll - ways[0].nll) / count,
                std::sqrt(w.d2 / count / count), mean, std::sqrt(v / count / count), w.kl[count / 2], 100.0 * w.top / count);
        }
        printf("  [%d tokens]\n", count);
    }
    return 0;
}

int probe(Session & s) {
    const Options & o = s.o;
    if ((o.npu_check || o.npu_repeat || o.both) && !s.npu) throw std::runtime_error("this check needs --npu");
    if (o.npu_check) return npu_check(s);
    if (o.npu_repeat) return npu_repeat(s);
    if (o.both) return both(s);
    if (!o.deep.empty()) return deep(s);
    if (o.check) return check(s);
    if (!o.multi.empty()) return multi(s);
    if (!o.mtp_bench.empty()) return mtp_bench(s);
    if (!o.mtp_dump.empty()) return mtp_dump(s);
    if (o.kv_from) return kv_compare(s);
    if (!o.bench.empty()) return bench(s);
    return -1;
}
}
