// NPU 側の llama.cpp (223a76a1f) が llama_state_seq_get_data で書き出した状態を、自作エンジンの状態に変換する。
// 並び: 識別子8バイト → QSA の K,V (F16) → DeltaNet の畳み込み・N-gram の履歴・状態 (F32) → 検索キー (F16)。想定と違えば例外にする。
#include "qwen4.hpp"
#include "npu.hpp"
#include "ops.hpp"
#include <cstring>
#include <stdexcept>

namespace qwen4 {
namespace {
struct Reader {
    const uint8_t *p, *end;
    const uint8_t * take(size_t n) {
        if ((size_t) (end - p) < n) throw std::runtime_error("NPU state is truncated");
        const uint8_t * r = p;
        p += n;
        return r;
    }
    template <class T> T get() {
        T v;
        memcpy(&v, take(sizeof v), sizeof v);
        return v;
    }
    template <class T> void want(T v, const char * what) {
        if (get<T>() != v) throw std::runtime_error(std::string("unexpected NPU state: ") + what);
    }
};
void f16_row(const uint8_t * p, float * y, int n) {
    for (int i = 0; i < n; i += 4) vst1q_f32(y + i, vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(p + 2 * i))));
}
// セルの一覧を読み、行の数を返す。行は会話の順に並んでいること
int cells(Reader & r, const State & st, const int32_t * tok, int n_tok) {
    r.want<uint32_t>(1, "streams");
    const uint32_t n = r.get<uint32_t>();
    if ((int) n > n_tok) throw std::runtime_error("NPU state is longer than the prompt");
    for (uint32_t i = 0; i < n; i++) {
        const Pos p = st.place((int) i);
        r.want<int32_t>(p.t, "position");
        r.want<uint32_t>(1, "sequences");
        r.want<int32_t>(p.w, "column");
        r.want<int32_t>(p.h, "row");
        r.want<int32_t>(tok[i], "token");
        r.take(4);
    }
    return (int) n;
}
// DeltaNet の畳み込みの履歴と状態、N-gram の履歴。畳み込みの履歴は [チャンネル][古い順]。自作側は位置を履歴の行数で割った余りの行に置く
void recurrent(Reader & r, State & st, int n) {
    r.want<uint32_t>(1, "recurrent cells");
    r.want<int32_t>(st.place(n - 1).t, "recurrent position");
    r.take(4 * (size_t) r.get<uint32_t>());
    r.want<uint32_t>(0, "transposed state");
    r.want<uint32_t>(N_LAYER, "layers");
    auto history = [&](std::vector<float> & dst, int len, int ch) {
        r.want<uint64_t>((uint64_t) len * ch * 4, "history size");
        const uint8_t * p = r.take((size_t) len * ch * 4);
        for (int t = 0; t < len; t++) {
            const int ring = (int) (dst.size() / ch);
            float * y = &dst[(size_t) ((n - len + t + ring) % ring) * ch];
            for (int c = 0; c < ch; c++) memcpy(y + c, p + 4 * ((size_t) c * len + t), 4);
        }
    };
    for (int il = 0; il < N_LAYER; il++)
        if (!is_attn(il)) {
            r.want<int32_t>(0, "conv type");
            history(st.conv[il], GDN_CONV - 1, GDN_CH);
            if (il == PLE_LAYER) history(st.ple, PLE_HIST, HCD);
        }
    for (int il = 0; il < N_LAYER; il++)
        if (!is_attn(il)) {
            const size_t c = st.s[il].size();
            r.want<int32_t>(0, "state type");
            r.want<uint64_t>(c * 4, "state size");
            const uint8_t * p = r.take(c * 4);
            for (size_t i = 0; i < c; i += 4) vst1_f16(&st.s[il][i], vcvt_f16_f32(vreinterpretq_f32_u8(vld1q_u8(p + i * 4))));
        }
}
void check_prefix(const State & st, const int32_t * tok, int n) {
    if (n > st.n_ctx || !n) throw std::runtime_error("NPU state does not fit the context");
    if (st.pos > n || !std::equal(st.tokens.begin(), st.tokens.begin() + st.pos, tok))
        throw std::runtime_error("NPU state does not continue this conversation");
}
// 続きのときは、st.h と MTP 層のキャッシュを warm_mtp が使う
void advance(State & st, const int32_t * tok, int n) {
    const int from = st.pos;
    st.tokens.assign(tok, tok + n);
    st.pos = n;
    st.pending = 0;
    if (!from) {
        st.h_ok = false;
        st.mtp_pos = st.mtp_from = 0;
    }
}
}

// [r.from, r.to) の行を CPU の KV に書く。st.pos より先の行だけを書くので、途中で失敗しても元の会話は壊れない。n: 読み終わりの位置。
// 1スレッドで動き、Model の作業用メモリも使わないので、CPU で別の会話を生成している間に呼んでもよい
void Model::take_rows(State & st, const KvRows & r, int n) const {
    constexpr int KVD = KV_HEADS * HEAD_DIM;
    if (r.from < st.pos || r.to > n || n > st.n_ctx) throw std::runtime_error("bad KV rows");
    st.room(n);
    for (int j = 0; j < N_LAYER / 4; j++) {
        const int il = 4 * j + 3;
        float x[KVD];
        auto put = [&](KvCache & c, const uint8_t * p) {
            for (int i = r.from; i < r.to; i++) {
                f16_row(p + (size_t) i * KVD * 2, x, KVD);
                for (int h = 0; h < KV_HEADS; h++) kv_put(c.bits, x + h * HEAD_DIM, c.at(h, i));
            }
        };
        put(st.k[il], r.k[j]);
        put(st.v[il], r.v[j]);
        auto raw = [&](int p, float * y) {
            f16_row(r.ik[j] + (size_t) p * IDX_DIM * 4, y, IDX_DIM);
            return y;
        };
        for (int b = r.from / POOL; b < r.to / POOL; b++)
            block_key([&](int t) { return raw((b + 1) * POOL - 1 - t, x); }, l_[il].ikn, st.place(b * POOL), &st.ip[il][(size_t) b * IDX_DIM]);
        if (r.to == n)
            for (int p = std::max(st.pos, n - IK_RING); p < n; p++) raw(p, &st.ik[il][(size_t) (p % IK_RING) * IDX_DIM]);
    }
}
void Model::finish_llama(State & st, const std::vector<uint8_t> & s, const int32_t * tok, int n) {
    check_prefix(st, tok, n);
    Reader r{ s.data(), s.data() + s.size() };
    r.want<uint32_t>(0xaf143cd8, "magic");
    r.take(4);
    recurrent(r, st, n);
    if (r.p != r.end) throw std::runtime_error("unexpected data after NPU state");
}
void Model::read_npu(State & st, Npu & npu, const int32_t * add, int count, std::vector<float> * hidden, const std::function<void(int)> & progress,
    const std::function<void(const std::function<void()> &)> & cpu) {
    auto on_cpu = [&](const std::function<void()> & f) {
        if (cpu) cpu(f);
        else f();
    };
    on_cpu([&] { commit(st); });
    std::vector<int32_t> all(st.tokens.begin(), st.tokens.begin() + st.pos);
    all.insert(all.end(), add, add + count);
    const int n = (int) all.size();
    check_prefix(st, all.data(), n);
    if (next_run(st.images, st.pos, n).to != n || next_run(st.images, st.pos, n).image) throw std::runtime_error("the NPU reads text only");
    std::vector<int32_t> pos(n);
    for (int i = 0; i < n; i++) pos[i] = st.place(i).t;
    const auto ik = std::to_array(st.ik);   // 直近の検索キーの輪だけは、今の会話の分を上書きする。失敗したら戻す
    try {
        const std::vector<uint8_t> rest = npu.prefill(
            all.data(), n, hidden, st.pos,
            [&](int a, int b) {
                std::vector<uint8_t> s;
                on_cpu([&] { s = export_llama(st, a, b); });
                return s;
            },
            [&](const KvRows & r) {
                if (progress) progress(r.to);
                take_rows(st, r, n);
            },
            pos.data());
        finish_llama(st, rest, all.data(), n);
    } catch (...) {
        std::copy(ik.begin(), ik.end(), st.ik);
        throw;
    }
    on_cpu([&] { advance(st, all.data(), n); });   // 番号の列は、この間も他の要求が会話を選ぶために読んでいる
}

void Model::import_llama(State & st, const uint8_t * data, size_t size, const int32_t * tok, int n_tok) {
    constexpr int KVD = KV_HEADS * HEAD_DIM, N_ATTN = N_LAYER / 4;
    Reader r{ data, data + size };
    r.want<uint32_t>(0xaf143cd8, "magic");
    r.take(4);
    auto rows = [&] { return cells(r, st, tok, n_tok); };
    KvRows kv;
    const int n = kv.to = rows();
    kv.from = st.pos;
    check_prefix(st, tok, n);
    r.want<uint32_t>(0, "transposed V");
    r.want<uint32_t>(N_ATTN, "attention layers");
    r.take(8);
    for (auto * a : { kv.k, kv.v })
        for (int j = 0; j < N_ATTN; j++) {
            r.want<int32_t>(1, "KV type");
            r.want<uint64_t>(KVD * 2, "KV size");
            a[j] = r.take((size_t) n * KVD * 2);
        }
    recurrent(r, st, n);
    if (rows() != n) throw std::runtime_error("NPU indexer state has a different length");
    r.take(4);
    r.want<uint32_t>(N_ATTN, "indexer layers");
    r.take(8);
    for (int j = 0; j < N_ATTN; j++) {
        r.want<int32_t>(1, "indexer type");
        r.want<uint64_t>(IDX_DIM * 4, "indexer size");
        kv.ik[j] = r.take((size_t) n * IDX_DIM * 4);
    }
    if (r.p != r.end) { /* V を持たない検索キー側には続きが無いはず */
        throw std::runtime_error("unexpected data after NPU state");
    }
    take_rows(st, kv, n);
    advance(st, tok, n);
}

namespace {
struct Writer {
    std::vector<uint8_t> v;
    uint8_t * grow(size_t n) {
        const size_t a = v.size();
        v.resize(a + n);
        return &v[a];
    }
    template <class T> void put(T x) { memcpy(grow(sizeof x), &x, sizeof x); }
};
void to_f16(const float * x, uint8_t * o, int n) {
    for (int i = 0; i < n; i += 4) vst1_u8(o + 2 * i, vreinterpret_u8_f16(vcvt_f16_f32(vld1q_f32(x + i))));
}
}

std::vector<uint8_t> Model::export_llama(State & st) { return export_llama(st, 0, -1); }
std::vector<uint8_t> Model::export_llama(State & st, int from, int to) {
    constexpr int KVD = KV_HEADS * HEAD_DIM, N_ATTN = N_LAYER / 4;
    commit(st);
    const int n = st.pos;
    if (!n) throw std::runtime_error("nothing to export");
    const bool rows = from != to, state = !rows || to < 0;
    if (to < 0) to = n;
    if (from % POOL || from > to || to > n) {
        if (rows) throw std::runtime_error("bad export range");
    }
    const int m = to - from;   // 途中で分けるときは、4トークンの塊の境目で分ける
    Writer w;
    w.v.reserve((size_t) m * (N_ATTN * (KVD * 4 + IDX_DIM * 4) + 64) + 4096 + (state ? (size_t) 72 << 20 : 0));
    auto cells = [&] {
        w.put<uint32_t>(1);
        w.put<uint32_t>((uint32_t) m);
        for (int i = from; i < to; i++) {
            const Pos p = st.place(i);
            w.put<int32_t>(p.t);
            w.put<uint32_t>(1);
            w.put<int32_t>(p.w);
            w.put<int32_t>(p.h);
            w.put<int32_t>(st.tokens[i]);
            w.put<int32_t>(0);
        }
    };
    w.put<uint32_t>(0xaf143cd8);
    w.put<int32_t>(0);
    if (rows) {
        cells();
        w.put<uint32_t>(0);
        w.put<uint32_t>(N_ATTN);
        w.put<uint32_t>(0);
        w.put<uint32_t>(0);
    }
    if (rows)
        for (auto * c : { &st.k, &st.v })
            for (int il = 3; il < N_LAYER; il += 4) {
                const KvCache & k = (*c)[il];
                w.put<int32_t>(1);
                w.put<uint64_t>(KVD * 2);
                uint8_t * o = w.grow((size_t) m * KVD * 2);
                pool_.chunks(m, 64, [&](int a, int b) {
                    for (int i = a; i < b; i++)
                        for (int h = 0; h < KV_HEADS; h++) {
                            float x[HEAD_DIM];
                            kv_get(k.bits, k.at(h, from + i), x);
                            to_f16(x, o + ((size_t) i * KV_HEADS + h) * HEAD_DIM * 2, HEAD_DIM);
                        }
                });
            }
    w.put<uint32_t>(state);
    if (state) {
        w.put<int32_t>(st.place(n - 1).t);
        w.put<uint32_t>(0);
    }
    w.put<uint32_t>(0);
    w.put<uint32_t>(N_LAYER);   // 状態を付けないときは、大きさの欄だけを書く (0個分の状態として読まれる)
    auto history = [&](const std::vector<float> & src, int len, int ch) {
        w.put<uint64_t>((uint64_t) len * ch * 4);
        if (!state) return;
        float * o = (float *) w.grow((size_t) len * ch * 4);
        const int ring = (int) (src.size() / ch);
        for (int t = 0; t < len; t++) {
            const float * x = &src[(size_t) ((n - len + t + ring) % ring) * ch];
            for (int c = 0; c < ch; c++) memcpy((uint8_t *) o + 4 * ((size_t) c * len + t), x + c, 4);
        }
    };
    for (int il = 0; il < N_LAYER; il++)
        if (!is_attn(il)) {
            w.put<int32_t>(0);
            history(st.conv[il], GDN_CONV - 1, GDN_CH);
            if (il == PLE_LAYER) history(st.ple, PLE_HIST, HCD);
        }
    for (int il = 0; il < N_LAYER; il++)
        if (!is_attn(il)) {
            const size_t c = st.s[il].size();
            w.put<int32_t>(0);
            w.put<uint64_t>(c * 4);
            if (!state) continue;
            uint8_t * p = w.grow(c * 4);
            for (size_t i = 0; i < c; i += 4) vst1q_u8(p + i * 4, vreinterpretq_u8_f32(vcvt_f32_f16(vld1_f16(&st.s[il][i]))));
        }
    if (!rows) return std::move(w.v);
    cells();
    w.put<uint32_t>(0);
    w.put<uint32_t>(N_ATTN);
    w.put<uint32_t>(0);
    w.put<uint32_t>(0);
    // NPU 側は、4トークンの塊ごとの検索キーを必ず元の値から作り直す (平均 → 正規化 → 重み → 回転)。元の値は直近しか持っていないので、
    // 埋まった塊には、作り直すと同じキーになる値を4行とも入れる。まだ埋まっていない塊は元の値を使う
    for (int il = 3; il < N_LAYER; il += 4) {
        w.put<int32_t>(1);
        w.put<uint64_t>(IDX_DIM * 4);
        uint8_t * o = w.grow((size_t) m * IDX_DIM * 4);
        const float * kn = l_[il].ikn;
        pool_.chunks((m + POOL - 1) / POOL, 32, [&](int a, int b) {
            for (int k = from / POOL + a; k < from / POOL + b; k++) {
                float x[2 * IDX_DIM];
                const float * ip = &st.ip[il][(size_t) k * IDX_DIM];
                const bool full = (k + 1) * POOL <= n;
                if (full) {
                    memcpy(x, ip, IDX_DIM * 4);
                    memcpy(x + IDX_DIM, ip, IDX_DIM * 4);
                    const Pos p = st.place(k * POOL);
                    rope(x, Pos{ -p.t, -p.h, -p.w });
                    for (int i = 0; i < IDX_DIM; i++) x[i] = std::fabs(kn[i]) > 1e-6f ? x[i] / kn[i] : 0.0f;
                }
                for (int p = k * POOL; p < std::min(to, (k + 1) * POOL); p++) {
                    if (!full) {
                        memcpy(x, &st.ik[il][(size_t) (p % IK_RING) * IDX_DIM], IDX_DIM * 4);
                        std::fill(x + IDX_DIM, x + 2 * IDX_DIM, 0.0f);
                    }
                    to_f16(x, o + (size_t) (p - from) * IDX_DIM * 4, 2 * IDX_DIM);
                }
            }
        });
    }
    return std::move(w.v);
}
}
