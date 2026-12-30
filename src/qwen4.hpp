// Qwen4-35B-A3B 専用の推論。step は1トークンずつ、prefill は複数トークンをまとめて計算する。結果はビット単位で一致する。
#pragma once
#include "pool.hpp"
#include "prof.hpp"
#include "pack.hpp"
#include "kv.hpp"
#include "image.hpp"
#include "tokens.hpp"
#include <functional>
#include <memory>
#include <numeric>

namespace qwen4 {
constexpr int N_LAYER = 40, D = 2048, HC = 4, HCD = HC * D, HC_RANK = 256;
constexpr int GDN_DIM = 128, GDN_K = 16, GDN_V = 32, GDN_CONV = 4, GDN_QK = GDN_DIM * GDN_K, GDN_VAL = GDN_DIM * GDN_V, GDN_CH = 2 * GDN_QK + GDN_VAL;
constexpr int HEADS = 16, KV_HEADS = 2, HEAD_DIM = 256, ROT = 64;
constexpr float ROPE_BASE = 1e7f;
constexpr int IDX_HEADS = 4, IDX_DIM = 128, POOL = 4, TOP_BLOCKS = 2048 / POOL;
constexpr int N_EXPERT = 256, N_USED = 8, FF = 512;
constexpr int PLE_LAYER = 1, PLE_NGRAM = 3, PLE_HEADS = 16, PLE_DIM = 128, PLE_CONV = 4, PLE_HIST = (PLE_CONV - 1) * PLE_NGRAM, PLE_ROWS = 160003584;
constexpr float EPS = 1e-6f;
// 先読みの層は本体の後ろに置く。SPEC_MAX: 検証で一度に計算するトークン数の上限。RING: 履歴の行数 (先読みが外れて戻る分も残す)
constexpr int MTP_LAYER = N_LAYER, SPEC_MAX = 8, CONV_RING = 16, PLE_RING = 32;
constexpr bool is_attn(int il) { return il % 4 == 3 || il == MTP_LAYER; }

// inj: down の末尾の4行 (書き戻しの強さ)。NPU とメモリを共有するときだけ分けて持つ
struct Hc {
    const float * norm;
    Mat down, up, inj;
    int outs() const { return down.m + inj.m; }
};
struct Layer {
    Hc hc_attn, hc_ffn;
    // Gated DeltaNet
    Mat qkvz, ba, out;
    const float *conv, *dt, *a, *gnorm;
    // QSA
    Mat q, k, v, o, iq, ik;
    const float *qn, *kn, *iqn, *ikn;
    // MoE。Expert e は gate/up/down の位置に e*expert_stride を足す
    Mat router, gate, up, down, sgate, sup, sdown;
    const float * srouter;
    size_t expert_stride;
};

// 4トークンの塊ごとの検索キー [位置 / 4][128]。KV と同じ小分けの中にある
struct BlockKeys {
    static constexpr int PER = KV_SEG / POOL;   // 小分け1つの塊の数
    size_t from = 0;
    uint8_t * const * seg = nullptr;
    float * at(int b) { return (float *) (seg[b / PER] + from) + (size_t) (b % PER) * IDX_DIM; }
    const float * at(int b) const { return const_cast<BlockKeys *>(this)->at(b); }
};
// 会話1本分の状態。kv_bits は QSA の KV キャッシュの精度 (16 / 8 / 4)
constexpr int IK_RING = 64;   // 平均する前の検索キーは、4トークンの塊が埋まるまでと、少し巻き戻す分だけあればよい
struct State {
    explicit State(int n_ctx, int kv_bits = 8);
    // 1トークン増えるごとに使うメモリ (KV と検索キー)。メモリは room で伸ばした分だけ減る
    static constexpr size_t token_bytes(int kv_bits) { return (KV_HEADS * 2 * kv_row_bytes(kv_bits) + IDX_DIM * 4 / POOL) * (N_LAYER / 4 + 1); }
    // 位置 n の手前まで書けるようにする (KV_SEG トークン刻み)。足りなければ bad_alloc で、会話は元のまま
    void room(int n) { have = std::max(have, kv.room(n)); }
    int n_ctx, pos = 0, have = 0;   // have: 書ける長さ
    std::vector<int32_t> tokens;
    std::vector<Image> images;   // 位置の順。これから読む分も、prefill の前に入れておく (tokens には <|image_pad|> が並ぶ)
    Pos place(int i) const { return qwen4::place(images, i); }   // 列 i の位置の番号
    // これから読む列の準備: 書く場所を取り、画像の埋め込みがそろっているかを見る
    void ready(int from, int T) {
        room(from + T);
        for (const Image & m : images)
            if (m.at < from + T && m.end() > from && !m.x) throw std::runtime_error("the image is not encoded");
    }
    // DeltaNet: 状態 [GDN_V][128][128] (fp16 のまま計算する) と、畳み込み入力の履歴 [位置 % CONV_RING][GDN_CH]
    std::vector<float16_t> s[N_LAYER];
    std::vector<float> conv[N_LAYER];
    // QSA: KV と、検索キー (生) [位置 % IK_RING][128]、4トークンごとの平均。
    // 1層・小分け1つの中は { K、V、平均した検索キー }。NPU も同じ並びで読み書きする (src/htp/layout.h)
    KvSegments kv;
    KvCache k[N_LAYER + 1], v[N_LAYER + 1];
    std::vector<float> ik[N_LAYER + 1];
    BlockKeys ip[N_LAYER + 1];
    // N-gram の畳み込み履歴 [位置 % PLE_RING][HCD]
    std::vector<float> ple;
    // 検証 (verify) は s を書き換えず、更新の材料 (減衰 - 1、書き込む値 e、鍵 k) だけを残す。受理した先頭 pending 個は、次の計算のついでに s へ反映する
    // [GDN_K][SPEC_MAX][128], [GDN_V][行/4][SPEC_MAX][4], [GDN_V][SPEC_MAX] (dm = 減衰 - 1)
    struct Update {
        std::vector<float16_t> k, e, dm;
    };
    Update upd[2][N_LAYER];
    int cur = 0, pending = 0;
    // MTP 層: 位置 p の入力は「p のトークン」と「p-1 までを読んだ本体の残差 h」。キャッシュは [mtp_from, mtp_pos) の分だけ有効
    int mtp_pos = 0, mtp_from = 0;
    bool h_ok = false;
    std::vector<float> h;   // h: 位置 pos-1 の残差 [HCD]
};

// ある位置に戻るための控え (約35MB)。KV は位置を戻すだけでよいので含めない。戻せるのは、同じ会話でその位置より前が変わっていないときだけ。反映待ち (pending) が無いときに作る
struct Mark {
    int pos, mtp_pos, mtp_from;
    bool h_ok;
    std::vector<float16_t> s[N_LAYER];
    std::vector<float> conv[N_LAYER], ik[N_LAYER + 1], ple, h;
    explicit Mark(const State & st);
    void restore(State & st) const;
};
// 会話の出だし (先頭から今の位置まで) の写し。KV も含むので、新しい会話をここから始められる
struct Prefix {
    Mark mark;
    std::vector<int32_t> tokens;
    std::vector<Image> images;
    std::vector<uint8_t> k[N_LAYER + 1], v[N_LAYER + 1];
    std::vector<float> ip[N_LAYER + 1];
    explicit Prefix(const State & st);
    void load(State & fresh) const;
    size_t bytes() const;
};

// 途中結果の書き出し (照合用)。名前, 層, float列, 個数
using Tap = std::function<void(const char *, int, const float *, int)>;

class Npu;
struct NpuInput;
class Model {
public:
    // shared を渡すと、本体の層の 4bit と 8bit の重みは自分では持たず、NPU 用のメモリ (Q4_T / Q8_T の並び) を直接読む
    // mtp: 先読み層の GGUF。空なら先読みなし。wide: 長い Prefill で使うスレッド数 (threads 以下なら同じ)
    using Shared = std::function<const uint8_t *(const std::string &)>;
    Model(const std::string & path, int threads, const Shared & shared = {}, const std::string & mtp = {}, int wide = 0);

    // ---- 読む (CPU) ----
    // 1トークン進め、次のトークンの logits [N_VOCAB] を返す。want_logits=false なら出力層を省く
    const float * step(State & st, int32_t token, bool want_logits = true);
    // 入力をまとめて進め、最後のトークンの logits を返す。batch は一度に計算するトークン数
    const float * prefill(State & st, const int32_t * tok, int n, int batch, bool want_logits = true);

    // ---- 読む (NPU。handoff.cpp) ----
    // 会話の続きの count トークン (文章だけ) を NPU で計算する。KV は会話のメモリに NPU が直接書く。KV が 8bit のときだけ使える
    //   hidden: 末尾 Npu::HIDDEN_MAX トークン分の最終層の残差 [個数][HCD] も返す (warm_mtp に渡す)
    //   progress: 読み終えた位置を知らせる。例外を投げれば中止でき、st は元のまま残る
    //   cpu: 作業領域とスレッドを使う部分と、st.pos と st.tokens の更新を、これを通して呼ぶ。CPU で別の会話を生成している間は、その合間に実行すること。残りの部分は同時に動いてよい
    void read_npu(State & st, Npu & npu, const int32_t * add, int count, std::vector<float> * hidden = nullptr, const std::function<void(int)> & progress = {},
        const std::function<void(const std::function<void()> &)> & cpu = {});

    // ---- 生成する (mtp.cpp) ----
    // 他で計算した本体の残差 h [m][HCD] (位置 st.pos-m から st.pos-1 まで) を使い、MTP 層のキャッシュを作る。その直前まで有効なキャッシュがあれば続ける
    void warm_mtp(State & st, const float * h, int m, const std::function<void()> & pause = {});
    struct SpecStats {
        int rounds = 0, drafted = 0;
        int hit[SPEC_MAX] = {};   // hit[i]: i+1 個目の先読みまで全部当たった回数
        int accepted() const { return std::accumulate(hit, hit + SPEC_MAX, 0); }
        double per_round() const { return rounds ? (double) accepted() / rounds : 0; }
        double hit_rate(int i) const { return (double) hit[i] / std::max(1, i ? hit[i - 1] : rounds); }   // i 個目まで当たったときに、次も当たる割合
    };
    // 先読み付きで n 個まで生成する。結果は、1トークンずつの生成と同じ列になる
    //   lg: 最後のトークンの logits。draft: 先読み数。0 なら step だけで生成する
    //   emit: 語を1つ受け取る。false を返したら止まる (そのトークンは状態に含めない)
    //   pick: logits から次の語を選ぶ。1語に1回、順に呼ぶ。無ければ greedy。先読みは pick の結果と一致したときだけ受理するので、選ばれる確率は変わらない
    //   pause: 計算の切れ目で呼ぶ。この中で、同じ Model を使って別の会話を進めてよい
    void generate(State & st, const float * lg, int n, int draft, const std::function<bool(int)> & emit, SpecStats & stats,
        const std::function<int(const float *)> & pick = {}, const std::function<void()> & pause = {});
    // 複数の会話をまとめて生成する。start で始め、done になるまで round を呼ぶ。round は全会話を1回分 (1〜draft+1 トークン) 進める。
    // 重みは1回読むだけなので、1本ずつ進めるより速い。途中で会話を足してもよい。結果は1本ずつのときと同じ
    struct Gen {
        State * st = nullptr;
        int next = 0, left = 0, draft = 0;
        std::function<bool(int)> emit;
        std::function<int(const float *)> pick;
        SpecStats stats;
        std::vector<int32_t> ft;   // MTP 層にまだ入れていないトークンと、その残差
        std::vector<float> fh;
        bool stop = false, done = false;
    };
    Gen start(State & st, const float * lg, int n, int draft, std::function<bool(int)> emit, std::function<int(const float *)> pick = {});
    void round(Gen * const * g, int n);
    void commit(State & st);   // 反映待ちの更新を s に書く
    int argmax(const float * x, int n);   // n は4の倍数。同点は先頭に近いほう

    // ---- 部品と照合用 ----
    // 位置 st.mtp_pos から T 個を MTP 層で計算し、末尾から logits 個分の logits を返す
    const float * mtp(State & st, const int32_t * tok, const float * h, int T, int logits);
    // T 個をまとめて計算し、全部の logits [T][N_VOCAB] を返す。続けて accept を呼び、先頭 n 個だけを受理する (at: verify での先頭の行)
    const float * verify(State & st, const int32_t * tok, int T);
    void accept(State & st, int n, int at = 0);
    const float * hidden() const { return h_.data(); }   // 直前の verify の残差 [T][HCD]
    const float * draft_hidden() const { return mh_.data(); }   // 直前の mtp の最後のトークンの残差 [HCD]
    void embed(const State & st, int i, int32_t token, float * x) const;   // 列 i の入力の埋め込み。画像の中なら画像の埋め込み
    const float * logits(const float * res, int T) {
        bsize(T);
        return bhead(head_, res, T);
    }   // 最後の層の残差 [T (SPEC_MAX まで)][HCD] から
    Pool & pool() { return pool_; }
    Tap tap;
    Prof prof;

private:
    void embedding(int32_t token, float * x) const { decode_row(embd_.type, embd_.data + row_bytes(embd_.type, D) * token, x, D); }
    // まとめ計算の行 [at, at+T) が受け持つ会話。p0: 最初の行の位置
    struct Span {
        State * st;
        const int32_t * tok;
        int T;
        int at = 0, p0 = 0, from = 0;   // from: これより前の位置は参照しない (MTP 層のキャッシュが途中から始まるとき)
    };
    int rows(Span * s, int n);
    std::vector<int> own_;   // own_[行] = Span の番号
    std::vector<float> gx_;
    const float * verify(Span * s, int n);
    void mtp(Span * s, int n, const float * h);
    struct Draft;
    void propose(const std::vector<Gen *> & g, std::vector<Draft> & tr);
    int choose(Gen & g, const float * x);
    void finish(Gen & g);
    struct Job {
        Mat a;
        const Input * x;
        float * y;
    };
    // 重みの読み込み
    class Packer;
    void load(const std::string & path, const Shared & shared, const std::string & mtp);
    void load_layer(Gguf & g, int il, const Shared & shared, Packer & pack);
    void load_ngram(Gguf & g, const Shared & shared, Packer & pack);
    const float * keep(Gguf & g, const std::string & name, int a, int b = 1);
    void mul(std::initializer_list<Job> jobs) { mul(jobs.begin(), (int) jobs.size()); }
    void mul(const Job * jobs, int n);   // 複数の行列積を1回の並列区間でまとめて計算する
    void hc_down(const Hc & h, int T, const View & v, float * lo);   // down が NPU 用の並びのとき
    void hc_mix(const Hc & h, const float * res, float * out, float * inject);
    // step とまとめ計算の共通部分
    void ngram_rows(const int32_t * tok, int pos, const uint8_t ** rows) const;   // 位置 pos までの語の並びで引く、表の行 [PLE_HEADS]
    void ngram(const int32_t * tok, int pos, float * emb) const;   // 引いた値 [PLE_HEADS][PLE_DIM]
    void npu_input(const State & st, const int32_t * tok, int P, int T, const NpuInput & in) const;   // handoff.cpp
    void ple_gate(
        int s, const float * res, const float * val, float * key, float * now) const;   // 残差1本分。key に、強さを掛けた val を上書きする。now: 畳み込みの入力
    void put_kv(State & st, int il, int pos, const Pos & at, float * k, const float * v) const;
    void head(const State & st, int il, int h, const Pos & at, const std::vector<int> & cells, const float * qg, float * out) const;   // attention の1ヘッド分
    void ple(State & st);
    void delta_net(State & st, int il, const float * x, float * y);
    void attention(State & st, int il, const float * x, float * y);
    void moe(int il, const float * x, float * y);
    // ---- prefill.cpp ----
    // y[t*ld + 行]
    struct BJob {
        Mat a;
        const BatchInput * x;
        float * y;
        size_t ld;
    };
    void bmul(std::initializer_list<BJob> jobs) { bmul(jobs.begin(), (int) jobs.size()); }
    void bmul(const BJob * js, int n);
    template <class F> void bprep(BatchInput & in, const float * f, int n, size_t ld, int T, std::initializer_list<Type> types, F && before);
    void bsize(int T);
    void badd(int T);
    void blayers(Span * s, int n, bool spec);
    void blayers(State & st, const int32_t * tok, int T, bool spec);   // 埋め込みから最終層まで。残差は b_.res に残る
    void feed(State & st, const int32_t * tok, int T);   // 直前の blayers の結果で MTP 層のキャッシュを進める
    const float * bhead(const Hc & h, const float * res, int T);
    float * raw_out(float * lg, int T);
    void by_id(float * lg, int T);
    void unembed(const float * x, float * lg);   // 出力層。logits は語の番号順に直して返す
    void guess(const State * const * st, int n, int * out);   // 直前の mtp の残差から次の語を予想する。使いそうな種類の語だけを調べる
    void sort_vocab(const std::string & path);
    void bhc(const Hc & h, int T, const float * res, float * x, float * inject);
    void bple(const Span * sp, int ns, int T);
    void bdelta(const Span * sp, int ns, int il, int T, const float * x, float * y, bool spec);
    void battn(const Span * sp, int ns, int il, int T, const float * x, float * y);
    void bmoe(int il, int T, const float * x, float * y);
    struct {
        std::vector<float> res, xn, lo, x, y, inj, a, b, c, d, w;
        std::vector<int> id;
    } b_;
    std::vector<std::vector<int>> cells_;
    std::vector<std::vector<float>> score_;
    BatchInput bi_, bi2_;
    Gguf g_;   // 埋め込み表と N-gram 表だけに使う
    Pool pool_;
    Layer l_[N_LAYER + 1];
    Hc head_, mhead_;
    Mat eh_;
    const float *enorm_ = nullptr, *hnorm_ = nullptr;
    bool mtp_on_ = false;
    std::vector<float> h_, hin_, mh_, lgs_;
    Tensor embd_, table_;
    Mat output_;
    // 先読みを使うとき、出力層の行は語の種類順に並べる。perm_[行] = 語の番号、kind_[語の番号] = 種類、sect_: 各種類の開始行
    std::vector<int32_t> perm_;
    std::vector<uint8_t> kind_;
    static constexpr int KINDS = 5;
    int sect_[KINDS + 1] = {};
    std::vector<float> raw_;
    Mat ple_key_, ple_val_;
    const float *ple_nk_, *ple_nq_, *ple_nc_;
    std::vector<float> ple_w_;
    std::vector<int64_t> mult_, off_, size_;
    int64_t eos_;
    std::vector<std::vector<float>> small_;
    std::unique_ptr<uint8_t, void (*)(uint8_t *)> arena_{ nullptr, [](uint8_t *) {} };
    std::vector<float> part_;
    struct Task {
        int job, g0, g1;
    };
    std::vector<Task> tasks_;
    std::vector<float> res_, logits_, xn_, lo_, qkvz_, core_, ex_;
    Input in_, in2_, ein_[N_USED + 1];
};
}
