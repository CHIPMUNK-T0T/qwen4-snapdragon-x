// 最大4本の会話を保持し、同時に進める。
// 会話ごとに worker のスレッドが1本付き、run の中を上から順に進む (続きを読む → 生成する)。
// 生成だけは decode の1本のスレッドが、生成中の全会話をまとめて進める (重みを読むのが1回で済む)。worker は終わるのを待つ。
// CPU (Model の作業領域と計算スレッド) は1つしかないので、読み込みと生成は Turn で順番に使う。NPU で読んでいる間は CPU の番を手放すので、別の会話を生成できる。
#pragma once
#include "job.hpp"
#include "npu.hpp"
#include "qwen4.hpp"
#include "reply.hpp"
#include "server.hpp"
#include <thread>

namespace qwen4 {
// 来た順に1人ずつ使う。長く使う人は、切れ目ごとに pass を呼んで譲る
class Turn {
public:
    void take(const std::atomic<bool> * cancel = nullptr);   // cancel が立ったら Cancelled
    void give();
    void pass();   // 0.1 秒以上使っていて、待つ人がいれば譲る
    bool wanted() {
        std::lock_guard l(mu_);
        return queue_.size() > 1;
    }
    bool busy() {
        std::lock_guard l(mu_);
        return !queue_.empty();
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<uint64_t> queue_;   // 先頭が使用中
    uint64_t last_ = 0;
    Clock::time_point from_;
};
// 番を持つ。どの経路で抜けても返す
class Hold {
public:
    explicit Hold(Turn & t, const std::atomic<bool> * cancel = nullptr) : t_(t) {
        t_.take(cancel);
        on_ = true;
    }
    ~Hold() { give(); }
    Hold(const Hold &) = delete;
    void take() {
        if (!on_) {
            t_.take();
            on_ = true;
        }
    }
    void give() {
        if (on_) {
            on_ = false;
            t_.give();
        }
    }

private:
    Turn & t_;
    bool on_ = false;
};

class Conversations {
public:
    Conversations(Model & m, Npu * npu, const Tokenizer & t, const ServeOptions & o, Replies & r);
    ~Conversations();
    // 要求を1つ最後まで進め、終わり方 (finish_reason) を返す。同時に o.slots 本まで呼んでよい。
    // 会話を返却してから知らせないと、すぐに来た続きの質問が、まだ使用中の会話を使えない
    std::string run(Job & j);

private:
    struct Slot {   // 保持している会話。他の worker も見る所 (st の番号の列と位置、marks、used、by) は、CPU の番を持つ worker だけが触る
        std::unique_ptr<State> st;
        std::deque<Mark> marks;   // 戻れる位置の控え (3個まで)
        uint64_t used = 0;   // 最後に使った順番。0 は空き
        const Job * by = nullptr;   // 使用中の要求
        std::atomic<int> have = 0;   // 使用中に取り終えた長さ (st->have の写し。CPU の番を持たずに伸ばすので、他の worker はこちらを見る)
        void clear() {
            st.reset();
            marks.clear();
            used = 0;
        }
    };
    // 会話の出だしの写し
    struct SharedStart {
        std::unique_ptr<Prefix> p;
        uint64_t used;
    };
    // by が、先頭から n トークンの出だしを読んでいるところ
    struct Lead {
        const Job * by;
        int n;
    };
    struct Lease;   // run の間、会話を使用中にする

    // メモリ
    int64_t token_bytes() const { return (int64_t) State::token_bytes(o_.kv); }
    int64_t keep_free() const { return (int64_t) o_.keep_free << 20; }
    int filled(const State & st) const;
    int64_t held(const Slot & s) const;
    int64_t promised() const;
    bool make_room(int64_t need, int64_t most, const Slot * keep = nullptr);

    // 会話を選ぶ
    Slot & choose(const Job & j, int & from, Hold & cpu);
    Slot & oldest();
    void take_room(Slot & s, int n, Hold & cpu);
    void rewind(Slot & s, int from);
    int begin(Slot & s, const Job & j);
    static int reusable(const Slot & s, const Job & j);
    static bool starts_with(const Job & j, const std::vector<int> & tok, const std::vector<Image> & images, size_t n);
    SharedStart * find_shared(const Job & j);
    void share(State & st);
    void mark(Slot & s);
    // 読む
    const float * read_all(Job & j, Slot & s, Hold & cpu);
    const float * read(Job & j, State & st, int to, bool logits, Hold & cpu);
    bool npu_is_better(int n);
    void read_npu(Job & j, State & st, int n, Hold & cpu);
    void encode_images(Job & j, State & st);
    // 生成する
    Model::SpecStats generate(Job & j, State & st, const float * logits, ReplyWriter & out, Hold & cpu);
    void decode();
    bool generating() {
        std::lock_guard l(gen_mu_);
        return !gens_.empty();
    }

    Model & m_;
    Npu * npu_;
    const Tokenizer & t_;
    const ServeOptions & o_;
    Replies & replies_;
    const Vocab vocab_;
    std::unique_ptr<Vision> vision_;
    Turn cpu_, npu_turn_;
    Clock::time_point dropped_{};   // モデルのファイルのページを最後に手放した時刻
    std::atomic<int64_t> npu_left_{ 0 };   // NPU が読んでいる会話と順番待ちの会話の、残りのトークン数

    std::vector<Slot> slots_;
    std::vector<SharedStart> shared_;
    std::vector<Lead> leads_;
    uint64_t clock_ = 0;

    std::mutex gen_mu_;   // gens_、gen_error_、quit_ を守る
    std::condition_variable gen_added_, gen_done_;
    std::vector<Model::Gen *> gens_;   // 生成中の会話
    std::string gen_error_;
    bool quit_ = false;
    std::thread decoder_;
};
}
