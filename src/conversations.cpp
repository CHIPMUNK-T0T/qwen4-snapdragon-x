#include "conversations.hpp"
#include "memory.hpp"
#include <algorithm>
#include <functional>
#include <numeric>
#include <optional>

namespace qwen4 {

static constexpr int NPU_BUSY_MIN = 2048;   // NPU が他の会話を読んでいるとき、これより短い入力は待たずに CPU で読む
// これより長い会話では、DEEP_MIN 未満の追加は CPU のほうが速い (12.5万の後の1,301トークンが NPU 21.6 秒、CPU 12.3 秒)
static constexpr int DEEP = 65536;
static constexpr int DEEP_MIN = 4096;
static constexpr int SHARE_MIN = 128;   // 出だしの写しを取る間隔の下限
static constexpr size_t SHARE_MAX = 8, SHARE_BYTES = (size_t) 3 << 30, MARKS = 3;
static constexpr double GB = 1 << 30;
static constexpr int GEN_ROOM = 4096;   // 返答のために空けておくトークン数
static constexpr int64_t FIXED = 35 << 20;   // 長さによらない状態1つ分 (会話、控え、写しのどれも)
static constexpr int64_t VISION = 600 << 20;   // 画像用の重み
static constexpr int64_t SMALL = 256 << 20;   // これ以下で済む要求は、空きが足りなくても断らない
// NPU で n トークン目まで読む間だけ使う分 (計算用と fp16 の KV)
static constexpr int64_t npu_bytes(int n) { return ((int64_t) 2 << 30) + (int64_t) 25600 * n; }

// ---- 順番 ----
void Turn::take(const std::atomic<bool> * cancel) {
    std::unique_lock l(mu_);
    const uint64_t me = ++last_;
    queue_.push_back(me);
    while (queue_.front() != me) {
        if (!cancel) {
            cv_.wait(l);
            continue;
        }
        if (*cancel) {
            std::erase(queue_, me);
            cv_.notify_all();
            throw Cancelled();
        }
        cv_.wait_for(l, std::chrono::milliseconds(100));
    }
    from_ = Clock::now();
}
void Turn::give() {
    {
        std::lock_guard l(mu_);
        queue_.pop_front();
    }
    cv_.notify_all();
}
void Turn::pass() {
    if (seconds(from_) > 0.1 && wanted()) {
        give();
        take();
    }
}

// ---- 要求を1つ進める ----
Conversations::Conversations(Model & m, Npu * npu, const Tokenizer & t, const ServeOptions & o, Replies & r)
    : m_(m), npu_(npu), t_(t), o_(o), replies_(r), vocab_(t), slots_((size_t) o.slots) {
    std::vector<int> v;
    t.encode_format("</think><tool_call></tool_call>", v);
    if (v.size() != 3) throw std::runtime_error("control tokens are missing");
    marks_ = { v[0], v[1], v[2] };
    decoder_ = std::thread([this] { decode(); });
}
Conversations::~Conversations() {
    {
        std::lock_guard l(gen_mu_);
        quit_ = true;
    }
    gen_added_.notify_all();
    decoder_.join();
}
struct Conversations::Lease {
    Conversations & c;
    Slot & s;
    Hold & cpu;
    const Job & j;
    ~Lease() {
        cpu.take();
        s.by = nullptr;
        std::erase_if(c.leads_, [&](const Lead & l) { return l.by == &j; });
    }
};
std::string Conversations::run(Job & j) {
    const auto t0 = Clock::now();
    Hold cpu(cpu_);
    int from = 0;
    Slot & s = choose(j, from, cpu);
    const Lease lease{ *this, s, cpu, j };
    if (j.cancel) throw Cancelled();
    s.used = ++clock_;
    j.cached = from;
    j.read = from;
    const float * logits = read_all(j, s, cpu);
    const double read_s = seconds(t0);

    const auto t1 = Clock::now();
    ReplyWriter out(j, t_, marks_, replies_);
    Model::SpecStats ss;
    try {
        ss = generate(j, *s.st, logits, out, cpu);
    } catch (...) {
        cpu.take();
        s.clear();
        throw;
    }
    if (j.cancel) throw Cancelled();
    const std::string end = out.finish();
    fprintf(stderr, "slot %d: %zu tokens (%d kept, %zu read in %.2f s, %d of them on the NPU), %d generated at %.1f tok/s, drafts accepted %d/%d\n",
        (int) (&s - slots_.data()), j.tok.size(), j.cached, j.tok.size() - (size_t) j.cached, read_s, j.by_npu, j.made, j.made / std::max(seconds(t1), 1e-9),
        std::accumulate(ss.hit, ss.hit + SPEC_MAX, 0), ss.drafted);
    return end;
}

// ---- メモリ ----
// この要求が終わるまでに、会話が届く長さ
static int64_t goal(const Job & j) { return (int64_t) j.tok.size() + std::min(j.max_new, GEN_ROOM); }
int64_t Conversations::held(const Slot & s) const { return s.st ? s.st->pos * token_bytes() + (int64_t) (s.marks.size() + 1) * FIXED : 0; }
// 進行中の要求が、これから使う分
int64_t Conversations::promised() const {
    int64_t n = npu_due_;
    for (const Slot & s : slots_)
        if (s.by) n += std::max<int64_t>(0, goal(*s.by) - s.by->read) * token_bytes();
    return n;
}
// need バイトを使えるようにする。足りなければ、使っていない会話と出だしの写しを、長く使っていない順に捨てる (keep は残す)。
// 全部捨てても足りないか、捨てる分が most トークンを超えるなら、何も捨てずに false
bool Conversations::make_room(int64_t need, int64_t most, const Slot * keep) {
    struct Old {
        uint64_t used;
        int64_t bytes, tokens;
        Slot * slot;
        Shared * shared;
    };
    std::vector<Old> old;
    for (Slot & s : slots_)
        if (!s.by && s.st && &s != keep) old.push_back({ s.used, held(s), s.st->pos, &s, nullptr });
    for (Shared & x : shared_) old.push_back({ x.used, (int64_t) x.p->bytes(), (int64_t) x.p->tokens.size(), nullptr, &x });
    std::sort(old.begin(), old.end(), [](const Old & a, const Old & b) { return a.used < b.used; });
    const int64_t used = keep_free() + promised();
    int64_t room = free_memory().physical - used, lost = 0;
    if (room < need && seconds(dropped_) > 1) {   // N-gram 表のページは、読んだ分だけ溜まる (1トークン約16KB、最大11.5GB)。会話を捨てる前に手放す
        const auto t = dropped_ = Clock::now();   // 空くのを待つ間は 20 ms ごとに呼ばれるので、1秒に1回まで
        drop_file_pages();
        const int64_t now = free_memory().physical - used;
        if (now - room > 100 << 20) fprintf(stderr, "released %.1f GB of model file pages in %.0f ms\n", (now - room) / GB, seconds(t) * 1000);
        room = now;
    }
    size_t n = 0;
    for (; room < need && n < old.size(); n++) {
        room += old[n].bytes;
        lost += old[n].tokens;
    }
    if (room < need || lost > most) return false;
    for (size_t i = 0; i < n; i++) {
        if (old[i].slot) old[i].slot->clear();
        else old[i].shared->p.reset();
    }
    std::erase_if(shared_, [](const Shared & x) { return !x.p; });
    if (n)
        fprintf(stderr, "dropped %zu old conversations or shared starts (%lld tokens) to make room, %.1f GB free\n", n, (long long) lost,
            free_memory().physical / GB);
    return true;
}

// ---- 会話を選ぶ ----
// どこまで使い回せるか。そのまま続けられるなら今の位置、そうでなければ控えの位置
int Conversations::reusable(const Slot & s, const Job & j) {
    if (!s.st) return 0;
    const std::vector<int> & t = j.tok;
    const int size = (int) t.size(), n = std::min(s.st->pos, size);
    const int same = same_images(s.st->images, j.images, (int) (std::mismatch(t.begin(), t.begin() + n, s.st->tokens.begin()).first - t.begin()));
    if (same == s.st->pos && same < size) return same;
    int r = 0;
    for (const Mark & k : s.marks)
        if (k.pos <= same && k.pos < size) r = std::max(r, k.pos);
    return r;
}
// j の入力が、tok の先頭 n トークンで始まり、さらに続きがあるか
bool Conversations::starts_with(const Job & j, const std::vector<int> & tok, const std::vector<Image> & images, size_t n) {
    return n < j.tok.size() && std::equal(tok.begin(), tok.begin() + (ptrdiff_t) n, j.tok.begin()) && same_images(images, j.images, (int) n) == (int) n;
}
Conversations::Shared * Conversations::find_shared(const Job & j) {
    Shared * best = nullptr;
    for (Shared & x : shared_) {
        const Prefix & p = *x.p;
        if ((!best || p.tokens.size() > best->p->tokens.size()) && starts_with(j, p.tokens, p.images, p.tokens.size())) best = &x;
    }
    return best;
}
// 待つのは3つの場合。中止して送り直したとき (前の要求が会話を手放すまで。切断に気づくのが遅れるので、使用中の会話と同じ続きなら少しだけ様子を見る) と、
// 同じ出だしを他の会話が読んでいるとき (写しができるまで)。メモリが足りず、進行中の会話が終われば空くとき
Conversations::Slot & Conversations::choose(const Job & j, int & from, Hold & cpu) {
    const auto t0 = Clock::now();
    bool waiting = false;
    for (;;) {
        Slot * best = nullptr;
        from = 0;
        int soon = 0, maybe = 0;   // 待てば使える長さと、使えるかもしれない長さ
        for (Slot & s : slots_) {
            const int r = reusable(s, j);
            if (!s.by) {
                if (r > from) {
                    from = r;
                    best = &s;
                }
            } else if (s.by->cancel) soon = std::max(soon, r);
            else if (seconds(t0) < 0.5) maybe = std::max(maybe, r);
        }
        for (const Lead & l : leads_)
            if (!l.by->cancel && starts_with(j, l.by->tok, l.by->images, (size_t) l.n)) soon = std::max(soon, l.n);
        const Shared * b = find_shared(j);
        const int have = std::max(from, b ? (int) b->p->tokens.size() : 0);
        if (soon <= have && maybe < have + 256) {
            // 控えに戻ると、その先は消える。普通は質問の書き直しなので、それでよい。消える分が長く、使い回せる分より多いときだけ、出だしが同じ別の会話とみなす。
            // ただし、代わりに捨てる会話がこの会話自身なら、控えに戻るほうが得
            if (const int lost = best ? best->st->pos - from : 0; lost > from && lost > 4096 && from != best->marks.back().pos && &oldest() != best) {
                from = 0;
                best = nullptr;
            }
            Slot & s = best ? *best : oldest();
            const int64_t need = (goal(j) - from) * token_bytes() + (best ? FIXED : 2 * FIXED - held(s)) + (j.images.empty() || vision_ ? 0 : VISION);
            if (make_room(need, INT64_MAX, &s) || need <= SMALL) {
                try {   // 読み始めてから足りなくならないように、この要求が届く長さまで先に取る
                    if (best) rewind(s, from);
                    else from = begin(s, j);
                    s.st->room((int) std::min<int64_t>(goal(j), o_.ctx));
                } catch (const std::bad_alloc &) { throw NoMemory("not enough memory for this conversation"); }
                s.by = &j;
                return s;
            }
            if (std::none_of(slots_.begin(), slots_.end(), [](const Slot & x) { return x.by; })) {
                char why[160];
                snprintf(why, sizeof why, "not enough memory: this request needs %.1f GB and the PC has %.1f GB free (%.1f GB is kept free)", need / GB,
                    free_memory().physical / GB, o_.keep_free / 1024.0);
                throw NoMemory(why);
            }
            if (!waiting) fprintf(stderr, "waiting for memory: %.1f GB needed, %.1f GB free\n", need / GB, free_memory().physical / GB);
            waiting = true;   // 進行中の会話が終われば、捨てて空けられる
        }
        if (j.cancel) throw Cancelled();
        cpu.give();
        Sleep(20);
        cpu.take();
    }
}
// 新しい会話に使う場所: 空きか、一番長く使っていないもの。worker は会話と同じ数なので、使用中でないものが必ずある
Conversations::Slot & Conversations::oldest() {
    Slot * best = nullptr;
    for (Slot & s : slots_)
        if (!s.by && (!best || s.used < best->used)) best = &s;
    return *best;
}
// 会話を from の位置まで戻す
void Conversations::rewind(Slot & s, int from) {
    if (s.st->pos == from) return;
    m_.commit(*s.st);
    while (s.marks.back().pos > from) s.marks.pop_back();
    s.marks.back().restore(*s.st);
}
// 新しい会話を始める。出だしの写しがあれば、その続きから。どこまで読んであるかを返す
int Conversations::begin(Slot & s, const Job & j) {
    s.clear();
    s.st = std::make_unique<State>(o_.ctx, o_.kv);
    if (Shared * b = find_shared(j)) {
        b->used = clock_ + 1;
        b->p->load(*s.st);
    }
    return s.st->pos;
}
// 会話の出だしを写しておき、同じ出だしの新しい会話はそこから始める。長く使っていないものから捨てる
void Conversations::share(State & st) {
    if (!make_room(st.pos * token_bytes() + FIXED, 0)) return;   // 余裕があるときだけ
    m_.commit(st);
    shared_.push_back({ std::make_unique<Prefix>(st), clock_ });
    size_t total = 0;
    for (const Shared & x : shared_) total += x.p->bytes();
    while (shared_.size() > 1 && (shared_.size() > SHARE_MAX || total > SHARE_BYTES)) {
        const auto it = std::min_element(shared_.begin(), shared_.end() - 1, [](const Shared & a, const Shared & b) { return a.used < b.used; });
        total -= it->p->bytes();
        shared_.erase(it);
    }
    fprintf(stderr, "shared start: %d tokens, %zu kept, %.0f MB\n", st.pos, shared_.size(), total * 1e-6);
}
void Conversations::mark(Slot & s) {
    m_.commit(*s.st);
    s.marks.emplace_back(*s.st);
    if (s.marks.size() > MARKS) s.marks.pop_front();
}

// ---- 読む ----
const float * Conversations::read_all(Job & j, Slot & s, Hold & cpu) {
    State & st = *s.st;
    try {
        encode_images(j, st);
        for (const int n : j.shared)
            if (n - st.pos >= SHARE_MIN) {
                leads_.push_back({ &j, n });
                read(j, st, n, false, cpu);
                share(st);
                std::erase_if(leads_, [&](const Lead & l) { return l.by == &j; });
            }
        if (j.keep > st.pos) {
            read(j, st, j.keep, false, cpu);
            mark(s);
        }
        const float * logits = read(j, st, (int) j.tok.size(), true, cpu);
        for (Image & m : st.images) m.x.reset();
        return logits;
    } catch (const Cancelled &) {
        throw;   // 中止しただけなら、読んだところまでは正しい
    } catch (...) {
        s.clear();
        throw;
    }
}
// まだ読んでいない画像の埋め込みを計算する。画像用の重み (約0.5GB) は、初めて使うときに載せる
void Conversations::encode_images(Job & j, State & st) {
    for (size_t i = 0; i < j.images.size(); i++) {
        Image & m = j.images[i];
        if (m.end() <= st.pos) continue;
        const auto t = Clock::now();
        if (!vision_) vision_ = std::make_unique<Vision>(o_.mmproj);
        m.x = std::make_shared<const std::vector<float>>(vision_->encode(j.pixels[i], m_.pool(), [&] {
            if (j.cancel) throw Cancelled();
            cpu_.pass();
        }));
        fprintf(stderr, "image: %d x %d tokens in %.2f s\n", m.cols, m.rows, seconds(t));
    }
    st.images = j.images;
    j.pixels.clear();
}
// pos の後の n トークンをどちらで読むか。単独なら速いほう。他の会話が生成中なら、少し遅くても NPU で読んで CPU を空ける。
// NPU が使用中なら、待つ長さが自分の長さを超えないときだけ待つ (25万トークンを読み終えるのを待つと、1時間近くかかる)
bool Conversations::npu_is_better(int pos, int n) {
    if (npu_turn_.busy()) return n >= NPU_BUSY_MIN && npu_left_ <= n;
    if (cpu_.wanted() || generating()) return n >= o_.npu_min / 4;
    return n >= (pos >= DEEP ? std::max(DEEP_MIN, o_.npu_min) : o_.npu_min);
}
// 先頭から to トークンまで読む。CPU の番を持って呼び、持って戻る
const float * Conversations::read(Job & j, State & st, int to, bool logits, Hold & cpu) {
    const int n = to - (logits ? 1 : 0);   // 最後の1トークンは CPU で計算し、logits を得る
    while (st.pos < n) {
        const Run run = next_run(st.images, st.pos, n);   // 画像の部分は CPU だけで読む
        bool npu = npu_ && !run.image;   // 試すのは1回だけ
        const int start = st.pos;
        while (st.pos < run.to) {
            if (j.cancel) throw Cancelled();
            // CPU で読み始めた後も、他の会話が始まるなどして NPU のほうがよくなれば、残りを渡す。残りが短いときと、待つことになるときは CPU のまま
            const int left = run.to - st.pos;
            if (npu && (st.pos == start || (left >= o_.npu_min && !npu_turn_.busy())) && npu_is_better(st.pos, left)) {
                npu = false;
                read_npu(j, st, run.to, cpu);
                continue;
            }
            j.read = st.pos;
            m_.prefill(st, &j.tok[(size_t) st.pos], std::min(cpu_.wanted() ? 64 : 128, left), 128, false);
            cpu_.pass();
        }
    }
    j.read = to;
    return logits ? m_.prefill(st, &j.tok[(size_t) n], 1, 128) : nullptr;
}
// NPU を使う間は CPU の番を手放す。失敗しても st は変わらないので、その場合は CPU で読む
void Conversations::read_npu(Job & j, State & st, int n, Hold & cpu) {
    const int count = n - st.pos;
    struct Left {
        std::atomic<int64_t> & sum;
        int64_t n;
        void set(int64_t now) {
            sum -= n - now;
            n = now;
        }
        ~Left() { set(0); }
    } left{ npu_left_, count };
    npu_left_ += count;
    try {
        std::vector<float> hidden;
        cpu.give();
        {
            Hold npu(npu_turn_, &j.cancel);
            struct Due {
                std::atomic<int64_t> & v;
                ~Due() { v = 0; }
            } due{ npu_due_ };
            const int64_t need = npu_bytes(n);
            bool fits;
            {
                Hold c(cpu_);
                fits = make_room(need, count) && free_memory().commit > need + keep_free();   // 読み直しが増えるほどは捨てない
                if (fits) npu_due_ = need;
            }
            if (!fits) {
                const FreeMemory f = free_memory();
                fprintf(stderr, "no room for the NPU (%.1f GB needed, %.1f GB free, %.1f GB can be allocated), reading on the CPU\n", need / GB,
                    f.physical / GB, f.commit / GB);
                npu.give();
                cpu.take();
                return;
            }
            const auto progress = [&](int at) {
                npu_due_ = 0;   // 確保は終わった
                if (j.cancel) throw Cancelled();
                j.read = at;
                left.set(n - at);
            };
            m_.read_npu(st, *npu_, &j.tok[(size_t) st.pos], count, o_.draft ? &hidden : nullptr, progress, [&](const std::function<void()> & f) {
                Hold c(cpu_);
                f();
            });
        }
        cpu.take();
        j.by_npu += count;
        if (o_.draft) m_.warm_mtp(st, hidden.data(), (int) (hidden.size() / HCD), [&] { cpu_.pass(); });
    } catch (const std::exception & e) {   // 取り消し (Cancelled) は、そのまま上へ抜ける
        cpu.take();
        if (st.pos == n) throw;
        fprintf(stderr, "NPU failed (%s), reading on the CPU\n", e.what());
    }
}

// ---- 生成する ----
Model::SpecStats Conversations::generate(Job & j, State & st, const float * logits, ReplyWriter & out, Hold & cpu) {
    std::vector<float> masked;
    std::optional<Matcher> rule;
    if (j.grammar) rule.emplace(j.grammar, vocab_);
    size_t forced = 0;
    auto choose_word = [&](const float * x) {
        if (!out.thinking() && forced < j.force.size()) return j.force[forced++];
        // 違反する先読みは、ここで選んだ語と合わないので棄却される
        if (rule && !out.thinking() && !rule->free()) {
            Allowed ok(*rule);
            return j.greedy ? j.sampler.best(x, N_VOCAB, ok) : j.sampler(x, N_VOCAB, ok);
        }
        if (j.no_call) {   // 呼び出しの印だけを選べなくする
            masked.assign(x, x + N_VOCAB);
            masked[(size_t) marks_.call] = *std::min_element(x, x + N_VOCAB) - 100 * j.sampler.temperature;
            x = masked.data();
        }
        return j.greedy ? m_.argmax(x, N_VOCAB) : j.sampler(x, N_VOCAB);
    };
    std::function<int(const float *)> pick;   // 選んだ語は必ず確定する。空なら greedy
    if (!j.greedy || j.no_call || j.grammar || !j.force.empty())
        pick = [&](const float * x) {
            const int id = choose_word(x);
            if (rule && !out.thinking()) rule->advance(id);   // 思考の間は縛らない
            return id;
        };
    Model::Gen g = m_.start(st, logits, j.max_new, o_.draft, [&](int id) { return out.push(id); }, pick);
    cpu.give();
    {   // 生成中の会話に加え、終わるまで待つ
        std::unique_lock l(gen_mu_);
        gens_.push_back(&g);
        gen_added_.notify_all();
        gen_done_.wait(l, [&] { return std::find(gens_.begin(), gens_.end(), &g) == gens_.end(); });
        if (!g.done) throw std::runtime_error("generation failed: " + gen_error_);
    }
    cpu.take();
    return g.stats;
}
// 生成中の全会話を1回分ずつ進める。会話は途中で増減する
void Conversations::decode() {
    for (;;) {
        {
            std::unique_lock l(gen_mu_);
            gen_added_.wait(l, [&] { return quit_ || !gens_.empty(); });
            if (gens_.empty()) return;
        }
        Hold cpu(cpu_);
        for (;;) {
            std::vector<Model::Gen *> g;
            {
                std::lock_guard l(gen_mu_);
                g = gens_;
            }
            if (g.empty()) break;
            const int draft = g.size() > 2 ? std::min(o_.draft, 1) : o_.draft;   // 3本以上では、先読みは1個のほうが合計が速い
            for (Model::Gen * x : g) x->draft = draft;
            std::string error;
            try {
                m_.round(g.data(), (int) g.size());
            } catch (const std::exception & e) {
                error = e.what();
                fprintf(stderr, "generation failed: %s\n", e.what());
            }
            {
                std::lock_guard l(gen_mu_);
                if (!error.empty()) gen_error_ = error;
                std::erase_if(gens_, [&](Model::Gen * x) { return x->done || (!error.empty() && std::find(g.begin(), g.end(), x) != g.end()); });
            }
            gen_done_.notify_all();
            cpu_.pass();
        }
    }
}
}
