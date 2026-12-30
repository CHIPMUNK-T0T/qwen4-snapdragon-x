// 文法で縛った生成。JSON Schema とツールの定義 (strict) から、次に来てよいバイトを決める機械を作り、語を選ぶときの許可を答える。
//   Grammar : 要求ごとに1つ。規則の図 (バイトの範囲でつながる節と、規則の呼び出し)。作った後は変わらない
//   Vocab   : 全語のバイト列を木にしたもの。許可する語の一覧 (mask) を、途中まで同じ語をまとめて調べる
//   Matcher : 生成1本ごとの今の位置。位置は「節と戻り先の積み重ね」の集まりで、同じ集まりには同じ番号を付け、行き先を覚えておく
// 対応していない書き方は、無視せず Refused (400) にする。どの位置からも必ず終われる (終われない道は、図を作るときに除く)。
#pragma once
#include "json.hpp"
#include "tokenizer.hpp"
#include <array>
#include <climits>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {
class Grammar {
public:
    // schema が無く json が真なら、中身が自由な JSON のオブジェクト。calls: ツールを呼び出してよいか。縛るものが無ければ空を返す
    static std::shared_ptr<const Grammar> make(bool json, const Json * schema, const std::vector<Json> & tools, bool calls);
    int body = -1, call = -1;   // body: 返答の文章の始まり、call: <tool_call> の後の始まり (-1 は縛らない)
    bool calls = false;
    static constexpr int POP = 0, MAX_DEPTH = 60, NEVER = INT_MAX / 4;   // MAX_DEPTH: 入れ子の上限。Json::parse の上限 (64) より浅くする
    struct Edge {
        uint8_t lo, hi;
        int to;
    };
    // CALL: 規則 a を済ませてから to。COUNT: 回数が a 未満なら1つ増やす (a < 0 は上限なし。b まで数えれば十分)。CHECK: 回数が a 以上なら進む
    struct Eps {
        enum Op { JUMP, CALL, COUNT, CHECK } op;
        int to, a, b;
    };
    // height: ここから規則の終わりまでに、あと何段の入れ子が要るか。loose: ここから先は縛らない
    struct Node {
        std::vector<Edge> e;
        std::vector<Eps> p;
        int height = NEVER;
        bool loose = false;
    };
    const Node & at(int i) const { return n_[(size_t) i]; }
    size_t size() const { return n_.size(); }

private:
    class Builder;   // grammar.cpp
    Grammar() = default;
    std::vector<Node> n_{ 1 };   // n_[0] は規則の終わり (POP)
};

// 全語のバイト列を、途中まで同じものをまとめて並べた木。順に読み、合わない枝は skip まで飛ばす
class Vocab {
public:
    explicit Vocab(const Tokenizer & t) : text(t) {
        std::vector<int> id;
        for (int i = 0; i < N_VOCAB; i++)
            if (usable(i)) id.push_back(i);
        std::sort(id.begin(), id.end(), [&](int a, int b) { return t.bytes(a) != t.bytes(b) ? t.bytes(a) < t.bytes(b) : a < b; });
        std::vector<int> open;
        std::string_view last;
        bool any = false;
        for (const int i : id) {
            const std::string_view s = t.bytes(i);
            if (any && s == last) throw std::runtime_error("two tokens have the same text");
            any = true;
            const size_t c = (size_t) (std::mismatch(s.begin(), s.end(), last.begin(), last.end()).first - s.begin());
            while (open.size() > c) {
                node[(size_t) open.back()].skip = (int) node.size();
                open.pop_back();
            }
            for (size_t k = c; k < s.size(); k++) {
                open.push_back((int) node.size());
                node.push_back({ 0, k + 1 == s.size() ? i : -1, (uint16_t) k, (uint8_t) s[k] });
            }
            last = s;
            deep = std::max(deep, s.size());
        }
        for (const int n : open) node[(size_t) n].skip = (int) node.size();
    }
    bool usable(int id) const { return id < N_TEXT && !text.bytes(id).empty(); }
    struct Node {
        int skip, id;
        uint16_t depth;
        uint8_t byte;
    };
    std::vector<Node> node;
    size_t deep = 0;
    const Tokenizer & text;
};

class Matcher {
public:
    Matcher(std::shared_ptr<const Grammar> g, const Vocab & v) : g_(std::move(g)), v_(v) {
        reset();
        if (g_->body >= 0) {
            free_ = false;
            at_ = open(g_->body);
        }
        calls_ = g_->calls;
    }
    bool free() const { return free_; }   // 今は何でも書ける (許可を調べなくてよい)
    // 次にこの語を書いてよいか
    bool allow(int id) {
        if (free_) return true;
        if (is_end(id)) return !in_call_ && done(at_);
        if (id == TOOL_CALL) return !in_call_ && calls_;
        if (id == TOOL_CALL_END) return in_call_ && done(at_);
        return v_.usable(id) && run(at_, v_.text.bytes(id));
    }
    // 確定した語で進む
    void advance(int id) {
        if (!allow(id)) throw std::runtime_error("the grammar does not allow token " + std::to_string(id));
        if (id == TOOL_CALL && !in_call_) {
            if (g_->calls) {
                in_call_ = true;
                free_ = g_->call < 0;
                if (!free_) at_ = open(g_->call);
            }
        } else if (id == TOOL_CALL_END) {
            if (in_call_) {
                in_call_ = false;
                free_ = g_->body < 0;
                at_ = open(Grammar::POP);
                calls_ = true;
            }
        }   // 呼び出しの後は、次の呼び出しか終わりだけ
        else if (!free_ && !is_end(id)) {
            at_ = run(at_, v_.text.bytes(id));
            calls_ = false;
            for (const int c : sets_[(size_t) at_]) free_ = free_ || g_->at(cells_[(size_t) c].node).loose;
        }
        if (sets_.size() > 16384 || cells_.size() > 1 << 20) shrink();
    }
    // 書いてよい語の一覧 (1語1ビット)。同じ位置のものは覚えておく
    const std::vector<uint64_t> & mask() {
        const std::array<int, 3> key{ free_ ? -1 : at_, in_call_, calls_ };
        auto & m = masks_[key];
        if (!m.empty()) return m;
        m.assign(N_VOCAB / 64, 0);
        if (free_) {
            std::fill(m.begin(), m.end(), ~0ull);
            return m;
        }
        auto set = [&](int id) { m[(size_t) id / 64] |= 1ull << id % 64; };
        std::vector<int> st(v_.deep + 1);
        st[0] = at_;
        const int n = (int) v_.node.size();
        for (int i = 0; i < n;) {
            const Vocab::Node & x = v_.node[(size_t) i];
            const int s = next(st[x.depth], x.byte);
            if (!s) {
                i = x.skip;
                continue;
            }
            st[x.depth + 1u] = s;
            if (x.id >= 0) set(x.id);
            i++;
        }
        for (const int id : { END_OF_TEXT, IM_END, TOOL_CALL, TOOL_CALL_END })
            if (allow(id)) set(id);
        if (masks_.size() > 64) {
            auto keep = std::move(m);
            masks_.clear();
            return masks_[key] = std::move(keep);
        }
        return m;
    }
    bool known() const { return masks_.count({ at_, in_call_, calls_ }) > 0; }
    size_t states() const { return sets_.size(); }   // 試験用

private:
    // 今いる節 (up から先は、戻り先の節)。count は繰り返しの回数
    struct Cell {
        int node, count, up, depth;
    };
    struct Hash {
        size_t operator()(const std::array<int, 3> & k) const {
            uint64_t h = 0;
            for (int x : k) h = (h ^ (uint32_t) x) * 0x9E3779B97F4A7C15ull, h ^= h >> 32;
            return (size_t) h;
        }
        size_t operator()(const std::vector<int> & k) const {
            uint64_t h = k.size();
            for (int x : k) h = (h ^ (uint32_t) x) * 0x9E3779B97F4A7C15ull, h ^= h >> 32;
            return (size_t) h;
        }
    };
    std::shared_ptr<const Grammar> g_;
    const Vocab & v_;
    bool free_ = true, in_call_ = false, calls_ = false;
    int at_ = 0;
    std::vector<Cell> cells_;
    std::vector<unsigned> mark_;
    unsigned epoch_ = 0;
    size_t left_ = 0;   // この1バイトで、あといくつの節を調べてよいか
    std::unordered_map<std::array<int, 3>, int, Hash> cell_id_;
    std::vector<int> out_;
    std::vector<Cell> todo_;
    std::vector<std::vector<int>> sets_;   // sets_[0] は「行き止まり」
    std::unordered_map<std::vector<int>, int, Hash> set_id_;
    std::vector<int> go_;   // go_[状態 * 256 + バイト]: 行き先 (-1 はまだ調べていない)
    std::map<std::array<int, 3>, std::vector<uint64_t>> masks_;

    // cells_[0] は「終わってよい」
    void reset() {
        cells_.clear();
        mark_.clear();
        cell_id_.clear();
        sets_.clear();
        set_id_.clear();
        go_.clear();
        masks_.clear();
        epoch_ = 0;
        cell(Grammar::POP, 0, -1, 0);
        out_.clear();
        state();
    }
    int cell(int node, int count, int up, int depth) {
        const auto [it, fresh] = cell_id_.try_emplace({ node, count, up }, (int) cells_.size());
        if (fresh) {
            cells_.push_back({ node, count, up, depth });
            mark_.push_back(0);
        }
        return it->second;
    }
    int state() {
        std::sort(out_.begin(), out_.end());
        const auto [it, fresh] = set_id_.try_emplace(out_, (int) sets_.size());
        if (fresh) {
            sets_.push_back(out_);
            go_.resize(go_.size() + 256, out_.empty() ? 0 : -1);
        }
        return it->second;
    }
    bool done(int s) const { return !sets_[(size_t) s].empty() && sets_[(size_t) s][0] == 0; }
    // あいまいな再帰 (同じ並びを何通りにも読める schema) では、戻り先の組み合わせが1文字ごとに倍になるので、1バイトで調べる節の数を限る。
    // 残した節からは必ず終われるので、行き止まりにはならない。あいまいでなければ、1つの節は1回しか調べないので届かない
    void restart() {
        epoch_++;
        out_.clear();
        left_ = g_->size() + 4096;
    }
    int open(int node) {
        restart();
        reach(node, 0, -1, 0);
        return state();
    }
    // バイトを読まずに行ける節をすべて集める
    void reach(int node, int count, int up, int depth) {
        todo_.push_back({ node, count, up, depth });
        while (!todo_.empty()) {
            Cell c = todo_.back();
            todo_.pop_back();
            while (c.node == Grammar::POP && c.up >= 0) c = cells_[(size_t) c.up];   // 規則の終わりなら、戻り先へ
            if (c.depth + g_->at(c.node).height > Grammar::MAX_DEPTH) continue;
            const int me = cell(c.node, c.count, c.up, c.depth);
            if (mark_[(size_t) me] == epoch_) continue;
            if (!left_) return todo_.clear();
            left_--;
            mark_[(size_t) me] = epoch_;
            const Grammar::Node & n = g_->at(c.node);
            if (!n.e.empty() || !me) out_.push_back(me);
            for (const auto & p : n.p) switch (p.op) {
                case Grammar::Eps::JUMP: todo_.push_back({ p.to, c.count, c.up, c.depth }); break;
                case Grammar::Eps::CALL:
                    if (c.depth + g_->at(p.to).height <= Grammar::MAX_DEPTH) todo_.push_back({ p.a, 0, cell(p.to, c.count, c.up, c.depth), c.depth + 1 });
                    break;
                case Grammar::Eps::COUNT:
                    if (p.a < 0 || c.count < p.a) todo_.push_back({ p.to, p.a < 0 ? std::min(c.count + 1, p.b) : c.count + 1, c.up, c.depth });
                    break;
                case Grammar::Eps::CHECK:
                    if (c.count >= p.a) todo_.push_back({ p.to, 0, c.up, c.depth });
                    break;
                }
        }
    }
    int next(int s, uint8_t b) {
        const int t = go_[(size_t) s * 256 + b];
        if (t >= 0) return t;
        restart();
        for (size_t i = 0; i < sets_[(size_t) s].size(); i++) {
            const Cell c = cells_[(size_t) sets_[(size_t) s][i]];
            for (const auto & e : g_->at(c.node).e)
                if (b >= e.lo && b <= e.hi) reach(e.to, c.count, c.up, c.depth);
        }
        const int r = state();
        go_[(size_t) s * 256 + b] = r;
        return r;
    }
    int run(int s, const std::string & b) {
        for (const char c : b)
            if (!(s = next(s, (uint8_t) c))) return 0;
        return s;
    }
    // 覚えた状態が増えすぎたら、今の位置だけを残して作り直す
    void shrink() {
        const std::vector<Cell> old = std::move(cells_);
        const std::vector<int> now = sets_[(size_t) at_];
        reset();
        std::unordered_map<int, int> to{ { 0, 0 } };
        auto move = [&](auto & self, int c) -> int {
            if (c < 0) return c;
            if (auto it = to.find(c); it != to.end()) return it->second;
            const Cell x = old[(size_t) c];
            const int up = self(self, x.up), n = cell(x.node, x.count, up, x.depth);
            to[c] = n;
            return n;
        };
        out_.clear();
        std::vector<int> v;
        for (int c : now) v.push_back(move(move, c));
        out_ = v;
        at_ = state();
    }
};

// Sampler に渡す「この語を選んでよいか」。普通は上位の語だけを1つずつ調べれば足りる。許可される語が見つからないときは、一覧を作る
class Allowed {
public:
    explicit Allowed(Matcher & m) : m_(m) {
        if (m.known()) list();
    }
    bool operator()(int id) {
        if (!bits_ && ++tries_ > 1000) list();
        return bits_ ? bits_[id / 64] >> id % 64 & 1 : m_.allow(id);
    }
    bool block(int i) const { return !bits_ || (bits_[i / 64] >> i % 64 & 0xFFFF); }   // i からの16語に、許可される語があるか
private:
    void list() { bits_ = m_.mask().data(); }
    Matcher & m_;
    const uint64_t * bits_ = nullptr;
    int tries_ = 0;
};
}
