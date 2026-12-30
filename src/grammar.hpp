// 文法で縛った生成。JSON Schema とツールの定義 (strict) から、次に来てよいバイトを決める機械を作り、語を選ぶときの許可を答える。
//   Grammar : 要求ごとに1つ。規則の図 (バイトの範囲でつながる節と、規則の呼び出し)。作った後は変わらない
//   Vocab   : 全語のバイト列を木にしたもの。許可する語の一覧 (mask) を、途中まで同じ語をまとめて調べる
//   Matcher : 生成1本ごとの今の位置。位置は「節と戻り先の積み重ね」の集まりで、同じ集まりには同じ番号を付け、行き先を覚えておく
// 対応していない書き方は、無視せず Refused (400) にする。どの位置からも必ず終われる (終われない道は、図を作るときに除く)。
#pragma once
#include "chat.hpp"
#include <climits>
#include <map>
#include <memory>
#include <set>

namespace qwen4 {
class Grammar {
public:
    // schema が無く json が真なら、中身が自由な JSON のオブジェクト。calls: ツールを呼び出してよいか。縛るものが無ければ空を返す
    static std::shared_ptr<const Grammar> make(bool json, const Json * schema, const std::vector<Json> & tools, bool calls) {
        auto strict = [](const Json & t) {
            const Json * s = t.find("function")->find("strict");
            return s && s->kind == Json::BOOL && s->b;
        };
        const bool bind = calls && std::any_of(tools.begin(), tools.end(), strict);
        if (!json && !bind) return nullptr;
        std::shared_ptr<Grammar> g(new Grammar);
        g->calls = calls && !tools.empty();
        std::string where = "response_format";
        try {
            if (json) {
                g->root_ = schema;
                g->body = schema ? g->rule(*schema, "#") : g->any_object();
                g->finish(g->body);
            }
            if (bind) {
                g->tool_ = true;
                std::vector<std::pair<std::string, int>> names;
                const int loose = g->node();
                g->n_[(size_t) loose].loose = true;
                g->edge(loose, 0, 255, loose);
                g->jump(loose, POP);
                for (size_t i = 0; i < tools.size(); i++) {
                    const Json & f = *tools[i].find("function");
                    where = "tools[" + std::to_string(i) + "]";
                    names.emplace_back("\n<function=" + utf8_clean(f.find("name")->s) + ">\n", strict(tools[i]) ? g->arguments(f.find("parameters")) : loose);
                }
                where = "tools";
                g->call = g->lits(names);
                g->finish(g->call);
            }
        } catch (const Bad & b) { throw Refused{ 400, where + ": " + b.why, where, "" }; }
        g->root_ = nullptr;
        g->rules_.clear();
        return g;
    }
    int body = -1, call = -1;
    bool calls = false;   // body: 返答の文章の始まり、call: <tool_call> の後の始まり (-1 は縛らない)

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
    struct Bad {
        std::string why;
    };
    std::vector<Node> n_{ 1 };
    const Json * root_ = nullptr;
    bool tool_ = false;
    int deep_ = 0;   // n_[0] は規則の終わり。tool_: ツールの引数の中 (</parameter> という文字を書かせない)
    std::map<std::pair<const Json *, bool>, int> rules_;
    std::map<std::array<int, 4>, int> made_;
    Grammar() = default;

    // ---- 図の部品。どれも「この後に行く節」を受け取り、入り口の節を返す
    int node() {
        if (n_.size() > 400000) throw Bad{ "the schema is too large" };
        n_.emplace_back();
        return (int) n_.size() - 1;
    }
    void edge(int n, int lo, int hi, int to) { n_[(size_t) n].e.push_back({ (uint8_t) lo, (uint8_t) hi, to }); }
    void jump(int n, int to) { n_[(size_t) n].p.push_back({ Eps::JUMP, to, 0, 0 }); }
    void invoke(int n, int rule, int to) { n_[(size_t) n].p.push_back({ Eps::CALL, to, rule, 0 }); }
    int invoke(int rule, int to) {
        const int n = node();
        invoke(n, rule, to);
        return n;
    }
    int byte(char c, int to) {
        const int n = node();
        edge(n, (uint8_t) c, (uint8_t) c, to);
        return n;
    }
    int lit(std::string_view s, int to) {
        for (size_t i = s.size(); i--;) to = byte(s[i], to);
        return to;
    }
    int either(const std::vector<int> & v) {
        if (v.size() == 1) return v[0];
        const int n = node();
        for (int x : v) jump(n, x);
        return n;
    }
    // 決まった文字列のどれか。それぞれ別の行き先を持てる
    int lits(const std::vector<std::pair<std::string, int>> & v) {
        const int top = node();
        std::map<std::pair<int, uint8_t>, int> next;
        for (const auto & [s, to] : v) {
            int n = top;
            for (const char c : s) {
                int & x = next[{ n, (uint8_t) c }];
                if (!x) {
                    x = node();
                    edge(n, (uint8_t) c, (uint8_t) c, x);
                }
                n = x;
            }
            jump(n, to);
        }
        return top;
    }
    // to: 行き先。-1 は許可しない
    template <class F> void ascii(int n, int from, F to) {
        for (int b = from, e; b < 128; b = e) {
            const int t = to(b);
            for (e = b + 1; e < 128 && to(e) == t;) e++;
            if (t >= 0) edge(n, b, e - 1, t);
        }
    }
    // 2バイト以上の文字 (正しい UTF-8 だけ)
    void wide(int n, int to) {
        int & c1 = made_[{ 1, to, 0, 0 }];
        if (!c1) {
            const int a = node(), b = node(), c = node();
            edge(a, 0x80, 0xBF, to);
            edge(b, 0x80, 0xBF, a);
            edge(c, 0x80, 0xBF, b);
            c1 = a;
        }
        const int a = c1, b = a + 1, c = a + 2;
        int & s1 = made_[{ 2, to, 0, 0 }];
        if (!s1) {
            const int x[4] = { node(), node(), node(), node() };
            edge(x[0], 0xA0, 0xBF, a);
            edge(x[1], 0x80, 0x9F, a);
            edge(x[2], 0x90, 0xBF, b);
            edge(x[3], 0x80, 0x8F, b);
            s1 = x[0];
        }
        edge(n, 0xC2, 0xDF, a);
        edge(n, 0xE0, 0xE0, s1);
        edge(n, 0xE1, 0xEC, b);
        edge(n, 0xED, 0xED, s1 + 1);
        edge(n, 0xEE, 0xEF, b);
        edge(n, 0xF0, 0xF0, s1 + 2);
        edge(n, 0xF1, 0xF3, c);
        edge(n, 0xF4, 0xF4, s1 + 3);
    }
    // 空白は、無し、1個、改行と字下げのどれか。限りなく続けられないようにする
    int space(int to) {
        int & r = made_[{ 3, 0, 0, 0 }];
        if (!r) {
            const int in = node(), c = node(), s = node();
            jump(in, POP);
            n_[(size_t) in].p.push_back({ Eps::COUNT, c, 64, 0 });
            edge(c, ' ', ' ', in);
            edge(c, '\t', '\t', in);
            jump(s, POP);
            edge(s, ' ', ' ', POP);
            edge(s, '\n', '\n', in);
            r = s;
        }
        return invoke(r, to);
    }
    // 0〜most 桁
    int digits(int most, int to) {
        int n = to;
        while (most--) {
            const int m = node();
            jump(m, to);
            edge(m, '0', '9', n);
            n = m;
        }
        return n;
    }
    // 数えながら繰り返す節。more: もう1つ、done: 終わる
    void repeat(int n, int lo, int hi, int more, int done) {
        auto & p = n_[(size_t) n].p;
        if (lo <= 0 && hi < 0) {
            p.push_back({ Eps::JUMP, more, 0, 0 });
            p.push_back({ Eps::JUMP, done, 0, 0 });
            return;
        }
        if (hi) p.push_back({ Eps::COUNT, more, hi, lo });
        p.push_back({ Eps::CHECK, done, lo, 0 });
    }

    // ---- JSON の値
    int string(int lo, int hi) {
        int & made = made_[{ 4, lo, hi, tool_ }];
        if (made) return made;
        constexpr std::string_view END = "</parameter>";
        const int K = tool_ ? (int) END.size()
                            : 1;   // ツールの引数では、</parameter> と書くと引数がそこで切れるので、どこまで書いたかを覚えて止める (<\/parameter> とは書ける)
        std::vector<int> at;
        for (int k = 0; k < K; k++) at.push_back(node());
        const int esc = node(), close = byte('"', POP), h1 = node(), h2 = node(), h3 = node(), u = node(), d = node(), l1 = node(), l2 = node();
        auto hex = [&](int n, int to) {
            edge(n, '0', '9', to);
            edge(n, 'a', 'f', to);
            edge(n, 'A', 'F', to);
        };
        for (const char c : { '"', '\\', '/', 'b', 'f', 'n', 'r', 't' }) edge(esc, (uint8_t) c, (uint8_t) c, at[0]);
        edge(esc, 'u', 'u', u);
        hex(h1, at[0]);
        hex(h2, h1);
        hex(h3, h2);
        const int y = node(), z = node(), low = lit("\\u", z);
        edge(z, 'd', 'd', y);
        edge(z, 'D', 'D', y);
        edge(y, 'c', 'f', h2);
        edge(y, 'C', 'F', h2);
        hex(l1, low);
        hex(l2, l1);   // サロゲートは必ず組で書かせる
        edge(u, '0', '9', h3);
        for (const int o : { 0, 32 }) {
            edge(u, 'A' + o, 'C' + o, h3);
            edge(u, 'E' + o, 'F' + o, h3);
            edge(u, 'D' + o, 'D' + o, d);
            edge(d, 'A' + o, 'B' + o, l2);
        }
        edge(d, '0', '7', h2);
        edge(d, '8', '9', l2);
        for (int k = 0; k < K; k++) {
            const int n = node();
            repeat(at[(size_t) k], lo, hi, n, close);
            ascii(n, 32, [&](int b) {
                return b == '"' ? -1 : b == '\\' ? esc : !tool_ ? at[0] : b == END[(size_t) k] ? k + 1 < K ? at[(size_t) k + 1] : -1 : b == '<' ? at[1] : at[0];
            });
            wide(n, at[0]);
        }
        return made_[{ 4, lo, hi, tool_ }] = byte('"', at[0]);
    }
    int number(bool whole) {   // 桁数には上限を付ける (整数部と小数部は40桁、指数は2桁)
        int & made = made_[{ 5, whole, 0, 0 }];
        if (made) return made;
        int end = POP;
        if (!whole) {
            const int x = node(), s = node(), f = node(), g = node(), e = node();
            edge(x, '0', '9', digits(1, POP));
            jump(s, x);
            edge(s, '+', '+', x);
            edge(s, '-', '-', x);
            jump(e, POP);
            edge(e, 'e', 'e', s);
            edge(e, 'E', 'E', s);
            edge(f, '0', '9', digits(39, e));
            jump(g, e);
            edge(g, '.', '.', f);
            end = g;
        }
        const int a = node(), b = node();
        edge(a, '0', '0', end);
        edge(a, '1', '9', digits(39, end));
        jump(b, a);
        edge(b, '-', '-', a);
        return made_[{ 5, whole, 0, 0 }] = b;
    }
    int any() {
        int & made = made_[{ 6, tool_, 0, 0 }];
        if (made) return made;
        const int n = made = node();
        const int o = any_object(), a = node();
        jump(a, array(n, 0, -1, POP));
        for (const int r : { string(0, -1), number(false), o, a }) invoke(n, r, POP);
        jump(n, lits({ { "true", POP }, { "false", POP }, { "null", POP } }));
        return n;
    }
    int any_object() {
        int & made = made_[{ 7, tool_, 0, 0 }];
        if (made) return made;
        const int n = made = node();
        jump(n, table(any(), POP));
        return n;
    }
    int array(int item, int lo, int hi, int to) {
        const int first = node(), loop = node(), more = byte(',', space(invoke(item, loop))), end = space(byte(']', to));
        const bool count = lo > 1 || hi >= 0;
        if (!lo) edge(first, ']', ']', to);
        if (hi) {
            const int one = invoke(item, loop);
            n_[(size_t) first].p.push_back({ count ? Eps::COUNT : Eps::JUMP, one, hi, lo });
        }
        if (count) repeat(loop, lo, hi, more, end);
        else {
            jump(loop, more);
            jump(loop, end);
        }
        return byte('[', space(first));
    }
    int table(int value, int to) {   // 名前が自由なオブジェクト
        const int first = node(), loop = node(), item = invoke(string(0, -1), byte(':', blank(invoke(value, loop))));
        edge(first, '}', '}', to);
        jump(first, item);
        jump(loop, byte(',', space(item)));
        jump(loop, space(byte('}', to)));
        return byte('{', space(first));
    }
    int blank(int to) {
        const int n = node();
        jump(n, to);
        edge(n, ' ', ' ', to);
        return n;
    }

    // 10進の数。i は先頭の 0 が無く ("0" は別)、f は末尾の 0 が無い
    struct Dec {
        bool neg = false;
        std::string i = "0", f;
        bool zero() const { return i == "0" && f.empty(); }
        explicit Dec(const std::string & s) {
            size_t p = 0;
            if (s[0] == '-') {
                neg = true;
                p++;
            }
            const size_t e = std::min(s.find_first_of("eE"), s.size()), d = std::min(s.find('.'), e);
            std::string a = s.substr(p, d - p), b = d < e ? s.substr(d + 1, e - d - 1) : "";
            const int x = e < s.size() ? std::atoi(s.c_str() + e + 1) : 0;
            if (std::abs(x) > 400) throw Bad{ "a limit is too large or too precise: " + s };
            if (x > 0) {
                b.append((size_t) std::max(0, x - (int) b.size()), '0');
                a += b.substr(0, (size_t) x);
                b.erase(0, (size_t) x);
            } else if (x < 0) {
                a.insert(0, (size_t) std::max(0, -x - (int) a.size() + 1), '0');
                b.insert(0, a.substr(a.size() + (size_t) x));
                a.resize(a.size() + (size_t) x);
            }
            a.erase(0, std::min(a.find_first_not_of('0'), a.size()));
            while (!b.empty() && b.back() == '0') b.pop_back();
            if (a.size() > 30 || b.size() > 30) throw Bad{ "a limit is too large or too precise: " + s };
            i = a.empty() ? "0" : a;
            f = b;
            if (zero()) neg = false;
        }
        Dec() = default;
        void up() {
            size_t k = i.size();
            while (k && i[k - 1] == '9') i[--k] = '0';
            if (k) i[k - 1]++;
            else i.insert(0, "1");
            f.clear();
        }
        void down() {
            size_t k = i.size();
            while (i[k - 1] == '0') i[--k] = '9';
            i[k - 1]--;
            if (i.size() > 1 && i[0] == '0') i.erase(0, 1);
            f.clear();
        }
    };
    // open: その値は含まない
    struct Limit {
        bool on = false, open = false;
        Dec v;
    };
    // lo 以上 hi 以下の、符号の付かない数。上の桁から順に、まだ端の値と同じかどうかを覚えて進む。most: 小数の桁数の上限。15桁を超えて端に近づけると、読む側の double で端と同じ値になる
    struct Span {
        Grammar & g;
        const Limit lo, hi;
        const bool whole;
        const int to;
        const int most = (int) std::max({ 15 - (int) std::max(lo.v.i.size(), hi.v.i.size()), (int) lo.v.f.size(), (int) hi.v.f.size(), 1 });
        std::map<std::array<int, 4>, int> made{};
        int integer(int len, int pos, bool tl, bool th) {
            if (pos == len) return tail(tl, th);
            if (auto it = made.find({ len, pos, tl, th }); it != made.end()) return it->second;
            const int n = g.node();
            made[{ len, pos, tl, th }] = n;
            const char a = std::max(tl ? lo.v.i[(size_t) pos] : '0', !pos && len > 1 ? '1' : '0'), b = th ? hi.v.i[(size_t) pos] : '9';
            for (char c = a; c <= b; c++) {
                const int next = integer(len, pos + 1, tl && c == lo.v.i[(size_t) pos], th && c == b);
                g.edge(n, c, c, next);
            }
            return n;
        }
        int tail(bool tl, bool th) {
            const int n = g.node();
            if (whole) {
                g.jump(n, to);
                return n;
            }
            if ((!tl || (lo.v.f.empty() && !lo.open)) && (!th || !hi.v.f.empty() || !hi.open)) g.jump(n, to);
            g.edge(n, '.', '.', fraction(0, tl, th));
            return n;
        }
        int fraction(int k, bool tl, bool th) {
            if (auto it = made.find({ -1, k, tl, th }); it != made.end()) return it->second;
            const int n = g.node();
            made[{ -1, k, tl, th }] = n;
            auto digit = [&](const Limit & x) { return (size_t) k < x.v.f.size() ? x.v.f[(size_t) k] : '0'; };
            if (k && (!tl || ((size_t) k >= lo.v.f.size() && !lo.open)) && (!th || (size_t) k < hi.v.f.size() || !hi.open)) g.jump(n, to);
            if (k == most) return n;
            const char a = tl ? digit(lo) : '0', b = th ? digit(hi) : '9';
            for (char c = a; c <= b; c++) {
                const int next = fraction(k + 1, tl && c == a, th && c == b);
                g.edge(n, c, c, next);
            }
            return n;
        }
        int all() {
            std::vector<int> v;
            const int a = (int) lo.v.i.size(), b = hi.on ? (int) hi.v.i.size() : 40;
            for (int len = a; len <= b; len++) {
                const bool tl = len == a, th = hi.on && len == b;
                if (!(tl && th && lo.v.i > hi.v.i)) v.push_back(integer(len, 0, tl, th));
            }
            return v.empty() ? g.node() : g.either(v);
        }
    };
    int range(Limit lo, Limit hi, bool whole, int to) {
        if (whole)
            for (Limit * x : { &lo, &hi })
                if (x->on) {   // 整数だけのときは、端を内側の整数にそろえる
                    const bool low = x == &lo;
                    Dec & v = x->v;
                    const bool inside = low == v.neg;   // inside: 小数を切り捨てると範囲の内側に入る
                    if (!v.f.empty()) {
                        if (inside) v.f.clear();
                        else v.up();
                    } else if (x->open) {
                        if (v.zero()) {
                            v.i = "1";
                            v.neg = !low;
                        } else if (inside) v.down();
                        else v.up();
                    }
                    if (v.zero()) v.neg = false;
                    x->open = false;
                }
        std::vector<int> v;
        Limit none;
        auto flip = [](Limit x) {
            x.v.neg = false;
            return x;
        };
        if (!hi.on || !hi.v.neg) v.push_back(Span{ *this, lo.on && !lo.v.neg ? lo : none, hi, whole, to }.all());
        if (!lo.on || lo.v.neg)
            v.push_back(byte('-',
                Span{ *this,
                    hi.on && hi.v.neg ? flip(hi)
                        : whole       ? Limit{ true, false, Dec("1") }
                                      : Limit{ true, true, Dec() },
                    lo.on ? flip(lo) : none, whole, to }
                    .all()));   // 負の数。-0 は書かせない
        return either(v);
    }

    // ---- JSON Schema
    // find と違い、null も返す (const: null のため)
    static const Json * get(const Json & s, std::string_view key) {
        for (const auto & x : s.o)
            if (x.first == key) return &x.second;
        return nullptr;
    }
    static bool note(const std::string & k) {
        static const std::set<std::string> S{ "title", "description", "default", "examples", "$schema", "$id", "$comment", "$defs", "definitions", "deprecated",
            "readOnly", "writeOnly" };
        return S.count(k) > 0;
    }
    static void keywords(const Json & s, const std::string & path) {
        static const std::set<std::string> S{ "type", "enum", "const", "anyOf", "allOf", "$ref", "properties", "required", "additionalProperties", "items",
            "minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum" };
        if (s.kind != Json::OBJ) throw Bad{ path + ": a schema must be an object" };
        for (const auto & [k, x] : s.o)
            if (!note(k) && !S.count(k) && !((k == "uniqueItems" || k == "nullable") && x.kind == Json::BOOL && !x.b))
                throw Bad{ path + ": the keyword \"" + k + "\" is not supported" };
        for (const char * k : { "$ref", "anyOf", "allOf", "enum", "const" })
            if (get(s, k)) {
                const std::string_view key = k;
                for (const auto & y : s.o)
                    if (y.first != key && !note(y.first) && y.first != "uniqueItems" && y.first != "nullable"
                        && !(y.first == "type" && (key == "enum" || key == "const")))
                        throw Bad{ path + ": \"" + y.first + "\" next to \"" + k + "\" is not supported" };
            }
    }
    const Json & follow(const Json & ref, const std::string & path) const {
        if (ref.kind != Json::STR || (ref.s != "#" && !ref.s.starts_with("#/"))) throw Bad{ path + ": only $ref inside the same schema (#/...) is supported" };
        const Json * at = root_->follow(ref.s);
        if (!at) throw Bad{ path + ": cannot find " + ref.s };
        return *at;
    }
    static int length(const Json & s, const char * key, int none, const std::string & path) {
        const Json * x = get(s, key);
        if (!x) return none;
        if (x->kind != Json::NUM || x->n < 0 || x->n > 1e9 || x->n != std::floor(x->n)) throw Bad{ path + ": " + key + " must be a whole number, 0 or more" };
        return (int) x->n;
    }
    static std::vector<std::string> types(const Json & s, const std::string & path) {
        std::vector<std::string> v;
        const Json * x = get(s, "type");
        if (x && x->kind == Json::STR) return { x->s };
        if (x) {
            if (x->kind != Json::ARR || x->a.empty()) throw Bad{ path + ": type must be a name or a list of names" };
            for (const Json & y : x->a) v.push_back(y.s);
            return v;
        }
        // type が無いときは、使っている指定から決める
        auto has = [&](std::initializer_list<const char *> k) { return std::any_of(k.begin(), k.end(), [&](const char * y) { return get(s, y); }); };
        if (has({ "properties", "required", "additionalProperties" })) v.push_back("object");
        if (has({ "items", "minItems", "maxItems" })) v.push_back("array");
        if (has({ "minLength", "maxLength" })) v.push_back("string");
        if (has({ "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum" })) v.push_back("number");
        return v;
    }
    static bool is(const Json & v, const std::string & type) {
        switch (v.kind) {
        case Json::NUL: return type == "null";
        case Json::BOOL: return type == "boolean";
        case Json::NUM: return type == "number" || (type == "integer" && v.n == std::floor(v.n));
        case Json::STR: return type == "string";
        case Json::ARR: return type == "array";
        default: return type == "object";
        }
    }
    static std::vector<const Json *> choices(const Json & s, const std::string & path) {   // enum と const の値。type と合わないものは除く
        std::vector<const Json *> v;
        if (const Json * x = get(s, "const")) v.push_back(x);
        if (const Json * x = get(s, "enum")) {
            if (x->kind != Json::ARR || x->a.empty()) throw Bad{ path + ": enum must be a non-empty list" };
            for (const Json & y : x->a) v.push_back(&y);
        }
        if (get(s, "type")) {
            const auto t = types(s, path);
            std::erase_if(v, [&](const Json * y) { return std::none_of(t.begin(), t.end(), [&](const std::string & z) { return is(*y, z); }); });
        }
        if (v.empty()) throw Bad{ path + ": no value of enum fits the type" };
        return v;
    }
    std::string text(const Json & v, const std::string & path) const {
        std::string s = v.dump();
        if (tool_ && s.find("</parameter>") != std::string::npos) throw Bad{ path + ": </parameter> cannot be part of a tool argument" };
        return s;
    }
    int rule(const Json & s, const std::string & path) {
        int & r = rules_[{ &s, tool_ }];
        if (r) return r;
        if (++deep_ > 200) throw Bad{ path + ": the schema is nested too deeply" };
        const int n = r = node();
        const int in = value(s, path);
        jump(n, in);
        deep_--;
        return n;
    }
    int value(const Json & s, const std::string & path) {
        if (s.kind == Json::BOOL && s.b) return invoke(any(), POP);
        keywords(s, path);
        if (const Json * x = get(s, "$ref")) return invoke(rule(follow(*x, path), x->s), POP);
        for (const char * k : { "anyOf", "allOf" })
            if (const Json * x = get(s, k)) {
                if (x->kind != Json::ARR || x->a.empty() || (k[1] == 'l' && x->a.size() > 1))
                    throw Bad{ path + ": " + (k[1] == 'l' ? "allOf with more than one schema is not supported" : "anyOf must be a non-empty list") };
                const int n = node();
                for (size_t i = 0; i < x->a.size(); i++) {
                    const int r = rule(x->a[i], path + "/" + k + "/" + std::to_string(i));
                    invoke(n, r, POP);
                }
                return n;
            }
        if (get(s, "enum") || get(s, "const")) {
            std::vector<std::pair<std::string, int>> v;
            for (const Json * x : choices(s, path)) v.emplace_back(text(*x, path), POP);
            return lits(v);
        }
        const auto t = types(s, path);
        if (t.empty()) return invoke(any(), POP);
        std::vector<int> v;
        for (const auto & x : t) v.push_back(typed(x, s, path));
        return either(v);
    }
    int typed(const std::string & t, const Json & s, const std::string & path) {
        if (t == "null") return lit("null", POP);
        if (t == "boolean") return lits({ { "true", POP }, { "false", POP } });
        if (t == "string") {
            const auto [lo, hi] = lengths(s, "minLength", "maxLength", path);
            return invoke(string(lo, hi), POP);
        }
        if (t == "integer" || t == "number") {
            Limit lo, hi;
            for (const char * k : { "minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum" })
                if (const Json * x = get(s, k)) {
                    const std::string_view key = k;
                    Limit & l = key.ends_with("inimum") ? lo : hi;
                    if (x->kind != Json::NUM) throw Bad{ path + ": " + k + " must be a number" };
                    if (l.on) throw Bad{ path + ": two limits on the same side are not supported" };
                    l = { true, key[0] == 'e', Dec(x->s) };
                }
            return lo.on || hi.on ? range(lo, hi, t == "integer", POP) : invoke(number(t == "integer"), POP);
        }
        if (t == "array") {
            const auto [lo, hi] = lengths(s, "minItems", "maxItems", path);
            const Json * x = get(s, "items");
            return array(x ? rule(*x, path + "/items") : any(), lo, hi, POP);
        }
        if (t != "object") throw Bad{ path + ": unknown type \"" + t + "\"" };
        const auto [props, must] = members(s, path);
        const Json * more = get(s, "additionalProperties");
        if (props.empty())
            return !more || (more->kind == Json::BOOL && more->b) ? invoke(any_object(), POP)
                : more->kind == Json::BOOL                        ? byte('{', space(byte('}', POP)))
                                                                  : table(rule(*more, path + "/additionalProperties"), POP);
        if (more && more->kind != Json::BOOL)
            // true や指定なしのときは、定義した名前だけを書かせる (それも正しい値なので)
            throw Bad{ path + ": a schema for additionalProperties together with properties is not supported" };
        int now[2] = { byte('}', POP), space(byte('}', POP)) };   // [まだ1つも書いていない, 書いた]。名前は定義の順に書かせ、必須でないものは飛ばせる
        for (size_t i = props.size(); i--;) {
            const std::string key = text(name(*props[i].first), path) + ":";
            const int item = lit(key, blank(invoke(rule(*props[i].second, path + "/properties/" + *props[i].first), now[1]))), next = byte(',', space(item));
            if (must.count(*props[i].first)) now[0] = item, now[1] = next;
            else now[0] = either({ item, now[0] }), now[1] = either({ next, now[1] });
        }
        return byte('{', space(now[0]));
    }
    static Json name(const std::string & s) {
        Json j;
        j.kind = Json::STR;
        j.s = s;
        return j;
    }
    static std::pair<int, int> lengths(const Json & s, const char * a, const char * b, const std::string & path) {
        const int lo = length(s, a, 0, path), hi = length(s, b, -1, path);
        if (hi >= 0 && lo > hi) throw Bad{ path + ": " + a + " is larger than " + b };
        return { lo, hi };
    }
    static std::pair<std::vector<std::pair<const std::string *, const Json *>>, std::set<std::string>> members(const Json & s, const std::string & path) {
        const Json *p = get(s, "properties"), *r = get(s, "required");
        if (p && p->kind != Json::OBJ) throw Bad{ path + ": properties must be an object" };
        std::set<std::string> must;
        if (r) {
            if (r->kind != Json::ARR) throw Bad{ path + ": required must be a list" };
            for (const Json & x : r->a) {
                if (x.kind != Json::STR || !p || !get(*p, x.s)) throw Bad{ path + ": required names \"" + x.s + "\", which is not in properties" };
                must.insert(x.s);
            }
        }
        return { p ? p->items() : std::vector<std::pair<const std::string *, const Json *>>(), must };
    }

    // ---- ツールの引数。文字列は引用符なしでそのまま、ほかは JSON で書く。chat.hpp の read_call が、書いたとおりの値に読み戻せる書き方だけを許す
    static constexpr std::string_view CLOSE = "\n</parameter>\n";
    int arguments(const Json * s) {
        const int end = lit("</function>\n", POP);
        if (!s) return end;
        root_ = s;
        keywords(*s, "#");
        const Json *ty = get(*s, "type"), *more = get(*s, "additionalProperties");
        if (!ty || ty->s != "object") throw Bad{ "#: the parameters of a strict function must be of type object" };
        if (more && (more->kind != Json::BOOL || more->b)) throw Bad{ "#: additionalProperties must be false in a strict function" };
        const auto [props, must] = members(*s, "#");
        int now = end;
        for (size_t i = props.size(); i--;) {
            const std::string & k = *props[i].first;
            if (k.empty() || k.find_first_of("<>\r\n") != std::string::npos) throw Bad{ "#/properties: the name \"" + k + "\" cannot be used in a tool call" };
            const int item = lit("<parameter=" + k + ">\n", argument(*props[i].second, "#/properties/" + k, now));
            now = must.count(k) ? item : either({ item, now });
        }
        return now;
    }
    // type が空なら、s は決まった値
    struct Leaf {
        std::string type;
        const Json * s;
    };
    void leaves(const Json & s, const std::string & path, std::vector<Leaf> & out, int depth) const {
        if (depth > 8 || out.size() > 4096) throw Bad{ path + ": the choices are nested too deeply" };
        if (s.kind == Json::BOOL && s.b) {
            out.push_back({ "any", &s });
            return;
        }
        keywords(s, path);
        if (const Json * x = get(s, "$ref")) return leaves(follow(*x, path), x->s, out, depth + 1);
        for (const char * k : { "anyOf", "allOf" })
            if (const Json * x = get(s, k)) {
                for (const Json & y : x->a) leaves(y, path + "/" + k, out, depth + 1);
                return;
            }
        if (get(s, "enum") || get(s, "const")) {
            for (const Json * x : choices(s, path)) out.push_back({ "", x });
            return;
        }
        const auto t = types(s, path);
        if (t.empty()) out.push_back({ "any", &s });
        for (const auto & x : t) out.push_back({ x, &s });
    }
    int argument(const Json & s, const std::string & path, int to) {
        const int in = rule(s, path);
        std::vector<Leaf> v;
        leaves(s, path, v, 0);
        const unsigned kinds = schema_kinds(&s, *root_);
        constexpr unsigned STR = 1u << Json::STR, NUM = 1u << Json::NUM,
                           SAFE = STR | NUM | 1u << Json::BOOL | 1u << Json::NUL;   // 対応していない指定は、文字列の引数でも rule が断る
        if (v.size() == 1 && v[0].type == "any") return invoke(raw(0, -1), to);
        const bool open = std::any_of(v.begin(), v.end(), [](const Leaf & x) { return x.type == "string"; }),
                   words = std::any_of(v.begin(), v.end(), [](const Leaf & x) { return x.type.empty() && x.s->kind == Json::STR; });
        if (!open && !words && !(kinds & STR)) return invoke(in, lit(CLOSE, to));
        const Bad vague{ path
            + ": in a strict function, a parameter that can be free text cannot also be an integer, an array, an object or a limited value (null, boolean and "
              "number are fine)" };
        unsigned mine = 0;
        std::vector<int> ways;
        std::vector<std::pair<std::string, int>> fixed;
        for (const Leaf & x : v) {
            if (x.type.empty()) {
                const std::string t = x.s->kind == Json::STR ? x.s->s : x.s->dump();
                const Json back = read_value(t, kinds);
                if (back.kind != x.s->kind || back.dump(true) != x.s->dump(true) || t.find("</parameter>") != std::string::npos
                    || (!t.empty() && t.back() == '\r'))
                    throw Bad{ path + ": the value " + x.s->dump() + " cannot be told apart in a tool call" };
                if (open && x.s->kind != Json::STR && x.s->kind != Json::NUL) throw vague;
                mine |= 1u << x.s->kind;
                fixed.emplace_back(t + std::string(CLOSE), to);
                continue;
            }
            if (x.type == "string") {
                const auto [lo, hi] = lengths(*x.s, "minLength", "maxLength", path);
                ways.push_back(invoke(raw(lo, hi), to));
                mine |= STR;
                continue;
            }
            const bool limited = get(*x.s, "minimum") || get(*x.s, "maximum") || get(*x.s, "exclusiveMinimum") || get(*x.s, "exclusiveMaximum");
            if (x.type == "any" || (open && (x.type == "integer" || x.type == "array" || x.type == "object" || (x.type == "number" && limited)))) throw vague;
            mine |= x.type == "null"  ? 1u << Json::NUL
                : x.type == "boolean" ? 1u << Json::BOOL
                : x.type == "array"   ? 1u << Json::ARR
                : x.type == "object"  ? 1u << Json::OBJ
                                      : NUM;
            const int r = typed(x.type, *x.s, path);
            ways.push_back(invoke(r, lit(CLOSE, to)));
        }
        if (mine & ~kinds || (open && (mine != kinds || kinds & ~SAFE))) throw vague;
        if (!fixed.empty()) ways.push_back(lits(fixed));
        return either(ways);
    }
    // 引用符の無い文字列と、その終わりの印。値の中に </parameter> があってもよいが、read_call がそこで切ってしまう並び (</parameter> の後に次の引数や </function> が来る) と、終わりの印そのものは値に含めない
    int raw(int lo, int hi) {
        int & made = made_[{ 8, lo, hi, 0 }];
        if (made) return made;
        struct Step {
            int from;
            uint8_t lo, hi;
            int to;
        };
        enum { ALL, LINE, CR, SEEN, BAN, FREE };
        std::vector<Step> f{ { ALL, 0, 255, ALL }, { ALL, '\n', '\n', LINE }, { ALL, '\r', '\r', CR } };
        int last = FREE;   // 含めない並びを探す機械。LINE と CR は直前の文字が改行と復帰、SEEN は </parameter> の後の空白、BAN は見つかった
        auto word = [&](int from, std::string_view s, int to) {
            for (size_t i = 0; i < s.size(); i++) {
                const int n = i + 1 < s.size() ? last++ : to;
                f.push_back({ from, (uint8_t) s[i], (uint8_t) s[i], n });
                from = n;
            }
        };
        word(LINE, "</parameter>\n", BAN);
        word(ALL, "</parameter>", SEEN);
        word(SEEN, "<parameter=", BAN);
        word(SEEN, "</function>", BAN);
        for (const char c : { ' ', '\n', '\r', '\t' }) f.push_back({ SEEN, (uint8_t) c, (uint8_t) c, SEEN });
        std::map<std::set<int>, int> id{ { { ALL, LINE }, 0 } };
        std::vector<std::set<int>> sets{ { ALL, LINE } };
        std::vector<std::array<int, 129>> go;   // 集まりを1つの状態にまとめる。[128] は ASCII 以外の文字
        for (size_t q = 0; q < sets.size(); q++) {
            go.emplace_back();
            for (int b = 0; b < 129; b++) {
                std::set<int> n;
                for (const Step & x : f)
                    if (sets[q].count(x.from) && b >= x.lo && b <= x.hi) n.insert(x.to);
                if (n.count(BAN) || !b) {
                    go[q][(size_t) b] = -1;
                    continue;
                }
                const auto [it, fresh] = id.try_emplace(n, (int) sets.size());
                if (fresh) sets.push_back(n);
                go[q][(size_t) b] = it->second;
            }
        }
        const int close = lit(CLOSE, POP), bare = lit(CLOSE.substr(1), POP);
        std::vector<int> at, body;
        for (size_t q = 0; q < sets.size(); q++) {
            at.push_back(node());
            body.push_back(node());
        }
        // 改行を忘れて閉じても読める。直前が改行のときは、その改行が印の一部
        for (size_t q = 0; q < sets.size(); q++) {
            ascii(body[q], 0, [&](int b) {
                const int t = go[q][(size_t) b];
                return t < 0 ? -1 : at[(size_t) t];
            });
            wide(body[q], at[(size_t) go[q][128]]);
            std::vector<int> end;
            if (!sets[q].count(CR)) end.push_back(close);
            if (!sets[q].count(LINE)) end.push_back(bare);
            repeat(at[q], lo, hi, body[q], either(end));
        }
        const int in = node();
        repeat(in, lo, hi, body[0], either({ close, bare }));
        return made_[{ 8, lo, hi, 0 }] = in;
    }

    // ---- 仕上げ。終われない道に印を付け、何も書かずに回り続ける定義を断る
    // f(節) がどれも false を返すまで全部の節に繰り返す。長い文字列の節は番号の順か逆順につながっているので、向きを交互に変えると数回で済む
    template <class F> void settle(F f) {
        const size_t n = n_.size();
        for (bool go = true, back = false; go; back = !back) {
            go = false;
            for (size_t i = 0; i < n; i++) go |= f(back ? n - 1 - i : i);
        }
    }
    void finish(int start) {
        n_[POP].height = 0;
        settle([&](size_t i) {
            Node & n = n_[i];
            int h = n.height;
            for (const Edge & e : n.e) h = std::min(h, n_[(size_t) e.to].height);
            for (const Eps & p : n.p)
                h = std::min(h, p.op == Eps::CALL ? std::max(n_[(size_t) p.a].height + 1, n_[(size_t) p.to].height) : n_[(size_t) p.to].height);
            return std::exchange(n.height, h) != h;
        });
        if (n_[(size_t) start].height > MAX_DEPTH) throw Bad{ "no finite value satisfies the schema, or it is nested too deeply" };
        std::vector<char> empty(n_.size()), seen(n_.size());
        empty[POP] = 1;
        settle([&](size_t i) {
            const auto & p = n_[i].p;
            return !empty[i] && (empty[i] = std::any_of(p.begin(), p.end(), [&](const Eps & x) {
                return empty[(size_t) x.to] && (x.op != Eps::CALL || empty[(size_t) x.a]);
            }));
        });
        for (int r = 0; r < (int) n_.size(); r++) {   // 深さ優先でたどり、戻ってきたら回っている
            if (seen[(size_t) r]) continue;
            std::vector<std::pair<int, size_t>> st{ { r, 0 } };
            seen[(size_t) r] = 1;
            while (!st.empty()) {
                auto & [n, k] = st.back();
                const auto & p = n_[(size_t) n].p;
                if (k == p.size() * 2) {
                    seen[(size_t) n] = 2;
                    st.pop_back();
                    continue;
                }
                const Eps & x = p[k / 2];
                const bool second = k++ & 1;
                const int to = second ? x.op == Eps::CALL ? x.a : -1 : x.op != Eps::CALL || empty[(size_t) x.a] ? x.to : -1;
                if (to < 0) continue;
                if (seen[(size_t) to] == 1) throw Bad{ "a $ref leads back to itself without any value in between" };
                if (!seen[(size_t) to]) {
                    seen[(size_t) to] = 1;
                    st.emplace_back(to, 0);
                }
            }
        }
    }
};

// 全語のバイト列を、途中まで同じものをまとめて並べた木。順に読み、合わない枝は skip まで飛ばす
class Vocab {
public:
    explicit Vocab(const Tokenizer & t) : text(t) {
        std::vector<int> v;
        t.encode_format("<tool_call></tool_call>", v);
        if (v.size() != 2) throw std::runtime_error("control tokens are missing");
        call = v[0];
        call_end = v[1];
        std::vector<int> id;
        for (int i = 0; i < SIZE; i++)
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
    static constexpr int SIZE = 248320;
    static bool ends(int id) { return id == 248046 || id == 248044; }   // qwen4.hpp の is_end と同じ
    bool usable(int id) const { return id < 248044 && !text.bytes(id).empty(); }   // 248044 からは制御トークン
    struct Node {
        int skip, id;
        uint16_t depth;
        uint8_t byte;
    };
    std::vector<Node> node;
    size_t deep = 0;
    int call = 0, call_end = 0;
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
        if (Vocab::ends(id)) return !in_call_ && done(at_);
        if (id == v_.call) return !in_call_ && calls_;
        if (id == v_.call_end) return in_call_ && done(at_);
        return v_.usable(id) && run(at_, v_.text.bytes(id));
    }
    // 確定した語で進む
    void advance(int id) {
        if (!allow(id)) throw std::runtime_error("the grammar does not allow token " + std::to_string(id));
        if (id == v_.call && !in_call_) {
            if (g_->calls) {
                in_call_ = true;
                free_ = g_->call < 0;
                if (!free_) at_ = open(g_->call);
            }
        } else if (id == v_.call_end) {
            if (in_call_) {
                in_call_ = false;
                free_ = g_->body < 0;
                at_ = open(Grammar::POP);
                calls_ = true;
            }
        }   // 呼び出しの後は、次の呼び出しか終わりだけ
        else if (!free_ && !Vocab::ends(id)) {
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
        m.assign(Vocab::SIZE / 64, 0);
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
        for (const int id : { 248044, 248046, v_.call, v_.call_end })
            if (allow(id)) set(id);
        if (masks_.size() > 64) {
            auto keep = std::move(m);
            masks_.clear();
            return masks_[key] = std::move(keep);
        }
        return m;
    }
    bool known() const { return masks_.count({ at_, in_call_, calls_ }) > 0; }
    size_t states() const { return sets_.size(); }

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
    std::vector<std::vector<int>> sets_;
    std::unordered_map<std::vector<int>, int, Hash> set_id_;
    std::vector<int> go_;
    std::map<std::array<int, 3>, std::vector<uint64_t>> masks_;   // sets_[0] は「行き止まり」。go_[状態 * 256 + バイト]: 行き先 (-1 はまだ調べていない)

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
