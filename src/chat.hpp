// OpenAI の messages と tools を、公式 (encoding_qwen4.py) と同じ番号の列にする。モデルが書いたツール呼び出しを読み取る
#pragma once
#include "json.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <deque>
#include <functional>
#include <mutex>
#include <numeric>
#include <unordered_map>

namespace qwen4 {
// 要求が受け付けられない
struct Refused {
    int status;
    std::string message, param, code;
};
// args は OBJ。raw: 壊れた呼び出しを、アプリが履歴として送り返してきたときの、モデルが書いた元の文章
struct Call {
    std::string name;
    Json args;
    std::string raw;
};
struct Reply {
    std::string thought, text;
    std::vector<Call> calls;
};

// 自分が生成した返答の、内容 → 元の番号の列。内容から作り直すと切り方が変わり、保持した会話と合わなくなることがある
// 公式の書式で違いにならないもの (前後の空白) と、アプリが書き直すことのあるもの (引数の順や数の書き方) は区別しない
class Replies {
public:
    void add(const Reply & r, std::vector<int> body) {
        const std::string k = key(r);
        std::lock_guard l(mu_);
        if (!m_.count(k)) order_.push_back(k);
        m_[k] = std::move(body);
        if (order_.size() > 1024) {
            m_.erase(order_.front());
            order_.pop_front();
        }
    }
    bool get(const Reply & r, std::vector<int> & body) const {
        const std::string k = key(r);
        std::lock_guard l(mu_);
        const auto it = m_.find(k);
        if (it == m_.end()) return false;
        body = it->second;
        return true;
    }
    // 途中まで送った後で壊れた呼び出しの、送った引数 → モデルが書いた文章。JSON として読めないので、アプリが履歴に入れて送り返してきたときは、これで元に戻す
    void add_broken(const std::string & sent, std::string raw) {
        std::lock_guard l(mu_);
        broken_.emplace_back(sent, std::move(raw));
        if (broken_.size() > 64) broken_.pop_front();
    }
    bool get_broken(const std::string & sent, std::string & raw) const {
        std::lock_guard l(mu_);
        for (const auto & [k, x] : broken_)
            if (k == sent) {
                raw = x;
                return true;
            }
        return false;
    }

private:
    static std::string key(const Reply & r) {
        std::string k;
        auto put = [&](std::string_view s) {
            k += std::to_string(s.size()) + ":";
            k += s;
        };
        put(ChatFormat::strip(r.thought));
        put(ChatFormat::strip(r.text));
        for (const Call & c : r.calls) {
            put(c.name);
            put(c.args.dump(true));
        }
        return k;
    }
    mutable std::mutex mu_;
    std::unordered_map<std::string, std::vector<int>> m_;
    std::deque<std::string> order_;
    std::deque<std::pair<std::string, std::string>> broken_;
};

// 要求の tools を公式と同じ形 {"type": "function", "function": {...}} にそろえる
inline std::vector<Json> read_tools(const Json * list) {
    std::vector<Json> out;
    if (!list) return out;
    if (list->kind != Json::ARR) throw Refused{ 400, "tools must be an array", "tools", "" };
    for (size_t i = 0; i < list->a.size(); i++) {
        const Json & t = list->a[i];
        const std::string at = "tools[" + std::to_string(i) + "]";
        const Json *ty = t.find("type"), *fn = t.find("function");
        if (t.kind != Json::OBJ || (ty && ty->s != "function")) throw Refused{ 400, at + ": only tools of type function are supported", at, "" };
        const Json & f = fn ? *fn : t;
        const Json * name = f.find("name");
        if (!name || name->kind != Json::STR || name->s.empty() || name->s.find_first_of("<>\r\n") != std::string::npos)
            throw Refused{ 400, at + ": the function needs a valid name", at, "" };
        if (const Json * x = f.find("strict"); x && x->kind != Json::BOOL) throw Refused{ 400, at + ": strict must be true or false", at, "" };
        if (ty && fn) {
            out.push_back(t);
            continue;
        }
        Json w;
        w.kind = Json::OBJ;
        Json s;
        s.kind = Json::STR;
        s.s = "function";
        w.o.emplace_back("type", s);
        w.o.emplace_back("function", f);
        out.push_back(w);
    }
    return out;
}

// 画像を1つ受け取り、そのトークン数を返す。引数: content の要素、場所の名前、先頭の <|image_pad|> の列
using TakeImage = std::function<int(const Json &, const std::string &, int)>;
// messages を番号の列にする。返答の書き出し (reply) は付けない。返すのは、他の会話と共通になりやすい出だしの長さ: ツールの定義の終わりと、先頭の system 文の終わり
inline std::vector<int> write_messages(const ChatFormat & f, const Tokenizer & t, const Json * ms, const std::vector<Json> & tools, const Replies * replies,
    std::vector<int> & o, const TakeImage & image = {}) {
    auto bad = [](const std::string & m, const std::string & p) -> Refused { return { 400, m, p, "" }; };
    if (!ms || ms->kind != Json::ARR || ms->a.empty()) throw bad("messages must be a non-empty array", "messages");
    std::vector<std::string> spec;
    for (const Json & x : tools) spec.push_back(x.dump());
    f.begin(o, spec);
    std::vector<int> shared{ (int) o.size() };
    bool lead = true;
    auto role = [](const Json & m) -> std::string {
        const Json * r = m.find("role");
        return !r ? "" : r->s == "developer" ? "system" : r->s;
    };
    auto list = [](const Json & m) -> const std::vector<Json> * {
        const Json * c = m.find("tool_calls");
        return c && c->kind == Json::ARR ? &c->a : nullptr;
    };
    // ツールの結果は、呼び出した順に並べ直す (アプリは終わった順に返すことがある)。対応の分からないものが1つでもあれば、その並びはそのまま
    const size_t n = ms->a.size();
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), (size_t) 0);
    std::unordered_map<std::string, size_t> ids;
    for (size_t i = 0; i < n;) {
        const Json & m = ms->a[i];
        const std::string r = role(m);
        if (r == "assistant") {
            ids.clear();
            if (const auto * c = list(m))
                for (size_t k = 0; k < c->size(); k++)
                    if (const Json * id = (*c)[k].find("id")) ids.try_emplace(id->s, k);
        }
        if (r != "tool") {
            i++;
            continue;
        }
        size_t e = i;
        bool known = true;
        std::vector<std::pair<size_t, size_t>> run;
        for (; e < n && role(ms->a[e]) == "tool"; e++) {
            const Json * id = ms->a[e].find("tool_call_id");
            const auto it = id ? ids.find(id->s) : ids.end();
            if (it == ids.end()) known = false;
            else run.emplace_back(it->second, e);
        }
        if (known) {
            std::sort(run.begin(), run.end());
            for (size_t k = i; k < e; k++) order[k] = run[k - i].second;
        }
        i = e;
    }
    for (const size_t i : order) {
        if (lead && role(ms->a[i]) != "system") {
            lead = false;
            if (shared[0] != (int) o.size()) shared.push_back((int) o.size());
        }
        const Json & m = ms->a[i];
        const std::string at = "messages[" + std::to_string(i) + "]", r = role(m);
        if (r != "system" && r != "user" && r != "assistant" && r != "tool")
            throw bad(at + ": role must be system, developer, user, assistant or tool", at + ".role");
        std::vector<std::pair<size_t, const Json *>> pics;   // 画像と、その前にある要素の数
        auto parts = [&](const char * k) {
            std::vector<std::string> v;
            const Json * x = m.find(k);
            if (!x) return v;
            if (x->kind == Json::STR) v.push_back(x->s);
            else if (x->kind != Json::ARR) throw bad(at + ": content must be text", at);
            else
                for (const Json & p : x->a) {
                    const Json *ty = p.find("type"), *tx = p.find("text");
                    if (image && ty && ty->s == "image_url" && r != "assistant") {
                        pics.emplace_back(v.size(), &p);
                        continue;
                    }
                    if (!ty || ty->s != "text" || !tx || tx->kind != Json::STR) throw bad(at + ": only text content is supported", at);
                    v.push_back(tx->s);
                }
            return v;
        };
        const std::vector<std::string> v = parts("content");
        if (r != "assistant") {
            if (!m.find("content") && r != "tool") throw bad(at + ": content is missing", at);
            f.open(r.c_str(), o);
            auto pic = pics.begin();
            for (size_t k = 0; k <= v.size(); k++) {
                for (; pic != pics.end() && pic->first == k; ++pic) {
                    t.encode_format("<|vision_start|><|image_pad|>", o);
                    const int c = image(*pic->second, at, (int) o.size() - 1);
                    o.insert(o.end(), (size_t) c - 1, o.back());
                    t.encode_format("<|vision_end|>", o);
                }
                if (k < v.size()) t.encode(v[k], o);
            }
            if (r == "tool") f.close_tool(o);
            else f.close(o);
            continue;
        }
        auto join = [](const std::vector<std::string> & x) { return std::accumulate(x.begin(), x.end(), std::string()); };
        Reply p;
        p.text = join(v);
        p.thought = join(parts(m.find("reasoning_content") ? "reasoning_content" : "reasoning"));
        if (m.find("function_call")) throw bad(at + ": function_call is not supported, use tool_calls", at);
        if (const Json * x = m.find("tool_calls"); x && x->kind != Json::ARR) throw bad(at + ": tool_calls must be an array", at);
        if (const auto * c = list(m))
            for (const Json & x : *c) {
                const Json *fn = x.find("function"), *name = fn ? fn->find("name") : nullptr, *a = fn ? fn->find("arguments") : nullptr;
                if (!name || name->kind != Json::STR) throw bad(at + ": a tool call needs a function name", at);
                Call k;
                k.name = name->s;
                if (a && a->kind == Json::STR && !ChatFormat::strip(a->s).empty()) {
                    try {
                        k.args = Json::parse(a->s);
                    } catch (const std::exception &) {
                        if (!replies || !replies->get_broken(a->s, k.raw)) throw bad(at + ": the arguments of " + k.name + " are not valid JSON", at);
                    }
                } else if (a && a->kind != Json::STR) k.args = *a;
                if (k.args.kind == Json::NUL) k.args.kind = Json::OBJ;
                if (k.args.kind != Json::OBJ) throw bad(at + ": the arguments of " + k.name + " must be a JSON object", at);
                p.calls.push_back(std::move(k));
            }
        std::vector<int> b;
        if (replies && std::all_of(p.calls.begin(), p.calls.end(), [](const Call & c) { return c.raw.empty(); }) && replies->get(p, b)) {
            f.past(b, o);
            continue;
        }
        std::vector<std::string> calls;
        for (const Call & c : p.calls) {
            if (!c.raw.empty()) {
                calls.emplace_back(ChatFormat::strip(c.raw));
                continue;
            }
            std::string s = "<function=" + c.name + ">\n";
            for (const auto & [k, x] : c.args.items()) s += "<parameter=" + *k + ">\n" + (x->kind == Json::STR ? x->s : x->dump()) + "\n</parameter>\n";
            calls.push_back(s + "</function>\n");
        }
        f.past(p.thought, v, calls, o);
    }
    return shared;
}

// 引数の型。文字列の引数は "123" も文字列のまま渡す必要があるので、tools の定義を見る。0: 定義から分からない (入り組みすぎて、left 個調べても決まらないときも)
inline unsigned schema_kinds(const Json * s, const Json & root, int & left, int depth) {
    if (!s || s->kind != Json::OBJ || depth > 8 || --left < 0) return 0;
    auto bit = [](Json::Kind k) { return 1u << k; };
    auto named = [&](const std::string & x) {
        return x == "string"                  ? bit(Json::STR)
            : x == "number" || x == "integer" ? bit(Json::NUM)
            : x == "boolean"                  ? bit(Json::BOOL)
            : x == "null"                     ? bit(Json::NUL)
            : x == "array"                    ? bit(Json::ARR)
            : x == "object"                   ? bit(Json::OBJ)
                                              : 0u;
    };
    if (const Json * r = s->find("$ref")) return schema_kinds(root.follow(r->s), root, left, depth + 1);
    if (const Json * x = s->find("type")) {
        if (x->kind == Json::STR) return named(x->s);
        unsigned m = 0;
        for (const Json & y : x->a) m |= named(y.s);
        return m;
    }
    if (const Json * x = s->find("enum")) {
        unsigned m = 0;
        for (const Json & y : x->a) m |= bit(y.kind);
        return m;
    }
    if (const Json * x = s->find("const")) return bit(x->kind);
    for (const char * k : { "anyOf", "oneOf" })
        if (const Json * x = s->find(k)) {
            unsigned m = 0;
            for (const Json & y : x->a) {
                const unsigned q = schema_kinds(&y, root, left, depth + 1);
                if (!q) return 0;
                m |= q;
            }
            return m;
        }
    if (const Json * x = s->find("allOf"); x && x->a.size() == 1) return schema_kinds(&x->a[0], root, left, depth + 1);
    return 0;
}
inline unsigned schema_kinds(const Json * s, const Json & root) {
    int left = 4096;
    return schema_kinds(s, root, left, 0);
}
inline Json read_value(const std::string & s, unsigned kinds) {
    Json t;
    t.kind = Json::STR;
    t.s = s;
    if (kinds == 1u << Json::STR) return t;
    Json v;
    try {
        v = Json::parse(s);
    } catch (const std::exception &) {
        // モデルは Python の書き方をすることがある
        if (kinds & 1u << Json::BOOL && (s == "True" || s == "False")) {
            t.kind = Json::BOOL;
            t.b = s == "True";
            t.s.clear();
        } else if (kinds & 1u << Json::NUL && s == "None") return Json{};
        return t;
    }
    return kinds & 1u << Json::STR && (v.kind == Json::STR || !(kinds & 1u << v.kind)) ? t : v;
}
// 呼び出しのどこが崩れたか。at: <tool_call> の直後から数えた文字数、text: その前後の抜き書き
struct Fault {
    std::string code, name, key, what, text;
    size_t at = 0;
    Fault() = default;
    Fault(std::string c, std::string n, std::string k, std::string w, std::string_view all, size_t byte)
        : code(std::move(c)), name(std::move(n)), key(std::move(k)), what(std::move(w)) {
        auto inside = [&](size_t p) { return p < all.size() && utf8_inside(all[p]); };
        for (size_t p = 0; p < byte; p++) at += !inside(p);
        size_t a = byte > 40 ? byte - 40 : 0, b = std::min(byte + 40, all.size());
        while (inside(a)) a++;
        while (inside(b)) b++;
        text = all.substr(a, b - a);
    }
    std::string message() const {
        return "failed to parse model-generated tool call" + (name.empty() ? "" : " " + Json::quote(name))
            + (key.empty() ? "" : ", parameter " + Json::quote(key)) + ": " + what + " (character " + std::to_string(at) + ")";
    }
    std::string json(int index) const {   // index: tool_calls の何番目か。負なら、呼び出しとしては渡していない
        auto text_or_null = [](const std::string & s) { return s.empty() ? "null" : Json::quote(s); };
        return "{\"index\":" + (index < 0 ? "null" : std::to_string(index)) + ",\"code\":" + Json::quote(code) + ",\"function\":" + text_or_null(name)
            + ",\"parameter\":" + text_or_null(key) + ",\"offset\":" + std::to_string(at) + ",\"near\":" + Json::quote(text)
            + ",\"message\":" + Json::quote(message()) + "}";
    }
};
// 呼び出しの書式。read_call と CallStream で共通
struct CallFormat {
    static constexpr std::string_view F = "<function=", FE = "</function>", P = "<parameter=", PE = "</parameter>";
    static bool space(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
    static std::string_view left(std::string_view x) {
        while (!x.empty() && space(x[0])) x.remove_prefix(1);
        return x;
    }
    static std::string_view trim(std::string_view x) {
        x = left(x);
        while (!x.empty() && space(x.back())) x.remove_suffix(1);
        return x;
    }
    struct Spec {
        const Json *par = nullptr, *props = nullptr;
        bool known = false;
        const Json * of(std::string_view key) const { return props ? props->find(key) : nullptr; }
        unsigned kinds(std::string_view key) const { return par ? schema_kinds(of(key), *par) : 0; }
    };
    static Spec spec(const std::vector<Json> & tools, const std::string & name) {
        Spec r;
        for (const Json & t : tools) {
            const Json * f = t.find("function");
            if (f->find("name")->s == name) {
                r.known = true;
                r.par = f->find("parameters");
                r.props = r.par ? r.par->find("properties") : nullptr;
            }
        }
        return r;
    }
};
// <tool_call> と </tool_call> の間を読む。書式どおりでなければ false で、why に理由を入れる。true でも、JSON のはずの値が読めず文字列として渡すときは why が入る
inline bool read_call(std::string_view s, const std::vector<Json> & tools, Call & out, Fault * why = nullptr) {
    using C = CallFormat;
    const std::string_view all = s;
    std::string key;
    out = {};
    out.args.kind = Json::OBJ;
    auto note = [&](const char * code, const char * what, const char * at) {
        if (why) *why = Fault(code, out.name, key, what, all, (size_t) (at - all.data()));
        return false;
    };
    if (why) *why = {};
    s = C::trim(s);
    if (!s.starts_with(C::F)) return note("missing_function", "<function=name> is missing", s.data());
    size_t e = s.find('>');
    const bool head = e != std::string_view::npos;
    if (head) out.name = C::trim(s.substr(C::F.size(), e - C::F.size()));
    if (!s.ends_with(C::FE)) return note("missing_function_end", "</function> is missing at the end", s.data() + s.size());
    if (e > s.size() - C::FE.size()) {
        out.name.clear();
        return note("bad_function_name", "the function name is not closed with >", s.data() + C::F.size());
    }
    if (out.name.empty()) return note("bad_function_name", "the function name is empty", s.data() + C::F.size());
    s = s.substr(e + 1, s.size() - C::FE.size() - e - 1);
    const C::Spec spec = C::spec(tools, out.name);
    while (!(s = C::left(s)).empty()) {
        key.clear();
        if (!s.starts_with(C::P)) return note("unexpected_text", "expected <parameter=name> or </function>", s.data());
        if ((e = s.find('>')) == std::string_view::npos) return note("bad_parameter_name", "the parameter name is not closed with >", s.data() + C::P.size());
        key = s.substr(C::P.size(), e - C::P.size());
        s.remove_prefix(e + 1);
        if (s.starts_with("\r\n")) s.remove_prefix(2);
        else if (s.starts_with('\n')) s.remove_prefix(1);
        size_t at = 0;
        std::string_view next;
        const char * odd = nullptr;
        for (;; at++) {   // 値の中に </parameter> という文字があっても、そこでは切らない
            at = s.find(C::PE, at);
            if (at == std::string_view::npos)
                return odd ? note("text_after_parameter", "unexpected text after </parameter>", odd)
                           : note("missing_parameter_end", "</parameter> is missing", s.data() + s.size());
            next = C::left(s.substr(at + C::PE.size()));
            if (next.empty() || next.starts_with(C::P)) break;
            if (!odd) odd = next.data();
        }
        std::string_view v = s.substr(0, at);
        if (v.ends_with('\n')) {
            v.remove_suffix(1);
            if (v.ends_with('\r')) v.remove_suffix(1);
        }
        const unsigned kinds = spec.kinds(key);
        Json x = read_value(std::string(v), kinds);
        if (why && why->code.empty() && kinds && !(kinds & 1u << Json::STR) && x.kind == Json::STR) try {
                Json::parse(v);
            } catch (const BadJson & b) { note("invalid_json", "the value is not valid JSON, so it is passed as text", v.data() + b.at); }
        out.args.o.emplace_back(key, std::move(x));
        s = next;
    }
    return true;
}
// 引数の逐次送信。呼び出しの文章 s が伸びるたびに push を呼ぶと、先に送れる JSON の断片を返す。断片と rest をつなげたものは、read_call の結果の args.dump() と同じになる
// 文字列と決まっている引数は書いている途中でも送る。それ以外は、閉じてから送る。どこで閉じるか、どの改行を除くかは read_call と同じ
class CallStream {
    using C = CallFormat;

public:
    CallStream(const std::string & s, const std::vector<Json> & tools) : s_(s), tools_(tools) {}
    // 次の呼び出し
    void begin() {
        at_ = HEAD;
        p_ = q_ = 0;
        open_ = false;
        name_.clear();
        key_.clear();
        sent_.clear();
    }
    bool open() const { return open_; }   // 関数と最初の引数の名前がそろい、呼び出しとして送り始めてよい
    const std::string & name() const { return name_; }
    const std::string & key() const { return key_; }   // key: 書いている途中の引数
    const std::string & sent() const { return sent_; }
    // 途中で終わるときの最後の断片。閉じ括弧をわざと食い違わせる。閉じないだけだと、足りない括弧を補って実行するアプリがある (LangChain の parse_partial_json)
    std::string spoil() const { return sent_.empty() ? "{]" : text() && (at_ == FIRST || at_ == VALUE) ? "\"]" : "]"; }
    std::string push() {
        const size_t n = sent_.size();
        while (step()) {}
        return sent_.substr(n);
    }
    // 最後まで読めた呼び出しの、まだ送っていない残り。同じ名前の引数が2回あり、1回目を送った後なら、2回目も並べて書く (JSON として読んだ結果は同じ)
    bool rest(const Json & args, std::string & o) const {
        o = args.dump();
        if (!o.starts_with(sent_)) {
            o = "{";
            for (const auto & [k, x] : args.o) o += (o.size() > 1 ? ", " : "") + Json::quote(k) + ": " + x.dump();
            o += "}";
        }
        if (!o.starts_with(sent_)) return false;
        o.erase(0, sent_.size());
        return true;
    }

private:
    enum At { HEAD, KEY, FIRST, VALUE, OFF };   // FIRST: 値の先頭 (改行1つを除く)。OFF: 書式どおりでないので、もう送らない
    bool off() {
        at_ = OFF;
        return false;
    }
    void label() {
        sent_ += (sent_.empty() ? "{" : ", ") + Json::quote(key_) + ": ";
        open_ = true;
    }
    bool step() {
        std::string_view s = std::string_view(s_).substr(p_);
        auto here = [&](std::string_view x) { return (size_t) (x.data() - s_.data()); };
        if (at_ == HEAD) {
            s = C::left(s);
            if (!s.starts_with(C::F)) return C::F.starts_with(s) ? false : off();
            const size_t e = s.find('>');
            if (e == std::string_view::npos) return false;
            name_ = C::trim(s.substr(C::F.size(), e - C::F.size()));
            spec_ = C::spec(tools_, name_);
            if (!spec_.known) return off();
            p_ = here(s) + e + 1;
            at_ = KEY;
            return true;
        }
        if (at_ == KEY) {
            s = C::left(s);
            if (!s.starts_with(C::P)) return C::P.starts_with(s) ? false : off();
            const size_t e = s.find('>');
            if (e == std::string_view::npos) return false;
            key_ = s.substr(C::P.size(), e - C::P.size());
            kinds_ = spec_.kinds(key_);
            if (text()) {
                label();
                sent_ += '"';
            } else if (spec_.of(key_)) open_ = true;
            p_ = here(s) + e + 1;
            at_ = FIRST;
            return true;
        }
        if (at_ == FIRST) {
            if (s.empty() || s == "\r") return false;
            p_ = q_ = p_ + (s.starts_with("\r\n") ? 2 : s.starts_with('\n') ? 1 : 0);
            at_ = VALUE;
            return true;
        }
        if (at_ == OFF) return false;
        bool closed = false;
        for (;; q_++) {   // q_: ここより前は、値の中身と決まっている
            const size_t k = s_.find(C::PE, q_);
            if (k == std::string::npos) {
                size_t hold = std::min(C::PE.size() - 1, s_.size() - q_);
                while (hold && !C::PE.starts_with(std::string_view(s_).substr(s_.size() - hold))) hold--;
                q_ = s_.size() - hold;
                break;
            }
            q_ = k;
            const std::string_view next = C::left(std::string_view(s_).substr(k + C::PE.size()));
            if ((closed = next.starts_with(C::P))) break;
            if (C::P.starts_with(next) || C::FE.starts_with(next) || (next.starts_with(C::FE) && C::left(next.substr(C::FE.size())).empty()))
                break;   // まだどちらとも言えない
        }
        size_t e = q_;
        if (e > p_ && s_[e - 1] == '\n') {
            e--;
            if (e > p_ && s_[e - 1] == '\r') e--;
        } else if (!closed && e > p_ && s_[e - 1] == '\r') e--;   // 値の終わりの改行1つは送らない
        if (text()) {
            if (!closed)
                // 文字の途中では切らない
                for (size_t k = 1; k <= 3 && e >= p_ + k; k++) {
                    if (utf8_inside(s_[e - k])) continue;
                    if (utf8_length(s_[e - k]) > k) e -= k;
                    break;
                }
            const std::string x = Json::quote(std::string_view(s_).substr(p_, e - p_));
            sent_.append(x, 1, x.size() - 2);
            if (!closed) {
                p_ = e;
                return false;
            }
            sent_ += '"';
        } else {
            if (!closed) return false;
            const Json x = read_value(s_.substr(p_, e - p_), kinds_);
            label();
            sent_ += x.dump();
        }
        key_.clear();
        p_ = q_ + C::PE.size();
        at_ = KEY;
        return true;
    }
    bool text() const { return kinds_ == 1u << Json::STR; }
    const std::string & s_;
    const std::vector<Json> & tools_;
    At at_ = HEAD;
    size_t p_ = 0, q_ = 0;
    bool open_ = false;
    std::string name_, key_, sent_;
    C::Spec spec_;
    unsigned kinds_ = 0;
};
}
