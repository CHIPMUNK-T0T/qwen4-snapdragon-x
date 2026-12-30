// OpenAI の messages と tools を、公式 (encoding_qwen4.py) と同じ番号の列にする
#pragma once
#include "tokenizer.hpp"
#include "tool_call.hpp"
#include <algorithm>
#include <deque>
#include <functional>
#include <mutex>
#include <numeric>
#include <unordered_map>

namespace qwen4 {
// 会話の書式。effort: off / low / high / xhigh
class ChatFormat {
public:
    ChatFormat(const Tokenizer & t, const std::string & effort) : t_(t), effort_(effort) {
        if (effort != "off" && effort != "low" && effort != "high" && effort != "xhigh")
            throw std::runtime_error("reasoning effort must be off, low, high or xhigh");
    }
    // 会話の先頭に必ず置く。tools: 使えるツールの定義 (JSON)。どの区切りで番号にするかも公式に合わせる
    void begin(std::vector<int> & o, const std::vector<std::string> & tools = {}) const {
        open("system", o);
        t_.encode("Reasoning effort is set to " + effort_ + ".", o);
        if (tools.empty()) return close(o);
        t_.encode("\n\n", o);
        t_.encode("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within "
                  "<tools></tools> XML tags:\n<tools>\n",
            o);
        for (const auto & x : tools) {
            t_.encode(x, o);
            t_.encode("\n", o);
        }
        t_.encode("</tools>\n\nIf you choose to call a function, use exactly this format:\n", o);
        call("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n", o);
        close(o);
    }
    // role: system / user
    void turn(const char * role, std::string_view text, std::vector<int> & o) const {
        open(role, o);
        t_.encode(text, o);
        close(o);
    }
    void close_tool(std::vector<int> & o) const { t_.encode_format("\n<|im_end|>\n", o); }
    void open(const char * role, std::vector<int> & o) const { t_.encode_format(std::string("<|im_start|>") + role + "\n", o); }
    void close(std::vector<int> & o) const { t_.encode_format("<|im_end|>\n", o); }
    // 履歴の返答。前後の空白は公式の実装と同じく除く
    // calls: ツール呼び出しの中身 (<function=...> から </function> まで)
    void past(std::string_view thought, const std::vector<std::string> & parts, const std::vector<std::string> & calls, std::vector<int> & o) const {
        think(o);
        t_.encode(strip(thought), o);
        t_.encode_format("</think>", o);
        std::vector<std::string> p = parts;
        for (auto & x : p) {
            x = trim(x, true, false);
            if (!x.empty()) break;
        }
        for (size_t i = p.size(); i--;) {
            p[i] = trim(p[i], false, true);
            if (!p[i].empty()) break;
        }
        for (const auto & x : p) t_.encode(x, o);
        for (const auto & x : calls) call(x, o);
        close(o);
    }
    // 履歴の返答が自分の生成したものなら、文章から作り直さず元の番号の列 (<think> の後から、終わりの印の前まで) を使う
    void past(const std::vector<int> & body, std::vector<int> & o) const {
        think(o);
        o.insert(o.end(), body.begin(), body.end());
        close(o);
    }
    static std::string_view strip(std::string_view s) { return trim(s, true, true); }
    static std::string_view trim(std::string_view s, bool front, bool back) {   // Python の str.strip と同じ空白
        auto space = [](std::string_view x) -> size_t {
            const uint8_t c = (uint8_t) x[0];
            if ((c >= 9 && c <= 13) || (c >= 28 && c <= 32)) return 1;
            for (const char * w : { "\xC2\x85", "\xC2\xA0", "\xE1\x9A\x80", "\xE2\x80\xA8", "\xE2\x80\xA9", "\xE2\x80\xAF", "\xE2\x81\x9F", "\xE3\x80\x80" })
                if (x.starts_with(w)) return strlen(w);
            return x.size() >= 3 && x.starts_with("\xE2\x80") && (uint8_t) x[2] <= 0x8A ? 3 : 0;
        };
        while (front && !s.empty()) {
            const size_t n = space(s);
            if (!n) break;
            s.remove_prefix(n);
        }
        while (back && !s.empty()) {
            size_t p = s.size() - 1;
            while (p && utf8_inside(s[p])) p--;
            const size_t n = space(s.substr(p));
            if (!n || p + n != s.size()) break;
            s.remove_suffix(n);
        }
        return s;
    }
    void reply(std::vector<int> & o) const {
        think(o);
        if (effort_ == "off") t_.encode_format("</think>", o);
    }

private:
    void call(std::string_view body, std::vector<int> & o) const {
        t_.encode_format("<tool_call>\n", o);
        t_.encode(body, o);
        t_.encode_format("</tool_call>", o);
    }
    void think(std::vector<int> & o) const { t_.encode_format("<|im_start|>assistant\n<think>", o); }
    const Tokenizer & t_;
    std::string effort_;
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

// ---- 要求の messages
inline std::string role_of(const Json & m) {
    const Json * r = m.find("role");
    return !r ? "" : r->s == "developer" ? "system" : r->s;
}
inline const std::vector<Json> * calls_of(const Json & m) {
    const Json * c = m.find("tool_calls");
    return c && c->kind == Json::ARR ? &c->a : nullptr;
}
// messages を書き出す順。ツールの結果は、呼び出した順に並べ直す (アプリは終わった順に返すことがある)。対応の分からないものが1つでもあれば、その並びはそのまま
inline std::vector<size_t> message_order(const std::vector<Json> & ms) {
    const size_t n = ms.size();
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), (size_t) 0);
    std::unordered_map<std::string, size_t> ids;   // 直前の呼び出しの id → 何番目か
    for (size_t i = 0; i < n;) {
        const std::string r = role_of(ms[i]);
        if (r == "assistant") {
            ids.clear();
            if (const auto * c = calls_of(ms[i]))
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
        for (; e < n && role_of(ms[e]) == "tool"; e++) {
            const Json * id = ms[e].find("tool_call_id");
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
    return order;
}
struct Content {
    std::vector<std::string> text;
    std::vector<std::pair<size_t, const Json *>> images;   // 画像と、その前にある文章の数
};
inline Content read_content(const Json & m, const char * key, const std::string & at, bool images) {
    Content c;
    const Json * x = m.find(key);
    if (!x) return c;
    if (x->kind == Json::STR) {
        c.text.push_back(x->s);
        return c;
    }
    if (x->kind != Json::ARR) throw Refused{ 400, at + ": content must be text", at };
    for (const Json & p : x->a) {
        const Json *type = p.find("type"), *text = p.find("text");
        if (images && type && type->s == "image_url") {
            c.images.emplace_back(c.text.size(), &p);
            continue;
        }
        if (!type || type->s != "text" || !text || text->kind != Json::STR) throw Refused{ 400, at + ": only text content is supported", at };
        c.text.push_back(text->s);
    }
    return c;
}
// 履歴の返答 (role が assistant の message)
inline Reply read_reply(const Json & m, const std::vector<std::string> & text, const std::string & at, const Replies * replies) {
    auto bad = [&](const std::string & what) { return Refused{ 400, at + ": " + what, at }; };
    auto join = [](const std::vector<std::string> & x) { return std::accumulate(x.begin(), x.end(), std::string()); };
    Reply r;
    r.text = join(text);
    r.thought = join(read_content(m, m.find("reasoning_content") ? "reasoning_content" : "reasoning", at, false).text);
    if (m.find("function_call")) throw bad("function_call is not supported, use tool_calls");
    if (const Json * x = m.find("tool_calls"); x && x->kind != Json::ARR) throw bad("tool_calls must be an array");
    const auto * calls = calls_of(m);
    if (!calls) return r;
    for (const Json & x : *calls) {
        const Json *fn = x.find("function"), *name = fn ? fn->find("name") : nullptr, *a = fn ? fn->find("arguments") : nullptr;
        if (!name || name->kind != Json::STR) throw bad("a tool call needs a function name");
        Call c;
        c.name = name->s;
        if (a && a->kind == Json::STR && !ChatFormat::strip(a->s).empty()) {
            try {
                c.args = Json::parse(a->s);
            } catch (const std::exception &) {
                if (!replies || !replies->get_broken(a->s, c.raw)) throw bad("the arguments of " + c.name + " are not valid JSON");
            }
        } else if (a && a->kind != Json::STR) c.args = *a;
        if (c.args.kind == Json::NUL) c.args.kind = Json::OBJ;
        if (c.args.kind != Json::OBJ) throw bad("the arguments of " + c.name + " must be a JSON object");
        r.calls.push_back(std::move(c));
    }
    return r;
}
// 画像を1つ受け取り、そのトークン数を返す。引数: content の要素、場所の名前、先頭の <|image_pad|> の列
using TakeImage = std::function<int(const Json &, const std::string &, int)>;
// messages を番号の列にする。返答の書き出し (reply) は付けない。返すのは、他の会話と共通になりやすい出だしの長さ: ツールの定義の終わりと、先頭の system 文の終わり
inline std::vector<int> write_messages(const ChatFormat & f, const Tokenizer & t, const Json * ms, const std::vector<Json> & tools, const Replies * replies,
    std::vector<int> & o, const TakeImage & image = {}) {
    if (!ms || ms->kind != Json::ARR || ms->a.empty()) throw Refused{ 400, "messages must be a non-empty array", "messages" };
    std::vector<std::string> spec;
    for (const Json & x : tools) spec.push_back(x.dump());
    f.begin(o, spec);
    std::vector<int> shared{ (int) o.size() };
    bool lead = true;   // まだ先頭の system 文の並び
    for (const size_t i : message_order(ms->a)) {
        const Json & m = ms->a[i];
        const std::string at = "messages[" + std::to_string(i) + "]", role = role_of(m);
        if (lead && role != "system") {
            lead = false;
            if (shared[0] != (int) o.size()) shared.push_back((int) o.size());
        }
        if (role != "system" && role != "user" && role != "assistant" && role != "tool")
            throw Refused{ 400, at + ": role must be system, developer, user, assistant or tool", at + ".role" };
        const Content c = read_content(m, "content", at, image && role != "assistant");
        if (role == "assistant") {
            const Reply r = read_reply(m, c.text, at, replies);
            const bool intact = std::all_of(r.calls.begin(), r.calls.end(), [](const Call & x) { return x.raw.empty(); });
            std::vector<int> body;
            if (replies && intact && replies->get(r, body)) {
                f.past(body, o);
                continue;
            }
            std::vector<std::string> calls;
            for (const Call & x : r.calls) calls.push_back(x.raw.empty() ? call_text(x) : std::string(ChatFormat::strip(x.raw)));
            f.past(r.thought, c.text, calls, o);
            continue;
        }
        if (!m.find("content") && role != "tool") throw Refused{ 400, at + ": content is missing", at };
        f.open(role.c_str(), o);
        auto pic = c.images.begin();
        for (size_t k = 0; k <= c.text.size(); k++) {
            for (; pic != c.images.end() && pic->first == k; ++pic) {
                t.encode_format("<|vision_start|><|image_pad|>", o);
                const int n = image(*pic->second, at, (int) o.size() - 1);
                o.insert(o.end(), (size_t) n - 1, o.back());
                t.encode_format("<|vision_end|>", o);
            }
            if (k < c.text.size()) t.encode(c.text[k], o);
        }
        if (role == "tool") f.close_tool(o);
        else f.close(o);
    }
    return shared;
}
}
