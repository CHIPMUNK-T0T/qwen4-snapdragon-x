// Qwen4 のトークナイザー。公式の tokenization_qwen4.py (tiktoken) と encoding_qwen4.py に合わせる。
// 規則: 正規表現で単語に切り、単語の中で「つなげると番号が最小のトークンになる隣どうし」を順につなぐ。Unicode の正規化はしない。
// 制御トークン (<|im_start|> など) は書式の部分だけで認識し、利用者の文章に同じ文字列があっても普通の文字として扱う。
#pragma once
#include "gguf.hpp"
#include "unicode_class.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <queue>
#include <string_view>
#include <unordered_map>

namespace qwen4 {
class Tokenizer {
public:
    explicit Tokenizer(const std::string & gguf) {
        const Gguf g(gguf);
        const std::vector<std::string_view> t = g.strings("tokenizer.ggml.tokens");
        const std::vector<int64_t> & type = g.ints("tokenizer.ggml.token_type");
        if (t.size() != type.size() || t.size() != 248320) throw std::runtime_error("unexpected vocabulary size");
        std::array<int, 512> byte;
        byte.fill(-1);
        for (int b = 0, n = 0; b < 256; b++)
            byte[(b >= 33 && b < 127) || (b >= 161 && b < 173) || b >= 174 ? b : 256 + n++] =
                b;   // GPT-2 形式: 表示できないバイトは U+0100 以降の文字で保存されている
        text_.resize(t.size());
        ids_.reserve(t.size() * 2);
        for (size_t i = 0; i < t.size(); i++) {
            if (type[i] == 3) {
                text_[i] = t[i];
                special_.emplace_back(text_[i], (int) i);
                continue;
            }
            if (type[i] != 1) continue;
            for (size_t p = 0; p < t[i].size();) {
                const uint32_t c = next(t[i], p);
                if (c >= 512 || byte[c] < 0) throw std::runtime_error("bad token text");
                text_[i] += (char) byte[c];
            }
        }
        for (size_t i = 0; i < t.size(); i++)
            if (type[i] == 1) ids_.emplace(text_[i], (int) i);
        for (int b = 0; b < 256; b++)
            if (!ids_.count(std::string(1, (char) b))) throw std::runtime_error("vocabulary lacks a byte");
    }
    // 普通の文章。制御トークンと同じ文字列があっても、普通の文字として扱う
    void encode(std::string_view s, std::vector<int> & out) const {
        std::string clean;
        // 壊れた UTF-8 は U+FFFD に置き換える
        if (!valid(s)) {
            for (size_t p = 0; p < s.size();) put(next(s, p), clean);
            s = clean;
        }
        for (size_t p = 0; p < s.size();) {
            const size_t e = word_end(s, p);
            bpe(s.substr(p, e - p), out);
            p = e;
        }
    }
    // 書式の部分。制御トークンを認識する
    void encode_format(std::string_view s, std::vector<int> & out) const {
        while (!s.empty()) {
            size_t at = s.size();
            const std::pair<std::string, int> * hit = nullptr;
            for (const auto & x : special_)
                if (const size_t p = s.find(x.first); p < at) {
                    at = p;
                    hit = &x;
                }
            encode(s.substr(0, at), out);
            if (!hit) return;
            out.push_back(hit->second);
            s.remove_prefix(at + hit->first.size());
        }
    }
    std::vector<int> encode(std::string_view s) const {
        std::vector<int> v;
        encode(s, v);
        return v;
    }
    const std::string & bytes(int id) const { return text_.at((size_t) id); }   // 文字の途中で切れることがある。表示には Utf8Stream を通す
private:
    std::vector<std::string> text_;
    std::vector<std::pair<std::string, int>> special_;
    std::unordered_map<std::string_view, int> ids_;

    static uint32_t next(std::string_view s, size_t & p) {   // 1文字読む。壊れていれば1バイト進めて U+FFFD
        const uint8_t c = (uint8_t) s[p];
        const int n = c < 0x80 ? 1 : c >= 0xC2 && c < 0xE0 ? 2 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0;
        if (n == 1) {
            p++;
            return c;
        }
        if (!n || p + n > s.size()) {
            p++;
            return 0xFFFD;
        }
        uint32_t v = c & (0x7F >> n);
        for (int i = 1; i < n; i++) {
            const uint8_t d = (uint8_t) s[p + i];
            if ((d & 0xC0) != 0x80) {
                p++;
                return 0xFFFD;
            }
            v = v << 6 | (d & 63);
        }
        if ((n == 3 && v < 0x800) || (n == 4 && (v < 0x10000 || v > 0x10FFFF)) || (v >= 0xD800 && v < 0xE000)) {
            p++;
            return 0xFFFD;
        }
        p += n;
        return v;
    }
    static void put(uint32_t c, std::string & o) {
        if (c < 0x80) o += (char) c;
        else if (c < 0x800) {
            o += (char) (0xC0 | c >> 6);
            o += (char) (0x80 | (c & 63));
        } else if (c < 0x10000) {
            o += (char) (0xE0 | c >> 12);
            o += (char) (0x80 | (c >> 6 & 63));
            o += (char) (0x80 | (c & 63));
        } else {
            o += (char) (0xF0 | c >> 18);
            o += (char) (0x80 | (c >> 12 & 63));
            o += (char) (0x80 | (c >> 6 & 63));
            o += (char) (0x80 | (c & 63));
        }
    }
    static bool valid(std::string_view s) {
        for (size_t p = 0; p < s.size();) {
            const size_t a = p;
            if (next(s, p) == 0xFFFD && s.substr(a, p - a) != "\xEF\xBF\xBD") return false;
        }
        return true;
    }
    enum Class { OTHER, LETTER, MARK, NUMBER, SPACE, END };
    static Class cls(uint32_t c) {
        const uint32_t * e = std::end(UNICODE_RUNS);
        return (Class) (*(std::upper_bound(std::begin(UNICODE_RUNS), e, c << 3 | 7) - 1) & 7);
    }

    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+   左の候補から順に試す
    static size_t word_end(std::string_view s, size_t p) {
        struct At {
            uint32_t c;
            Class k;
            size_t end;
        };
        auto at = [&](size_t q) -> At {
            if (q >= s.size()) return { 0, END, q };
            const uint32_t c = next(s, q);
            return { c, cls(c), q };
        };
        auto word = [](Class k) { return k == LETTER || k == MARK; };
        const At a = at(p);
        At b = at(a.end);
        if (a.c == '\'' && a.k != END) {
            auto low = [](uint32_t c) -> uint32_t { return c == 0x17F ? 's' : c >= 'A' && c <= 'Z' ? c + 32 : c; };
            const uint32_t x = low(b.c);
            if (x == 's' || x == 't' || x == 'm' || x == 'd') return b.end;   // ſ (U+017F) も s とみなす
            const At c = at(b.end);
            const uint32_t y = low(c.c);
            if ((x == 'r' && y == 'e') || (x == 'v' && y == 'e') || (x == 'l' && y == 'l')) return c.end;
        }
        if (word(a.k) || (a.k != NUMBER && a.c != '\r' && a.c != '\n' && word(b.k))) {
            size_t e = a.end;
            for (At t = b; word(t.k); t = at(e)) e = t.end;
            return e;
        }
        if (a.k == NUMBER) return a.end;
        if (a.k == OTHER || (a.c == ' ' && b.k == OTHER)) {
            size_t e = a.end;
            At t = b;
            while (t.k == OTHER) {
                e = t.end;
                t = at(e);
            }
            while (t.k == SPACE && (t.c == '\r' || t.c == '\n')) {
                e = t.end;
                t = at(e);
            }
            return e;
        }
        size_t e = p, last = p, line = 0;
        At t = a;
        while (t.k == SPACE) {
            last = e;
            e = t.end;
            if (t.c == '\r' || t.c == '\n') line = e;
            t = at(e);
        }
        return line ? line : t.k != END && last > p ? last : e;   // 後ろに文字が続くときは、最後の空白1個を次の単語に残す
    }
    void bpe(std::string_view w, std::vector<int> & out) const {
        if (auto it = ids_.find(w); it != ids_.end()) {
            out.push_back(it->second);
            return;
        }
        // 部分列を両方向の連結リストで持ち、つなげる候補を (番号, 位置) の小さい順に取り出す。古くなった候補は長さで見分けて捨てる
        const int n = (int) w.size();
        struct Cand {
            int id, at, len;
            bool operator<(const Cand & o) const { return id != o.id ? id > o.id : at > o.at; }
        };
        std::vector<int> len(n, 1), prev(n), id(n);
        std::priority_queue<Cand> q;
        for (int i = 0; i < n; i++) {
            prev[i] = i - 1;
            id[i] = ids_.find(w.substr(i, 1))->second;
        }
        auto offer = [&](int i) {
            const int j = i + len[i];
            if (i < 0 || j >= n) return;
            const int l = len[i] + len[j];
            if (auto it = ids_.find(w.substr(i, l)); it != ids_.end()) q.push({ it->second, i, l });
        };
        for (int i = 0; i < n; i++) offer(i);
        while (!q.empty()) {
            const Cand c = q.top();
            q.pop();
            const int i = c.at, j = i + len[i];
            if (!len[i] || j >= n || len[i] + len[j] != c.len) continue;
            len[i] = c.len;
            len[j] = 0;
            id[i] = c.id;
            if (i + c.len < n) prev[i + c.len] = i;
            if (prev[i] >= 0) offer(prev[i]);
            offer(i);
        }
        for (int i = 0; i < n; i += len[i]) out.push_back(id[i]);
    }
};

// トークンのバイト列をつなぎ、文字が完成した分だけを返す
class Utf8Stream {
public:
    std::string push(const std::string & b) {
        s_ += b;
        size_t p = 0;
        while (p < s_.size()) {
            const uint8_t c = (uint8_t) s_[p];
            const size_t n = c < 0x80 ? 1 : c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            if (p + n > s_.size()) break;
            p += n;
        }
        std::string r = s_.substr(0, p);
        s_.erase(0, p);
        return r;
    }
    std::string rest() { return std::move(s_); }

private:
    std::string s_;
};

// 会話の書式 (文章だけ)。effort: off / low / high / xhigh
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
        t_.encode_format(std::string("<|im_start|>") + role + "\n", o);
        t_.encode(text, o);
        t_.encode_format("<|im_end|>\n", o);
    }
    void close_tool(std::vector<int> & o) const { t_.encode_format("\n<|im_end|>\n", o); }
    void open(const char * role, std::vector<int> & o) const { t_.encode_format(std::string("<|im_start|>") + role + "\n", o); }
    void close(std::vector<int> & o) const { t_.encode_format("<|im_end|>\n", o); }
    // 履歴の返答。前後の空白は公式の実装と同じく除く
    void past(std::string_view thought, std::string_view text, std::vector<int> & o) const {
        think(o);
        t_.encode(strip(thought), o);
        t_.encode_format("</think>", o);
        t_.encode(strip(text), o);
        close(o);
    }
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
            while (p && ((uint8_t) s[p] & 0xC0) == 0x80) p--;
            const size_t n = space(s.substr(p));
            if (!n || p + n != s.size()) break;
            s.remove_suffix(n);
        }
        return s;
    }
    void reply(std::vector<int> & o) const {
        t_.encode_format(effort_ == "off" ? "<|im_start|>assistant\n<think></think>" : "<|im_start|>assistant\n<think>", o);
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
}
