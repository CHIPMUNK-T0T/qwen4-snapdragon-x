// Qwen4 のトークナイザー。公式の tokenization_qwen4.py (tiktoken) と encoding_qwen4.py に合わせる。
// 規則: 正規表現で単語に切り、単語の中で「つなげると番号が最小のトークンになる隣どうし」を順につなぐ。Unicode の正規化はしない。
// 制御トークン (<|im_start|> など) は書式の部分だけで認識し、利用者の文章に同じ文字列があっても普通の文字として扱う。
#pragma once
#include "gguf.hpp"
#include "tokens.hpp"
#include "unicode_class.hpp"
#include "utf8.hpp"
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
        if (t.size() != type.size() || t.size() != N_VOCAB) throw std::runtime_error("unexpected vocabulary size");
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
                const uint32_t c = utf8_next(t[i], p);
                if (c >= 512 || byte[c] < 0) throw std::runtime_error("bad token text");
                text_[i] += (char) byte[c];
            }
        }
        for (const auto & [id, s] : { std::pair(END_OF_TEXT, "<|endoftext|>"), std::pair(IM_END, "<|im_end|>"), std::pair(IMAGE_PAD, "<|image_pad|>"),
                 std::pair(TOOL_CALL, "<tool_call>"), std::pair(TOOL_CALL_END, "</tool_call>"), std::pair(THINK_END, "</think>") })
            if (text_[(size_t) id] != s) throw std::runtime_error("unexpected control tokens");
        for (size_t i = 0; i < t.size(); i++)
            if (type[i] == 1) ids_.emplace(text_[i], (int) i);
        for (int b = 0; b < 256; b++)
            if (!ids_.count(std::string(1, (char) b))) throw std::runtime_error("vocabulary lacks a byte");
    }
    // 普通の文章。制御トークンと同じ文字列があっても、普通の文字として扱う
    void encode(std::string_view s, std::vector<int> & out) const {
        std::string clean;
        if (!utf8_valid(s)) s = clean = utf8_clean(s);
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
            const uint32_t c = utf8_next(s, q);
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
            if (j >= n) return;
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
}
