// 小さな JSON。API の要求を読み、応答を書くのに使う
#pragma once
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qwen4 {
struct BadJson : std::runtime_error {
    size_t at;
    explicit BadJson(size_t p) : std::runtime_error("invalid JSON at byte " + std::to_string(p)), at(p) {}
};
struct Json {
    enum Kind { NUL, BOOL, NUM, STR, ARR, OBJ } kind = NUL;
    bool b = false;
    double n = 0;
    std::string s;   // NUM のときの s は元の書き方 (大きな整数の桁を失わないため)
    std::vector<Json> a;
    std::vector<std::pair<std::string, Json>> o;
    // 無いものと null は区別しない (OpenAI の API では、どちらも「指定なし」)
    const Json * find(std::string_view key) const {
        const Json * r = nullptr;
        for (const auto & x : o)
            if (x.first == key) r = &x.second;
        return r && r->kind != NUL ? r : nullptr;
    }
    // "#/a/0/b" の形の参照 (JSON Pointer) の先。無ければ nullptr
    const Json * follow(std::string_view ref) const {
        if (ref != "#" && !ref.starts_with("#/")) return nullptr;
        const Json * at = this;
        for (size_t p = 2; at && p <= ref.size();) {
            const size_t e = std::min(ref.find('/', p), ref.size());
            std::string k(ref.substr(p, e - p));
            for (const auto & [a, b] : { std::pair("~1", '/'), std::pair("~0", '~') })
                for (size_t q = 0; (q = k.find(a, q)) != std::string::npos; q++) k.replace(q, 2, 1, b);
            if (at->kind == ARR) {
                size_t i = 0;
                const auto r = std::from_chars(k.data(), k.data() + k.size(), i);
                at = r.ec == std::errc() && r.ptr == k.data() + k.size() && i < at->a.size() ? &at->a[i] : nullptr;
            } else at = at->find(k);
            p = e + 1;
        }
        return at;
    }
    static Json parse(std::string_view t) {
        Reader r{ t };
        Json j = r.value(0);
        r.space();
        if (r.p != t.size()) r.fail();
        return j;
    }
    // 同じ名前が2回あるときは、Python の dict と同じく、最初の位置に最後の値を置く
    std::vector<std::pair<const std::string *, const Json *>> items() const {
        std::vector<std::pair<const std::string *, const Json *>> v;
        std::unordered_map<std::string_view, size_t> at;
        for (const auto & [k, x] : o) {
            const auto [it, fresh] = at.try_emplace(k, v.size());
            if (fresh) v.emplace_back(&k, &x);
            else v[it->second].second = &x;
        }
        return v;
    }
    // Python の json.dumps(ensure_ascii=False) と同じ文字列。loose: 比べるための形 (名前の順をそろえ、1.0 と 1 を区別しない)
    std::string dump(bool loose = false) const {
        switch (kind) {
        case NUL: return "null";
        case BOOL: return b ? "true" : "false";
        case STR: return quote(s);
        case NUM: return loose ? real(n) : s.find_first_of(".eE") != std::string::npos ? real(n) : s == "-0" ? "0" : s;
        case ARR: {
            std::string r = "[";
            for (const Json & x : a) r += (r.size() > 1 ? ", " : "") + x.dump(loose);
            return r + "]";
        }
        default: {
            auto v = items();
            if (loose) std::sort(v.begin(), v.end(), [](const auto & x, const auto & y) { return *x.first < *y.first; });
            std::string r = "{";
            for (const auto & [k, x] : v) r += (r.size() > 1 ? ", " : "") + quote(*k) + ": " + x->dump(loose);
            return r + "}";
        }
        }
    }
    static std::string real(double v) {   // Python の repr と同じ
        char c[40];
        const auto e = std::to_chars(c, c + sizeof c, v, std::chars_format::scientific);
        std::string t(c, e.ptr), sign;
        if (t[0] == '-') {
            sign = "-";
            t.erase(0, 1);
        }
        const size_t p = t.find('e');
        const int x = std::atoi(t.c_str() + p + 1);
        std::string d = t.substr(0, p);
        if (x < -4 || x >= 16) return sign + t;
        std::erase(d, '.');
        if (x < 0) return sign + "0." + std::string((size_t) (-x - 1), '0') + d;
        if ((int) d.size() <= x) d.append((size_t) (x + 1) - d.size(), '0');
        const std::string f = d.substr((size_t) x + 1);
        return sign + d.substr(0, (size_t) x + 1) + "." + (f.empty() ? "0" : f);
    }
    static std::string quote(std::string_view s) {
        std::string o = "\"";
        for (size_t i = 0; i < s.size(); i++) {
            const char c = s[i];
            const uint8_t u = (uint8_t) c;
            if (u >= 0x80) {   // 壊れた UTF-8 は U+FFFD にする
                const size_t n = u >= 0xC2 && u < 0xE0 ? 2 : u >= 0xE0 && u < 0xF0 ? 3 : u >= 0xF0 && u < 0xF5 ? 4 : 0;
                bool ok = n && i + n <= s.size();
                for (size_t k = 1; ok && k < n; k++) ok = ((uint8_t) s[i + k] & 0xC0) == 0x80;
                if (ok && n > 2) {
                    const uint8_t v = (uint8_t) s[i + 1];
                    ok = !(u == 0xE0 && v < 0xA0) && !(u == 0xED && v >= 0xA0) && !(u == 0xF0 && v < 0x90) && !(u == 0xF4 && v >= 0x90);
                }
                if (ok) {
                    o += s.substr(i, n);
                    i += n - 1;
                } else o += "\xEF\xBF\xBD";
                continue;
            }
            switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if ((unsigned char) c < 0x20) {
                    char x[8];
                    snprintf(x, sizeof x, "\\u%04x", c);
                    o += x;
                } else o += c;
            }
        }
        return o + "\"";
    }

private:
    struct Reader {
        std::string_view t;
        size_t p = 0;
        [[noreturn]] void fail() const { throw BadJson(p); }
        void space() {
            while (p < t.size() && (t[p] == ' ' || t[p] == '\n' || t[p] == '\r' || t[p] == '\t')) p++;
        }
        bool eat(char c) {
            space();
            if (p < t.size() && t[p] == c) {
                p++;
                return true;
            }
            return false;
        }
        void word(std::string_view w) {
            if (t.substr(p, w.size()) != w) fail();
            p += w.size();
        }
        unsigned hex4() {
            if (p + 4 > t.size()) fail();
            unsigned v = 0;
            const auto r = std::from_chars(t.data() + p, t.data() + p + 4, v, 16);
            if (r.ptr != t.data() + p + 4) fail();
            p += 4;
            return v;
        }
        std::string string() {
            std::string o;
            if (!eat('"')) fail();
            for (;;) {
                if (p >= t.size() || (unsigned char) t[p] < 0x20) fail();
                const char c = t[p++];
                if (c == '"') return o;
                if (c != '\\') {
                    o += c;
                    continue;
                }
                if (p >= t.size()) fail();
                switch (const char e = t[p++]) {
                case '"':
                case '\\':
                case '/': o += e; break;
                case 'b': o += '\b'; break;
                case 'f': o += '\f'; break;
                case 'n': o += '\n'; break;
                case 'r': o += '\r'; break;
                case 't': o += '\t'; break;
                case 'u': {
                    unsigned v = hex4();
                    if (v >= 0xD800 && v < 0xDC00 && t.substr(p, 2) == "\\u") {
                        const size_t back = p;
                        p += 2;
                        const unsigned w = hex4();
                        if (w >= 0xDC00 && w < 0xE000) v = 0x10000 + ((v - 0xD800) << 10) + (w - 0xDC00);
                        else p = back;
                    }
                    if (v >= 0xD800 && v < 0xE000) v = 0xFFFD;   // 組になっていないサロゲート
                    if (v < 0x80) o += (char) v;
                    else if (v < 0x800) {
                        o += (char) (0xC0 | v >> 6);
                        o += (char) (0x80 | (v & 63));
                    } else if (v < 0x10000) {
                        o += (char) (0xE0 | v >> 12);
                        o += (char) (0x80 | (v >> 6 & 63));
                        o += (char) (0x80 | (v & 63));
                    } else {
                        o += (char) (0xF0 | v >> 18);
                        o += (char) (0x80 | (v >> 12 & 63));
                        o += (char) (0x80 | (v >> 6 & 63));
                        o += (char) (0x80 | (v & 63));
                    }
                    break;
                }
                default: fail();
                }
            }
        }
        Json value(int depth) {
            if (depth > 64) fail();
            space();
            if (p >= t.size()) fail();
            Json j;
            switch (t[p]) {
            case '{':
                p++;
                j.kind = OBJ;
                if (eat('}')) return j;
                do {
                    space();
                    std::string k = string();
                    if (!eat(':')) fail();
                    j.o.emplace_back(std::move(k), value(depth + 1));
                } while (eat(','));
                if (!eat('}')) fail();
                return j;
            case '[':
                p++;
                j.kind = ARR;
                if (eat(']')) return j;
                do j.a.push_back(value(depth + 1));
                while (eat(','));
                if (!eat(']')) fail();
                return j;
            case '"':
                j.kind = STR;
                j.s = string();
                return j;
            case 't':
                word("true");
                j.kind = BOOL;
                j.b = true;
                return j;
            case 'f':
                word("false");
                j.kind = BOOL;
                return j;
            case 'n': word("null"); return j;
            default: {
                const size_t from = p;
                auto digits = [&] {
                    const size_t q = p;
                    while (p < t.size() && t[p] >= '0' && t[p] <= '9') p++;
                    if (p == q) fail();
                };
                if (t[p] == '-') p++;
                if (p < t.size() && t[p] == '0') p++;
                else digits();
                if (p < t.size() && t[p] == '.') {
                    p++;
                    digits();
                }
                if (p < t.size() && (t[p] == 'e' || t[p] == 'E')) {
                    p++;
                    if (p < t.size() && (t[p] == '+' || t[p] == '-')) p++;
                    digits();
                }
                j.s = t.substr(from, p - from);
                const auto r = std::from_chars(t.data() + from, t.data() + p, j.n);
                if (r.ec != std::errc() || !std::isfinite(j.n)) fail();
                j.kind = NUM;
                return j;
            }
            }
        }
    };
};
}
