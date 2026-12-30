// UTF-8 の読み書き。壊れた並びは、1バイトごとに U+FFFD とみなす
#pragma once
#include <cstdint>
#include <string>
#include <string_view>

namespace qwen4 {
inline bool utf8_inside(char c) { return ((uint8_t) c & 0xC0) == 0x80; }   // 文字の2バイト目以降
// 先頭のバイトから分かる長さ。先頭になれないバイトは 0
inline size_t utf8_length(char x) {
    const uint8_t c = (uint8_t) x;
    return c < 0x80 ? 1 : c < 0xC2 ? 0 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : c < 0xF5 ? 4 : 0;
}
// 1文字読んで進む。壊れていれば1バイトだけ進めて U+FFFD
inline uint32_t utf8_next(std::string_view s, size_t & p) {
    const uint8_t c = (uint8_t) s[p];
    const size_t n = utf8_length(s[p]), at = p++;
    if (n == 1) return c;
    if (!n || at + n > s.size()) return 0xFFFD;
    uint32_t v = c & (0x7Fu >> n);
    for (size_t i = 1; i < n; i++) {
        if (!utf8_inside(s[at + i])) return 0xFFFD;
        v = v << 6 | ((uint8_t) s[at + i] & 63);
    }
    if ((n == 3 && v < 0x800) || (n == 4 && (v < 0x10000 || v > 0x10FFFF)) || (v >= 0xD800 && v < 0xE000)) return 0xFFFD;
    p = at + n;
    return v;
}
inline void utf8_put(uint32_t c, std::string & o) {
    const int n = c < 0x80 ? 0 : c < 0x800 ? 1 : c < 0x10000 ? 2 : 3;   // 2バイト目以降の数
    o += (char) (n ? (0x7F80u >> n & 0xFF) | c >> 6 * n : c);
    for (int k = n; k--;) o += (char) (0x80 | (c >> 6 * k & 63));
}
inline bool utf8_valid(std::string_view s) {
    for (size_t p = 0; p < s.size();) {
        const size_t a = p;
        if (utf8_next(s, p) == 0xFFFD && s.substr(a, p - a) != "\xEF\xBF\xBD") return false;
    }
    return true;
}
// 壊れた並びを U+FFFD に置き換える
inline std::string utf8_clean(std::string_view s) {
    if (utf8_valid(s)) return std::string(s);
    std::string o;
    for (size_t p = 0; p < s.size();) utf8_put(utf8_next(s, p), o);
    return o;
}

// トークンのバイト列をつなぎ、文字が完成した分だけを返す
class Utf8Stream {
public:
    std::string push(const std::string & b) {
        s_ += b;
        size_t p = 0;
        while (p < s_.size()) {
            const size_t n = utf8_length(s_[p]);
            size_t k = 1;
            while (k < n && p + k < s_.size() && utf8_inside(s_[p + k])) k++;
            if (k < n && p + k == s_.size()) break;
            p += k;   // 壊れた並びは、次の文字を巻き込まずに、そこまでを渡す
        }
        std::string r = s_.substr(0, p);
        s_.erase(0, p);
        return r;
    }
    std::string rest() { return std::move(s_); }

private:
    std::string s_;
};
}
