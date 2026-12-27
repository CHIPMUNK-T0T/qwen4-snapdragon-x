// 会話の中の画像と、位置の番号 (M-RoPE)。列の番号 (KV の行、tokens の添字) と位置の番号は、画像があると別になる
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace qwen4 {
constexpr int IMAGE_PAD = 248056;   // <|image_pad|>
// 文章では3つとも同じ
struct Pos {
    int t, h, w;
    Pos(int p) : t(p), h(p), w(p) {}
    Pos(int a, int b, int c) : t(a), h(b), w(c) {}
};
// 列 at から rows * cols 個の <|image_pad|> を占める画像。key は大きさと画素のハッシュ。x は埋め込み [rows * cols][2048] で、読み終えたら捨ててよい
struct Image {
    int at = 0, rows = 0, cols = 0;
    std::array<uint8_t, 32> key{};
    std::shared_ptr<const std::vector<float>> x;
    int count() const { return rows * cols; }
    int end() const { return at + count(); }
};

// 列 i の位置。画像の中は、時間が画像の先頭の位置のまま、縦と横がその位置 + 行・列。画像の後は、行数と列数の大きいほうだけ進む
inline Pos place(const std::vector<Image> & v, int i) {
    int d = 0;
    for (const Image & m : v) {
        if (i < m.at) break;
        if (const int k = i - m.at, p = m.at - d; k < m.count()) return { p, p + k / m.cols, p + k % m.cols };
        d += m.count() - std::max(m.rows, m.cols);
    }
    return i - d;
}
// [from, n) を、画像の中とそれ以外に区切る。最初の区間の終わりと、そこが画像の中か (NPU で読むのは文章だけ)
struct Run {
    int to;
    bool image;
};
inline Run next_run(const std::vector<Image> & v, int from, int n) {
    for (const Image & m : v)
        if (m.end() > from) return from < m.at ? Run{ std::min(m.at, n), false } : Run{ std::min(m.end(), n), true };
    return { n, false };
}
// 2つの会話で、先頭 c 列のうち画像が同じところまでの長さ。番号の列だけでは、違う画像が同じ <|image_pad|> の並びになる
inline int same_images(const std::vector<Image> & a, const std::vector<Image> & b, int c) {
    for (size_t i = 0;; i++) {
        const int x = i < a.size() ? a[i].at : c, y = i < b.size() ? b[i].at : c, m = std::min(x, y);
        if (m >= c) return c;
        if (x != y || a[i].key != b[i].key) return m;
    }
}
}
