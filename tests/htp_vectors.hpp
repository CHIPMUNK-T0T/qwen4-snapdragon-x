// NPU のカーネルの正解を作るプログラム (htp_vectors*.cpp) で共通の部分
#pragma once
#include "gguf.hpp"
#include "htp_files.h"
#include "ops.hpp"
#include "pack.hpp"
#include <cstdio>
#include <random>
using Bytes = std::vector<uint8_t>;
static void read_floats(const char * path, std::vector<float> & v) {   // 先頭の v.size() 個
    FILE * f = fopen(path, "rb");
    const bool ok = f && fread(v.data(), 4, v.size(), f) == v.size();
    if (f) fclose(f);
    if (!ok) throw std::runtime_error(std::string("cannot read ") + path);
}
class Out {   // 正解のファイル
public:
    explicit Out(const char * path) : f_(fopen(path, "wb")) {
        if (!f_) throw std::runtime_error(std::string("cannot write ") + path);
    }
    ~Out() { fclose(f_); }
    template <class T> void put(const T * p, size_t n) { fwrite(p, sizeof *p, n, f_); }
    template <class T> void put(const std::vector<T> & v) { put(v.data(), v.size()); }

private:
    FILE * f_;
};
struct Weights {   // 行列1つ。q: NPU と CPU で共有する並び、f: 1つずつの値 [m][n]
    int n, m;
    Type type;
    Bytes q;
    std::vector<float> f;
};
static Weights open(const Tensor & w, int e) {   // Q4_K → Q4_T、Q8_0 → Q8_T
    Weights o{ (int) w.ne[0], (int) w.ne[1], w.type == Q4_K ? Q4_T : Q8_T, {}, {} };
    const size_t rb = row_bytes(w.type, o.n), tile = o.type == Q4_T ? TILE_BYTES : TILE8_BYTES;
    o.q.resize(tile_stride(o.type, o.n) * o.m / 32);
    o.f.resize((size_t) o.n * o.m);
    for (int r = 0; r < o.m; r++)
        for (int c = 0; c < o.n; c++) {
            const int j = c % 32;
            uint8_t * t = o.q.data() + tile_stride(o.type, o.n) * (r / 32) + (size_t) (c / 32) * tile;
            const uint8_t * row = w.data + rb * ((size_t) o.m * e + r);
            float & v = o.f[(size_t) r * o.n + c];
            if (o.type == Q8_T) {
                const uint8_t * b = row + c / 32 * 34;
                t[j / 4 * 128 + r % 32 * 4 + j % 4] = b[2 + j];
                memcpy(t + 1024 + r % 32 * 2, b, 2);
                v = f16(b) * (float) (int8_t) b[2 + j];
                continue;
            }
            const uint8_t *b = row + c / 256 * 144, *s = b + 4;
            const int i = c % 256 / 32, q = b[16 + i / 2 * 32 + j], x = i & 1 ? q >> 4 : q & 15;
            t[j / 8 * 128 + r % 32 * 4 + j % 4] |= x << (j & 4 ? 4 : 0);
            const int ls = i < 4 ? s[i] & 63 : (s[i + 4] & 15) | ((s[i - 4] >> 6) << 4), lm = i < 4 ? s[i + 4] & 63 : (s[i + 4] >> 4) | ((s[i] >> 6) << 4);
            const float16_t d[2] = { (float16_t) (f16(b) * ls), (float16_t) (-f16(b + 2) * lm) };
            memcpy(t + 512 + r % 32 * 4, d, 4);
            v = (float) d[0] * x + (float) d[1];
        }
    return o;
}
static std::vector<double> mul(const float * w, int n, int m, const std::vector<double> & x) {
    std::vector<double> y(m, 0);
    for (int r = 0; r < m; r++)
        for (int c = 0; c < n; c++) y[r] += (double) w[(size_t) r * n + c] * x[c];
    return y;
}
static std::vector<float> mul_cpu(const Weights & w, const float * x) {
    std::vector<float> y(w.m);
    Input in;
    in.set(x, w.n);
    in.prepare(w.type);
    for (int s = 0; s < w.m / 32; s++) mul_group({ w.type, w.n, w.m, w.q.data(), tile_stride(w.type, w.n) }, s, in, &y[s * 32]);
    return y;
}
