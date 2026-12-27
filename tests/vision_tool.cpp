// 画像の部分だけを動かす (本体のモデルは要らない)。vision_tool <mmproj.gguf|-> <画像> <最大トークン数> <出力.bin|-> [測る回数]
// 出力: i32 w, h (縮小後), 層ごとの出力の数, RGB [h][w][3], 各層の出力 [数][パッチ][1152], 埋め込み [トークン][2048]。mmproj が - なら RGB まで
#include "vision.hpp"
#include <chrono>
#include <cstdio>
int main(int argc, char ** argv) try {
    using namespace qwen4;
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); };
    if (argc < 5) {
        fprintf(stderr, "usage: vision_tool mmproj image max_tokens out.bin [repeat]\n");
        return 1;
    }
    std::vector<uint8_t> file;
    {
        FILE * f = fopen(argv[2], "rb");
        if (!f) throw std::runtime_error("cannot open image");
        uint8_t b[65536];
        for (size_t k; (k = fread(b, 1, sizeof b, f)) > 0;) file.insert(file.end(), b, b + k);
        fclose(f);
    }
    auto t = clk::now();
    const Bitmap raw = decode_image(file.data(), file.size());
    const double a = ms(t);
    t = clk::now();
    const Bitmap b = fit_image(raw, atoi(argv[3]));
    const double c = ms(t);
    t = clk::now();
    const auto key = image_key(b);
    printf("%dx%d -> %dx%d, %d tokens, decode %.1f ms, resize %.1f ms, hash %.1f ms %02x%02x%02x%02x\n", raw.w, raw.h, b.w, b.h, b.w * b.h / 1024, a, c, ms(t),
        key[0], key[1], key[2], key[3]);
    const bool vit = strcmp(argv[1], "-") != 0;
    std::vector<std::vector<float>> layers;
    std::vector<float> y;
    if (vit) {
        t = clk::now();
        Vision v(argv[1]);
        printf("load %.0f ms\n", ms(t));
        Pool pool(8, 4);
        for (int i = 0; i < (argc > 5 ? atoi(argv[5]) : 0); i++) {
            t = clk::now();
            y = v.encode(b, pool);
            printf("encode %.0f ms\n", ms(t));
        }
        v.tap = [&](const char *, int il, const float * x, int n) {
            if (il >= 0) layers.emplace_back(x, x + n);
        };
        const auto z = v.encode(b, pool);
        if (!y.empty() && y != z) {
            printf("NOT REPEATABLE\n");
            return 1;
        }
        y = z;
    }
    if (strcmp(argv[4], "-")) {
        FILE * f = fopen(argv[4], "wb");
        if (!f) throw std::runtime_error("cannot write");
        const int h[3] = { b.w, b.h, (int) layers.size() };
        fwrite(h, 4, 3, f);
        fwrite(b.px.data(), 1, b.px.size(), f);
        for (auto & l : layers) fwrite(l.data(), 4, l.size(), f);
        fwrite(y.data(), 4, y.size(), f);
        fclose(f);
    }
    return 0;
} catch (const std::exception & e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
