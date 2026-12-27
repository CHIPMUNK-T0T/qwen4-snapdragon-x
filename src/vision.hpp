// 画像入力。PNG / JPEG / WebP を復号し、公式と同じ大きさに縮小し、ViT (27層) で本体の埋め込み [トークン][2048] にする。
#pragma once
#include "image.hpp"
#include "pack.hpp"
#include "pool.hpp"
#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace qwen4 {
constexpr int IMAGE_MIN = 64, IMAGE_LIMIT = 16384;   // 1枚のトークン数の下限と上限 (公式の 65,536 と 16,777,216 画素)
constexpr int IMAGE_DEFAULT = 1024;   // 1枚のトークン数の既定の上限。計算はほぼトークン数の2乗で増える

// RGB、行の間に隙間なし
struct Bitmap {
    int w = 0, h = 0;
    std::vector<uint8_t> px;
};
Bitmap decode_image(const uint8_t * data, size_t size);   // 読めない画像と大きすぎる画像は例外。EXIF の向きを直し、透明な所は白にする
Bitmap fit_image(const Bitmap & in, int max_tokens);   // 縦横を 32 の倍数にする (公式の smart_resize と、torchvision の uint8 bicubic + antialias)
std::array<uint8_t, 32> image_key(const Bitmap & b);   // 大きさと画素の SHA-256。会話の使い回しで、同じ画像かを見分ける

class Vision {
public:
    explicit Vision(const std::string & mmproj);
    // b は fit_image の結果。返り値は [h/32 * w/32][2048]。pause は層の切れ目で呼ぶ (この間にスレッドを他の計算に使ってよい)
    std::vector<float> encode(const Bitmap & b, Pool & pool, const std::function<void()> & pause = {}) const;
    std::function<void(const char *, int, const float *, int)> tap;   // 途中結果の書き出し (照合用)
private:
    // Q8_0 と偏り
    struct Dense {
        Mat w;
        std::vector<float> b;
    };
    struct Norm {
        std::vector<float> w, b;
    };
    struct Block {
        Norm n1, n2;
        Dense qkv, out, up, down;
    };
    std::vector<Block> l_;
    Norm post_;
    Dense m0_, m2_;
    std::vector<float> patch_, pbias_, pos_;
    std::unique_ptr<uint8_t, void (*)(uint8_t *)> arena_{ nullptr, [](uint8_t *) {} };
};
}
