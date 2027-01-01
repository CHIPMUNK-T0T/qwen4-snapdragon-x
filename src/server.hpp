// OpenAI 互換の API。この PC の中 (127.0.0.1) からだけ接続できる
#pragma once
#include "npu.hpp"
#include "qwen4.hpp"
#include "tokenizer.hpp"

namespace qwen4 {
struct ServeOptions {
    int port = 8080, ctx = 262144, kv = 8, slots = 4, draft = 2;
    int npu_min = 128;   // これより短い入力は CPU のほうが速い (--deep で測る)
    int max_new = 0;   // -n の値。要求に max_tokens が無いときの上限になる。0 なら指定なし (文脈の残り全部)
    int image_max = 1024;   // 画像1枚の最大トークン数。計算はほぼトークン数の2乗で増える
    int keep_free = 2048;   // PC に空けておくメモリ (MB)。小さい要求 (conversations.cpp の SMALL 以下) は、これを割っても受ける
    std::string effort = "off";
    std::string mmproj;   // 画像用の重み。空なら画像を断る
};
// ポートを確保する。モデルを読む前に呼ぶ: 使用中なら例外になるので、2つ目のサーバーが重みを全部載せてから止まることがない。接続を受け付けるのは serve から
void take_port(int port);
int serve(Model & m, Npu * npu, const Tokenizer & t, const ServeOptions & o);   // Ctrl+C で終わる
}
