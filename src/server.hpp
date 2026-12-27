// OpenAI 互換の API。この PC の中 (127.0.0.1) からだけ接続できる
#pragma once
#include "npu.hpp"
#include "qwen4.hpp"
#include "tokenizer.hpp"

namespace qwen4 {
// max_new: 要求に max_tokens が無いときの上限 (0 = 文脈の残り全部)。mmproj: 画像用の重み。空なら画像を断る。image_max: 画像1枚の最大トークン数
// keep_free: PC に必ず空けておくメモリ (MB)
struct ServeOptions {
    int port = 8080, ctx = 262144, kv = 8, slots = 4, draft = 2, npu_min = 1024, max_new = 0;
    std::string effort = "off", mmproj;
    int image_max = 1024, keep_free = 2048;
};
// ポートを確保する。モデルを読む前に呼ぶ: 使用中なら例外になるので、2つ目のサーバーが重みを全部載せてから止まることがない。接続を受け付けるのは serve から
void take_port(int port);
int serve(Model & m, Npu * npu, const Tokenizer & t, const ServeOptions & o);   // Ctrl+C で終わる
}
