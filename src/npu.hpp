// 自作の NPU プログラム (src/htp/、tools/htp/device/npu.c) を呼ぶ。重みと会話の KV は CPU と同じメモリを使い、写しを持たない
#pragma once
#include "kv.hpp"
#include <arm_neon.h>
#include <cstdint>
#include <memory>
#include <string>

namespace qwen4 {
// pass の入力の置き場所。emb: 語の埋め込み [T][2048]、words: N-gram の表から引いた値 [T][2048]、rot: 位置 P - 3 からの cos と sin [3 + T][64]
struct NpuInput {
    float16_t *emb, *words;
    float * rot;
};
// 作ると、会話の KV (KvSegments) の置き場所も、NPU と共有するメモリになる。会話より後に壊すこと
class Npu : public KvMemory {
public:
    // dir: libq4npu_skel.so と、その署名 (libq4npu.cat) のあるフォルダー。model の重みを、共有するメモリに並べ替えて置く
    Npu(const std::string & dir, const std::string & model);
    ~Npu() override;
    const uint8_t * weight(const std::string & name) const;   // CPU からも読む (Q4_T / Q8_T の並び)。書き換えないこと
    uint8_t * get(size_t n) override;
    void put(uint8_t * p) override;

    // 1つの会話の続きを読む: state() と input(0) を書く → begin → pass を続ける → end → state() を読む。同時に使えるのは1つの会話だけ
    static constexpr int STEP = 512, HIDDEN_MAX = 4096;   // 一度に計算する数の上限。残差を返すのは末尾 HIDDEN_MAX トークンまで (1トークン 32KB)
    uint8_t * state() const;   // 会話の状態のうち、長さによらない分 (src/htp/layout.h の LAY_S)
    const NpuInput & input(int i) const;   // 2組。片方を計算する間に、もう片方を用意できる
    void begin(const KvSegments & kv, int n);   // n: 読み終わりの位置。NPU の電源とクロックを上げる
    const float16_t * pass(int i, int P, int T, bool want);   // input(i) を位置 P から T トークン計算する。want なら最後の残差 [T][4][2048] を返す
    void end() noexcept;
    double begin_s = 0, pass_s = 0, part_s[6] = {};   // 直前の begin からの時間。part_s: hc、DeltaNet、QSA、MoE、N-gram、その他
private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};
}
