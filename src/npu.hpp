// NPU で Prefill する部分。Qualcomm の GenieX に入っている署名済みの llama.cpp (223a76a1f) を実行時に読み込んで使う。
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace qwen4 {
// QSA の10層分の KV。先頭が位置0の行で、[from, to) の行が使える。K と V は1行 512 個、検索キーは1行 256 個 (前半128個が元の値) の F16
struct KvRows {
    int from = 0, to = 0;
    const uint8_t *k[10] = {}, *v[10] = {}, *ik[10] = {};
};
class Npu {
public:
    // dir: llama.dll のあるフォルダー。読み込み後に短い計算を1回行い、NPU 用の重みの並べ替えを終わらせる
    Npu(const std::string & dir, const std::string & model);
    ~Npu();
    // NPU 用のメモリにある重みの先頭 (Q4_T の並び)。CPU からも読める。書き換えないこと
    const uint8_t * weight(const std::string & name) const;
    // hidden を渡すと、末尾 HIDDEN_MAX トークン分の最終層の残差 [個数][8192] も返す (MTP 層のキャッシュを作るのに使う)
    static constexpr int HIDDEN_MAX = 4096;   // 1トークン 32KB なので 128MB まで
    // 会話の [from, n) を計算する。tok と n は会話の先頭からの全体。
    // take: 512トークン計算するごとに、増えた分の KV を受け取る (NPU のメモリを直接読む)。呼んだスレッドで動く。戻り値は DeltaNet の状態だけ (Model::finish_llama に渡す)
    // take が無いときは、KV も含む状態の全体を返す (調査用。Model::import_llama に渡す)
    // feed: from > 0 のとき、前半の [a, b) の状態を小分けに返す (Model::export_llama)。a == b なら DeltaNet の状態だけ
    // pos: 位置の番号 [n]。前に画像があると、列の番号とずれる。[from, n) の中に画像があってはならない
    using Feed = std::function<std::vector<uint8_t>(int, int)>;
    using Take = std::function<void(const KvRows &)>;
    std::vector<uint8_t> prefill(const int32_t * tok, int n, std::vector<float> * hidden = nullptr, int from = 0, const Feed & feed = {},
        const Take & take = {}, const int32_t * pos = nullptr);
    std::vector<double> step_s;
    double feed_s = 0, take_s = 0, open_s = 0;   // 直前の prefill のうち、状態を渡す時間、受け取る時間、KV の確保の時間。step_s: 512トークンごとの計算の時間
private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};
}
