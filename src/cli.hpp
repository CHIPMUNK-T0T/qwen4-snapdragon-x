// コマンドラインで使うときの共通部分: 引数、入力、調査用の機能の入口。
#pragma once
#include "server.hpp"
#include "vision.hpp"
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace qwen4 {
struct Options : ServeOptions {
    Options() {   // 引数で決まる値。サーバーとして使うときの既定とは違う
        port = ctx = 0;
        draft = -1;
    }
    std::string model;
    std::vector<std::string> files;   // トークン番号の列のファイル。空なら文章で使う
    // 文章で使う (ask, system, images は UTF-8)
    std::string ask, system;
    std::vector<std::string> images;
    bool have_ask = false;
    int chat = 0;
    // 計算
    int n_gen = 0;   // 生成する数の上限
    int threads = 8, wide = 12, batch = 128;
    std::string npu_dir, mtp_path;
    bool npu_must = false;   // NPU を使えないときに、CPU に切り替えずに終わる
    // 調査用 (probe.cpp)
    std::string dump, image_dump, bench, deep, multi, npu_logits, mtp_dump, mtp_bench;
    int dump_from = 0, check = 0, both = 0, npu_check = 0, npu_repeat = 0, kv_from = 0;
};
Options parse_options(int argc, char ** argv);
std::string utf8(const wchar_t * w, int n = -1);   // n < 0 なら終わりの 0 まで
std::vector<int> read_tokens(const std::string & path);   // 空白で区切った番号の列
std::vector<uint8_t> read_file(const std::filesystem::path & path);

// 1回の実行で使うもの
struct Session {
    const Options & o;
    Model & m;
    Npu * npu;   // 使わないときは nullptr
    std::vector<int> tok;
    std::vector<Image> images;

    State state(int more) const;   // 入力と、その後の more トークンが入る状態
    // 会話の続きの count トークンを読む。長い文章は NPU、画像と短い文章は CPU で計算する
    void read(State & s, const int * add, int count);
    bool read_npu(State & s, const int * add, int count);   // 文章だけ。先読み層のキャッシュも作る。失敗したら false で、s は変わらない
};
// 途中結果のファイルの、行列1つ分の見出し。後ろに float を rows * cols 個書く。llama.cpp 側の tools/ref/dump_ref.cpp と同じ形式で、tools/dump.py で読む
void write_tensor_head(FILE * f, const std::string & name, int cols, int rows);
int probe(Session & s);   // 指定された調査用の機能を1つ行い、終了コードを返す。指定が無ければ -1
}
