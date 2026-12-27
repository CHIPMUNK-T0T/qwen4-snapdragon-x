// コマンドラインで使うときの共通部分: 引数、入力、調査用の機能の入口。
#pragma once
#include "npu.hpp"
#include "qwen4.hpp"
#include "vision.hpp"
#include <chrono>
#include <string>
#include <vector>

namespace qwen4 {
struct Options {
    std::string model;
    std::vector<std::string> files;   // トークン番号の列のファイル。空なら文章で使う
    // 文章で使う (ask, system, images は UTF-8)
    std::string ask, system, effort = "off";
    std::vector<std::string> images;
    bool have_ask = false;
    int chat = 0, port = 0;
    // 計算
    int n_gen = 0;   // 生成する数の上限
    int max_new = 0;   // -n で指定された値。0 なら指定なし
    int ctx = 0, threads = 8, wide = 12, batch = 128, kv = 8, draft = -1, image_max = IMAGE_DEFAULT, keep_free = 2048;
    int npu_min = 1024;   // これより短い入力は CPU のほうが速い (tools/bench/turn_bench.cpp)
    std::string npu_dir, mtp_path, mmproj;
    // 調査用 (probe.cpp)
    std::string dump, image_dump, state_in, state_out, bench, deep, multi, mtp_dump, mtp_bench;
    int dump_from = 0, check = 0, both = 0, npu_check = 0, npu_repeat = 0, kv_from = 0;
};
Options parse_options(int argc, char ** argv);
std::string utf8(const wchar_t * w, int n = -1);   // n < 0 なら終わりの 0 まで
std::vector<int> read_tokens(const std::string & path);   // 空白で区切った番号の列
std::vector<uint8_t> read_file(const std::string & path);

using Clock = std::chrono::steady_clock;
inline double seconds(Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); }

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
    void read_npu(State & s, const int * add, int count);   // 文章だけ。先読み層のキャッシュも作る
};
int probe(Session & s);   // 指定された調査用の機能を1つ行い、終了コードを返す。指定が無ければ -1
}
