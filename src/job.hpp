// 要求1件と、計算する側から接続の側へ送るイベント
#pragma once
#include "chat.hpp"
#include "grammar.hpp"
#include "sampler.hpp"
#include "vision.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen4 {
struct Cancelled {};
struct NoMemory : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Event {
    enum Kind {
        REASON,
        TEXT,
        CALL,   // text は {"id": ...} の形
        ARGS,   // 直前の CALL の引数の続き
        FAULT,   // 壊れた呼び出しの理由 (Fault::json)
        DONE,   // text は finish_reason
        FAIL,   // text はエラーの説明
    } kind;
    std::string text;
};
struct Job {
    // 入力
    std::vector<int> tok;
    int keep = 0;   // 返答の書き出しより前の長さ。ここまで読んだ状態を控える
    std::vector<int> shared;   // 他の会話と共通になりやすい出だしの長さ (短い順)
    std::vector<Image> images;
    std::vector<Bitmap> pixels;   // images と同じ順の、縮小済みの画像。会話の使い回しで読まずに済めば、埋め込みは計算しない
    // 生成
    int max_new = 0;
    bool greedy = false, thinking = false;
    bool live = false;   // 逐次出力。呼び出しの引数も、できた所から送る
    Sampler sampler;
    std::vector<std::string> stop;
    std::shared_ptr<const Grammar> grammar;   // 返答を縛る文法 (response_format と、strict のツール)。無ければ空
    std::vector<Json> tools;   // 空なら、呼び出しの印も普通の文字として扱う
    bool no_call = false, one_call = false;
    std::vector<int> force;   // 返答 (思考の後) の書き出しを決める番号の列
    // 進み具合。cached から下は、DONE を送る前に計算する側が書く
    std::atomic<bool> cancel{ false };
    std::atomic<int> read{ 0 };
    int cached = 0, made = 0, by_npu = 0;
    int error = 500;   // FAIL のときの HTTP の番号

    void push(Event::Kind k, std::string s) {
        {
            std::lock_guard l(mu_);
            q_.push_back({ k, std::move(s) });
        }
        cv_.notify_one();
    }
    std::deque<Event> take(std::chrono::milliseconds wait) {   // たまったイベント。無ければ wait だけ待つ
        std::deque<Event> q;
        std::unique_lock l(mu_);
        cv_.wait_for(l, wait, [&] { return !q_.empty(); });
        q.swap(q_);
        return q;
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Event> q_;
};
}
