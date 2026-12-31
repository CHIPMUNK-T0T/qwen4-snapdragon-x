// HTTP/1.1 の接続1本の読み書き。中身 (経路や JSON) は知らない
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <atomic>
#include <string>
#include <string_view>
#include <unordered_map>

namespace qwen4 {
struct Request {
    std::string method, path, body;   // path は ? より前だけ
    std::unordered_map<std::string, std::string> head;   // 名前は小文字
    bool keep = true;   // 応答の後も、この接続を使い続ける
    bool old = false;   // HTTP/1.0

    bool has(const char * name) const { return head.count(name) != 0; }
    std::string value(const char * name) const {
        const auto it = head.find(name);
        return it == head.end() ? std::string() : it->second;
    }
};
std::string lower(std::string_view s);

class Connection {
public:
    Connection(SOCKET s, const std::atomic<bool> & stopping);
    ~Connection();
    Connection(const Connection &) = delete;
    bool read(Request & r);   // 1つの要求を読む。相手が閉じたか、次の要求が来ないまま時間が過ぎたら false。書式がおかしければ Refused
    bool send(std::string_view b);
    bool closed();   // 計算の途中で相手がいなくなったか
private:
    int wait(int ms);
    bool more(int seconds);   // 続きを受け取る
    void need(size_t n);   // in_ に n バイトたまるまで受け取る
    size_t line_end(size_t limit, const char * error);
    void read_head(Request & r);
    void read_chunks(std::string & body);
    [[noreturn]] void too_large(int status, const char * what);
    SOCKET s_;
    const std::atomic<bool> & stopping_;
    std::string in_;   // 受け取って、まだ使っていない分
    bool gone_ = false;
    bool unread_ = false;   // 大きすぎて断り、相手がまだ送っている
};
}
