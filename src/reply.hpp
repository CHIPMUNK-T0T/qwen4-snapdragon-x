// 生成した番号の列を、思考・文章・ツールの呼び出しに分け、イベントとして送る
#pragma once
#include "job.hpp"
#include <cstdio>
#include <random>

namespace qwen4 {
// 文章を送る前に、停止文字列を探す。停止文字列の途中かもしれない末尾は、はっきりするまで送らない
class StopText {
public:
    explicit StopText(const std::vector<std::string> & stop) : stop_(stop) {}
    std::string push(const std::string & s) {
        if (hit) return {};
        held_ += s;
        size_t at = std::string::npos;
        for (const auto & x : stop_) at = std::min(at, held_.find(x));
        if (at != std::string::npos) {
            hit = true;
            held_.resize(at);
            return std::move(held_);
        }
        size_t hold = 0;
        for (const auto & x : stop_)
            for (size_t k = std::min(x.size() - 1, held_.size()); k > hold; k--)
                if (held_.compare(held_.size() - k, k, x, 0, k) == 0) {
                    hold = k;
                    break;
                }
        while (hold && hold < held_.size() && ((uint8_t) held_[held_.size() - hold] & 0xC0) == 0x80) hold++;   // 文字の途中では切らない
        std::string r = held_.substr(0, held_.size() - hold);
        held_.erase(0, r.size());
        return r;
    }
    std::string rest() { return hit ? std::string() : std::move(held_); }
    bool hit = false;

private:
    const std::vector<std::string> & stop_;
    std::string held_;
};

// </think>, <tool_call>, </tool_call>
struct Marks {
    int think_end, call, call_end;
};

class ReplyWriter {
public:
    ReplyWriter(Job & j, const Tokenizer & t, const Marks & marks, Replies & replies)
        : j_(j), t_(t), marks_(marks), replies_(replies), stop_(j.stop), args_(call_, j.tools), thinking_(j.thinking) {
        if (!thinking_) body_.push_back(marks.think_end);   // 思考しないときの </think> は、生成ではなく書式が付けている
    }
    bool thinking() const { return thinking_; }

    // 生成した語を1つ受け取る。false なら生成を終える
    bool push(int id) {
        if (j_.cancel) return false;
        if (is_end(id)) {
            ended_ = true;
            return false;
        }
        j_.made++;
        body_.push_back(id);
        if (thinking_) {   // 停止文字列は、思考と呼び出しではなく文章だけに使う
            if (id == marks_.think_end) {
                say(utf8_.rest());
                thinking_ = false;
            } else say(utf8_.push(t_.bytes(id)));
            return true;
        }
        if (calling_) {
            if (id == marks_.call_end) return end_call();
            call_ += t_.bytes(id);
            if (j_.live) send_args();
            return true;
        }
        if (id == marks_.call && !j_.tools.empty()) {
            const std::string cut = utf8_.rest();
            whole_ = whole_ && cut.empty();
            tell(stop_.push(cut) + stop_.rest());
            blank_.clear();
            call_.clear();
            args_.begin();
            return calling_ = !stop_.hit;
        }
        tell(stop_.push(utf8_.push(t_.bytes(id))));
        return !stop_.hit;
    }
    // 残りを送り、finish_reason を返す
    std::string finish() {
        if (calling_) {   // 長さの上限で切れた呼び出しは、送り始めていなければ渡さない (どちらでも finish_reason は length になる)
            args_.push();
            const bool sent = broken(Fault(ended_ ? "missing_tool_call_end" : "cut_off", args_.name(), args_.key(),
                ended_ ? "the reply ended before </tool_call>" : "cut off by the length limit", call_, call_.size()));
            if (ended_ && !sent) say("<tool_call>" + call_);
        }
        const std::string tail = utf8_.rest();
        whole_ = whole_ && tail.empty() && !stop_.hit && !thinking_;
        if (thinking_) say(tail);
        else {
            tell(stop_.push(tail) + stop_.rest());
            say(blank_);
        }
        if (whole_) replies_.add(out_, body_);   // 途中で切れた文字や停止文字列があるときは、内容と番号の列が対応しない
        return !ended_ && !stop_.hit ? "length" : calls_ ? "tool_calls" : "stop";
    }

private:
    void say(const std::string & s) {
        if (s.empty()) return;
        (thinking_ ? out_.thought : out_.text) += s;
        j_.push(thinking_ ? Event::REASON : Event::TEXT, s);
    }
    void tell(const std::string & s) {   // ツールを使えるときは、末尾の空白を持っておき、続きが呼び出しなら捨てる
        if (j_.tools.empty()) return say(s);
        blank_ += s;
        const size_t n = blank_.find_last_not_of(" \t\r\n") + 1;
        say(blank_.substr(0, n));
        blank_.erase(0, n);
    }

    // 呼び出しが閉じた
    bool end_call() {
        calling_ = false;
        Call c;
        Fault f;
        std::string left;   // まだ送っていない引数
        bool ok = read_call(call_, j_.tools, c, &f);
        if (ok && !args_.rest(c.args, left)) {
            ok = false;
            f = Fault("stream_mismatch", c.name, "", "the arguments already sent do not match the finished call", call_, call_.size());
        }
        if (!ok && !broken(f)) {
            say("<tool_call>" + call_ + "</tool_call>");
            return true;
        }
        if (ok) {
            if (j_.live && args_.open()) j_.push(Event::ARGS, std::move(left));
            else deliver(c.name, left);
            if (!f.code.empty()) report(f, calls_ - 1);
            out_.calls.push_back(std::move(c));
        }
        if (j_.one_call) ended_ = true;
        return !j_.one_call;
    }
    // 引数の逐次送信。送った断片は取り消せないので、途中で崩れたり切れたりしたら、JSON として読めない形で終える
    // (アプリは読めない引数として扱い、実行しない。CallStream::spoil)。元の文章は重ねて送らない
    void send_args() {
        const bool was = args_.open();
        std::string a = args_.push();
        if (!was && args_.open()) deliver(args_.name(), "");
        if (!a.empty()) j_.push(Event::ARGS, std::move(a));
    }
    void deliver(const std::string & name, const std::string & args) {
        char id[40];
        snprintf(id, sizeof id, "call_%08x%08x%08x", random_(), random_(), random_());
        j_.push(Event::CALL,
            std::string("{\"id\":\"") + id + "\",\"type\":\"function\",\"function\":{\"name\":" + Json::quote(name) + ",\"arguments\":" + Json::quote(args)
                + "}}");
        calls_++;
    }
    void report(const Fault & f, int index) {
        fprintf(stderr, "%s\n", f.message().c_str());
        j_.push(Event::FAULT, f.json(index));
    }
    bool broken(const Fault & f) {   // 送り始めていたら true
        const bool sent = j_.live && args_.open();
        whole_ = false;
        report(f, sent ? calls_ - 1 : -1);
        if (sent) {
            const std::string end = args_.spoil();
            replies_.add_broken(args_.sent() + end, call_);
            j_.push(Event::ARGS, end);
        }
        return sent;
    }

    Job & j_;
    const Tokenizer & t_;
    const Marks marks_;
    Replies & replies_;
    Utf8Stream utf8_;
    StopText stop_;
    std::string call_;   // 書きかけの呼び出し (args_ が参照する)
    CallStream args_;
    std::string blank_;   // まだ送っていない末尾の空白
    Reply out_;
    std::vector<int> body_;   // 返答の番号の列
    int calls_ = 0;
    bool thinking_, calling_ = false;
    bool ended_ = false;   // モデルが自分で終えた (長さの上限ではない)
    bool whole_ = true;   // out_ と body_ が対応している
    std::random_device random_;
};
}
