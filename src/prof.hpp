// 区間ごとの経過時間 (スレッド0の壁時計)。環境変数 QWEN4_PROF=1 のときだけ集計する
#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
namespace qwen4 {
using Clock = std::chrono::steady_clock;
inline double seconds(Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); }
}
struct Prof {
    enum Id { HC, GDN_IN, GDN_CORE, GDN_OUT, QSA, ROUTER, EXPERTS, PLE, HEAD, DRAFT, OTHER, N };
    bool on = getenv("QWEN4_PROF") != nullptr;
    double t[N] = {};
    std::chrono::steady_clock::time_point last;
    bool draft = false;   // draft: 先読みの計算中。区間を問わず DRAFT に足す
    void start() {
        if (on) last = std::chrono::steady_clock::now();
    }
    void mark(Id i) {
        if (!on) return;
        auto n = std::chrono::steady_clock::now();
        t[draft ? DRAFT : i] += std::chrono::duration<double>(n - last).count();
        last = n;
    }
    void reset() {
        for (double & x : t) x = 0;
    }
    void print(int tokens) const {
        if (!on) return;
        static const char * nm[N] = { "hyper-connections", "deltanet in", "deltanet core", "deltanet out", "qsa", "router", "experts", "n-gram", "head",
            "draft (mtp)", "other" };
        double s = 0;
        for (double x : t) s += x;
        for (int i = 0; i < N; i++) fprintf(stderr, "  %-18s %7.2f ms/token %5.1f%%\n", nm[i], t[i] / tokens * 1e3, t[i] / s * 100);
        fprintf(stderr, "  %-18s %7.2f ms/token\n", "total", s / tokens * 1e3);
    }
};
