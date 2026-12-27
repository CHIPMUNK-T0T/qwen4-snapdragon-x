// 固定スレッドの fork-join。呼び出し側もスレッド0として働く。待機中は短く空回りし、長引けば OS に譲り、2 ms 仕事が無ければ眠る。
// 後半の extra 本は Wide がある間だけ働き、それ以外は眠っている (Prefill は全コア、生成は8本が速い)。
#pragma once
#include <atomic>
#include <chrono>
#include <exception>
#include <thread>
#include <utility>
#include <vector>
#include <arm_neon.h>
#include <arm_acle.h>

class Pool {
public:
    explicit Pool(int n, int extra = 0) : n_(n), all_(n + extra) {
        for (int i = 1; i < all_; i++) th_.emplace_back([this, i] { loop(i); });
    }
    struct Wide {
        Pool & p;
        bool old;
        explicit Wide(Pool & q) : p(q), old(q.wide_) { p.wide_ = true; }
        ~Wide() { p.wide_ = old; }
        Wide(const Wide &) = delete;
    };
    ~Pool() {
        stop_ = true;
        wake(0);
        wake(1);
        for (auto & t : th_) t.join();
    }
    int size() const { return wide_ ? all_ : n_; }

    // f(スレッド番号) を働いているスレッドで1回ずつ実行する
    template <class F> void run(F && f) {
        fn_ = [](void * c, int i) { (*static_cast<std::remove_reference_t<F> *>(c))(i); };
        ctx_ = (void *) &f;
        left_.store(size() - 1, std::memory_order_relaxed);
        wake(0);
        if (wide_ && all_ > n_) wake(1);
        work(0);
        for (int s = 0; left_.load(std::memory_order_acquire) != 0; s++) relax(s);
        if (failed_) {
            failed_ = false;
            std::rethrow_exception(std::exchange(error_, nullptr));
        }
    }
    // [0,n) を chunk 個ずつ取り合う。f(開始, 終了)
    template <class F> void chunks(int n, int chunk, F && f) {
        next_.store(0, std::memory_order_relaxed);
        run([&](int) {
            for (int a; (a = next_.fetch_add(chunk, std::memory_order_relaxed)) < n;) f(a, a + chunk < n ? a + chunk : n);
        });
    }

private:
    void work(int i) {   // 例外 (メモリ不足など) は、全員が終わってから run の呼び出し側に投げ直す
        try {
            fn_(ctx_, i);
        } catch (...) {
            if (!failed_.exchange(true)) error_ = std::current_exception();
        }
    }
    static void relax(int s) {
        if (s < 20000) __yield();
        else std::this_thread::yield();
    }
    struct Group {
        alignas(64) std::atomic<unsigned> gen{ 0 };
        alignas(64) std::atomic<int> sleepers{ 0 };
    };
    // gen と sleepers は、片方を書いてからもう片方を読む。両側とも seq_cst なので、起こし忘れは起きない
    void wake(int k) {
        Group & g = g_[k];
        g.gen.fetch_add(1);
        if (g.sleepers.load()) g.gen.notify_all();
    }
    unsigned next(Group & w, unsigned seen) {
        using clk = std::chrono::steady_clock;
        clk::time_point t0;
        unsigned g;
        for (int s = 0; (g = w.gen.load(std::memory_order_acquire)) == seen; s++) {
            relax(s);
            if (s < 20000) continue;
            const auto t = clk::now();
            if (s == 20000) t0 = t;
            else if (t - t0 > std::chrono::milliseconds(2)) {
                w.sleepers.fetch_add(1);
                w.gen.wait(seen);
                w.sleepers.fetch_sub(1);
                s = 20000;
                t0 = clk::now();
            }
        }
        return g;
    }
    void loop(int i) {
        unsigned seen = 0;
        Group & w = g_[i >= n_];
        for (;;) {
            seen = next(w, seen);
            if (stop_) return;
            work(i);
            left_.fetch_sub(1, std::memory_order_release);
        }
    }
    int n_, all_;
    bool wide_ = false;
    Group g_[2];
    void (*fn_)(void *, int) = nullptr;
    void * ctx_ = nullptr;
    alignas(64) std::atomic<int> left_{ 0 };
    alignas(64) std::atomic<int> next_{ 0 };
    std::atomic<bool> stop_{ false }, failed_{ false };
    std::exception_ptr error_;
    std::vector<std::thread> th_;   // 他のメンバーがすべてできてから起動する
};
