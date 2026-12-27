// 区間の電力と、他のプログラムが使った CPU を測る (Windows の Energy Meter の累積値。測定専用)
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <pdh.h>
#include <cstdio>
#include <stdexcept>
#ifdef _MSC_VER
#pragma comment(lib, "pdh.lib")
#endif
struct Meter {
    // SYS = PC 全体、PSU = 充電端子からの入力、残りは CPU の3クラスタ。Energy の単位は pWh、Time は ms
    static constexpr int N = 5;
    struct Snap {
        double e[N], t[N], wall, idle, total, own;
    };
    PDH_HQUERY q = nullptr;
    PDH_HCOUNTER c[2 * N], lim = nullptr;
    Snap a{};
    Meter() {
        const wchar_t * name[N] = { L"SYS", L"PSU_USB", L"CPU_CLUSTER_0", L"CPU_CLUSTER_1", L"CPU_CLUSTER_2" };
        if (PdhOpenQueryW(nullptr, 0, &q)) throw std::runtime_error("PdhOpenQuery failed");
        for (int i = 0; i < 2 * N; i++) {
            wchar_t p[96];
            swprintf(p, 96, L"\\Energy Meter(%ls)\\%ls", name[i % N], i < N ? L"Energy" : L"Time");
            if (PdhAddEnglishCounterW(q, p, 0, &c[i])) throw std::runtime_error("energy counter not found");
        }
        if (PdhAddEnglishCounterW(q, L"\\Processor Information(_Total)\\% Performance Limit", 0, &lim))
            throw std::runtime_error("performance limit counter not found");
    }
    // 熱による CPU の性能上限 (%)。連続して計算すると 60% 前後まで下がり、速度が半分になることがある
    double limit() {
        PdhCollectQueryData(q);
        PDH_FMT_COUNTERVALUE v{};
        return PdhGetFormattedCounterValue(lim, PDH_FMT_DOUBLE, nullptr, &v) ? -1 : v.doubleValue;
    }
    double cool(double min_ms, double max_ms) {
        const double t = wall();
        Sleep((DWORD) min_ms);
        double l;
        while ((l = limit()) < 99 && (wall() - t) * 1e3 < max_ms) Sleep(1000);
        return l;
    }
    ~Meter() {
        if (q) PdhCloseQuery(q);
    }
    static double ft(const FILETIME & f) { return ((double) f.dwHighDateTime * 4294967296.0 + f.dwLowDateTime) * 1e-7; }
    static double wall() {
        LARGE_INTEGER t, f;
        QueryPerformanceCounter(&t);
        QueryPerformanceFrequency(&f);
        return (double) t.QuadPart / (double) f.QuadPart;
    }
    Snap snap() {
        Snap s{};
        PdhCollectQueryData(q);
        for (int i = 0; i < 2 * N; i++) {
            PDH_RAW_COUNTER r{};
            DWORD ty;
            PdhGetRawCounterValue(c[i], &ty, &r);
            (i < N ? s.e : s.t)[i % N] = (double) r.FirstValue;
        }
        FILETIME i, k, u, x, y;
        GetSystemTimes(&i, &k, &u);
        s.idle = ft(i);
        s.total = ft(k) + ft(u);
        GetProcessTimes(GetCurrentProcess(), &x, &y, &k, &u);
        s.own = ft(k) + ft(u);
        s.wall = wall();
        return s;
    }
    void start() { a = snap(); }
    double stop(const char * what, int tokens) {   // 他のプログラムが使ったコア数を返す。1 を超えたら、その値は使わない
        const Snap b = snap();
        const double s = b.wall - a.wall, own = (b.own - a.own) / s, busy = (b.total - a.total - (b.idle - a.idle)) / s;
        double w[N];
        for (int i = 0; i < N; i++) {
            const double t = (b.t[i] - a.t[i]) * 1e-3;
            w[i] = t > 0 ? (b.e[i] - a.e[i]) * 3.6e-9 / t : 0;
        }
        fprintf(stderr, "METER %-4s %5d tokens %7.3f s %7.1f tok/s | SYS %5.1f W PSU %5.1f W CPU %5.1f W | cores own %4.1f other %4.1f | meter %.2f s\n", what,
            tokens, s, tokens / s, w[0], w[1], w[2] + w[3] + w[4], own, busy - own, (b.t[0] - a.t[0]) * 1e-3);
        fflush(stderr);
        return busy - own;
    }
    void idle(const char * what, int ms) {
        start();
        Sleep(ms);
        stop(what, 0);
    }
};
