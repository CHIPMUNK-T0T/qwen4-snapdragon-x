// 会話の途中に add トークン (ツールの結果など) が足されたとき、最初の1語を出せるようになるまでの時間と電力量を、NPU と CPU で比べる。サーバーの読み方と同じ手順
// turn_bench <model.gguf> <mtp.gguf> <llama.dll のフォルダー> <tokens.txt> <会話の長さ> <add,add,...> [1条件の最短秒数]。ビルドは tools/bench/turn_bench.sh
#include "../../src/qwen4.hpp"
#include "../../src/npu.hpp"
#include "../../src/meter.hpp"
#include <chrono>
int main(int argc, char ** argv) try {
    using namespace qwen4; if (argc < 7) return 1; const int depth = atoi(argv[5]); const double least = argc > 7 ? atof(argv[7]) : 5;
    std::vector<int32_t> tok; { FILE * f = fopen(argv[4], "r"); if (!f) throw std::runtime_error("cannot open tokens"); int v; while (fscanf(f, "%d", &v) == 1) tok.push_back(v); fclose(f); }
    std::vector<int> adds; for (const char * p = argv[6]; *p; p += *p == ',') { char * e; adds.push_back((int) strtol(p, &e, 10)); if (e == p || adds.back() < 2 || depth + adds.back() > (int) tok.size()) throw std::runtime_error("bad list"); p = e; }
    Npu npu(argv[3], argv[1]); Model m(argv[1], 8, [&](const std::string & n) { return npu.weight(n); }, argv[2], 12);
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; double part[5] = {};   // NPU: KV の確保、状態を渡す、計算、受け取る、先読み層
    auto on_npu = [&](State & s, const int32_t * t, int n) { std::vector<float> h; const double a = now(); m.read_npu(s, npu, t, n, &h); const double b = now(); m.warm_mtp(s, h.data(), (int) (h.size() / HCD)); part[0] += npu.open_s; part[1] += npu.feed_s; part[2] += b - a - npu.open_s - npu.feed_s - npu.take_s; part[3] += npu.take_s; part[4] += now() - b; };
    const int most = *std::max_element(adds.begin(), adds.end()); State base(depth + most + 16); on_npu(base, tok.data(), depth); m.commit(base); const Prefix start(base); Meter mt; mt.idle("idle", 3000);
    for (size_t i = 0; i < adds.size(); i++) for (int k = 0; k < 2; k++) {
        const bool by = (k + i) % 2 == 0; const int n = adds[i]; double used = 0; int runs = 0; std::fill(part, part + 5, 0.0); const double lim = mt.cool(500, 15000); mt.start();   // 順番は条件ごとに入れ替える
        while (used < least) { State s(depth + n + 16); start.load(s); const auto t = std::chrono::steady_clock::now(); if (by) on_npu(s, &tok[(size_t) depth], n - 1); else m.prefill(s, &tok[(size_t) depth], n - 1, 128, false); m.prefill(s, &tok[(size_t) (depth + n - 1)], 1, 128); used += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); runs++; }
        printf("%s after %d: +%d tokens, first word in %.2f s, %d runs, limit %.0f%%\n", by ? "NPU" : "CPU", depth, n, used / runs, runs, lim); if (by) printf("  open %.2f, give %.2f, compute %.2f, take %.2f, draft layer %.2f s\n", part[0] / runs, part[1] / runs, part[2] / runs, part[3] / runs, part[4] / runs); if (mt.stop(by ? "NPU" : "CPU", n * runs) > 1) printf("  CONTAMINATED\n"); fflush(stdout);
    }
    return 0;
} catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
