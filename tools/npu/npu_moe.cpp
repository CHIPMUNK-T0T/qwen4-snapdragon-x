// Expert の行列積 (MUL_MAT_ID) だけを NPU で繰り返し、同じ入力なのに結果が変わる行と列を出す
// 重みは単位行列 (4bit で正確に表せる) なので、出力 = NPU が fp16 に直した入力。壊れた入力の位置と値がそのまま見える
// CHAIN=1 なら、モデルと同じ gate・up → silu → 掛け算 → down の並びにする (出力 = silu(x) * x の先頭 k 列)
// 使い方: npu_moe <DLLのフォルダー> [秒数=50] [k=512] [n=2048] [トークン数=512] [1グラフの演算数=16] [型 q4_0|q4_K|q8_0]。GGML_HEXAGON_* はそのまま伝わる
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char ** argv) {
    if (argc < 2) return 1;
    auto arg = [&](int i, int d) { return argc > i ? atoi(argv[i]) : d; };
    const bool chain = getenv("CHAIN") != nullptr;
    const double secs = arg(2, 50);
    const int k = arg(3, 512), n = arg(4, 2048), T = arg(5, 512), G = arg(6, 16), E = 256, U = 8;
    ggml_type ty = GGML_TYPE_Q4_0;
    if (argc > 7)
        for (int t = 0; t < GGML_TYPE_COUNT; t++)
            if (ggml_type_name((ggml_type) t) && !strcmp(ggml_type_name((ggml_type) t), argv[7])) ty = (ggml_type) t;
    ggml_log_set(
        [](ggml_log_level l, const char * t, void *) {
            if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr);
        },
        nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        auto d = ggml_backend_dev_get(i);
        if (!strncmp(ggml_backend_dev_name(d), "HTP", 3)) dev = d;
    }
    if (!dev) return 2;
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) return 2;
    ggml_context *cw = ggml_init({ 1 << 20, nullptr, true }), *cg = ggml_init({ 4 << 20, nullptr, true });
    ggml_tensor *w = ggml_new_tensor_3d(cw, ty, k, n, E), *x = ggml_new_tensor_3d(cg, GGML_TYPE_F32, k, U, T),
                *id = ggml_new_tensor_2d(cg, GGML_TYPE_I32, U, T);
    ggml_set_name(w, "blk.0.ffn_down_exps.weight");
    ggml_tensor *wu = nullptr, *wg = nullptr;
    if (chain) {
        x = ggml_new_tensor_3d(cg, GGML_TYPE_F32, n, 1, T);
        wu = ggml_new_tensor_3d(cw, ty, n, k, E);
        wg = ggml_new_tensor_3d(cw, ty, n, k, E);
        ggml_set_name(wu, "blk.0.ffn_up_exps.weight");
        ggml_set_name(wg, "blk.0.ffn_gate_exps.weight");
    }
    ggml_set_input(x);
    ggml_set_input(id);
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, be);
    if (!bw) return 3;
    ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto fill = [&](ggml_tensor * t) {
        const int c = (int) t->ne[0], m = (int) t->ne[1];
        std::vector<float> f((size_t) c * m);
        for (int r = 0; r < std::min(c, m); r++) f[(size_t) r * c + r] = 1;
        std::vector<uint8_t> q(ggml_row_size(ty, c) * m), all;
        const size_t z = ggml_quantize_chunk(ty, f.data(), q.data(), 0, m, c, nullptr);
        for (int e = 0; e < E; e++) all.insert(all.end(), q.begin(), q.begin() + z);
        ggml_backend_tensor_set(t, all.data(), 0, all.size());
    };
    fill(w);
    if (chain) {
        fill(wu);
        fill(wg);
    }
    ggml_cgraph * g = ggml_new_graph(cg);
    std::vector<ggml_tensor *> y;
    for (int i = 0; i < G; i++) {
        ggml_tensor * in = x;
        if (chain) {
            ggml_tensor *u = ggml_mul_mat_id(cg, wu, x, id), *ga = ggml_mul_mat_id(cg, wg, x, id);
            in = ggml_mul(cg, u, ggml_silu(cg, ga));
        }
        y.push_back(ggml_mul_mat_id(cg, w, in, id));
        ggml_set_output(y.back());
        ggml_build_forward_expand(g, y.back());
    }
    if (!ggml_backend_supports_op(be, y[0])) {
        printf("unsupported\n");
        return 4;
    }
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(ga, g)) return 5;
    std::mt19937 rng(1);
    std::normal_distribution<float> nd;
    std::vector<float> xv(ggml_nelements(x));
    for (float & v : xv) v = nd(rng);
    // 実際と同じく Expert の人気に偏りを付ける
    std::vector<int32_t> iv((size_t) U * T);
    std::vector<double> pop(E);
    for (double & p : pop) p = std::exp(nd(rng));
    std::discrete_distribution<int> pick(pop.begin(), pop.end());
    std::map<int, std::vector<int>> rows;
    for (int t = 0; t < T; t++)
        for (int u = 0; u < U; u++) {
            int e;
            do e = pick(rng);
            while (std::find(&iv[(size_t) t * U], &iv[(size_t) t * U] + u, e) != &iv[(size_t) t * U] + u);
            iv[(size_t) t * U + u] = e;
            rows[e].push_back(t * U + u);
        }
    std::vector<float> ref, out((size_t) n * U * T);
    double t0 = now(), busy = 0;
    long long ops = 0;
    int bad = 0, shown = 0;
    for (int pass = -2; pass < 0 || now() - t0 < secs; pass++) {
        if (pass == 0) t0 = now();
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * 4);
        ggml_backend_tensor_set(id, iv.data(), 0, iv.size() * 4);
        const double a = now();
        if (ggml_backend_graph_compute(be, g) != GGML_STATUS_SUCCESS) {
            printf("compute failed\n");
            return 6;
        }
        if (pass >= 0) busy += now() - a;
        for (int i = 0; i < G; i++) {
            ggml_backend_tensor_get(y[i], out.data(), 0, out.size() * 4);
            if (pass < 0) {
                if (pass == -1 && i == 0) {
                    ref = out;
                    size_t d = 0;
                    for (size_t q = 0; q < (size_t) U * T; q++)
                        for (int c = 0; c < std::min(k, n); c++) {
                            float v = chain ? xv[q / U * n + c] : xv[q * k + c];
                            if (chain) v = v * v / (1 + std::exp(-v));
                            d += std::abs(out[q * n + c] - v) > 1e-2f * (1 + std::abs(v));
                        }
                    printf("%s k %d n %d T %d: output is as expected except %zu values\n", ggml_type_name(ty), k, n, T, d);
                    fflush(stdout);
                }
                continue;
            }
            ops++;
            if (!memcmp(out.data(), ref.data(), out.size() * 4)) continue;
            bad++;
            if (shown++ >= 8) continue;
            printf("pass %d op %d:\n", pass, i);
            for (size_t q = 0; q < (size_t) U * T; q++)
                if (memcmp(&out[q * n], &ref[q * n], (size_t) n * 4)) {
                    const auto & rw = rows[iv[q]];
                    const int at = int(std::find(rw.begin(), rw.end(), (int) q) - rw.begin());
                    std::string s;
                    int cnt = 0, zero = 0, first = -1;
                    for (int c = 0; c < n; c++)
                        if (out[q * n + c] != ref[q * n + c]) {
                            if (first < 0) first = c;
                            cnt++;
                            zero += out[q * n + c] == 0;
                            if (s.empty() || c % 32 == 0 || (int) (c / 32) != atoi(s.c_str() + s.rfind(' ') + 1)) s += " " + std::to_string(c / 32);
                        }
                    std::string src;
                    for (size_t z = 0; z < (size_t) U * T; z++)
                        if (z != q && out[q * n + first] == ref[z * n + first]) {
                            const auto & rz = rows[iv[z]];
                            src += " expert " + std::to_string(iv[z]) + " row " + std::to_string(std::find(rz.begin(), rz.end(), (int) z) - rz.begin());
                        }
                    printf("  expert %d row %d of %zu: %d values wrong (%d are zero), column blocks%s; now %.4f should be %.4f%s%s\n", iv[q], at, rw.size(),
                        cnt, zero, s.c_str(), out[q * n + first], ref[q * n + first], src.empty() ? "" : " = same column of", src.c_str());
                    if (chain) {   // 壊れた64列の値を、up だけ・gate だけ・両方が別の行 (または 0) だった場合の値と比べる
                        std::vector<int> cs;
                        for (int c = 0; c < k; c++)
                            if (out[q * n + c] != ref[q * n + c]) cs.push_back(c);
                        auto sl = [](float v) { return v / (1 + std::exp(-v)); };
                        struct Hit {
                            double e;
                            std::string t;
                        };
                        std::vector<Hit> h;
                        for (int z = -1; z < U * T; z++)
                            for (int m = 0; m < 3; m++) {
                                double e = 0, p = 0;
                                for (int c : cs) {
                                    const float o = xv[(q / U) * n + c], a = z < 0 ? 0 : xv[(size_t) (z / U) * n + c],
                                                v = m == 0 ? a * sl(o)
                                        : m == 1           ? o * sl(a)
                                                           : a * sl(a),
                                                d = out[q * n + c] - v;
                                    e += d * d;
                                    p += out[q * n + c] * out[q * n + c];
                                }
                                std::string t = m == 0 ? "up" : m == 1 ? "gate" : "both";
                                if (z < 0) t += " = 0";
                                else {
                                    const auto & rz = rows[iv[z]];
                                    t += " from expert " + std::to_string(iv[z]) + " row " + std::to_string(std::find(rz.begin(), rz.end(), z) - rz.begin());
                                }
                                h.push_back({ std::sqrt(e / p), t });
                            }
                        for (int z = 0; z < T; z++)
                            for (int o = -(cs[0] / 32) * 32; cs.back() + o < n; o += 32)
                                if (o)
                                    for (int m = 0; m < 3; m++) {
                                        double e = 0, p = 0;
                                        for (int c : cs) {
                                            const float r = xv[(q / U) * n + c], a = xv[(size_t) z * n + c + o],
                                                        v = m == 0 ? a * sl(r)
                                                : m == 1           ? r * sl(a)
                                                                   : a * sl(a),
                                                        d = out[q * n + c] - v;
                                            e += d * d;
                                            p += out[q * n + c] * out[q * n + c];
                                        }
                                        h.push_back({ std::sqrt(e / p),
                                            std::string(m == 0 ? "up"
                                                    : m == 1   ? "gate"
                                                               : "both")
                                                + " from token " + std::to_string(z) + " shifted by " + std::to_string(o) + " columns" });
                                    }
                        // 計算前の値 (相手が正しいとしたときの up と silu(gate)) も出す
                        printf("    implied up:");
                        for (int z = 0; z < 6 && z < (int) cs.size(); z++) printf(" %.4f", out[q * n + cs[z]] / sl(xv[(q / U) * n + cs[z]]));
                        printf(" | implied silu(gate):");
                        for (int z = 0; z < 6 && z < (int) cs.size(); z++) printf(" %.4f", out[q * n + cs[z]] / xv[(q / U) * n + cs[z]]);
                        printf("\n");
                        std::sort(h.begin(), h.end(), [](const Hit & a, const Hit & b) { return a.e < b.e; });
                        for (int z = 0; z < 3; z++) printf("    fit %.4f: %s\n", h[z].e, h[z].t.c_str());
                        printf("    now/should:");
                        for (int z = 0; z < 6 && z < (int) cs.size(); z++) printf(" %.4f/%.4f", out[q * n + cs[z]], ref[q * n + cs[z]]);
                        printf("\n");
                    }
                }
            fflush(stdout);
        }
    }
    printf("RESULT %d of %lld ops wrong, %.2f ms per op\n", bad, ops, busy * 1e3 / ops);
    fflush(stdout);
    return 0;
}
