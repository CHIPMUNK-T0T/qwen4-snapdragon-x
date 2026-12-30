// NPU (ggml-hexagon) で行列積だけを実行し、速さと CPU の ggml に対する誤差を測る
// 使い方: npu_matmul <llama_cpp の DLL があるフォルダー>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::vector<float> run(ggml_backend_dev_t dev, ggml_type ty, int n, int m, int T, const void * wd, size_t wn, const std::vector<float> & x, bool print) {
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) {
        printf("backend init failed\n");
        return {};
    }
    ggml_context *cw = ggml_init({ 1 << 20, nullptr, true }), *cg = ggml_init({ 1 << 20, nullptr, true });
    ggml_tensor *w = ggml_new_tensor_2d(cw, ty, n, m), *in = ggml_new_tensor_2d(cg, GGML_TYPE_F32, n, T);
    ggml_set_name(w, "w");
    ggml_set_input(in);
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, be);
    if (!bw) {
        printf("weight alloc failed\n");
        return {};
    }
    ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(w, wd, 0, wn);
    ggml_tensor * y = ggml_mul_mat(cg, w, in);
    ggml_cgraph * g = ggml_new_graph(cg);
    ggml_build_forward_expand(g, y);
    const bool sup = ggml_backend_supports_op(be, y);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    ggml_gallocr_alloc_graph(ga, g);
    std::vector<float> out((size_t) m * T);
    double best = 1e9, sum = 0;
    int cnt = 0;
    const double t0 = now();
    if (sup)
        while ((now() - t0 < 1.0 && cnt < 200) || cnt < 3) {
            const double a = now();
            ggml_backend_tensor_set(in, x.data(), 0, x.size() * 4);
            ggml_backend_graph_compute(be, g);
            ggml_backend_tensor_get(y, out.data(), 0, out.size() * 4);
            const double d = now() - a;
            best = std::min(best, d);
            sum += d;
            cnt++;
        }
    if (print) {
        if (!sup) printf("%s %s %dx%d T %d: unsupported\n", ggml_backend_dev_name(dev), ggml_type_name(ty), n, m, T);
        else
            printf("%s %-5s %dx%d T %3d: best %7.3f ms, mean %7.3f ms, %6.0f GMAC/s\n", ggml_backend_dev_name(dev), ggml_type_name(ty), n, m, T, best * 1e3,
                sum / cnt * 1e3, (double) n * m * T / best / 1e9);
    }
    ggml_gallocr_free(ga);
    ggml_backend_buffer_free(bw);
    ggml_free(cg);
    ggml_free(cw);
    ggml_backend_free(be);
    fflush(stdout);
    return out;
}
int main(int, char ** argv) {
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_dev_t npu = nullptr, cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        auto d = ggml_backend_dev_get(i);
        size_t f, t;
        ggml_backend_dev_memory(d, &f, &t);
        printf("device %s: %s, %.1f GB\n", ggml_backend_dev_name(d), ggml_backend_dev_description(d), t / 1e9);
        if (std::string(ggml_backend_dev_name(d)).rfind("HTP", 0) == 0) npu = d;
    }
    fflush(stdout);
    if (!npu) {
        printf("no NPU device\n");
        return 1;
    }
    std::mt19937 rng(1);
    std::normal_distribution<float> nd;
    for (ggml_type ty : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 })
        for (int m : { 2048, 12288 }) {
            const int n = 2048;
            std::vector<float> wf((size_t) n * m);
            for (float & v : wf) v = nd(rng) * 0.02f;
            std::vector<uint8_t> wd(ggml_row_size(ty, n) * m);
            const size_t wn = ggml_quantize_chunk(ty, wf.data(), wd.data(), 0, m, n, nullptr);
            for (int T : { 1, 32, 128, 512 }) {
                std::vector<float> x((size_t) n * T);
                for (float & v : x) v = nd(rng);
                auto a = run(npu, ty, n, m, T, wd.data(), wn, x, true);
                if (T == 128 && m == 2048 && !a.empty()) {
                    auto b = run(cpu, ty, n, m, T, wd.data(), wn, x, false);
                    std::vector<float> f((size_t) m * T);
                    double e = 0, ec = 0, s = 0;
                    for (int t = 0; t < T; t++)
                        for (int r = 0; r < m; r++) {
                            double z = 0;
                            for (int i = 0; i < n; i++) z += (double) wf[(size_t) r * n + i] * x[(size_t) t * n + i];
                            const size_t k = (size_t) t * m + r;
                            e += (a[k] - z) * (a[k] - z);
                            ec += (b[k] - z) * (b[k] - z);
                            s += z * z;
                        }
                    printf("   relative error against exact float product: NPU %.4f, CPU %.4f\n", std::sqrt(e / s), std::sqrt(ec / s));
                }
            }
        }
}
