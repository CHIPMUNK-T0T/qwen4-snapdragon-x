// Repeats a small MoE-like graph on the Hexagon backend and compares every result with the first one.
//   out = down( up(x) * silu(gate(x)) ), all three are MUL_MAT_ID with Q4_0 identity weights.
// The input never changes, so every pass must give the same bytes.
// usage: hexagon-mmid-repro <directory with the ggml libraries> [seconds=150]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    if (argc < 2) {
        printf("usage: %s <library directory> [seconds]\n", argv[0]);
        return 1;
    }
    const double seconds = argc > 2 ? atof(argv[2]) : 150;
    const int n_embd = 2048, n_ff = 512, n_expert = 256, n_used = 8, n_tokens = 128, n_graph_ops = 24;

    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (!strncmp(ggml_backend_dev_name(d), "HTP", 3)) dev = d;
    }
    ggml_backend_t backend = dev ? ggml_backend_dev_init(dev, nullptr) : nullptr;
    if (!backend) {
        printf("no Hexagon device\n");
        return 2;
    }

    ggml_context * ctx_w = ggml_init({ 1 << 20, nullptr, true });
    ggml_context * ctx_g = ggml_init({ 4 << 20, nullptr, true });
    ggml_tensor * w_up = ggml_new_tensor_3d(ctx_w, GGML_TYPE_Q4_0, n_embd, n_ff, n_expert);
    ggml_tensor * w_gate = ggml_new_tensor_3d(ctx_w, GGML_TYPE_Q4_0, n_embd, n_ff, n_expert);
    ggml_tensor * w_down = ggml_new_tensor_3d(ctx_w, GGML_TYPE_Q4_0, n_ff, n_embd, n_expert);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    if (!buf) {
        printf("cannot allocate the weights\n");
        return 3;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (ggml_tensor * t : { w_up, w_gate, w_down }) {
        const int c = (int) t->ne[0], r = (int) t->ne[1];
        std::vector<float> eye((size_t) c * r);
        for (int i = 0; i < std::min(c, r); i++) eye[(size_t) i * c + i] = 1.0f;
        std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q4_0, c) * r), all;
        ggml_quantize_chunk(GGML_TYPE_Q4_0, eye.data(), q.data(), 0, r, c, nullptr);
        for (int e = 0; e < n_expert; e++) all.insert(all.end(), q.begin(), q.end());
        ggml_backend_tensor_set(t, all.data(), 0, all.size());
    }

    ggml_tensor * x = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, n_embd, 1, n_tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx_g, GGML_TYPE_I32, n_used, n_tokens);
    ggml_set_input(x);
    ggml_set_input(ids);
    ggml_cgraph * graph = ggml_new_graph(ctx_g);
    std::vector<ggml_tensor *> outs;
    for (int i = 0; i < n_graph_ops; i++) {
        ggml_tensor * up = ggml_mul_mat_id(ctx_g, w_up, x, ids);
        ggml_tensor * gate = ggml_mul_mat_id(ctx_g, w_gate, x, ids);
        ggml_tensor * out = ggml_mul_mat_id(ctx_g, w_down, ggml_mul(ctx_g, up, ggml_silu(ctx_g, gate)), ids);
        ggml_set_output(out);
        ggml_build_forward_expand(graph, out);
        outs.push_back(out);
    }
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(galloc, graph)) {
        printf("cannot allocate the graph\n");
        return 3;
    }

    std::mt19937 rng(1);
    std::normal_distribution<float> normal;
    std::vector<float> xv((size_t) n_embd * n_tokens);
    for (float & v : xv) v = normal(rng);
    std::vector<double> weight(n_expert);
    for (double & p : weight) p = std::exp(normal(rng));
    std::discrete_distribution<int> pick(weight.begin(), weight.end());
    std::vector<int32_t> idv((size_t) n_used * n_tokens);
    for (int t = 0; t < n_tokens; t++)
        for (int u = 0; u < n_used; u++) {
            int32_t * row = &idv[(size_t) t * n_used];
            do row[u] = pick(rng);
            while (std::find(row, row + u, row[u]) != row + u);
        }

    auto silu = [](float v) { return v / (1.0f + std::exp(-v)); };
    std::vector<float> ref, out((size_t) n_embd * n_used * n_tokens);
    int n_bad = 0, n_total = 0;
    double t0 = 0;
    for (int pass = 0; pass < 3 || now() - t0 < seconds; pass++) {
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
        ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * sizeof(int32_t));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            printf("compute failed\n");
            return 4;
        }
        if (pass == 1) {
            ggml_backend_tensor_get(outs[0], out.data(), 0, out.size() * sizeof(float));
            ref = out;
            t0 = now();
        }
        if (pass < 2) continue;
        for (int i = 0; i < n_graph_ops; i++) {
            ggml_backend_tensor_get(outs[i], out.data(), 0, out.size() * sizeof(float));
            n_total++;
            if (!memcmp(out.data(), ref.data(), out.size() * sizeof(float))) continue;
            n_bad++;
            for (int r = 0; r < n_used * n_tokens; r++) {
                const float *a = &out[(size_t) r * n_embd], *b = &ref[(size_t) r * n_embd], *in = &xv[(size_t) (r / n_used) * n_embd];
                int first = -1, last = -1;
                for (int c = 0; c < n_embd; c++)
                    if (a[c] != b[c]) {
                        if (first < 0) first = c;
                        last = c;
                    }
                if (first < 0) continue;
                printf("pass %d op %d expert %d token %d: columns %d..%d differ", pass, i, idv[r], r / n_used, first, last);
                if (first >= 64 && last < n_ff) {
                    // relative error if up or gate holds the values of the 64 columns before
                    double e_up = 0, e_gate = 0, sum = 0;
                    for (int c = first; c <= last; c++) {
                        e_up += std::pow(a[c] - in[c - 64] * silu(in[c]), 2);
                        e_gate += std::pow(a[c] - in[c] * silu(in[c - 64]), 2);
                        sum += a[c] * a[c];
                    }
                    printf(", error if shifted by 64 columns: up %.4f, gate %.4f", std::sqrt(e_up / sum), std::sqrt(e_gate / sum));
                }
                printf("\n");
            }
            fflush(stdout);
        }
    }
    printf("%d of %d results differ\n", n_bad, n_total);
    fflush(stdout);
    return n_bad != 0;
}
