// NPU 用のメモリに置かれた Q4_K の重み (32行×32列のタイル) を CPU が直接読んで行列積を計算する速さを、自作エンジンの並びと比べる
// 使い方: share_bench <llama_cpp の DLL があるフォルダー> <model.gguf>
#include "../../src/pack.hpp"
#include "../../src/gguf.hpp"
#include "../../src/pool.hpp"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
constexpr size_t TILE = 640;
// 32行分。タイルは { 4bit 512バイト = [4][32行][4列]、下位が列 p*8+j、上位が列 p*8+4+j } と { 倍率, 下駄 (f16) } × 32行
static inline void mul32_tile(const uint8_t * w, const Input & in, float * y) {
    const uint8x16_t lo = vdupq_n_u8(15); float32x4_t sum[8]; for (auto & s : sum) s = vdupq_n_f32(0); const int8_t * x = in.qk.data();
    for (int k = 0; k < in.n / 32; k++, w += TILE, x += 32) {
        int32x4_t a[8]; for (auto & v : a) v = vdupq_n_s32(0); const int8x16_t x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16);
        #define PLANE(p, X, L0, L1) for (int r = 0; r < 8; r++) { const uint8x16_t v = vld1q_u8(w + (p) * 128 + r * 16); a[r] = vdotq_laneq_s32(vdotq_laneq_s32(a[r], vreinterpretq_s8_u8(vandq_u8(v, lo)), X, L0), vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), X, L1); }
        PLANE(0, x0, 0, 1) PLANE(1, x0, 2, 3) PLANE(2, x1, 0, 1) PLANE(3, x1, 2, 3)
        #undef PLANE
        const float d = in.dk[k / 8], b = d * in.bs[k];
        for (int r = 0; r < 8; r += 2) {
            const float16x8x2_t s = vld2q_f16((const float16_t *) (w + 512) + r * 8);
            sum[r]     = vfmaq_n_f32(vfmaq_f32(sum[r],     vcvt_f32_f16(vget_low_f16(s.val[0])),  vmulq_n_f32(vcvtq_f32_s32(a[r]), d)),     vcvt_f32_f16(vget_low_f16(s.val[1])),  b);
            sum[r + 1] = vfmaq_n_f32(vfmaq_f32(sum[r + 1], vcvt_f32_f16(vget_high_f16(s.val[0])), vmulq_n_f32(vcvtq_f32_s32(a[r + 1]), d)), vcvt_f32_f16(vget_high_f16(s.val[1])), b);
        }
    }
    for (int r = 0; r < 8; r++) vst1q_f32(y + r * 4, sum[r]);
}
int main(int argc, char ** argv) {
    if (argc < 3) return 1; ggml_backend_load_all_from_path(argv[1]); ggml_backend_dev_t npu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) { auto d = ggml_backend_dev_get(i); if (!strncmp(ggml_backend_dev_name(d), "HTP", 3)) { npu = d; break; } } if (!npu) { printf("no NPU\n"); return 2; }
    constexpr int N = 2048, M = 512 * 256, W = 8; Gguf g(argv[2]); ggml_backend_t be = ggml_backend_dev_init(npu, nullptr); if (!be) return 3;
    ggml_context * cw = ggml_init({ 1 << 20, nullptr, true }); ggml_tensor * w[W]; for (auto & t : w) t = ggml_new_tensor_3d(cw, GGML_TYPE_Q4_K, N, 512, 256);
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, be); if (!bw) { printf("alloc failed\n"); return 4; } ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const size_t gs = pack_stride(Q4_K, N), strip = N / 32 * TILE, tiled = strip * M / 32; std::vector<uint8_t> own(gs * M / 4 * W), copy(tiled * W); Pool pool(8);
    // NPU 側の並べ替えは最初の計算で行われるので、書き込んだ後に1回だけ計算させる
    auto touch = [&](ggml_tensor * t) { ggml_context * cg = ggml_init({ 1 << 20, nullptr, true }); ggml_tensor * in = ggml_new_tensor_3d(cg, GGML_TYPE_F32, N, 1, 256); ggml_set_input(in); ggml_tensor * y = ggml_mul_mat(cg, t, in); ggml_cgraph * gr = ggml_new_graph(cg); ggml_build_forward_expand(gr, y); ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be)); ggml_gallocr_alloc_graph(ga, gr); std::vector<float> z((size_t) N * 256, 1.0f); ggml_backend_tensor_set(in, z.data(), 0, z.size() * 4); if (ggml_backend_graph_compute(be, gr) != GGML_STATUS_SUCCESS) printf("NPU compute failed\n"); ggml_backend_synchronize(be); ggml_gallocr_free(ga); ggml_free(cg); };
    for (int i = 0; i < W; i++) { const Tensor & t = g.get("blk." + std::to_string(10 + i / 2) + (i & 1 ? ".ffn_up_exps.weight" : ".ffn_gate_exps.weight"), N, 512, 256); ggml_backend_tensor_set(w[i], t.data, 0, row_bytes(Q4_K, N) * M); touch(w[i]); pool.chunks(M / 4, 1024, [&](int a, int b) { for (int k = a; k < b; k++) pack4(Q4_K, N, t.data + row_bytes(Q4_K, N) * 4 * k, &own[gs * ((size_t) i * M / 4 + k)]); }); memcpy(&copy[tiled * i], w[i]->data, tiled); }
    std::mt19937 rng(1); std::normal_distribution<float> nd; std::vector<float> x(N), ya(M), yb(M), yr(M); for (float & v : x) v = nd(rng); Input in; in.set(x.data(), N); in.prepare(Q4_K);
    for (int k = 0; k < M / 4; k++) mul4_q4k(&own[gs * k], in, &ya[k * 4]); for (int k = 0; k < M / 32; k++) mul32_tile((const uint8_t *) w[0]->data + strip * k, in, &yb[k * 32]);
    double e = 0, s = 0; for (int i = 0; i < M; i++) { e += (ya[i] - yb[i]) * (double) (ya[i] - yb[i]); s += ya[i] * (double) ya[i]; } printf("relative difference own layout vs NPU tiles: %.2e\n", std::sqrt(e / s));
    std::vector<float> out((size_t) M * W); double sink = 0;
    auto time = [&](const char * name, size_t bytes, auto && body) { double best = 1e9, sum = 0; int n = 0; for (const double t0 = now(); now() - t0 < 2; n++) { const double a = now(); body(); const double d = now() - a; best = std::min(best, d); sum += d; } printf("%-34s %5.1f GB/s best, %5.1f mean | %5.1f G weights/s best, %5.1f mean\n", name, bytes / best / 1e9, bytes * n / sum / 1e9, (double) N * M * W / best / 1e9, (double) N * M * W * n / sum / 1e9); fflush(stdout); };
    auto A = [&] { const int step = (int) ((128 << 10) / gs); pool.chunks(M / 4 * W, step, [&](int a, int b) { for (int k = a; k < b; k++) mul4_q4k(&own[gs * k], in, &out[(size_t) k * 4]); }); };
    auto B = [&](bool shared) { pool.chunks(M / 32 * W, 3, [&](int a, int b) { for (int k = a; k < b; k++) mul32_tile(shared ? (const uint8_t *) w[k / (M / 32)]->data + strip * (k % (M / 32)) : &copy[strip * k], in, &out[(size_t) k * 32]); }); };
    for (int rep = 0; rep < 2; rep++) { time("own layout, normal memory", own.size(), A); time("NPU tiles, normal memory", copy.size(), [&] { B(false); }); time("NPU tiles, shared NPU memory", copy.size(), [&] { B(true); }); }
    { std::vector<float> o1(M); const double t0 = now(); int n = 0; for (; now() - t0 < 0.5; n++) { for (int k = 0; k < 16; k++) mul32_tile(&copy[strip * k], in, &o1[k * 32]); sink += o1[0]; } printf("1 core, in cache: tiles %.0f G weights/s", (double) n * 16 * 32 * N / (now() - t0) / 1e9); const double t1 = now(); n = 0; for (; now() - t1 < 0.5; n++) { for (int k = 0; k < 128; k++) mul4_q4k(&own[gs * k], in, &o1[k * 4]); sink += o1[0]; } printf(", own layout %.0f\n", (double) n * 512 * N / (now() - t1) / 1e9); }
    return sink == 12345;
}
