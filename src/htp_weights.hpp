// 本体の層と N-gram の重みを、自作の NPU プログラムと共有する並び (src/htp/layout.h) に書く
#pragma once
#include "gguf.hpp"
#include "htp/layout.h"
#include "pack.hpp"
#include <arm_neon.h>
#include <map>
#include <string>
#include <vector>

// Q4_K の連続した32行を Q4_T の1組にする。倍率と下駄の計算は q4k の読み方 (src/quant.hpp) と同じ
inline void q4k_to_q4t(int n, const uint8_t * src, uint8_t * dst) {
    const size_t rb = row_bytes(Q4_K, n);
    const uint8x16_t low = vdupq_n_u8(15);
    for (int r = 0; r < 32; r++)
        for (int k = 0; k < n / 256; k++) {
            const uint8_t *b = src + rb * r + (size_t) k * 144, *s = b + 4;
            float16_t top[2];
            memcpy(top, b, 4);
            for (int i = 0; i < 8; i++) {
                uint8_t * t = dst + (size_t) (k * 8 + i) * LAY_TILE4;
                uint8x16_t x[2];
                for (int j = 0; j < 2; j++) {
                    x[j] = vld1q_u8(b + 16 + i / 2 * 32 + j * 16);
                    x[j] = i & 1 ? vshrq_n_u8(x[j], 4) : vandq_u8(x[j], low);
                }
                const uint32x4_t a = vreinterpretq_u32_u8(x[0]), c = vreinterpretq_u32_u8(x[1]);
                const uint8x16_t v = vorrq_u8(vreinterpretq_u8_u32(vuzp1q_u32(a, c)), vshlq_n_u8(vreinterpretq_u8_u32(vuzp2q_u32(a, c)), 4));
                uint32_t w[4];
                vst1q_u8((uint8_t *) w, v);
                for (int p = 0; p < 4; p++) memcpy(t + p * 128 + r * 4, &w[p], 4);
                const int ls = i < 4 ? s[i] & 63 : (s[i + 4] & 15) | (s[i - 4] >> 6) << 4, lm = i < 4 ? s[i + 4] & 63 : (s[i + 4] >> 4) | (s[i] >> 6) << 4;
                const float16_t d[2] = { (float16_t) ((float) top[0] * ls), (float16_t) (-(float) top[1] * lm) };
                memcpy(t + 512 + r * 4, d, 4);
            }
        }
}
inline void q8_to_q8t(int n, const uint8_t * src, uint8_t * dst) {   // Q8_0 の連続した32行を Q8_T の1組にする
    const size_t rb = row_bytes(Q8_0, n);
    for (int r = 0; r < 32; r++)
        for (int k = 0; k < n / 32; k++) {
            const uint8_t * b = src + rb * r + (size_t) k * 34;
            uint8_t * t = dst + (size_t) k * LAY_TILE8;
            for (int p = 0; p < 8; p++) memcpy(t + p * 128 + r * 4, b + 2 + p * 4, 4);
            memcpy(t + 1024 + r * 2, b, 2);
        }
}

// 並べ替えの仕事。1つが32行。まとめて作り、スレッドで分けて run する
struct Strip {
    Type type;
    int n;
    const uint8_t * src;
    uint8_t * dst;
    void run() const { (type == Q4_K ? q4k_to_q4t : q8_to_q8t)(n, src, dst); }
};
class HtpWeights {
    const Gguf & g_;
    std::vector<Strip> & out_;
    std::map<std::string, const uint8_t *> & at_;
    void strips(const Tensor & t, Type want, int rows, size_t from, uint8_t * dst, const std::string & name) {
        if (t.type != want) throw std::runtime_error("unexpected type of " + name);
        at_.try_emplace(name, dst);
        const int n = (int) t.ne[0];
        const size_t one = (size_t) n / 32 * (want == Q4_K ? LAY_TILE4 : LAY_TILE8);
        for (int i = 0; i < rows / 32; i++) out_.push_back({ want, n, t.data + row_bytes(want, n) * (from + (size_t) i * 32), dst + one * i });
    }
    void mat(const std::string & name, Type want, int a, int b, uint8_t * dst) { strips(g_.get(name, a, b), want, b, 0, dst, name); }
    void copy(const std::string & name, Type want, int a, int b, void * dst) {
        const Tensor & t = g_.get(name, a, b);
        if (t.type != want) throw std::runtime_error("unexpected type of " + name);
        memcpy(dst, t.data, row_bytes(want, a) * b);
    }
    static void conv(const float * w, int n, float16_t * o) {   // [n][4] → [4][n]
        for (int i = 0; i < n; i++)
            for (int k = 0; k < 4; k++) o[(size_t) k * n + i] = (float16_t) w[i * 4 + k];
    }
    void hc(const std::string & p, uint8_t * w) {
        copy(p + "_norm.weight", F32, 8192, 1, w);
        const std::string down = p + "_down_inject.weight";
        const Tensor & t = g_.get(down, 8192, 256 + 4);
        strips(t, Q8_0, 256, 0, w + LAY_HC_DOWN, down);
        pack4(Q8_0, 8192, t.data + row_bytes(Q8_0, 8192) * 256, w + LAY_HC_INJ);
        mat(p + "_up.weight", Q8_0, 256, 8192, w + LAY_HC_UP);
    }

public:
    // at: 並べ替えた行列の名前 → 番地 (Expert は先頭の 0 番)。CPU も同じ重みで計算する
    HtpWeights(const Gguf & g, std::vector<Strip> & out, std::map<std::string, const uint8_t *> & at) : g_(g), out_(out), at_(at) {}
    void layer(int il, uint8_t * w) {   // w: lay_layer_size(il) バイト。小さいものはその場で書き、大きいものは out に仕事を足す
        const std::string p = "blk." + std::to_string(il) + ".";
        const char * part[3] = { "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight" };
        const char * shared[3] = { "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight" };
        for (int k = 0; k < 3; k++) {
            const int a = k == 2 ? 512 : 2048, b = k == 2 ? 2048 : 512;
            const Tensor & t = g_.get(p + part[k], a, b, 256);
            for (int e = 0; e < 256; e++) strips(t, Q4_K, b, (size_t) e * b, w + (size_t) e * LAY_EXPERT + (size_t) k * LAY_PART, p + part[k]);
            mat(p + shared[k], Q8_0, a, b, w + LAY_SHARED + (size_t) k * LAY_SHARED_PART);
        }
        const Tensor & router = g_.get(p + "ffn_gate_inp.weight", 2048, 256);
        if (router.type != F32) throw std::runtime_error("unexpected type of the router");
        for (int i = 0; i < 2048 * 256; i++) {
            const uint32_t v = ((const uint32_t *) router.data)[i];
            if (v & 0xffff) throw std::runtime_error("the router is not BF16");
            ((uint16_t *) (w + LAY_ROUTER))[i] = (uint16_t) (v >> 16);
        }
        copy(p + "ffn_gate_inp_shexp.weight", F32, 2048, 1, w + LAY_SHARED_GATE);
        hc(p + "hc_attn", w + LAY_HC);
        hc(p + "hc_ffn", w + LAY_HC + LAY_HC_SIZE);
        if (!lay_is_qsa(il)) {
            mat(p + "attn_qkv_gate.weight", Q4_K, 2048, 12288, w + LAY_MIX);
            mat(p + "ssm_out.weight", Q4_K, 4096, 2048, w + LAY_D_OUT);
            copy(p + "ssm_beta_alpha.weight", BF16, 2048, 64, w + LAY_D_BA);
            const Tensor & c = g_.get(p + "ssm_conv1d.weight", 4, 8192);
            if (c.type != F32) throw std::runtime_error("unexpected type of ssm_conv1d");
            conv((const float *) c.data, 8192, (float16_t *) (w + LAY_D_CONV));
            copy(p + "ssm_norm.weight", F32, 128, 1, w + LAY_D_NORM);
            copy(p + "ssm_dt.bias", F32, 32, 1, w + LAY_D_DT);
            copy(p + "ssm_a", F32, 32, 1, w + LAY_D_A);
            return;
        }
        mat(p + "attn_q.weight", Q8_0, 2048, 8192, w + LAY_MIX);
        mat(p + "attn_output.weight", Q8_0, 4096, 2048, w + LAY_Q_O);
        mat(p + "attn_k.weight", Q8_0, 2048, 512, w + LAY_Q_K);
        mat(p + "attn_v.weight", Q8_0, 2048, 512, w + LAY_Q_V);
        copy(p + "indexer.k_proj.weight", BF16, 2048, 128, w + LAY_Q_IK);
        copy(p + "indexer.q_proj.weight", BF16, 2048, 512, w + LAY_Q_IQ);
        copy(p + "attn_k_norm.weight", F32, 256, 1, w + LAY_Q_KN);
        copy(p + "attn_q_norm.weight", F32, 256, 1, w + LAY_Q_QN);
        copy(p + "indexer.k_norm.weight", F32, 128, 1, w + LAY_Q_IKN);
        copy(p + "indexer.q_norm.weight", F32, 128, 1, w + LAY_Q_IQN);
    }
    void ngram(uint8_t * w) {   // LAY_N_END バイト
        mat("blk.1.ple_key.weight", Q8_0, 2048, 8192, w);
        mat("blk.1.ple_value.weight", Q8_0, 2048, 2048, w + LAY_N_VALUE);
        copy("blk.1.ple_norm_key.weight", F32, 8192, 1, w + LAY_N_NK);
        copy("blk.1.ple_norm_query.weight", F32, 8192, 1, w + LAY_N_NQ);
        copy("blk.1.ple_norm_conv.weight", F32, 8192, 1, w + LAY_N_NC);
        const Tensor & c = g_.get("blk.1.ple_conv1d.weight", 4, 8192);
        if (c.type != BF16) throw std::runtime_error("unexpected type of ple_conv1d");
        std::vector<float> f(4 * 8192);
        for (size_t i = 0; i < f.size(); i++) {
            const uint32_t b = (uint32_t) ((const uint16_t *) c.data)[i] << 16;
            memcpy(&f[i], &b, 4);
        }
        conv(f.data(), 8192, (float16_t *) (w + LAY_N_CONV));
    }
};
