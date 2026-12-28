// NPU の MoE 1層分: 振り分け → 共有 Expert → 使われた Expert → 合算。値は最初から最後まで fp16 で持つ
#pragma once
#include "expert.h"
#include <math.h>
#include <string.h>

// T_MAX: 一度に計算するトークン数の上限。EXPERT_T: Expert 1個で一度に計算するトークン数
enum { D = 2048, FF = 512, N_EXPERT = 256, N_USED = 8, KD = D / 32, KF = FF / 32, T_MAX = 512, EXPERT_T = 128 };
typedef struct {
    const uint8_t * expert[N_EXPERT];   // Q4_T。gate、up、down の順に続く
    Expert shared;   // Q8_T
    const uint16_t * router;   // BF16 [N_EXPERT][D]
    const float * shared_gate;   // [D]
} Moe;
typedef struct {
    int16_t id[T_MAX * N_USED];
    hf w[T_MAX * N_USED], shared[T_MAX];
} Route;

// 点数の上位 N_USED 個。key は、大きさの順が値と同じになる 16bit 整数
static inline void top_used(const int16_t * key, int16_t * id) {
    int v[N_USED];
    for (int i = 0; i < N_USED; i++) v[i] = -32769, id[i] = 0;
    for (int e = 0; e < N_EXPERT; e++) {
        const int k = key[e];
        if (k <= v[N_USED - 1]) continue;
        int i = N_USED - 1;
        for (; i && v[i - 1] < k; i--) v[i] = v[i - 1], id[i] = id[i - 1];
        v[i] = k, id[i] = (int16_t) e;
    }
}
static inline float key_value(int16_t k) {   // key を元の値に戻す
    k ^= (k >> 15) & 0x7fff;
    hf v;
    memcpy(&v, &k, 2);
    return v;
}
// act: 全トークンの入力のタイル。vtcm は KD + 8 * (32トークンの組の数) タイル
static inline void route(const Moe * m, const hf * x, const uint8_t * act, int T, Route * r, uint8_t * vtcm) {
    enum { S = N_EXPERT / 32 };
    const int G = groups_of(T);
    uint8_t *wgt = vtcm, *p = wgt + KD * HTP_TILE;
    for (int s = 0; s < S; s++) {
        bf16_to_tiles(m->router + s * 32 * D, D, wgt, KD);
        for (int g = 0; g < G; g++) hmx_mul(act + g * KD * HTP_TILE, wgt, KD, p + (g * S + s) * HTP_TILE);
    }
    hf gate[D] __attribute__((aligned(128)));
    to_hf(m->shared_gate, gate, D);
    const HVX_Vector mag = Q6_Vh_vsplat_R(0x7fff);
    for (int t = 0; t < T; t += 2) {
        int16_t key[2][N_EXPERT] __attribute__((aligned(128)));
        for (int s = 0; s < S; s += 2) {
            const uint8_t * a = p + (t / 32 * S + s) * HTP_TILE + t % 32 * 64;
            const HVX_VectorPair q = Q6_W_vdeal_VVR(*(const HVX_Vector *) (a + HTP_TILE), *(const HVX_Vector *) a, -2);
            const HVX_Vector lo = Q6_V_lo_W(q), hi = Q6_V_hi_W(q);
            *(HVX_Vector *) &key[0][s * 32] = Q6_V_vxor_VV(lo, Q6_V_vand_VV(Q6_Vh_vasr_VhR(lo, 15), mag));
            *(HVX_Vector *) &key[1][s * 32] = Q6_V_vxor_VV(hi, Q6_V_vand_VV(Q6_Vh_vasr_VhR(hi, 15), mag));
        }
        for (int k = 0; k < 2 && t + k < T; k++) {
            int16_t * id = &r->id[(t + k) * N_USED];
            top_used(key[k], id);
            float w[N_USED], sum = 0;
            for (int i = 0; i < N_USED; i++) sum += w[i] = expf(key_value(key[k][id[i]]) - key_value(key[k][id[0]]));
            for (int i = 0; i < N_USED; i++) r->w[(t + k) * N_USED + i] = w[i] / sum;
            // 共有 Expert の強さ
            const hf * row = x + (size_t) (t + k) * D;
            HVX_Vector a = Q6_V_vzero();
            for (int i = 0; i < D; i += 64) {
                const HVX_VectorPair q = Q6_Wqf32_vmpy_VhfVhf(LOAD(row + i), *(const HVX_Vector *) (gate + i));
                a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q), Q6_V_hi_W(q)));
            }
            float f[32] __attribute__((aligned(128))), dot = 0;
            *(HVX_Vector *) f = Q6_Vsf_equals_Vqf32(a);
            for (int i = 0; i < 32; i++) dot += f[i];
            r->shared[t + k] = 1.0f / (1.0f + expf(-dot));
        }
    }
}
// y [T][D] に、共有 Expert と、Expert e0 から e1-1 までの結果を足す。act は共有 Expert の後、集めた入力の置き場所に使う
static inline void experts(const Moe * m, const hf * x, uint8_t * act, int T, const Route * r, int e0, int e1, hf * y, uint8_t * vtcm, const SiluTable * silu) {
    int16_t all[T_MAX], at[EXPERT_T], use[T_MAX * N_USED], start[N_EXPERT + 1] = { 0 }, next[N_EXPERT];
    for (int t = 0; t < T; t++) all[t] = (int16_t) t;
    expert(&m->shared, act, all, r->shared, T, y, vtcm, silu);
    // Expert ごとに、使うトークンを集める
    for (int i = 0; i < T * N_USED; i++) start[r->id[i] + 1]++;
    for (int e = 0; e < N_EXPERT; e++) start[e + 1] += start[e];
    memcpy(next, start, sizeof next);
    for (int i = 0; i < T * N_USED; i++) use[next[r->id[i]]++] = (int16_t) i;
    for (int e = e0; e < e1; e++) {
        const uint8_t * w = m->expert[e];
        const Expert ex = { w, w + KD * KF * Q4T_BYTES, w + 2 * KD * KF * Q4T_BYTES, D, FF, 0 };
        for (int a = start[e]; a < start[e + 1]; a += EXPERT_T) {
            const int n = min_i(EXPERT_T, start[e + 1] - a);
            hf s[EXPERT_T];
            for (int i = 0; i < n; i++) at[i] = use[a + i] / N_USED, s[i] = r->w[use[a + i]];
            for (int i = 0; i < n; i += 32) gather_tiles(x, D, at + i, min_i(32, n - i), act + i / 32 * KD * HTP_TILE, KD);
            expert(&ex, act, at, s, n, y, vtcm, silu);
        }
    }
}
