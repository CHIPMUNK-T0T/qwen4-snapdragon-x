// NPU の N-gram (層 1 の前に1回)。CPU が表から引いた値 e [T][D] を残差に足す。式は残差 s = 0〜3 ごとに
//   k = rms_norm(key(e)[s])、d = k・rms_norm(残差[s]) / sqrt(D)、g = sigmoid(±sqrt|d|)、v = value(e) * g、
//   残差[s] += v + silu(畳み込み(rms_norm(v)))。畳み込みは列ごとで、9、6、3、0 トークン前の値を使う
#pragma once
#include "hc.h"

enum { NRING = 32, NBACK = 9, NK = HS * KD, NGRAM_POOL = SLOTS * KD };
typedef struct {
    const uint8_t *key, *value;   // Q8_T。D → 4 * D、D → D
    const float *nk, *nq, *nc;   // [4][D]。正規化の重み (key、残差、畳み込みの前)
    const hf * conv;   // [4][4 * D]。古い順
} Ngram;
static inline int ngram_tiles(int T, int threads) { return groups_of(T) * (KD + NK + KD) + 3 * HS * KD / 32 + threads * NGRAM_POOL; }
static inline void rows_pair(const uint8_t * tiles, int c, HVX_Vector * a, HVX_Vector * b) {   // タイル2つ (64列) の、続く2行
    const HVX_VectorPair p = Q6_W_vdeal_VVR(*(const HVX_Vector *) (tiles + (c + 1) * HTP_TILE), *(const HVX_Vector *) (tiles + c * HTP_TILE), -2);
    *a = Q6_V_lo_W(p), *b = Q6_V_hi_W(p);
}
static inline float sum_q(HVX_VectorPair a) {   // qf32 の 64個の合計
    HVX_Vector v = ADDQ(Q6_V_lo_W(a), Q6_V_hi_W(a));
    for (int r = 64; r >= 4; r /= 2) v = ADDQ(v, Q6_V_vror_VR(v, r));
    union {
        int32_t i;
        float f;
    } u = { Q6_R_vextract_VR(SF(v), 0) };
    return u.f;
}
// res、y、inj は hc_net と同じで、先に y を足す (次の hc_net には y を渡さない)。e [T][D]、P: 先頭の位置、ring: CPU が持つ正規化後の値 [位置 % 32][4 * D]、
// past: 作業用 [9 + T][4 * D] (128の倍数の番地)、w: vtcm。T は 256 まで。照合を短く済ませるため、残差 s0〜s1-1 だけを計算できる
static inline void ngram_net(const Ngram * m, const hf * e, hf * res, int P, int T, const hf * y, const hf * inj, float * ring, int s0, int s1, hf * past,
    uint8_t * vtcm, const DeltaTable * tab, Team * team, int id) {
    const int G = groups_of(T), n = team->n;
    enum { N = HS * D };
    uint8_t *act = vtcm, *val = act + G * KD * HTP_TILE, *key = val + G * KD * HTP_TILE, *w = key + G * NK * HTP_TILE,
            *wgt = w + (3 * HS * KD / 32 + id * NGRAM_POOL) * HTP_TILE;
    const HVX_Vector *nk = (const HVX_Vector *) w, *nq = nk + N / 64, *nc = nq + N / 64, one = Q6_Vh_vsplat_R(0x3c00);
    meet(team, id);
    if (id == 0) {
        to_hf(m->nk, (hf *) nk, N), to_hf(m->nq, (hf *) nq, N), to_hf(m->nc, (hf *) nc, N);
        for (int i = P > NBACK ? 0 : NBACK - P; i < NBACK; i++) to_hf(ring + (size_t) ((P - NBACK + i) % NRING) * N, past + i * N, N);
        for (int i = 0; i < NBACK - P; i++) memset(past + i * N, 0, 2 * N);
    }
    for (int g; (g = grab(team)) < G;) gather_tiles(e + g * 32 * D, D, 0, min_i(32, T - g * 32), act + g * KD * HTP_TILE, KD);
    meet(team, id);
    for (int k; (k = grab(team)) < KD * (1 + s1 - s0);) {
        const int s = k < KD ? 0 : k - KD + s0 * KD;
        const uint8_t * from = (k < KD ? m->value + (size_t) k * HC_STRIP : m->key + (size_t) s * HC_STRIP);
        if (k % KD + n < KD) fetch(from + n * HC_STRIP, HC_STRIP);
        Slot * o = slot_take(team, id);
        uint8_t * d = wgt + (o - team->slot[id]) * KD * HTP_TILE;
        q8t_to_tiles(from, d, KD);
        o->mul = (Mul) { act, d, k < KD ? val + k * HTP_TILE : key + s * HTP_TILE, KD, KD, G, 1, k < KD ? KD : NK };
        slot_post(team, o);
    }
    meet(team, id);
    static float gate[HT * HS];   // 全スレッドで共有する
    for (int p; (p = grab(team)) < (T + 1) / 2 * (s1 - s0);) {   // 2トークン、残差1本ずつ
        const int t = p / (s1 - s0) * 2, s = s0 + p % (s1 - s0), two = t + 1 < T;
        const uint8_t *kt = key + (size_t) (t / 32 * NK + s * KD) * HTP_TILE + t % 32 * 64, *vt = val + (size_t) (t / 32 * KD) * HTP_TILE + t % 32 * 64;
        HVX_VectorPair kk[2], rr[2], kr[2], vv[2];
        for (int j = 0; j < 2; j++) kk[j] = rr[j] = kr[j] = vv[j] = mulw(Q6_V_vzero(), one);
        for (int i = 0; i < D / 64; i++) {
            HVX_Vector k[2], v[2];
            rows_pair(kt, 2 * i, &k[0], &k[1]), rows_pair(vt, 2 * i, &v[0], &v[1]);
            for (int j = 0; j <= two; j++) {
                HVX_Vector * r = (HVX_Vector *) (res + ((size_t) (t + j) * HS + s) * D) + i;
                if (y)
                    *r = Q6_Vhf_equals_Wqf32(
                        addw(mulw(LOAD(y + (size_t) (t + j) * D + i * 64), Q6_Vh_vsplat_R(((const int16_t *) inj)[(t + j) * HS + s])), mulw(*r, one)));
                kk[j] = addw(kk[j], mulw(k[j], k[j])), rr[j] = addw(rr[j], mulw(*r, *r)), vv[j] = addw(vv[j], mulw(v[j], v[j]));
                kr[j] = addw(kr[j], mulw(mul_hf(k[j], nk[s * D / 64 + i]), mul_hf(*r, nq[s * D / 64 + i])));
            }
        }
        for (int j = 0; j <= two; j++) {
            const float d = sum_q(kr[j]) / sqrtf((sum_q(kk[j]) / D + 1e-6f) * (sum_q(rr[j]) / D + 1e-6f)) / sqrtf(D), a = sqrtf(fmaxf(fabsf(d), 1e-6f));
            const float g = 1 / (1 + expf(d > 0 ? -a : d < 0 ? a : 0)), scale = g / sqrtf(sum_q(vv[j]) / D * g * g + 1e-6f);
            gate[(t + j) * HS + s] = g;
            const HVX_Vector c = splat_hf(scale);
            HVX_Vector * to = (HVX_Vector *) (past + (size_t) (NBACK + t + j) * N + s * D);
            for (int i = 0; i < D / 64; i++) {
                HVX_Vector v[2];
                rows_pair(vt, 2 * i, &v[0], &v[1]);
                to[i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(v[j], c), nc[s * D / 64 + i]));
            }
        }
    }
    meet(team, id);
    for (int p; (p = grab(team)) < (T + 1) / 2 * (s1 - s0);) {
        const int t = p / (s1 - s0) * 2, s = s0 + p % (s1 - s0);
        const uint8_t * vt = val + (size_t) (t / 32 * KD) * HTP_TILE + t % 32 * 64;
        for (int j = 0; j < 2 && t + j < T; j++) {
            HVX_Vector * r = (HVX_Vector *) (res + ((size_t) (t + j) * HS + s) * D);
            const HVX_Vector *h = (const HVX_Vector *) (past + (size_t) (t + j) * N + s * D), g = splat_hf(gate[(t + j) * HS + s]);
            const HVX_UVector * c = (const HVX_UVector *) (m->conv + s * D);
            for (int i = 0; i < D / 64; i++) {
                HVX_Vector v[2];
                rows_pair(vt, 2 * i, &v[0], &v[1]);
                HVX_VectorPair a = mulw(c[i], h[i]);
                for (int k = 1; k < 4; k++) a = addw(a, mulw(c[k * N / 64 + i], h[k * 3 * N / 64 + i]));
                const HVX_Vector b = Q6_Vhf_equals_Vqf16(silu_qf16(Q6_Vhf_equals_Wqf32(a), &tab->silu));
                r[i] = Q6_Vhf_equals_Wqf32(addw(addw(mulw(r[i], one), mulw(v[j], g)), mulw(b, one)));
            }
        }
    }
    meet(team, id);
    for (int t; (t = grab(team)) < min_i(T, NRING);) {
        const int at = T - min_i(T, NRING) + t;
        to_sf(past + (size_t) (NBACK + at) * N + s0 * D, ring + (size_t) ((P + at) % NRING) * N + s0 * D, (s1 - s0) * D);
    }
    meet(team, id);
}
