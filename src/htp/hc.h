// NPU の Hyper-Connections。層の前に、4本の残差を1本に混ぜる。前の層の出力を残差に足すのも、同じ1回の読み書きで済ませる
//   残差[s] += 強さ[s] * y、n[s] = rms_norm(残差[s]) / 4、z = down(n)、強さ = 2 sigmoid(z の後ろの4個)、x = Σ_s n[s] * sigmoid(up(silu(z))[s])
// 残差は fp16 [T][4][D] で、普通のメモリに置く (最大は約 2,400。512トークンで 8MB あり、VTCM には載らない)
#pragma once
#include "delta.h"

// HT: 一度に計算するトークン数の上限。HS: 残差の本数、HR: 中間の次元のタイルの数 (その後ろに、強さのタイルが1つ)
enum { HT = 256, HS = 4, HR = 8, HN = HS * KD, HO = HR + 1, HC_STRIP = KD * Q8T_BYTES };
typedef struct {
    const float * norm;   // [4][D]
    const uint8_t *down, *inj, *up;   // Q8_T 4 * D → 256、4行ずつの Q8_0 (src/pack.hpp の pack4) 4 * D → 4、Q8_T 256 → 4 * D
} Hc;
typedef struct {
    hf * x;
    const uint8_t * act;
    const DeltaTable * tab;
    int T, G;
} HcRun;
static inline int hc_tiles(int T, int threads) { return groups_of(T) * (HN + HS * HO + HR) + HS * KD / 32 + threads * SLOTS * (KD + groups_of(T) * 2 * HS); }

// 4行だけの 8bit の重みを、KD タイルに開く (残りの 28列は 0)。1タイル分は { 倍率 fp16 x 4、8bit [8列ずつ 4組][4行][8] }
static inline void inj_open(const uint8_t * src, uint8_t * dst) {
    const HVX_VectorPred four = Q6_Q_vsetq_R(16);
    HVX_Vector * o = (HVX_Vector *) dst;
    for (int t = 0; t < KD; t++, src += 136) {
        uint16_t d[4];
        memcpy(d, src, 8);
        const uint64_t lo = (uint64_t) (d[0] * 0x00010001u) | (uint64_t) (d[1] * 0x00010001u) << 32,
                       hi = (uint64_t) (d[2] * 0x00010001u) | (uint64_t) (d[3] * 0x00010001u) << 32;
        // [行][8] の 8個ずつに倍率を掛けてから、2個 (= 入力2つ) を単位に [行][4] を [4][行] に
        HVX_Vector s = Q6_V_vsplat_R((int) lo);
        s = Q6_V_vmux_QVV(four, s, Q6_V_vsplat_R((int) (lo >> 32)));
        HVX_Vector s2 = Q6_V_vmux_QVV(four, Q6_V_vsplat_R((int) hi), Q6_V_vsplat_R((int) (hi >> 32)));
        // s: 先頭の 16バイトが行0、次の 16バイトが行1。s2 も同じ。並べて 64バイトの周期にする
        const HVX_VectorPred half = Q6_Q_vsetq_R(32);
        s = Q6_V_vmux_QVV(half, s, Q6_V_vror_VR(s2, 96));
        const HVX_VectorPred whole = Q6_Q_vsetq_R(64);
        s = Q6_V_vmux_QVV(whole, s, Q6_V_vror_VR(s, 64));
        const HVX_VectorPair q = Q6_Wh_vunpack_Vb(LOAD(src + 8));
        for (int h = 0; h < 2; h++) {   // 半分に、8列の組が2つ
            HVX_Vector v = mul_hf(Q6_Vhf_equals_Vh(h ? Q6_V_hi_W(q) : Q6_V_lo_W(q)), s);
            uint32_t w[32] __attribute__((aligned(128))), z[32] __attribute__((aligned(128)));
            *(HVX_Vector *) w = v;
            for (int g = 0; g < 2; g++)
                for (int m = 0; m < 4; m++)
                    for (int r = 0; r < 4; r++) z[g * 16 + m * 4 + r] = w[g * 16 + r * 4 + m];
            v = *(HVX_Vector *) z;
            for (int i = 0; i < 8; i++) *o++ = Q6_V_vand_QV(four, Q6_V_vror_VR(v, 16 * i));
        }
    }
}
static inline void hc_add(hf * r, const hf * y, float c) {   // 残差1本に c * y を足す
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00), k = splat_hf(c);
    for (int i = 0; i < D; i += 64) STORE(r + i) = Q6_Vhf_equals_Wqf32(addw(mulw(LOAD(y + i), k), mulw(LOAD(r + i), one)));
}
// 2トークン分: y を足し、正規化して、入力のタイルに置く。w: 正規化の重み / 4 [4][D]
static inline void hc_pair(hf * res, const hf * y, const hf * inj, int two, const hf * w, uint8_t * act) {
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
    HVX_Vector sq[32];
    for (int i = 0; i < 32; i++) sq[i] = Q6_V_vzero();
    for (int s = 0; s < HS; s++)
        for (int k = 0; k <= two; k++) {
            HVX_Vector * restrict r = (HVX_Vector *) (res + (size_t) (k * HS + s) * D);
            HVX_VectorPair a = mulw(Q6_V_vzero(), one);
            if (y) {
                const HVX_UVector * from = (const HVX_UVector *) (y + k * D);
                const HVX_Vector c = Q6_Vh_vsplat_R(((const int16_t *) inj)[k * HS + s]);
                for (int i = 0; i < D / 64; i++) {
                    const HVX_Vector v = Q6_Vhf_equals_Wqf32(addw(mulw(from[i], c), mulw(r[i], one)));
                    r[i] = v;
                    a = addw(a, mulw(v, v));
                }
            } else
                for (int i = 0; i < D / 64; i++) a = addw(a, mulw(r[i], r[i]));
            sq[s * 2 + k] = ADDQ(Q6_V_lo_W(a), Q6_V_hi_W(a));
        }
    float k[32] __attribute__((aligned(128)));
    *(HVX_Vector *) k = rsqrt_sf(ADDS(MULS(rows_sum(sq), splat_sf(1.0f / D)), splat_sf(1e-6f)));
    for (int s = 0; s < HS; s++) {
        const HVX_Vector *a = (const HVX_Vector *) (res + (size_t) s * D), *b = (const HVX_Vector *) (res + (size_t) (HS + s) * D),
                         *c = (const HVX_Vector *) (w + s * D);
        const HVX_Vector ka = splat_hf(k[s * 2]), kb = two ? splat_hf(k[s * 2 + 1]) : Q6_V_vzero();
        for (int i = 0; i < D / 64; i++) {
            const HVX_Vector u = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(a[i], ka), c[i]));
            const HVX_Vector v = two ? Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(b[i], kb), c[i])) : Q6_V_vzero();
            const HVX_VectorPair p = Q6_W_vshuff_VVR(v, u, -2);
            uint8_t * to = act + (size_t) (s * KD + 2 * i) * HTP_TILE;
            *(HVX_Vector *) to = Q6_V_lo_W(p), *(HVX_Vector *) (to + HTP_TILE) = Q6_V_hi_W(p);
        }
    }
}
// 64列分の x。s->mul.out は [組][残差][2]。内側の2つの繰り返しを展開し、互いに待たない計算を同じ命令の組に詰める
static inline void then_mix(Slot * s, Team * t) {
    const HcRun * r = s->h;
    const SiluTable tab = r->tab->gate;   // 手元に写すと、繰り返しのたびに読み直さない
    (void) t;
    for (int g = 0; g < r->G; g++) {
        const HVX_Vector *gate = (const HVX_Vector *) (s->mul.out + g * 2 * HS * HTP_TILE),
                         *n = (const HVX_Vector *) (r->act + (size_t) (g * HN + 2 * s->k) * HTP_TILE);
        for (int i = 0; i < 16 && g * 32 + 2 * i < r->T; i++) {
            HVX_Vector x[2];
#pragma clang loop unroll(full)
            for (int c = 0; c < 2; c++) {
                HVX_VectorPair a = mulw(n[c * 16 + i], gate_hf(gate[c * 16 + i], &tab));
#pragma clang loop unroll(full)
                for (int j = 1; j < HS; j++) a = addw(a, mulw(n[(j * KD + c) * 16 + i], gate_hf(gate[(j * 2 + c) * 16 + i], &tab)));
                x[c] = Q6_Vhf_equals_Wqf32(a);
            }
            const HVX_VectorPair p = Q6_W_vdeal_VVR(x[1], x[0], -2);
            hf * to = r->x + (size_t) (g * 32 + 2 * i) * D + s->k * 64;
            STORE(to) = Q6_V_lo_W(p);
            if (g * 32 + 2 * i + 1 < r->T) STORE(to + D) = Q6_V_hi_W(p);
        }
    }
}
// 全スレッドが同じ引数で呼ぶ (id だけが違う)。res [T][4][D] (128の倍数の番地) に、前の層の出力 y [T][D] を inj [T][4] を掛けて足し (y が 0 なら足さない)、
// 混ぜた x [T][D] と、次に足すときの強さ inj を求める。照合を短く済ませるため、x の 64列ごとの組 c0〜c1-1 (32個のうち) だけを計算できる
static inline void hc_net(
    const Hc * h, hf * res, int T, const hf * y, hf * inj, int c0, int c1, hf * x, uint8_t * vtcm, const DeltaTable * tab, Team * team, int id) {
    const int G = groups_of(T), n = team->n;
    uint8_t *act = vtcm, *part = act + (size_t) G * HN * HTP_TILE, *lo = part + G * HS * HO * HTP_TILE, *norm = lo + G * HR * HTP_TILE,
            *room = norm + (HS * KD / 32 + id * SLOTS * (KD + G * 2 * HS)) * HTP_TILE;
    const HcRun run = { x, act, tab, T, G };
    meet(team, id);
    if (id == 0) {
        const HVX_Vector quarter = Q6_Vh_vsplat_R(0x3400);
        to_hf(h->norm, (hf *) norm, HS * D);
        for (int i = 0; i < HS * D / 64; i++) ((HVX_Vector *) norm)[i] = mul_hf(((HVX_Vector *) norm)[i], quarter);
        if (T % 32)   // 足りない行は 0
            for (int i = 0; i < HN; i++) memset(act + ((size_t) (G - 1) * HN + i) * HTP_TILE, 0, HTP_TILE);
    }
    meet(team, id);
    for (int p; (p = grab(team)) < (T + 1) / 2;) {
        if (p + n < T / 2) {
            fetch((const uint8_t *) (res + (size_t) (p + n) * 2 * HS * D), 2 * HS * D * 2);
            if (y) fetch((const uint8_t *) (y + (size_t) (p + n) * 2 * D), 2 * D * 2);
        }
        hc_pair(res + (size_t) p * 2 * HS * D, y ? y + (size_t) p * 2 * D : 0, inj + p * 2 * HS, p * 2 + 1 < T, (const hf *) norm,
            act + (size_t) (p / 16) * HN * HTP_TILE + p % 16 * 128);
    }
    meet(team, id);
    for (int k; (k = grab(team)) < HS * HO;) {   // 1つの仕事は、32列の帯の残差1本分
        const int strip = k / HS, s = k % HS;
        const uint8_t * w = h->down + (size_t) k * HC_STRIP;
        uint8_t * d = room;
        Slot * o = slot_next(team, id, &d, KD + G * 2 * HS);
        if (strip < HR) q8t_ahead(w, d, KD, k + n < HS * HR ? w + n * HC_STRIP : 0);
        else inj_open(h->inj + (size_t) s * KD * 136, d);
        o->mul = (Mul) { act + (size_t) s * KD * HTP_TILE, d, part + (s * G * HO + strip) * HTP_TILE, KD, HN, G, 1, HO };
        slot_post(team, o);
    }
    meet(team, id);
    for (int i; (i = grab(team)) < G * HO;) {
        const int g = i / HO, j = i % HO;
        HVX_Vector v[16];
        for (int k = 0; k < 16; k++) {
            HVX_VectorPair a = mulw(Q6_V_vzero(), Q6_V_vzero());
            for (int s = 0; s < HS; s++) a = addw(a, mulw(((const HVX_Vector *) (part + ((s * G + g) * HO + j) * HTP_TILE))[k], Q6_Vh_vsplat_R(0x3c00)));
            v[k] = Q6_Vhf_equals_Wqf32(a);
        }
        if (j < HR) {
            for (int k = 0; k < 16; k++) ((HVX_Vector *) (lo + (g * HR + j) * HTP_TILE))[k] = Q6_Vhf_equals_Vqf16(silu_qf16(v[k], &tab->gate));
            continue;
        }
        for (int k = 0; k < 16 && g * 32 + 2 * k < T; k++) {
            hf e[64] __attribute__((aligned(128)));
            const HVX_Vector a = sigmoid_hf(v[k], &tab->sig);   // 小さい強さの相対誤差を保つため、整数では求めない
            *(HVX_Vector *) e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a, a));
            for (int s = 0; s < 2 * HS; s++)
                if (g * 32 + 2 * k + s % 2 < T) inj[(g * 32 + 2 * k + s % 2) * HS + s / 2] = e[s];
        }
    }
    meet(team, id);
    enum { UP = HR * Q8T_BYTES };   // 32列分
    for (int c; (c = c0 + grab(team)) < c1;) {
        uint8_t * d = room;
        Slot * o = slot_next(team, id, &d, KD + G * 2 * HS);
        for (int s = 0; s < HS; s++) {
            const int s2 = (s + 2) % HS, c2 = c + (s + 2) / HS * n;   // 2つ先 (35KB 先) を頼む
            if (c2 < c1) fetch(h->up + (size_t) (s2 * KD + 2 * c2) * UP, 2 * UP);
            q8t_to_tiles(h->up + (size_t) (s * KD + 2 * c) * UP, d + s * 2 * HR * HTP_TILE, 2 * HR);
        }
        o->mul = (Mul) { lo, d, d + KD * HTP_TILE, HR, HR, G, 2 * HS, 2 * HS };
        o->then = then_mix, o->h = (void *) &run, o->k = c;
        slot_post(team, o);
    }
    meet(team, id);
}
