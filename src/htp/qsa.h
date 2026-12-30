// NPU の QSA 1層分。KV と検索キーは、CPU と同じ並び (src/kv.hpp の 8bit、fp32) のまま読み書きする
// 2,048 位置を超えると、トークンごとに 4つずつの塊を上位 512個だけ選ぶ (選んだ所と、まだ 4つに満たない末尾を参照する)
//
// 続くトークンが選ぶ塊は大きく重なるので、T (256 まで) トークンが選んだものを合わせた行だけを運び、HMX でまとめて掛けてから、選んでいない所を softmax の前に外す。
// 行は CHUNK 個ずつ流す。softmax は、それまでの最大値 M を更新しながら続ける (M が増えたら、前までの和に exp(古い M - 新しい M) を掛ける) ので、
// VTCM の使い方は会話の長さによらない
#pragma once
#include "delta.h"

enum {
    QT = 256,
    QG = QT / 32,
    QH = 16,
    QKV = 2,
    QHK = QH / QKV,
    QB = QHK,
    QTOP = 512,
    QROW = 272,
    QRING = 64,
    QSEG = 5120,
    QIH = 4,
    QID = 128
};   // QB: 1ヘッド分 (256次元) のタイルの数
enum { CHUNK = 512, CT = CHUNK / 32, UG = QG / 2, UNIT = UG * (CT + QB + 1) };   // UG: 1つの仕事で進める 32トークンの組の数、UNIT: その作業場所
typedef struct {
    const uint8_t *q, *o, *k, *v;   // Q8_T。D → 16ヘッド x (問い合わせ 256、出力に掛ける z 256)、4096 → D、D → 512、D → 512
    const uint16_t *ik, *iq;   // BF16。検索キー [128][D] と、検索の問い合わせ [4 * 128][D]
    const float *kn, *qn, *ikn, *iqn;
} Qsa;
typedef struct {
    uint8_t * const * seg;   // [位置 / QSEG]。1つに { K [2][QSEG][QROW]、V [2][QSEG][QROW]、塊の検索キー fp32 [QSEG / 4][128] }
    float * ring;   // 平均する前の検索キー [位置 % 64][128]
} QsaState;
static inline uint8_t * kv_at(const QsaState * s, int v, int h, int pos) {   // v: 0 なら K、1 なら V
    return s->seg[pos / QSEG] + (size_t) ((v * QKV + h) * QSEG + pos % QSEG) * QROW;
}
static inline float * ip_at(const QsaState * s, int b) { return (float *) (s->seg[b / (QSEG / 4)] + (size_t) 2 * QKV * QSEG * QROW) + b % (QSEG / 4) * QID; }
typedef struct {   // スレッドで共有する、VTCM でない作業場所
    HVX_Vector turn[QG][2][16], turn4[QT / 4 + 1][2];   // 回転の cos と sin。turn: タイルの並び、turn4: 塊の先頭の位置
    HVX_Vector top[QH][QG], sum[QH][QG];   // それまでの最大値 (fp16 [32行] を先頭に) と、重みの和 (fp32)
    hf raw[3 + QT][QID] __attribute__((aligned(128)));   // 検索キーのもと。先頭の3行は前回までの分
    HVX_Vector wn[4][2 * QB];   // 正規化の重み kn、qn、ikn、iqn。タイルの並び
    uint32_t *sel, *by, *any,
        *rt;   // sel [T][stride]: 選んだ塊 (1bit ずつ)、by [stride][組][32]: その行と列を入れ替えたもの、any [組][stride]: 組の誰かが選んだ塊
    // rt [列のタイル][組][16]: 合わせた列の中で選んだ塊。2トークン分ずつ
    int32_t * cells;   // 合わせた塊の番号。同じ組が選んだものを続けて並べる (組ごとに要らないタイルを、まるごと省けるように)
    uint8_t *who, *score;   // who: 塊ごとの、選んだ組 (1bit ずつ)、score: 点数が VTCM に載らないときの置き場所
    uint16_t (*want)[QG];   // [列][組]: 要るタイル (1bit ずつ)
    uint8_t seen[QH][QG];   // これまでの列に、要るタイルがあったか
    int stride, n_cells, at_tail[QT / 4 + 2];   // at_tail: この回に埋まる塊が、合わせた列の何番目か
} QsaWork;
static inline int qsa_words(int n) { return ((n + 3) / 4 / 32 + 1 + 31) & ~31; }   // 位置 n までの塊を 1bit ずつ持つ語の数。128バイトの倍数
static inline size_t qsa_part(int n, int k) {   // sel、by、any、rt、cells、who、want、score のバイト数
    const size_t row = (size_t) qsa_words(n) * 4, tiles = (size_t) n / 32 + 32;
    const size_t size[8] = { row * QT, row * QT, row * QG, tiles * 64 * QG, ((size_t) n / 4 + 64) * 4, (size_t) n / 4 + 64, (tiles / CT + 1) * 2 * QG,
        ((size_t) n / 128 + 2) * 128 * QT / 2 };
    return (size[k] + 127) & ~(size_t) 127;
}
static inline size_t qsa_room(int n) {
    size_t s = 0;
    for (int k = 0; k < 8; k++) s += qsa_part(n, k);
    return s;
}
static inline void qsa_work(QsaWork * w, void * room, int n) {   // room: 128 の倍数の番地から qsa_room(n) バイト
    uint8_t *p = room, *at[8];
    for (int k = 0; k < 8; k++) at[k] = p, p += qsa_part(n, k);
    w->stride = qsa_words(n);
    w->sel = (uint32_t *) at[0], w->by = (uint32_t *) at[1], w->any = (uint32_t *) at[2], w->rt = (uint32_t *) at[3], w->cells = (int32_t *) at[4];
    w->who = at[5], w->want = (uint16_t (*)[QG]) at[6], w->score = at[7];
}

// ---- 正規化と回転 (どれもタイルの並びのまま) ----
static inline HVX_VectorPair widen(HVX_Vector x) {   // fp32 で。下: 偶数番目 (前の行)、上: 奇数番目 (次の行)
    const HVX_VectorPair p = mulw(x, Q6_Vh_vsplat_R(0x3c00));
    return Q6_W_vcombine_VV(SF(Q6_V_hi_W(p)), SF(Q6_V_lo_W(p)));
}
static inline HVX_Vector rows_sf(HVX_Vector x) {   // 先頭の 32個を fp32 に
    const HVX_VectorPair p = widen(x);
    return Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -4));
}
static inline void norm_weight(const float * w, int n, HVX_Vector * o) {   // 列ごとに、2行分を並べる
    hf t[QT] __attribute__((aligned(128)));
    to_hf(w, t, n);
    for (int i = 0; i < n; i += 64) {
        const HVX_VectorPair p = Q6_W_vshuff_VVR(LOAD(t + i), LOAD(t + i), -2);
        o[i / 32] = Q6_V_lo_W(p), o[i / 32 + 1] = Q6_V_hi_W(p);
    }
}
static inline void norm_tiles(uint8_t * tiles, int n, const HVX_Vector * w, float more) {   // 行ごとに rms を 1 にし、w と more を掛ける
    HVX_Vector *x = (HVX_Vector *) tiles, s[32];
    for (int i = 0; i < 16; i++) {
        HVX_VectorPair a = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
        for (int t = 0; t < n; t++) a = addw(a, mulw(x[t * 16 + i], x[t * 16 + i]));
        s[2 * i] = Q6_V_lo_W(a), s[2 * i + 1] = Q6_V_hi_W(a);
    }
    float k[32] __attribute__((aligned(128)));
    *(HVX_Vector *) k = MULS(rsqrt_sf(ADDS(MULS(rows_sum(s), splat_sf(1.0f / (float) (n * 32))), splat_sf(1e-6f))), splat_sf(more));
    for (int i = 0; i < 16; i++) {
        const HVX_Vector a = splat_sf(k[2 * i]), b = splat_sf(k[2 * i + 1]);
        for (int t = 0; t < n; t++) {
            const HVX_VectorPair p = mulw(x[t * 16 + i], w[t]);
            x[t * 16 + i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(SF(Q6_V_hi_W(p)), b), Q6_Vqf32_vmpy_VsfVsf(SF(Q6_V_lo_W(p)), a)));
        }
    }
}
static inline void turn_pair(HVX_Vector * a, HVX_Vector * b, HVX_Vector c, HVX_Vector s) {
    const HVX_Vector x = *a, y = *b;
    *a = Q6_Vhf_equals_Wqf32(addw(mulw(x, c), mulw(y, Q6_V_vxor_VV(s, Q6_Vh_vsplat_R(0x8000)))));
    *b = Q6_Vhf_equals_Wqf32(addw(mulw(x, s), mulw(y, c)));
}
static inline void turn_tiles(uint8_t * tiles, const HVX_Vector r[2][16]) {   // 先頭の 64次元。i 番目と i + 32 番目が組
    HVX_Vector * x = (HVX_Vector *) tiles;
    for (int i = 0; i < 16; i++) turn_pair(x + i, x + 16 + i, r[0][i], r[1][i]);
}

// ---- KV ----
// 1ヘッド分のタイル QB 個の n 行を、8bit にして to[行] に書く。倍率は 32次元ごと。丸め方は kv_put と同じ
static inline void kv_rows(const uint8_t * tiles, int n, uint8_t * const * to) {
    const HVX_Vector sign = Q6_Vh_vsplat_R(0x8000), half = Q6_Vh_vsplat_R(0x3800);
    for (int i = 0; i < (n + 1) / 2; i++) {
        HVX_Vector h[QB];
        hf d[2][QB];
        for (int t = 0; t < QB; t++) {
            const HVX_Vector v = ((const HVX_Vector *) tiles)[t * 16 + i];
            HVX_Vector m = Q6_V_vand_VV(v, Q6_Vh_vsplat_R(0x7fff));
            for (int r = 64; r >= 4; r /= 2) m = Q6_Vhf_vmax_VhfVhf(m, Q6_V_vror_VR(m, r));
            union {
                int32_t i;
                hf f[2];
            } u = { Q6_R_vextract_VR(m, 0) }, id;
            for (int k = 0; k < 2; k++) {
                d[k][t] = (hf) ((float) u.f[k] / 127.0f);
                const float s = (float) d[k][t];
                id.f[k] = s > 1.6e-5f ? (hf) (1.0f / s) : (hf) 0;
            }
            const HVX_Vector q = mul_hf(v, Q6_V_vsplat_R(id.i));
            h[t] = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(q, Q6_V_vor_VV(Q6_V_vand_VV(q, sign), half))));
        }
        for (int c = 0; c < 2; c++) {
            const HVX_VectorPair a = Q6_W_vdeal_VVR(h[4 * c + 1], h[4 * c], -2), b = Q6_W_vdeal_VVR(h[4 * c + 3], h[4 * c + 2], -2);
            STORE(to[2 * i] + c * 128) = Q6_Vb_vpack_VhVh_sat(Q6_V_lo_W(b), Q6_V_lo_W(a));
            if (2 * i + 1 < n) STORE(to[2 * i + 1] + c * 128) = Q6_Vb_vpack_VhVh_sat(Q6_V_hi_W(b), Q6_V_hi_W(a));
        }
        memcpy(to[2 * i] + 256, d[0], sizeof d[0]);
        if (2 * i + 1 < n) memcpy(to[2 * i + 1] + 256, d[1], sizeof d[1]);
    }
}
// 32行の K を、行列積の重み QB タイル (行 = 次元、列 = 位置) に開く
static inline void k_open(const uint8_t * const * rows, uint8_t * dst) {
    HVX_Vector *o = (HVX_Vector *) dst, s[4], sc[QB];
    uint64_t d[64] __attribute__((aligned(128)));
    for (int k = 0; k < 32; k++) memcpy(d + 2 * k, rows[k] + 256, 16);
    for (int i = 0; i < 4; i++) s[i] = ((HVX_Vector *) d)[i];
    for (int r = 0; r < 5; r++) {   // [位置][区画] を [区画][位置] に
        const HVX_VectorPair a = Q6_W_vshuff_VVR(s[2], s[0], -2), b = Q6_W_vshuff_VVR(s[3], s[1], -2);
        s[0] = Q6_V_lo_W(a), s[1] = Q6_V_hi_W(a), s[2] = Q6_V_lo_W(b), s[3] = Q6_V_hi_W(b);
    }
    for (int i = 0; i < 4; i++) {
        const HVX_VectorPair p = Q6_W_vshuff_VVR(s[i], s[i], -2);
        sc[2 * i] = Q6_V_lo_W(p), sc[2 * i + 1] = Q6_V_hi_W(p);
    }
    for (int h = 0; h < 2; h++) {
        HVX_Vector a[32];
        for (int k = 0; k < 32; k++) a[k] = LOAD(rows[k] + h * 128);
        for (int r = 0; r < 5; r++) {   // 2次元ずつを単位に、行と列を入れ替える
            HVX_Vector b[32];
            for (int i = 0; i < 16; i++) {
                const HVX_VectorPair p = Q6_W_vshuff_VVR(a[i + 16], a[i], -2);
                b[2 * i] = Q6_V_lo_W(p), b[2 * i + 1] = Q6_V_hi_W(p);
            }
            for (int i = 0; i < 32; i++) a[i] = b[i];
        }
        for (int i = 0; i < 32; i++) {
            const HVX_VectorPair p = Q6_Wh_vunpack_Vb(a[i]);
            *o++ = mul_hf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p)), sc[h * 4 + i / 8]);
            *o++ = mul_hf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p)), sc[h * 4 + i / 8]);
        }
    }
}
// 32行の V を、重みのタイル (行 = 位置、列 = 次元) に開く。次元の 32個ごとのタイルは gap 個おきに置く
static inline void v_open(const uint8_t * const * rows, uint8_t * dst, int gap) {
    for (int k = 0; k < 32; k += 2) {
        uint16_t d[2][QB];
        memcpy(d[0], rows[k] + 256, 16), memcpy(d[1], rows[k + 1] + 256, 16);
        for (int h = 0; h < 2; h++) {
            const HVX_VectorPair p = Q6_W_vshuff_VVR(LOAD(rows[k + 1] + h * 128), LOAD(rows[k] + h * 128), -1);
            const HVX_VectorPair q[2] = { Q6_Wh_vunpack_Vb(Q6_V_lo_W(p)), Q6_Wh_vunpack_Vb(Q6_V_hi_W(p)) };
            for (int i = 0; i < 4; i++) {
                const int b = h * 4 + i;
                const HVX_Vector v = i & 1 ? Q6_V_hi_W(q[i / 2]) : Q6_V_lo_W(q[i / 2]);
                *(HVX_Vector *) (dst + (size_t) b * gap * HTP_TILE + k * 64) = mul_hf(Q6_Vhf_equals_Vh(v), Q6_V_vsplat_R(d[0][b] | (uint32_t) d[1][b] << 16));
            }
        }
    }
}

// ---- 塊の選択 ----
static inline void ip_open(const float * ip, int n, uint8_t * dst) {   // 塊 n 個 (32 まで) の検索キーを、重みのタイル 4つに。足りない列は 0
    for (int c = 0; c < QID; c += 64) {
        HVX_Vector a[32];
        for (int i = 0; i < 32; i++) {
            a[i] = Q6_V_vzero();
            if (i >= n) continue;
            const HVX_VectorPair p = Q6_W_vdeal_VVR(LOAD(ip + i * QID + c + 32), LOAD(ip + i * QID + c), -4);
            a[i] = narrow(Q6_V_lo_W(p), Q6_V_hi_W(p));
        }
        transpose(a);
        for (int i = 0; i < 32; i++) ((HVX_Vector *) (dst + c / 32 * HTP_TILE))[i] = a[i];
    }
}
typedef struct {
    uint8_t * score;   // [2トークンの組][塊 32個ごと] の 128バイト
    int tiles, P;   // tiles: 塊 32個ごとの数、P: 最初のトークンの位置
} Scores;
static inline void then_score(Slot * s, Team * t) {   // 4ヘッドの内積の、負を 0 にした和
    const Scores * o = s->h;
    (void) t;
    for (int g = 0; g < s->mul.G / QIH; g++) {
        const HVX_Vector * x = (const HVX_Vector *) (s->mul.out + g * QIH * HTP_TILE);
        uint8_t * to = o->score + ((size_t) g * 16 * o->tiles + s->k) * 128;
        const size_t row = (size_t) o->tiles * 128;
        for (int i = 0; i < 16; i++) {
            HVX_VectorPair a = mulw(Q6_V_vzero(), Q6_V_vzero());
            for (int h = 0; h < QIH; h++) a = addw(a, mulw(Q6_Vhf_vmax_VhfVhf(x[h * 16 + i], Q6_V_vzero()), Q6_Vh_vsplat_R(0x3c00)));
            *(HVX_Vector *) (to + i * row) = Q6_Vhf_equals_Wqf32(a);
        }
        // まだ埋まっていない塊は選ばない
        const int P = o->P + g * 32;
        if ((s->k + 1) * 32 <= (P + 1) / 4) continue;
        for (int r = 0; r < 32; r++)
            for (int b = (P + r + 1) / 4 > s->k * 32 ? (P + r + 1) / 4 - s->k * 32 : 0; b < 32; b++)
                ((volatile int16_t *) (to + r / 2 * row))[b * 2 + (r & 1)] = (int16_t) 0xbc00;
    }
}
static inline HVX_Vector bits_of(HVX_VectorPred q) {   // 2行 x 32列の判定を 1bit ずつに。語 0 に列 0〜15、語 16 に列 16〜31 (下半分が前の行)
    static const uint32_t one[32]
        __attribute__((aligned(128))) = { 0x00010001, 0x00020002, 0x00040004, 0x00080008, 0x00100010, 0x00200020, 0x00400040, 0x00800080, 0x01000100,
            0x02000200, 0x04000400, 0x08000800, 0x10001000, 0x20002000, 0x40004000, 0x80008000, 0x00010001, 0x00020002, 0x00040004, 0x00080008, 0x00100010,
            0x00200020, 0x00400040, 0x00800080, 0x01000100, 0x02000200, 0x04000400, 0x08000800, 0x10001000, 0x20002000, 0x40004000, 0x80008000 };
    HVX_Vector v = Q6_V_vand_QV(q, *(const HVX_Vector *) one);
    for (int r = 32; r >= 4; r /= 2) v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, r));
    return v;
}
// 2トークン分の点数 s [塊 32個ごと] から、上位 QTOP 個の塊を選ぶ。同点は番号の小さい方。n: それぞれの塊の数。QTOP 以下なら全部
static inline void pick(const HVX_Vector * s, int tiles, const int * n, uint32_t * a, uint32_t * b) {
    const HVX_Vector one = Q6_Vh_vsplat_R(1);
    int lo[2] = { 0, 0 }, hi[2] = { 0x7c01, 0x7c01 },
        have[2] = { n[0], n[1] };   // lo 以上のものが have 個 (QTOP 個以上) ある。hi 以上のものは QTOP 個より少ない
    while (hi[0] - lo[0] > 1 || hi[1] - lo[1] > 1) {   // 正の fp16 は、整数として比べても順が同じ。1回の読み込みで、間を 5つに分ける
        int m[4][2];
        HVX_Vector th[4];
        for (int q = 0; q < 4; q++) {
            for (int k = 0; k < 2; k++) m[q][k] = lo[k] + (hi[k] - lo[k]) * (q + 1) / 5;
            th[q] = Q6_V_vsplat_R(((m[q][0] - 1) & 0xffff) | (uint32_t) (m[q][1] - 1) << 16);
        }
        const HVX_Vector t0 = th[0], t1 = th[1], t2 = th[2], t3 = th[3];
        HVX_Vector c0 = Q6_V_vzero(), c1 = c0, c2 = c0, c3 = c0;
        for (int j = 0; j < tiles; j++) {
            const HVX_Vector v = s[j];
            c0 = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VhVh(v, t0), c0, one), c1 = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VhVh(v, t1), c1, one);
            c2 = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VhVh(v, t2), c2, one), c3 = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VhVh(v, t3), c3, one);
        }
        HVX_Vector c[4] = { c0, c1, c2, c3 };
        uint32_t count[4];
        for (int q = 0; q < 4; q++) {
            for (int r = 64; r >= 4; r /= 2) c[q] = Q6_Vh_vadd_VhVh(c[q], Q6_V_vror_VR(c[q], r));
            count[q] = Q6_R_vextract_VR(c[q], 0);
        }
        for (int k = 0; k < 2; k++)
            for (int q = 3; q >= 0 && m[q][k] > lo[k]; q--) {
                const int x = k ? count[q] >> 16 : count[q] & 0xffff;
                if (x >= QTOP) {
                    lo[k] = m[q][k], have[k] = x;
                    break;
                }
                hi[k] = m[q][k];
            }
    }
    uint32_t * to[2] = { a, b };
    const HVX_Vector ge = Q6_V_vsplat_R((lo[0] - 1 & 0xffff) | (uint32_t) (lo[1] - 1) << 16), gt = Q6_V_vsplat_R(lo[0] | lo[1] << 16);
    for (int j = 0; j < tiles; j += 32) {   // 判定の語 0 と 16 から、前と次のトークンの 32bit を作って、32個ずつ集める
        HVX_Vector x = Q6_V_vzero(), y = x;
        for (int i = j; i < j + 32; i++) {
            const HVX_Vector v = i < tiles ? bits_of(Q6_Q_vcmp_gt_VhVh(s[i], ge)) : Q6_V_vzero(), u = Q6_V_vror_VR(v, 64);
            x = Q6_V_valign_VVR(Q6_Vh_vshuffe_VhVh(u, v), x, 4), y = Q6_V_valign_VVR(Q6_Vh_vshuffo_VhVh(u, v), y, 4);
        }
        *(HVX_Vector *) (a + j) = x, *(HVX_Vector *) (b + j) = y;
    }
    for (int k = 0; k < 2; k++) {
        if (n[k] <= QTOP) continue;
        for (int j = tiles - 1, more = have[k] - QTOP; more > 0; j--) {   // 境目と同点のものを、後ろから外す
            const HVX_Vector v = bits_of(Q6_Q_vcmp_gt_VhVh(s[j], gt));
            const uint32_t x = Q6_R_vextract_VR(v, 0), y = Q6_R_vextract_VR(v, 64);
            uint32_t same = to[k][j] & ~(k ? x >> 16 | (y & 0xffff0000) : (x & 0xffff) | y << 16);
            for (; same && more > 0; more--) {
                const uint32_t bit = 1u << (31 - __builtin_clz(same));
                same &= ~bit, to[k][j] &= ~bit;
            }
        }
    }
}

// ---- softmax ----
// exp(x) * 64。x は 0 以下で、-14 より小さいと -14 とみなす (0.0000008 倍)。64倍は、fp16 で表せる下の端を広げるため。HMX の結果の倍率で戻す
// x * log2(e) を 1/1024 単位の整数 k にすると、上の桁が fp16 の指数、下の 10 桁 f が仮数に近い値になる。2^f - 1 との差 0.343 f (1 - f) だけを引く (誤差 0.3%)
static inline HVX_Vector exp64(HVX_Vector x) {
    // 指数に 11 を足して 2048倍にし、整数へ。23637 / 32768 = log2(e) / 2
    const HVX_Vector t = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(Q6_Vhf_vmax_VhfVhf(x, Q6_Vh_vsplat_R(0xcb00)), Q6_Vh_vsplat_R(11 << 10)));
    const HVX_Vector k = Q6_Vh_vmpy_VhRh_s1_rnd_sat(t, 23637 * 0x10001), f = Q6_Vh_vasl_VhR(k, 6);   // f: 16bit の小数。1 - f は、符号を変えるだけ
    const HVX_Vector a = Q6_Vuh_vmpy_VuhVuh_rs16(f, Q6_Vh_vsub_VhVh(Q6_V_vzero(), f));
    return Q6_Vh_vsub_VhVh(Q6_Vh_vadd_VhVh(k, Q6_Vh_vsplat_R(21 << 10)), Q6_Vh_vmpy_VhRh_s1_rnd_sat(a, 176 * 0x10001));
}
typedef struct {
    const Qsa * m;
    QsaState * st;
    QsaWork * w;
    const DeltaTable * tab;
    uint8_t *act, *q, *core, *chunk[2],
        *mask[2];   // q [ヘッド][組][QB]、core [組][QH][QB]、chunk: K [CT][QB] と V [QB + 1][CT] (最後は全部 1)、mask: 参照する所だけ全ビットが 1 [組][CT]
    const uint8_t * unit;   // HMX の倍率 (hmx_unit_scale)
    int P, T, G;
} QsaRun;
// 1つの仕事 (塊の列 c 番目、ヘッド h、組 ga から) は、K との積 → softmax → V との積 → それまでの和に足す、の順に進む。s->k にまとめて持つ
static inline int unit_key(int c, int h, int ga) { return c << 8 | h << 4 | ga; }
static inline void then_sum(Slot * s, Team * t);
static inline void then_softmax(Slot * s, Team * t) {
    const QsaRun * r = s->h;
    QsaWork * w = r->w;
    const int c = s->k >> 8, h = s->k >> 4 & 15, ga = s->k & 15, G = s->mul.G, J = s->mul.J;
    const uint64_t want = s->mul.on;
    const HVX_Vector low = Q6_Vh_vsplat_R(0xfbff);   // fp16 の一番小さい値
    for (int g = 0; g < G; g++) {
        const uint32_t some = want >> 16 * g & 0xffff;
        if (!some) continue;
        int at[CT], N = 0;   // 要るタイル (ベクトルの番号で)
        for (uint32_t x = some; x; x &= x - 1) at[N++] = __builtin_ctz(x) * 16;
        const int first = !w->seen[h][ga + g];
        uint8_t * S = s->mul.out + g * CT * HTP_TILE;
        const uint8_t * on = r->mask[c & 1] + (size_t) (ga + g) * CT * HTP_TILE;
        // 行を 4 x 2 ずつ、枝分かれを置かずに進める (命令を並べて流せるように。1ベクトルずつだと数倍遅い)
        uint32_t top[32] __attribute__((aligned(128)));   // 2行ずつの最大値
        *(HVX_Vector *) top = first ? low : w->top[h][ga + g];
        const HVX_Vector before = *(HVX_Vector *) top;
        for (int i = 0; i < 16; i += 4) {
            HVX_Vector * v = (HVX_Vector *) S + i;
            const HVX_Vector * o = (const HVX_Vector *) on + i;
            HVX_Vector m0 = Q6_V_vsplat_R(top[i]), m1 = Q6_V_vsplat_R(top[i + 1]), m2 = Q6_V_vsplat_R(top[i + 2]), m3 = Q6_V_vsplat_R(top[i + 3]);
#define ON(k) Q6_Q_vcmp_gt_VhVh(Q6_V_vzero(), b[k])
            for (int j = 0; j < N; j++) {
                const HVX_Vector *a = v + at[j], *b = o + at[j];
                m0 = Q6_Vhf_vmax_VhfVhf(m0, Q6_V_vmux_QVV(ON(0), a[0], low)), m1 = Q6_Vhf_vmax_VhfVhf(m1, Q6_V_vmux_QVV(ON(1), a[1], low));
                m2 = Q6_Vhf_vmax_VhfVhf(m2, Q6_V_vmux_QVV(ON(2), a[2], low)), m3 = Q6_Vhf_vmax_VhfVhf(m3, Q6_V_vmux_QVV(ON(3), a[3], low));
            }
            HVX_Vector m[4] = { m0, m1, m2, m3 };
            for (int k = 0; k < 4; k++) {
                for (int r = 64; r >= 4; r /= 2) m[k] = Q6_Vhf_vmax_VhfVhf(m[k], Q6_V_vror_VR(m[k], r));
                top[i + k] = Q6_R_vextract_VR(m[k], 0);
            }
            m0 = Q6_V_vsplat_R(top[i]), m1 = Q6_V_vsplat_R(top[i + 1]), m2 = Q6_V_vsplat_R(top[i + 2]), m3 = Q6_V_vsplat_R(top[i + 3]);
            for (int j = 0; j < N; j++) {
                HVX_Vector * a = v + at[j];
                const HVX_Vector * b = o + at[j];
                const HVX_Vector x0 = exp64(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(a[0], m0))),
                                 x1 = exp64(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(a[1], m1)));
                const HVX_Vector x2 = exp64(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(a[2], m2))),
                                 x3 = exp64(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(a[3], m3)));
                a[0] = Q6_V_vand_VV(b[0], x0), a[1] = Q6_V_vand_VV(b[1], x1), a[2] = Q6_V_vand_VV(b[2], x2), a[3] = Q6_V_vand_VV(b[3], x3);
            }
#undef ON
        }
        // それまでの和に掛ける exp(古い最大値 - 新しい最大値)。最初は 0
        const HVX_Vector now = *(HVX_Vector *) top;
        w->top[h][ga + g] = now;
        if (first) continue;
        const HVX_Vector keep = exp64(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(before, now)));
        w->sum[h][ga + g] = MULS(MULS(w->sum[h][ga + g], rows_sf(keep)), splat_sf(1.0f / 64));
        *(HVX_Vector *) top = keep;
        HVX_Vector back[16];
        for (int i = 0; i < 16; i++) back[i] = Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(top[i]), Q6_Vh_vsplat_R(0x2400));   // 1/64
        HVX_Vector * restrict o = (HVX_Vector *) (r->core + ((size_t) (ga + g) * QH + h) * QB * HTP_TILE);
        for (int d = 0; d < QB; d++)
            for (int i = 0; i < 16; i++) o[d * 16 + i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(back[i], o[d * 16 + i]));
    }
    s->mul = (Mul) { s->mul.out, r->chunk[c & 1] + CT * QB * HTP_TILE, s->mul.out + UG * CT * HTP_TILE, J, CT, G, QB + 1, QB + 1, r->unit, want, 1 };
    s->then = then_sum;
    slot_post(t, s);
}
static inline void then_sum(Slot * s, Team * t) {
    const QsaRun * r = s->h;
    (void) t;
    const int h = s->k >> 4 & 15, ga = s->k & 15;
    for (int g = 0; g < s->mul.G; g++) {
        if (!(s->mul.on >> 16 * g & 0xffff)) continue;
        uint8_t * seen = &r->w->seen[h][ga + g];
        const HVX_Vector * restrict x = (const HVX_Vector *) (s->mul.out + g * (QB + 1) * HTP_TILE);
        HVX_Vector * restrict o = (HVX_Vector *) (r->core + ((size_t) (ga + g) * QH + h) * QB * HTP_TILE);
        if (*seen)
            for (int i = 0; i < 16 * QB; i++) o[i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(o[i], x[i]));
        else
            for (int i = 0; i < 16 * QB; i++) o[i] = x[i];
        // 最後のタイルは重みの和 (V の横の、全部 1 の列との積)。どの列も同じなので、2行分ずつ 1語を集める
        HVX_Vector a = Q6_V_vzero(), *sum = &r->w->sum[h][ga + g];
        for (int i = 0; i < 16; i++) a = Q6_V_valign_VVR(x[16 * QB + i], a, 4);
        a = rows_sf(Q6_V_vror_VR(a, 64));
        *sum = *seen ? ADDS(*sum, a) : a;
        *seen = 1;
    }
}
// 合わせた列の j 番目のタイル (塊 8つ、32行) の番地。足りない所は 0 の行
static inline void rows_of(const QsaRun * r, int v, int kv, int j, const uint8_t ** rows) {
    static const uint8_t none[QROW] __attribute__((aligned(128)));
    for (int i = 0; i < 8; i++) {   // 塊の 4行は続いている (QSEG は 4 の倍数)
        const int b = j * 8 + i, pos = b < r->w->n_cells ? r->w->cells[b] * 4 : r->P + r->T;
        const uint8_t * a = pos < r->P + r->T ? kv_at(r->st, v, kv, pos) : 0;
        for (int k = 0; k < 4; k++) rows[i * 4 + k] = pos + k < r->P + r->T ? a + k * QROW : none;
    }
}
static inline void rows_fetch(const uint8_t * const * rows) {   // 続いている行はまとめて頼む
    for (int i = 0, n; i < 32; i += n) {
        for (n = 4; i + n < 32 && rows[i + n] == rows[i + n - 1] + QROW; n += 4) {}
        const uintptr_t a = (uintptr_t) rows[i] & ~(uintptr_t) 127;
        fetch((const uint8_t *) a, (int) ((uintptr_t) rows[i + n - 1] + QROW - a + 127) & ~127);
    }
}
static inline void mask_open(const QsaRun * r, int c, int g) {   // 32トークン分。16ヘッドで使い回す
    static const uint32_t bit[32] __attribute__((aligned(128))) = {
#define B4(x) x * 0x01010101u, x * 0x01010101u, x * 0x01010101u, x * 0x01010101u
        B4(1), B4(2), B4(4), B4(8), B4(16), B4(32), B4(64), B4(128)
#undef B4
    };
    const int t0 = g * 32;
    uint8_t * to = r->mask[c & 1] + (size_t) g * CT * HTP_TILE;
    for (uint32_t x = r->w->want[c][g]; x; x &= x - 1) {
        const int j = __builtin_ctz(x);
        const uint32_t * on = r->w->rt + ((size_t) (c * CT + j) * QG + g) * 16;
        for (int i = 0; i < 16; i++) ((HVX_Vector *) (to + j * HTP_TILE))[i] = Q6_V_vand_QR(Q6_Q_vand_VR(*(const HVX_Vector *) bit, on[i]), -1);
    }
    for (int i = 0; i < min_i(32, r->T - t0); i++) {   // まだ埋まっていない塊の、自分より後の位置は見ない
        const int pos = r->P + t0 + i, at = r->w->at_tail[(pos + 1) / 4 - r->P / 4] * 4;
        if ((pos + 1) % 4 && at / CHUNK == c)
            for (int k = at + (pos + 1) % 4; k < at + 4; k++) ((volatile int16_t *) (to + k % CHUNK / 32 * HTP_TILE))[i / 2 * 64 + k % 32 * 2 + (i & 1)] = 0;
    }
}
static inline void chunk_open(const QsaRun * r, int kv, int c, int i, int threads) {   // i: K のタイルの列 CT 個、V のタイルの列 CT 個、組ごとのマスク G 個
    const int all = (r->w->n_cells + 7) / 8, J = min_i(CT, all - c * CT), v = i >= CT, j = i % CT;
    const uint8_t * rows[32];
    if (i >= 2 * CT) return mask_open(r, c, i - 2 * CT);
    if (c == 0 && j + threads < J) rows_of(r, v, kv, j + threads, rows), rows_fetch(rows);
    if ((c + 1) * CT + j < all) rows_of(r, v, kv, (c + 1) * CT + j, rows), rows_fetch(rows);   // 次の列を頼んでおく
    if (j >= J) return;
    rows_of(r, v, kv, c * CT + j, rows);
    if (v) {
        uint8_t * to = r->chunk[c & 1] + (CT * QB + j) * HTP_TILE;
        v_open(rows, to, J);
        for (int k = 0; k < 16; k++) ((HVX_Vector *) (to + QB * J * HTP_TILE))[k] = Q6_Vh_vsplat_R(0x3c00);
    } else k_open(rows, r->chunk[c & 1] + j * QB * HTP_TILE);
}

// ---- 1層 ----
// VTCM は 8MB のうち、hmx_unit_scale を書いた先頭のタイル以外を全部使う (塊を選ぶときの点数の置き場所。ほかは 3,776 タイルまで)
enum { QSA_POOL = SLOTS * UNIT, QSA_TILES = 4095 };
static inline void qsa_strip(const uint8_t * w, int next, uint8_t * wgt, Mul m, Team * team, int id) {   // 8bit の重みの 32列。next バイト先を頼んでおく
    if (next) fetch(w + next, KD * Q8T_BYTES);
    Slot * o = slot_take(team, id);
    uint8_t * d = wgt + (o - team->slot[id]) * UNIT * HTP_TILE;
    q8t_to_tiles(w, d, KD);
    m.wgt = d, o->mul = m;
    slot_post(team, o);
}
// この回の K、V、検索キーを作って書く。t: 作業場所 [組][K 16、V 16、検索キー 4]
static inline void qsa_keys(const QsaRun * r, uint8_t * t, uint8_t * wgt, Team * team, int id) {
    enum { N = 2 * QKV * QB, ALL = N + QID / 32 };
    const int G = r->G, T = r->T, P = r->P, n = team->n;
    QsaWork * w = r->w;
    for (int s; (s = grab(team)) < ALL;) {
        const Mul m = { r->act, 0, t + s * HTP_TILE, KD, KD, G, 1, ALL };
        if (s < N) {
            const uint8_t * a = s < N / 2 ? r->m->k : r->m->v;
            qsa_strip(a + (size_t) (s % (N / 2)) * KD * Q8T_BYTES, s % (N / 2) + n < N / 2 ? n * KD * Q8T_BYTES : 0, wgt, m, team, id);
            continue;
        }
        Slot * o = slot_take(team, id);
        uint8_t * d = wgt + (o - team->slot[id]) * UNIT * HTP_TILE;
        bf16_to_tiles(r->m->ik + (size_t) (s - N) * 32 * D, D, d, KD);
        o->mul = m, o->mul.wgt = d;
        slot_post(team, o);
    }
    meet(team, id);
    for (int g; (g = grab(team)) < G;) {
        const int k = min_i(32, T - g * 32);
        uint8_t * a = t + (size_t) g * ALL * HTP_TILE;
        for (int h = 0; h < QKV; h++) {
            norm_tiles(a + h * QB * HTP_TILE, QB, w->wn[0], 1);
            turn_tiles(a + h * QB * HTP_TILE, w->turn[g]);
            for (int v = 0; v < 2; v++) {
                uint8_t * to[32];
                for (int i = 0; i < k; i++) to[i] = kv_at(r->st, v, h, P + g * 32 + i);
                kv_rows(a + (v * QKV + h) * QB * HTP_TILE, k, to);
            }
        }
        tiles_to_rows(a + N * HTP_TILE, 1, k, w->raw[3 + g * 32]);
    }
    meet(team, id);
    const int b0 = P / 4;
    for (int i; (i = grab(team)) < (P + T) / 4 - b0;) {   // 4つの平均 → 正規化 → 塊の先頭の位置で回転
        const hf * x = w->raw[(b0 + i) * 4 - P + 3];
        HVX_Vector v[2], one = Q6_Vh_vsplat_R(0x3400), s[32];   // 1/4
        for (int c = 0; c < 2; c++) {
            HVX_VectorPair a = mulw(LOAD(x + c * 64), one);
            for (int j = 1; j < 4; j++) a = addw(a, mulw(LOAD(x + j * QID + c * 64), one));
            v[c] = Q6_Vhf_equals_Wqf32(a);
        }
        for (int j = 0; j < 32; j++) s[j] = j ? Q6_V_vzero() : dot2(v, v);
        float k[32] __attribute__((aligned(128)));
        *(HVX_Vector *) k = rsqrt_sf(ADDS(MULS(rows_sum(s), splat_sf(1.0f / QID)), splat_sf(1e-6f)));
        float f[QID] __attribute__((aligned(128)));
        for (int c = 0; c < 2; c++) to_sf((const hf *) (v + c), f + c * 64, 64);
        for (int c = 0; c < QID; c += 32) STORE(f + c) = MULS(MULS(LOAD(f + c), splat_sf(k[0])), LOAD(r->m->ikn + c));
        const HVX_Vector a = LOAD(f), b = LOAD(f + 32), cs = w->turn4[i][0], sn = w->turn4[i][1];
        STORE(f) = SF(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, cs), Q6_Vqf32_vmpy_VsfVsf(b, sn)));
        STORE(f + 32) = SF(ADDQ(Q6_Vqf32_vmpy_VsfVsf(a, sn), Q6_Vqf32_vmpy_VsfVsf(b, cs)));
        for (int c = 0; c < QID; c += 32) STORE(ip_at(r->st, b0 + i) + c) = LOAD(f + c);
    }
    meet(team, id);
    if (id == 0)
        for (int i = T > QRING ? T - QRING : 0; i < T; i++) to_sf(w->raw[3 + i], r->st->ring + (P + i) % QRING * QID, QID);
    meet(team, id);
}
// 参照する塊を選ぶ。free: 使ってよい VTCM (room タイル)
static inline void qsa_select(const QsaRun * r, uint8_t * free, int room, uint8_t * wgt, Team * team, int id) {
    const int G = r->G, T = r->T, P = r->P, last = (P + T) / 4, B = (last + 31) / 32;
    QsaWork * w = r->w;
    if (last > QTOP) {
        uint8_t * iq = free;   // [組][ヘッド][4]
        for (int s; (s = grab(team)) < QIH * 4;) {
            Slot * o = slot_take(team, id);
            uint8_t * d = wgt + (o - team->slot[id]) * UNIT * HTP_TILE;
            bf16_to_tiles(r->m->iq + (size_t) s * 32 * D, D, d, KD);
            o->mul = (Mul) { r->act, d, iq + s * HTP_TILE, KD, KD, G, 1, QIH * 4 };
            slot_post(team, o);
        }
        meet(team, id);
        for (int i; (i = grab(team)) < G * QIH;) norm_tiles(iq + i * 4 * HTP_TILE, 4, w->wn[3], 1), turn_tiles(iq + i * 4 * HTP_TILE, w->turn[i / QIH]);
        meet(team, id);
        uint8_t * copy = iq + G * QIH * 4 * HTP_TILE;   // スレッドごとの、2トークン分の点数の写し
        const size_t row = (size_t) B * 128;
        const int near = (int) (G * QIH * 4 + (team->n * row + G * 16 * row) / HTP_TILE + 1) <= room;   // 点数が VTCM に載るか
        const Scores o = { near ? copy + team->n * row : w->score, B, P };
        for (int b; (b = grab(team)) < B;) {
            Slot * s = slot_take(team, id);
            uint8_t * d = wgt + (s - team->slot[id]) * UNIT * HTP_TILE;
            const float * ip = ip_at(r->st, b * 32);
            if (b + team->n < B) fetch((const uint8_t *) ip_at(r->st, (b + team->n) * 32), 4 * QID * min_i(32, last - (b + team->n) * 32) & ~127);
            ip_open(ip, min_i(32, last - b * 32), d);
            s->mul = (Mul) { iq, d, d + 4 * HTP_TILE, 4, 4, G * QIH, 1, 1 };
            s->then = then_score, s->h = (void *) &o, s->k = b;
            slot_post(team, s);
        }
        meet(team, id);
        for (int i; (i = grab(team)) < (T + 1) / 2;) {
            const HVX_Vector * s = (const HVX_Vector *) (o.score + i * row);
            if (!near) {
                if (i + team->n < (T + 1) / 2) fetch(o.score + (i + team->n) * row, (int) row);
                HVX_Vector * c = (HVX_Vector *) (copy + id * row);
                for (int j = 0; j < B; j++) c[j] = s[j];
                s = c;
            }
            const int t = i * 2, n[2] = { (P + t + 1) / 4, (P + t + 2) / 4 };
            pick(s, B, n, w->sel + (size_t) t * w->stride, w->sel + (size_t) (t + 1) * w->stride);
        }
        meet(team, id);
    }
    for (int t; (t = grab(team)) < T;) {   // 選別しないトークンは全部。どのトークンも、まだ埋まっていない塊を足す
        const int n = (P + t + 1) / 4, done = last > QTOP ? B : 0;
        uint32_t * s = w->sel + (size_t) t * w->stride;
        memset(s + done, 0, (w->stride - done) * 4);
        if (n <= QTOP)
            for (int b = 0; b < n; b++) s[b / 32] |= 1u << b % 32;
        if ((P + t + 1) % 4) s[n / 32] |= 1u << n % 32;
    }
    meet(team, id);
    const int words = min_i((P + T + 3) / 4 / 32 + 1, w->stride);
    for (int i; (i = grab(team)) < G * ((words + 31) / 32);) {   // 行と列を入れ替え、組の誰かが選んだ塊を求める
        const int g = i % G, j = i / G * 32;
        HVX_Vector a[32], any = Q6_V_vzero();
        for (int t = 0; t < 32; t++)
            a[t] = g * 32 + t < T ? *(HVX_Vector *) (w->sel + (size_t) (g * 32 + t) * w->stride + j) : Q6_V_vzero(), any = Q6_V_vor_VV(any, a[t]);
        *(HVX_Vector *) (w->any + g * w->stride + j) = any;
        transpose(a);
        for (int k = 0; k < 32; k++) ((HVX_Vector *) w->by)[(size_t) (j + k) * QG + g] = a[k];
    }
    meet(team, id);
    if (id == 0) {   // 合わせた列。選んだ組の組み合わせごとに、隣の組み合わせとは1組しか違わない順 (グレイコード) で並べる
        int count[1 << QG] = { 0 }, k = 0;
        for (int pass = 0; pass < 2; pass++) {
            if (pass) {
                w->n_cells = k, k = 0;
                for (int i = 0, n = 0; i < 1 << QG; i++) {
                    const int c = count[i ^ i >> 1];
                    count[i ^ i >> 1] = n, n += c;
                }
                memset(w->want, 0, (size_t) ((w->n_cells + CHUNK / 4 - 1) / (CHUNK / 4)) * sizeof *w->want);
            }
            for (int j = 0; j < words; j++) {
                uint32_t v[QG], all = 0;
                for (int g = 0; g < G; g++) all |= v[g] = w->any[g * w->stride + j];
                for (; all; all &= all - 1, k++) {
                    const int b = __builtin_ctz(all), c = j * 32 + b;
                    if (!pass) {
                        int who = 0;
                        for (int g = 0; g < G; g++) who |= (v[g] >> b & 1) << g;
                        w->who[k] = who, count[who]++;
                        continue;
                    }
                    const int at = count[w->who[k]]++;
                    w->cells[at] = c;
                    if (c >= P / 4) w->at_tail[c - P / 4] = at;
                    for (int x = w->who[k]; x; x &= x - 1) w->want[at / (CHUNK / 4)][__builtin_ctz(x)] |= 1 << at % (CHUNK / 4) / 8;
                }
            }
        }
        memset(w->seen, 0, sizeof w->seen);
    }
    meet(team, id);
    const int all = (w->n_cells + 7) / 8;
    for (int i; (i = grab(team)) < all;) {
        for (int g = 0; g < G; g += 2) {
            HVX_Vector x = Q6_V_vzero(), y = x;
            for (int k = 0; k < 8 && i * 8 + k < w->n_cells; k++) {
                const int c = w->cells[i * 8 + k];
                const HVX_Vector * v = (const HVX_Vector *) w->by + (size_t) (c / 32) * QG + g;
                x = Q6_V_vor_VV(x, Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v[0], c % 32), Q6_V_vsplat_R(1)), k));
                if (g + 1 < G) y = Q6_V_vor_VV(y, Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v[1], c % 32), Q6_V_vsplat_R(1)), k));
            }
            const HVX_Vector h = Q6_Vh_vpacke_VwVw(y, x);
            ((HVX_Vector *) w->rt)[(size_t) i * QG / 2 + g / 2] = Q6_V_vor_VV(h, Q6_Vh_vasl_VhR(h, 8));
        }
    }
    meet(team, id);
}
// 1層分。全スレッドが同じ引数で呼ぶ (id だけが違う)。x [T][D] から、位置 P からの KV と検索キーを st に書き、y [T][D] を求める
// rot [3 + T][64]: 位置 P - 3 からの回転 (cos 32個、sin 32個)。CPU と同じ値を渡す。vtcm: QSA_TILES タイル。すぐ前に hmx_unit_scale を書いておく
// 照合を短く済ませるため、ヘッド h0〜h1-1 と、出力の 32列ごとの組 s0〜s1-1 (KD 個のうち。偶数) だけを計算できる
static inline void qsa_net(const Qsa * m, const hf * x, const float * rot, int P, int T, QsaState * st, int h0, int h1, int s0, int s1, hf * y, QsaWork * w,
    uint8_t * vtcm, const DeltaTable * tab, Team * team, int id) {
    const int G = groups_of(T), n = team->n;
    uint8_t *act = vtcm, *pool = act + G * KD * HTP_TILE, *wgt = pool + id * QSA_POOL * HTP_TILE, *core = pool + TEAM_MAX * QSA_POOL * HTP_TILE;
    uint8_t *q = core + G * QH * QB * HTP_TILE, *chunk = q + G * QHK * QB * HTP_TILE, *mask = chunk + 2 * CT * (2 * QB + 1) * HTP_TILE;
    const QsaRun r = { m, st, w, tab, act, q, core, { chunk, chunk + CT * (2 * QB + 1) * HTP_TILE }, { mask, mask + G * CT * HTP_TILE }, vtcm - HTP_TILE, P, T,
        G };
    meet(team, id);
    if (id == 0) {
        norm_weight(m->kn, QT, w->wn[0]), norm_weight(m->qn, QT, w->wn[1]), norm_weight(m->ikn, QID, w->wn[2]), norm_weight(m->iqn, QID, w->wn[3]);
        for (int i = P > 3 ? 0 : 3 - P; i < 3; i++) to_hf(st->ring + (P - 3 + i) % QRING * QID, w->raw[i], QID);
    }
    meet(team, id);
    for (int g; (g = grab(team)) < G;) {
        const int k = min_i(32, T - g * 32);
        const hf * from = x + g * 32 * D;
        fetch((const uint8_t *) from, D * k), fetch((const uint8_t *) from + D * k, D * k);
        gather_tiles(from, D, 0, k, act + g * KD * HTP_TILE, KD);
        hf t[32][64] __attribute__((aligned(128)));
        for (int i = 0; i < k; i++) to_hf(rot + (3 + g * 32 + i) * 64, t[i], 64);
        gather_tiles(t[0], 64, 0, k, (uint8_t *) w->turn[g], 2);
        for (int b = (P + g * 32 + 3) / 4; b * 4 < P + g * 32 + k; b++)
            w->turn4[b - P / 4][0] = LOAD(rot + (b * 4 - P + 3) * 64), w->turn4[b - P / 4][1] = LOAD(rot + (b * 4 - P + 3) * 64 + 32);
        if (g == 0 && P % 4) w->turn4[0][0] = LOAD(rot + (3 - P % 4) * 64), w->turn4[0][1] = LOAD(rot + (3 - P % 4) * 64 + 32);
    }
    meet(team, id);
    qsa_keys(&r, core, wgt, team, id);
    qsa_select(&r, core, QSA_TILES - (int) (core - vtcm) / HTP_TILE, wgt, team, id);
    if (h1 - h0 < QH && id == 0) memset(core, 0, (size_t) G * QH * QB * HTP_TILE);
    meet(team, id);
    const int chunks = ((w->n_cells + 7) / 8 + CT - 1) / CT;
    for (int kv = 0; kv < QKV; kv++) {
        const int a = kv * QHK > h0 ? kv * QHK : h0, b = min_i((kv + 1) * QHK, h1), H = b - a;   // このKVのヘッドのうち、計算するもの
        if (H <= 0) continue;
        for (int z = 0; z < 2; z++) {
            for (int s; (s = grab(team)) < H * QB;) {
                const int h = a + s / QB, next = s + n < H * QB ? ((a + (s + n) / QB) * 2 * QB + (s + n) % QB) - (h * 2 * QB + s % QB) : 0;
                qsa_strip(m->q + (size_t) (h * 2 * QB + z * QB + s % QB) * KD * Q8T_BYTES, next * KD * Q8T_BYTES, wgt,
                    (Mul) { act, 0, q + (size_t) ((h - kv * QHK) * G * QB + s % QB) * HTP_TILE, KD, KD, G, 1, QB }, team, id);
            }
            meet(team, id);
            if (z) break;
            for (int i; (i = grab(team)) < H * G + 2 * CT + G;) {
                uint8_t * t = q + (size_t) ((a - kv * QHK) * G + i) * QB * HTP_TILE;
                if (i < H * G) norm_tiles(t, QB, w->wn[1], 1.0f / 16), turn_tiles(t, w->turn[i % G]);   // 1/16 は、1 / sqrt(次元の数)
                else chunk_open(&r, kv, 0, i - H * G, n);
            }
            meet(team, id);
            // 列 c の計算と、列 c + 1 を開くのを同時に進める
            const int parts = (G + UG - 1) / UG;
            for (int c = 0; c < chunks; c++) {
                const int J = min_i(CT, (w->n_cells + 7) / 8 - c * CT);
                for (int i; (i = grab(team)) < H * parts + (c + 1 < chunks ? 2 * CT + G : 0);) {
                    if (i >= H * parts) {
                        chunk_open(&r, kv, c + 1, i - H * parts, n);
                        continue;
                    }
                    const int h = a + i / parts, ga = i % parts * UG;
                    uint64_t on = 0;
                    for (int g = 0; g < UG && ga + g < G; g++) on |= (uint64_t) w->want[c][ga + g] << 16 * g;
                    if (!on) continue;
                    Slot * o = slot_take(team, id);
                    uint8_t * d = wgt + (o - team->slot[id]) * UNIT * HTP_TILE;
                    o->mul = (Mul) { q + (size_t) ((h - kv * QHK) * G + ga) * QB * HTP_TILE, r.chunk[c & 1], d, QB, QB, min_i(UG, G - ga), J, CT, 0, on };
                    o->then = then_softmax, o->h = (void *) &r, o->k = unit_key(c, h, ga);
                    slot_post(team, o);
                }
                meet(team, id);
            }
        }
        for (int i; (i = grab(team)) < H * G;) {   // 重みの和で割り、sigmoid(z) を掛ける
            const int h = a + i / G, g = i % G;
            const HVX_Vector * z = (const HVX_Vector *) (q + (size_t) ((h - kv * QHK) * G + g) * QB * HTP_TILE);
            HVX_Vector * o = (HVX_Vector *) (core + (size_t) (g * QH + h) * QB * HTP_TILE);
            float s[32] __attribute__((aligned(128)));
            *(HVX_Vector *) s = w->sum[h][g];
            for (int j = 0; j < 16; j++) {
                const HVX_Vector ra = splat_sf(s[2 * j] > 0 ? 1 / s[2 * j] : 0), rb = splat_sf(s[2 * j + 1] > 0 ? 1 / s[2 * j + 1] : 0);
                for (int d = 0; d < QB; d++) {
                    const HVX_VectorPair p = mulw(o[d * 16 + j], sigmoid_hf(z[d * 16 + j], &tab->sig));
                    o[d * 16 + j] =
                        Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(SF(Q6_V_hi_W(p)), rb), Q6_Vqf32_vmpy_VsfVsf(SF(Q6_V_lo_W(p)), ra)));
                }
            }
        }
        meet(team, id);
    }
    // 出力。1つの仕事は 64列。結果の置き場所は、2つを交互に使う (delta_net と同じ)
    enum { N = QH * QB, STRIDE = N * Q8T_BYTES };
    const DeltaRun rows = { .y = y, .T = T, .G = G };
    uint8_t * room = q + (size_t) id * SLOTS * (N + 2 * G) * HTP_TILE;
    for (int j = 0; id + j * n < (s1 - s0) / 2; j++) {
        const int s = s0 + 2 * (id + j * n);
        uint8_t * out = room + (size_t) (SLOTS * N + j % 2 * 2 * G) * HTP_TILE;
        for (int c = 0; c < 2; c++) {
            const uint8_t * weight = m->o + (size_t) (s + c) * STRIDE;
            if (c == 0) fetch(weight + STRIDE, STRIDE / 2), fetch(weight + STRIDE + STRIDE / 2, STRIDE / 2);
            else if (s + 2 * n < s1) fetch(weight + (2 * n - 1) * STRIDE, STRIDE / 2), fetch(weight + (2 * n - 1) * STRIDE + STRIDE / 2, STRIDE / 2);
            Slot * o = slot_take(team, id);
            uint8_t * d = room + (o - team->slot[id]) * N * HTP_TILE;
            q8t_to_tiles(weight, d, N);
            o->mul = (Mul) { core, d, out + c * G * HTP_TILE, N, N, G, 1, 1 };
            if (c) o->then = then_rows, o->h = (void *) &rows, o->k = s;
            slot_post(team, o);
        }
    }
    meet(team, id);
}
