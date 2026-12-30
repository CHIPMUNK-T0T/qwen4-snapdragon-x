// 40層の通し。続く T (512 まで) トークンを、埋め込みから最後の残差まで計算する。重みは、計算する層だけを NPU の番地に張る
#pragma once
#include "layout.h"
#include "ngram.h"
#include "qsa.h"
_Static_assert(LAY_PART == KD * KF * Q4T_BYTES && LAY_TILE4 == Q4T_BYTES && LAY_TILE8 == Q8T_BYTES && LAY_ROW == QROW && LAY_SEG == QSEG && LAY_T == T_MAX,
    "layout.h and the kernels differ");
_Static_assert(LAY_HC_INJ - LAY_HC_DOWN == HR * HS * HC_STRIP && LAY_S_HIST == 2 * GV * GD * GD && LAY_S_SIZE - LAY_S_HIST == 2 * 3 * GC,
    "layout.h and the kernels differ");
_Static_assert(LAY_TOP == QTOP && LAY_S_RING == 4 * QRING * QID && LAY_S_END - LAY_S_PLE == 4 * NRING * HS * D, "layout.h and the kernels differ");

enum { PASS_STEP = 256 };   // MoE 以外は、VTCM の広さのためにこの数ずつ
typedef struct {
    // 用意するもの
    const uint8_t * (*open)(
        void *, int);   // 層 il の重みを張って、番地を返す。失敗なら 0。QSA の層なら seg も入れる。返した番地は、その次の層を張り終えるまで使える
    void (*flush)(const void *, size_t);   // 書いた所を CPU から見えるようにする
    void * ctx;
    const uint8_t * ngram;
    uint8_t *state, *seg[LAY_SEGS];   // layout.h の並び。seg は今の QSA の層の分
    hf *x, *y, *past;   // 作業用。[T][D]、[T][D]、[NBACK + PASS_STEP][4 * D]
    MoeWork * moe;
    DeltaGate * gate;
    QsaWork * qsa;   // qsa_work で、位置 P + T の分まで用意しておく
    // 1回ごとの入力と出力
    int P, T;
    const hf *emb, *words;   // [T][D]。語の埋め込みと、N-gram の表から引いた値
    const float * rot;   // [3 + T][64]。位置 P - 3 からの回転
    hf * res;   // [T][4][D]。最後の残差
    // 内部
    hf inj[LAY_T * HS];
    const uint8_t * w;
    int failed;
    uint64_t us[6];   // hc、DeltaNet、QSA、MoE、N-gram、その他
} Pass;
static inline Hc pass_hc(const uint8_t * w) { return (Hc) { (const float *) w, w + LAY_HC_DOWN, w + LAY_HC_INJ, w + LAY_HC_UP }; }
#define PASS_TIME(k)                                 \
    if (id == 0) {                                   \
        const uint64_t now = HAP_perf_get_time_us(); \
        p->us[k] += now - last, last = now;          \
    }
static void pass_run(Pass * p, uint8_t * vtcm, Team * team, int id) {
    const DeltaTable tab = delta_table();
    const int T = p->T;
    uint64_t last = HAP_perf_get_time_us();
    meet(team, id);
    for (int t; (t = grab(team)) < T;)
        for (int s = 0; s < HS; s++)
            for (int i = 0; i < D; i += 64) STORE(p->res + ((size_t) t * HS + s) * D + i) = LOAD(p->emb + (size_t) t * D + i);
    meet(team, id);
    for (int il = 0; il < LAY_LAYERS; il++) {
        if (id == 0) p->failed |= !(p->w = p->open(p->ctx, il));
        meet(team, id);
        if (p->failed) return;
        const uint8_t *w = p->w, *m = w + LAY_MIX;
        const Hc before[2] = { pass_hc(w + LAY_HC), pass_hc(w + LAY_HC + LAY_HC_SIZE) };
        uint8_t * st = p->state + lay_state(il);
        PASS_TIME(5)
        for (int a = 0; a < T; a += PASS_STEP) {
            const int n = min_i(PASS_STEP, T - a);
            hf *res = p->res + (size_t) a * HS * D, *inj = p->inj + a * HS, *y = p->y + (size_t) a * D;
            const hf * add = il ? y : 0;
            if (il == 1) {
                const uint8_t * g = p->ngram;
                const Ngram ng = { g, g + LAY_N_VALUE, (const float *) (g + LAY_N_NK), (const float *) (g + LAY_N_NQ), (const float *) (g + LAY_N_NC),
                    (const hf *) (g + LAY_N_CONV) };
                ngram_net(&ng, p->words + (size_t) a * D, res, p->P + a, n, add, inj, (float *) (p->state + LAY_S_PLE), 0, HS, p->past, vtcm, &tab, team, id);
                add = 0;
                PASS_TIME(4)
            }
            hc_net(&before[0], res, n, add, inj, 0, D / 64, p->x, vtcm, &tab, team, id);
            PASS_TIME(0)
            if (lay_is_qsa(il)) {
                const Qsa q = { m, w + LAY_Q_O, w + LAY_Q_K, w + LAY_Q_V, (const uint16_t *) (w + LAY_Q_IK), (const uint16_t *) (w + LAY_Q_IQ),
                    (const float *) (w + LAY_Q_KN), (const float *) (w + LAY_Q_QN), (const float *) (w + LAY_Q_IKN), (const float *) (w + LAY_Q_IQN) };
                QsaState s = { p->seg, (float *) st };
                qsa_net(&q, p->x, p->rot + a * 64, p->P + a, n, &s, 0, QH, 0, KD, y, p->qsa, vtcm, &tab, team, id);
                if (id == 0)
                    for (int from = p->P + a, end = from + n, to; from < end; from = to) {   // 小分けの境目で分ける
                        to = min_i(end, (from / QSEG + 1) * QSEG);
                        for (int k = 0; k < 2 * QKV; k++) p->flush(kv_at(&s, k / QKV, k % QKV, from), (size_t) (to - from) * QROW);
                        p->flush(ip_at(&s, from / 4), (size_t) ((to + 3) / 4 - from / 4) * QID * 4);
                    }
                PASS_TIME(2)
            } else {
                const Delta d = { m, w + LAY_D_OUT, (const uint16_t *) (w + LAY_D_BA), (const hf *) (w + LAY_D_CONV), (const float *) (w + LAY_D_NORM),
                    (const float *) (w + LAY_D_DT), (const float *) (w + LAY_D_A) };
                delta_net(&d, p->x, n, (hf *) st, (hf *) (st + LAY_S_HIST), 0, GK, 0, KD, y, p->gate, vtcm, &tab, team, id);
                PASS_TIME(1)
            }
        }
        for (int a = 0; a < T; a += PASS_STEP)
            hc_net(&before[1], p->res + (size_t) a * HS * D, min_i(PASS_STEP, T - a), p->y + (size_t) a * D, p->inj + a * HS, 0, D / 64, p->x + (size_t) a * D,
                vtcm, &tab, team, id);
        PASS_TIME(0)
        Moe moe;
        for (int e = 0; e < N_EXPERT; e++) moe.expert[e] = w + (size_t) e * LAY_EXPERT;
        moe.shared = (Expert) { w + LAY_SHARED, w + LAY_SHARED + LAY_SHARED_PART, w + LAY_SHARED + 2 * LAY_SHARED_PART, D, FF, 1 };
        moe.router = (const uint16_t *) (w + LAY_ROUTER), moe.shared_gate = (const float *) (w + LAY_SHARED_GATE);
        moe_net(&moe, p->x, T, 0, N_EXPERT, p->y, vtcm, p->moe, &tab.gate, team, id);
        PASS_TIME(3)
    }
    for (int t; (t = grab(team)) < T * HS;) hc_add(p->res + (size_t) t * D, p->y + (size_t) (t / HS) * D, p->inj[t]);
    meet(team, id);
    PASS_TIME(5)
}
