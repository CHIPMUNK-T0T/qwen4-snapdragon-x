// NPU のスレッドの分担。HVX を使う n 本は、全員が同じ手順を進み、仕事を番号で取り合い、区切りで待ち合わせる。
// HMX は、専用の1本 (hmx_serve) だけが使う。HMX をスレッドの間で受け渡すと1回に約 2ms かかり、同時に使うと NPU が止まる (2026-12-29)。
// 頼む側は、重みを開いたら待たずに次の重みを開く (スレッドごとに SLOTS 枠)
#pragma once
#include "dma.h"
#include "matmul.h"
#include <string.h>
enum { SLOTS = 2, SLOT_TILES = 66, TEAM_MAX = 4, RAWS = 2 };   // RAWS: 届いた重みを開く前に置く場所の数
typedef struct {   // 行列積の組。out[i * step + j] = act[i] * wgt[j] (i < G、j < J)。n タイルずつ。act は far タイルおきに並ぶ
    const uint8_t *act, *wgt;
    uint8_t * out;
    int n, far, G, J, step;
} Mul;
typedef struct Team Team;
typedef struct Slot {
    Mul mul;
    int state;   // 0: 空き、1: 頼んだ、2: 済んだ
    void (*then)(struct Slot *, Team *);   // 済んだ後に、頼んだスレッドがすること。0 なら無い
    void * h;   // ここから下は then が使う
    const void * p;
    int k;
} __attribute__((aligned(128))) Slot;
struct Team {
    int n, served;   // served: HMX のスレッドがあるか。無ければ、頼んだ側がその場で計算する (シミュレーター)
    int next, in, turn, quit;
    Slot slot[TEAM_MAX][SLOTS];
    DmaJob dma[TEAM_MAX][RAWS];   // VTCM に置かないこと
    int turn_of[TEAM_MAX];   // 次に使う枠
};
static inline void nap(void) { asm volatile("pause(#16)"); }
static inline int grab(Team * t) { return __atomic_fetch_add(&t->next, 1, __ATOMIC_RELAXED); }
static inline void mul_run(const Mul * m) {
    for (int i = 0; i < m->G; i++)
        for (int j = 0; j < m->J; j++) hmx_mul(m->act + i * m->far * HTP_TILE, m->wgt + j * m->n * HTP_TILE, m->n, m->out + (i * m->step + j) * HTP_TILE);
    (void) *(const volatile uint8_t *) (m->out + ((m->G - 1) * m->step + m->J - 1) * HTP_TILE);   // 最後のタイルが読めれば、書き込みは終わっている
}
static inline void hmx_serve(Team * t) {   // HMX を確保したスレッドで呼ぶ。quit まで戻らない
    while (!__atomic_load_n(&t->quit, __ATOMIC_ACQUIRE)) {
        int found = 0;
        for (int i = 0; i < t->n * SLOTS; i++) {
            Slot * s = &t->slot[i / SLOTS][i % SLOTS];
            if (__atomic_load_n(&s->state, __ATOMIC_ACQUIRE) != 1) continue;
            mul_run(&s->mul);
            __atomic_store_n(&s->state, 2, __ATOMIC_RELEASE);
            found = 1;
        }
        if (!found) nap();
    }
}
static inline void slot_post(Team * t, Slot * s) {
    if (!t->served) mul_run(&s->mul), s->state = 2;
    else __atomic_store_n(&s->state, 1, __ATOMIC_RELEASE);
}
static inline void slot_finish(Team * t, Slot * s) {   // 済むのを待ち、続きをして、枠を空ける。続きが同じ枠でまた頼むこともある
    while (s->state) {
        while (__atomic_load_n(&s->state, __ATOMIC_ACQUIRE) != 2) nap();
        void (*then)(Slot *, Team *) = s->then;
        s->then = 0, s->state = 0;
        if (then) then(s, t);
    }
}
// 次の枠。重みは wgt + 枠の番号 * SLOT_TILES タイルに開く
static inline Slot * slot_next(Team * t, int id, uint8_t ** wgt) {
    const int i = t->turn_of[id];
    t->turn_of[id] = (i + 1) % SLOTS;
    slot_finish(t, &t->slot[id][i]);
    *wgt += i * SLOT_TILES * HTP_TILE;
    return &t->slot[id][i];
}
static inline void meet(Team * t, int id) {   // 自分が頼んだものを片付け、全員がそろうまで待ち、仕事の番号を 0 に戻す
    for (int i = 0; i < SLOTS; i++) slot_finish(t, &t->slot[id][(t->turn_of[id] + i) % SLOTS]);
    const int turn = __atomic_load_n(&t->turn, __ATOMIC_RELAXED);
    if (__atomic_add_fetch(&t->in, 1, __ATOMIC_ACQ_REL) == t->n) {
        t->in = t->next = 0;
        __atomic_store_n(&t->turn, turn + 1, __ATOMIC_RELEASE);
    } else
        while (__atomic_load_n(&t->turn, __ATOMIC_ACQUIRE) == turn) nap();
}
