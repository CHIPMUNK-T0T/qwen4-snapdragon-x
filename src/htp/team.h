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
    const uint8_t * small;   // 0 でなければ、結果を 1/64 にする。hmx_unit_scale を書いた番地
    uint64_t on;   // 0 でなければ、組 i ごとに要るタイルを 16bit ずつで表す (G は 4 まで)。sum が 0 なら、要る j だけを計算する (J は 16 まで)
    int sum;   // 1 なら、続けて足す n タイル (16 まで) のうち、要るものだけを足す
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
    int n, served, plain;   // served: HMX のスレッドがあるか。無ければ、頼んだ側がその場で計算する (シミュレーター)。plain: DMA を使わない
    int next, in, turn, quit;
    Slot slot[TEAM_MAX][SLOTS];
    DmaJob dma[TEAM_MAX][RAWS];   // VTCM に置かないこと
    int turn_of[TEAM_MAX];   // 次に使う枠
};
static inline void nap(void) { asm volatile("pause(#16)"); }
static inline int grab(Team * t) { return __atomic_fetch_add(&t->next, 1, __ATOMIC_RELAXED); }
static inline void mul_run(const Mul * m) {
    if (m->small) Q6_bias_mxmem2_A((void *) (m->small + 256));
    const uint8_t * last = m->out;
    for (int i = 0; i < m->G; i++) {
        const uint8_t * act = m->act + i * m->far * HTP_TILE;
        const uint32_t on = m->on ? m->on >> 16 * i & 0xffff : 0;
        if (m->on && !on) continue;
        for (int j = 0; j < m->J; j++) {
            if (on && !m->sum && !(on >> j & 1)) continue;
            uint8_t * out = m->out + (i * m->step + j) * HTP_TILE;
            if (on && m->sum) hmx_mul_some(act, m->wgt + j * m->n * HTP_TILE, on, out);
            else hmx_mul(act, m->wgt + j * m->n * HTP_TILE, m->n, out);
            last = out;
        }
    }
    (void) *(const volatile uint8_t *) last;   // 最後のタイルが読めれば、書き込みは終わっている
    if (m->small) Q6_bias_mxmem2_A((void *) m->small);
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
// 次の枠。前に頼んだものが済むのを待って空ける
static inline Slot * slot_take(Team * t, int id) {
    const int i = t->turn_of[id];
    t->turn_of[id] = (i + 1) % SLOTS;
    slot_finish(t, &t->slot[id][i]);
    return &t->slot[id][i];
}
// 重みを開くための枠。重みは wgt + 枠の番号 * SLOT_TILES タイルに開く
static inline Slot * slot_next(Team * t, int id, uint8_t ** wgt) {
    Slot * s = slot_take(t, id);
    *wgt += (s - t->slot[id]) * SLOT_TILES * HTP_TILE;
    return s;
}
static inline Slot * mul_ask(Team * t, int id, Mul m) {   // 頼むだけで、待たない。待つのは slot_finish
    Slot * s = slot_take(t, id);
    s->mul = m;
    slot_post(t, s);
    return s;
}
static inline void slots_done(Team * t, int id) {   // 自分が頼んだものを、頼んだ順に片付ける
    for (int i = 0; i < SLOTS; i++) slot_finish(t, &t->slot[id][(t->turn_of[id] + i) % SLOTS]);
}
static inline void meet(Team * t, int id) {   // 自分が頼んだものを片付け、全員がそろうまで待ち、仕事の番号を 0 に戻す
    slots_done(t, id);
    const int turn = __atomic_load_n(&t->turn, __ATOMIC_RELAXED);
    if (__atomic_add_fetch(&t->in, 1, __ATOMIC_ACQ_REL) == t->n) {
        t->in = t->next = 0;
        __atomic_store_n(&t->turn, turn + 1, __ATOMIC_RELEASE);
    } else
        while (__atomic_load_n(&t->turn, __ATOMIC_ACQUIRE) == turn) nap();
}

// ---- 4bit の重みを DMA で VTCM へ運ぶ ----
// 1回に 64タイル (40KB) まで。頼んだ順に受け取る。頼めるのは RAWS 個先までで、前に受け取った分を開き終えてから次を頼む (置き場所を順に使い回すため)
enum { RAW_TILES = 64 * Q4T_BYTES / HTP_TILE };
typedef struct {
    DmaJob *jobs, *tail;
    uint8_t * raw;   // RAWS * RAW_TILES タイル
    int asked, taken;
    const uint8_t * from[RAWS];   // DMA を使わないとき
    int bytes[RAWS];
} Feed;
static inline Feed feed_of(Team * t, int id, uint8_t * raw) { return (Feed) { .jobs = t->dma[id], .raw = raw }; }
static inline void feed_ask(Feed * f, const Team * t, const uint8_t * w, int bytes) {
    const int r = f->asked++ % RAWS;
    uint8_t * to = f->raw + r * RAW_TILES * HTP_TILE;
    if (!t->served || t->plain) {   // L2 に頼んでおき、受け取るときに写す
        Q6_l2fetch_AP((void *) w, (uint64_t) 128 << 32 | 128u << 16 | (unsigned) bytes / 128);
        f->from[r] = w, f->bytes[r] = bytes;
        return;
    }
    dma_push(f->tail, &f->jobs[r], w, to, bytes);
    f->tail = &f->jobs[r];
}
static inline const uint8_t * feed_take(Feed * f, const Team * t) {
    const int r = f->taken++ % RAWS;
    uint8_t * to = f->raw + r * RAW_TILES * HTP_TILE;
    if (t->served && !t->plain) dma_wait(&f->jobs[r]);
    else
        for (int i = 0; i < f->bytes[r]; i += 128) *(HVX_Vector *) (to + i) = LOAD(f->from[r] + i);
    return to;
}
