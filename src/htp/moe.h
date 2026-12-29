// NPU の MoE 1層分: 振り分け → 共有 Expert → 使われた Expert → 合算。値は最初から最後まで fp16 で持つ
#pragma once
#include "expert.h"
#include <math.h>
#include <string.h>

// T_MAX: 一度に計算するトークン数の上限
enum { D = 2048, FF = 512, N_EXPERT = 256, N_USED = 8, T_MAX = 512 };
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
// 点数のタイル p (32トークン、N_EXPERT 列) から、トークン t0 からの n 個の Expert と重みを決める。x は t0 の行から
static inline void route(const uint8_t * p, const hf * x, const hf * gate, int t0, int n, Route * r) {
    enum { S = N_EXPERT / 32 };
    const HVX_Vector mag = Q6_Vh_vsplat_R(0x7fff);
    for (int t = 0; t < n; t += 2) {
        int16_t key[2][N_EXPERT] __attribute__((aligned(128)));
        for (int s = 0; s < S; s += 2) {
            const uint8_t * a = p + s * HTP_TILE + t * 64;
            const HVX_VectorPair q = Q6_W_vdeal_VVR(*(const HVX_Vector *) (a + HTP_TILE), *(const HVX_Vector *) a, -2);
            const HVX_Vector lo = Q6_V_lo_W(q), hi = Q6_V_hi_W(q);
            *(HVX_Vector *) &key[0][s * 32] = Q6_V_vxor_VV(lo, Q6_V_vand_VV(Q6_Vh_vasr_VhR(lo, 15), mag));
            *(HVX_Vector *) &key[1][s * 32] = Q6_V_vxor_VV(hi, Q6_V_vand_VV(Q6_Vh_vasr_VhR(hi, 15), mag));
        }
        for (int k = 0; k < 2 && t + k < n; k++) {
            int16_t * id = &r->id[(t0 + t + k) * N_USED];
            top_used(key[k], id);
            float w[N_USED], sum = 0;
            for (int i = 0; i < N_USED; i++) sum += w[i] = expf(key_value(key[k][id[i]]) - key_value(key[k][id[0]]));
            for (int i = 0; i < N_USED; i++) r->w[(t0 + t + k) * N_USED + i] = w[i] / sum;
            // 共有 Expert の強さ
            const hf * row = x + (size_t) (t + k) * D;
            HVX_Vector a = Q6_V_vzero();
            for (int i = 0; i < D; i += 64) {
                const HVX_VectorPair q = Q6_Wqf32_vmpy_VhfVhf(LOAD(row + i), LOAD(gate + i));
                a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q), Q6_V_hi_W(q)));
            }
            float f[32] __attribute__((aligned(128))), dot = 0;
            *(HVX_Vector *) f = Q6_Vsf_equals_Vqf32(a);
            for (int i = 0; i < 32; i++) dot += f[i];
            r->shared[t0 + t + k] = 1.0f / (1.0f + expf(-dot));
        }
    }
}
enum { MAX_PIECES = (T_MAX * (N_USED + 1)) / PIECE_T + 1 + N_EXPERT + 1 };
typedef struct {   // スレッドで共有する、VTCM でない作業場所
    Route r;
    hf gate[D] __attribute__((aligned(128)));
    int16_t at[T_MAX * N_USED], all[T_MAX];
    hf w[T_MAX * N_USED];
    Piece piece[MAX_PIECES];
    Shared shared;
    int pieces, first;   // first: 共有 Expert の後の最初の番号
} MoeWork;
static inline void moe_plan(const Moe * m, int T, int e0, int e1, MoeWork * k) {   // 振り分けの結果から、Expert ごとの仕事を並べる
    int16_t start[N_EXPERT + 1] = { 0 }, next[N_EXPERT];
    for (int t = 0; t < T; t++) k->all[t] = (int16_t) t;
    for (int i = 0; i < T * N_USED; i++) start[k->r.id[i] + 1]++;
    for (int e = 0; e < N_EXPERT; e++) start[e + 1] += start[e];
    memcpy(next, start, sizeof next);
    for (int i = 0; i < T * N_USED; i++) {
        const int j = next[k->r.id[i]]++;
        k->at[j] = (int16_t) (i / N_USED), k->w[j] = k->r.w[i];
    }
    k->pieces = 0;
    for (int a = 0; a < T; a += PIECE_T) k->piece[k->pieces++] = (Piece) { m->shared, a / 32, k->all + a, k->r.shared + a, min_i(PIECE_T, T - a) };
    k->first = k->pieces;
    for (int e = e0; e < e1; e++) {
        const uint8_t * w = m->expert[e];
        const Expert x = { w, w + KD * KF * Q4T_BYTES, w + 2 * KD * KF * Q4T_BYTES, D, FF, 0 };
        for (int a = start[e]; a < start[e + 1]; a += PIECE_T, k->pieces++)   // 入力の置き場所も、2つを交互に使う
            k->piece[k->pieces] = (Piece) { x, k->pieces % 2 * PIECE_T / 32, k->at + a, k->w + a, min_i(PIECE_T, start[e + 1] - a) };
    }
}
enum { GU_TILES = (MID_TILES + KF) * PIECE_T / 32, RAW_TILES = PART_TILES * Q4T_BYTES / HTP_TILE };
static inline int act_groups(int T) { return groups_of(T) > 2 * PIECE_T / 32 ? groups_of(T) : 2 * PIECE_T / 32; }
// VTCM の使い方 (T = 512、4スレッドで 4,088 タイル。全部で 4,096)
static inline int moe_tiles(int T, int threads) {
    return groups_of(T) * 2 * KD + act_groups(T) * ACT_TILES + 2 * GU_TILES + 32 + threads * (SLOTS * SLOT_TILES + RAWS * RAW_TILES);
}
// 自分の仕事 i から先の重みを、RAWS 個まで先に頼んでおく。4bit は DMA で VTCM へ、8bit (共有 Expert だけ) は L2 へ
typedef struct {
    int next;   // 次に頼む仕事
    DmaJob * tail;
} Feed;
static inline int raw_of(int i, int threads) { return i / threads % RAWS; }
static inline void feed(Feed * f, int i, const MoeWork * k, Team * team, DmaJob * jobs, uint8_t * raw) {
    for (; f->next < k->pieces * PARTS && f->next < i + RAWS * team->n; f->next += team->n) {
        const Piece * p = &k->piece[f->next / PARTS];
        const int r = raw_of(f->next, team->n);
        const uint8_t * w = part_weight(p, f->next % PARTS);
        if (p->e.wide) fetch(w, part_bytes(p));
        else if (!team->served) memcpy(raw + r * RAW_TILES * HTP_TILE, w, part_bytes(p));   // シミュレーター
        else {
            dma_push(f->tail, &jobs[r], w, raw + r * RAW_TILES * HTP_TILE, part_bytes(p));
            f->tail = &jobs[r];
        }
    }
}
// 行 at[] (0 なら先頭から) を集めてタイルに並べ、32個ずつの合計を頼む
static inline void gather_input(const hf * x, const int16_t * at, int n, uint8_t * to, const uint8_t * ones, Team * team, int id) {
    uint8_t * unused = to;
    gather_tiles(x, D, at, n, to, KD);
    Slot * s = slot_next(team, id, &unused);
    s->mul = (Mul) { to, ones, to + KD * HTP_TILE, 32, 32, 2, 1, 1 };
    slot_post(team, s);
}
// 1層分。全スレッドが同じ引数で呼ぶ (id だけが違う)。y [T][D] = 共有 Expert + Expert e0 から e1-1 まで
static inline void moe_net(
    const Moe * m, const hf * x, int T, int e0, int e1, hf * y, uint8_t * vtcm, MoeWork * k, const SiluTable * silu, Team * team, int id) {
    enum { S = N_EXPERT / 32 };
    const int G = groups_of(T);
    hf *vx = (hf *) vtcm, *vy = vx + G * 32 * D;
    uint8_t *act = (uint8_t *) (vy + G * 32 * D), *mid = act + act_groups(T) * ACT_TILES * HTP_TILE, *ones = mid + 2 * GU_TILES * HTP_TILE;
    DmaJob * jobs = team->dma[id];
    uint8_t *raw = ones + (32 + id * RAWS * RAW_TILES) * HTP_TILE, *wgt = ones + (32 + team->n * RAWS * RAW_TILES + id * SLOTS * SLOT_TILES) * HTP_TILE;
    Shared * h = &k->shared;
    meet(team, id);
    if (id == 0) {
        *h = (Shared) { act, { mid, mid + GU_TILES * HTP_TILE }, ones, vy, silu, k->piece };
        sum_weights(ones);
        to_hf(m->shared_gate, k->gate, D);
    }
    meet(team, id);
    for (int g; (g = grab(team)) < G;) {   // 入力を VTCM に写す
        const int n = min_i(32, T - g * 32);
        const hf * from = x + g * 32 * D;
        hf * to = vx + g * 32 * D;
        fetch((const uint8_t *) from, D * n), fetch((const uint8_t *) from + D * n, D * n);
        for (int i = 0; i < n * D; i += 64) STORE(to + i) = LOAD(from + i);
        gather_input(to, 0, n, act + g * ACT_TILES * HTP_TILE, ones, team, id);
        for (int i = 0; i < n * D; i += 64) STORE(vy + g * 32 * D + i) = Q6_V_vzero();
    }
    meet(team, id);
    for (int s; (s = grab(team)) < S;) {
        uint8_t * d = wgt;
        Slot * o = slot_next(team, id, &d);
        bf16_to_tiles(m->router + s * 32 * D, D, d, KD);
        o->mul = (Mul) { act, d, mid + s * HTP_TILE, KD, ACT_TILES, G, 1, S };
        slot_post(team, o);
    }
    meet(team, id);
    for (int g; (g = grab(team)) < G;) route(mid + g * S * HTP_TILE, vx + g * 32 * D, k->gate, g * 32, min_i(32, T - g * 32), &k->r);
    meet(team, id);
    if (id == 0) moe_plan(m, T, e0, e1, k);
    meet(team, id);
    // 仕事 p の区間では、p - 1 の down、p の gate と up (と SiLU)、p + 1 の入力集めを同時に進める。触る場所はどれも違う。
    // 重みの仕事は大きさがそろっているので、番号の順に割り当てる (取り合わない)。次に使う重みが分かり、先に頼める
    int i = id;
    Feed f = { id, 0 };
    for (int p = 0; p <= k->pieces; p++) {
        for (const int to = min_i(p * PARTS + PART_IN, k->pieces * PARTS); i < to; i += team->n) {
            const Piece * a = &k->piece[i / PARTS];
            const int r = raw_of(i, team->n);
            feed(&f, i, k, team, jobs, raw);
            if (!a->e.wide && team->served) dma_wait(&jobs[r]);
            part_run(a, i % PARTS, a->e.wide ? part_weight(a, i % PARTS) : raw + r * RAW_TILES * HTP_TILE, h, wgt, team, id);
        }
        if (p + 1 >= k->first && p + 1 < k->pieces) {   // 共有 Expert の入力は、もう並んでいる
            const Piece * b = &k->piece[p + 1];
            for (int g; (g = grab(team)) < groups_of(b->T);)
                gather_input(vx, b->at + g * 32, min_i(32, b->T - g * 32), act + (b->from + g) * ACT_TILES * HTP_TILE, ones, team, id);
        }
        meet(team, id);
    }
    for (int g; (g = grab(team)) < G;)
        for (int i = 0; i < min_i(32, T - g * 32) * D; i += 64) STORE(y + g * 32 * D + i) = LOAD(vy + g * 32 * D + i);
    meet(team, id);
}
