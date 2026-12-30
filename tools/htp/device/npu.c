// NPU 側のプログラム。エンジンが使う全体の計算 (後半) と、実機での照合と速さの測定
#include "HAP_compute_res.h"
#include "HAP_mem.h"
#include "HAP_perf.h"
#include "HAP_power.h"
#include "htp_check.h"
#include "pass.h"
#include "q4npu.h"
#include "qurt.h"
#include "work.h"
#define VTCM (8u << 20)
// 呼び出しの引数の意味は q4npu.idl
typedef struct {
    unsigned res, vtcm_size;
    uint8_t * vtcm;
    char text[512];
} Ctx;
static void note(Ctx * c, const char * what, int r) {
    const size_t n = strlen(c->text);
    snprintf(c->text + n, sizeof c->text - n, "%s %s\n", r ? "FAIL" : "ok  ", what);
}
static int power(Ctx * c, int on, HAP_dcvs_voltage_corner_t v) {
    HAP_power_request_t q;
    memset(&q, 0, sizeof q);
    q.type = HAP_power_set_apptype;
    q.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    int r = HAP_power_set(c, &q);
    note(c, "client class", r);
    memset(&q, 0, sizeof q);
    q.type = HAP_power_set_DCVS_v3;
    q.dcvs_v3.set_dcvs_enable = q.dcvs_v3.set_core_params = q.dcvs_v3.set_bus_params = q.dcvs_v3.set_latency = 1;
    q.dcvs_v3.dcvs_enable = !on;
    q.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
    q.dcvs_v3.latency = on ? 100 : 65535;
    q.dcvs_v3.core_params.min_corner = q.dcvs_v3.core_params.max_corner = q.dcvs_v3.core_params.target_corner = v;
    q.dcvs_v3.bus_params.min_corner = q.dcvs_v3.bus_params.max_corner = q.dcvs_v3.bus_params.target_corner = v;
    r |= HAP_power_set(c, &q);
    note(c, "clocks", r);
    memset(&q, 0, sizeof q);
    q.type = HAP_power_set_HVX;
    q.hvx.power_up = on;
    r |= HAP_power_set(c, &q);
    memset(&q, 0, sizeof q);
    q.type = HAP_power_set_HMX;
    q.hmx.power_up = on;
    r |= HAP_power_set(c, &q);
    note(c, "HVX and HMX power", r);
    return r;
}
// 使う間だけ、クロックを上げて VTCM と HMX を確保する (上げたままだと、待っている間も電力を使い、ほかのアプリも NPU を使えない)
static int wake(Ctx * c) {
    c->text[0] = 0;
    int r = power(c, 1, HAP_DCVS_VCORNER_TURBO);
    compute_res_attr_t a;
    r |= HAP_compute_res_attr_init(&a) || HAP_compute_res_attr_set_vtcm_param_v2(&a, VTCM, VTCM, VTCM) || HAP_compute_res_attr_set_hmx_param(&a, 1);
    if (!r) c->res = HAP_compute_res_acquire(&a, 1000000);
    if (c->res) r = HAP_compute_res_attr_get_vtcm_ptr_v2(&a, (void **) &c->vtcm, &c->vtcm_size);
    r = r || !c->res || !c->vtcm || c->vtcm_size < VTCM;
    note(c, "8 MB of VTCM and HMX", r);
    return r;
}
static void rest(Ctx * c) {
    if (c->res) HAP_compute_res_release(c->res);
    c->res = 0, c->vtcm = 0;
    power(c, 0, HAP_DCVS_VCORNER_DISABLE);
}
AEEResult q4npu_open(const char * uri, remote_handle64 * h) {
    Ctx * c = calloc(1, sizeof *c);
    if (!c) return -1;
    wake(c);
    *h = (remote_handle64) (uintptr_t) c;
    return 0;
}
static void all_free(void);
AEEResult q4npu_close(remote_handle64 h) {
    Ctx * c = (Ctx *) (uintptr_t) h;
    all_free();
    rest(c);
    free(c);
    return 0;
}
AEEResult q4npu_info(remote_handle64 h, char * text, int n) {
    snprintf(text, n, "%s", ((Ctx *) (uintptr_t) h)->text);
    return 0;
}

// 呼び出しのスレッドはスタックが小さいので、自分のスレッドで計算する
enum { JOB_CHECK, JOB_WORK, JOB_TEAM };   // 照合、速さを測る小さな仕事、1層分か全体の計算
typedef struct {
    Ctx * c;
    int kind, id, what, reps, r;
    const uint8_t * data;
    size_t n;
    char * text;
    size_t cap;
    int64_t done;
    // JOB_TEAM: 1層分 (layer) か全体 (pass) のどちらか
    struct Layer * layer;
    Pass * pass;
    Team * team;
} Job;
enum { COPIES = 6 };
typedef struct Layer {   // 1層分の計算。moe、delta、qsa、hc のどれか
    const MoeFile * moe;
    const DeltaFile * delta;
    const QsaFile * qsa;
    const HcFile * hc;
    QsaState kv;
    hf * prev;   // hc の、先に足す値
    int T;
    hf *x, *y;
    hf *state[COPIES], *hist[COPIES];   // DeltaNet の状態と、hc の残差と強さ。毎回同じ所から始める。写した直後は L2 に載っているので、別の写しを順に使う
    uint64_t cycles, us;   // 状態を写す時間は含まない
    Team team;
} Layer;
static MoeWork moe_work;
static DeltaGate delta_gate;
static QsaWork qsa;
static void fresh(Layer * l, int i) {
    if (l->delta) memcpy(l->state[i], l->delta->state, 2 * GV * GD * GD), memcpy(l->hist[i], l->delta->hist, 2 * 3 * GC);
    else {
        to_hf(l->hc->res, l->state[i], HS * D * l->T);
        for (int k = 0; k < HS * l->T; k++) l->hist[i][k] = (hf) l->hc->add[k];
    }
}
static void layer(Layer * l, int reps, uint8_t * vtcm, int id) {
    const Curves tab = curves();
    const MoeFile * f = l->moe;
    const DeltaFile * d = l->delta;
    const QsaFile * k = l->qsa;
    const HcFile * h = l->hc;
    for (int i = 0; i < reps; i++) {
        const int c = i % COPIES;
        if ((d || h) && id == 0 && i) fresh(l, (i + COPIES - 1) % COPIES);
        if (k && id == 0) memcpy(l->kv.ring, k->ring, QRING * 4 * QID);   // KV と検索キーは、毎回同じ所に同じ値を書くので戻さない
        meet(&l->team, id);
        const uint64_t t = HAP_perf_get_time_us(), q = HAP_perf_get_pcycles();
        if (f) moe_net(&f->m, l->x, f->T, f->e0, f->e1, l->y, vtcm, &moe_work, &tab.gate, &l->team, id);
        else if (k) qsa_net(&k->m, l->x, k->rot, k->P, k->T, &l->kv, k->h0, k->h1, k->s0, k->s1, l->y, &qsa, vtcm, &tab, &l->team, id);
        else if (h) hc_net(&h->m, l->state[c], h->T, l->prev, l->hist[c], h->c0, h->c1, l->y, vtcm, &tab, &l->team, id);
        else delta_net(&d->m, l->x, d->T, l->state[c], l->hist[c], d->h0, d->h1, d->s0, d->s1, l->y, &delta_gate, vtcm, &tab, &l->team, id);
        if (id == 0) l->us += HAP_perf_get_time_us() - t, l->cycles += HAP_perf_get_pcycles() - q;
    }
}
// HVX を使う n 本と、最後の HMX 専用の1本 (team.h)
static int run_team(Job * j) {
    Team * team = j->team;
    if (j->id == team->n) {
        const int r = HAP_compute_res_hmx_lock(j->c->res);
        if (!r) Q6_bias_mxmem2_A(j->c->vtcm);
        __atomic_store_n(&team->served, r ? -1 : 1, __ATOMIC_RELEASE);
        if (r) return r;
        hmx_serve(team);
        HAP_compute_res_hmx_unlock(j->c->res);
        return 0;
    }
    int served;
    while (!(served = __atomic_load_n(&team->served, __ATOMIC_ACQUIRE))) nap();
    if (served > 0) {
        if (j->pass) pass_run(j->pass, j->c->vtcm + HTP_TILE, team, j->id);
        else layer(j->layer, j->reps, j->c->vtcm + HTP_TILE, j->id);
        meet(team, j->id);
    }
    __atomic_store_n(&team->quit, 1, __ATOMIC_RELEASE);
    return served > 0 ? 0 : -1;
}
static int run_alone(Job * j) {   // HMX は1本目だけが使う
    if (j->id == 0 && HAP_compute_res_hmx_lock(j->c->res)) return -1;
    int r;
    if (j->kind == JOB_CHECK) r = htp_check(j->data, j->n, j->c->vtcm, j->text, j->cap);
    else {
        const size_t part = j->n / 4 / 128 * 128;   // スレッドごとに違う場所を読む。VTCM も 2MB ずつ分ける (DeltaNet は1本だけで使う)
        j->done = work(j->what, j->reps, j->data + j->id * part, part, j->c->vtcm + (size_t) j->id * (2 << 20));
        r = j->done <= 0;
    }
    if (j->id == 0) HAP_compute_res_hmx_unlock(j->c->res);
    return r;
}
static void run(void * p) {
    Job * j = p;
    j->r = j->kind == JOB_TEAM ? run_team(j) : run_alone(j);
    qurt_thread_exit(0);
}
static int start(Job * j, int n) {
    enum { STACK = 128 << 10 };
    qurt_thread_t t[TEAM_MAX + 1];
    void * stack[TEAM_MAX + 1] = { 0 };
    int made = 0, r = 0;
    for (; made < n; made++) {
        qurt_thread_attr_t a;
        qurt_thread_attr_init(&a);
        if (!(stack[made] = memalign(128, STACK))) break;
        qurt_thread_attr_set_stack_addr(&a, stack[made]);
        qurt_thread_attr_set_stack_size(&a, STACK);
        qurt_thread_attr_set_name(&a, "q4npu");
        qurt_thread_attr_set_priority(&a, 100);
        if (qurt_thread_create(&t[made], &a, run, &j[made])) break;
    }
    if (made < n && j[0].team) __atomic_store_n(&j[0].team->served, -1, __ATOMIC_RELEASE);   // HMX の1本がいないので、待っている分を帰す
    for (int i = 0; i < made; i++) {
        int s;
        qurt_thread_join(t[i], &s);
        r |= j[i].r;
    }
    for (int i = 0; i <= TEAM_MAX; i++) free(stack[i]);
    return made == n ? r : -1;
}
AEEResult q4npu_check(remote_handle64 h, int fd, int size, char * text, int n) {
    Job j = { .c = (Ctx *) (uintptr_t) h, .kind = JOB_CHECK, .n = size, .text = text, .cap = n };
    uint64 pa;
    text[0] = 0;
    if (!j.c->vtcm || HAP_mmap_get(fd, (void **) &j.data, &pa)) return -1;
    const int r = start(&j, 1), at = strlen(text);
    snprintf(text + at, n - at, "end\n");
    HAP_mmap_put(fd);
    return r;
}
AEEResult q4npu_time(remote_handle64 h, int what, int threads, int reps, const unsigned char * data, int size, int64 * done, uint64 * cycles, uint64 * us) {
    Ctx * c = (Ctx *) (uintptr_t) h;
    if (!c->vtcm || threads < 1 || threads > 4 || what < 0 || what >= W_COUNT) return -1;
    const int hmx = what == W_HMX_FP16 || what == W_HMX_INT8 || what >= W_DELTA_CORE;
    if (hmx && threads > 1) return -1;
    Job j[4];
    for (int i = 0; i < threads; i++) j[i] = (Job){ .c = c, .kind = JOB_WORK, .id = i, .what = what, .reps = reps, .data = data, .n = size };
    const uint64 t = HAP_perf_get_time_us(), p = HAP_perf_get_pcycles();
    const int r = start(j, threads);
    *cycles = HAP_perf_get_pcycles() - p, *us = HAP_perf_get_time_us() - t, *done = 0;
    for (int i = 0; i < threads; i++) *done += j[i].done;
    return r;
}
// ---- 1層分 ----
static MoeFile moe;
static DeltaFile delta;
static QsaFile attn;
static HcFile hc;
static void layer_read(Layer * l, Check * k, int kind) {
    if (kind == FILE_MOE) moe_file(k, &moe), l->moe = &moe, l->T = moe.T;
    else if (kind == FILE_DELTA) delta_file(k, &delta), l->delta = &delta, l->T = delta.T;
    else if (kind == FILE_QSA) qsa_file(k, &attn), l->qsa = &attn, l->T = attn.T;
    else if (kind == FILE_HC) hc_file(k, &hc), l->hc = &hc, l->T = hc.T;
    else result(k, 0, "unexpected kind of file");
}
// 出力の後ろに付ける 16bit の値の数: 進めた後の状態、書いた KV、残差と強さ、選んだ Expert
static int layer_more(const Layer * l) { return l->delta ? GV * GD * GD : l->qsa ? 2 * QKV * l->T * QROW / 2 : l->hc ? HS * (D + 1) * l->T : N_USED * l->T; }
static int layer_tiles(const Layer * l, int threads) {
    return l->delta ? delta_tiles(l->T, threads) : l->qsa ? QSA_TILES : l->hc ? hc_tiles(l->T, threads) : moe_tiles(l->T, threads);
}
static int layer_alloc(Layer * l, void ** room) {   // *room: QSA の作業場所
    const int T = l->T;
    if (!(l->x = memalign(128, 2 * D * T))) return 0;
    if (l->qsa) {
        const int N = attn.P + T;
        l->kv = qsa_state(&attn), *room = memalign(128, qsa_room(N));
        if (!l->kv.seg || !*room) return 0;
        qsa_work(&qsa, *room, N);
    }
    if (l->hc) {
        if (!(l->prev = memalign(128, 2 * D * T))) return 0;
        to_hf(hc.y, l->prev, D * T);
    } else to_hf(l->delta ? delta.x : l->qsa ? attn.x : moe.x, l->x, D * T);
    for (int i = 0; (l->delta || l->hc) && i < COPIES; i++) {
        l->state[i] = memalign(128, l->delta ? 2 * GV * GD * GD : 2 * HS * D * T), l->hist[i] = memalign(128, 2 * 3 * GC);
        if (!l->state[i] || !l->hist[i]) return 0;
        fresh(l, i);
    }
    return 1;
}
static void layer_free(Layer * l, void * room) {
    for (int i = 0; i < COPIES; i++) free(l->state[i]), free(l->hist[i]);
    if (l->qsa) qsa_free(&l->kv);
    free(room), free(l->x), free(l->prev);
}
// 計算した後の値を出力の後ろに付け、正解と比べる。last: 最後に使った写し
static void layer_result(const Layer * l, Check * k, int last) {
    const int T = l->T;
    hf * end = l->y + D * T;
    const hf *state = l->state[last], *hist = l->hist[last];
    if (l->delta) {
        memcpy(end, state, 2 * GV * GD * GD);
        delta_result(k, &delta, &delta_gate, l->y, state);
    } else if (l->qsa) {
        for (int i = 0; i < 2 * QKV; i++)
            for (int t = 0; t < T; t++) memcpy((uint8_t *) end + (i * T + t) * QROW, kv_at(&l->kv, i / QKV, i % QKV, attn.P + t), QROW);
        qsa_result(k, &attn, &qsa, l->y, &l->kv);
    } else if (l->hc) {
        memcpy(end, state, 2 * HS * D * T), memcpy(end + HS * D * T, hist, 2 * HS * T);
        hc_result(k, &hc, state, l->y, hist);
    } else {
        memcpy(end, moe_work.r.id, 2 * N_USED * T);
        route_result(k, &moe, &moe_work.r);
    }
}
AEEResult q4npu_layer(
    remote_handle64 h, int fd, int at, int size, int threads, int reps, unsigned char * y, int yn, char * text, int n, uint64 * cycles, uint64 * us) {
    static Layer l;
    Ctx * c = (Ctx *) (uintptr_t) h;
    void *base = 0, *room = 0;
    uint64 pa;
    text[0] = 0;
    *cycles = *us = 0;
    if (!c->vtcm || threads < 1 || threads > TEAM_MAX || reps < 1) return -1;
    int r = HAP_mmap_get(fd, &base, &pa);
    if (r) return snprintf(text, n, "FAIL not shared: 0x%x\n", r), r;
    const uint8_t * p = (const uint8_t *) base + at;
    Check k = { p + 4, p + size, text, n, 0, 0 };
    memset(&l, 0, sizeof l);
    layer_read(&l, &k, *(const int32_t *) p);
    r = -1;
    if (!k.bad && yn == 2 * (D * l.T + layer_more(&l)) && layer_tiles(&l, threads) + 1 <= (int) (VTCM / HTP_TILE) && layer_alloc(&l, &room)) {
        Job j[TEAM_MAX + 1];
        l.team.n = threads, l.y = (hf *) y;
        hmx_unit_scale(c->vtcm);
        for (int i = 0; i <= threads; i++) j[i] = (Job){ .c = c, .kind = JOB_TEAM, .id = i, .reps = reps, .layer = &l, .team = &l.team };
        r = start(j, threads + 1);
        *cycles = l.cycles, *us = l.us;
        if (!r) layer_result(&l, &k, (reps - 1) % COPIES), r = k.bad;
    }
    layer_free(&l, room);
    HAP_mmap_put(fd);
    return r;
}

// ---- 全体 (エンジンが使う) ----
static struct {
    int fd[LAY_LAYERS], seg_fd[LAY_LAYERS / 4][LAY_SEGS], state_fd, segs, ready, on;
    void *w[2], *state, *ngram;   // w: 張ってある層 (番号の偶奇で分ける)
    size_t w_size[2];
    void * room;
    hf * res;   // 残差を返さないときの置き場所
    Pass p;
} all;
static void * attach(int fd, size_t at, size_t size, int prot) {
    if (fd < 0) return 0;
    void * p = HAP_mmap2(0, size, prot, 0, fd, at);
    return p == (void *) -1 ? 0 : p;
}
static void detach(void ** p, size_t size) {
    if (*p) HAP_munmap2(*p, size);
    *p = 0;
}
static void flush(const void * p, size_t n) { qurt_mem_cache_clean((qurt_addr_t) p, n, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE); }
static void close_segs(void) {
    for (int i = 0; i < LAY_SEGS; i++) detach((void **) &all.p.seg[i], LAY_SEG_LAYER);
}
static const uint8_t * open_layer(int il) {
    const int k = il & 1;
    detach(&all.w[k], all.w_size[k]);   // 重みを先に張る。空いた跡に KV を張ると、重みが入る連続した番地が無くなりうる
    all.w[k] = attach(all.fd[il], 0, all.w_size[k] = lay_layer_size(il), HAP_PROT_READ);
    if (all.w[k] && lay_is_qsa(il)) {
        const int n = (all.p.P + all.p.T + LAY_SEG - 1) / LAY_SEG;
        close_segs();
        if (n > all.segs) return 0;
        for (int i = 0; i < n; i++)
            if (!(all.p.seg[i] = attach(all.seg_fd[il / 4][i], 0, LAY_SEG_LAYER, HAP_PROT_READ | HAP_PROT_WRITE))) return 0;
    }
    return all.w[k];
}
static void all_free(void) {
    for (int k = 0; k < 2; k++) detach(&all.w[k], all.w_size[k]);
    close_segs(), detach(&all.state, LAY_S_END), detach(&all.ngram, LAY_N_END);
    free(all.p.x), free(all.p.y), free(all.p.past), free(all.room), free(all.res);
    memset(&all, 0, sizeof all);
}
AEEResult q4npu_start(remote_handle64 h, const int * fds, int n) {
    if (n != LAY_LAYERS + 2) return -1;
    all_free();
    memcpy(all.fd, fds, sizeof all.fd), all.state_fd = fds[LAY_LAYERS + 1];
    Pass * p = &all.p;
    p->open = open_layer, p->flush = flush, p->moe = &moe_work, p->gate = &delta_gate, p->qsa = &qsa;
    p->x = memalign(128, 2 * D * LAY_T), p->y = memalign(128, 2 * D * LAY_T), all.res = memalign(128, 2 * HS * D * LAY_T);
    p->past = memalign(128, (size_t) 2 * (NBACK + PASS_STEP) * HS * D), all.room = memalign(128, qsa_room(LAY_CTX));
    p->ngram = all.ngram = attach(fds[LAY_LAYERS], 0, LAY_N_END, HAP_PROT_READ);
    if (!p->x || !p->y || !all.res || !p->past || !all.room || !p->ngram) return all_free(), -2;
    all.ready = 1;
    rest((Ctx *) (uintptr_t) h);
    return 0;
}
AEEResult q4npu_begin(remote_handle64 h, const int * fds, int size) {
    enum { KINDS = LAY_LAYERS / 4 };
    const int n = size / KINDS;
    Ctx * c = (Ctx *) (uintptr_t) h;
    if (!all.ready || all.on || n < 1 || n > LAY_SEGS || size != n * KINDS) return -1;
    if (wake(c)) return rest(c), -2;
    for (int k = 0; k < KINDS; k++) memcpy(all.seg_fd[k], fds + k * n, n * sizeof *fds);
    all.segs = n;
    all.p.state = all.state = attach(all.state_fd, 0, LAY_S_END, HAP_PROT_READ | HAP_PROT_WRITE);
    if (!all.state) return rest(c), -3;
    all.on = 1;
    return 0;
}
AEEResult q4npu_end(remote_handle64 h) {
    if (!all.on) return 0;
    close_segs();
    flush(all.state, LAY_S_END), detach(&all.state, LAY_S_END);
    rest((Ctx *) (uintptr_t) h);
    all.on = 0;
    return 0;
}
AEEResult q4npu_pass(remote_handle64 h, int P, int T, const unsigned char * emb, int en, const unsigned char * words, int wn, const unsigned char * rot, int rn,
    unsigned char * res, int sn, uint64 * us, int un) {
    enum { THREADS = 4 };
    static Team team;
    Ctx * c = (Ctx *) (uintptr_t) h;
    Pass * p = &all.p;
    if (!all.on || T < 1 || T > LAY_T || P < 0 || P + T > all.segs * LAY_SEG) return -1;
    if (en != 2 * D * T || wn != en || rn != (3 + T) * 64 * 4 || (sn && sn != en * HS) || un != TIMES + 1
        || ((uintptr_t) emb | (uintptr_t) words | (uintptr_t) rot | (uintptr_t) res) % 128)
        return -3;
    if (moe_tiles(T, THREADS) > VTCM / HTP_TILE - 1 || ngram_tiles(PASS_STEP, THREADS) > VTCM / HTP_TILE - 1) return -4;
    memset(&team, 0, sizeof team);
    team.n = THREADS;
    p->P = P, p->T = T, p->failed = 0;
    p->emb = (const hf *) emb, p->words = (const hf *) words, p->rot = (const float *) rot, p->res = sn ? (hf *) res : all.res;
    memset(p->us, 0, sizeof p->us);
    qsa_work(&qsa, all.room, P + T);
    hmx_unit_scale(c->vtcm);
    Job j[TEAM_MAX + 1];
    for (int i = 0; i <= THREADS; i++) j[i] = (Job){ .c = c, .kind = JOB_TEAM, .id = i, .pass = p, .team = &team };
    const int r = start(j, THREADS + 1);
    memcpy(us, p->us, sizeof p->us);
    us[TIMES] = r || p->failed ? 0 : P + T;   // 失敗の番号は、CPU に届くまでに 0 になることがある
    return r || p->failed ? 1 : 0;
}
