// NPU 側。自作カーネルを、実機で照合し、速さを測る
#include "HAP_compute_res.h"
#include "HAP_perf.h"
#include "HAP_power.h"
#include "htp_check.h"
#include "q4npu.h"
#include "qurt.h"
#include "work.h"
#define VTCM (8u << 20)
typedef struct {
    unsigned res, vtcm_size;
    uint8_t * vtcm;
    char text[512];
} Ctx;
static void note(Ctx * c, const char * what, int r) {
    const size_t n = strlen(c->text);
    snprintf(c->text + n, sizeof c->text - n, "%s %s\n", r ? "FAIL" : "ok  ", what);
}
static int power(Ctx * c, int on) {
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
    const HAP_dcvs_voltage_corner_t v = on ? HAP_DCVS_VCORNER_TURBO : HAP_DCVS_VCORNER_DISABLE;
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
AEEResult q4npu_open(const char * uri, remote_handle64 * h) {
    Ctx * c = calloc(1, sizeof *c);
    if (!c) return -1;
    power(c, 1);
    compute_res_attr_t a;
    int r = HAP_compute_res_attr_init(&a) || HAP_compute_res_attr_set_vtcm_param_v2(&a, VTCM, VTCM, VTCM) || HAP_compute_res_attr_set_hmx_param(&a, 1);
    if (!r) c->res = HAP_compute_res_acquire(&a, 1000000);
    if (c->res) r = HAP_compute_res_attr_get_vtcm_ptr_v2(&a, (void **) &c->vtcm, &c->vtcm_size);
    note(c, "8 MB of VTCM and HMX", r || !c->vtcm || c->vtcm_size < VTCM);
    *h = (remote_handle64) (uintptr_t) c;
    return 0;
}
AEEResult q4npu_close(remote_handle64 h) {
    Ctx * c = (Ctx *) (uintptr_t) h;
    if (c->res) HAP_compute_res_release(c->res);
    power(c, 0);
    free(c);
    return 0;
}
AEEResult q4npu_info(remote_handle64 h, char * text, int n) {
    snprintf(text, n, "%s", ((Ctx *) (uintptr_t) h)->text);
    return 0;
}

// 呼び出しのスレッドはスタックが小さいので、自分のスレッドで計算する。HMX は1本目だけが使う
typedef struct {
    Ctx * c;
    int kind, id, what, reps, r;   // kind 0: 照合、1: 仕事
    const uint8_t * data;
    size_t n;
    char * text;
    size_t cap;
    int64_t done;
} Job;
static void run(void * p) {
    Job * j = p;
    const int hmx = j->id == 0;
    j->r = -1;
    if (!hmx || !HAP_compute_res_hmx_lock(j->c->res)) {
        if (j->kind == 0) j->r = htp_check(j->data, j->n, j->c->vtcm, j->text, j->cap);
        else {
            const size_t part = j->n / 4 / 128 * 128;   // スレッドごとに違う場所を読む。VTCM も 2MB ずつ分ける (Expert は1本だけで使う)
            const int alone = j->what >= W_EXPERT16;
            j->done = work(j->what, j->reps, j->data + (alone ? 0 : j->id * part), alone ? j->n : part, j->c->vtcm + (size_t) j->id * (2 << 20));
            j->r = j->done <= 0;
        }
        if (hmx) HAP_compute_res_hmx_unlock(j->c->res);
    }
    qurt_thread_exit(0);
}
static int start(Job * j, int n) {
    enum { STACK = 128 << 10 };
    qurt_thread_t t[4];
    void * stack[4] = { 0 };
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
    for (int i = 0; i < made; i++) {
        int s;
        qurt_thread_join(t[i], &s);
        r |= j[i].r;
    }
    for (int i = 0; i < 4; i++) free(stack[i]);
    return made == n ? r : -1;
}
AEEResult q4npu_check(remote_handle64 h, const unsigned char * file, int size, char * text, int n) {
    Job j = { .c = (Ctx *) (uintptr_t) h, .kind = 0, .data = file, .n = size, .text = text, .cap = n };
    if (!j.c->vtcm) return -1;
    text[0] = 0;
    return start(&j, 1);
}
AEEResult q4npu_time(remote_handle64 h, int what, int threads, int reps, const unsigned char * data, int size, int64 * done, uint64 * cycles, uint64 * us) {
    Ctx * c = (Ctx *) (uintptr_t) h;
    if (!c->vtcm || threads < 1 || threads > 4 || what < 0 || what >= W_COUNT) return -1;
    const int hmx = what == W_HMX_FP16 || what == W_HMX_INT8 || what >= W_EXPERT16;
    if (hmx && threads > 1) return -1;
    Job j[4];
    for (int i = 0; i < threads; i++) j[i] = (Job){ .c = c, .kind = 1, .id = i, .what = what, .reps = reps, .data = data, .n = size };
    const uint64 t = HAP_perf_get_time_us(), p = HAP_perf_get_pcycles();
    const int r = start(j, threads);
    *cycles = HAP_perf_get_pcycles() - p, *us = HAP_perf_get_time_us() - t, *done = 0;
    for (int i = 0; i < threads; i++) *done += j[i].done;
    return r;
}
