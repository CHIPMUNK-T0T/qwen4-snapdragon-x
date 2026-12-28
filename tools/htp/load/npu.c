// NPU 側。自作の HVX カーネルを1つだけ持つ
#include <stdlib.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include "q4npu.h"
AEEResult q4npu_open(const char * uri, remote_handle64 * h) {
    void * p = malloc(16);
    if (!p) return -1;
    *h = (remote_handle64) (uintptr_t) p;
    return 0;
}
AEEResult q4npu_close(remote_handle64 h) {
    free((void *) (uintptr_t) h);
    return 0;
}
AEEResult q4npu_dot(remote_handle64 h, const unsigned char * a, int na, const unsigned char * b, int nb, int * sum, int * arch, uint64 * cycles) {
    if (na != nb || na % 128) return -1;
    uint64_t t0 = Q6_P_combine_RR(0, 0);
    asm volatile("%0 = c15:14" : "=r"(t0));
    HVX_Vector s = Q6_V_vzero();
    for (int i = 0; i < na; i += 128) s = Q6_Vw_vrmpyacc_VwVbVb(s, *(const HVX_UVector *) (a + i), *(const HVX_UVector *) (b + i));
    int32_t r[32] __attribute__((aligned(128)));
    *(HVX_Vector *) r = s;
    int32_t t = 0;
    for (int i = 0; i < 32; i++) t += r[i];
    uint64_t t1;
    asm volatile("%0 = c15:14" : "=r"(t1));
    *sum = t;
    *arch = __HEXAGON_ARCH__;
    *cycles = t1 - t0;
    return 0;
}
