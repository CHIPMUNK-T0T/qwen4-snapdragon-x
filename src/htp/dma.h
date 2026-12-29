// NPU の DMA (スレッドごとに1つ)。DDR から VTCM へ、L2 を通さずに運ぶ。4スレッドで約 53GB/s (l2fetch は約 28)。2026-12-29 に実測
// 公式のマニュアル (V73 PRM) に DMA の章は無い。記述子の形は SDK の udma.h。待つときは、必ず dmpoll を挟む
#pragma once
#include <hexagon_protos.h>
#include <stdint.h>
typedef struct {
    void * next;
    uint32_t size : 24, type : 2, dst_comp : 1, src_comp : 1, dst_bypass : 1, src_bypass : 1, order : 1, done : 1;
    const void * src;
    void * dst;
} __attribute__((aligned(64))) DmaJob;
// tail: 直前に頼んだもの。無ければ 0
// j (依頼書) は、必ず普通のメモリに置く。VTCM に置くと Windows ごと落ちる (停止コード 0xE6。2026-12-29)
static inline void dma_push(DmaJob * tail, DmaJob * j, const void * src, void * dst, int size) {
    *j = (DmaJob) { .size = size, .dst_bypass = 1, .src_bypass = 1, .order = 1, .src = src, .dst = dst };
    Q6_dccleana_A(j);
    asm volatile("syncht" ::: "memory");
    if (tail) Q6_dmlink_AA(tail, j);
    else Q6_dmstart_A(j);
}
static inline void dma_wait(const DmaJob * j) {
    while (!((const volatile DmaJob *) j)->done) Q6_R_dmpoll();
    asm volatile("" ::: "memory");
}
