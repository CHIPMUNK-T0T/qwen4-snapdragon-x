// 自作の NPU カーネルを、Hexagon のシミュレーターの上で確かめる: htp_sim <htp_vectors が作ったファイル> [work]
#include "htp_check.h"
#include "work.h"
#include <hexagon_standalone.h>
int main(int argc, char ** argv) {
    // VTCM と HMX を使えるようにする (実機では OS がする)。速さは実機でしか測れないので、ここでは測らない
    const uint32_t v = __rdcfg(__vtcm_base) << 16;
    add_translation_extended(1, (void *) v, v, 64, 7, 6, 0, 0, 3);
    asm volatile("r0 = ssr\n r0 = setbit(r0, #26)\n ssr = r0\n isync" ::: "r0");
    FILE * f = argc > 1 ? fopen(argv[1], "rb") : 0;
    if (!f) return printf("FAIL no vectors\n"), 1;
    fseek(f, 0, SEEK_END);
    const size_t n = ftell(f);
    fseek(f, 0, SEEK_SET);
    const size_t room = argc > 2 ? 24 << 20 : n;   // 仕事の中には、重みに見立てる大きなデータが要るものがある
    uint8_t * p = memalign(128, room);
    if (!p || fread(p, 1, n, f) != n) return printf("FAIL cannot read the vectors\n"), 1;
    if (argc > 2) {   // 実機の速さの測定に使う仕事 (tools/htp/device/work.h) が、止まらずに終わるかだけを見る
        for (int w = 0; w < W_COUNT; w++)
            if (w == W_DELTA) continue;   // 1層全体は長くかかる。中身は htp_check で確かめている
            else if (work(w, 1, p, room, (uint8_t *) v) <= 0) return printf("FAIL work %d\n", w), 1;
        return printf("ok   %d kinds of work for the device\n", W_COUNT - 1), 0;
    }
    static char log[4096];
    const int bad = htp_check(p, n, (uint8_t *) v, log, sizeof log);
    printf("%s", log);
    return bad;
}
