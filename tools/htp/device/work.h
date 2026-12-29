// 実機で速さを測る小さな仕事。work(種類, 回数, ...) は、こなした量 (種類ごとの単位) を返す
#pragma once
#include "delta.h"
#include <stdlib.h>
#include "work_kinds.h"

// data: 重みに見立てる n バイト (メモリ全体から順に読む)。HMX を使う種類は、HMX を確保したスレッドで呼ぶ
static int64_t work(int what, int reps, const uint8_t * data, size_t n, uint8_t * vtcm) {
    enum { KD = 64, KF = 16, M4 = KD * KF * Q4T_BYTES };
    uint8_t *unit = vtcm, *a = unit + HTP_TILE, *b = a + KD * HTP_TILE, *c = b + KD * HTP_TILE;
    int64_t done = 0;
    size_t at = 0;
    const int wide = what == W_OPEN8;
    const size_t strip = KD * (wide ? Q8T_BYTES : Q4T_BYTES);
    if (n < 3 * M4) return -1;
    if (what == W_HMX_FP16 || what == W_HMX_INT8 || what >= W_DELTA_CORE) {
        hmx_unit_scale(unit);
        Q6_bias_mxmem2_A(unit);
    }
    const SiluTable silu = silu_table();
    int16_t at_row[128];
    hf w[128];
    for (int i = 0; i < 128; i++) at_row[i] = (int16_t) i, w[i] = 0.125f;
    for (int i = 0; i < reps; i++) switch (what) {
        case W_OPEN4:
        case W_OPEN8:
            fetch(data + at + strip, (int) strip);
            open_strip(data + at, wide, 0, KD, b);
            at = at + 3 * strip <= n ? at + strip : 0;   // 先読みも範囲の中に収める
            done += KD;
            break;
        case W_OPEN4_NEAR:   // 同じ重みをくり返し開く (L2 に載った状態)
            open_strip(data, 0, 0, KD, b);
            done += KD;
            break;
        case W_HMX_FP16:   // 32トークン x 2048 x 32
            hmx_mul(a, b, KD, c);
            done += 32 * 2 * 32;
            break;
        case W_HMX_INT8:   // 64トークン x 2048 x 32。値は使わない
            Q6_mxclracc();
            for (int t = 0; t < KD; t += HTP_DEEP)
                asm volatile("{ activation.ub = mxmem(%0, %2):deep\n weight.b = mxmem(%1, %3) }" ::"r"(a + t * 2048), "r"(b + t * 1024),
                    "r"(HTP_DEEP * 2048 - 1), "r"(HTP_DEEP * 1024 - 1)
                    : "memory");
            Q6_mxmem_AR_after_sat_ub(c, 0);
            done += 64 * 2 * 32;
            break;
        case W_GATHER:
            gather_tiles((const hf *) b, 0, at_row, 32, a, KD);
            done += KD;
            break;
        case W_GLU:
            glu_tiles(a, b, KF, &silu);
            done += KF;
            break;
        case W_SCATTER:
            scatter_tiles(a, at_row, w, 32, (hf *) b, 64);
            done += 2;
            break;
        case W_READ: {
            HVX_Vector s = Q6_V_vzero();
            fetch(data + at + 131072, 131072);
            for (int k = 0; k < 1024; k++) s = Q6_V_vxor_VV(s, LOAD(data + at + k * 128));
            *(volatile HVX_Vector *) c = s;
            at = at + 3 * 131072 <= n ? at + 131072 : 0;
            done += 128;
            break;
        }
        case W_DELTA_CORE: {
            static float one[GD];
            DeltaWork * tmp = (DeltaWork *) (vtcm + GS * HTP_TILE);
            DeltaKeys * keys = (DeltaKeys *) (tmp + 1);
            hf *v = (hf *) (keys + 1), *y = v + 64 * GD;
            delta_block(vtcm, keys, v, v + 32 * GD, one, one, one, 32, y, tmp, &silu);
            done += 32;
            break;
        }
        case W_DELTA: {   // 1層分を1スレッドで。重みは data を先頭から使う
            static DeltaGate gate;
            static float zero[GD];
            const size_t in = (GC + GVAL) / 32 * KD * Q4T_BYTES, out = KD * KO * Q4T_BYTES, ba = 4 * GV * D, conv = 8 * GC;
            if (n < in + out + ba + conv) return -1;
            hf *state = memalign(128, 2 * GV * GD * GD), *hist = memalign(128, 6 * GC), *y = memalign(128, 2 * DELTA_T * D);
            if (!state || !hist || !y) return -1;
            const Delta m = { data, data + in, (const uint16_t *) (data + in + out), (const hf *) (data + in + out + ba), zero, zero, zero };
            const DeltaTable tab = delta_table();
            delta_net(&m, a, DELTA_T, state, hist, 0, GK, 0, KD, y, &gate, a + DELTA_T / 32 * KD * HTP_TILE, &tab);
            free(state), free(hist), free(y);
            done += DELTA_T;
            break;
        }
        default: {   // Expert 1個分を1スレッドで。重みは毎回違う場所から読む
            const int T = 16 << (what - W_EXPERT16), G = groups_of(T);
            const Expert e = { data + at, data + at + M4, data + at + 2 * M4, 2048, 512, 0 };
            uint8_t *y = a + G * KD * HTP_TILE, *tmp = y + T * 4096;
            expert(&e, a, at_row, w, T, (hf *) y, tmp, &silu);
            at = at + 6 * M4 <= n ? at + 3 * M4 : 0;
            done += (int64_t) T * 3 * 1024;
        }
        }
    (void) *(volatile uint8_t *) c;
    return done;
}
