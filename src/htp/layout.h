// CPU と NPU で共有するメモリの並び。大きさはモデルで決まっているので、すべて定数にする (どれも 128 の倍数)
#pragma once
#include <stddef.h>
enum {
    LAY_LAYERS = 40,
    LAY_T = 512,   // LAY_T: 一度に計算するトークン数の上限
    LAY_TILE4 = 640,
    LAY_TILE8 = 1088,   // 32行 x 32列の重み (src/pack.hpp の Q4_T と Q8_T)
    // ---- 1層分の重み ----
    LAY_PART = 64 * 16 * LAY_TILE4,
    LAY_EXPERT = 3 * LAY_PART,   // Expert: gate、up、down
    LAY_SHARED = 256 * LAY_EXPERT,
    LAY_SHARED_PART = 64 * 16 * LAY_TILE8,
    LAY_ROUTER = LAY_SHARED + 3 * LAY_SHARED_PART,   // BF16 [256][2048]
    LAY_SHARED_GATE = LAY_ROUTER + 256 * 2048 * 2,   // fp32 [2048]
    LAY_HC = LAY_SHARED_GATE + 2048 * 4,   // attn 側と ffn 側
    LAY_HC_DOWN = 4 * 2048 * 4,
    LAY_HC_INJ = LAY_HC_DOWN + 8 * 256 * LAY_TILE8,
    LAY_HC_UP = LAY_HC_INJ + 256 * 136,
    LAY_HC_SIZE = LAY_HC_UP + 256 * 8 * LAY_TILE8,
    LAY_MIX = LAY_HC + 2 * LAY_HC_SIZE,   // ここから DeltaNet か QSA
    LAY_D_OUT = LAY_MIX + 384 * 64 * LAY_TILE4,   // LAY_MIX は q、k、v、z をまとめた行列
    LAY_D_BA = LAY_D_OUT + 64 * 128 * LAY_TILE4,
    LAY_D_CONV = LAY_D_BA + 64 * 2048 * 2,
    LAY_D_NORM = LAY_D_CONV + 4 * 8192 * 2,
    LAY_D_DT = LAY_D_NORM + 128 * 4,
    LAY_D_A = LAY_D_DT + 32 * 4,
    LAY_D_END = LAY_D_A + 32 * 4,
    LAY_Q_O = LAY_MIX + 256 * 64 * LAY_TILE8,   // LAY_MIX は q と z
    LAY_Q_K = LAY_Q_O + 64 * 128 * LAY_TILE8,
    LAY_Q_V = LAY_Q_K + 16 * 64 * LAY_TILE8,
    LAY_Q_IK = LAY_Q_V + 16 * 64 * LAY_TILE8,
    LAY_Q_IQ = LAY_Q_IK + 128 * 2048 * 2,
    LAY_Q_KN = LAY_Q_IQ + 512 * 2048 * 2,
    LAY_Q_QN = LAY_Q_KN + 256 * 4,
    LAY_Q_IKN = LAY_Q_QN + 256 * 4,
    LAY_Q_IQN = LAY_Q_IKN + 128 * 4,
    LAY_Q_END = LAY_Q_IQN + 128 * 4,
    // ---- N-gram の重み ----
    LAY_N_VALUE = 256 * 64 * LAY_TILE8,
    LAY_N_NK = LAY_N_VALUE + 64 * 64 * LAY_TILE8,
    LAY_N_NQ = LAY_N_NK + 8192 * 4,
    LAY_N_NC = LAY_N_NQ + 8192 * 4,
    LAY_N_CONV = LAY_N_NC + 8192 * 4,
    LAY_N_END = LAY_N_CONV + 4 * 8192 * 2,
    // ---- 会話の状態のうち、長さによらない分。層の番号の順 ----
    LAY_S_HIST = 32 * 128 * 128 * 2,
    LAY_S_SIZE = LAY_S_HIST + 3 * 8192 * 2,   // DeltaNet: 状態と、畳み込みの直前3行 (fp16)
    LAY_S_RING = 64 * 128 * 4,   // QSA: 平均する前の検索キー (fp32)
    LAY_S_PLE = 10 * (3 * LAY_S_SIZE + LAY_S_RING),
    LAY_S_END = LAY_S_PLE + 32 * 8192 * 4,
    LAY_ROW = 272,   // KV の1行 (8bit)
    LAY_SEG = 5120,   // KV は、QSA の層ごと、LAY_SEG トークンごとに別のメモリ。1つが 5.94MB になる。共有メモリは 2MB 単位で取られる
    LAY_CTX = 1 << 18,   // 会話の長さの上限
    LAY_TOP = 512,   // 参照する塊の数の上限
    LAY_SEGS = (LAY_CTX + LAY_SEG - 1) / LAY_SEG,
    LAY_SEG_LAYER = LAY_SEG * (4 * LAY_ROW + 128),   // 1つの大きさ。{ K [2][LAY_SEG][行]、V [2][LAY_SEG][行]、塊の検索キー fp32 [LAY_SEG / 4][128] }
};
enum { TIME_HC, TIME_DELTA, TIME_QSA, TIME_MOE, TIME_NGRAM, TIME_REST, TIMES };   // q4npu_pass が返す時間の内訳
static inline int lay_is_qsa(int il) { return il % 4 == 3; }
static inline int lay_layer_size(int il) { return lay_is_qsa(il) ? LAY_Q_END : LAY_D_END; }
static inline int lay_state(int il) { return il / 4 * (3 * LAY_S_SIZE + LAY_S_RING) + il % 4 * LAY_S_SIZE; }
