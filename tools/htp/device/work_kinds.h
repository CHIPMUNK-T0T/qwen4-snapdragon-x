// work.h の仕事の種類。CPU 側と NPU 側の両方で使う
#pragma once
// 単位: OPEN は開いたタイルの数、HMX と EXPERT は積和の回数 / 1024、GATHER / GLU / SCATTER は作ったタイルの数、READ は読んだ KB、DELTA_CORE は状態の更新 (トークン x ヘッド)、DELTA は1層分のトークン
enum {
    W_OPEN4,
    W_OPEN4_NEAR,
    W_OPEN8,
    W_HMX_FP16,
    W_HMX_INT8,
    W_GATHER,
    W_GLU,
    W_SCATTER,
    W_READ,
    W_DELTA_CORE,
    W_DELTA,
    W_EXPERT16,
    W_EXPERT32,
    W_EXPERT64,
    W_EXPERT128,
    W_COUNT
};
