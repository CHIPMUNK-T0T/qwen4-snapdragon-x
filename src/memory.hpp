// PC の空きメモリ (バイト)
#pragma once
#include <cstdint>

namespace qwen4 {
struct FreeMemory {
    int64_t physical;   // 物理メモリの空き
    int64_t commit;   // 新しく確保できる量
};
FreeMemory free_memory();
// マップしたモデルファイル (*.gguf) のページだけをワーキングセットから外す。必要になればキャッシュから戻る。
// プロセス全体を空けると NPU 用の重みまで外れ、CPU が触り直すたびにページフォルトが起きて Expert の計算が約3倍遅くなる
void drop_file_pages();
}
