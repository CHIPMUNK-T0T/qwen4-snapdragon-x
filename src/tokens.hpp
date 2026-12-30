// 語彙の大きさと、プログラムが意味を知っている制御トークンの番号。モデルのファイルと合っているかは Tokenizer が確かめる
#pragma once

namespace qwen4 {
constexpr int N_VOCAB = 248320;
constexpr int N_TEXT = 248044;   // ここから先は制御トークン
constexpr int END_OF_TEXT = 248044, IM_END = 248046, IMAGE_PAD = 248056, TOOL_CALL = 248058, TOOL_CALL_END = 248059, THINK_END = 248069;
constexpr bool is_end(int token) { return token == IM_END || token == END_OF_TEXT; }   // 返答の終わり
}
