// NPU のカーネルの正解のファイル。先頭の整数が種類で、続きの中身は、作る側 (htp_vectors*.cpp) と読む側 (htp_check.h) に書いてある
#pragma once
enum { FILE_MOE, FILE_DELTA, FILE_QSA, FILE_HC, FILE_NGRAM };
