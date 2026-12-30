"""dump_ref と qwen4 --dump の書き出しを読む。{ u32 名前の長さ, 名前, u32 型 (0: f32、1: i32), i64 大きさ[4], 値 } の繰り返し"""

import struct, numpy as np


def read(path, want=None):
    """{名前: [1回の評価ごとの [行][列]]}。want を渡すと、その名前だけを読む"""
    d = {}
    with open(path, "rb") as f:
        while h := f.read(4):
            n = f.read(struct.unpack("<I", h)[0]).decode()
            ty, *ne = struct.unpack("<I4q", f.read(36))
            c = ne[0] * ne[1] * ne[2] * ne[3]
            if want is None or n in want:
                d.setdefault(n, []).append(np.fromfile(f, "<i4" if ty else "<f4", c).astype("f4").reshape(-1, ne[0]))
            else:
                f.seek(c * 4, 1)
    return d


def logits(path, last=0):
    """出力層の値を対数確率にしたもの [行][語]。last: 末尾の行数"""
    x = np.concatenate(read(path, ["result_output"])["result_output"])[-last:].astype("f8")
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)
