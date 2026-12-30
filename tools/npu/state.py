"""llama.cpp (223a76a1f) が書き出した Qwen4 の状態を読み、状態どうしの違いを層とトークンごとに調べる
使い方: uv run --no-project --with numpy python -X utf8 tools/npu/state.py <基準> <対象>...   (拡張子 .own は自作エンジンの --state-out の形式)"""

import sys, struct, numpy as np

ATTN = [i for i in range(40) if i % 4 == 3]
GDN = [i for i in range(40) if i % 4 != 3]


def kv(b, o):
    n, cnt = struct.unpack_from("<II", b, o)
    o += 8
    assert n == 1, n
    pos = np.zeros(cnt, int)
    for i in range(cnt):
        p, ns = struct.unpack_from("<iI", b, o)
        pos[i] = p
        o += 8 + 12 + 4 * ns  # 位置, 会話数, (x, y, token), 会話番号
    tr, nl, _, _ = struct.unpack_from("<IIII", b, o)
    o += 16
    k = {}
    order = np.argsort(pos)

    def typ(t):
        return {0: np.float32, 1: np.float16}[t]

    for i in range(nl):
        t, row = struct.unpack_from("<iQ", b, o)
        o += 12
        a = np.frombuffer(b, typ(t), cnt * row // typ(t)().nbytes, o)
        o += cnt * row
        k[ATTN[i]] = a.reshape(cnt, -1)[order].astype(np.float32)
    return o, tr, nl, order, k


def load(p):
    b = open(p, "rb").read()
    r = {}
    if p.endswith(".own"):
        (n,) = struct.unpack_from("<i", b, 0)
        a = np.frombuffer(b, np.float32, offset=4)
        o = 0

        def take(*s):
            nonlocal o
            m = int(np.prod(s))
            x = a[o : o + m].reshape(s)
            o += m
            return x

        for i in range(40):
            if i % 4 == 3:
                r[f"k{i}"] = take(n, 512)
                r[f"v{i}"] = take(n, 512)
                r[f"ip{i}"] = take(n // 4, 128)
            else:
                r[f"conv{i}"] = np.roll(take(3, 8192), -(n % 3), 0)
                r[f"s{i}"] = take(32, 128, 128)
        r["ple"] = np.roll(take(9, 8192), -(n % 9), 0)
        assert o == a.size
        return n, r
    assert struct.unpack_from("<I", b, 0)[0] == 0xAF143CD8
    o, tr, nl, order, k = kv(b, 8)
    n = len(order)
    T = {0: np.float32, 1: np.float16}
    for i in range(nl):
        if tr:
            t, el, w = struct.unpack_from("<iII", b, o)
            o += 12
            a = np.frombuffer(b, T[t], n * w, o).reshape(w, n).T
            o += n * w * el
        else:
            t, row = struct.unpack_from("<iQ", b, o)
            o += 12
            a = np.frombuffer(b, T[t], n * row // T[t]().nbytes, o).reshape(n, -1)
            o += n * row
        r[f"v{ATTN[i]}"] = a[order].astype(np.float32)
        r[f"k{ATTN[i]}"] = k[ATTN[i]]
    (cnt,) = struct.unpack_from("<I", b, o)
    assert cnt == 1
    pos, ns = struct.unpack_from("<iI", b, o + 4)
    o += 12 + 4 * ns
    st, nl = struct.unpack_from("<II", b, o)
    o += 8
    assert st == 0 and pos == n - 1, (st, pos)
    for i in range(nl):
        if i not in GDN:
            continue
        t, row = struct.unpack_from("<iQ", b, o)
        o += 12
        assert t == 0
        r[f"conv{i}"] = np.frombuffer(b, np.float32, row // 4, o).reshape(-1, 3).T
        o += row
        if i == 1:
            (row,) = struct.unpack_from("<Q", b, o)
            o += 8
            r["ple"] = np.frombuffer(b, np.float32, row // 4, o).reshape(-1, 9).T
            o += row
    for i in range(nl):
        if i not in GDN:
            continue
        t, row = struct.unpack_from("<iQ", b, o)
        o += 12
        assert t == 0
        r[f"s{i}"] = np.frombuffer(b, np.float32, row // 4, o).reshape(32, 128, 128)
        o += row
    o, tr, nl, _, k = kv(b, o)
    for i, a in k.items():
        r[f"ik{i}"] = a[:, :128]
        r[f"pool{i}"] = a[:, 128:]
    assert o == len(b), (o, len(b))
    return n, r


if __name__ == "__main__":
    n, a = load(sys.argv[1])
    print("tokens", n)
    for p in sys.argv[2:]:
        m, b = load(p)
        print("==", p)
        assert m == n
        rel = lambda x, y: float(np.linalg.norm(x - y) / (np.linalg.norm(x) + 1e-30))
        for i in range(40):
            if i % 4 == 3:
                k, l = a[f"k{i}"], b[f"k{i}"]
                d = np.linalg.norm(k - l, axis=1) / np.linalg.norm(k, axis=1)
                w = np.flatnonzero(d)
                print(
                    f"layer {i:2d} k {rel(k, l):.2e} v {rel(a[f'v{i}'], b[f'v{i}']):.2e} ik {rel(a[f'ik{i}'], b[f'ik{i}']) if f'ik{i}' in a and f'ik{i}' in b else float('nan'):.2e} | per 512 tokens: "
                    + " ".join(f"{x.mean():.1e}" for x in np.array_split(d, max(1, n // 512)))
                    + (f" | first differing token {w[0]}" if w.size else " | identical")
                )
            else:
                print(
                    f"layer {i:2d} conv {rel(a[f'conv{i}'], b[f'conv{i}']):.2e} s {rel(a[f's{i}'], b[f's{i}']):.2e}"
                    + (f" (transposed {rel(a[f's{i}'], b[f's{i}'].transpose(0, 2, 1)):.2e})" if i < 2 else "")
                    + (f" ple {rel(a['ple'], b['ple']):.2e}" if i == 1 else "")
                )
