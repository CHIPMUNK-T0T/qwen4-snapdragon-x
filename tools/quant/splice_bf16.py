"""mixA の GGUF を土台に、fetch_dense_bf16.py で取得した重みだけを BF16 原本に差し替えた GGUF を作る (llama-quantize の入力用)。
差し替える前に、BF16 を Q8_0 に量子化した結果が元の Q4_K_M 内の Q8_0 と一致するかを全要素で確かめる。
使い方: python -I splice_bf16.py <土台.gguf> <BF16のディレクトリ> <出力.gguf> <元のshard...>"""

import json, os, struct, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

base, dense, out, *orig = sys.argv[1:]
sys.argv = sys.argv[:1]
assert not os.path.exists(out), "already exists: " + out
G = {"__name__": "gh"}
exec(
    compile(
        open(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench", "gguf_head.py"), encoding="utf-8"
        ).read(),
        "gguf_head",
        "exec",
    ),
    G,
)


def _f(p, a, b):
    with open(p, "rb") as f:
        f.seek(a)
        return f.read(b - a + 1)


G["fetch"] = _f
R, val, T = G["R"], G["val"], G["T"]


def load(p):
    r = R(p)
    assert r.take(4) == b"GGUF"
    r.u("I")
    nt, nk = r.u("Q"), r.u("Q")
    kv = {}
    for _ in range(nk):
        k = r.st()
        kv[k] = val(r, r.u("I"))
    kvend = r.p
    ts = []
    for _ in range(nt):
        n = r.st()
        d = tuple(r.u("Q") for _ in range(r.u("I")))
        ty = r.u("I")
        off = r.u("Q")
        ne = 1
        for x in d:
            ne *= x
        ts.append([n, d, ty, off, ne // T[ty][1] * T[ty][2]])
    al = kv.get("general.alignment", 32)
    start = (r.p + al - 1) // al * al
    for t in ts:
        t[3] += start
    return r.b[:kvend], al, ts


idx = json.load(open(os.path.join(dense, "index.json")))
O = {}
for p in orig:
    for n, d, ty, off, sz in load(p)[2]:
        O[n] = (p, T[ty][0], off, sz)
skip = [n for n in idx if n not in O]
assert all(n.startswith("blk.40.") for n in skip), skip  # blk.40 は MTP 層で、本体の GGUF には無い
for n in skip:
    del idx[n]
print("skipped (MTP layer):", skip)


def check(n):  # ggml の quantize_row_q8_0 と同じ式
    x = (np.fromfile(os.path.join(dense, n + ".bin"), "<u2").astype("<u4") << 16).view("<f4").reshape(-1, 32)
    amax = np.abs(x).max(1)
    d = amax / np.float32(127)
    inv = np.where(d > 0, np.float32(1) / np.where(d > 0, d, 1), 0).astype("<f4")
    y = (x * inv[:, None]).astype("<f8")
    q = (np.sign(y) * np.floor(np.abs(y) + 0.5)).astype("i1")
    p, ty, off, sz = O[n]
    assert ty == "Q8_0", (n, ty)
    b = np.fromfile(p, "u1", sz, offset=off).reshape(-1, 34)
    return (
        int((b[:, 2:].view("i1") != q).sum()),
        q.size,
        int((b[:, :2].copy().view("<f2")[:, 0] != d.astype("<f2")).sum()),
        len(d),
    )


with ThreadPoolExecutor(4) as ex:
    res = list(ex.map(check, idx))
bad = [n for n, (a, _, c, _) in zip(idx, res) if a or c]
print(
    f"Q8_0 check: {len(idx)} tensors, values differing {sum(r[0] for r in res)}/{sum(r[1] for r in res)}, scales differing {sum(r[2] for r in res)}/{sum(r[3] for r in res)}, tensors with any difference {len(bad)}",
    flush=True,
)
if sum(r[0] for r in res) > 1e-4 * sum(r[1] for r in res):
    sys.exit("BF16 原本と元モデルの重みが一致しない: " + ", ".join(bad[:5]))
head, al, ts = load(base)
names = {t[0] for t in ts}
assert set(idx) <= names
info = b""
pos = 0
plan = []
for n, d, ty, off, sz in ts:
    if n in idx:
        assert int(np.prod(d)) * 2 == idx[n]["bytes"]
        ty, src, off, sz = 30, os.path.join(dense, n + ".bin"), 0, idx[n]["bytes"]
    else:
        src = base
    e = n.encode()
    info += (
        struct.pack("<Q", len(e))
        + e
        + struct.pack("<I", len(d))
        + struct.pack(f"<{len(d)}Q", *d)
        + struct.pack("<IQ", ty, pos)
    )
    plan.append((src, off, sz))
    pos += (sz + al - 1) // al * al
with open(out + ".part", "wb") as w:
    w.write(head + info)
    w.write(b"\0" * (-w.tell() % al))
    for src, off, sz in plan:
        with open(src, "rb") as f:
            f.seek(off)
            left = sz
            while left:
                b = f.read(min(left, 32 << 20))
                assert b
                w.write(b)
                left -= len(b)
        w.write(b"\0" * (-sz % al))
os.replace(out + ".part", out)
print("wrote", out, os.path.getsize(out), "bytes,", len(idx), "tensors replaced with BF16")
