"""変換後の GGUF を元と照合する。型が同じテンソルは先頭・中央・末尾の各1MBのバイト列を比べ、型別に「1トークンで読む量」を集計する。
使い方: python -I verify_mix.py <元のshard...> -- <変換後>"""
import collections, os, re, sys
sys.argv, args = sys.argv[:1], sys.argv[1:]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench", "gguf_head.py"), encoding="utf-8").read()
G = {"__name__": "gh"}; exec(compile(src, "gguf_head", "exec"), G)
def _fetch(p, a, b):
    with open(p, "rb") as f: f.seek(a); return f.read(b - a + 1)
G["fetch"] = _fetch; R, val, T = G["R"], G["val"], G["T"]
def load(p):
    r = R(p); assert r.take(4) == b"GGUF"; r.u("I"); nt, nk = r.u("Q"), r.u("Q"); kv = {}
    for _ in range(nk): k = r.st(); kv[k] = val(r, r.u("I"))
    ts = []
    for _ in range(nt):
        n = r.st(); d = tuple(r.u("Q") for _ in range(r.u("I"))); ty = r.u("I"); off = r.u("Q")
        ne = 1
        for x in d: ne *= x
        nm, bs, by = T[ty]; ts.append((n, d, nm, off, ne // bs * by))
    al = kv.get("general.alignment", 32); base = (r.p + al - 1) // al * al
    return {n: (p, d, ty, base + off, sz) for n, d, ty, off, sz in ts}
i = args.index("--"); A = {}
for p in args[:i]: A.update(load(p))
B = load(args[i + 1])
assert A.keys() == B.keys(), "tensor set differs"
shp = collections.Counter(); same = bad = 0; ch = collections.Counter(); chb = collections.defaultdict(lambda: [0, 0])
fh = {}
def rd(t, o, n):
    f = fh.setdefault(t[0], open(t[0], "rb") if t[0] not in fh else None) or fh[t[0]]; f.seek(t[3] + o); return f.read(n)
for n, a in A.items():
    b = B[n]
    if a[1] != b[1]:
        assert a[4] == b[4] or a[2] != b[2], n
        shp[(re.sub(r"\.\d+\.", ".N.", n), a[1], b[1])] += 1
    if a[2] == b[2]:
        m = min(1 << 20, a[4]); ok = all(rd(a, o, m) == rd(b, o, m) for o in {0, (a[4] - m) // 2, a[4] - m}); same += ok; bad += not ok
        if not ok: print("BYTES DIFFER", n)
    else:
        k = (re.sub(r"\.\d+\.", ".N.", n), a[2], b[2]); ch[k] += 1; chb[k][0] += a[4]; chb[k][1] += b[4]
for k, c in shp.items(): print("  SHAPE", *k, "x", c)
for k, c in ch.items(): print(f"  {k[0]:36s} {k[1]:5s} -> {k[2]:5s} x{c:<3d} {chb[k][0]/1e6:7.1f} -> {chb[k][1]/1e6:6.1f} MB")
def per_tok(X):
    e = sum(t[4] for n, t in X.items() if "_exps" in n) * 8 / 256
    return (e + sum(t[4] for n, t in X.items() if "_exps" not in n and "token_embd" not in n)) / 1e9
print(f"unchanged tensors verified {same}, mismatched {bad}; weights read per token {per_tok(A):.2f} -> {per_tok(B):.2f} GB")
