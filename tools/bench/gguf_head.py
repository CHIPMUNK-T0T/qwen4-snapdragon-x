"""公開GGUFのヘッダーだけをRange取得し、テンソル型・サイズを集計する (本体はDLしない)"""

import re, struct, sys, urllib.request, collections


def fetch(url, a, b):
    r = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "gguf-header-reader"})
    return urllib.request.urlopen(r, timeout=120).read()


class R:
    def __init__(s, url):
        s.url, s.b, s.p = url, b"", 0

    def need(s, n):
        while s.p + n > len(s.b):
            b = fetch(s.url, len(s.b), len(s.b) + (8 << 20) - 1)
            if not b:
                raise EOFError(f"{s.url}: the GGUF header ends at byte {len(s.b)}, {s.p + n} needed")
            s.b += b

    def take(s, n):
        s.need(n)
        v = s.b[s.p : s.p + n]
        s.p += n
        return v

    def u(s, f):
        return struct.unpack("<" + f, s.take(struct.calcsize("<" + f)))[0]

    def st(s):
        return s.take(s.u("Q")).decode("utf-8", "replace")


F = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def val(r, t):
    if t == 8:
        return r.st()
    if t == 9:
        et, n = r.u("I"), r.u("Q")
        if et in F:
            f = F[et]
            raw = r.take(struct.calcsize("<" + f) * n)
            return list(struct.unpack(f"<{n}{f}", raw)) if n <= 64 else f"<array {n}>"
        v = [val(r, et) for _ in range(n)]
        return v if n <= 8 else f"<array {n}>"
    return r.u(F[t])


T = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    20: ("IQ4_NL", 32, 18),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    30: ("BF16", 1, 2),
}


def head(url):
    r = R(url)
    assert r.take(4) == b"GGUF"
    r.u("I")
    nt, nk = r.u("Q"), r.u("Q")
    kv = {}
    for _ in range(nk):
        k = r.st()
        kv[k] = val(r, r.u("I"))
    ts = []
    for _ in range(nt):
        n = r.st()
        d = [r.u("Q") for _ in range(r.u("I"))]
        ty = r.u("I")
        r.u("Q")
        ne = 1
        for x in d:
            ne *= x
        nm, bs, by = T.get(ty, (f"type{ty}", 1, 0))
        ts.append((n, d, nm, ne, ne // bs * by))
    return kv, ts


for spec in sys.argv[1:]:
    repo, f = spec.split("::")
    kv, ts = head(f"https://huggingface.co/{repo}/resolve/main/{f}")
    print("=" * 100)
    print(repo, f, "tensors:", len(ts))
    for k, v in kv.items():
        if not k.startswith("tokenizer") and not k.startswith("general"):
            print("  ", k, "=", str(v)[:300])
    g = collections.OrderedDict()
    for n, d, ty, ne, by in ts:
        key = (re.sub(r"\.\d+\.", ".N.", n), tuple(d), ty)
        c = g.setdefault(key, [0, 0, 0])
        c[0] += 1
        c[1] += ne
        c[2] += by
    for (n, d, ty), (c, ne, by) in g.items():
        print(f"  {n:52s} {str(d):30s} {ty:7s} x{c:<4d} {ne / 1e6:10.2f}M {by / 1e6:10.1f}MB")
    print("  TOTAL %.3f B params, %.3f GB" % (sum(t[3] for t in ts) / 1e9, sum(t[4] for t in ts) / 1e9))
