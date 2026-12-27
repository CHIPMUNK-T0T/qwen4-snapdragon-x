"""配分A系のモデルについて、Q4_K にした重みの BF16 原本に対する相対誤差 (RMS) を比べる。使い方: dense_error.py <gguf>..."""
import os, sys, collections, re, numpy as np
here = os.path.dirname(os.path.abspath(__file__)); files = sys.argv[1:]
g = {"__name__": "x"}; exec(open(os.path.join(here, "verify_mix.py"), encoding="utf-8").read().split("i = args.index")[0].replace("os.path.abspath(__file__)", repr(os.path.join(here, "verify_mix.py"))), g)
dense = os.path.join(here, "..", "..", "models", "qwen4-bf16-dense")
def q4k(b):   # ggml: scales[12], mins/scales 6bit, d, dmin / 256要素
    b = b.reshape(-1, 144); f = lambda o: b[:, o:o + 2].copy().view("<f2").astype("f4")
    d, dm, s, q = f(0), f(2), b[:, 4:16], b[:, 16:]
    sc = np.concatenate([s[:, 0:4] & 63, (s[:, 8:12] & 15) | ((s[:, 0:4] >> 6) << 4)], 1).astype("f4") * d
    mn = np.concatenate([s[:, 4:8] & 63, (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)], 1).astype("f4") * dm
    q = q.reshape(-1, 4, 32); v = np.stack([q & 15, q >> 4], 2).reshape(-1, 8, 32).astype("f4")
    return (v * sc[:, :, None] - mn[:, :, None]).reshape(-1)
for p in files:
    t = g["load"](p); e = collections.defaultdict(float); s = collections.defaultdict(float)
    for n in t:
        if t[n][2] != "Q4_K" or not os.path.exists(os.path.join(dense, n + ".bin")): continue
        x = (np.fromfile(os.path.join(dense, n + ".bin"), "<u2").astype("<u4") << 16).view("<f4"); y = q4k(np.fromfile(p, "u1", t[n][4], offset=t[n][3]))
        k = re.sub(r"^blk\.\d+\.", "", n); e[k] += float(((x - y) ** 2).sum(dtype="f8")); s[k] += float((x ** 2).sum(dtype="f8"))
    print(os.path.basename(p), {k: f"{(e[k] / s[k]) ** .5:.4%}" for k in e}, flush=True)
