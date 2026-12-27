"""logits の書き出しを比べる。使い方: kld.py <基準.bin> <対象.bin>..."""
import struct, sys, numpy as np
def logits(p):
    v = []
    with open(p, "rb") as f:
        while (h := f.read(4)):
            n = f.read(struct.unpack("<I", h)[0]).decode(); ty, *ne = struct.unpack("<I4q", f.read(36)); c = ne[0] * ne[1] * ne[2] * ne[3]
            if n == "result_output": v.append(np.fromfile(f, "<f4", c).reshape(-1, ne[0]))
            else: f.seek(4 * c, 1)
    a = np.concatenate(v)[-64:].astype("f8"); return a - np.logaddexp.reduce(a, axis=1, keepdims=True)
r = logits(sys.argv[1])
for p in sys.argv[2:]:
    x = logits(p); k = (np.exp(r) * (r - x)).sum(1); print(f"{p}: KLD {k.mean():.4f} (se {k.std() / 8:.4f}) median {np.median(k):.4f} top1 {(r.argmax(1) == x.argmax(1)).mean():.1%} of {len(r)}")
