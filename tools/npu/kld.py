"""logits の書き出しを比べる。使い方: kld.py <基準.bin> <対象.bin>..."""

import os, sys, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dump

logits = lambda p: dump.logits(p, 64)
r = logits(sys.argv[1])
for p in sys.argv[2:]:
    x = logits(p)
    k = (np.exp(r) * (r - x)).sum(1)
    print(
        f"{p}: KLD {k.mean():.4f} (se {k.std() / 8:.4f}) median {np.median(k):.4f} top1 {(r.argmax(1) == x.argmax(1)).mean():.1%} of {len(r)}"
    )
