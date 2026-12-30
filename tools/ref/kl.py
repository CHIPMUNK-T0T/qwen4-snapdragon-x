import os, sys, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dump

logits = dump.logits
tok = [int(t) for t in open(sys.argv[1]).read().replace(",", " ").replace("[", " ").replace("]", " ").split()]
a0 = int(sys.argv[2])
R = logits(sys.argv[3])
K = {}
for p in sys.argv[3:]:
    x = logits(p)
    m = min(len(x), len(R), len(tok) - a0 - 1)
    k = (np.exp(R[:m]) * (R[:m] - x[:m])).sum(1)
    nll = -x[np.arange(m), tok[a0 + 1 : a0 + 1 + m]]
    K[p] = k, nll
    print(
        f"{os.path.basename(p):14s} n {m} KLD {k.mean():.4f} +- {k.std() / m**0.5:.4f} median {np.median(k):.4f} top1 {(R[:m].argmax(1) == x[:m].argmax(1)).mean():.1%} NLL {nll.mean():.4f}"
    )
a, b = K[sys.argv[-2]], K[sys.argv[-1]]
for i, n in enumerate(("KLD", "NLL")):
    d = b[i] - a[i]
    print(f"new - old {n} {d.mean():+.4f} +- {d.std() / len(d) ** 0.5:.4f}")
