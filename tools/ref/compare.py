"""dump_ref / qwen4 --dump の途中結果を層ごとに比べる。
使い方: compare.py <基準.bin> <比較対象.bin>...   先頭を基準に、各テンソルの相対誤差 ||a-b||/||a|| (全トークン) を出す"""
import struct, sys, re, numpy as np
def load(p):
    d, seen = {}, {}
    with open(p, "rb") as f:
        while (h := f.read(4)):
            n = f.read(struct.unpack("<I", h)[0]).decode(); ty, *ne = struct.unpack("<I4q", f.read(36)); c = ne[0] * ne[1] * ne[2] * ne[3]
            a = np.fromfile(f, "<i4" if ty else "<f4", c).astype("f4")
            if n.startswith("l_last"): a = a.reshape(-1, 8192)
            elif n.startswith("ple_conv_out"): a = a.reshape(-1, 8192)
            elif n.startswith("ple_embd"): a = a.reshape(-1, 2048)
            else: a = a.reshape(-1, ne[0])
            d.setdefault(n, []).append(a)
    return d
def rows(d, n):
    """同じ名前が1回の評価で2度出るもの (hc_mixed は attention 用と MoE 用) は前者だけを使う"""
    v = d.get(n)
    if v is None: return None
    if n.startswith("hc_mixed") and len(v) > 1:
        v = v[::2] if len(v) % 2 == 0 and (len(v) == 2 or len(v) // 2 == len(d["l_last-0"])) else v
    return np.concatenate(v)
R = load(sys.argv[1]); names = ["ple_embd", "ple_conv_out-1"]
for il in range(40): names += [f"hc_mixed-{il}", f"attn_output-{il}" if il % 4 == 3 else f"linear_attn_out-{il}", f"ffn_moe_topk-{il}", f"ffn_out-{il}", f"l_last-{il}"]
names += ["result_norm", "result_output"]
for p in sys.argv[2:]:
    X = load(p); print("==", p); worst = {}
    for n in names:
        a, b = rows(R, n), rows(X, n)
        if a is None or b is None: print("  missing", n, a is None, b is None); continue
        a, b = a[:min(len(a), len(b))], b[:min(len(a), len(b))]   # 生成分など、片方にしか無い末尾は比べない
        if a.shape != b.shape: print("  shape", n, a.shape, b.shape); continue
        kind = re.sub(r"-\d+$", "", n); il = int(n.rsplit("-", 1)[1]) if kind != n else -1
        if kind == "ffn_moe_topk": e = 1 - np.mean([len(set(x) & set(y)) / 8 for x, y in zip(a, b)])
        else: e = float(np.linalg.norm(a.astype("f8") - b) / np.linalg.norm(a.astype("f8")))
        worst.setdefault(kind, []).append((il, e))
    for k, v in worst.items():
        pick = [x for x in v if x[0] in (-1, 0, 1, 2, 3, 7, 15, 23, 31, 38, 39)]
        print(f"  {k:16s} max {max(e for _, e in v):.4f} | " + " ".join(f"{il}:{e:.4f}" for il, e in pick))
    a, b = rows(R, "result_output").astype("f8"), rows(X, "result_output").astype("f8"); a, b = a[:min(len(a), len(b))], b[:min(len(a), len(b))]
    la, lb = (x - np.logaddexp.reduce(x, axis=1, keepdims=True) for x in (a, b)); kl = (np.exp(la) * (la - lb)).sum(1)
    print(f"  logits: KLD mean {kl.mean():.5f} max {kl.max():.5f} | top1 agree {(a.argmax(1) == b.argmax(1)).mean():.1%} of {len(a)}")
