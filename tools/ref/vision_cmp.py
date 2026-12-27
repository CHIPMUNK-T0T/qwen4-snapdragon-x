"""画像入りの入力で、浅い QSA 層の出力と選別の点数を比べる: vision_cmp.py <qwen4 --image-dump の出力> <基準.qsa> <対象 (.qsa か、qwen4 --dump の出力@開始位置)>...
画像の中と画像の後の文章に分け、相対誤差 ||a-b||/||a|| を出す。--dump-from で途中から書き出したものは、その位置を @ の後に付ける"""
import struct, sys, numpy as np
NAMES = ['attn_output-3', 'attn_output-7', 'attn_output-11', 'indexer_score-3', 'indexer_score-7']
def load(p):
    d = {n: [] for n in NAMES}
    with open(p, 'rb') as f:
        while h := f.read(4):
            n = f.read(struct.unpack('<I', h)[0]).decode(); ty, *ne = struct.unpack('<I4q', f.read(36)); c = ne[0] * ne[1] * ne[2] * ne[3]
            if n in d: d[n] += list(np.fromfile(f, '<f4', c).reshape(-1, ne[0]))
            else: f.seek(c * 4, 1)
    return d
b = open(sys.argv[1], 'rb').read(); n, k = np.frombuffer(b, '<i4', 2); p = 8 + 4 * n; inside = np.zeros(n, bool)
for _ in range(k): at, r, c = np.frombuffer(b, '<i4', 3, p); inside[at:at + r * c] = True; p += 12 + int(r) * int(c) * 8192
R = load(sys.argv[2]); after = np.arange(n) > np.flatnonzero(inside)[-1]
for q in sys.argv[3:]:
    q, _, start = q.partition('@'); start = int(start or 0); X = load(q); print('==', q); scale = 128 ** -0.5 if start or not q.endswith('.qsa') else 1   # 自作エンジンの点数は、1/sqrt(次元) を掛けていない (順位は同じ)
    for name in NAMES:
        x, a = X[name], R[name]; s = {}
        for what, mask in (('image', inside), ('text after', after)):
            e = t = 0.0
            for i in range(start, min(n, start + len(x))):
                if not mask[i]: continue
                u, v = a[i], x[i - start]; w = min(len(u), len(v), i // 4 if 'score' in name else len(u)); u, v = u[:w].astype('f8'), v[:w].astype('f8') * (scale if 'score' in name else 1); e += ((u - v) ** 2).sum(); t += (u ** 2).sum()
            s[what] = (e / t) ** 0.5 if t else float('nan')
        print(f'  {name:16s} rows {min(n - start, len(x)):5d}  ' + '  '.join(f'{w} {v:.4f}' for w, v in s.items()))
