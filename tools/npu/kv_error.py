"""実際の K/V (自作エンジンの --state-out) を量子化したときの誤差を方式ごとに比べる
使い方: uv run --no-project --with numpy python -X utf8 tools/npu/kv_error.py <状態.own>"""
import sys, numpy as np; sys.path.insert(0, 'tools/npu'); import state
n, r = state.load(sys.argv[1])
def sym(x, b, bits):
    y = x.reshape(-1, b); m = (1 << (bits - 1)) - 1; s = np.abs(y).max(1, keepdims=True) / m; return (np.clip(np.rint(y / np.maximum(s, 1e-30)), -m, m) * s).reshape(x.shape)
def asym(x, b, bits):
    y = x.reshape(-1, b); lo, hi = y.min(1, keepdims=True), y.max(1, keepdims=True); s = (hi - lo) / ((1 << bits) - 1); return (np.rint((y - lo) / np.maximum(s, 1e-30)) * s + lo).reshape(x.shape)
rel = lambda a, b: float(np.sqrt(((a - b) ** 2).sum() / (a ** 2).sum()))
print('peak/rms per 256-dim row: K %.1f V %.1f' % tuple(np.mean([np.abs(a.reshape(-1, 256)).max(1).mean() / np.sqrt((a ** 2).mean()) for a in (r[f'{c}{i}'] for i in range(3, 40, 4))]) for c in 'kv'))
for name, f in [(f'{k} {bits}bit block {b}', (lambda x, q=q, b=b, bits=bits: q(x, b, bits))) for bits in (8, 4) for k, q in (('sym ', sym), ('asym', asym)) for b in (32, 64, 128, 256)]:
    e = [[rel(r[f'{c}{i}'], f(r[f'{c}{i}'])) for i in range(3, 40, 4)] for c in 'kv']; print(f'{name:22s} K mean {np.mean(e[0]):.4f} max {max(e[0]):.4f} | V mean {np.mean(e[1]):.4f} max {max(e[1]):.4f}')
k = r['k19'].reshape(-1, 2, 256)[:, 0]; g = np.sqrt((k ** 2).mean(0)); print('layer 19 K per-dimension rms: min %.3f median %.3f max %.3f, top dims' % (g.min(), np.median(g), g.max()), np.argsort(-g)[:8])
