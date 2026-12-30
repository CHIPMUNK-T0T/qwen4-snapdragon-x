"""qwen4 --dump の書き出しから、名前が一致する値を <出力先>/<名前>.bin に抜き出す: inputs.py <書き出し> <出力先> <名前>... (例: ffn_mixed-0 hc_mixed-20)"""

import os, sys, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dump

src, out, *names = sys.argv[1:]
d = dump.read(src, names)
for n in names:
    np.concatenate(d[n]).tofile(f"{out}/{n}.bin")
