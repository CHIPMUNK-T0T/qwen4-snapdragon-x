"""qwen4 --dump の書き出しから、指定した層の MoE の入力 (ffn_mixed-<層>) を抜き出す: inputs.py <書き出し> <出力先> <層>..."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import dump
src, out, *layers = sys.argv[1:]; names = [f'ffn_mixed-{l}' for l in layers]; d = dump.read(src, names)
for n in names: np.concatenate(d[n]).tofile(f'{out}/{n}.bin')
