# 縮小の結果を公式の処理 (torchvision の bicubic + antialias) と比べる。resize_check.py <画像> <最大トークン数> <vision_tool の出力 (mmproj は - でよい)>
import sys, math, numpy as np
from PIL import Image

img, cap, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
b = open(out, "rb").read()
w, h = np.frombuffer(b, "<i4", 2)
own = np.frombuffer(b, "u1", w * h * 3, 12).reshape(h, w, 3).astype(int)
im = Image.open(img).convert("RGB")
F, lo, hi = 32, 65536, cap * 1024
H, W = im.height, im.width  # transformers の smart_resize
y, x = round(H / F) * F, round(W / F) * F
if y * x > hi:
    s = math.sqrt(H * W / hi)
    y, x = max(F, math.floor(H / s / F) * F), max(F, math.floor(W / s / F) * F)
elif y * x < lo:
    s = math.sqrt(lo / (H * W))
    y, x = math.ceil(H * s / F) * F, math.ceil(W * s / F) * F
print(f"{img}: {W}x{H} -> official {x}x{y}, own {w}x{h}")


def show(n, a):
    d = np.abs(a.astype(int) - own)
    print(f"  {n}: differs {100 * (d > 0).mean():.4f}%, max {d.max()}")


show("Pillow", np.asarray(im.resize((x, y), Image.Resampling.BICUBIC)))
try:
    import torch
    from torchvision.transforms.v2 import functional as T

    show(
        "torchvision",
        T.resize(
            torch.from_numpy(np.array(im)).permute(2, 0, 1),
            [y, x],
            interpolation=T.InterpolationMode.BICUBIC,
            antialias=True,
        )
        .permute(1, 2, 0)
        .numpy(),
    )
except ImportError as e:
    print("  no torchvision:", e)
