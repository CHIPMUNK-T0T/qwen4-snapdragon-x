"""画像の復号を Pillow と比べる (モデルは要らない): python tests/image_check.py <作業フォルダー>"""

import io, os, subprocess, sys
import numpy as np
from PIL import Image, ImageOps

T = sys.argv[1]
TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "release", "vision_tool.exe")
bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", name, info)


def own(b):  # 復号した画素。断られたら理由
    p, q = os.path.join(T, "image-check.in"), os.path.join(T, "image-check.out")
    open(p, "wb").write(b)
    r = subprocess.run([TOOL, "-", p, "1024", q], capture_output=True, text=True, encoding="utf8")
    if r.returncode:
        return (r.stderr or r.stdout).strip()
    d = open(q, "rb").read()
    w, h = np.frombuffer(d, "<i4", 2)
    return np.frombuffer(d, "u1", w * h * 3, 12).reshape(h, w, 3).astype(int)


y, x = np.mgrid[0:256, 0:512]
im = Image.fromarray(
    np.stack([x // 2, y, (x + y) // 4 + 40 * (x < 100) * (y < 60)], 2).astype("u1")
)  # 32 の倍数なので、縮小は入らない


def save(kind, turn=1, **k):
    e = Image.Exif()
    e[0x112] = turn
    b = io.BytesIO()
    im.save(b, kind, exif=e, **k)
    return b.getvalue()


def same(name, b, want=None):
    a, p = own(b), np.asarray(want or ImageOps.exif_transpose(Image.open(io.BytesIO(b))).convert("RGB")).astype(int)
    fits = not isinstance(a, str) and a.shape == p.shape
    check(
        name,
        fits and np.abs(a - p).max() <= 4,
        a if isinstance(a, str) else f"{a.shape} largest difference {np.abs(a - p).max() if fits else p.shape}",
    )


for t in range(1, 9):
    same(f"JPEG orientation {t}", save("JPEG", t, quality=95, subsampling=0))
jpg = save("JPEG", quality=95, subsampling=0)
prog = save("JPEG", quality=95, subsampling=0, progressive=True)
png = save("PNG")
webp = save("WEBP", lossless=True)
same("progressive JPEG", prog)
same("PNG", png)
same("WebP", webp)
plain = Image.open(io.BytesIO(jpg)).convert("RGB")
same("JPEG followed by other data", jpg + b"\0" * 5000 + b"extra", plain)
same("JPEG followed by another JPEG", jpg + prog, plain)
small = io.BytesIO()
im.resize((160, 80)).save(small, "JPEG")
small = small.getvalue()
thumb = jpg[:2] + b"\xff\xe5" + (len(small) + 2).to_bytes(2, "big") + small + jpg[2:]  # 中に縮小版を持つ
same("JPEG with a thumbnail inside", thumb, plain)
for name, b in {
    "JPEG": jpg,
    "progressive JPEG": prog,
    "JPEG with a thumbnail inside": thumb,
    "PNG": png,
    "WebP": webp,
}.items():
    r = own(b[: len(b) * 2 // 3])
    check(f"refuses a cut off {name}", isinstance(r, str) and "cut off" in r, r if isinstance(r, str) else "accepted")
for f in ("image-check.in", "image-check.out"):
    if os.path.exists(os.path.join(T, f)):
        os.remove(os.path.join(T, f))
print("FAILED" if bad else "all passed")
sys.exit(bad > 0)
