import sys
from PIL import Image, ImageDraw, ImageFont, features
import random

o = sys.argv[1] + "/"
F = "C:/Windows/Fonts/"
jp = lambda s: ImageFont.truetype(F + "YuGothM.ttc", s)
en = lambda s: ImageFont.truetype(F + "arial.ttf", s)
# 図形と色と位置
im = Image.new("RGB", (640, 480), "white")
d = ImageDraw.Draw(im)
d.ellipse((60, 60, 220, 220), fill="red")
d.rectangle((400, 280, 580, 440), fill="blue")
d.polygon([(480, 50), (400, 200), (560, 200)], fill="green")
im.save(o + "shapes.png")
im2 = Image.new("RGB", (640, 480), "white")
d = ImageDraw.Draw(im2)
d.ellipse((60, 60, 220, 220), fill="blue")
d.rectangle((400, 280, 580, 440), fill="red")
d.polygon([(480, 50), (400, 200), (560, 200)], fill="orange")
im2.save(o + "shapes2.png")
# 文字
im = Image.new("RGB", (800, 300), "white")
d = ImageDraw.Draw(im)
d.text((40, 60), "INVOICE No. 48271", font=en(60), fill="black")
d.text((40, 170), "Total: $1,936.50", font=en(60), fill="black")
im.save(o + "text.png")
# 日本語の文書
im = Image.new("RGB", (1000, 1400), "white")
d = ImageDraw.Draw(im)
y = 60
for s, t in [
    (48, "会議のお知らせ"),
    (28, ""),
    (28, "日時: 2027年3月14日(日) 午後2時30分から"),
    (28, "場所: 本館3階 第5会議室"),
    (28, "担当: 佐藤 美咲(内線 7294)"),
    (28, ""),
    (28, "議題"),
    (28, "1. 来年度の予算案について"),
    (28, "2. 新しい倉庫の場所の検討"),
    (28, "3. 防災訓練の日程"),
    (28, ""),
    (28, "持ち物: 筆記用具、前回の議事録"),
    (28, "欠席の場合は、3月10日までに連絡してください。"),
]:
    d.text((80, y), t, font=jp(s), fill="black")
    y += int(s * 2)
im.save(o + "doc.png")
im.save(o + "doc.jpg", quality=92)
# 横長・縦長・小さい
im = Image.new("RGB", (1600, 120), "white")
d = ImageDraw.Draw(im)
for i, c in enumerate(["red", "yellow", "green", "blue", "purple", "black"]):
    d.rectangle((40 + i * 260, 20, 200 + i * 260, 100), fill=c)
im.save(o + "wide.png")
im.transpose(Image.Transpose.ROTATE_270).save(o + "tall.png")
im = Image.new("RGB", (40, 30), "white")
ImageDraw.Draw(im).rectangle((10, 8, 30, 22), fill="red")
im.save(o + "tiny.png")
# 透過: 透明な所の下の色は黒
im = Image.new("RGBA", (400, 300), (0, 0, 0, 0))
d = ImageDraw.Draw(im)
d.text((40, 100), "HELLO 73", font=en(70), fill=(0, 0, 0, 255))
im.save(o + "alpha.png")
# EXIF の向き6 (右に90度回して見る)
im = Image.open(o + "text.png")
r = im.transpose(Image.Transpose.ROTATE_90)
e = Image.Exif()
e[274] = 6
r.save(o + "exif.jpg", quality=95, exif=e)
if features.check("webp"):
    Image.open(o + "shapes.png").save(o + "shapes.webp", lossless=True)
# 写真のような滑らかな絵と細かい模様
random.seed(1)
im = Image.effect_mandelbrot((2048, 2048), (-2, -1.5, 1, 1.5), 100).convert("RGB")
g = Image.linear_gradient("L").resize((2048, 2048))
im = Image.merge("RGB", (im.split()[0], g, Image.radial_gradient("L").resize((2048, 2048))))
im.save(o + "big.png")
im.resize((1024, 1024)).save(o + "mid.png")
im.resize((256, 256)).save(o + "small.png")
im.crop((0, 0, 1777, 1311)).save(o + "odd.png")
