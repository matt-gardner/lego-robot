import sys, glob
from PIL import Image, ImageDraw
pat, out, cols = sys.argv[1], sys.argv[2], int(sys.argv[3])
files = sorted(glob.glob(pat))
w, h = 320, 240
rows = (len(files) + cols - 1) // cols
sheet = Image.new("RGB", (cols * w, rows * h), "white")
for i, f in enumerate(files):
    im = Image.open(f).convert("RGB")
    x, y = (i % cols) * w, (i // cols) * h
    sheet.paste(im, (x, y))
    ImageDraw.Draw(sheet).text((x + 4, y + 4), f.split("/")[-1][:20], fill="black")
sheet.save(out)
print(len(files))
