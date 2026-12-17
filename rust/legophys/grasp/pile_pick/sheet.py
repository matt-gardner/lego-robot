"""Dump raw pp_render frames (frames.rgb) to a contact sheet PNG. usage: sheet.py RAW OUT.png [every] [cols]"""
import json, os, sys
from PIL import Image
raw, out = sys.argv[1], sys.argv[2]
every = int(sys.argv[3]) if len(sys.argv) > 3 else 1
cols = int(sys.argv[4]) if len(sys.argv) > 4 else 4
m = json.load(open(os.path.join(raw, "meta.json"))); W, H = m["W"], m["H"]
n = os.path.getsize(os.path.join(raw, "frames.rgb")) // (W * H * 3)
fh = open(os.path.join(raw, "frames.rgb"), "rb")
idx = list(range(0, n, every))
rows = (len(idx) + cols - 1) // cols
sheet = Image.new("RGB", (cols * W, rows * H))
for k, f in enumerate(idx):
    fh.seek(f * W * H * 3)
    sheet.paste(Image.frombytes("RGB", (W, H), fh.read(W * H * 3)), ((k % cols) * W, (k // cols) * H))
sheet.save(out)
print(out, len(idx), "frames")
